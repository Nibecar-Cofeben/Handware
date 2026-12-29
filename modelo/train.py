"""Entrenamiento v3 de HandwareEmbeddingNet (CoordConv + SE-ResNet + 4x4 spatial, emb_dim=128).

Mejoras clave sobre v2:
- Arquitectura CoordSE-ResNet (128-dim L2 embedding, <= 4.5 MB ONNX, ~1.7x más rápida en WASM).
- Augmentation domain-matched a los recortes auto-segmentados reales de app/engine.js:
  * Líneas de renglón / grilla residuales (arriba, abajo, centro y vertical para hoja cuadriculada)
  * Sangrado de trazos vecinos en bordes izquierdo/derecho
  * Erosión/dilatación segura + quiebres/desvanecimiento de lápiz tenue + distorsión elástica
  * Gamma jitter con re-normalización de pico (replica exacta de normalizeComponentTo64)
- Cobertura multi-fuente: 1.226 manuscritas reales (65% peso) + serif/display + sans + print +
  _NOISE_ real/sintético duro (siempre presente en cada batch como negativo duro).
- EMA de pesos (decay 0.995), warmup + cosine schedule, BF16 en RTX 4070.
- Evaluación estricta sin fugas en:
  1. Validación manuscrita real (exactamente el mismo split 307 seed=42 para comparación justa)
  2. Validación manuscrita real bajo stress (renglones + sangrado vecino + inclinación + lápiz tenue)
  3. Validación SERIF/DISPLAY 100% no vistas (10 fuentes apartadas -> proxy de "MIS MEJORES AMIGOS")
  4. Rechazo _NOISE_ en páginas no vistas bajo la regla EXACTA de app/engine.js
"""
import argparse
import copy
import json
import math
import random
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.model_selection import StratifiedShuffleSplit

from model import HandwareEmbeddingNet, LocalPositiveTripletLoss, SubCenterCosFaceLoss

ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = ROOT / "datos"
DATASET_DIR = DATA_ROOT / "dataset"
LABELS_FILE = DATASET_DIR / "labels.json"
EXTRA_META = DATA_ROOT / "extra_meta.json"
OUT_DIR = Path(__file__).resolve().parent
BEST_CKPT = OUT_DIR / "handware_best.pt"
PROTOS_FILE = OUT_DIR / "prototypes.json"
REPORT_FILE = OUT_DIR / "eval_report.json"

SEED = 42
EMB_DIM = 128
CHANNELS = (26, 56, 96, 128)
BLOCKS = (0, 1, 2, 1)
SPATIAL_CH = 0
DROPOUT = 0.28
IMG_SIZE = 64

EPOCHS = 78
WARMUP_EPOCHS = 5
P_CHAR_CLASSES = 28  # + _NOISE_ siempre incluido -> 29 clases por batch
K_SAMPLES = 4        # 28*4 + 8 (_NOISE_) = 120 muestras por batch
K_NOISE = 8
BATCHES_PER_EPOCH = 64
LR = 2.4e-3
WEIGHT_DECAY = 3.5e-4
EMA_DECAY = 0.992

CONFUSION_GROUPS = [
    ("C", "L", "G", "E"),
    ("C", "O", "G", "0"),
    ("U", "V", "J", "Y"),
    ("D", "P", "O", "B"),
    ("B", "R", "P", "E"),
    ("R", "B", "P", "N", "Q"),
    ("F", "S", "E", "T"),
    ("F", "E", "T", "1"),
    ("S", "9", "5", "8", "J"),
    ("A", "H", "R", "N"),
    ("M", "W", "N", "H"),
    ("I", "L", "T", "J"),
    ("I", "T", "X", "1", "J"),
    ("O", "Q", "D", "C"),
    ("O", "0", "G", "6"),
    ("A", "4", "B", "8"),
]

# Páginas reservadas para validación de _NOISE_ real (cross-page, sin fuga)
VAL_NOISE_PAGES = {
    "01_20261226_212201.png",
    "05_20261226_212218.png",
    "13_20261226_212306.png",
    "17_20261226_212330.png",
    "20_20261226_212413.png",
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def read_gray_64(path: Path, size: int | None = None) -> np.ndarray:
    sz = int(size or IMG_SIZE)
    im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise FileNotFoundError(f"No se pudo leer {path}")
    if im.shape != (sz, sz):
        interp = cv2.INTER_CUBIC if sz > im.shape[0] else cv2.INTER_AREA
        im = cv2.resize(im, (sz, sz), interpolation=interp)
    return im


def load_all_data(img_size: int = 64):
    global IMG_SIZE
    IMG_SIZE = int(img_size)
    # 1. Muestras reales manuscritas (núcleo — mismo split seed=42 que v2)
    real_items = json.loads(LABELS_FILE.read_text(encoding="utf-8"))
    char_classes = sorted({it["label"] for it in real_items})
    classes = char_classes + ["_NOISE_"]
    cls_to_idx = {c: i for i, c in enumerate(classes)}

    real_imgs, real_lbls = [], []
    for it in real_items:
        p_real = DATASET_DIR / it["file"]
        if not p_real.exists():
            print(f"[WARN] Omitiendo muestra ausente en disco: {it['file']}", flush=True)
            continue
        real_imgs.append(read_gray_64(p_real, IMG_SIZE))
        real_lbls.append(cls_to_idx[it["label"]])
    real_imgs = np.stack(real_imgs, axis=0)
    real_lbls = np.array(real_lbls, dtype=np.int64)

    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    tr_idx, va_idx = next(sss.split(real_imgs, real_lbls))
    real_tr_imgs, real_tr_lbls = real_imgs[tr_idx], real_lbls[tr_idx]
    real_va_imgs, real_va_lbls = real_imgs[va_idx], real_lbls[va_idx]

    # 1b. Muestras reales minadas verificadas de las 13 páginas NO presentes en datos/dataset/
    # (cero fuga al split real_va de 307 muestras, que pertenece a 13/15/17/21/22)
    mined_meta = DATA_ROOT / "extra_mined_meta.json"
    if mined_meta.exists():
        m_items = json.loads(mined_meta.read_text(encoding="utf-8")).get("items", [])
        m_imgs, m_lbls = [], []
        for it in m_items:
            if it["label"] not in cls_to_idx:
                continue
            p_im = DATA_ROOT / it["file"]
            if not p_im.exists():
                continue
            im = read_gray_64(p_im, IMG_SIZE)
            lb = cls_to_idx[it["label"]]
            # Duplicar hard-positives auditados (C<-L, D<-P, B<-A, O<-0, S<-5, etc.)
            reps = 2 if it.get("hard") else 1
            for _ in range(reps):
                m_imgs.append(im)
                m_lbls.append(lb)
        if m_imgs:
            real_tr_imgs = np.concatenate([real_tr_imgs, np.stack(m_imgs, axis=0)], axis=0)
            real_tr_lbls = np.concatenate([real_tr_lbls, np.array(m_lbls, dtype=np.int64)], axis=0)

    # 1c. Recortes verificados de capturas reales del teléfono del usuario (auxiliar, cero fuga a real_va/unseen_va/noise_va)
    phone_meta = DATA_ROOT / f"extra_phone_meta_{IMG_SIZE}.json"
    phone_hand_i, phone_hand_l = [], []
    phone_serif_i, phone_serif_l = [], []
    phone_sans_i, phone_sans_l = [], []
    phone_noise_i = []
    if phone_meta.exists():
        p_items = json.loads(phone_meta.read_text(encoding="utf-8")).get("items", [])
        for it in p_items:
            if it["label"] not in cls_to_idx:
                continue
            p_im = DATA_ROOT / it["file"]
            if not p_im.exists():
                continue
            im = read_gray_64(p_im, IMG_SIZE)
            lb = cls_to_idx[it["label"]]
            src_t = it.get("source", "")
            if it["label"] == "_NOISE_":
                for _ in range(3):
                    phone_noise_i.append(im)
            elif src_t == "phone_hand":
                for _ in range(2):
                    phone_hand_i.append(im)
                    phone_hand_l.append(lb)
            elif src_t == "phone_slab":
                for _ in range(2):
                    phone_serif_i.append(im)
                    phone_serif_l.append(lb)
            else:
                for _ in range(2):
                    phone_sans_i.append(im)
                    phone_sans_l.append(lb)
        if phone_hand_i:
            real_tr_imgs = np.concatenate([real_tr_imgs, np.stack(phone_hand_i, axis=0)], axis=0)
            real_tr_lbls = np.concatenate([real_tr_lbls, np.array(phone_hand_l, dtype=np.int64)], axis=0)

    # 2. Muestras auxiliares (preferir meta nativa del tamaño si existe, p.ej. extra_meta_96.json)
    meta_path = DATA_ROOT / f"extra_meta_{IMG_SIZE}.json" if IMG_SIZE != 64 else EXTRA_META
    if not meta_path.exists():
        meta_path = EXTRA_META
    extra = json.loads(meta_path.read_text(encoding="utf-8"))

    # Separar fuentes sintéticas por estilo y dividir por fuente (sin fuga entre train/val)
    sans_tr_i, sans_tr_l = [], []
    serif_tr_i, serif_tr_l = [], []
    hand_tr_i, hand_tr_l = [], []
    synth_va_i, synth_va_l = [], []

    # Reservar 12% de fuentes sans para synth_va (las serif unseen tienen su propio set dedicado)
    sans_fonts_all = sorted({it["font"] for it in extra["synth"] if it["source"] == "synth_sans"})
    rng_f = random.Random(SEED)
    sans_val_fonts = set(rng_f.sample(sans_fonts_all, max(4, len(sans_fonts_all) // 8)))

    for it in extra["synth"]:
        if it["label"] not in cls_to_idx:
            continue
        im = read_gray_64(DATA_ROOT / it["file"])
        lb = cls_to_idx[it["label"]]
        src = it["source"]
        if src == "synth_sans" and it["font"] in sans_val_fonts:
            synth_va_i.append(im)
            synth_va_l.append(lb)
        elif src == "synth_serif":
            serif_tr_i.append(im)
            serif_tr_l.append(lb)
        elif src == "synth_hand":
            hand_tr_i.append(im)
            hand_tr_l.append(lb)
        else:
            sans_tr_i.append(im)
            sans_tr_l.append(lb)

    sans_tr_imgs = np.stack(sans_tr_i + phone_sans_i, axis=0)
    sans_tr_lbls = np.array(sans_tr_l + phone_sans_l, dtype=np.int64)
    serif_tr_imgs = np.stack(serif_tr_i + phone_serif_i, axis=0)
    serif_tr_lbls = np.array(serif_tr_l + phone_serif_l, dtype=np.int64)
    hand_tr_imgs = np.stack(hand_tr_i, axis=0)
    hand_tr_lbls = np.array(hand_tr_l, dtype=np.int64)
    synth_va_imgs = np.stack(synth_va_i, axis=0)
    synth_va_lbls = np.array(synth_va_l, dtype=np.int64)

    # Serif / Display 100% NO VISTAS
    unseen_i, unseen_l = [], []
    for it in extra.get("synth_unseen", []):
        if it["label"] not in cls_to_idx:
            continue
        unseen_i.append(read_gray_64(DATA_ROOT / it["file"]))
        unseen_l.append(cls_to_idx[it["label"]])
    unseen_va_imgs = np.stack(unseen_i, axis=0)
    unseen_va_lbls = np.array(unseen_l, dtype=np.int64)

    # _NOISE_: split cross-page para ruido real + 80/20 para sintético
    noise_idx_val = cls_to_idx["_NOISE_"]
    n_syn_tr, n_syn_va, n_real_tr, n_real_va = [], [], [], []
    syn_items = [it for it in extra["noise"] if it.get("page") == "synth"]
    real_n_items = [it for it in extra["noise"] if it.get("page") != "synth"]

    rng_n = np.random.RandomState(SEED)
    perm_s = rng_n.permutation(len(syn_items))
    cut_s = int(len(syn_items) * 0.8)
    for k, idx_s in enumerate(perm_s):
        im = read_gray_64(DATA_ROOT / syn_items[idx_s]["file"])
        (n_syn_tr if k < cut_s else n_syn_va).append(im)

    for it in real_n_items:
        im = read_gray_64(DATA_ROOT / it["file"])
        if it.get("page") in VAL_NOISE_PAGES:
            n_real_va.append(im)
        else:
            n_real_tr.append(im)

    noise_syn_tr = np.stack(n_syn_tr, axis=0)
    noise_real_tr = np.stack(n_real_tr + phone_noise_i, axis=0)
    noise_tr_imgs = np.concatenate([noise_syn_tr, noise_real_tr], axis=0)
    noise_tr_lbls = np.full(len(noise_tr_imgs), noise_idx_val, dtype=np.int64)

    noise_va_imgs = np.stack(n_syn_va + n_real_va, axis=0)
    noise_va_lbls = np.full(len(noise_va_imgs), noise_idx_val, dtype=np.int64)

    # Códigos de origen para muestreo ponderado:
    # 0=real_hand, 1=serif, 2=sans, 3=hand_print, 4=noise_real, 5=noise_syn
    train_imgs = np.concatenate(
        [real_tr_imgs, serif_tr_imgs, sans_tr_imgs, hand_tr_imgs, noise_real_tr, noise_syn_tr],
        axis=0,
    )
    train_lbls = np.concatenate(
        [
            real_tr_lbls,
            serif_tr_lbls,
            sans_tr_lbls,
            hand_tr_lbls,
            np.full(len(noise_real_tr), noise_idx_val, dtype=np.int64),
            np.full(len(noise_syn_tr), noise_idx_val, dtype=np.int64),
        ],
        axis=0,
    )
    train_src = np.concatenate(
        [
            np.zeros(len(real_tr_lbls), dtype=np.int8),
            np.full(len(serif_tr_lbls), 1, dtype=np.int8),
            np.full(len(sans_tr_lbls), 2, dtype=np.int8),
            np.full(len(hand_tr_lbls), 3, dtype=np.int8),
            np.full(len(noise_real_tr), 4, dtype=np.int8),
            np.full(len(noise_syn_tr), 5, dtype=np.int8),
        ]
    )

    # Generar conjunto de validación real bajo stress (determinista, jamás visto en train)
    stress_va_imgs = build_deterministic_stress_val(real_va_imgs, seed=999)

    return {
        "classes": classes,
        "noise_idx": noise_idx_val,
        "train_imgs": train_imgs,
        "train_lbls": train_lbls,
        "train_src": train_src,
        "real_tr_imgs": real_tr_imgs,
        "real_tr_lbls": real_tr_lbls,
        "serif_tr_imgs": serif_tr_imgs,
        "serif_tr_lbls": serif_tr_lbls,
        "sans_hand_tr_imgs": np.concatenate([sans_tr_imgs, hand_tr_imgs], axis=0),
        "sans_hand_tr_lbls": np.concatenate([sans_tr_lbls, hand_tr_lbls], axis=0),
        "noise_real_tr": noise_real_tr,
        "noise_syn_tr": noise_syn_tr,
        "real_va_imgs": real_va_imgs,
        "real_va_lbls": real_va_lbls,
        "stress_va_imgs": stress_va_imgs,
        "synth_va_imgs": synth_va_imgs,
        "synth_va_lbls": synth_va_lbls,
        "unseen_va_imgs": unseen_va_imgs,
        "unseen_va_lbls": unseen_va_lbls,
        "noise_va_imgs": noise_va_imgs,
        "noise_va_lbls": noise_va_lbls,
    }


_GRID_CACHE: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def _get_grid(sz: int) -> tuple[np.ndarray, np.ndarray]:
    if sz not in _GRID_CACHE:
        _GRID_CACHE[sz] = np.meshgrid(np.arange(sz, dtype=np.float32), np.arange(sz, dtype=np.float32))
    return _GRID_CACHE[sz]


def apply_elastic(img: np.ndarray, alpha: float, sigma: float, rng_np: np.random.RandomState) -> np.ndarray:
    h, w = img.shape
    sc = h / 64.0
    gx, gy = _get_grid(h)
    dx = cv2.GaussianBlur(rng_np.uniform(-1, 1, (h, w)).astype(np.float32), (0, 0), sigma * sc) * (alpha * sc)
    dy = cv2.GaussianBlur(rng_np.uniform(-1, 1, (h, w)).astype(np.float32), (0, 0), sigma * sc) * (alpha * sc)
    return cv2.remap(
        img,
        gx + dx,
        gy + dy,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def add_neighbor_edge_bleed(img: np.ndarray, rng: random.Random) -> np.ndarray:
    """Simula sangrado fino de letra vecina en el margen exterior lateral, proporcional a h/w."""
    out = img.copy()
    h, w = out.shape
    sc = w / 64.0
    side = rng.choice(["left", "right"])
    intensity = rng.randint(60, 175)
    thick = max(1, int(round(rng.randint(1, 2) * sc)))
    y0 = rng.randint(int(10 * sc), int(30 * sc))
    y1 = min(int(58 * sc), y0 + rng.randint(int(10 * sc), int(26 * sc)))
    if side == "left":
        x0 = rng.randint(0, max(1, int(2 * sc)))
        x1 = rng.randint(0, max(1, int(3 * sc)))
    else:
        x0 = rng.randint(w - max(2, int(3 * sc)), w - 1)
        x1 = rng.randint(w - max(3, int(4 * sc)), w - 1)
    cv2.line(out, (x0, y0), (x1, y1), intensity, thick)
    return out


def add_ruled_or_grid_stubs(img: np.ndarray, rng: random.Random) -> np.ndarray:
    """Simula restos tenues de renglón solo en el margen superior/inferior exterior."""
    out = img.copy()
    h, w = out.shape
    sc = h / 64.0
    band = rng.choices(["bottom", "top"], weights=[0.60, 0.40])[0]
    y = rng.randint(int(57 * sc), h - 2) if band == "bottom" else rng.randint(1, max(2, int(6 * sc)))
    val = rng.randint(24, 78)
    dy = rng.randint(-int(2 * sc), int(2 * sc))
    x0 = rng.randint(0, int(12 * sc))
    x1 = rng.randint(int(52 * sc), w - 1)
    cv2.line(out, (x0, y), (x1, int(np.clip(y + dy, 0, h - 1))), val, max(1, int(round(sc))))
    return out


def build_deterministic_stress_val(real_va_imgs: np.ndarray, seed: int = 999) -> np.ndarray:
    """Crea una copia determinista perturbada del val real (renglones, sangrado, inclinación, erosión)."""
    rng = random.Random(seed)
    out = []
    for im in real_va_imgs:
        h, w = im.shape
        sc_sz = h / 64.0
        cx, cy = w * 0.5, h * 0.5
        angle = math.radians(rng.uniform(-12.0, 12.0))
        shear = math.radians(rng.uniform(-8.0, 8.0))
        sc = rng.uniform(0.84, 1.04)
        tx = rng.uniform(-3.5, 3.5) * sc_sz
        ty = rng.uniform(-3.5, 3.5) * sc_sz
        ca, sa = math.cos(angle), math.sin(angle)
        a11, a12 = sc * ca, sc * (-sa + ca * math.tan(shear))
        a21, a22 = sc * sa, sc * (ca + sa * math.tan(shear))
        mat = np.array([[a11, a12, cx - (a11 * cx + a12 * cy) + tx], [a21, a22, cy - (a21 * cx + a22 * cy) + ty]], dtype=np.float32)
        cur = cv2.warpAffine(im, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        if rng.random() < 0.55:
            cur = add_ruled_or_grid_stubs(cur, rng)
        if rng.random() < 0.40:
            cur = add_neighbor_edge_bleed(cur, rng)
        if rng.random() < 0.35:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            if rng.random() < 0.55 and (cur > 40).sum() > int(220 * sc_sz * sc_sz):
                cur = cv2.erode(cur, k, iterations=1)
            else:
                cur = cv2.dilate(cur, k, iterations=1)
        mv = float(cur.max())
        if mv > 0:
            cur = np.clip((cur.astype(np.float32) / mv) * 255.0, 0, 255).astype(np.uint8)
        out.append(cur)
    return np.stack(out, axis=0)


def augment_glyph(img_uint8: np.ndarray, is_noise: bool = False) -> np.ndarray:
    """Augmentation realista y no-destructiva (18% pase suave para conservar nitidez en pares L/C, 6/G, O/D)."""
    img = img_uint8
    h, w = img.shape
    sc_sz = h / 64.0
    cx, cy = w * 0.5, h * 0.5
    mild = (not is_noise) and (random.random() < 0.18)

    if mild:
        angle = math.radians(random.uniform(-5.5, 5.5))
        scale_x = random.uniform(0.92, 1.07)
        scale_y = random.uniform(0.92, 1.07)
        shear = math.radians(random.uniform(-4.5, 4.5))
        tx = random.uniform(-2.5, 2.5) * sc_sz
        ty = random.uniform(-2.5, 2.5) * sc_sz
    else:
        if random.random() < 0.16:
            angle = math.radians(random.uniform(-15.0, 15.0))
        else:
            angle = math.radians(random.uniform(-10.5, 10.5))
        scale_x = random.uniform(0.84, 1.14)
        scale_y = random.uniform(0.85, 1.14)
        shear = math.radians(random.uniform(-9.0, 9.0))
        tx = random.uniform(-4.5, 4.5) * sc_sz
        ty = random.uniform(-4.5, 4.5) * sc_sz

    cos_a = math.cos(angle)
    sin_a = math.sin(angle)
    a11 = scale_x * cos_a
    a12 = scale_x * (-sin_a + cos_a * math.tan(shear))
    a21 = scale_y * sin_a
    a22 = scale_y * (cos_a + sin_a * math.tan(shear))

    t_x = cx - (a11 * cx + a12 * cy) + tx
    t_y = cy - (a21 * cx + a22 * cy) + ty
    mat = np.array([[a11, a12, t_x], [a21, a22, t_y]], dtype=np.float32)

    img = cv2.warpAffine(
        img,
        mat,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )

    if not mild:
        # Distorsión elástica suave (pulso natural manuscrito)
        if not is_noise and random.random() < 0.16:
            rng_np = np.random.RandomState(random.randint(0, 2**31 - 1))
            img = apply_elastic(img, alpha=random.uniform(0.8, 1.8), sigma=random.uniform(10.0, 14.0), rng_np=rng_np)

        # Variación de grosor de tinta (lápiz fino <-> lapicera/marcador/imprenta slab-serif bold, escalada al tamaño)
        if random.random() < 0.42:
            shape = cv2.MORPH_ELLIPSE if random.random() < 0.55 else cv2.MORPH_CROSS
            if h >= 90:
                ksize = random.choices([3, 5, 7], weights=[0.55, 0.35, 0.10])[0]
            else:
                ksize = 3 if random.random() < 0.85 else 5
            kernel = cv2.getStructuringElement(shape, (ksize, ksize))
            ink_px = int((img > 40).sum())
            if random.random() < 0.56 or ink_px < int(210 * sc_sz * sc_sz):
                img = cv2.dilate(img, kernel, iterations=1)
            else:
                img = cv2.erode(img, kernel, iterations=1)

        # Halo/brillo suave alrededor de letras claras sobre tarjetas/carteles (como SUBE/ESPERANZA)
        if not is_noise and random.random() < 0.10:
            glow = cv2.GaussianBlur(img, (0, 0), random.uniform(2.5, 4.5) * sc_sz)
            img = np.clip(np.maximum(img.astype(np.float32), glow.astype(np.float32) * random.uniform(0.22, 0.42)), 0, 255).astype(np.uint8)

        # Desvanecimiento suave de lápiz tenue (sin borrar círculos negros que abren 6->G u O->C)
        if not is_noise and random.random() < 0.20:
            low = np.random.uniform(0.55, 1.15, (4, 4)).astype(np.float32)
            gain_map = cv2.resize(low, (w, h), interpolation=cv2.INTER_CUBIC)
            img = np.clip(img.astype(np.float32) * gain_map, 0, 255).astype(np.uint8)

        # Artefactos reales en el margen exterior (no destructivos)
        if not is_noise:
            if random.random() < 0.20:
                img = add_ruled_or_grid_stubs(img, random)
            if random.random() < 0.18:
                img = add_neighbor_edge_bleed(img, random)

        if random.random() < 0.22:
            img = cv2.GaussianBlur(img, (3, 3), random.uniform(0.4, 0.9))

    img_f = img.astype(np.float32) / 255.0
    mv = float(img_f.max())
    if mv > 0.05:
        img_f = img_f / mv
    gamma = random.uniform(0.85, 1.20) if mild else random.uniform(0.72, 1.38)
    img_f = np.power(np.clip(img_f, 0.0, 1.0), gamma)

    sigma = random.uniform(0.0, 0.022)
    if sigma > 0:
        img_f += np.random.normal(0.0, sigma, size=img_f.shape).astype(np.float32)
    return np.clip(img_f, 0.0, 1.0).astype(np.float32)


class MultiSourcePKBatchSampler:
    """Muestrea P clases de caracteres x K ejemplos (75% real, 13% serif, 8% sans, 4% hand)
    con co-muestreo de grupos de confusión duros + SIEMPRE K_NOISE ejemplos de _NOISE_ en cada batch.
    """

    def __init__(
        self,
        labels: np.ndarray,
        sources: np.ndarray,
        noise_idx: int,
        classes: list[str],
        p_char: int,
        k_samples: int,
        k_noise: int,
        batches_per_epoch: int,
    ):
        self.noise_idx = noise_idx
        self.p_char = p_char
        self.k_samples = k_samples
        self.k_noise = k_noise
        self.batches_per_epoch = batches_per_epoch

        self.pools: dict[int, dict[int, list[int]]] = {}
        for idx, (lbl, src) in enumerate(zip(labels, sources)):
            c = int(lbl)
            s = int(src)
            self.pools.setdefault(c, {}).setdefault(s, []).append(idx)

        self.char_classes = sorted(c for c in self.pools.keys() if c != noise_idx)
        c2i = {c: i for i, c in enumerate(classes)}
        self.conf_groups_idx = [
            [c2i[ch] for ch in grp if ch in c2i and c2i[ch] in self.pools]
            for grp in CONFUSION_GROUPS
        ]

    def __len__(self) -> int:
        return self.batches_per_epoch

    def _pick_char_sample(self, c: int) -> int:
        p = self.pools[c]
        r = random.random()
        if r < 0.68 and 0 in p:
            return random.choice(p[0])
        elif r < 0.86 and 1 in p:
            return random.choice(p[1])
        elif r < 0.96 and 2 in p:
            return random.choice(p[2])
        elif 3 in p:
            return random.choice(p[3])
        for s in (0, 1, 2, 3):
            if s in p:
                return random.choice(p[s])
        raise RuntimeError(f"Sin muestras para clase {c}")

    def __iter__(self):
        noise_pools = self.pools.get(self.noise_idx, {})
        nr = noise_pools.get(4, [])
        ns = noise_pools.get(5, [])
        for _ in range(self.batches_per_epoch):
            # Co-muestrear 2 grupos de confusión duros + llenar resto al azar
            chosen_set = set()
            for grp in random.sample(self.conf_groups_idx, k=min(2, len(self.conf_groups_idx))):
                chosen_set.update(grp)
            rem = [c for c in self.char_classes if c not in chosen_set]
            need = max(0, self.p_char - len(chosen_set))
            chosen = list(chosen_set)[: self.p_char] + random.sample(rem, min(need, len(rem)))
            batch = []
            for c in chosen:
                for _k in range(self.k_samples):
                    batch.append(self._pick_char_sample(c))
            for _k in range(self.k_noise):
                if nr and ns:
                    batch.append(random.choice(nr if random.random() < 0.55 else ns))
                else:
                    batch.append(random.choice(nr or ns))
            yield batch


@torch.no_grad()
def extract_embeddings(
    model: HandwareEmbeddingNet,
    images: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
) -> np.ndarray:
    model.eval()
    embs = []
    for i in range(0, len(images), batch_size):
        chunk = images[i : i + batch_size].astype(np.float32) / 255.0
        x = torch.from_numpy(chunk).unsqueeze(1).to(device)
        embs.append(model(x).cpu().numpy())
    return np.concatenate(embs, axis=0)


def kmeans_unit(embs: np.ndarray, k: int, seed: int = 42, n_init: int = 5, iters: int = 18) -> list[list[float]]:
    """Spherical Cosine K-Means vectorizado (optimiza similitud coseno directa, ~100x más rápido que sklearn)."""
    n = len(embs)
    if n == 0:
        return []
    k_eff = min(k, n)
    if k_eff == 1:
        m = embs.mean(axis=0, keepdims=True)
        m = m / np.clip(np.linalg.norm(m, axis=1, keepdims=True), 1e-8, None)
        return np.round(m.astype(np.float32), 6).tolist()

    e = embs.astype(np.float32)
    e = e / np.clip(np.linalg.norm(e, axis=1, keepdims=True), 1e-8, None)
    rng = np.random.RandomState(seed)

    best_obj = -1e9
    best_centers = None
    for _ in range(n_init):
        # k-means++ initialization on cosine distance (1 - cos)
        chosen = [int(rng.randint(0, n))]
        for _c in range(1, k_eff):
            c_mat = e[chosen]
            max_sim = (e @ c_mat.T).max(axis=1)
            d2 = np.clip(1.0 - max_sim, 0.0, 2.0) ** 2
            s = float(d2.sum())
            if s <= 1e-12:
                chosen.append(int(rng.randint(0, n)))
            else:
                chosen.append(int(rng.choice(n, p=d2 / s)))
        centers = e[chosen].copy()
        for _it in range(iters):
            sims = e @ centers.T
            assign = sims.argmax(axis=1)
            new_c = np.zeros_like(centers)
            for j in range(k_eff):
                mask = assign == j
                if mask.any():
                    v = e[mask].mean(axis=0)
                    nv = float(np.linalg.norm(v))
                    new_c[j] = v / nv if nv > 1e-8 else centers[j]
                else:
                    new_c[j] = e[rng.randint(0, n)]
            if np.allclose(new_c, centers, atol=1e-4):
                centers = new_c
                break
            centers = new_c
        obj = float((e @ centers.T).max(axis=1).mean())
        if obj > best_obj:
            best_obj = obj
            best_centers = centers
    return np.round(best_centers.astype(np.float32), 6).tolist()


def build_hybrid_sub_prototypes(data: dict, model: HandwareEmbeddingNet, device: torch.device) -> list[list[list[float]]]:
    """Construye sub-prototipos especializados por estilo sin mezclar promedios incompatibles:
    - Cada carácter: 3-4 sub-prototipos de letra manuscrita real + 2 de SERIF + 2 de SANS/PRINT.
    - _NOISE_: 10 sub-prototipos de ruido real de hojas + 6 de ruido sintético duro = 16.
    """
    classes = data["classes"]
    real_embs = extract_embeddings(model, data["real_tr_imgs"], device)
    serif_embs = extract_embeddings(model, data["serif_tr_imgs"], device)
    sh_embs = extract_embeddings(model, data["sans_hand_tr_imgs"], device)
    n_real_embs = extract_embeddings(model, data["noise_real_tr"], device)
    n_syn_embs = extract_embeddings(model, data["noise_syn_tr"], device)

    protos = []
    for c_idx, c_name in enumerate(classes):
        if c_name == "_NOISE_":
            n_protos = kmeans_unit(n_real_embs, k=10, seed=SEED) + kmeans_unit(n_syn_embs, k=10, seed=SEED)
            protos.append(n_protos)
            continue
        r_cls = real_embs[data["real_tr_lbls"] == c_idx]
        sf_cls = serif_embs[data["serif_tr_lbls"] == c_idx]
        sh_cls = sh_embs[data["sans_hand_tr_lbls"] == c_idx]

        is_digit = c_name in "0123456789"
        if is_digit:
            # Dígitos con 2 sub-prototipos reales compactos (evita que outliers numéricos roben O/G/A/S/U)
            k_real = 2
        else:
            k_real = 4 if len(r_cls) >= 28 else 3
        cls_protos = kmeans_unit(r_cls, k=k_real, seed=SEED)
        if len(sf_cls) > 0:
            # 3 sub-prototipos serif: fino clásico + serif bold + slab-serif pesado (evita promediar I fino con I slab-serif!)
            cls_protos.extend(kmeans_unit(sf_cls, k=3 if not is_digit else 2, seed=SEED))
        if len(sh_cls) > 0:
            # 2 sub-prototipos sans/print: regular + display/bold
            cls_protos.extend(kmeans_unit(sh_cls, k=2 if not is_digit else 1, seed=SEED))
        protos.append(cls_protos)
    return protos


def score_with_prototypes(embs: np.ndarray, protos: list[list[list[float]]]) -> np.ndarray:
    scores = np.empty((len(embs), len(protos)), dtype=np.float32)
    for c, plist in enumerate(protos):
        mat = np.array(plist, dtype=np.float32)
        scores[:, c] = (embs @ mat.T).max(axis=1)
    return scores


def compute_char_metrics(scores: np.ndarray, labels: np.ndarray, noise_idx: int, min_char_sim: float = 0.34) -> dict:
    # Evaluación exacta según app/engine.js: excluye _NOISE_ del ranking de caracteres + mide falsos _NOISE_
    char_scores = scores.copy()
    char_scores[:, noise_idx] = -999.0
    order = np.argsort(-char_scores, axis=1)
    best_char_sim = char_scores.max(axis=1)
    noise_sim = scores[:, noise_idx]
    false_noise = float(((noise_sim > best_char_sim + 0.04) | (best_char_sim < min_char_sim)).mean())
    # También métrica incluyendo _NOISE_ como clase 38 para comparación exacta con eval_report v2
    order_all = np.argsort(-scores, axis=1)
    return {
        "top1": float((order[:, 0] == labels).mean()),
        "top3": float(np.any(order[:, :3] == labels[:, None], axis=1).mean()),
        "top5": float(np.any(order[:, :5] == labels[:, None], axis=1).mean()),
        "top1_incl_noise": float((order_all[:, 0] == labels).mean()),
        "false_noise": false_noise,
        "preds": order[:, 0],
    }


def compute_noise_metrics(scores: np.ndarray, noise_idx: int, min_char_sim: float = 0.34) -> dict:
    char_scores = np.delete(scores, noise_idx, axis=1)
    best_char_sim = char_scores.max(axis=1)
    noise_sim = scores[:, noise_idx]
    argmax_acc = float((noise_sim > best_char_sim).mean())
    engine_acc = float(((noise_sim > best_char_sim + 0.04) | (best_char_sim < min_char_sim)).mean())
    return {"argmax": argmax_acc, "engine": engine_acc}


def save_prototypes_json(path: Path, classes: list[str], protos: list[list[list[float]]], emb_dim: int, image_size: int = 64) -> None:
    payload = {
        "version": 4 if image_size != 64 else 3,
        "imageSize": int(image_size),
        "embDim": emb_dim,
        "metric": "cosine_max_subprototype",
        "noiseClass": "_NOISE_",
        "minCharSim": 0.34,
        "classes": classes,
        "prototypes": {cls_name: protos[i] for i, cls_name in enumerate(classes)},
    }
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


@torch.no_grad()
def update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
    for b_ema, b in zip(ema_model.buffers(), model.buffers()):
        b_ema.data.copy_(b.data)


def build_batch_threaded(pool: ThreadPoolExecutor, images: np.ndarray, labels: np.ndarray, noise_idx: int, idxs: list[int]):
    def _one(i: int):
        lb = int(labels[i])
        return augment_glyph(images[i], is_noise=(lb == noise_idx)), lb

    pairs = list(pool.map(_one, idxs))
    xs = np.stack([p[0] for p in pairs], axis=0)[:, None, :, :]
    ys = np.array([p[1] for p in pairs], dtype=np.int64)
    return torch.from_numpy(xs), torch.from_numpy(ys)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    args = ap.parse_args()
    img_size = int(args.size)
    n_epochs = int(args.epochs)
    channels = (24, 52, 92, 128) if img_size >= 96 else CHANNELS

    set_seed(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    print(f"Device: {device} | image_size={img_size} | epochs={n_epochs}" + (f" ({torch.cuda.get_device_name(0)}, bf16={use_bf16})" if device.type == "cuda" else ""), flush=True)

    data = load_all_data(img_size=img_size)
    classes = data["classes"]
    noise_idx = data["noise_idx"]
    num_classes = len(classes)
    print(
        f"Clases: {num_classes} (37 chars + _NOISE_) | "
        f"Train -> real: {len(data['real_tr_lbls'])}, serif: {len(data['serif_tr_lbls'])}, "
        f"sans+hand: {len(data['sans_hand_tr_lbls'])}, noise: {len(data['noise_real_tr'])} real + {len(data['noise_syn_tr'])} syn | "
        f"Val -> real: {len(data['real_va_lbls'])}, unseen_serif: {len(data['unseen_va_lbls'])}, "
        f"sans_val: {len(data['synth_va_lbls'])}, noise_val: {len(data['noise_va_lbls'])}"
    )

    sampler = MultiSourcePKBatchSampler(
        data["train_lbls"],
        data["train_src"],
        noise_idx=noise_idx,
        classes=classes,
        p_char=P_CHAR_CLASSES,
        k_samples=K_SAMPLES,
        k_noise=K_NOISE,
        batches_per_epoch=BATCHES_PER_EPOCH,
    )
    aug_pool = ThreadPoolExecutor(max_workers=4)
    prefetch_pool = ThreadPoolExecutor(max_workers=1)

    model = HandwareEmbeddingNet(
        emb_dim=EMB_DIM,
        dropout=DROPOUT,
        channels=channels,
        blocks=BLOCKS,
        spatial_ch=SPATIAL_CH,
        input_size=img_size,
    ).to(device)
    ema_model = copy.deepcopy(model).to(device)
    ema_model.eval()

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parámetros de HandwareEmbeddingNet v3: {n_params:,}")

    cosface_loss = SubCenterCosFaceLoss(
        emb_dim=EMB_DIM,
        num_classes=num_classes,
        sub_centers=6,
        scale=15.0,
        margin=0.20,
        label_smoothing=0.07,
    ).to(device)
    triplet_loss = LocalPositiveTripletLoss(margin=0.26, noise_idx=noise_idx).to(device)

    optimizer = torch.optim.AdamW(
        list(model.parameters()) + list(cosface_loss.parameters()),
        lr=LR,
        weight_decay=WEIGHT_DECAY,
    )

    def lr_lambda(ep: int) -> float:
        if ep < WARMUP_EPOCHS:
            return float(ep + 1) / float(max(1, WARMUP_EPOCHS))
        progress = float(ep - WARMUP_EPOCHS) / float(max(1, n_epochs - WARMUP_EPOCHS))
        return 0.015 + 0.985 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_score = -1.0
    best_stats = None
    best_epoch = 0

    t0 = time.time()
    train_imgs = data["train_imgs"]
    train_lbls = data["train_lbls"]
    try:
        for epoch in range(1, n_epochs + 1):
            model.train()
            running_loss = 0.0
            batch_list = list(sampler)
            # Prefetch primer batch en hilo paralelo (OpenCV libera GIL)
            fut = prefetch_pool.submit(build_batch_threaded, aug_pool, train_imgs, train_lbls, noise_idx, batch_list[0])
            for bi in range(len(batch_list)):
                x_cpu, y_cpu = fut.result()
                if bi + 1 < len(batch_list):
                    fut = prefetch_pool.submit(build_batch_threaded, aug_pool, train_imgs, train_lbls, noise_idx, batch_list[bi + 1])
                x = x_cpu.to(device, non_blocking=True)
                y = y_cpu.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    emb = model(x)
                    loss = cosface_loss(emb, y) + 0.35 * triplet_loss(emb, y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()
                ema_d = min(EMA_DECAY, (1.0 + epoch * 10.0) / (10.0 + epoch * 10.0))
                update_ema(ema_model, model, ema_d)
                running_loss += float(loss.item())
            scheduler.step()

            if epoch == 1 or epoch % 4 == 0 or epoch >= n_epochs - 12:
                eval_net = ema_model if epoch >= 8 else model
                protos = build_hybrid_sub_prototypes(data, eval_net, device)

                real_va_e = extract_embeddings(eval_net, data["real_va_imgs"], device)
                stress_va_e = extract_embeddings(eval_net, data["stress_va_imgs"], device)
                unseen_va_e = extract_embeddings(eval_net, data["unseen_va_imgs"], device)
                synth_va_e = extract_embeddings(eval_net, data["synth_va_imgs"], device)
                noise_va_e = extract_embeddings(eval_net, data["noise_va_imgs"], device)

                m_real = compute_char_metrics(score_with_prototypes(real_va_e, protos), data["real_va_lbls"], noise_idx)
                m_stress = compute_char_metrics(score_with_prototypes(stress_va_e, protos), data["real_va_lbls"], noise_idx)
                m_unseen = compute_char_metrics(score_with_prototypes(unseen_va_e, protos), data["unseen_va_lbls"], noise_idx)
                m_synth = compute_char_metrics(score_with_prototypes(synth_va_e, protos), data["synth_va_lbls"], noise_idx)
                m_noise = compute_noise_metrics(score_with_prototypes(noise_va_e, protos), noise_idx)

                sel_score = (
                    1.15 * m_real["top1"]
                    + 0.45 * m_real["top3"]
                    + 0.40 * m_stress["top1"]
                    + 0.22 * m_unseen["top1"]
                    + 0.08 * m_synth["top1"]
                    + 0.14 * m_noise["engine"]
                    - 0.70 * m_real["false_noise"]
                    - 0.30 * m_unseen["false_noise"]
                )
                marker = ""
                if sel_score > best_score:
                    best_score = sel_score
                    best_epoch = epoch
                    best_stats = {
                        "real": m_real,
                        "stress": m_stress,
                        "unseen": m_unseen,
                        "synth": m_synth,
                        "noise": m_noise,
                    }
                    torch.save(
                        {
                            "arch": f"coord_se_maxpool_v7_{img_size}",
                            "image_size": img_size,
                            "state_dict": eval_net.state_dict(),
                            "classes": classes,
                            "emb_dim": EMB_DIM,
                            "channels": list(channels),
                            "blocks": list(BLOCKS),
                            "spatial_ch": SPATIAL_CH,
                            "dropout": DROPOUT,
                            "epoch": epoch,
                            "val_top1": m_real["top1"],
                            "val_top3": m_real["top3"],
                            "val_top5": m_real["top5"],
                            "val_stress_top1": m_stress["top1"],
                            "val_unseen_serif_top1": m_unseen["top1"],
                            "val_synth_top1": m_synth["top1"],
                            "val_noise_acc": m_noise["engine"],
                            "val_false_noise_real": m_real["false_noise"],
                            "split_seed": SEED,
                        },
                        BEST_CKPT,
                    )
                    save_prototypes_json(PROTOS_FILE, classes, protos, EMB_DIM, image_size=img_size)
                    marker = " *BEST*"

                if epoch % 8 == 0 or epoch == 1 or marker:
                    el = time.time() - t0
                    print(
                        f"Ep {epoch:03d}/{n_epochs} [{el:5.1f}s] | loss={running_loss/BATCHES_PER_EPOCH:.4f} | "
                        f"REAL={m_real['top1']*100:.2f}% (T3={m_real['top3']*100:.1f}%, fn={m_real['false_noise']*100:.1f}%) | "
                        f"STRESS={m_stress['top1']*100:.1f}% | SERIF*={m_unseen['top1']*100:.1f}% | "
                        f"NOISE={m_noise['engine']*100:.1f}%{marker}",
                        flush=True,
                    )
    finally:
        prefetch_pool.shutdown(wait=False)
        aug_pool.shutdown(wait=False)

    total_time = time.time() - t0
    print(f"\nEntrenamiento v3 listo en {total_time:.1f}s. Mejor época: {best_epoch}")
    br = best_stats["real"]
    bs = best_stats["stress"]
    bu = best_stats["unseen"]
    by = best_stats["synth"]
    bn = best_stats["noise"]
    print(
        f"REAL val         -> Top-1: {br['top1']*100:.2f}% | Top-3: {br['top3']*100:.2f}% | Top-5: {br['top5']*100:.2f}% | FalseNoise: {br['false_noise']*100:.2f}%"
    )
    print(
        f"REAL STRESS val  -> Top-1: {bs['top1']*100:.2f}% | Top-3: {bs['top3']*100:.2f}% | FalseNoise: {bs['false_noise']*100:.2f}%"
    )
    print(
        f"UNSEEN SERIF val -> Top-1: {bu['top1']*100:.2f}% | Top-3: {bu['top3']*100:.2f}% | FalseNoise: {bu['false_noise']*100:.2f}%"
    )
    print(
        f"SANS val         -> Top-1: {by['top1']*100:.2f}% | NOISE reject (engine.js): {bn['engine']*100:.2f}% (argmax: {bn['argmax']*100:.2f}%)"
    )

    preds = br["preds"]
    conf_pairs = Counter()
    for t_i, p_i in zip(data["real_va_lbls"], preds):
        if t_i != p_i:
            conf_pairs[(classes[int(t_i)], classes[int(p_i)])] += 1

    report = {
        "version": 7 if img_size >= 96 else 6,
        "arch": f"coord_se_maxpool_v7_{img_size}",
        "image_size": img_size,
        "emb_dim": EMB_DIM,
        "best_epoch": best_epoch,
        "num_classes": num_classes,
        "params": int(n_params),
        "training_seconds": round(total_time, 1),
        "val_top1": round(br["top1"], 4),
        "val_top3": round(br["top3"], 4),
        "val_top5": round(br["top5"], 4),
        "val_top1_incl_noise": round(br["top1_incl_noise"], 4),
        "val_false_noise_real": round(br["false_noise"], 4),
        "val_stress_top1": round(bs["top1"], 4),
        "val_stress_top3": round(bs["top3"], 4),
        "val_unseen_serif_top1": round(bu["top1"], 4),
        "val_unseen_serif_top3": round(bu["top3"], 4),
        "val_synth_top1": round(by["top1"], 4),
        "val_noise_acc": round(bn["engine"], 4),
        "val_noise_argmax": round(bn["argmax"], 4),
        "top_confusions": [{"true": a, "pred": b, "count": cnt} for (a, b), cnt in conf_pairs.most_common(12)],
    }
    REPORT_FILE.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Reporte guardado en {REPORT_FILE}")


if __name__ == "__main__":
    main()
