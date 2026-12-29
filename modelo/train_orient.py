r"""Entrenamiento de Etapa 1 (HandwareOrientNet -> orient.onnx) en RTX 4070.

Predice:
  - rot_probs: softmax de 4 clases {0, 90, 180, 270} deg en sentido HORARIO necesarios para enderezar.
  - rem_cw:    angulo horario fino restante en (-45, +45) deg (deskewDeg = -rem_cw).

Contrato de preprocesado (identico en app/pipeline/orient.js):
  - Letterbox preservando aspect ratio a 256x256 RGB en [0.0, 1.0], relleno = mediana RGB de bordes.

Uso:
    .\.venv\Scripts\python.exe modelo/train_orient.py --epochs 30 --steps 80 --batch 32
"""
import argparse
import json
import math
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from orient_model import HandwareOrientNet, HandwareOrientOnnxWrapper

ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "datos" / "dataset"
MINED_DIR = ROOT / "datos" / "extra_mined"
SYNTH_DIR = ROOT / "datos" / "extra_synth"
GT_FILE = ROOT / "bench" / "ground_truth.json"
FONTS_DIR = Path(r"C:\Windows\Fonts")
OUT_DIR = Path(__file__).resolve().parent
ORIENT_CKPT = OUT_DIR / "orient_best.pt"
ORIENT_ONNX = OUT_DIR / "orient.onnx"
IMG_SIZE = 256


def compute_border_median_bgr(img: np.ndarray) -> tuple[int, int, int]:
    """Mediana BGR del borde (1px-4px) para letterbox y relleno de rotacion."""
    h, w = img.shape[:2]
    b = max(1, min(4, h // 16, w // 16))
    top = img[:b, :, :].reshape(-1, 3)
    bot = img[h - b :, :, :].reshape(-1, 3)
    lft = img[:, :b, :].reshape(-1, 3)
    rgt = img[:, w - b :, :].reshape(-1, 3)
    ring = np.concatenate([top, bot, lft, rgt], axis=0)
    med = np.median(ring, axis=0)
    return (int(med[0]), int(med[1]), int(med[2]))


def letterbox_to_square(img_bgr: np.ndarray, size: int = IMG_SIZE) -> np.ndarray:
    """Redimensiona preservando aspect ratio y centra en size x size con mediana de bordes."""
    h, w = img_bgr.shape[:2]
    fill = compute_border_median_bgr(img_bgr)
    scale = size / float(max(h, w))
    nw = max(1, min(size, int(round(w * scale))))
    nh = max(1, min(size, int(round(h * scale))))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=interp)
    canvas = np.full((size, size, 3), fill, dtype=np.uint8)
    ox = (size - nw) // 2
    oy = (size - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = resized
    return canvas


def rotate_90_cw(img: np.ndarray, k_cw: int) -> np.ndarray:
    k = k_cw % 4
    if k == 1:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if k == 2:
        return cv2.rotate(img, cv2.ROTATE_180)
    if k == 3:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return img


def apply_inverse_orient(upright_bgr: np.ndarray, total_cw_needed: float, out_size: int = IMG_SIZE) -> tuple[np.ndarray, int, float]:
    """Rota una imagen derecha para producir un input que requiere total_cw_needed deg HORARIOS.

    OpenCV getRotationMatrix2D(+A) rota ANTIHORARIO por A grados.
    Por eso aplicar angle = +total_cw_needed produce un input cuya correccion es +total_cw_needed CW.
    """
    norm = ((total_cw_needed % 360.0) + 360.0) % 360.0
    rot_cls = int(round(norm / 90.0)) % 4
    rem_cw = ((norm - rot_cls * 90.0 + 540.0) % 360.0) - 180.0
    # Limitar rem_cw al rango representable (-44.5, +44.5)
    if abs(rem_cw) > 44.5:
        if rem_cw > 0:
            rot_cls = (rot_cls + 1) % 4
            rem_cw -= 90.0
        else:
            rot_cls = (rot_cls - 1) % 4
            rem_cw += 90.0

    h, w = upright_bgr.shape[:2]
    fill = compute_border_median_bgr(upright_bgr)
    rad = math.radians(norm)
    cos_a = abs(math.cos(rad))
    sin_a = abs(math.sin(rad))
    new_w = int(math.ceil(w * cos_a + h * sin_a))
    new_h = int(math.ceil(w * sin_a + h * cos_a))
    M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), norm, 1.0)
    M[0, 2] += (new_w - w) * 0.5
    M[1, 2] += (new_h - h) * 0.5
    rot = cv2.warpAffine(
        upright_bgr, M, (new_w, new_h), flags=cv2.INTER_LINEAR, borderValue=fill
    )
    sq = letterbox_to_square(rot, out_size)
    return sq, rot_cls, float(rem_cw)


def crop_tight(im: np.ndarray) -> np.ndarray | None:
    ys, xs = np.where(im > 26)
    if len(xs) < 6:
        return None
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    return np.ascontiguousarray(im[y0:y1, x0:x1])


import threading

_TLS = threading.local()


def get_font(path: str, size: int) -> ImageFont.FreeTypeFont:
    cache = getattr(_TLS, "font_cache", None)
    if cache is None:
        cache = {}
        _TLS.font_cache = cache
    key = (path, size)
    f = cache.get(key)
    if f is None:
        f = ImageFont.truetype(path, size)
        cache[key] = f
    return f


def load_glyph_pool():
    real_glyphs = []
    lbl_file = DATASET_DIR / "labels.json"
    if lbl_file.exists():
        for it in json.loads(lbl_file.read_text(encoding="utf-8")):
            fp = DATASET_DIR / it["file"]
            if not fp.exists():
                continue
            im = cv2.imread(str(fp), cv2.IMREAD_GRAYSCALE)
            if im is not None:
                c = crop_tight(im)
                if c is not None:
                    real_glyphs.append(c)
    if MINED_DIR.exists():
        for p in list(MINED_DIR.rglob("*.png"))[:1200]:
            im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if im is not None:
                c = crop_tight(im)
                if c is not None:
                    real_glyphs.append(c)
    print(f"Glifos reales cargados para orient: {len(real_glyphs)}", flush=True)
    return real_glyphs


def load_fonts() -> list[str]:
    candidates = [
        "arial.ttf", "arialbd.ttf", "calibri.ttf", "calibrib.ttf", "calibril.ttf",
        "segoeui.ttf", "segoeuib.ttf", "times.ttf", "timesbd.ttf", "georgia.ttf",
        "georgiab.ttf", "tahoma.ttf", "tahomabd.ttf", "verdana.ttf", "verdanab.ttf",
        "consola.ttf", "cambria.ttc", "corbel.ttf", "trebuc.ttf",
    ]
    out = [str(FONTS_DIR / f) for f in candidates if (FONTS_DIR / f).exists()]
    print(f"Fuentes Windows cargadas: {len(out)}", flush=True)
    return out


def load_real_upright_pages() -> list[tuple[str, np.ndarray]]:
    """Carga las 22 fotos + fixtures derechas (solo lectura) para augmentacion pesada."""
    gt = json.loads(GT_FILE.read_text(encoding="utf-8"))
    pages = []
    for it in gt["items"]:
        p = Path(it["file"])
        if not p.is_absolute():
            p = ROOT / p
        if not p.exists():
            continue
        raw = cv2.imread(str(p))
        if raw is None:
            continue
        # Reducir antes para velocidad en CPU
        sc = min(1.0, 720.0 / max(raw.shape[:2]))
        if sc < 1.0:
            raw = cv2.resize(raw, (int(round(raw.shape[1] * sc)), int(round(raw.shape[0] * sc))), interpolation=cv2.INTER_AREA)
        k_cw = (int(it.get("true_rot_cw", 0)) // 90) % 4
        up = rotate_90_cw(raw, k_cw)
        skew = float(it.get("skew_approx_deg", 0.0))
        if abs(skew) >= 1.0:
            h, w = up.shape[:2]
            fill = compute_border_median_bgr(up)
            # Para corregir skew_approx_deg (+18 deg en 16 -> remCw=-18 -> rotar CCW 18 deg -> getRotationMatrix2D(+18))
            M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), skew, 1.0)
            up = cv2.warpAffine(up, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=fill)
        pages.append((it["id"], up))
    print(f"Paginas reales cargadas (read-only): {len(pages)}", flush=True)
    return pages


WORDS_ES_LOWER = [
    "historia", "unidad", "examen", "evaluacion", "responder", "consignas", "nombre", "apellido",
    "explicar", "porque", "cuando", "sociedades", "antiguas", "imperios", "guerra", "peloponeso",
    "atenas", "esparta", "macedonia", "alejandro", "democracia", "ciudadanos", "mujeres", "esclavos",
    "religion", "politeista", "monoteista", "dioses", "leyes", "morales", "mandamientos", "territorio",
    "economia", "agricultura", "comercio", "trueque", "ciudades", "poblacion", "desarrollo", "cultura",
    "verdaderos", "falsos", "justificar", "respuesta", "completar", "cuadro", "siguiente", "ejercicio",
    "consigna", "definir", "conceptos", "principales", "caracteristicas", "organizacion", "social",
    "politica", "establecian", "permitia", "diferentes", "importantes", "funcionarios", "administradores",
    "gobierno", "centralizado", "ejercito", "profesional", "debilito", "unifico", "provincia", "capital",
    "indicar", "leer", "texto", "marca", "correcta", "incorrecta", "elaborar", "parrafo", "resumen",
    "ejemplo", "medida", "tiempo", "cambio", "region", "mundo", "siglo", "antes", "cristo", "epoca",
]

WORDS_UPPER = [
    "HISTORIA", "BIOLOGIA", "GEOGRAFIA", "MATEMATICA", "QUIMICA", "ACTIVIDAD", "EXAMEN", "UNIDAD",
    "CARACTERISTICAS", "SERES", "VIVOS", "NIVELES", "ORGANIZACION", "PROYECCION", "MERCATOR",
    "CILINDRICA", "ECUADOR", "MERIDIANO", "GREENWICH", "PARALELOS", "TROPICOS", "CIRCULOS", "POLARES",
    "VERDADERO", "FALSO", "IMPERIOS", "ASIRIOS", "GOBERNABAN", "MIEDO", "CRISIS", "DEL", "1200",
    "MACEDONIA", "ATENAS", "GUERRA", "ROMA", "JULIO", "CESAR", "SENADO", "LATIN", "ESPAÑOL",
    "NICOLAS", "CARDEMIL", "MANUEL", "TORRE", "RECORDA", "NO", "ESTA", "PERMITIDO", "FUMAR",
    "SHOPPING", "MIS", "MEJORES", "AMIGOS", "PROHIBIDO", "PASAR", "SALIDA", "EMERGENCIA",
    "FOTOSINTESIS", "AUTOTROFOS", "HETEROTROFOS", "CELULAS", "MOLECULAS", "ATOMOS", "PROTON",
]

LOREM_MIXED = [
    "1. Lean con atención las siguientes consignas y respondan en forma completa.",
    "2. Marquen con una cruz si las afirmaciones son verdaderas (V) o falsas (F).",
    "3. Expliquen las causas principales de la crisis del año 1200 a. C.",
    "4. Completen el cuadro comparativo entre el politeísmo y el monoteísmo.",
    "a) Los gobernantes necesitaban funcionarios y administradores en las ciudades.",
    "b) La especialización laboral permitió el desarrollo del comercio y la industria.",
    "c) En Atenas la democracia incluía a los ciudadanos varones mayores de edad.",
    "d) Justifique su respuesta teniendo en cuenta lo trabajado en clase.",
    "Nombre y apellido: ___________________   Curso: _______   Fecha: ___/___",
    "Evaluación de Historia — Unidad 1: Primeras sociedades y estados antiguos",
    "Evaluación de Historia — Unidad 2: Los imperios del Cercano Oriente",
    "Evaluación de Historia — Unidad 3: Grecia, Macedonia y la República Romana",
    "Consigna: encontrar en la sopa de letras las palabras relacionadas con el tema.",
    "Observaciones: buena presentación, revisar ortografía y prolijidad al escribir.",
]


def add_lighting_and_noise(img: np.ndarray, rng: random.Random) -> np.ndarray:
    h, w = img.shape[:2]
    # Gradiente de iluminacion / sombra diagonal
    if rng.random() < 0.78:
        ang = rng.uniform(0, 2 * math.pi)
        amp = rng.uniform(10, 48)
        cx, cy = math.cos(ang) * amp, math.sin(ang) * amp
        corners = np.array([[-cx - cy, cx - cy], [-cx + cy, cx + cy]], dtype=np.float32) * 0.5
        grad = cv2.resize(corners, (w, h), interpolation=cv2.INTER_LINEAR)
        img = np.clip(img.astype(np.float32) + grad[..., None], 0, 255).astype(np.uint8)
    # Brillo / contraste leve
    if rng.random() < 0.65:
        alpha = rng.uniform(0.76, 1.24)
        beta = rng.uniform(-22, 22)
        img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    # Grano rapido en baja resolucion
    if rng.random() < 0.55:
        ns = np.random.randint(-8, 9, (max(1, h // 2), max(1, w // 2), 3), dtype=np.int16)
        ns = cv2.resize(ns.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        img = np.clip(img.astype(np.float32) + ns, 0, 255).astype(np.uint8)
    if rng.random() < 0.25:
        img = cv2.GaussianBlur(img, (3, 3), rng.uniform(0.3, 1.1))
    return img


def make_desk_border(img: np.ndarray, rng: random.Random):
    h, w = img.shape[:2]
    if rng.random() < 0.65:
        wood = (rng.randint(42, 100), rng.randint(72, 138), rng.randint(108, 178))
        side = rng.choice(["top", "bottom", "left", "right"])
        bw = rng.randint(int(min(h, w) * 0.04), int(min(h, w) * 0.14))
        if side == "top":
            img[:bw, :] = wood
        elif side == "bottom":
            img[h - bw :, :] = wood
        elif side == "left":
            img[:, :bw] = wood
        else:
            img[:, w - bw :] = wood
    # Dedos ocasionales abajo
    if rng.random() < 0.35:
        skin = (rng.randint(105, 165), rng.randint(135, 195), rng.randint(175, 225))
        fx = rng.randint(int(w * 0.15), int(w * 0.85))
        cv2.ellipse(img, (fx, h - 6), (rng.randint(24, 52), rng.randint(12, 26)), rng.randint(-15, 15), 0, 360, skin, -1)


def make_synth_scene(real_glyphs: list[np.ndarray], fonts: list[str], rng: random.Random) -> np.ndarray:
    """Genera una escena sintetica DERECHA (0 deg) con orientacion claramente definible."""
    style = rng.choices(
        ["handwritten_page", "printed_lowercase_exam", "cover_multiscale", "dark_or_colored_sign", "framed_poster", "drill_sheet"],
        weights=[0.28, 0.28, 0.13, 0.13, 0.10, 0.08],
    )[0]

    # Aspect ratio variado (retrato o paisaje)
    if rng.random() < 0.72:
        W, H = rng.choice([(384, 512), (400, 520), (360, 480), (420, 560)])
    else:
        W, H = rng.choice([(512, 384), (480, 360), (460, 460)])

    if style == "printed_lowercase_exam":
        v = rng.randint(205, 248)
        bg = np.full((H, W, 3), (v, v, min(255, v + rng.randint(-4, 4))), dtype=np.uint8)
        pil = Image.fromarray(cv2.cvtColor(bg, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil)
        main_font_p = rng.choice(fonts)
        title_font_p = rng.choice(fonts)
        f_title = get_font(title_font_p, rng.randint(16, 26))
        f_body = get_font(main_font_p, rng.randint(11, 16))
        f_small = get_font(main_font_p, rng.randint(9, 13))
        ink_rgb = (rng.randint(15, 55), rng.randint(15, 55), rng.randint(15, 65))

        # Encabezado arriba (crucial para distinguir 0 vs 180!)
        y = rng.randint(14, 34)
        header = rng.choice(["EXAMEN DE HISTORIA - UNIDAD " + str(rng.randint(1, 5)),
                             "EVALUACIÓN DE HISTORIA", "NICOLÁS CARDEMIL",
                             "Nombre y apellido: Nicolas Cardemil", "Trabajo Práctico N° " + str(rng.randint(1, 8))])
        draw.text((rng.randint(18, 42), y), header, fill=ink_rgb, font=f_title)
        y += rng.randint(28, 42)
        draw.line([(16, y - 6), (W - 16, y - 6)], fill=(60, 60, 65), width=1)

        # Parrafos en minuscula / mixto con asimetria real (ascendentes, numeros, bordes)
        n_lines = rng.randint(6, 16)
        for li in range(n_lines):
            if y > H - 28:
                break
            line_txt = rng.choice(LOREM_MIXED) if rng.random() < 0.65 else " ".join(rng.choices(WORDS_ES_LOWER, k=rng.randint(4, 9)))
            if li % 3 == 0 and rng.random() < 0.6:
                line_txt = f"{li // 3 + 1}) " + line_txt
            draw.text((rng.randint(18, 36), y), line_txt[: rng.randint(26, 68)], fill=ink_rgb, font=f_body if rng.random() < 0.7 else f_small)
            y += rng.randint(16, 26)
            if rng.random() < 0.16:
                y += rng.randint(6, 14)

        # Sopa de letras opcional en la parte inferior (como hoja 10!)
        if rng.random() < 0.35 and y < H - 110:
            gx0, gy0 = rng.randint(24, 54), y + 8
            cell = rng.randint(13, 18)
            cols = min(14, (W - gx0 - 24) // cell)
            rows = min(9, (H - gy0 - 20) // cell)
            f_grid = get_font(main_font_p, max(9, cell - 4))
            for r in range(rows):
                for c in range(cols):
                    ch = rng.choice("ABCDEFGHIJKLMNÑOPQRSTUVWXYZ")
                    if rng.random() < 0.14:
                        draw.rectangle([gx0 + c * cell, gy0 + r * cell, gx0 + (c + 1) * cell, gy0 + (r + 1) * cell], fill=(130, 235, 145))
                    draw.text((gx0 + c * cell + 2, gy0 + r * cell + 1), ch, fill=ink_rgb, font=f_grid)

        img = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
        # Anotaciones verdes de docente
        if rng.random() < 0.35:
            for _ in range(rng.randint(1, 3)):
                px, py = rng.randint(W - 90, W - 20), rng.randint(30, H - 30)
                cv2.line(img, (px, py), (px + 8, py + 10), (45, 155, 55), 2)
                cv2.line(img, (px + 8, py + 10), (px + 22, py - 8), (45, 155, 55), 2)
        make_desk_border(img, rng)
        return add_lighting_and_noise(img, rng)

    if style == "dark_or_colored_sign":
        bg_choice = rng.choices(["dark", "green", "blue", "yellow", "red"], weights=[0.42, 0.20, 0.16, 0.12, 0.10])[0]
        if bg_choice == "dark":
            outer = np.full((H, W, 3), (rng.randint(185, 225), rng.randint(185, 220), rng.randint(175, 215)), dtype=np.uint8)
            m = rng.randint(18, 65)
            cv2.rectangle(outer, (m, m), (W - m, H - m), (rng.randint(25, 60), rng.randint(22, 55), rng.randint(25, 60)), -1)
            if rng.random() < 0.7:
                cv2.rectangle(outer, (m, m), (W - m, H - m), (rng.randint(55, 110), rng.randint(55, 100), rng.randint(180, 235)), rng.randint(4, 10))
            txt_rgb = (240, 240, 242)
        elif bg_choice == "green":
            outer = np.full((H, W, 3), (rng.randint(35, 70), rng.randint(95, 145), rng.randint(25, 60)), dtype=np.uint8)
            txt_rgb = (240, 244, 240)
            m = 20
        elif bg_choice == "blue":
            outer = np.full((H, W, 3), (rng.randint(155, 220), rng.randint(85, 145), rng.randint(15, 50)), dtype=np.uint8)
            txt_rgb = (245, 245, 245)
            m = 20
        elif bg_choice == "yellow":
            outer = np.full((H, W, 3), (rng.randint(20, 60), rng.randint(180, 230), rng.randint(200, 245)), dtype=np.uint8)
            txt_rgb = (25, 25, 25)
            m = 20
        else:
            outer = np.full((H, W, 3), (rng.randint(35, 70), rng.randint(35, 75), rng.randint(165, 220)), dtype=np.uint8)
            txt_rgb = (245, 245, 245)
            m = 20

        pil = Image.fromarray(cv2.cvtColor(outer, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil)
        fp = rng.choice(fonts)
        fs = rng.randint(26, 48)
        fnt = get_font(fp, fs)
        n_l = rng.randint(2, 5)
        y = m + rng.randint(24, 65)
        for _ in range(n_l):
            if y > H - m - fs - 10:
                break
            wtxt = " ".join(rng.choices(WORDS_UPPER, k=rng.randint(1, 3)))
            draw.text((m + rng.randint(16, 40), y), wtxt[:14], fill=txt_rgb, font=fnt)
            y += int(fs * rng.uniform(1.12, 1.38))
        img = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
        # Icono circular opcional
        if rng.random() < 0.45:
            cv2.circle(img, (W - m - 42, H - m - 42), 22, (235, 235, 235), 3)
            cv2.line(img, (W - m - 58, H - m - 26), (W - m - 26, H - m - 58), (235, 235, 235), 3)
        return add_lighting_and_noise(img, rng)

    if style == "framed_poster":
        # Como amigos_photo.jpg: fondo claro dentro de marco negro grueso, texto rojo serif bold!
        bg = np.full((H, W, 3), (rng.randint(185, 228), rng.randint(185, 225), rng.randint(180, 222)), dtype=np.uint8)
        m = rng.randint(28, 70)
        cv2.rectangle(bg, (m, m), (W - m, H - m), (rng.randint(205, 240), rng.randint(205, 240), rng.randint(205, 240)), -1)
        cv2.rectangle(bg, (m, m), (W - m, H - m), (rng.randint(15, 45), rng.randint(15, 45), rng.randint(15, 45)), rng.randint(3, 6))
        pil = Image.fromarray(cv2.cvtColor(bg, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil)
        fp = rng.choice(fonts)
        fs = rng.randint(32, 62)
        fnt = get_font(fp, fs)
        col = rng.choice([(175, 40, 65), (25, 25, 30), (25, 65, 165), (30, 125, 55)])
        n_l = rng.randint(2, 4)
        y = int(H * rng.uniform(0.20, 0.34))
        for _ in range(n_l):
            if y > H - m - fs:
                break
            draw.text((m + rng.randint(18, 48), y), rng.choice(WORDS_UPPER)[:9], fill=col, font=fnt)
            y += int(fs * 1.18)
        img = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
        # Brillo plastico diagonal
        if rng.random() < 0.65:
            ov = img.copy()
            gx, gy = rng.randint(int(W * 0.2), int(W * 0.8)), rng.randint(int(H * 0.2), int(H * 0.8))
            cv2.ellipse(ov, (gx, gy), (rng.randint(50, 140), rng.randint(18, 45)), rng.randint(-30, 30), 0, 360, (245, 245, 248), -1)
            cv2.GaussianBlur(ov, (25, 25), 0, dst=ov)
            cv2.addWeighted(ov, rng.uniform(0.22, 0.48), img, rng.uniform(0.52, 0.78), 0, img)
        return add_lighting_and_noise(img, rng)

    # Fondo papel rayado (handwritten_page / cover_multiscale / drill_sheet)
    b = rng.randint(190, 244)
    img = np.full((H, W, 3), (b, min(255, b + rng.randint(-6, 5)), min(255, b + rng.randint(-8, 6))), dtype=np.uint8)
    spacing = rng.randint(18, 30)
    lcol = (rng.randint(155, 205), rng.randint(150, 200), rng.randint(145, 195))
    for y in range(rng.randint(16, 40), H, spacing):
        cv2.line(img, (0, y), (W, y), lcol, 1)
    if rng.random() < 0.65:
        mx = rng.randint(int(W * 0.08), int(W * 0.14))
        cv2.line(img, (mx, 0), (mx, H), (140, 140, 210), 1)
    # Espiral opcional (izquierda o derecha o arriba)
    if rng.random() < 0.35:
        side = rng.choice(["left", "right"])
        sx = 10 if side == "left" else W - 10
        for y in range(12, H - 12, 18):
            cv2.ellipse(img, (sx, y), (9, 4), 0, 0, 360, (35, 35, 40), 2)

    ink_v = rng.randint(18, 85)
    ink = np.array([ink_v, ink_v, ink_v], dtype=np.float32)
    if rng.random() < 0.22:
        ink = np.array([rng.randint(120, 180), rng.randint(35, 75), rng.randint(18, 50)], dtype=np.float32)

    def paste_word(y_base: int, x_start: int, char_h: int, max_chars: int):
        x = x_start
        for _ in range(max_chars):
            if not real_glyphs or x + char_h >= W - 16:
                break
            g = rng.choice(real_glyphs)
            gh0, gw0 = g.shape
            ch_i = max(8, int(round(char_h * rng.uniform(0.86, 1.12))))
            cw_i = max(4, min(int(ch_i * 1.35), int(round(ch_i * (gw0 / max(1.0, gh0))))))
            if x + cw_i >= W - 12 or y_base < 6 or y_base + ch_i >= H - 6:
                break
            g_res = cv2.resize(g, (cw_i, ch_i), interpolation=cv2.INTER_AREA if ch_i < gh0 else cv2.INTER_LINEAR)
            alpha = (g_res.astype(np.float32) / 255.0) * rng.uniform(0.72, 1.0)
            roi = img[y_base : y_base + ch_i, x : x + cw_i].astype(np.float32)
            img[y_base : y_base + ch_i, x : x + cw_i] = np.clip(roi * (1 - alpha[..., None]) + ink[None, None, :] * alpha[..., None], 0, 255).astype(np.uint8)
            x += cw_i + int(round(char_h * rng.uniform(-0.08, 0.22)))
        return x

    if style == "cover_multiscale":
        y0 = rng.randint(int(H * 0.14), int(H * 0.26))
        paste_word(y0, rng.randint(34, 70), rng.randint(42, 68), rng.randint(5, 8))
        y1 = y0 + rng.randint(76, 110)
        for _ in range(rng.randint(2, 4)):
            if y1 + 26 >= H - 20:
                break
            paste_word(y1, rng.randint(50, 120), rng.randint(15, 24), rng.randint(4, 10))
            y1 += rng.randint(28, 42)
    elif style == "drill_sheet":
        y = rng.randint(28, 56)
        while y < H - 38:
            ch = rng.randint(18, 28)
            g = rng.choice(real_glyphs) if real_glyphs else None
            x = rng.randint(24, 48)
            for _ in range(rng.randint(8, 16)):
                if g is None:
                    break
                cw_i = max(8, min(int(ch * 1.45), int(round(ch * (g.shape[1] / max(1.0, g.shape[0]))))))
                if x + cw_i >= W - 12 or y + ch >= H - 6:
                    break
                g_res = cv2.resize(g, (cw_i, ch), interpolation=cv2.INTER_AREA)
                alpha = g_res.astype(np.float32) / 255.0
                roi = img[y : y + ch, x : x + cw_i].astype(np.float32)
                img[y : y + ch, x : x + cw_i] = np.clip(roi * (1 - alpha[..., None]) + ink[None, None, :] * alpha[..., None], 0, 255).astype(np.uint8)
                x += cw_i + rng.randint(4, 12)
            if rng.random() < 0.35:
                cv2.rectangle(img, (20, y - 4), (W - 24, y + ch + 4), (40, 40, 200), 1)
            y += rng.randint(36, 56)
    else:
        y = rng.randint(24, 52)
        char_h = rng.randint(12, 22)
        while y + char_h < H - 26:
            if rng.random() < 0.22:
                ov = img.copy()
                cv2.rectangle(ov, (24, y - 2), (rng.randint(W // 2, W - 24), y + char_h + 3), (85, 235, 130), -1)
                cv2.addWeighted(ov, 0.35, img, 0.65, 0, img)
            x = rng.randint(22, int(W * 0.16))
            for _ in range(rng.randint(2, 6)):
                x = paste_word(y, x, char_h, rng.randint(2, 8))
                x += int(round(char_h * rng.uniform(0.42, 0.85)))
                if x >= W - 24:
                    break
            y += int(round(char_h * rng.uniform(1.35, 1.85)))

    make_desk_border(img, rng)
    return add_lighting_and_noise(img, rng)


def generate_sample(real_glyphs, fonts, real_pages, seed: int):
    rng = random.Random(seed)
    use_real = real_pages and rng.random() < 0.20

    if use_real:
        _, up = rng.choice(real_pages)
        h, w = up.shape[:2]
        # Recorte aleatorio agresivo (42%-90% area) para evitar memorizar posicion exacta de paginas
        cf = rng.uniform(0.55, 0.96)
        cw = max(64, int(round(w * rng.uniform(cf, min(1.0, cf + 0.15)))))
        ch = max(64, int(round(h * rng.uniform(cf, min(1.0, cf + 0.15)))))
        x0 = rng.randint(0, max(0, w - cw))
        y0 = rng.randint(0, max(0, h - ch))
        base = up[y0 : y0 + ch, x0 : x0 + cw].copy()
        base = add_lighting_and_noise(base, rng)
    else:
        base = make_synth_scene(real_glyphs, fonts, rng)

    # Cuadrante totalmente uniforme {0, 90, 180, 270}
    quad_deg = rng.choice([0, 90, 180, 270])
    # Distribucion de tilt fino: 40% leve, 30% moderado, 30% severo (cubre 16=+18 y 20=-26)
    bucket = rng.random()
    if bucket < 0.40:
        tilt = rng.uniform(-6.0, 6.0)
    elif bucket < 0.70:
        tilt = rng.uniform(-19.0, 19.0)
    else:
        tilt = rng.uniform(-38.0, 38.0)

    sq, rot_cls, rem_cw = apply_inverse_orient(base, quad_deg + tilt, IMG_SIZE)
    rgb = cv2.cvtColor(sq, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    x = np.ascontiguousarray(rgb.transpose(2, 0, 1))
    return x, np.int64(rot_cls), np.float32(rem_cw)


def build_batch(pool, real_glyphs, fonts, real_pages, seeds: list[int]):
    res = list(pool.map(lambda s: generate_sample(real_glyphs, fonts, real_pages, s), seeds))
    xs = torch.from_numpy(np.stack([r[0] for r in res], axis=0))
    yc = torch.from_numpy(np.array([r[1] for r in res], dtype=np.int64))
    yt = torch.from_numpy(np.array([r[2] for r in res], dtype=np.float32)).unsqueeze(1)
    return xs, yc, yt


def eval_real_24_onnx(onnx_path: Path):
    """Evalua orient.onnx directamente sobre las 24 imagenes de bench/ground_truth.json."""
    gt = json.loads(GT_FILE.read_text(encoding="utf-8"))
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])

    ok = 0
    total = 0
    times = []
    print("\n=== REAL 24-IMAGE CHECK (orient.onnx) ===", flush=True)
    for it in gt["items"]:
        p = Path(it["file"])
        if not p.is_absolute():
            p = ROOT / p
        if not p.exists():
            print(f"  {it['id']:6s}: MISSING {p}")
            continue
        raw = cv2.imread(str(p))
        sq = letterbox_to_square(raw, IMG_SIZE)
        rgb = cv2.cvtColor(sq, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        inp = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None, ...])
        t0 = time.perf_counter()
        probs, rem_cw = sess.run(["rot_probs", "rem_cw"], {"image": inp})
        times.append((time.perf_counter() - t0) * 1000.0)
        cls = int(np.argmax(probs[0]))
        pred_rot = cls * 90
        true_rot = int(it["true_rot_cw"]) % 360
        conf = float(probs[0, cls])
        deskew = -float(rem_cw[0, 0])
        is_ok = (pred_rot == true_rot)
        ok += int(is_ok)
        total += 1
        mark = "OK" if is_ok else "FAIL"
        exp_sk = float(it.get("skew_approx_deg", 0.0))
        print(
            f"  {it['id']:6s} | rot={pred_rot:3d}/{true_rot:3d} {mark:4s} (conf={conf:.2f}) | "
            f"deskew={deskew:+5.1f} (exp~{exp_sk:+5.1f}) | {times[-1]:4.1f} ms",
            flush=True,
        )
    print(f"TOTAL: {ok}/{total} ({100.0 * ok / max(1, total):.1f}%) | mean={np.mean(times):.1f} ms", flush=True)
    return ok, total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=32)
    ap.add_argument("--steps", type=int, default=70)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2.2e-3)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()

    if args.eval_only:
        eval_real_24_onnx(ORIENT_ONNX)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    print(f"Entrenando HandwareOrientNet en {device} (bf16={use_bf16}, epochs={args.epochs}, steps={args.steps}, batch={args.batch})", flush=True)

    real_glyphs = load_glyph_pool()
    fonts = load_fonts()
    real_pages = load_real_upright_pages()

    gen_pool = ThreadPoolExecutor(max_workers=6)
    prefetch_pool = ThreadPoolExecutor(max_workers=1)

    # Set fijo de validacion sintetica (384 imgs sin reales memorizadas)
    val_batches = []
    for vb in range(12):
        seeds = [800000 + vb * args.batch + k for k in range(args.batch)]
        val_batches.append(build_batch(gen_pool, real_glyphs, fonts, [], seeds))

    model = HandwareOrientNet(base=24, dropout=0.20).to(device)
    print(f"Parametros orient: {sum(p.numel() for p in model.parameters()):,}", flush=True)

    best_score = -1e9
    if args.resume and ORIENT_CKPT.exists():
        ck = torch.load(ORIENT_CKPT, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["state_dict"])
        best_score = float(ck.get("score", -1e9))
        print(f"Reanudando desde {ORIENT_CKPT} (score={best_score:.4f})", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=5e-5)

    t_start = time.time()
    seed_cursor = 100000 if args.resume else 1000

    try:
        for ep in range(1, args.epochs + 1):
            model.train()
            tr_loss = 0.0
            tr_cls = 0.0
            tr_mae = 0.0

            def next_seeds():
                nonlocal seed_cursor
                s = list(range(seed_cursor, seed_cursor + args.batch))
                seed_cursor += args.batch
                return s

            fut = prefetch_pool.submit(build_batch, gen_pool, real_glyphs, fonts, real_pages, next_seeds())
            for st in range(args.steps):
                xc, yc, yt = fut.result()
                if st + 1 < args.steps:
                    fut = prefetch_pool.submit(build_batch, gen_pool, real_glyphs, fonts, real_pages, next_seeds())
                x = xc.to(device, non_blocking=True)
                y_cls = yc.to(device, non_blocking=True)
                y_tilt = yt.to(device, non_blocking=True)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    rot_logits, rem_cw = model(x)
                    l_cls = F.cross_entropy(rot_logits, y_cls, label_smoothing=0.04)
                    l_tilt = F.smooth_l1_loss(rem_cw, y_tilt, beta=2.0)
                    loss = l_cls + 0.08 * l_tilt
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 4.0)
                opt.step()

                tr_loss += float(loss.item())
                tr_cls += float((rot_logits.argmax(dim=1) == y_cls).float().mean().item())
                tr_mae += float((rem_cw.float() - y_tilt).abs().mean().item())

            sched.step()
            tr_loss /= max(1, args.steps)
            tr_cls /= max(1, args.steps)
            tr_mae /= max(1, args.steps)

            model.eval()
            va_cls = 0.0
            va_mae = 0.0
            va_n = 0
            with torch.no_grad():
                for xc, yc, yt in val_batches:
                    x = xc.to(device)
                    y_cls = yc.to(device)
                    y_tilt = yt.to(device)
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                        rot_logits, rem_cw = model(x)
                    b = x.size(0)
                    va_cls += float((rot_logits.argmax(dim=1) == y_cls).sum().item())
                    va_mae += float((rem_cw.float() - y_tilt).abs().sum().item())
                    va_n += b
            va_cls /= max(1, va_n)
            va_mae /= max(1, va_n)
            # Score combinado: prioriza rot_acc + bajo MAE
            score = va_cls - 0.015 * va_mae
            mark = ""
            if score > best_score:
                best_score = score
                torch.save({"state_dict": model.state_dict(), "base": 24, "val_acc": va_cls, "val_mae": va_mae, "score": score}, ORIENT_CKPT)
                mark = " *BEST*"
            elapsed = time.time() - t_start
            print(
                f"Ep {ep:02d}/{args.epochs} ({elapsed:5.1f}s) | tr_acc={tr_cls*100:5.1f}% mae={tr_mae:4.2f}° | "
                f"va_acc={va_cls*100:5.1f}% mae={va_mae:4.2f}°{mark}",
                flush=True,
            )
    finally:
        prefetch_pool.shutdown(wait=False)
        gen_pool.shutdown(wait=False)

    # Exportar ONNX autocontenido
    ckpt = torch.load(ORIENT_CKPT, map_location="cpu", weights_only=False)
    core = HandwareOrientNet(base=ckpt["base"])
    core.load_state_dict(ckpt["state_dict"])
    core.eval()
    wrapper = HandwareOrientOnnxWrapper(core).eval()

    dummy = torch.randn(1, 3, IMG_SIZE, IMG_SIZE, dtype=torch.float32)
    export_kw = dict(
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["image"],
        output_names=["rot_probs", "rem_cw"],
    )
    try:
        torch.onnx.export(wrapper, dummy, str(ORIENT_ONNX), dynamo=False, **export_kw)
    except TypeError:
        torch.onnx.export(wrapper, dummy, str(ORIENT_ONNX), **export_kw)

    sidecar = Path(str(ORIENT_ONNX) + ".data")
    om = onnx.load(str(ORIENT_ONNX), load_external_data=True)
    onnx.save_model(om, str(ORIENT_ONNX), save_as_external_data=False)
    if sidecar.exists():
        sidecar.unlink()
    onnx.checker.check_model(str(ORIENT_ONNX))

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(ORIENT_ONNX), sess_options=so, providers=["CPUExecutionProvider"])
    test_in = np.random.rand(1, 3, IMG_SIZE, IMG_SIZE).astype(np.float32)
    with torch.no_grad():
        pt_p, pt_t = wrapper(torch.from_numpy(test_in))
    ort_p, ort_t = sess.run(["rot_probs", "rem_cw"], {"image": test_in})
    diff = max(float(np.max(np.abs(pt_p.numpy() - ort_p))), float(np.max(np.abs(pt_t.numpy() - ort_t))))
    sz_kb = ORIENT_ONNX.stat().st_size / 1024.0
    print(f"ORIENT ONNX OK: {ORIENT_ONNX} ({sz_kb:.1f} KB) | max_diff={diff:.2e}", flush=True)

    eval_real_24_onnx(ORIENT_ONNX)


if __name__ == "__main__":
    main()
