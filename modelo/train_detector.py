r"""Entrenamiento del Modelo 1 (HandwareDetectorNet — detector multi-escala de letras y espacios) en RTX 4070.

Entrena una U-Net separable + ASPP multi-escala (3 canales: region, center, affinity) para detectar
letras y espacios de CUALQUIER tamaño (10px a 180px en la misma foto), inclinación (hasta ±75°),
color, polaridad (oscuro/claro, blanco/negro, blanco/azul, blanco/verde, negro/amarillo) y estilo
(manuscrita real del usuario + imprenta serif/sans/display + minúsculas impresas), ignorando:
- Espirales de cuaderno (arriba/izquierda/derecha), renglones rectos/curvos, márgenes rojos dobles
- Dibujos complejos (aviones, tentáculos/ilustraciones, diagramas, flechas, tachaduras, íconos)
- Stickers/logos circulares (tipo CNEA), marcos de tarjetas/carteles, brillos/cielo, mesas de madera
- Textura fina granulada / fotos incrustadas dentro de capturas

Uso:
    .\.venv\Scripts\python.exe modelo/train_detector.py --epochs 32 --steps 140 --batch 16 --size 512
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

from detector_model import HandwareDetectorNet, HandwareDetectorOnnxWrapper

ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "datos" / "dataset"
MINED_DIR = ROOT / "datos" / "extra_mined"
SYNTH_DIR = ROOT / "datos" / "extra_synth"
NOISE_DIR = ROOT / "datos" / "extra_noise"
FONTS_DIR = Path(r"C:\Windows\Fonts")
OUT_DIR = Path(__file__).resolve().parent
DET_CKPT = OUT_DIR / "detector_best.pt"
DET_ONNX = OUT_DIR / "detector.onnx"


def crop_tight(im: np.ndarray) -> np.ndarray | None:
    ys, xs = np.where(im > 26)
    if len(xs) < 6:
        return None
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    return np.ascontiguousarray(im[y0:y1, x0:x1])


def build_lowercase_pool() -> list[np.ndarray]:
    """Genera un pool rápido en memoria de minúsculas impresas (para capturas/documentos mixtos)."""
    fonts = [
        "arial.ttf", "arialbd.ttf", "calibri.ttf", "calibrib.ttf", "segoeui.ttf", "segoeuib.ttf",
        "times.ttf", "timesbd.ttf", "georgia.ttf", "tahoma.ttf", "verdana.ttf", "consola.ttf",
    ]
    chars = "abcdefghijklmnñopqrstuvwxyz"
    pool = []
    for fname in fonts:
        fp = FONTS_DIR / fname
        if not fp.exists():
            continue
        try:
            fnt = ImageFont.truetype(str(fp), 64)
        except Exception:
            continue
        for ch in chars:
            im = Image.new("L", (110, 110), 0)
            dr = ImageDraw.Draw(im)
            dr.text((22, 16), ch, fill=255, font=fnt)
            arr = crop_tight(np.array(im, dtype=np.uint8))
            if arr is not None:
                pool.append(arr)
    return pool


def load_glyph_pool():
    """Carga glifos limpios (uint8 grayscale, fondo=0, tinta=255) sin modificar los originales."""
    real_glyphs = []
    synth_glyphs = []
    noise_glyphs = []

    lbl_file = DATASET_DIR / "labels.json"
    if lbl_file.exists():
        for it in json.loads(lbl_file.read_text(encoding="utf-8")):
            p = DATASET_DIR / it["file"]
            im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if im is not None:
                c = crop_tight(im)
                if c is not None:
                    real_glyphs.append(c)

    if MINED_DIR.exists():
        for p in MINED_DIR.rglob("*.png"):
            im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if im is not None:
                c = crop_tight(im)
                if c is not None:
                    real_glyphs.append(c)

    if SYNTH_DIR.exists():
        all_syn = list(SYNTH_DIR.rglob("*.png"))
        random.Random(42).shuffle(all_syn)
        for p in all_syn[:2200]:
            im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if im is not None:
                c = crop_tight(im)
                if c is not None:
                    synth_glyphs.append(c)

    if NOISE_DIR.exists():
        for p in list(NOISE_DIR.rglob("*.png"))[:400]:
            im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if im is not None:
                c = crop_tight(im)
                if c is not None:
                    noise_glyphs.append(c)

    lower_glyphs = build_lowercase_pool()
    print(
        f"Pool glifos -> reales: {len(real_glyphs)} | tipografías: {len(synth_glyphs)} | "
        f"minúsculas: {len(lower_glyphs)} | ruido: {len(noise_glyphs)}",
        flush=True,
    )
    return real_glyphs, synth_glyphs, lower_glyphs, noise_glyphs


def build_noise_bank(size: int, count: int = 32) -> np.ndarray:
    """Pre-genera tiles de grano fotográfico para evitar np.random.normal por imagen (10x más rápido)."""
    rng = np.random.RandomState(1234)
    return rng.normal(0.0, 1.0, (count, size, size, 3)).astype(np.float32)


def apply_fast_grad_and_grain(bg: np.ndarray, noise_bank: np.ndarray, rng: random.Random, amp: float, sigma: float) -> np.ndarray:
    S = bg.shape[0]
    # Gradiente lineal barato en baja resolución y resize bilineal
    ang = rng.uniform(0.0, 2.0 * math.pi)
    gx = math.cos(ang) * amp
    gy = math.sin(ang) * amp
    corners = np.array([
        [(-0.5 * gx - 0.5 * gy), (0.5 * gx - 0.5 * gy)],
        [(-0.5 * gx + 0.5 * gy), (0.5 * gx + 0.5 * gy)],
    ], dtype=np.float32)
    grad = cv2.resize(corners, (S, S), interpolation=cv2.INTER_LINEAR)
    tile = noise_bank[rng.randrange(len(noise_bank))]
    if rng.random() < 0.5:
        tile = tile[:, ::-1, :]
    if rng.random() < 0.5:
        tile = tile[::-1, :, :]
    out = bg.astype(np.float32) + grad[..., None] + tile * sigma
    return np.clip(out, 0, 255).astype(np.uint8)


def draw_spiral_edge(img: np.ndarray, rng: random.Random, side: str, dark_bg: bool):
    """Dibuja espiral realista de cuaderno en el borde superior, izquierdo o derecho (distractor duro)."""
    H, W = img.shape[:2]
    col_dark = (rng.randint(12, 55), rng.randint(12, 55), rng.randint(15, 60))
    col_hi = (rng.randint(185, 240), rng.randint(185, 240), rng.randint(195, 245))
    step = rng.randint(14, 24)
    if side == "top":
        band = rng.randint(18, 44)
        # Borde oscuro detrás de la hoja + alambres repetidos (exacto como foto BIOLOGIA!)
        cv2.rectangle(img, (0, 0), (W, band), (rng.randint(25, 65), rng.randint(25, 65), rng.randint(28, 70)), -1)
        for x in range(10, W - 10, step):
            cv2.line(img, (x, 0), (x + rng.randint(-3, 3), band + 10), col_hi if dark_bg else col_dark, 2, cv2.LINE_AA)
            cv2.ellipse(img, (x, band + 6), (4, 8), rng.randint(-12, 12), 0, 360, col_dark, 2, cv2.LINE_AA)
            cv2.circle(img, (x, band + 12), 3, (40, 40, 45), -1)
    else:
        sx = rng.randint(10, 28) if side == "left" else W - rng.randint(10, 28)
        if side == "left" and rng.random() < 0.6:
            cv2.rectangle(img, (0, 0), (sx, H), (rng.randint(35, 90), rng.randint(50, 110), rng.randint(65, 130)), -1)
        for y in range(10, H - 10, step):
            cv2.ellipse(img, (sx, y), (11, 5), rng.randint(-10, 10), 0, 360, col_dark, 2, cv2.LINE_AA)
            cv2.ellipse(img, (sx + 2, y), (8, 3), 0, 0, 180, col_hi, 1, cv2.LINE_AA)


def draw_hard_distractors(img: np.ndarray, rng: random.Random, dark_mode: bool, scene_type: str):
    """Dibuja distractores complejos (aviones, CNEA, espirales, tentáculos, brillos, tablas, íconos) con target=0."""
    H, W = img.shape[:2]
    ink_col = (
        (rng.randint(185, 245), rng.randint(185, 245), rng.randint(185, 245))
        if dark_mode
        else (rng.randint(20, 85), rng.randint(20, 85), rng.randint(20, 90))
    )

    # 1. Espiral de cuaderno
    if scene_type in ("dense_notebook", "mixed_scale_cover", "neg_only") and rng.random() < 0.50:
        side = rng.choice(["top", "left", "left", "right"])
        draw_spiral_edge(img, rng, side, dark_mode)

    # 2. Stickers / logos circulares tipo CNEA
    if scene_type in ("dark_cover_clutter", "neg_only", "colored_card_sign") and rng.random() < 0.55:
        for _ in range(rng.randint(1, 3)):
            cx = rng.randint(int(W * 0.12), int(W * 0.88))
            cy = rng.randint(int(H * 0.12), int(H * 0.88))
            rad = rng.randint(18, 52)
            cv2.circle(img, (cx, cy), rad, ink_col, rng.randint(2, 4), cv2.LINE_AA)
            cv2.circle(img, (cx, cy), int(rad * 0.72), ink_col, 1, cv2.LINE_AA)
            for ang in [0, 60, 120]:
                cv2.ellipse(img, (cx, cy), (rad, int(rad * 0.34)), ang, 0, 360, ink_col, 1, cv2.LINE_AA)

    # 3. Dibujo tipo avión / boceto técnico / diagrama con rayado interno
    if scene_type in ("dark_cover_clutter", "neg_only", "dense_notebook") and rng.random() < 0.55:
        cx = rng.randint(int(W * 0.18), int(W * 0.82))
        cy = rng.randint(int(H * 0.18), int(H * 0.82))
        sc = rng.randint(42, 125)
        pts = np.array([
            [cx, cy - sc],
            [cx + int(sc * 0.24), cy - int(sc * 0.18)],
            [cx + sc, cy + int(sc * 0.28)],
            [cx + int(sc * 0.28), cy + int(sc * 0.38)],
            [cx, cy + int(sc * 0.78)],
            [cx - int(sc * 0.28), cy + int(sc * 0.38)],
            [cx - sc, cy + int(sc * 0.28)],
            [cx - int(sc * 0.24), cy - int(sc * 0.18)],
        ], dtype=np.int32)
        cv2.polylines(img, [pts], True, ink_col, rng.randint(1, 3), cv2.LINE_AA)
        for _ in range(rng.randint(4, 10)):
            dx = rng.randint(-sc // 2, sc // 2)
            dy = rng.randint(-sc // 2, sc // 2)
            cv2.line(
                img,
                (cx + dx, cy + dy),
                (cx + dx + rng.randint(-30, 30), cy + dy + rng.randint(-28, 28)),
                ink_col, 1, cv2.LINE_AA,
            )

    # 4. Ilustración orgánica / pintura sombreada / portada ilustrada (EL HOMBRE QUE CALCULABA / LA GUERRA DE LOS MUNDOS!)
    if scene_type in ("dark_cover_clutter", "tilted_poster_and_print", "neg_only") and rng.random() < 0.55:
        ix0 = rng.randint(int(W * 0.04), int(W * 0.16))
        iy0 = rng.randint(int(H * 0.34), int(H * 0.54))
        ix1 = rng.randint(int(W * 0.84), int(W * 0.96))
        iy1 = rng.randint(int(H * 0.86), int(H * 0.97))
        if ix1 - ix0 > 90 and iy1 - iy0 > 90:
            # Manchas pictóricas coloridas/sombreadas (ropas, caras, paisajes, texturas complejas -> target = 0!)
            patch = img[iy0:iy1, ix0:ix1].copy()
            ph, pw = patch.shape[:2]
            for _ in range(rng.randint(18, 42)):
                col = (rng.randint(25, 230), rng.randint(25, 230), rng.randint(25, 230))
                cx, cy = rng.randint(0, pw - 1), rng.randint(0, ph - 1)
                ax1, ax2 = rng.randint(8, max(12, pw // 4)), rng.randint(8, max(12, ph // 4))
                cv2.ellipse(patch, (cx, cy), (ax1, ax2), rng.randint(0, 180), 0, 360, col, -1)
            patch = cv2.GaussianBlur(patch, (7, 7), 0)
            for _ in range(rng.randint(10, 22)):
                pts = []
                px, py = rng.randint(4, pw - 4), rng.randint(4, ph - 4)
                for _s in range(rng.randint(4, 7)):
                    pts.append([int(np.clip(px, 1, pw - 2)), int(np.clip(py, 1, ph - 2))])
                    px += rng.randint(-38, 38)
                    py += rng.randint(-32, 32)
                c_line = (rng.randint(15, 235), rng.randint(15, 235), rng.randint(15, 235))
                cv2.polylines(patch, [np.array(pts, dtype=np.int32)], False, c_line, rng.randint(1, 3), cv2.LINE_AA)
            img[iy0:iy1, ix0:ix1] = patch

    # 4b. Grilla de hoja cuadriculada / tabla química con líneas finas (MATEMATICA U-1 / QUIMICA -> target = 0!)
    if scene_type in ("dense_notebook", "mixed_scale_cover", "neg_only") and not dark_mode and rng.random() < 0.25:
        step = rng.randint(14, 24)
        gcol = (rng.randint(145, 200), rng.randint(145, 200), rng.randint(145, 200))
        for gx in range(rng.randint(6, step), W, step):
            cv2.line(img, (gx, 0), (gx, H), gcol, 1)
        for gy in range(rng.randint(6, step), H, step):
            cv2.line(img, (0, gy), (W, gy), gcol, 1)

    # 5. Flechas, cajas de diagrama, tachaduras, íconos de señalética
    if rng.random() < 0.38:
        for _ in range(rng.randint(1, 3)):
            x1, y1 = rng.randint(20, W - 20), rng.randint(20, H - 20)
            x2 = int(np.clip(x1 + rng.randint(-90, 90), 10, W - 10))
            y2 = int(np.clip(y1 + rng.randint(-60, 60), 10, H - 10))
            cv2.arrowedLine(img, (x1, y1), (x2, y2), ink_col, rng.randint(1, 3), tipLength=0.25)

    # 6. Marco rectangular hueco / tabla
    if rng.random() < 0.28:
        m = rng.randint(16, 48)
        cv2.rectangle(img, (m, m), (W - m, H - m), ink_col, rng.randint(2, 4), cv2.LINE_AA)

    # 7. Brillo especular / cielo / reflejo granulado sobre plástico (como ESPERANZA y PRO!)
    if scene_type in ("colored_card_sign", "dark_cover_clutter", "neg_only") and rng.random() < 0.45:
        gx = rng.randint(int(W * 0.2), int(W * 0.8))
        gy = rng.randint(int(H * 0.05), int(H * 0.85))
        overlay = img.copy()
        cv2.ellipse(overlay, (gx, gy), (rng.randint(45, 145), rng.randint(16, 52)), rng.randint(-20, 20), 0, 360, (242, 244, 246), -1)
        # Puntos especulares brillantes granulados (textura de mesa/plástico reflejando luz como debajo de PRO!)
        if rng.random() < 0.55:
            for _ in range(rng.randint(25, 65)):
                sx = int(np.clip(gx + rng.randint(-120, 120), 2, W - 3))
                sy = int(np.clip(gy + rng.randint(-36, 36), 2, H - 3))
                cv2.circle(overlay, (sx, sy), rng.randint(1, 4), (245, 245, 240), -1)
        cv2.GaussianBlur(overlay, (19, 19), 0, dst=overlay)
        cv2.addWeighted(overlay, rng.uniform(0.30, 0.58), img, rng.uniform(0.42, 0.70), 0, img)


_GAUSS_STAMP_N = 65
_gx = np.linspace(-2.5, 2.5, _GAUSS_STAMP_N, dtype=np.float32)
_GAUSS_STAMP = np.exp(-0.5 * (_gx[None, :] ** 2 + _gx[:, None] ** 2)).astype(np.float32)


def put_gaussian(hm: np.ndarray, cx: float, cy: float, sx: float, sy: float, val: float = 1.0):
    H, W = hm.shape
    rx = max(2, int(math.ceil(max(0.75, sx) * 2.5)))
    ry = max(2, int(math.ceil(max(0.75, sy) * 2.5)))
    icx = int(round(cx))
    icy = int(round(cy))
    tw = 2 * rx + 1
    th = 2 * ry + 1
    x0 = icx - rx
    y0 = icy - ry
    x1 = x0 + tw
    y1 = y0 + th
    if x1 <= 0 or y1 <= 0 or x0 >= W or y0 >= H:
        return
    stamp = cv2.resize(_GAUSS_STAMP, (tw, th), interpolation=cv2.INTER_LINEAR)
    if val != 1.0:
        stamp = stamp * val
    dx0 = max(0, x0)
    dy0 = max(0, y0)
    dx1 = min(W, x1)
    dy1 = min(H, y1)
    sx0 = dx0 - x0
    sy0 = dy0 - y0
    sx1 = sx0 + (dx1 - dx0)
    sy1 = sy0 + (dy1 - dy0)
    np.maximum(hm[dy0:dy1, dx0:dx1], stamp[sy0:sy1, sx0:sx1], out=hm[dy0:dy1, dx0:dx1])


def stamp_glyph_region(hm_reg: np.ndarray, x: int, y: int, w: int, h: int, g_res: np.ndarray):
    """Pinta región del carácter combinando gaussiana central + huella suave del glifo (clave para letras gigantes!)."""
    H2, W2 = hm_reg.shape
    cx = (x + w * 0.5) * 0.5
    cy = (y + h * 0.5) * 0.5
    put_gaussian(hm_reg, cx, cy, max(1.2, w * 0.25), max(1.4, h * 0.25), 1.0)

    # Para caracteres medianos/grandes, unir la huella real escalada a 1/2 para cubrir barras/esquinas completas
    if max(w, h) >= 26:
        x0 = max(0, x // 2)
        y0 = max(0, y // 2)
        x1 = min(W2, max(x0 + 1, (x + w + 1) // 2))
        y1 = min(H2, max(y0 + 1, (y + h + 1) // 2))
        tw, th = x1 - x0, y1 - y0
        if tw >= 2 and th >= 2:
            sub = cv2.resize(g_res, (tw, th), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            k = max(3, (min(tw, th) // 4) | 1)
            k = min(k, 9)
            sub = cv2.dilate(sub, np.ones((k, k), np.float32))
            sub = cv2.GaussianBlur(sub, (k, k), 0)
            mv = float(sub.max())
            if mv > 0.05:
                sub = np.clip(sub / mv * 0.92, 0.0, 0.95)
                np.maximum(hm_reg[y0:y1, x0:x1], sub, out=hm_reg[y0:y1, x0:x1])


def build_base_background(size: int, scene_type: str, rng: random.Random, noise_bank: np.ndarray) -> tuple[np.ndarray, bool, np.ndarray]:
    """Construye fondo realista + retorna (img_bgr, dark_mode, default_ink_bgr)."""
    if scene_type == "dark_cover_clutter":
        v = rng.randint(10, 46)
        bg = np.full((size, size, 3), (v, v + rng.randint(-4, 4), v + rng.randint(-4, 6)), dtype=np.uint8)
        bg = apply_fast_grad_and_grain(bg, noise_bank, rng, amp=rng.uniform(8, 28), sigma=rng.uniform(2.0, 6.0))
        ink = np.array([rng.randint(185, 250), rng.randint(185, 250), rng.randint(185, 250)], dtype=np.float32)
        return bg, True, ink

    if scene_type == "colored_card_sign":
        sub = rng.choices(["yellow_marker", "blue_card", "green_sign", "stickers"], weights=[0.28, 0.28, 0.24, 0.20])[0]
        if sub == "yellow_marker":
            # Fondo oscuro/granulado de escritorio + franja amarilla brillante con texto NEGRO (como PRO!)
            desk_v = rng.randint(35, 95)
            bg = np.full((size, size, 3), (desk_v, desk_v + 4, desk_v + 6), dtype=np.uint8)
            bg = apply_fast_grad_and_grain(bg, noise_bank, rng, amp=18.0, sigma=rng.uniform(8.0, 18.0))
            y0 = rng.randint(int(size * 0.10), int(size * 0.30))
            y1 = rng.randint(int(size * 0.62), int(size * 0.88))
            yel = (rng.randint(15, 55), rng.randint(175, 230), rng.randint(195, 245))
            cv2.rectangle(bg, (0, y0), (size, y1), yel, -1)
            ink = np.array([rng.randint(15, 55), rng.randint(15, 55), rng.randint(15, 55)], dtype=np.float32)
            return bg, False, ink
        elif sub == "blue_card":
            # Tarjeta azul tipo SUBE sobre mesa clara con texto BLANCO o NARANJA!
            bg = np.full((size, size, 3), (rng.randint(180, 230), rng.randint(185, 232), rng.randint(190, 235)), dtype=np.uint8)
            m = rng.randint(24, 64)
            blue = (rng.randint(165, 230), rng.randint(90, 155), rng.randint(10, 50))
            cv2.rectangle(bg, (m, m), (size - m, size - m), blue, -1)
            cv2.rectangle(bg, (m, m), (size - m, size - m), (235, 235, 235), 2)
            bg = apply_fast_grad_and_grain(bg, noise_bank, rng, amp=22.0, sigma=rng.uniform(2.0, 5.0))
            ink = np.array([245.0, 245.0, 245.0], dtype=np.float32)
            return bg, True, ink
        elif sub == "green_sign":
            # Cartel vial verde tipo ESPERANZA 110 / EMP RUTA 188 con cielo claro arriba!
            bg = np.full((size, size, 3), (rng.randint(165, 225), rng.randint(175, 230), rng.randint(175, 230)), dtype=np.uint8)
            y0 = rng.randint(int(size * 0.16), int(size * 0.32))
            y1 = rng.randint(int(size * 0.78), int(size * 0.96))
            grn = (rng.randint(30, 68), rng.randint(72, 128), rng.randint(20, 58))
            cv2.rectangle(bg, (14, y0), (size - 14, y1), grn, -1)
            cv2.rectangle(bg, (18, y0 + 4), (size - 18, y1 - 4), (235, 238, 235), 2)
            bg = apply_fast_grad_and_grain(bg, noise_bank, rng, amp=26.0, sigma=rng.uniform(2.5, 6.0))
            ink = np.array([235.0, 242.0, 238.0], dtype=np.float32)
            return bg, True, ink
        else:
            # Plancha de stickers de seguridad (verde/rojo/amarillo/blanco)
            bg = np.full((size, size, 3), (rng.randint(120, 175), rng.randint(135, 185), rng.randint(135, 180)), dtype=np.uint8)
            cols = [(45, 145, 45), (40, 45, 195), (30, 195, 225), (235, 235, 235)]
            step = size // 3
            for r in range(3):
                for c in range(3):
                    col = rng.choice(cols)
                    x0, y0 = c * step + 10, r * step + 10
                    cv2.rectangle(bg, (x0, y0), (x0 + step - 20, y0 + step - 20), col, -1)
                    cv2.rectangle(bg, (x0, y0), (x0 + step - 20, y0 + step - 20), (245, 245, 245), 2)
            bg = apply_fast_grad_and_grain(bg, noise_bank, rng, amp=16.0, sigma=3.5)
            ink = np.array([245.0, 245.0, 245.0], dtype=np.float32)
            return bg, True, ink

    # Fondo papel blanco / crema / azulado (o póster claro/oscuro)
    dark_mode = (scene_type == "tilted_poster_and_print" and rng.random() < 0.45)
    if dark_mode:
        v = rng.randint(18, 60)
        bg = np.full((size, size, 3), (v, v, v), dtype=np.uint8)
        bg = apply_fast_grad_and_grain(bg, noise_bank, rng, amp=20.0, sigma=3.5)
        ink = np.array([rng.randint(210, 252)] * 3, dtype=np.float32)
        return bg, True, ink

    b = rng.randint(182, 244)
    bg = np.full((size, size, 3), (b, min(255, b + rng.randint(-6, 5)), min(255, b + rng.randint(-8, 6))), dtype=np.uint8)
    bg = apply_fast_grad_and_grain(bg, noise_bank, rng, amp=rng.uniform(10, 40), sigma=rng.uniform(1.8, 5.2))

    # Renglones + margen rojo en cuadernos
    if scene_type in ("dense_notebook", "mixed_scale_cover", "neg_only") and rng.random() < 0.72:
        spacing = rng.randint(20, 52)
        slope = rng.uniform(-0.06, 0.06)
        y0 = rng.randint(8, spacing)
        lcol = (rng.randint(150, 205), rng.randint(145, 198), rng.randint(135, 190))
        th = rng.choice([1, 1, 2])
        for y in range(y0, size, spacing):
            cv2.line(bg, (0, y), (size, int(round(y + slope * size))), lcol, th, cv2.LINE_AA)
        if rng.random() < 0.55:
            mx = rng.randint(int(size * 0.06), int(size * 0.16))
            mcol = (rng.randint(115, 170), rng.randint(120, 170), rng.randint(185, 235))
            cv2.line(bg, (mx, 0), (mx + rng.randint(-5, 5), size), mcol, 1, cv2.LINE_AA)
            if rng.random() < 0.6:
                cv2.line(bg, (mx + 4, 0), (mx + 4 + rng.randint(-5, 5), size), mcol, 1, cv2.LINE_AA)

    # Franja de mesa de madera ocasional
    if rng.random() < 0.25:
        side = rng.choice(["left", "right", "bottom"])
        bw = rng.randint(int(size * 0.05), int(size * 0.15))
        wood = (rng.randint(42, 92), rng.randint(72, 128), rng.randint(108, 172))
        if side == "left":
            bg[:, :bw] = wood
        elif side == "right":
            bg[:, size - bw:] = wood
        else:
            bg[size - bw:, :] = wood

    ink_style = rng.choices(["black", "pencil", "blue", "red"], weights=[0.46, 0.28, 0.16, 0.10])[0]
    if ink_style == "black":
        v = rng.randint(10, 55)
        ink = np.array([v, v, v], dtype=np.float32)
    elif ink_style == "pencil":
        v = rng.randint(65, 132)
        ink = np.array([v, v, v], dtype=np.float32)
    elif ink_style == "blue":
        ink = np.array([rng.randint(115, 185), rng.randint(35, 85), rng.randint(15, 55)], dtype=np.float32)
    else:
        ink = np.array([rng.randint(25, 75), rng.randint(20, 65), rng.randint(140, 215)], dtype=np.float32)
    return bg, False, ink


def generate_synthetic_page(
    real_glyphs: list[np.ndarray],
    synth_glyphs: list[np.ndarray],
    lower_glyphs: list[np.ndarray],
    noise_bank: np.ndarray,
    size: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    rng = random.Random(seed)
    S = size
    H2 = S // 2

    scene_type = rng.choices(
        ["dense_notebook", "mixed_scale_cover", "dark_cover_clutter", "colored_card_sign", "tilted_poster_and_print", "neg_only"],
        weights=[0.28, 0.20, 0.18, 0.16, 0.12, 0.06],
    )[0]

    img, dark_mode, default_ink = build_base_background(S, scene_type, rng, noise_bank)
    draw_hard_distractors(img, rng, dark_mode, scene_type)

    hm_reg = np.zeros((H2, H2), dtype=np.float32)
    hm_ctr = np.zeros((H2, H2), dtype=np.float32)
    hm_aff = np.zeros((H2, H2), dtype=np.float32)

    if scene_type != "neg_only":
        use_synth = rng.random() < (0.72 if scene_type in ("colored_card_sign", "tilted_poster_and_print") else 0.25)
        use_lower = (scene_type == "tilted_poster_and_print" and lower_glyphs and rng.random() < 0.45)

        if scene_type == "mixed_scale_cover":
            # 1 título GIGANTE (72..145px) + 2..5 renglones chicos (14..28px) -> BIOLOGIA / HISTORIA!
            line_heights = [rng.randint(72, 145)] + [rng.randint(14, 28) for _ in range(rng.randint(2, 5))]
            y_cur = rng.randint(46, 86)
        elif scene_type == "tilted_poster_and_print":
            if use_lower:
                line_heights = [rng.randint(14, 24) for _ in range(rng.randint(6, 12))]
                y_cur = rng.randint(20, 48)
            else:
                line_heights = [rng.randint(44, 112) for _ in range(rng.randint(1, 3))]
                y_cur = rng.randint(40, 120)
        elif scene_type == "colored_card_sign":
            line_heights = [rng.randint(40, 96)] + [rng.randint(18, 44) for _ in range(rng.randint(1, 3))]
            y_cur = rng.randint(int(S * 0.18), int(S * 0.34))
        elif scene_type == "dark_cover_clutter":
            line_heights = [rng.randint(16, 68) for _ in range(rng.randint(3, 8))]
            y_cur = rng.randint(26, 64)
        else:  # dense_notebook
            line_heights = [rng.randint(14, 34) for _ in range(rng.randint(5, 14))]
            y_cur = rng.randint(18, 44)

        for li, char_h in enumerate(line_heights):
            if y_cur + char_h + 10 >= S:
                break

            # Resaltador neón detrás de renglones en cuaderno
            if scene_type == "dense_notebook" and not dark_mode and rng.random() < 0.20:
                hx0 = rng.randint(14, S // 4)
                hx1 = rng.randint(S // 2, S - 14)
                hl_col = rng.choice([(85, 235, 130), (95, 240, 240), (185, 145, 245)])
                ov = img.copy()
                cv2.rectangle(ov, (hx0, max(0, y_cur - 2)), (hx1, min(S - 1, y_cur + char_h + 4)), hl_col, -1)
                cv2.addWeighted(ov, 0.35, img, 0.65, 0, img)

            # Subrayado pegado debajo de título (como CARACTERISTICAS DE LOS SERES VIVOS!)
            if scene_type in ("dense_notebook", "mixed_scale_cover") and li == 0 and rng.random() < 0.40:
                uy = min(S - 2, y_cur + char_h + rng.randint(0, 3))
                cv2.line(img, (20, uy), (S - 20, uy + rng.randint(-4, 4)), tuple(int(c) for c in default_ink), rng.randint(1, 2), cv2.LINE_AA)

            # Polaridad / color por renglón (en tarjetas/stickers puede cambiar el color entre renglones!)
            line_ink = default_ink.copy()
            if scene_type == "colored_card_sign" and li >= 1 and rng.random() < 0.45:
                line_ink = rng.choice([
                    np.array([40.0, 140.0, 235.0], dtype=np.float32),  # naranja tipo dígitos SUBE
                    np.array([245.0, 245.0, 245.0], dtype=np.float32),
                    np.array([25.0, 25.0, 25.0], dtype=np.float32),
                ])

            x_cur = rng.randint(22, int(S * 0.22))
            line_slope = rng.uniform(-0.04, 0.04)
            is_big_line = char_h >= 54
            n_words = rng.randint(1, 2) if is_big_line else rng.randint(2, 7)

            for wi in range(n_words):
                w_len = rng.randint(3, 8) if is_big_line else rng.randint(2, 10)
                prev_box = None
                for ci in range(w_len):
                    if use_lower and ci > 0 and rng.random() < 0.78:
                        pool = lower_glyphs
                    elif use_synth and synth_glyphs:
                        pool = synth_glyphs
                    else:
                        pool = real_glyphs
                    g = rng.choice(pool)
                    gh0, gw0 = g.shape
                    ch_i = max(10, int(round(char_h * rng.uniform(0.85, 1.12))))
                    aspect = gw0 / max(1.0, gh0)
                    cw_i = max(5, min(int(ch_i * 1.45), int(round(ch_i * aspect * rng.uniform(0.88, 1.12)))))

                    if x_cur + cw_i + 10 >= S:
                        break

                    y_j = int(round(y_cur + (x_cur - 22) * line_slope + rng.uniform(-char_h * 0.08, char_h * 0.08)))
                    if y_j < 4 or y_j + ch_i >= S - 4:
                        break

                    g_res = cv2.resize(g, (cw_i, ch_i), interpolation=cv2.INTER_AREA if ch_i < gh0 else cv2.INTER_LINEAR)
                    # Para títulos gigantes (BIOLOGIA / U-1), a veces adelgazar el trazo para simular lápiz fino sobre hoja rayada/cuadriculada!
                    if ch_i >= 70 and rng.random() < 0.45:
                        k_e = np.ones((3, 3), np.uint8)
                        eroded = cv2.erode(g_res, k_e, iterations=rng.randint(1, 2))
                        if (eroded > 30).sum() > max(40, ch_i):
                            g_res = eroded
                    elif rng.random() < 0.22:
                        k = np.ones((2, 2), np.uint8)
                        g_res = cv2.dilate(g_res, k, iterations=1) if rng.random() < 0.55 else cv2.erode(g_res, k, iterations=1)

                    # Contraste local adaptativo en stickers (evita pintar tinta blanca sobre sticker blanco)
                    roi_f = img[y_j:y_j + ch_i, x_cur:x_cur + cw_i].astype(np.float32)
                    cur_ink = line_ink
                    if scene_type == "colored_card_sign" and abs(float(roi_f.mean()) - float(cur_ink.mean())) < 55:
                        cur_ink = np.array([20.0, 20.0, 20.0], dtype=np.float32) if roi_f.mean() > 128 else np.array([245.0, 245.0, 245.0], dtype=np.float32)

                    # Efecto contorno/3D ocasional en portadas oscuras (LA GUERRA DE LOS MUNDOS!)
                    if scene_type == "dark_cover_clutter" and char_h >= 34 and rng.random() < 0.30:
                        edge = cv2.dilate(g_res, np.ones((3, 3), np.uint8), iterations=1) - g_res
                        ea = (edge.astype(np.float32) / 255.0) * 0.75
                        roi_f = roi_f * (1.0 - ea[..., None]) + np.array([15.0, 15.0, 20.0], dtype=np.float32) * ea[..., None]

                    alpha = (g_res.astype(np.float32) / 255.0) * rng.uniform(0.75, 1.0)
                    blended = roi_f * (1.0 - alpha[..., None]) + cur_ink[None, None, :] * alpha[..., None]
                    img[y_j:y_j + ch_i, x_cur:x_cur + cw_i] = np.clip(blended, 0, 255).astype(np.uint8)

                    # 3 mapas objetivo a escala 1/2
                    stamp_glyph_region(hm_reg, x_cur, y_j, cw_i, ch_i, g_res)
                    cx = (x_cur + cw_i * 0.5) * 0.5
                    cy = (y_j + ch_i * 0.5) * 0.5
                    # Center compacto y acotado (evita partir letras gigantes y separa pegadas!)
                    put_gaussian(hm_ctr, cx, cy, max(0.85, min(cw_i * 0.13, 7.0)), max(0.95, min(ch_i * 0.14, 7.0)), 1.0)

                    cur_box = (x_cur, y_j, cw_i, ch_i)
                    if prev_box is not None:
                        px, py, pw, ph = prev_box
                        ax = ((px + pw * 0.5) + (x_cur + cw_i * 0.5)) * 0.25
                        ay = ((py + ph * 0.5) + (y_j + ch_i * 0.5)) * 0.25
                        span_x = max(2.0, ((x_cur + cw_i * 0.5) - (px + pw * 0.5)) * 0.5)
                        put_gaussian(hm_aff, ax, ay, max(1.1, span_x * 0.30), max(1.1, min(ph, ch_i) * 0.16), 1.0)
                    prev_box = cur_box

                    # Letras pegadas o normalmente separadas
                    intra_gap = int(round(char_h * rng.uniform(-0.12, 0.24)))
                    x_cur += cw_i + intra_gap

                # Espacio real entre palabras -> affinity = 0
                word_gap = int(round(char_h * rng.uniform(0.42, 0.96)))
                x_cur += word_gap
                if x_cur >= S - 22:
                    break

            y_cur += int(round(char_h * rng.uniform(1.18, 1.72)))

    # Foto / bloque gráfico incrustado en parte inferior (como captura de WhatsApp con foto del camión!)
    if scene_type == "tilted_poster_and_print" and rng.random() < 0.35:
        py0 = int(S * 0.62)
        cv2.rectangle(img, (24, py0), (S - 24, S - 18), (rng.randint(30, 80), rng.randint(50, 95), rng.randint(45, 95)), -1)
        for _ in range(12):
            rx0, ry0 = rng.randint(30, S - 60), rng.randint(py0 + 6, S - 28)
            cv2.rectangle(img, (rx0, ry0), (rx0 + rng.randint(15, 70), ry0 + rng.randint(10, 35)),
                          (rng.randint(20, 220), rng.randint(20, 220), rng.randint(20, 220)), -1)
        hm_reg[py0 // 2 :, :] = 0.0
        hm_ctr[py0 // 2 :, :] = 0.0
        hm_aff[py0 // 2 :, :] = 0.0

    # Rotación global (hasta ±72° en carteles/portadas inclinadas como MENTALISTA, ±34° en páginas/tapas!)
    if rng.random() < 0.72:
        if scene_type in ("tilted_poster_and_print", "colored_card_sign") and rng.random() < 0.45:
            deg = rng.uniform(-72.0, 72.0)
        else:
            deg = rng.uniform(-34.0, 34.0)
        M = cv2.getRotationMatrix2D((S * 0.5, S * 0.5), deg, 1.0)
        border_val = tuple(int(v) for v in img[0, 0])
        img = cv2.warpAffine(img, M, (S, S), flags=cv2.INTER_LINEAR, borderValue=border_val)
        M2 = cv2.getRotationMatrix2D((H2 * 0.5, H2 * 0.5), deg, 1.0)
        hm_reg = cv2.warpAffine(hm_reg, M2, (H2, H2), flags=cv2.INTER_LINEAR, borderValue=0)
        hm_ctr = cv2.warpAffine(hm_ctr, M2, (H2, H2), flags=cv2.INTER_LINEAR, borderValue=0)
        hm_aff = cv2.warpAffine(hm_aff, M2, (H2, H2), flags=cv2.INTER_LINEAR, borderValue=0)

    if rng.random() < 0.22:
        img = cv2.GaussianBlur(img, (3, 3), rng.uniform(0.3, 0.8))

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    x = np.ascontiguousarray(rgb.transpose(2, 0, 1))
    y = np.stack([hm_reg, hm_ctr, hm_aff], axis=0)
    return x, y


def build_batch(pool: ThreadPoolExecutor, real_g, synth_g, lower_g, noise_bank, size: int, seeds: list[int]):
    def _one(sd: int):
        return generate_synthetic_page(real_g, synth_g, lower_g, noise_bank, size, sd)

    pairs = list(pool.map(_one, seeds))
    xs = np.stack([p[0] for p in pairs], axis=0)
    ys = np.stack([p[1] for p in pairs], axis=0)
    return torch.from_numpy(xs), torch.from_numpy(ys)


def detector_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    pos_w = 1.0 + 5.5 * targets
    hard_neg_w = torch.where((targets < 0.05) & (probs > 0.10), torch.full_like(targets, 4.5), torch.ones_like(targets))
    ch_w = torch.tensor([1.0, 1.7, 1.35], device=logits.device).view(1, 3, 1, 1)
    loss_bce = (bce * pos_w * hard_neg_w * ch_w).mean()

    inter = (probs * targets).sum(dim=(0, 2, 3))
    denom = probs.sum(dim=(0, 2, 3)) + targets.sum(dim=(0, 2, 3)) + 1.0
    dice = 1.0 - (2.0 * inter + 1.0) / denom
    loss_dice = (dice * torch.tensor([1.0, 1.6, 1.25], device=logits.device)).mean()
    return loss_bce + 0.35 * loss_dice


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2.2e-3)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    print(
        f"Entrenando HandwareDetectorNet en {device} (bf16={use_bf16}, epochs={args.epochs}, "
        f"steps={args.steps}, batch={args.batch}, size={args.size})",
        flush=True,
    )

    real_g, synth_g, lower_g, _ = load_glyph_pool()
    noise_bank = build_noise_bank(args.size, count=32)

    gen_pool = ThreadPoolExecutor(max_workers=6)
    prefetch_pool = ThreadPoolExecutor(max_workers=1)

    # Set fijo determinista de validación (96 páginas variadas)
    val_batches = []
    for vb in range(6):
        seeds = [900000 + vb * args.batch + k for k in range(args.batch)]
        val_batches.append(build_batch(gen_pool, real_g, synth_g, lower_g, noise_bank, args.size, seeds))

    model = HandwareDetectorNet(base=24).to(device)
    print(f"Parámetros del detector: {sum(p.numel() for p in model.parameters()):,}", flush=True)

    best_val = 1e9
    if args.resume and DET_CKPT.exists():
        ck = torch.load(DET_CKPT, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["state_dict"])
        best_val = float(ck.get("val_loss", 1e9))
        print(f"Reanudando desde {DET_CKPT} (best_val={best_val:.4f})", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=8e-5)

    t_start = time.time()
    seed_cursor = 50000 if args.resume else 1000

    try:
        for ep in range(1, args.epochs + 1):
            model.train()
            tr_loss = 0.0

            def next_seeds():
                nonlocal seed_cursor
                s = list(range(seed_cursor, seed_cursor + args.batch))
                seed_cursor += args.batch
                return s

            fut = prefetch_pool.submit(build_batch, gen_pool, real_g, synth_g, lower_g, noise_bank, args.size, next_seeds())
            for st in range(args.steps):
                x_cpu, y_cpu = fut.result()
                if st + 1 < args.steps:
                    fut = prefetch_pool.submit(build_batch, gen_pool, real_g, synth_g, lower_g, noise_bank, args.size, next_seeds())
                x = x_cpu.to(device, non_blocking=True)
                y = y_cpu.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    logits = model(x)
                    loss = detector_loss(logits, y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 4.0)
                opt.step()
                tr_loss += float(loss.item())
            sched.step()
            tr_loss /= max(1, args.steps)

            model.eval()
            va_loss = 0.0
            va_iou = [0.0, 0.0, 0.0]
            with torch.no_grad():
                for x_cpu, y_cpu in val_batches:
                    x, y = x_cpu.to(device), y_cpu.to(device)
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                        logits = model(x)
                        va_loss += float(detector_loss(logits, y).item())
                    p = torch.sigmoid(logits.float())
                    for c in range(3):
                        pm = p[:, c] > 0.42
                        tm = y[:, c] > 0.35
                        inter = (pm & tm).sum().item()
                        union = (pm | tm).sum().item() + 1e-6
                        va_iou[c] += inter / union
            va_loss /= max(1, len(val_batches))
            va_iou = [v / max(1, len(val_batches)) for v in va_iou]

            mark = ""
            if va_loss < best_val:
                best_val = va_loss
                torch.save({"state_dict": model.state_dict(), "base": 24, "val_loss": best_val, "val_iou": va_iou}, DET_CKPT)
                mark = " *BEST*"
            elapsed = time.time() - t_start
            print(
                f"Ep {ep:02d}/{args.epochs} ({elapsed:5.1f}s) | tr={tr_loss:.4f} va={va_loss:.4f} | "
                f"IoU reg={va_iou[0]:.3f} ctr={va_iou[1]:.3f} aff={va_iou[2]:.3f}{mark}",
                flush=True,
            )
    finally:
        prefetch_pool.shutdown(wait=False)
        gen_pool.shutdown(wait=False)

    # Exportar ONNX autocontenido con ejes dinámicos H/W
    ckpt = torch.load(DET_CKPT, map_location="cpu", weights_only=False)
    core = HandwareDetectorNet(base=ckpt["base"])
    core.load_state_dict(ckpt["state_dict"])
    core.eval()
    wrapper = HandwareDetectorOnnxWrapper(core).eval()

    dummy = torch.randn(1, 3, 512, 512, dtype=torch.float32)
    export_kw = dict(
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["image"],
        output_names=["heatmaps"],
        dynamic_axes={
            "image": {0: "batch", 2: "height", 3: "width"},
            "heatmaps": {0: "batch", 2: "out_h", 3: "out_w"},
        },
    )
    try:
        torch.onnx.export(wrapper, dummy, str(DET_ONNX), dynamo=False, **export_kw)
    except TypeError:
        torch.onnx.export(wrapper, dummy, str(DET_ONNX), **export_kw)

    sidecar = Path(str(DET_ONNX) + ".data")
    om = onnx.load(str(DET_ONNX), load_external_data=True)
    onnx.save_model(om, str(DET_ONNX), save_as_external_data=False)
    if sidecar.exists():
        sidecar.unlink()
    onnx.checker.check_model(str(DET_ONNX))

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(DET_ONNX), sess_options=so, providers=["CPUExecutionProvider"])
    test_in = np.random.rand(1, 3, 768, 576).astype(np.float32)
    with torch.no_grad():
        pt_o = wrapper(torch.from_numpy(test_in)).numpy()
    ort_o = sess.run(["heatmaps"], {"image": test_in})[0]
    diff = float(np.max(np.abs(pt_o - ort_o)))

    t0 = time.perf_counter()
    for _ in range(4):
        sess.run(["heatmaps"], {"image": test_in})
    ms = (time.perf_counter() - t0) / 4.0 * 1000.0
    sz_kb = DET_ONNX.stat().st_size / 1024.0
    print(f"DETECTOR ONNX OK: {DET_ONNX} ({sz_kb:.1f} KB) | max_diff={diff:.2e} | 1T-CPU 768x576={ms:.1f} ms", flush=True)


if __name__ == "__main__":
    main()
