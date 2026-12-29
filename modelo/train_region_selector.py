r"""Entrenamiento de Etapa 2 (HandwareRegionNet -> region_selector.onnx) en RTX 4070.

Predice 3 mapas a escala 1/2:
  - Canal 0 (text_region):    soporte completo de renglones/bloques de texto valido.
  - Canal 1 (line_kernel):    nucleo encogido (46% altura) para separar renglones pegados y columnas.
  - Canal 2 (polarity_light): 1.0 = texto claro sobre fondo oscuro/color, 0.0 = texto oscuro sobre claro.

Incluye Hard Negative Mining (OHEM) + negativos reales minados de datos/hard_negatives/
para eliminar falsos positivos en sabanas, dedos, mesas, espirales, dibujos, stickers,
marcos, llaves matematicas, sopas de letras y cuerpos impresos en minuscula.

Uso:
    .\.venv\Scripts\python.exe modelo/train_region_selector.py --epochs 34 --steps 80 --batch 12 --size 512
"""
import argparse
import json
import math
import random
import threading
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

from region_model import HandwareRegionNet, HandwareRegionOnnxWrapper

ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "datos" / "dataset"
MINED_DIR = ROOT / "datos" / "extra_mined"
SYNTH_DIR = ROOT / "datos" / "extra_synth"
HN_DIR = ROOT / "datos" / "hard_negatives"
GT_FILE = ROOT / "bench" / "ground_truth.json"
FONTS_DIR = Path(r"C:\Windows\Fonts")
OUT_DIR = Path(__file__).resolve().parent
REG_CKPT = OUT_DIR / "region_selector_best.pt"
REG_ONNX = OUT_DIR / "region_selector.onnx"
DEBUG_DIR = ROOT / "bench" / "debug_stage2"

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


def crop_tight(im: np.ndarray) -> np.ndarray | None:
    ys, xs = np.where(im > 26)
    if len(xs) < 6:
        return None
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    return np.ascontiguousarray(im[y0:y1, x0:x1])


def load_pools():
    real_glyphs = []
    synth_glyphs = []
    hn_imgs = []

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

    if SYNTH_DIR.exists():
        all_syn = list(SYNTH_DIR.rglob("*.png"))
        random.Random(42).shuffle(all_syn)
        for p in all_syn[:1600]:
            im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if im is not None:
                c = crop_tight(im)
                if c is not None:
                    synth_glyphs.append(c)

    # Hard negatives: mined_real + manual (peso extra) + synth_textures
    for sub, weight in [("mined_real", 3), ("manual", 6), ("synth_textures", 1)]:
        sd = HN_DIR / sub
        if not sd.exists():
            continue
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
            for p in sorted(sd.glob(ext)):
                im = cv2.imread(str(p))
                if im is not None and min(im.shape[:2]) >= 48:
                    for _ in range(weight):
                        hn_imgs.append(im)

    fonts = [
        str(FONTS_DIR / f)
        for f in [
            "arial.ttf", "arialbd.ttf", "calibri.ttf", "calibrib.ttf", "segoeui.ttf",
            "segoeuib.ttf", "times.ttf", "timesbd.ttf", "georgia.ttf", "georgiab.ttf",
            "tahoma.ttf", "verdana.ttf", "consola.ttf",
        ]
        if (FONTS_DIR / f).exists()
    ]
    print(
        f"Pools -> reales: {len(real_glyphs)} | tipografias: {len(synth_glyphs)} | "
        f"hard_negatives (ponderados): {len(hn_imgs)} | fuentes: {len(fonts)}",
        flush=True,
    )
    return real_glyphs, synth_glyphs, hn_imgs, fonts


def build_noise_bank(size: int, count: int = 24) -> np.ndarray:
    rng = np.random.RandomState(42)
    return rng.normal(0.0, 1.0, (count, size, size, 3)).astype(np.float32)


def add_lighting_grain(img: np.ndarray, noise_bank: np.ndarray, rng: random.Random, amp: float = 24.0, sigma: float = 3.5) -> np.ndarray:
    h, w = img.shape[:2]
    out = img.astype(np.float32)
    ang = rng.uniform(0, 2 * math.pi)
    gx, gy = math.cos(ang) * amp, math.sin(ang) * amp
    corners = np.array([[-gx - gy, gx - gy], [-gx + gy, gx + gy]], dtype=np.float32) * 0.5
    grad = cv2.resize(corners, (w, h), interpolation=cv2.INTER_LINEAR)
    out = out + grad[..., None]
    # Jitter realista de exposicion y gamma (cubre fotos oscuras como 16/07/amigos)
    if rng.random() < 0.72:
        exp = rng.uniform(0.54, 1.18)
        out = out * exp
    if rng.random() < 0.58:
        gamma = rng.uniform(0.68, 1.75)
        out = np.power(np.clip(out / 255.0, 0.0, 1.0), gamma) * 255.0
    tile = noise_bank[rng.randrange(len(noise_bank))]
    if tile.shape[0] != h or tile.shape[1] != w:
        tile = cv2.resize(tile, (w, h), interpolation=cv2.INTER_LINEAR)
    if rng.random() < 0.5:
        tile = tile[:, ::-1, :]
    out = out + tile * sigma
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_multiplicative_shadow(img: np.ndarray, rng: random.Random):
    """Aplica sombra realista multiplicativa (diagonal/media pagina/curva, factor 0.35..0.72)."""
    H, W = img.shape[:2]
    mask = np.ones((H, W), dtype=np.float32)
    factor = rng.uniform(0.35, 0.72)
    kind = rng.choice(["diag", "half", "ellipse"])
    if kind == "diag":
        pts = np.array([
            [rng.randint(0, int(W * 0.55)), 0],
            [W, rng.randint(0, int(H * 0.55))],
            [W, H],
            [rng.randint(0, int(W * 0.45)), H],
        ], np.int32)
        if rng.random() < 0.5:
            pts[:, 0] = W - pts[:, 0]
        cv2.fillPoly(mask, [pts], factor)
    elif kind == "half":
        if rng.random() < 0.5:
            y0 = rng.randint(int(H * 0.25), int(H * 0.72))
            if rng.random() < 0.5:
                mask[:y0, :] = factor
            else:
                mask[y0:, :] = factor
        else:
            x0 = rng.randint(int(W * 0.25), int(W * 0.72))
            if rng.random() < 0.5:
                mask[:, :x0] = factor
            else:
                mask[:, x0:] = factor
    else:
        cx = rng.randint(int(W * 0.15), int(W * 0.85))
        cy = rng.randint(int(H * 0.15), int(H * 0.85))
        cv2.ellipse(mask, (cx, cy), (rng.randint(W // 4, W // 2), rng.randint(H // 4, H // 2)), rng.randint(-45, 45), 0, 360, factor, -1)
    k = rng.choice([31, 45, 61])
    mask = cv2.GaussianBlur(mask, (k, k), 0)
    img[:] = np.clip(img.astype(np.float32) * mask[..., None], 0, 255).astype(np.uint8)


def stamp_text_span(hm_reg: np.ndarray, hm_ker: np.ndarray, hm_pol: np.ndarray, x0: int, y0: int, x1: int, y1: int, is_light: bool):
    """Pinta el rectangulo de un bloque/renglon en mapas a escala 1/2."""
    H2, W2 = hm_reg.shape
    rx0 = max(0, x0 // 2)
    ry0 = max(0, y0 // 2)
    rx1 = min(W2, max(rx0 + 1, (x1 + 1) // 2))
    ry1 = min(H2, max(ry0 + 1, (y1 + 1) // 2))
    if rx1 <= rx0 or ry1 <= ry0:
        return
    # Region completa ligeramente suavizada
    hm_reg[ry0:ry1, rx0:rx1] = 1.0
    if is_light:
        hm_pol[ry0:ry1, rx0:rx1] = 1.0
    else:
        hm_pol[ry0:ry1, rx0:rx1] = 0.0

    # Nucleo encogido (46% de altura, 1-2px de margen horizontal) para separar renglones pegados y columnas
    rh = ry1 - ry0
    rw = rx1 - rx0
    my = max(1, int(round(rh * 0.27))) if rh >= 5 else 0
    mx = max(1, int(round(min(3.0, rw * 0.06)))) if rw >= 8 else 0
    ky0 = min(ry1 - 1, ry0 + my)
    ky1 = max(ky0 + 1, ry1 - my)
    kx0 = min(rx1 - 1, rx0 + mx)
    kx1 = max(kx0 + 1, rx1 - mx)
    hm_ker[ky0:ky1, kx0:kx1] = 1.0


def paste_glyph_run(
    img: np.ndarray,
    glyph_pool: list[np.ndarray],
    x_start: int,
    y_top: int,
    char_h: int,
    max_x: int,
    ink_bgr: np.ndarray,
    rng: random.Random,
    n_words: int = 3,
    faint: bool = False,
) -> tuple[int, int, int, int] | None:
    """Pega 1..n_words de glifos en un renglon y devuelve su bbox tight (x0, y0, x1, y1)."""
    H, W = img.shape[:2]
    x = x_start
    min_x, min_y = W, H
    max_bx, max_by = -1, -1
    slope = rng.uniform(-0.025, 0.025)
    placed = 0
    word_spans = []

    for wi in range(n_words):
        w_len = rng.randint(2, 9) if char_h < 48 else rng.randint(3, 8)
        wx0, wy0, wx1, wy1 = W, H, -1, -1
        for _ in range(w_len):
            g = rng.choice(glyph_pool)
            gh0, gw0 = g.shape
            ch_i = max(9, int(round(char_h * rng.uniform(0.86, 1.12))))
            cw_i = max(5, min(int(ch_i * 1.45), int(round(ch_i * (gw0 / max(1.0, gh0)) * rng.uniform(0.88, 1.12)))))
            if x + cw_i >= min(W - 1, max_x):
                break
            yj = int(round(y_top + (x - x_start) * slope + rng.uniform(-char_h * 0.06, char_h * 0.06)))
            if yj < 2 or yj + ch_i >= H - 2:
                break
            g_res = cv2.resize(g, (cw_i, ch_i), interpolation=cv2.INTER_AREA if ch_i < gh0 else cv2.INTER_LINEAR)
            if ch_i >= 64 and rng.random() < 0.45:
                er = cv2.erode(g_res, np.ones((3, 3), np.uint8), iterations=1)
                if (er > 30).sum() > ch_i:
                    g_res = er
            a_scale = rng.uniform(0.22, 0.48) if faint else rng.uniform(0.72, 1.0)
            alpha = (g_res.astype(np.float32) / 255.0) * a_scale
            roi = img[yj : yj + ch_i, x : x + cw_i].astype(np.float32)
            img[yj : yj + ch_i, x : x + cw_i] = np.clip(
                roi * (1.0 - alpha[..., None]) + ink_bgr[None, None, :] * alpha[..., None], 0, 255
            ).astype(np.uint8)
            wx0, wy0 = min(wx0, x), min(wy0, yj)
            wx1, wy1 = max(wx1, x + cw_i), max(wy1, yj + ch_i)
            min_x, min_y = min(min_x, x), min(min_y, yj)
            max_bx, max_by = max(max_bx, x + cw_i), max(max_by, yj + ch_i)
            placed += 1
            x += cw_i + int(round(char_h * rng.uniform(-0.10, 0.22)))
        if wx1 > wx0:
            word_spans.append((wx0, wy0, wx1, wy1))
        gap = int(round(char_h * rng.uniform(0.40, 0.85)))
        x += gap
        if x >= min(W - 2, max_x - 2):
            break

    if placed == 0 or max_bx <= min_x:
        return None
    return (min_x, min_y, max_bx, max_by)


def draw_ruled_lines(img: np.ndarray, rng: random.Random, with_margin: bool = True, grid: bool = False):
    H, W = img.shape[:2]
    spacing = rng.randint(18, 34)
    lcol = (rng.randint(152, 204), rng.randint(148, 198), rng.randint(140, 192))
    slope = rng.uniform(-0.04, 0.04)
    for y in range(rng.randint(6, spacing), H, spacing):
        cv2.line(img, (0, y), (W, int(round(y + slope * W))), lcol, rng.choice([1, 1, 2]), cv2.LINE_AA)
    if grid:
        for x in range(rng.randint(6, spacing), W, spacing):
            cv2.line(img, (x, 0), (x, H), lcol, 1)
    if with_margin and rng.random() < 0.60:
        mx = rng.randint(int(W * 0.07), int(W * 0.14))
        cv2.line(img, (mx, 0), (mx + rng.randint(-4, 4), H), (130, 130, 220), 1)
        if rng.random() < 0.55:
            cv2.line(img, (mx + 4, 0), (mx + 4 + rng.randint(-4, 4), H), (130, 130, 220), 1)


def draw_spiral(img: np.ndarray, rng: random.Random, side: str = "left"):
    H, W = img.shape[:2]
    step = rng.randint(14, 22)
    if side == "left":
        cv2.rectangle(img, (0, 0), (14, H), (rng.randint(30, 85), rng.randint(35, 90), rng.randint(40, 95)), -1)
        for y in range(10, H - 10, step):
            cv2.ellipse(img, (18, y), (11, 5), rng.randint(-10, 10), 0, 360, (30, 30, 35), 2, cv2.LINE_AA)
    else:
        for y in range(10, H - 10, step):
            cv2.ellipse(img, (W - 18, y), (11, 5), rng.randint(-10, 10), 0, 360, (30, 30, 35), 2, cv2.LINE_AA)


def draw_peeking_neighbor_page(img: np.ndarray, real_g: list[np.ndarray], rng: random.Random):
    """Dibuja una hoja vecina asomando por arriba o una esquina inclinada (negativo: target = 0!)."""
    H, W = img.shape[:2]
    b = rng.randint(182, 232)
    ink = np.array([rng.randint(25, 68)] * 3, dtype=np.float32)
    kind = rng.choice(["top_band", "top_left_corner", "top_right_corner"])
    if kind == "top_band":
        bh = rng.randint(int(H * 0.10), int(H * 0.19))
        poly = np.array([[0, 0], [W, 0], [W, bh + rng.randint(-12, 12)], [0, bh + rng.randint(-12, 12)]], np.int32)
        patch = np.full((H, W, 3), (b, b, b - 4), dtype=np.uint8)
        for ly in range(10, bh, rng.randint(16, 24)):
            cv2.line(patch, (0, ly), (W, ly), (168, 165, 160), 1)
        y = rng.randint(4, 16)
        while y + 16 < bh - 2:
            paste_glyph_run(patch, real_g, rng.randint(6, 40), y, rng.randint(12, 18), W - 8, ink, rng, n_words=rng.randint(3, 6))
            y += rng.randint(18, 28)
        mask = np.zeros((H, W), dtype=np.uint8)
        cv2.fillPoly(mask, [poly], 255)
        img[mask > 0] = patch[mask > 0]
        cv2.polylines(img, [poly], True, (55, 52, 48), 3)
    else:
        cw = rng.randint(int(W * 0.24), int(W * 0.42))
        ch = rng.randint(int(H * 0.14), int(H * 0.28))
        if kind == "top_left_corner":
            poly = np.array([[0, 0], [cw, 0], [0, ch]], np.int32)
            tx0 = 4
        else:
            poly = np.array([[W - cw, 0], [W, 0], [W, ch]], np.int32)
            tx0 = W - cw + 6
        patch = np.full((H, W, 3), (b, b - 2, b - 6), dtype=np.uint8)
        for y in range(6, ch - 8, rng.randint(18, 24)):
            paste_glyph_run(patch, real_g, tx0, y, rng.randint(11, 16), min(W - 4, tx0 + cw - 10), ink, rng, n_words=rng.randint(2, 4))
        mask = np.zeros((H, W), dtype=np.uint8)
        cv2.fillPoly(mask, [poly], 255)
        img[mask > 0] = patch[mask > 0]
        cv2.polylines(img, [poly], True, (50, 48, 44), 3)


def draw_printed_lowercase_exam(img: np.ndarray, fonts: list[str], rng: random.Random, with_wordsearch: bool = False, with_title: bool = True, with_teacher_marks: bool = True):
    """Dibuja texto impreso en minuscula + encabezado negrita + marcas docentes (negativo: target = 0!) y opcional sopa de letras."""
    H, W = img.shape[:2]
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    fp = rng.choice(fonts)
    bold_cands = [f for f in fonts if "bd" in f.lower() or "b.ttf" in f.lower()]
    fp_bd = rng.choice(bold_cands) if bold_cands else fp
    f_title = get_font(fp_bd, rng.randint(13, 18))
    f_sub = get_font(fp_bd, rng.randint(10, 13))
    f_body = get_font(fp, rng.randint(10, 14))
    ink = (rng.randint(15, 55), rng.randint(15, 55), rng.randint(15, 65))
    y = rng.randint(int(H * 0.14), int(H * 0.24))
    if with_title:
        titles = [
            'Examen de Historia Unidad 2 "El Creciente Fértil"',
            'Evaluación de Historia Unidad 1 - TEMA 1',
            'Examen de Historia Unidad 3 "La Antigua Roma"',
        ]
        draw.text((rng.randint(16, 36), y), rng.choice(titles), fill=ink, font=f_title)
        y += rng.randint(20, 28)
        draw.text((rng.randint(16, 36), y), rng.choice(["TEMA 2", "TEMA 3", "A) Responder", "Indicar Verdadero o Falso"]), fill=ink, font=f_sub)
        y += rng.randint(18, 24)
    lines = [
        "1. Lean con atención las siguientes consignas y respondan en forma completa.",
        "2. Expliquen por qué los gobernantes necesitaban funcionarios y administradores.",
        "3. Marquen con una cruz si las afirmaciones son verdaderas o falsas.",
        "a) Los asirios basaron parte de su poder en la organización militar.",
        "b) La especialización laboral permitió el desarrollo de las ciudades.",
        "c) Los imperios fueron una solución a la crisis del 1200 a. C.",
        "d) Las ciudades eliminaron completamente las diferencias sociales.",
        "e) Ninguna de las opciones anteriores es correcta.",
    ]
    for _ in range(rng.randint(7, 17)):
        if y > H - 22:
            break
        draw.text((rng.randint(18, 42), y), rng.choice(lines)[: rng.randint(36, 76)], fill=ink, font=f_body)
        if with_teacher_marks and rng.random() < 0.22:
            tx = rng.randint(int(W * 0.65), W - 44)
            tcol = rng.choice([(45, 130, 55), (60, 60, 65)])
            draw.line([(tx, y + 7), (tx + 5, y + 12), (tx + 14, y + 1)], fill=tcol, width=2)
            if rng.random() < 0.45:
                draw.text((tx + 17, y), rng.choice(["2/2", "3/3", "(2)"]), fill=tcol, font=f_sub)
        y += rng.randint(14, 22)

    if with_wordsearch and y < H - 150:
        gx0 = rng.randint(18, 48)
        gy0 = rng.randint(int(H * 0.28), max(int(H * 0.29), H - 175))
        cell = rng.randint(15, 21)
        cols = min(16, (W - gx0 - 18) // cell)
        rows = min(10, (H - gy0 - 18) // cell)
        fg = get_font(fp, max(9, cell - 4))
        for r in range(rows):
            for c in range(cols):
                if rng.random() < 0.15:
                    draw.rectangle([gx0 + c * cell, gy0 + r * cell, gx0 + (c + 1) * cell, gy0 + (r + 1) * cell], fill=(125, 235, 140))
                draw.text((gx0 + c * cell + 3, gy0 + r * cell + 1), rng.choice("ABCDEFGHIJKLMNÑOPQRSTUVWXYZ"), fill=ink, font=fg)
        draw.rectangle([gx0, gy0, gx0 + cols * cell, gy0 + rows * cell], outline=ink, width=2)
        if rng.random() < 0.72:
            draw.line([(gx0 + 10, gy0 + 10), (gx0 + cols * cell - 10, gy0 + rows * cell - 10)], fill=(45, 185, 70), width=5)
            draw.line([(gx0 + cols * cell - 10, gy0 + 10), (gx0 + 10, gy0 + rows * cell - 10)], fill=(45, 185, 70), width=5)

    out = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    img[:] = out


def paste_hn_background(size: int, hn_imgs: list[np.ndarray], rng: random.Random) -> np.ndarray:
    if not hn_imgs:
        v = rng.randint(80, 200)
        return np.full((size, size, 3), (v, v, v), dtype=np.uint8)
    src = rng.choice(hn_imgs).copy()
    if rng.random() < 0.5:
        src = cv2.flip(src, 1)
    if rng.random() < 0.5:
        src = cv2.flip(src, 0)
    k = rng.randrange(4)
    if k == 1:
        src = cv2.rotate(src, cv2.ROTATE_90_CLOCKWISE)
    elif k == 2:
        src = cv2.rotate(src, cv2.ROTATE_180)
    elif k == 3:
        src = cv2.rotate(src, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return cv2.resize(src, (size, size), interpolation=cv2.INTER_LINEAR)


def generate_scene(real_g, synth_g, hn_imgs, fonts, noise_bank, size: int, seed: int):
    rng = random.Random(seed)
    S = size
    H2 = S // 2
    hm_reg = np.zeros((H2, H2), dtype=np.float32)
    hm_ker = np.zeros((H2, H2), dtype=np.float32)
    hm_pol = np.zeros((H2, H2), dtype=np.float32)

    stype = rng.choices(
        ["pure_neg", "dense_hw", "table_or_math", "faint_or_cover", "sign_or_poster", "exam_with_name", "sheet_on_clutter"],
        weights=[0.19, 0.23, 0.13, 0.16, 0.09, 0.14, 0.06],
    )[0]

    # 1. ESCENA 100% NEGATIVA (target = 0 en todos los canales)
    if stype == "pure_neg":
        mode = rng.choices(["hn_patch", "empty_paper_diag", "lowercase_exam", "exam_only"], weights=[0.52, 0.18, 0.14, 0.16])[0]
        if mode == "hn_patch":
            img = paste_hn_background(S, hn_imgs, rng)
            if rng.random() < 0.45 and hn_imgs:
                p2 = paste_hn_background(S // 2, hn_imgs, rng)
                x0, y0 = rng.randint(0, S // 2), rng.randint(0, S // 2)
                img[y0 : y0 + S // 2, x0 : x0 + S // 2] = p2
        elif mode == "empty_paper_diag":
            b = rng.randint(188, 244)
            img = np.full((S, S, 3), (b, b, b), dtype=np.uint8)
            draw_ruled_lines(img, rng, with_margin=True, grid=rng.random() < 0.3)
            if rng.random() < 0.5:
                draw_spiral(img, rng, rng.choice(["left", "right"]))
            for _ in range(rng.randint(2, 6)):
                cx, cy = rng.randint(40, S - 40), rng.randint(40, S - 40)
                col = (rng.randint(20, 75), rng.randint(20, 75), rng.randint(20, 80))
                if rng.random() < 0.5:
                    cv2.rectangle(img, (cx - 45, cy - 30), (cx + 45, cy + 30), col, 2)
                    cv2.line(img, (cx - 45, cy - 30), (cx + 45, cy + 30), col, 2)
                else:
                    cv2.circle(img, (cx, cy), rng.randint(18, 52), col, 2)
        elif mode == "exam_only":
            b = rng.randint(172, 244)
            img = np.full((S, S, 3), (b, b, b), dtype=np.uint8)
            draw_printed_lowercase_exam(img, fonts, rng, with_wordsearch=False, with_title=True, with_teacher_marks=True)
            if rng.random() < 0.7:
                cv2.circle(img, (rng.randint(S // 2, S - 60), rng.randint(36, 78)), 22, (55, 145, 65), 2)
            if rng.random() < 0.5:
                apply_multiplicative_shadow(img, rng)
        else:
            b = rng.randint(208, 246)
            img = np.full((S, S, 3), (b, b, b), dtype=np.uint8)
            draw_printed_lowercase_exam(img, fonts, rng, with_wordsearch=rng.random() < 0.65, with_title=True, with_teacher_marks=True)
        img = add_lighting_grain(img, noise_bank, rng, amp=rng.uniform(10, 34), sigma=rng.uniform(2, 6))
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        return np.ascontiguousarray(rgb.transpose(2, 0, 1)), np.stack([hm_reg, hm_ker, hm_pol], axis=0)

    # 2. CARTEL / TAPA / AFICHE (claro sobre oscuro, oscuro sobre plastico con brillo, rojo serif)
    if stype == "sign_or_poster":
        sub = rng.choices(["dark_sign", "framed_light", "colored_card"], weights=[0.42, 0.30, 0.28])[0]
        if sub == "dark_sign":
            img = np.full((S, S, 3), (rng.randint(175, 222), rng.randint(175, 220), rng.randint(165, 215)), dtype=np.uint8)
            m = rng.randint(28, 72)
            cv2.rectangle(img, (m, m), (S - m, S - m), (rng.randint(22, 58), rng.randint(22, 55), rng.randint(25, 62)), -1)
            if rng.random() < 0.72:
                cv2.rectangle(img, (m, m), (S - m, S - m), (rng.randint(50, 105), rng.randint(50, 100), rng.randint(180, 238)), rng.randint(5, 11))
            ink = np.array([242.0, 242.0, 244.0], dtype=np.float32)
            is_light = True
            # Icono circular no-texto (target=0!)
            if rng.random() < 0.55:
                icx, icy = S - m - 46, S - m - 46
                cv2.circle(img, (icx, icy), 26, (235, 235, 235), 3)
                cv2.line(img, (icx - 18, icy + 18), (icx + 18, icy - 18), (235, 235, 235), 3)
        elif sub == "framed_light":
            bg_v = rng.randint(120, 224)
            img = np.full((S, S, 3), (bg_v, bg_v - rng.randint(0, 6), bg_v - rng.randint(0, 10)), dtype=np.uint8)
            m = rng.randint(36, 78)
            in_v = rng.randint(165, 240)
            cv2.rectangle(img, (m, m), (S - m, S - m), (in_v, in_v, in_v), -1)
            cv2.rectangle(img, (m, m), (S - m, S - m), (20, 20, 24), rng.randint(4, 7))
            ink = rng.choice([
                np.array([65.0, 40.0, 185.0], dtype=np.float32),
                np.array([24.0, 24.0, 28.0], dtype=np.float32),
                np.array([170.0, 55.0, 25.0], dtype=np.float32),
            ])
            is_light = False
        else:
            bg_c = rng.choice([(45, 112, 35), (185, 105, 22), (35, 198, 228), (42, 42, 185)])
            img = np.full((S, S, 3), bg_c, dtype=np.uint8)
            is_light = sum(bg_c) < 380
            ink = np.array([245.0, 245.0, 245.0], dtype=np.float32) if is_light else np.array([20.0, 20.0, 24.0], dtype=np.float32)
            m = 36

        pool = synth_g if synth_g else real_g
        y = m + rng.randint(28, 66)
        n_lines = rng.randint(2, 5)
        char_h = rng.randint(34, 62)
        for _ in range(n_lines):
            if y + char_h >= S - m - 22:
                break
            span = paste_glyph_run(img, pool, m + rng.randint(20, 48), y, char_h, S - m - 22, ink, rng, n_words=rng.randint(1, 3))
            if span:
                stamp_text_span(hm_reg, hm_ker, hm_pol, *span, is_light=is_light)
            y += int(round(char_h * rng.uniform(1.22, 1.55)))

        # Brillo plastico ocasional + sombra multiplicativa (amigos!)
        if rng.random() < 0.45:
            ov = img.copy()
            cv2.ellipse(ov, (rng.randint(100, S - 100), rng.randint(80, S - 80)), (rng.randint(50, 140), rng.randint(16, 48)), rng.randint(-25, 25), 0, 360, (245, 246, 248), -1)
            cv2.GaussianBlur(ov, (23, 23), 0, dst=ov)
            cv2.addWeighted(ov, rng.uniform(0.22, 0.45), img, rng.uniform(0.55, 0.78), 0, img)
        if sub == "framed_light" and rng.random() < 0.70:
            apply_multiplicative_shadow(img, rng)

    # 3. EXAMEN IMPRESO EN MINUSCULA + NOMBRE MANUSCRITO ARRIBA (10, 12, 19!)
    elif stype == "exam_with_name":
        b = rng.randint(140, 246)
        img = np.full((S, S, 3), (b, b, b), dtype=np.uint8)
        draw_printed_lowercase_exam(img, fonts, rng, with_wordsearch=rng.random() < 0.45, with_title=True, with_teacher_marks=True)
        ink = np.array([rng.randint(18, 82)] * 3, dtype=np.float32)
        ny = rng.randint(28, 76)
        lbl_txt = rng.choice(["Nombre y Apellido:", "Apellido:", "Nombre:"])
        pil_n = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        dn = ImageDraw.Draw(pil_n)
        fl = get_font(rng.choice(fonts), rng.randint(11, 15))
        lx0 = rng.randint(16, 68)
        dn.text((lx0, ny + 4), lbl_txt, fill=(30, 30, 35), font=fl)
        if rng.random() < 0.60:
            dn.text((lx0, ny + 26), f"Fecha: {rng.randint(1,28):02d}/{rng.randint(1,12):02d}/2026", fill=(32, 32, 38), font=fl)
        img[:] = cv2.cvtColor(np.array(pil_n), cv2.COLOR_RGB2BGR)
        nx = lx0 + int(len(lbl_txt) * 7.2) + rng.randint(4, 16)
        # Nombre manuscrito en imprenta mayuscula (faint/sombreado frecuente!) -> UNIQUE TARGET=1!
        span = paste_glyph_run(img, real_g, nx, ny, rng.randint(13, 24), S - 10, ink, rng, n_words=rng.randint(2, 3), faint=rng.random() < 0.55)
        if span:
            stamp_text_span(hm_reg, hm_ker, hm_pol, *span, is_light=False)
        # 40%: renglón manuscrito sobreescrito sobre línea impresa (19!) -> TARGET = 0!
        if rng.random() < 0.40:
            oy = rng.randint(int(S * 0.34), int(S * 0.52))
            paste_glyph_run(img, real_g, rng.randint(18, 42), oy, rng.randint(11, 17), S - 16, ink, rng, n_words=rng.randint(4, 7), faint=True)
        # 35%: hoja vecina asomando arriba (10!) -> TARGET = 0!
        if rng.random() < 0.35:
            draw_peeking_neighbor_page(img, real_g, rng)
        if rng.random() < 0.65:
            cv2.circle(img, (rng.randint(S // 2, S - 70), rng.randint(45, 95)), 24, (55, 165, 70), 2)
        if rng.random() < 0.55:
            wood = (55, 92, 138)
            img[:, S - rng.randint(36, 68) :] = wood
        if rng.random() < 0.70:
            apply_multiplicative_shadow(img, rng)

    # 4. HOJA / TARJETA SOBRE FONDO CLUTTER (sabana, frazada, mesa real -> target=0 en el fondo!)
    elif stype == "sheet_on_clutter":
        img = paste_hn_background(S, hn_imgs, rng)
        pw = rng.randint(int(S * 0.44), int(S * 0.72))
        ph = rng.randint(int(S * 0.44), int(S * 0.72))
        px0 = rng.randint(14, S - pw - 14)
        py0 = rng.randint(14, S - ph - 14)
        dark_card = rng.random() < 0.30
        if dark_card:
            cv2.rectangle(img, (px0, py0), (px0 + pw, py0 + ph), (rng.randint(22, 55), rng.randint(24, 58), rng.randint(26, 62)), -1)
            ink = np.array([242.0, 242.0, 244.0], dtype=np.float32)
            is_light = True
        else:
            b = rng.randint(200, 244)
            cv2.rectangle(img, (px0, py0), (px0 + pw, py0 + ph), (b, b, b), -1)
            for ly in range(py0 + 20, py0 + ph - 10, rng.randint(20, 28)):
                cv2.line(img, (px0, ly), (px0 + pw, ly), (175, 173, 168), 1)
            ink = np.array([rng.randint(18, 70)] * 3, dtype=np.float32)
            is_light = False
        y = py0 + rng.randint(18, 36)
        ch = rng.randint(16, 30)
        pool = synth_g if (dark_card and synth_g and rng.random() < 0.6) else real_g
        while y + ch < py0 + ph - 16:
            span = paste_glyph_run(img, pool, px0 + 18, y, ch, px0 + pw - 18, ink, rng, n_words=rng.randint(2, 4))
            if span:
                stamp_text_span(hm_reg, hm_ker, hm_pol, *span, is_light=is_light)
            y += int(round(ch * rng.uniform(1.38, 1.78)))

    # 5. HOJA MANUSCRITA (densa, tabla/matematica, lapiz suave o portada multi-escala!)
    else:
        # Papel interior con iluminacion real (desde tenue 108 hasta brillante 244!)
        b = rng.randint(108, 244)
        img = np.full((S, S, 3), (b, min(255, b + rng.randint(-6, 5)), min(255, b + rng.randint(-9, 5))), dtype=np.uint8)
        draw_ruled_lines(img, rng, with_margin=True, grid=False)
        if rng.random() < 0.38:
            draw_spiral(img, rng, rng.choice(["left", "right"]))
        # Franja mesa de madera arriba/abajo o pagina vecina asomando (16!)
        if rng.random() < 0.45:
            wood = (rng.randint(45, 95), rng.randint(75, 132), rng.randint(110, 172))
            bw = rng.randint(20, 52)
            if rng.random() < 0.65:
                img[:bw, :] = wood
            else:
                img[S - bw :, :] = wood
        # Dedos abajo
        if rng.random() < 0.40:
            skin = (rng.randint(105, 165), rng.randint(135, 192), rng.randint(172, 222))
            for _ in range(rng.randint(1, 3)):
                cv2.ellipse(img, (rng.randint(80, S - 80), S - 10), (rng.randint(26, 48), rng.randint(18, 34)), rng.randint(-18, 18), 0, 360, skin, -1)

        is_faint = (stype == "faint_or_cover" and rng.random() < 0.72)
        is_cover = (stype == "faint_or_cover" and not is_faint)
        if is_faint:
            iv = int(round(b * rng.uniform(0.45, 0.74)))
            ink = np.array([iv, iv, iv], dtype=np.float32)
        else:
            ink_kind = rng.choices(["black", "blue", "pencil"], weights=[0.50, 0.22, 0.28])[0]
            if ink_kind == "black":
                v = rng.randint(8, max(18, int(b * 0.28)))
                ink = np.array([v, v, v], dtype=np.float32)
            elif ink_kind == "blue":
                ink = np.array([min(220, int(b * 0.75)), int(b * 0.26), int(b * 0.14)], dtype=np.float32)
            else:
                v = int(round(b * rng.uniform(0.32, 0.56)))
                ink = np.array([v, v, v], dtype=np.float32)

        if is_cover:
            # Portada multi-escala (HISTORIA gigante + 2-4 lineas chicas abajo)
            y0 = rng.randint(48, 86)
            span_big = paste_glyph_run(img, real_g, rng.randint(48, 86), y0, rng.randint(72, 112), S - 12, ink, rng, n_words=1)
            if span_big:
                stamp_text_span(hm_reg, hm_ker, hm_pol, *span_big, is_light=False)
            y = y0 + rng.randint(125, 155)
            for _ in range(rng.randint(2, 4)):
                if y + 32 >= S - 64:
                    break
                span = paste_glyph_run(img, real_g, rng.randint(70, 150), y, rng.randint(18, 28), S - 24, ink, rng, n_words=rng.randint(1, 3))
                if span:
                    stamp_text_span(hm_reg, hm_ker, hm_pol, *span, is_light=False)
                y += rng.randint(36, 52)
        elif stype == "table_or_math":
            edge_to_edge = rng.random() < 0.55
            mx_right = S - rng.randint(1, 6) if edge_to_edge else S - 16
            if rng.random() < 0.55:
                # Escena estilo hoja 08: encabezados/palabras reales (target=1) + bloques de cálculos/llaves/fracciones/flechas (target=0!)
                y = rng.randint(28, 56)
                ch = rng.randint(14, 21)
                for _ in range(rng.randint(4, 7)):
                    if y + ch >= S - 80:
                        break
                    s1 = paste_glyph_run(img, real_g, rng.randint(6, 36), y, ch, int(S * 0.58), ink, rng, n_words=rng.randint(2, 4))
                    if s1:
                        stamp_text_span(hm_reg, hm_ker, hm_pol, *s1, is_light=False)
                    bx = rng.randint(int(S * 0.50), int(S * 0.68))
                    col_m = (rng.randint(20, 65), rng.randint(20, 65), rng.randint(20, 75))
                    cv2.putText(img, "{", (bx, y + ch + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.9, col_m, 2, cv2.LINE_AA)
                    cv2.putText(img, f"{rng.randint(1,9)}.{rng.randint(0,9)}={rng.randint(10,30)}", (bx + 16, y + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col_m, 1, cv2.LINE_AA)
                    cv2.putText(img, f"0.{rng.randint(1,9)}=X", (bx + 16, y + ch + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col_m, 1, cv2.LINE_AA)
                    fx0 = min(S - 54, bx + 92)
                    cv2.line(img, (fx0, y + ch // 2), (fx0 + 44, y + ch // 2), col_m, 2)
                    cv2.arrowedLine(img, (fx0 + 46, y + ch // 2), (min(S - 8, fx0 + 78), y + ch // 2), col_m, 2)
                    cv2.rectangle(img, (bx + 8, y + ch + 14), (min(S - 12, bx + 84), min(S - 8, y + ch + 34)), (50, 50, 175), 2)
                    y += rng.randint(58, 78)
            else:
                mid_x = S // 2 + rng.randint(-30, 30)
                y = rng.randint(28, 56)
                ch = rng.randint(9, 20)
                n_rows = rng.randint(6, 16)
                col_top = y - 10
                for ri in range(n_rows):
                    if y + ch >= S - 46:
                        break
                    s1 = paste_glyph_run(img, real_g, rng.randint(2, 24), y, ch, mid_x - 10, ink, rng, n_words=rng.randint(1, 4))
                    if s1:
                        stamp_text_span(hm_reg, hm_ker, hm_pol, *s1, is_light=False)
                        if ri < 3 and rng.random() < 0.72:
                            cv2.rectangle(img, (s1[0] - 4, s1[1] - 3), (s1[2] + 4, s1[3] + 3), (rng.randint(30, 80), rng.randint(30, 120), rng.randint(120, 210)), 2)
                    s2 = paste_glyph_run(img, real_g, mid_x + 10, y, ch, mx_right, ink, rng, n_words=rng.randint(1, 4))
                    if s2:
                        stamp_text_span(hm_reg, hm_ker, hm_pol, *s2, is_light=False)
                    if rng.random() < 0.45:
                        cv2.line(img, (18, y + ch + 4), (S - 18, y + ch + 4), (50, 50, 55), 1)
                    y += int(round(ch * rng.uniform(1.28, 1.85)))
                cv2.line(img, (mid_x, col_top), (mid_x, min(S - 36, y)), (40, 40, 45), 2)
                if y < S - 80:
                    cv2.rectangle(img, (70, y + 14), (170, min(S - 18, y + 72)), (40, 40, 45), 2)
                    cv2.arrowedLine(img, (175, y + 40), (260, y + 40), (40, 40, 45), 2)
                    cv2.circle(img, (310, min(S - 36, y + 42)), 26, (40, 40, 45), 2)
        else:
            # Escritura borde a borde (55% llega a x=0..14 y S-1..S-6!) + resaltador neón horiz/vert
            edge_to_edge = rng.random() < 0.55
            is_cramped = (rng.random() < 0.52 and not is_faint)
            if is_cramped:
                ch = rng.randint(9, 15)
                y = rng.randint(14, 34)
                line_mult = (1.12, 1.44)
                max_words = (4, 9)
            else:
                ch = rng.randint(13, 24)
                y = rng.randint(24, 52)
                line_mult = (1.32, 1.78)
                max_words = (3, 7)
            if rng.random() < 0.25:
                # Resaltador neón vertical cruzando varios renglones (13/15/18!)
                ov = img.copy()
                hl = rng.choice([(85, 235, 130), (95, 240, 240)])
                hx0 = rng.randint(int(S * 0.20), int(S * 0.85))
                cv2.rectangle(ov, (hx0, rng.randint(12, 48)), (min(S - 1, hx0 + rng.randint(18, 42)), S - rng.randint(18, 60)), hl, -1)
                cv2.addWeighted(ov, 0.30, img, 0.70, 0, img)
            while y + ch < S - 24:
                if rng.random() < 0.28:
                    ov = img.copy()
                    hl = rng.choice([(85, 235, 130), (95, 240, 240)])
                    hx0 = rng.randint(0, 40) if edge_to_edge else 20
                    cv2.rectangle(ov, (hx0, max(0, y - 2)), (rng.randint(S // 2, S - 2), min(S - 1, y + ch + 3)), hl, -1)
                    cv2.addWeighted(ov, 0.34, img, 0.66, 0, img)
                xs = rng.randint(0, 14) if edge_to_edge else rng.randint(16, 48)
                mx_r = S - rng.randint(1, 6) if edge_to_edge else S - 14
                span = paste_glyph_run(img, real_g, xs, y, ch, mx_r, ink, rng, n_words=rng.randint(*max_words), faint=is_faint)
                if span:
                    stamp_text_span(hm_reg, hm_ker, hm_pol, *span, is_light=False)
                y += int(round(ch * rng.uniform(*line_mult)))

        # Distractor de hoja vecina asomando (10, 16, 20!) -> TARGET = 0!
        if rng.random() < 0.35:
            draw_peeking_neighbor_page(img, real_g, rng)

        # Sombra REALISTA multiplicativa (72% de hojas positivas, más fuerte en faint -> 06, 07, 16, 20!)
        if is_faint or rng.random() < 0.72:
            apply_multiplicative_shadow(img, rng)

    # Inclinacion residual (hasta ±14 deg para cubrir hojas curvadas como 16!)
    if rng.random() < 0.60:
        deg = rng.uniform(-14.0, 14.0)
        bv = tuple(int(v) for v in img[0, 0])
        M = cv2.getRotationMatrix2D((S * 0.5, S * 0.5), deg, 1.0)
        img = cv2.warpAffine(img, M, (S, S), flags=cv2.INTER_LINEAR, borderValue=bv)
        M2 = cv2.getRotationMatrix2D((H2 * 0.5, H2 * 0.5), deg, 1.0)
        hm_reg = cv2.warpAffine(hm_reg, M2, (H2, H2), flags=cv2.INTER_LINEAR, borderValue=0)
        hm_ker = cv2.warpAffine(hm_ker, M2, (H2, H2), flags=cv2.INTER_LINEAR, borderValue=0)
        hm_pol = cv2.warpAffine(hm_pol, M2, (H2, H2), flags=cv2.INTER_LINEAR, borderValue=0)

    img = add_lighting_grain(img, noise_bank, rng, amp=rng.uniform(8, 28), sigma=rng.uniform(1.8, 5.0))
    if rng.random() < 0.22:
        img = cv2.GaussianBlur(img, (3, 3), rng.uniform(0.3, 0.8))

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)), np.stack([hm_reg, hm_ker, hm_pol], axis=0)


def build_batch(pool, real_g, synth_g, hn_imgs, fonts, noise_bank, size: int, seeds: list[int]):
    pairs = list(pool.map(lambda s: generate_scene(real_g, synth_g, hn_imgs, fonts, noise_bank, size, s), seeds))
    return torch.from_numpy(np.stack([p[0] for p in pairs], 0)), torch.from_numpy(np.stack([p[1] for p in pairs], 0))


def region_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    t_reg = targets[:, 0:1]
    t_ker = targets[:, 1:2]
    t_pol = targets[:, 2:3]

    # Canales 0 (text_region) y 1 (line_kernel) con OHEM hard-negative mining
    l_rk = logits[:, 0:2]
    t_rk = targets[:, 0:2]
    p_rk = probs[:, 0:2]
    bce_rk = F.binary_cross_entropy_with_logits(l_rk, t_rk, reduction="none")

    pos_w = 1.0 + 4.5 * t_rk
    fp_w = torch.where((t_rk < 0.05) & (p_rk > 0.12), torch.full_like(t_rk, 3.0), torch.ones_like(t_rk))
    ch_w = torch.tensor([1.0, 1.35], device=logits.device).view(1, 2, 1, 1)
    weighted_bce = bce_rk * pos_w * fp_w * ch_w

    # OHEM: top 15% de negativos mas dificiles reciben refuerzo moderado sin matar recall
    neg_mask = (t_rk < 0.05).float()
    neg_loss = (bce_rk * neg_mask).flatten(1)
    k = max(1, int(neg_loss.shape[1] * 0.15))
    top_neg, _ = torch.topk(neg_loss, k=k, dim=1)
    loss_ohem = top_neg.mean()

    # Dice por canal (evita colapso en imagenes con texto chico)
    inter = (p_rk * t_rk).sum(dim=(0, 2, 3))
    denom = p_rk.sum(dim=(0, 2, 3)) + t_rk.sum(dim=(0, 2, 3)) + 1.0
    loss_dice = (1.0 - (2.0 * inter + 1.0) / denom).mean()

    # Canal 2 (polarity_light) SOLO donde hay texto valido
    pol_mask = (t_reg > 0.35).float()
    pol_bce = F.binary_cross_entropy_with_logits(logits[:, 2:3], t_pol, reduction="none")
    loss_pol = (pol_bce * pol_mask).sum() / torch.clamp(pol_mask.sum(), min=1.0)

    return weighted_bce.mean() + 0.18 * loss_ohem + 0.40 * loss_dice + 0.30 * loss_pol


def save_debug_overlays(onnx_path: Path, max_side: int = 704):
    DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    gt = json.loads(GT_FILE.read_text(encoding="utf-8"))
    check_ids = {"01", "03", "07", "08", "09", "10", "12", "13", "16", "19", "20", "amigos", "cartel"}

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])

    print("\n=== STAGE 2 REAL-PHOTO SANITY CHECK ===", flush=True)
    for it in gt["items"]:
        if it["id"] not in check_ids:
            continue
        p = Path(it["file"])
        if not p.is_absolute():
            p = ROOT / p
        raw = cv2.imread(str(p))
        if raw is None:
            continue
        # Enderezar usando GT para aislar evaluacion de Etapa 2
        k_cw = (int(it.get("true_rot_cw", 0)) // 90) % 4
        if k_cw == 1:
            raw = cv2.rotate(raw, cv2.ROTATE_90_CLOCKWISE)
        elif k_cw == 2:
            raw = cv2.rotate(raw, cv2.ROTATE_180)
        elif k_cw == 3:
            raw = cv2.rotate(raw, cv2.ROTATE_90_COUNTERCLOCKWISE)
        skew = float(it.get("skew_approx_deg", 0.0))
        if abs(skew) >= 2.0:
            h, w = raw.shape[:2]
            M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), skew, 1.0)
            raw = cv2.warpAffine(raw, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=(220, 220, 220))

        sh, sw = raw.shape[:2]
        sc = min(1.0, max_side / float(max(sw, sh)))
        in_w = max(64, int(round((sw * sc) / 32.0)) * 32)
        in_h = max(64, int(round((sh * sc) / 32.0)) * 32)
        rz = cv2.resize(raw, (in_w, in_h), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(rz, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        inp = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None, ...])
        t0 = time.perf_counter()
        maps = sess.run(["maps"], {"image": inp})[0][0]
        ms = (time.perf_counter() - t0) * 1000.0
        reg, ker, pol = maps[0], maps[1], maps[2]
        reg_u8 = (cv2.resize(reg, (in_w, in_h)) > 0.38).astype(np.uint8)
        ker_u8 = (cv2.resize(ker, (in_w, in_h)) > 0.42).astype(np.uint8)
        n_cc, _ = cv2.connectedComponents(ker_u8)
        cov = float(reg_u8.mean()) * 100.0
        pol_mean = float(pol[reg > 0.38].mean()) if (reg > 0.38).any() else 0.0

        ov = rz.copy()
        ov[reg_u8 == 0] = (ov[reg_u8 == 0] * 0.42).astype(np.uint8)
        ov[ker_u8 > 0] = np.clip(ov[ker_u8 > 0] * 0.65 + np.array([224, 75, 26]) * 0.35, 0, 255).astype(np.uint8)
        cv2.imwrite(str(DEBUG_DIR / f"{it['id']}_stage2.jpg"), ov, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        print(
            f"  {it['id']:6s} | {in_w}x{in_h} | cov={cov:4.1f}% | kernels={n_cc-1:2d} | light_pol={pol_mean:.2f} | {ms:5.1f} ms",
            flush=True,
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=32)
    ap.add_argument("--steps", type=int, default=75)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2.0e-3)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--reset-best", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()

    if args.eval_only:
        save_debug_overlays(REG_ONNX)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    print(f"Entrenando HandwareRegionNet en {device} (bf16={use_bf16}, ep={args.epochs}, st={args.steps}, bs={args.batch}, sz={args.size})", flush=True)

    real_g, synth_g, hn_imgs, fonts = load_pools()
    noise_bank = build_noise_bank(args.size, count=24)

    gen_pool = ThreadPoolExecutor(max_workers=6)
    prefetch_pool = ThreadPoolExecutor(max_workers=1)

    val_batches = []
    for vb in range(6):
        seeds = [700000 + vb * args.batch + k for k in range(args.batch)]
        val_batches.append(build_batch(gen_pool, real_g, synth_g, hn_imgs, fonts, noise_bank, args.size, seeds))

    model = HandwareRegionNet(base=36).to(device)
    print(f"Parametros region_selector: {sum(p.numel() for p in model.parameters()):,}", flush=True)

    best_val = 1e9
    if args.resume and REG_CKPT.exists():
        ck = torch.load(REG_CKPT, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["state_dict"])
        if not args.reset_best:
            best_val = float(ck.get("val_loss", 1e9))
        print(f"Reanudando desde {REG_CKPT} (best_val={'RESET' if args.reset_best else f'{best_val:.4f}'})", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=6e-5)

    t_start = time.time()
    seed_cursor = 200000 if args.resume else 5000

    try:
        for ep in range(1, args.epochs + 1):
            model.train()
            tr_loss = 0.0

            def next_seeds():
                nonlocal seed_cursor
                s = list(range(seed_cursor, seed_cursor + args.batch))
                seed_cursor += args.batch
                return s

            fut = prefetch_pool.submit(build_batch, gen_pool, real_g, synth_g, hn_imgs, fonts, noise_bank, args.size, next_seeds())
            for st in range(args.steps):
                xc, yc = fut.result()
                if st + 1 < args.steps:
                    fut = prefetch_pool.submit(build_batch, gen_pool, real_g, synth_g, hn_imgs, fonts, noise_bank, args.size, next_seeds())
                x = xc.to(device, non_blocking=True)
                y = yc.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    logits = model(x)
                    loss = region_loss(logits, y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 4.0)
                opt.step()
                tr_loss += float(loss.item())
            sched.step()
            tr_loss /= max(1, args.steps)

            model.eval()
            va_loss = 0.0
            va_iou = [0.0, 0.0]
            neg_fp_sum = 0.0
            neg_px_sum = 0
            with torch.no_grad():
                for xc, yc in val_batches:
                    x, y = xc.to(device), yc.to(device)
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                        logits = model(x)
                        va_loss += float(region_loss(logits, y).item())
                    p = torch.sigmoid(logits.float())
                    for c in range(2):
                        pm = p[:, c] > 0.40
                        tm = y[:, c] > 0.35
                        inter = (pm & tm).sum().item()
                        union = (pm | tm).sum().item() + 1e-6
                        va_iou[c] += inter / union
                    # FPR en negativos puros
                    pure_neg_mask = (y[:, 0].amax(dim=(1, 2)) < 0.05)
                    if pure_neg_mask.any():
                        pn_p = p[pure_neg_mask, 0] > 0.38
                        neg_fp_sum += float(pn_p.sum().item())
                        neg_px_sum += int(pn_p.numel())

            va_loss /= max(1, len(val_batches))
            va_iou = [v / max(1, len(val_batches)) for v in va_iou]
            fpr = (neg_fp_sum / max(1, neg_px_sum)) * 100.0
            mark = ""
            if va_loss < best_val:
                best_val = va_loss
                torch.save({"state_dict": model.state_dict(), "base": 36, "val_loss": best_val, "val_iou": va_iou, "neg_fpr": fpr}, REG_CKPT)
                mark = " *BEST*"
            elapsed = time.time() - t_start
            print(
                f"Ep {ep:02d}/{args.epochs} ({elapsed:5.1f}s) | tr={tr_loss:.4f} va={va_loss:.4f} | "
                f"IoU reg={va_iou[0]:.3f} ker={va_iou[1]:.3f} | negFPR={fpr:.2f}%{mark}",
                flush=True,
            )
    finally:
        prefetch_pool.shutdown(wait=False)
        gen_pool.shutdown(wait=False)

    # Exportar ONNX autocontenido con ejes dinamicos H/W
    ckpt = torch.load(REG_CKPT, map_location="cpu", weights_only=False)
    core = HandwareRegionNet(base=ckpt["base"])
    core.load_state_dict(ckpt["state_dict"])
    core.eval()
    wrapper = HandwareRegionOnnxWrapper(core).eval()

    dummy = torch.randn(1, 3, 512, 512, dtype=torch.float32)
    export_kw = dict(
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["image"],
        output_names=["maps"],
        dynamic_axes={
            "image": {0: "batch", 2: "height", 3: "width"},
            "maps": {0: "batch", 2: "out_h", 3: "out_w"},
        },
    )
    try:
        torch.onnx.export(wrapper, dummy, str(REG_ONNX), dynamo=False, **export_kw)
    except TypeError:
        torch.onnx.export(wrapper, dummy, str(REG_ONNX), **export_kw)

    sidecar = Path(str(REG_ONNX) + ".data")
    om = onnx.load(str(REG_ONNX), load_external_data=True)
    onnx.save_model(om, str(REG_ONNX), save_as_external_data=False)
    if sidecar.exists():
        sidecar.unlink()
    onnx.checker.check_model(str(REG_ONNX))

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(REG_ONNX), sess_options=so, providers=["CPUExecutionProvider"])
    test_in = np.random.rand(1, 3, 640, 480).astype(np.float32)
    with torch.no_grad():
        pt_o = wrapper(torch.from_numpy(test_in)).numpy()
    ort_o = sess.run(["maps"], {"image": test_in})[0]
    diff = float(np.max(np.abs(pt_o - ort_o)))
    sz_mb = REG_ONNX.stat().st_size / (1024.0 * 1024.0)
    print(f"REGION ONNX OK: {REG_ONNX} ({sz_mb:.2f} MB) | max_diff={diff:.2e}", flush=True)

    save_debug_overlays(REG_ONNX)


if __name__ == "__main__":
    main()
