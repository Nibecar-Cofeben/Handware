r"""Entrenamiento de Etapa 3 (HandwareSplitterNet -> letter_splitter.onnx) en RTX 4070.

Genera tiras empaquetadas (256x640, 3 renglones normalizados a char_h ~ 36..62 px, media 48 px)
con pares pegados/solapados, trazos partidos (E/H/T/Ñ/I), espacios variables, renglones,
resaltadores neon, lapiz muy suave (07), sombras, brillo plastico (amigos), fondo oscuro (cartel),
marcos/llaves residuales (target=0).

Loss especializada:
  - Weighted BCE + Dice [1.0, 2.2, 1.5]
  - Penalizacion de valle inter-caracter (6x sobre char_center entre dos letras pegadas!)
  - Penalizacion de espacio inter-palabra (5x sobre word_affinity en espacios reales!)

Uso:
    .\.venv\Scripts\python.exe modelo/train_letter_splitter.py --epochs 30 --steps 80 --batch 16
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

from splitter_model import HandwareSplitterNet, HandwareSplitterOnnxWrapper

ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "datos" / "dataset"
MINED_DIR = ROOT / "datos" / "extra_mined"
SYNTH_DIR = ROOT / "datos" / "extra_synth"
OUT_DIR = Path(__file__).resolve().parent
SPL_CKPT = OUT_DIR / "letter_splitter_best.pt"
SPL_ONNX = OUT_DIR / "letter_splitter.onnx"

STRIP_H = 256
STRIP_W = 640

_gx = np.linspace(-2.5, 2.5, 65, dtype=np.float32)
_GAUSS = np.exp(-0.5 * (_gx[None, :] ** 2 + _gx[:, None] ** 2)).astype(np.float32)


def put_gaussian(hm: np.ndarray, cx: float, cy: float, sx: float, sy: float, val: float = 1.0):
    H, W = hm.shape
    rx = max(2, int(math.ceil(max(0.75, sx) * 2.5)))
    ry = max(2, int(math.ceil(max(0.75, sy) * 2.5)))
    icx, icy = int(round(cx)), int(round(cy))
    tw, th = 2 * rx + 1, 2 * ry + 1
    x0, y0 = icx - rx, icy - ry
    x1, y1 = x0 + tw, y0 + th
    if x1 <= 0 or y1 <= 0 or x0 >= W or y0 >= H:
        return
    stamp = cv2.resize(_GAUSS, (tw, th), interpolation=cv2.INTER_LINEAR)
    if val != 1.0:
        stamp = stamp * val
    dx0, dy0 = max(0, x0), max(0, y0)
    dx1, dy1 = min(W, x1), min(H, y1)
    np.maximum(hm[dy0:dy1, dx0:dx1], stamp[dy0 - y0 : dy1 - y0, dx0 - x0 : dx1 - x0], out=hm[dy0:dy1, dx0:dx1])


def crop_tight(im: np.ndarray) -> np.ndarray | None:
    ys, xs = np.where(im > 26)
    if len(xs) < 6:
        return None
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    return np.ascontiguousarray(im[y0:y1, x0:x1])


WIDE_LABELS = {"M", "W", "Ñ", "ENYE", "H", "U", "A", "O", "G", "Q"}


def load_glyph_pool():
    real_g, synth_g = [], []
    wide_real_g, wide_synth_g = [], []
    narrow_real_g = []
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
                    lab = str(it.get("label", "")).upper()
                    real_g.append((c, lab in WIDE_LABELS))
                    if lab in WIDE_LABELS:
                        wide_real_g.append((c, True))
                    elif lab in ("I", "L", "1", "J"):
                        narrow_real_g.append((c, False))
    if MINED_DIR.exists():
        for p in list(MINED_DIR.rglob("*.png"))[:1500]:
            im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if im is not None:
                c = crop_tight(im)
                if c is not None:
                    lab = p.parent.name.upper()
                    is_w = lab in WIDE_LABELS
                    real_g.append((c, is_w))
                    if is_w:
                        wide_real_g.append((c, True))
                    elif lab in ("I", "L", "1", "J"):
                        narrow_real_g.append((c, False))
    if SYNTH_DIR.exists():
        all_syn = list(SYNTH_DIR.rglob("*.png"))
        random.Random(42).shuffle(all_syn)
        for p in all_syn[:2200]:
            im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if im is not None:
                c = crop_tight(im)
                if c is not None:
                    lab = p.parent.name.upper()
                    is_w = lab in WIDE_LABELS
                    synth_g.append((c, is_w))
                    if is_w:
                        wide_synth_g.append((c, True))
    print(
        f"Splitter pool -> reales: {len(real_g)} (anchas: {len(wide_real_g)}, finas: {len(narrow_real_g)}) | "
        f"tipografias: {len(synth_g)} (anchas: {len(wide_synth_g)})",
        flush=True,
    )
    return real_g, synth_g, wide_real_g, wide_synth_g, narrow_real_g


def stamp_char_region(hm_reg: np.ndarray, x: int, y: int, w: int, h: int, g_res: np.ndarray):
    H2, W2 = hm_reg.shape
    x0 = max(0, x // 2)
    y0 = max(0, y // 2)
    x1 = min(W2, max(x0 + 1, (x + w + 1) // 2))
    y1 = min(H2, max(y0 + 1, (y + h + 1) // 2))
    tw, th = x1 - x0, y1 - y0
    if tw >= 2 and th >= 2:
        sub = cv2.resize(g_res, (tw, th), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        k = max(3, min(7, (min(tw, th) // 5) | 1))
        sub = cv2.dilate(sub, np.ones((k, k), np.float32))
        sub = cv2.GaussianBlur(sub, (k, k), 0)
        mv = float(sub.max())
        if mv > 0.05:
            sub = np.clip(sub / mv * 0.96, 0.0, 1.0)
            np.maximum(hm_reg[y0:y1, x0:x1], sub, out=hm_reg[y0:y1, x0:x1])
    # Refuerzo suave en el centro
    put_gaussian(hm_reg, (x + w * 0.5) * 0.5, (y + h * 0.5) * 0.5, max(1.3, w * 0.19), max(1.6, h * 0.22), 1.0)


def generate_strip_sheet(real_g, synth_g, wide_real_g, wide_synth_g, narrow_real_g, seed: int):
    rng = random.Random(seed)
    H, W = STRIP_H, STRIP_W
    H2, W2 = H // 2, W // 2

    hm_reg = np.zeros((H2, W2), dtype=np.float32)
    hm_ctr = np.zeros((H2, W2), dtype=np.float32)
    hm_aff = np.zeros((H2, W2), dtype=np.float32)
    m_valley = np.zeros((H2, W2), dtype=np.float32)
    m_space = np.zeros((H2, W2), dtype=np.float32)
    m_anti_split = np.zeros((H2, W2), dtype=np.float32)

    # Fondo base neutro de hoja
    base_v = rng.randint(196, 240)
    img = np.full((H, W, 3), (base_v, base_v, base_v), dtype=np.uint8)

    # 3 bandas/tiras horizontales simulando el empaquetado de Etapa 3 (gutter de 12px entre tiras)
    n_strips = rng.choices([2, 3], weights=[0.25, 0.75])[0]
    band_h = (H - (n_strips - 1) * 12) // n_strips

    for si in range(n_strips):
        by0 = si * (band_h + 12)
        by1 = by0 + band_h

        # Cada tira puede tener su propia polaridad, tinta, fuente y estilo!
        style = rng.choices(
            ["paper_black", "paper_pencil", "paper_faint", "paper_blue", "paper_highlight", "dark_sign", "framed_red", "colored_card"],
            weights=[0.24, 0.14, 0.12, 0.12, 0.12, 0.10, 0.08, 0.08],
        )[0]

        if style == "dark_sign":
            v = rng.randint(18, 52)
            bg_c = (v, v, v + rng.randint(-3, 5))
            ink = np.array([rng.randint(210, 250)] * 3, dtype=np.float32)
            use_synth = rng.random() < 0.80
        elif style == "colored_card":
            bg_c = rng.choice([(40, 110, 32), (185, 102, 22), (35, 196, 228), (38, 40, 180)])
            light_bg = sum(bg_c) >= 380
            ink = np.array([22.0, 22.0, 25.0], dtype=np.float32) if light_bg else np.array([244.0, 244.0, 246.0], dtype=np.float32)
            use_synth = rng.random() < 0.72
        elif style == "framed_red":
            v = rng.randint(200, 238)
            bg_c = (v, v, v)
            ink = np.array([rng.randint(45, 85), rng.randint(32, 62), rng.randint(155, 215)], dtype=np.float32)
            use_synth = rng.random() < 0.82
        else:
            # Papel con iluminacion real (desde tenue 110 hasta brillante 244!)
            v = rng.randint(110, 244)
            bg_c = (v, min(255, v + rng.randint(-5, 4)), min(255, v + rng.randint(-8, 5)))
            if style == "paper_faint":
                iv = int(round(v * rng.uniform(0.45, 0.72)))
                ink = np.array([iv, iv, iv], dtype=np.float32)
            elif style == "paper_pencil":
                iv = int(round(v * rng.uniform(0.32, 0.56)))
                ink = np.array([iv, iv, iv], dtype=np.float32)
            elif style == "paper_blue":
                ink = np.array([min(220, int(v * 0.76)), int(v * 0.26), int(v * 0.14)], dtype=np.float32)
            else:
                iv = rng.randint(8, max(18, int(v * 0.28)))
                ink = np.array([iv, iv, iv], dtype=np.float32)
            use_synth = rng.random() < 0.16

        strip = np.full((band_h, W, 3), bg_c, dtype=np.uint8)

        # Gradiente de luz dentro de la tira (simula sombra de celular / brillo de plastico)
        amp = rng.uniform(8, 34)
        gx = rng.uniform(-amp, amp)
        gy = rng.uniform(-amp * 0.5, amp * 0.5)
        corners = np.array([[-gx - gy, gx - gy], [-gx + gy, gx + gy]], dtype=np.float32) * 0.5
        strip = np.clip(strip.astype(np.float32) + cv2.resize(corners, (W, band_h))[..., None], 0, 255).astype(np.uint8)

        # Renglones horizontales / subrayado / borde residual (target = 0!)
        if style.startswith("paper") and rng.random() < 0.78:
            lcol = (rng.randint(148, 200), rng.randint(144, 195), rng.randint(138, 190))
            ry_base = int(band_h * rng.uniform(0.68, 0.86))
            slope = rng.uniform(-0.02, 0.02)
            cv2.line(strip, (0, ry_base), (W, int(round(ry_base + slope * W))), lcol, rng.choice([1, 1, 2]), cv2.LINE_AA)
            if rng.random() < 0.35:
                ry_top = max(2, ry_base - rng.randint(38, 56))
                cv2.line(strip, (0, ry_top), (W, int(round(ry_top + slope * W))), lcol, 1, cv2.LINE_AA)

        # Resaltador neon en papel
        if style == "paper_highlight" or (style.startswith("paper") and rng.random() < 0.18):
            ov = strip.copy()
            hl = rng.choice([(85, 235, 130), (95, 240, 240), (185, 145, 245)])
            hx0 = rng.randint(8, 140)
            hx1 = rng.randint(W // 2, W - 12)
            cv2.rectangle(ov, (hx0, rng.randint(8, 16)), (hx1, band_h - rng.randint(6, 14)), hl, -1)
            cv2.addWeighted(ov, 0.36, strip, 0.64, 0, strip)

        # Borde de caja/subrayado tocando las letras (como 01 y 08 -> target = 0!)
        if style.startswith("paper") and rng.random() < 0.25:
            bcol = tuple(int(c) for c in ink) if rng.random() < 0.5 else (45, 45, 185)
            bx = rng.randint(2, 16)
            cv2.line(strip, (bx, 4), (bx, band_h - 4), bcol, 2)
            if rng.random() < 0.5:
                cv2.line(strip, (4, band_h - 4), (W - 4, band_h - 4), bcol, 2)

        # Tira vacia ocasional (ruido/borde que se coló de Etapa 2 -> target = 0!)
        if rng.random() < 0.05:
            img[by0:by1, :] = strip
            continue

        # Fragmentos de renglon vecino recortado en bordes sup/inf (target=0! evita doble conteo)
        if rng.random() < 0.28:
            edge_y = 0 if rng.random() < 0.5 else band_h - 4
            for _ex in range(rng.randint(4, 10)):
                ex0 = rng.randint(10, W - 36)
                cv2.rectangle(strip, (ex0, edge_y), (ex0 + rng.randint(8, 22), edge_y + 4), tuple(int(c) for c in ink), -1)

        # Modo especial de tira: 12% práctica repetida (21/22), 8% título gigante fino con I angostas (09)
        strip_mode = rng.choices(["normal", "drill", "giant_thin"], weights=[0.80, 0.12, 0.08])[0]
        if strip_mode == "giant_thin":
            char_h = rng.randint(52, min(band_h - 8, 68))
        else:
            char_h = rng.randint(22, min(band_h - 10, 64))
        y_base = (band_h - char_h) // 2 + rng.randint(-4, 4)
        slope = rng.uniform(-0.025, 0.025)
        x_cur = rng.randint(14, 52)
        pool = synth_g if (use_synth and synth_g) else real_g
        wide_pool = wide_synth_g if (use_synth and wide_synth_g) else wide_real_g

        def pick_glyph():
            if wide_pool and rng.random() < 0.32:
                return rng.choice(wide_pool)
            return rng.choice(pool)

        if strip_mode == "drill":
            rep_g, rep_is_wide = pick_glyph()
            n_words = rng.randint(8, 16)
        elif strip_mode == "giant_thin":
            n_words = 1
        else:
            n_words = rng.randint(2, 6)

        for wi in range(n_words):
            if strip_mode == "drill":
                w_len = 1
            elif strip_mode == "giant_thin":
                w_len = rng.randint(6, 10)
            else:
                w_len = rng.randint(2, 9)
            prev_box = None
            last_char_end = None

            for ci in range(w_len):
                if strip_mode == "drill":
                    g, is_wide = rep_g, rep_is_wide
                elif strip_mode == "giant_thin" and narrow_real_g and rng.random() < 0.28:
                    g, is_wide = rng.choice(narrow_real_g)
                else:
                    g, is_wide = pick_glyph()
                gh0, gw0 = g.shape
                ch_i = max(18, min(band_h - 6, int(round(char_h * rng.uniform(0.86, 1.12)))))
                aspect = gw0 / max(1.0, gh0)
                asp_mult = rng.uniform(0.72, 1.10) if strip_mode == "normal" else rng.uniform(0.86, 1.12)
                cw_i = max(7, min(int(ch_i * 1.48), int(round(ch_i * aspect * asp_mult))))
                if x_cur + cw_i >= W - 10:
                    break
                yj = max(2, min(band_h - ch_i - 2, int(round(y_base + x_cur * slope + rng.uniform(-char_h * 0.06, char_h * 0.06)))))

                g_res = cv2.resize(g, (cw_i, ch_i), interpolation=cv2.INTER_AREA if ch_i < gh0 else cv2.INTER_LINEAR)
                if strip_mode == "giant_thin":
                    er = cv2.erode(g_res, np.ones((2, 2), np.uint8), iterations=1)
                    if (er > 30).sum() > ch_i:
                        g_res = er
                elif rng.random() < 0.25:
                    k = np.ones((2, 2), np.uint8)
                    g_res = cv2.dilate(g_res, k, iterations=1) if rng.random() < 0.55 else cv2.erode(g_res, k, iterations=1)
                if cw_i >= 18 and ch_i >= 24 and rng.random() < 0.14:
                    gy_cut = rng.randint(ch_i // 4, (3 * ch_i) // 4)
                    g_res[gy_cut : gy_cut + 2, :] = 0

                a_scale = rng.uniform(0.25, 0.55) if style == "paper_faint" else rng.uniform(0.72, 1.0)
                alpha = (g_res.astype(np.float32) / 255.0) * a_scale
                roi = strip[yj : yj + ch_i, x_cur : x_cur + cw_i].astype(np.float32)
                strip[yj : yj + ch_i, x_cur : x_cur + cw_i] = np.clip(
                    roi * (1.0 - alpha[..., None]) + ink[None, None, :] * alpha[..., None], 0, 255
                ).astype(np.uint8)

                gx0 = x_cur
                gy0 = by0 + yj
                stamp_char_region(hm_reg, gx0, gy0, cw_i, ch_i, g_res)

                cx2 = (gx0 + cw_i * 0.5) * 0.5
                cy2 = (gy0 + ch_i * 0.5) * 0.5
                sx2 = max(0.85, min(3.4, cw_i * 0.115))
                sy2 = max(1.05, min(4.8, ch_i * 0.145))
                put_gaussian(hm_ctr, cx2, cy2, sx2, sy2, 1.0)

                # Máscara anti-doble-pico en patas externas de letras anchas (M, W, Ñ, H, U, A, O, G, Q)
                if (is_wide or cw_i >= ch_i * 0.82) and cw_i >= 16:
                    ay0 = max(0, gy0 // 2)
                    ay1 = min(H2, (gy0 + ch_i) // 2)
                    lx0 = max(0, gx0 // 2)
                    lx1 = min(W2, int(round((gx0 + cw_i * 0.25) * 0.5)))
                    rx0 = max(0, int(round((gx0 + cw_i * 0.75) * 0.5)))
                    rx1 = min(W2, (gx0 + cw_i) // 2)
                    if ay1 > ay0:
                        if lx1 > lx0:
                            sub_m = hm_ctr[ay0:ay1, lx0:lx1] < 0.20
                            m_anti_split[ay0:ay1, lx0:lx1][sub_m] = 1.0
                        if rx1 > rx0:
                            sub_m = hm_ctr[ay0:ay1, rx0:rx1] < 0.20
                            m_anti_split[ay0:ay1, rx0:rx1][sub_m] = 1.0

                cur_box = (gx0, gy0, cw_i, ch_i)
                if prev_box is not None:
                    px, py, pw, ph = prev_box
                    pcx = (px + pw * 0.5) * 0.5
                    pcy = (py + ph * 0.5) * 0.5
                    ax = (pcx + cx2) * 0.5
                    ay = (pcy + cy2) * 0.5
                    span_x = max(2.0, cx2 - pcx)
                    put_gaussian(hm_aff, ax, ay, max(1.2, span_x * 0.34), max(1.2, min(ph, ch_i) * 0.15), 1.0)

                    vx = int(round((px + pw + gx0) * 0.25))
                    vy0 = max(0, int(min(py, gy0) * 0.5))
                    vy1 = min(H2, int(max(py + ph, gy0 + ch_i) * 0.5))
                    if 0 <= vx < W2 and vy1 > vy0:
                        m_valley[vy0:vy1, max(0, vx - 1) : min(W2, vx + 2)] = 1.0

                prev_box = cur_box
                last_char_end = gx0 + cw_i

                if strip_mode == "drill":
                    intra_gap = 0
                elif rng.random() < 0.62:
                    intra_gap = int(round(char_h * rng.uniform(-0.22, 0.02)))
                    # 30% de pares pegados llevan puente horizontal de tinta de 1-2px (mientras m_valley fuerza el valle!)
                    if ci + 1 < w_len and rng.random() < 0.30:
                        by_br = max(2, min(band_h - 3, int(round(yj + ch_i * rng.uniform(0.25, 0.75)))))
                        bx0 = max(0, x_cur + cw_i - 3)
                        bx1 = min(W - 1, x_cur + cw_i + max(2, intra_gap) + 4)
                        cv2.line(strip, (bx0, by_br), (bx1, by_br), tuple(int(c) for c in ink), rng.choice([1, 2]))
                else:
                    intra_gap = int(round(char_h * rng.uniform(0.03, 0.22)))
                x_cur += cw_i + intra_gap

            if strip_mode == "drill":
                # Letras aisladas repetidas (21/22): incluso tocándose por barra superior, aff=0 y m_space=1!
                word_gap = int(round(char_h * rng.uniform(-0.04, 0.36)))
                if last_char_end is not None and wi + 1 < n_words:
                    sx0 = max(0, (last_char_end - 1) // 2)
                    sx1 = min(W2, max(sx0 + 1, (x_cur + max(2, word_gap) + 1) // 2))
                    sy0 = max(0, (by0 + y_base) // 2)
                    sy1 = min(H2, (by0 + y_base + char_h) // 2)
                    if sx1 > sx0 and sy1 > sy0:
                        m_space[sy0:sy1, sx0:sx1] = 1.0
                x_cur += word_gap
            else:
                word_gap = int(round(char_h * rng.uniform(0.36, 0.98)))
                if last_char_end is not None and wi + 1 < n_words:
                    sx0 = max(0, (last_char_end + 3) // 2)
                    sx1 = min(W2, (x_cur + word_gap - 3) // 2)
                    sy0 = max(0, (by0 + y_base) // 2)
                    sy1 = min(H2, (by0 + y_base + char_h) // 2)
                    if sx1 > sx0 and sy1 > sy0:
                        m_space[sy0:sy1, sx0:sx1] = 1.0
                x_cur += word_gap
            if x_cur >= W - 26:
                break

        # Brillo plastico puntual (amigos)
        if style == "framed_red" or rng.random() < 0.16:
            ov = strip.copy()
            cv2.ellipse(ov, (rng.randint(60, W - 60), rng.randint(14, band_h - 14)), (rng.randint(36, 95), rng.randint(10, 26)), rng.randint(-20, 20), 0, 360, (246, 246, 248), -1)
            cv2.GaussianBlur(ov, (17, 17), 0, dst=ov)
            cv2.addWeighted(ov, rng.uniform(0.20, 0.45), strip, rng.uniform(0.55, 0.80), 0, strip)

        # Sombra multiplicativa + gamma/exposicion realista en tiras (07, 16, 20, amigos!)
        if rng.random() < 0.62:
            sh_mask = np.ones((band_h, W), dtype=np.float32)
            sf = rng.uniform(0.38, 0.78)
            if rng.random() < 0.5:
                sx0 = rng.randint(int(W * 0.15), int(W * 0.78))
                if rng.random() < 0.5:
                    sh_mask[:, :sx0] = sf
                else:
                    sh_mask[:, sx0:] = sf
            else:
                pts = np.array([[rng.randint(0, W // 2), 0], [W, 0], [W, band_h], [rng.randint(0, W // 2), band_h]], np.int32)
                cv2.fillPoly(sh_mask, [pts], sf)
            sh_mask = cv2.GaussianBlur(sh_mask, (31, 31), 0)
            strip = np.clip(strip.astype(np.float32) * sh_mask[..., None], 0, 255).astype(np.uint8)
        if rng.random() < 0.52:
            gm = rng.uniform(0.65, 1.72)
            strip = np.clip(np.power(strip.astype(np.float32) / 255.0, gm) * 255.0, 0, 255).astype(np.uint8)

        # Grano fotografico suave
        gn = np.random.randint(-5, 6, (band_h // 2, W // 2, 3), dtype=np.int16)
        gn = cv2.resize(gn.astype(np.float32), (W, band_h), interpolation=cv2.INTER_LINEAR)
        strip = np.clip(strip.astype(np.float32) + gn, 0, 255).astype(np.uint8)
        img[by0:by1, :] = strip

    if rng.random() < 0.22:
        img = cv2.GaussianBlur(img, (3, 3), rng.uniform(0.3, 0.7))

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    x = np.ascontiguousarray(rgb.transpose(2, 0, 1))
    y = np.stack([hm_reg, hm_ctr, hm_aff, m_valley, m_space, m_anti_split], axis=0)
    return x, y


def build_batch(pool, real_g, synth_g, wide_real_g, wide_synth_g, narrow_real_g, seeds: list[int]):
    pairs = list(pool.map(lambda s: generate_strip_sheet(real_g, synth_g, wide_real_g, wide_synth_g, narrow_real_g, s), seeds))
    return torch.from_numpy(np.stack([p[0] for p in pairs], 0)), torch.from_numpy(np.stack([p[1] for p in pairs], 0))


def splitter_loss(logits: torch.Tensor, pack: torch.Tensor) -> torch.Tensor:
    targets = pack[:, 0:3]
    m_valley = pack[:, 3:4]
    m_space = pack[:, 4:5]
    m_anti_split = pack[:, 5:6]
    probs = torch.sigmoid(logits)

    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    pos_w = 1.0 + 4.5 * targets
    hard_neg_w = torch.where((targets < 0.05) & (probs > 0.12), torch.full_like(targets, 4.0), torch.ones_like(targets))

    # Penalizacion de valle inter-caracter (6x) + anti-doble-pico en letras anchas (3.5x) sobre char_center (canal 1)
    valley_w = torch.ones_like(targets)
    valley_w[:, 1:2] = 1.0 + (6.0 * m_valley + 3.5 * m_anti_split) * (1.0 - targets[:, 1:2])

    # Penalizacion de espacio real sobre word_affinity (canal 2)
    space_w = torch.ones_like(targets)
    space_w[:, 2:3] = 1.0 + 4.5 * m_space * (1.0 - targets[:, 2:3])

    ch_w = torch.tensor([1.0, 2.2, 1.5], device=logits.device).view(1, 3, 1, 1)
    loss_bce = (bce * pos_w * hard_neg_w * valley_w * space_w * ch_w).mean()

    inter = (probs * targets).sum(dim=(0, 2, 3))
    denom = probs.sum(dim=(0, 2, 3)) + targets.sum(dim=(0, 2, 3)) + 1.0
    dice = 1.0 - (2.0 * inter + 1.0) / denom
    loss_dice = (dice * torch.tensor([1.0, 2.0, 1.4], device=logits.device)).mean()
    return loss_bce + 0.35 * loss_dice


def save_debug_stage3(splitter_onnx: Path):
    """Sanity check visual rapido corriendo Etapa 2 (region_selector.onnx) -> Etapa 3 sobre fotos reales."""
    reg_onnx = OUT_DIR / "region_selector.onnx"
    gt_file = ROOT / "bench" / "ground_truth.json"
    dbg_dir = ROOT / "bench" / "debug_stage3"
    if not reg_onnx.exists() or not gt_file.exists():
        return
    dbg_dir.mkdir(parents=True, exist_ok=True)
    gt = json.loads(gt_file.read_text(encoding="utf-8"))
    check_ids = {"01", "04", "07", "08", "09", "13", "16", "20", "amigos", "cartel"}

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    reg_sess = ort.InferenceSession(str(reg_onnx), sess_options=so, providers=["CPUExecutionProvider"])
    spl_sess = ort.InferenceSession(str(splitter_onnx), sess_options=so, providers=["CPUExecutionProvider"])

    print("\n=== STAGE 3 REAL-PHOTO SANITY CHECK ===", flush=True)
    for it in gt["items"]:
        if it["id"] not in check_ids:
            continue
        p = Path(it["file"])
        if not p.is_absolute():
            p = ROOT / p
        raw = cv2.imread(str(p))
        if raw is None:
            continue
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
        sc2 = min(1.0, 704.0 / float(max(sw, sh)))
        in_w = max(64, int(round((sw * sc2) / 32.0)) * 32)
        in_h = max(64, int(round((sh * sc2) / 32.0)) * 32)
        rz2 = cv2.resize(raw, (in_w, in_h), interpolation=cv2.INTER_AREA)
        inp2 = np.ascontiguousarray(cv2.cvtColor(rz2, cv2.COLOR_BGR2RGB).astype(np.float32).transpose(2, 0, 1)[None, ...] / 255.0)
        maps = reg_sess.run(["maps"], {"image": inp2})[0][0]
        reg_m, ker_m = maps[0], maps[1]
        hm_h, hm_w = reg_m.shape
        n_cc, lbl = cv2.connectedComponents((ker_m > 0.36).astype(np.uint8))

        ov = raw.copy()
        total_chars = 0
        # Tomar hasta 6 regiones mas grandes para visualizacion rapida
        comps = []
        for cid in range(1, n_cc):
            ys, xs = np.where(lbl == cid)
            if len(xs) < 4:
                continue
            x0 = max(0, int(xs.min() * sw / hm_w) - 10)
            x1 = min(sw, int((xs.max() + 1) * sw / hm_w) + 10)
            y0 = max(0, int(ys.min() * sh / hm_h) - 10)
            y1 = min(sh, int((ys.max() + 1) * sh / hm_h) + 10)
            if (x1 - x0) >= 24 and (y1 - y0) >= 16:
                comps.append(((x1 - x0) * (y1 - y0), x0, y0, x1, y1))
        comps.sort(reverse=True)
        for _, x0, y0, x1, y1 in comps[:14]:
            crop = raw[y0:y1, x0:x1]
            ch_c, cw_c = crop.shape[:2]
            scale = max(0.3, min(2.2, 48.0 / max(12.0, ch_c * 0.72)))
            tw = min(768, max(32, int(round((cw_c * scale) / 16.0)) * 16))
            th = min(160, max(48, int(round((ch_c * scale) / 16.0)) * 16))
            cr = cv2.resize(crop, (tw, th), interpolation=cv2.INTER_LINEAR)
            inp3 = np.ascontiguousarray(cv2.cvtColor(cr, cv2.COLOR_BGR2RGB).astype(np.float32).transpose(2, 0, 1)[None, ...] / 255.0)
            hm3 = spl_sess.run(["heatmaps"], {"strip": inp3})[0][0]
            ctr3 = hm3[1]
            # Picos locales 2D simples
            mx = cv2.dilate(ctr3, np.ones((3, 3), np.float32))
            pks = np.argwhere((ctr3 == mx) & (ctr3 > 0.34))
            total_chars += len(pks)
            cv2.rectangle(ov, (x0, y0), (x1, y1), (224, 75, 26), 2)
            for py, px in pks:
                cx_o = int(x0 + (px * 2.0 / tw) * (x1 - x0))
                cy_o = int(y0 + (py * 2.0 / th) * (y1 - y0))
                cv2.circle(ov, (cx_o, cy_o), max(3, int(ch_c * 0.12)), (74, 128, 18), -1)

        s_out = min(1.0, 960.0 / max(ov.shape[:2]))
        ov_s = cv2.resize(ov, (int(ov.shape[1] * s_out), int(ov.shape[0] * s_out)), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(dbg_dir / f"{it['id']}_stage3.jpg"), ov_s, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        print(f"  {it['id']:6s} | regions={len(comps[:14]):2d} | char_peaks={total_chars:3d}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2.2e-3)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--reset-best", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    print(f"Entrenando HandwareSplitterNet en {device} (bf16={use_bf16}, ep={args.epochs}, st={args.steps}, bs={args.batch})", flush=True)

    real_g, synth_g, wide_real_g, wide_synth_g, narrow_real_g = load_glyph_pool()
    gen_pool = ThreadPoolExecutor(max_workers=6)
    prefetch_pool = ThreadPoolExecutor(max_workers=1)

    val_batches = []
    for vb in range(6):
        seeds = [600000 + vb * args.batch + k for k in range(args.batch)]
        val_batches.append(build_batch(gen_pool, real_g, synth_g, wide_real_g, wide_synth_g, narrow_real_g, seeds))

    model = HandwareSplitterNet(base=36).to(device)
    print(f"Parametros letter_splitter: {sum(p.numel() for p in model.parameters()):,}", flush=True)

    best_val = 1e9
    if args.resume and SPL_CKPT.exists():
        ck = torch.load(SPL_CKPT, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["state_dict"])
        if not args.reset_best:
            best_val = float(ck.get("val_loss", 1e9))
        print(f"Reanudando desde {SPL_CKPT} (best_val={'RESET' if args.reset_best else f'{best_val:.4f}'})", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=6e-5)

    t_start = time.time()
    seed_cursor = 300000 if args.resume else 9000

    try:
        for ep in range(1, args.epochs + 1):
            model.train()
            tr_loss = 0.0

            def next_seeds():
                nonlocal seed_cursor
                s = list(range(seed_cursor, seed_cursor + args.batch))
                seed_cursor += args.batch
                return s

            fut = prefetch_pool.submit(build_batch, gen_pool, real_g, synth_g, wide_real_g, wide_synth_g, narrow_real_g, next_seeds())
            for st in range(args.steps):
                xc, yc = fut.result()
                if st + 1 < args.steps:
                    fut = prefetch_pool.submit(build_batch, gen_pool, real_g, synth_g, wide_real_g, wide_synth_g, narrow_real_g, next_seeds())
                x = xc.to(device, non_blocking=True)
                y = yc.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    logits = model(x)
                    loss = splitter_loss(logits, y)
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
                for xc, yc in val_batches:
                    x, y = xc.to(device), yc.to(device)
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                        logits = model(x)
                        va_loss += float(splitter_loss(logits, y).item())
                    p = torch.sigmoid(logits.float())
                    for c in range(3):
                        pm = p[:, c] > 0.40
                        tm = y[:, c] > 0.35
                        inter = (pm & tm).sum().item()
                        union = (pm | tm).sum().item() + 1e-6
                        va_iou[c] += inter / union
            va_loss /= max(1, len(val_batches))
            va_iou = [v / max(1, len(val_batches)) for v in va_iou]
            mark = ""
            if va_loss < best_val:
                best_val = va_loss
                torch.save({"state_dict": model.state_dict(), "base": 36, "val_loss": best_val, "val_iou": va_iou}, SPL_CKPT)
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

    # Exportar ONNX autocontenido con ejes dinamicos H/W
    ckpt = torch.load(SPL_CKPT, map_location="cpu", weights_only=False)
    core = HandwareSplitterNet(base=ckpt["base"])
    core.load_state_dict(ckpt["state_dict"])
    core.eval()
    wrapper = HandwareSplitterOnnxWrapper(core).eval()

    dummy = torch.randn(1, 3, STRIP_H, STRIP_W, dtype=torch.float32)
    export_kw = dict(
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["strip"],
        output_names=["heatmaps"],
        dynamic_axes={
            "strip": {0: "batch", 2: "height", 3: "width"},
            "heatmaps": {0: "batch", 2: "out_h", 3: "out_w"},
        },
    )
    try:
        torch.onnx.export(wrapper, dummy, str(SPL_ONNX), dynamo=False, **export_kw)
    except TypeError:
        torch.onnx.export(wrapper, dummy, str(SPL_ONNX), **export_kw)

    sidecar = Path(str(SPL_ONNX) + ".data")
    om = onnx.load(str(SPL_ONNX), load_external_data=True)
    onnx.save_model(om, str(SPL_ONNX), save_as_external_data=False)
    if sidecar.exists():
        sidecar.unlink()
    onnx.checker.check_model(str(SPL_ONNX))

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(SPL_ONNX), sess_options=so, providers=["CPUExecutionProvider"])
    test_in = np.random.rand(1, 3, 256, 640).astype(np.float32)
    with torch.no_grad():
        pt_o = wrapper(torch.from_numpy(test_in)).numpy()
    ort_o = sess.run(["heatmaps"], {"strip": test_in})[0]
    diff = float(np.max(np.abs(pt_o - ort_o)))

    t0 = time.perf_counter()
    for _ in range(4):
        sess.run(["heatmaps"], {"strip": test_in})
    ms = (time.perf_counter() - t0) / 4.0 * 1000.0
    sz_mb = SPL_ONNX.stat().st_size / (1024.0 * 1024.0)
    print(f"SPLITTER ONNX OK: {SPL_ONNX} ({sz_mb:.2f} MB) | max_diff={diff:.2e} | 1T-CPU 256x640={ms:.1f} ms", flush=True)
    save_debug_stage3(SPL_ONNX)


if __name__ == "__main__":
    main()
