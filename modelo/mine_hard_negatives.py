r"""Minador de Hard Negatives reales y sinteticos para Etapa 2 (region_selector.onnx).

Lee datos/png/ y datos/extra_noise/ en MODO SOLO LECTURA (nunca los modifica) y guarda
parches negativos en datos/hard_negatives/ (ya excluido de git por /datos/).

Estructura de salida:
  datos/hard_negatives/mined_real/      -> recortes reales sin texto de tus fotos (madera, dedos, espirales, hojas vacias, diagramas)
  datos/hard_negatives/synth_textures/  -> sabanas, frazadas, pliegues, tela, brillo plastico, grillas, stickers, bocetos
  datos/hard_negatives/manual/          -> carpeta vacia lista para que tires fotos reales sin texto (sabanas, mesas, dibujos)

Uso:
    .\.venv\Scripts\python.exe modelo/mine_hard_negatives.py
"""
import math
import random
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PNG_DIR = ROOT / "datos" / "png"
HN_DIR = ROOT / "datos" / "hard_negatives"
MINED_REAL_DIR = HN_DIR / "mined_real"
SYNTH_TEX_DIR = HN_DIR / "synth_textures"
MANUAL_DIR = HN_DIR / "manual"


def save_patch(out_dir: Path, name: str, img: np.ndarray, size: int = 256):
    if img is None or img.size == 0:
        return False
    h, w = img.shape[:2]
    if h < 48 or w < 48:
        return False
    resized = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA if min(h, w) > size else cv2.INTER_LINEAR)
    cv2.imwrite(str(out_dir / f"{name}.jpg"), resized, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    return True


def mine_from_real_photos():
    """Extrae zonas garantizadas SIN texto manuscrito util de datos/png/ (solo lectura)."""
    MINED_REAL_DIR.mkdir(parents=True, exist_ok=True)
    # Coordenadas normalizadas (x0, y0, x1, y1) de zonas estrictamente no-texto
    # (mesa de madera, dedos, espirales, renglones vacios, diagramas geometricos, fondo de pagina)
    zones = {
        "01_": [
            ("fingers", 0.16, 0.78, 0.92, 0.99),
            ("blank_bot_left", 0.04, 0.72, 0.35, 0.88),
        ],
        "02_": [
            ("desk_top", 0.02, 0.00, 0.98, 0.08),
            ("spiral_left", 0.00, 0.10, 0.12, 0.90),
            ("spiral_left_top", 0.00, 0.10, 0.12, 0.48),
            ("spiral_left_bot", 0.00, 0.50, 0.12, 0.92),
        ],
        "03_": [
            ("desk_top", 0.02, 0.00, 0.98, 0.07),
            ("blank_bot_left", 0.05, 0.74, 0.25, 0.98),
            ("fingers_bot", 0.52, 0.84, 0.95, 0.99),
            ("margin_left", 0.00, 0.18, 0.10, 0.75),
            ("diag_rect", 0.22, 0.61, 0.52, 0.76),
            ("diag_globe", 0.60, 0.66, 0.83, 0.82),
        ],
        "07_": [
            ("desk_top", 0.00, 0.00, 0.99, 0.10),
            ("blank_mid_right", 0.55, 0.52, 0.94, 0.78),
            ("blank_bot_left", 0.05, 0.62, 0.45, 0.80),
            ("fingers_bot", 0.22, 0.78, 0.96, 0.99),
        ],
        "09_": [
            ("desk_top", 0.00, 0.00, 0.99, 0.15),
            ("spiral_left", 0.00, 0.16, 0.18, 0.96),
            ("blank_mid_1", 0.22, 0.48, 0.96, 0.78),
            ("blank_mid_2", 0.22, 0.60, 0.72, 0.84),
            ("blank_right", 0.60, 0.30, 0.98, 0.78),
            ("fingers_bot", 0.40, 0.80, 0.95, 0.99),
        ],
        "10_": [
            ("fingers_bot", 0.48, 0.82, 0.95, 0.99),
            ("wordsearch_top", 0.02, 0.32, 0.86, 0.58),
            ("wordsearch_bot", 0.02, 0.54, 0.86, 0.82),
            ("teacher_mark", 0.42, 0.14, 0.80, 0.26),
        ],
        "12_": [
            ("blank_right", 0.68, 0.28, 0.98, 0.72),
            ("fingers_bot", 0.74, 0.70, 0.99, 0.99),
            ("desk_bot", 0.00, 0.84, 0.74, 0.99),
        ],
        "14_": [
            ("blank_bot_1", 0.05, 0.58, 0.95, 0.82),
            ("blank_bot_2", 0.15, 0.65, 0.85, 0.88),
        ],
        "19_": [
            ("desk_right", 0.84, 0.00, 0.99, 0.99),
            ("blank_left", 0.02, 0.05, 0.26, 0.95),
            ("blank_mid_bot", 0.24, 0.60, 0.62, 0.96),
        ],
        "21_": [
            ("spiral_mid", 0.45, 0.05, 0.55, 0.95),
            ("desk_top", 0.00, 0.00, 0.99, 0.06),
        ],
    }

    count = 0
    if not PNG_DIR.exists():
        print("WARN: datos/png/ no existe")
        return 0

    for p in sorted(PNG_DIR.glob("*.png")):
        prefix = p.name[:3]
        if prefix not in zones:
            continue
        img = cv2.imread(str(p))
        if img is None:
            continue
        H, W = img.shape[:2]
        for zname, x0, y0, x1, y1 in zones[prefix]:
            ix0, iy0 = max(0, int(x0 * W)), max(0, int(y0 * H))
            ix1, iy1 = min(W, int(x1 * W)), min(H, int(y1 * H))
            crop = img[iy0:iy1, ix0:ix1]
            if save_patch(MINED_REAL_DIR, f"{prefix}{zname}", crop, 256):
                count += 1
            # Guardar sub-recorte rotado/espejado para mas variedad
            if crop.shape[0] > 120 and crop.shape[1] > 120:
                if save_patch(MINED_REAL_DIR, f"{prefix}{zname}_rot90", cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE), 256):
                    count += 1

    print(f"Parches reales minados (solo lectura): {count} en {MINED_REAL_DIR}", flush=True)
    return count


def make_bedsheet_or_fabric(rng: random.Random, size: int = 320) -> np.ndarray:
    """Genera pliegues realistas de sabana/frazada/tela con ondas multi-frecuencia y trama."""
    # Paleta realista de sabanas/frazadas/paredes/fondos de cama
    palettes = [
        (210, 214, 218), (185, 195, 208), (195, 185, 178), (140, 148, 165),
        (95, 108, 132), (168, 140, 142), (132, 152, 138), (65, 72, 85),
        (225, 222, 214), (112, 96, 86),
    ]
    base = np.array(rng.choice(palettes), dtype=np.float32)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)

    folds = np.zeros((size, size), dtype=np.float32)
    for _ in range(rng.randint(3, 6)):
        ang = rng.uniform(0, math.pi)
        freq = rng.uniform(0.015, 0.065)
        phase = rng.uniform(0, 2 * math.pi)
        amp = rng.uniform(12.0, 34.0)
        proj = xx * math.cos(ang) + yy * math.sin(ang)
        folds += np.sin(proj * freq + phase) * amp
        # Arruga secundaria fina
        if rng.random() < 0.6:
            folds += np.sin(proj * freq * 2.3 + phase * 1.7) * (amp * 0.35)

    # Sombra suave tipo bulto/colchon
    cx, cy = rng.uniform(0.2 * size, 0.8 * size), rng.uniform(0.2 * size, 0.8 * size)
    rad = rng.uniform(0.25 * size, 0.65 * size)
    bump = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * rad * rad)) * rng.uniform(-35, 35)

    img = base[None, None, :] + folds[..., None] + bump[..., None]

    # Patron de tela (rayas, cuadros tipo frazada, flores suaves)
    pat = rng.choices(["plain", "stripes", "plaid", "weave"], weights=[0.35, 0.25, 0.25, 0.15])[0]
    if pat == "stripes":
        step = rng.randint(14, 34)
        col = np.array([rng.randint(30, 220)] * 3, dtype=np.float32)
        mask = ((xx + yy * rng.uniform(-0.2, 0.2)) % step) < rng.randint(2, step // 2)
        img[mask] = img[mask] * 0.72 + col * 0.28
    elif pat == "plaid":
        step = rng.randint(22, 46)
        col1 = np.array([rng.randint(30, 200), rng.randint(30, 200), rng.randint(30, 200)], dtype=np.float32)
        mx = (xx % step) < rng.randint(3, 8)
        my = (yy % step) < rng.randint(3, 8)
        img[mx] = img[mx] * 0.75 + col1 * 0.25
        img[my] = img[my] * 0.75 + col1 * 0.25
    elif pat == "weave":
        weave = (np.sin(xx * 1.1) * np.sin(yy * 1.1)) * rng.uniform(6, 16)
        img += weave[..., None]

    noise = np.random.normal(0, rng.uniform(2.0, 6.0), (size, size, 3)).astype(np.float32)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def make_wood_grain(rng: random.Random, size: int = 320) -> np.ndarray:
    base = np.array([rng.randint(38, 96), rng.randint(68, 132), rng.randint(105, 172)], dtype=np.float32)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    horiz = rng.random() < 0.65
    axis = yy if horiz else xx
    cross = xx if horiz else yy
    warp = np.sin(cross * rng.uniform(0.01, 0.03)) * rng.uniform(8, 22)
    grain = np.sin((axis + warp) * rng.uniform(0.08, 0.25)) * rng.uniform(10, 24)
    grain += np.sin((axis + warp * 0.5) * rng.uniform(0.3, 0.6)) * rng.uniform(3, 8)
    img = base[None, None, :] + grain[..., None]
    noise = np.random.normal(0, 3.0, (size, size, 3)).astype(np.float32)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def make_tile_or_floor(rng: random.Random, size: int = 320) -> np.ndarray:
    v = rng.randint(120, 215)
    img = np.full((size, size, 3), (v, v + rng.randint(-8, 8), v + rng.randint(-12, 10)), dtype=np.float32)
    step = rng.randint(48, 96)
    grout = rng.randint(75, 135)
    for k in range(rng.randint(0, step), size, step):
        cv2.line(img, (k, 0), (k, size), (grout, grout, grout), rng.randint(2, 4))
        cv2.line(img, (0, k), (size, k), (grout, grout, grout), rng.randint(2, 4))
    noise = np.random.normal(0, rng.uniform(3, 9), (size, size, 3)).astype(np.float32)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def make_sketch_or_diagram(rng: random.Random, size: int = 320) -> np.ndarray:
    dark = rng.random() < 0.30
    bg_v = rng.randint(15, 50) if dark else rng.randint(195, 242)
    img = np.full((size, size, 3), (bg_v, bg_v, bg_v), dtype=np.uint8)
    ink = (rng.randint(190, 245), rng.randint(190, 245), rng.randint(190, 245)) if dark else (rng.randint(20, 75), rng.randint(20, 75), rng.randint(20, 80))

    # Renglones o grilla
    if not dark and rng.random() < 0.7:
        step = rng.randint(18, 30)
        for y in range(10, size, step):
            cv2.line(img, (0, y), (size, y), (180, 178, 172), 1)
        if rng.random() < 0.4:
            for x in range(10, size, step):
                cv2.line(img, (x, 0), (x, size), (185, 185, 185), 1)

    # Dibujo tecnico / avion / atomos / stickers / cajas / flechas
    for _ in range(rng.randint(3, 9)):
        kind = rng.choice(["circle", "rect", "arrow", "hatch", "curve", "spiral", "cross"])
        cx, cy = rng.randint(36, size - 36), rng.randint(36, size - 36)
        if kind == "circle":
            r = rng.randint(16, 60)
            cv2.circle(img, (cx, cy), r, ink, rng.randint(1, 3), cv2.LINE_AA)
            cv2.circle(img, (cx, cy), int(r * 0.65), ink, 1, cv2.LINE_AA)
            for a in [0, 60, 120]:
                cv2.ellipse(img, (cx, cy), (r, max(6, r // 3)), a, 0, 360, ink, 1, cv2.LINE_AA)
        elif kind == "rect":
            rw, rh = rng.randint(32, 110), rng.randint(24, 90)
            cv2.rectangle(img, (cx - rw // 2, cy - rh // 2), (cx + rw // 2, cy + rh // 2), ink, rng.randint(1, 3))
        elif kind == "arrow":
            x2, y2 = int(np.clip(cx + rng.randint(-100, 100), 8, size - 8)), int(np.clip(cy + rng.randint(-100, 100), 8, size - 8))
            cv2.arrowedLine(img, (cx, cy), (x2, y2), ink, rng.randint(1, 3), tipLength=0.22)
        elif kind == "hatch":
            for k in range(rng.randint(5, 12)):
                ox = rng.randint(-45, 45)
                oy = rng.randint(-45, 45)
                cv2.line(img, (cx + ox, cy + oy), (cx + ox + 35, cy + oy - 28), ink, 1, cv2.LINE_AA)
        elif kind == "curve":
            pts = np.array([[int(np.clip(cx + rng.randint(-60, 60), 4, size - 4)),
                             int(np.clip(cy + rng.randint(-60, 60), 4, size - 4))] for _ in range(5)], np.int32)
            cv2.polylines(img, [pts], False, ink, rng.randint(1, 3), cv2.LINE_AA)
        elif kind == "spiral":
            for y in range(12, size - 12, 18):
                cv2.ellipse(img, (rng.choice([16, size - 16]), y), (11, 5), 0, 0, 360, ink, 2, cv2.LINE_AA)
        else:
            cv2.line(img, (cx - 40, cy - 30), (cx + 40, cy + 30), ink, 2, cv2.LINE_AA)
            cv2.line(img, (cx + 40, cy - 30), (cx - 40, cy + 30), ink, 2, cv2.LINE_AA)
    return img


def generate_synth_negatives(total: int = 240):
    SYNTH_TEX_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(2026)
    for i in range(total):
        kind = rng.choices(["fabric", "wood", "tile", "sketch"], weights=[0.42, 0.22, 0.16, 0.20])[0]
        if kind == "fabric":
            im = make_bedsheet_or_fabric(rng, 320)
        elif kind == "wood":
            im = make_wood_grain(rng, 320)
        elif kind == "tile":
            im = make_tile_or_floor(rng, 320)
        else:
            im = make_sketch_or_diagram(rng, 320)
        cv2.imwrite(str(SYNTH_TEX_DIR / f"neg_{kind}_{i:03d}.jpg"), im, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    print(f"Texturas sinteticas hard-negative generadas: {total} en {SYNTH_TEX_DIR}", flush=True)


def create_manual_dir():
    MANUAL_DIR.mkdir(parents=True, exist_ok=True)
    readme = MANUAL_DIR / "README.txt"
    if not readme.exists():
        readme.write_text(
            "Tira aca fotos reales SIN texto (sabanas, frazadas, mesas, pared, cuadernos vacios, dibujos, stickers)\n"
            "y volve a correr modelo/train_region_selector.py para endurecer la Etapa 2.\n",
            encoding="utf-8",
        )


def main():
    create_manual_dir()
    mine_from_real_photos()
    generate_synth_negatives(240)


if __name__ == "__main__":
    main()
