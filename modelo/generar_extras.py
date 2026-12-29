"""Genera muestras auxiliares v3 (SIN tocar datos/dataset/ ni datos/fotos/) para reforzar el modelo:
1. datos/extra_synth/<CLASE>/: letras/dígitos imprenta mayúscula en ~129 fuentes reales de Windows
   etiquetadas por estilo (`sans`, `serif`, `hand`), cubriendo imprenta sans-serif, serif bold/display
   (clave para títulos/carteles tipo "MIS MEJORES AMIGOS" y exámenes impresos) y print cursivo limpio.
2. datos/extra_synth_unseen/<CLASE>/: 10 fuentes serif/display ESTRICTAMENTE separadas (nunca vistas
   en entrenamiento ni en prototipos) para evaluar generalización real en tipografías impresas nuevas.
3. datos/extra_noise/: fragmentos reales NO-letra extraídos con la misma binarización adaptativa de
   app/engine.js desde márgenes, espirales, bordes de mesa y zonas vacías de hoja cuadriculada de
   datos/png/ + formas sintéticas duras NO-letra (renglones, grillas, manchas, reflejos, marcos,
   tachones) cuidando de NO incluir formas que imiten letras válidas (I, 1, C, L, O, 0, V).
"""
import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
PNG_DIR = ROOT / "datos" / "png"
SYNTH_DIR = ROOT / "datos" / "extra_synth"
SYNTH_UNSEEN_DIR = ROOT / "datos" / "extra_synth_unseen"
NOISE_DIR = ROOT / "datos" / "extra_noise"
FONTS_DIR = Path(r"C:\Windows\Fonts")

CLASSES = list("0123456789ABCDEFGHIJKLMNÑOPQRSTUVWXYZ")

SANS_FONTS = [
    "arial.ttf", "arialbd.ttf", "ARIALN.TTF", "ARIALNB.TTF", "ariblk.ttf", "ARLRDBD.TTF",
    "calibri.ttf", "calibrib.ttf", "calibril.ttf", "Carlito-Regular.ttf", "Carlito-Bold.ttf",
    "segoeui.ttf", "segoeuib.ttf", "seguisb.ttf", "seguibl.ttf",
    "tahoma.ttf", "tahomabd.ttf", "verdana.ttf", "verdanab.ttf",
    "trebuc.ttf", "trebucbd.ttf", "consola.ttf", "consolab.ttf", "CascadiaMono.ttf",
    "cour.ttf", "courbd.ttf", "lucon.ttf",
    "bahnschrift.ttf", "Candara.ttf", "Candarab.ttf", "corbel.ttf", "corbelb.ttf", "impact.ttf",
    "AGENCYR.TTF", "AGENCYB.TTF", "FRADM.TTF", "FRADMCN.TTF", "FRAHV.TTF", "framd.ttf", "FRAMDCN.TTF",
    "GIL_____.TTF", "GILB____.TTF", "GILC____.TTF", "GILLUBCD.TTF", "GILSANUB.TTF",
    "GOTHIC.TTF", "GOTHICB.TTF", "HATTEN.TTF", "ERASMD.TTF", "ERASDEMI.TTF", "ERASBD.TTF",
    "BRLNSR.TTF", "BRLNSDB.TTF", "BRLNSB.TTF", "MAIAN.TTF",
    "TCB_____.TTF", "TCCB____.TTF", "TCCEB.TTF", "TCM_____.TTF",
    "DejaVuSans.ttf", "DejaVuSans-Bold.ttf", "DejaVuSansCondensed-Bold.ttf",
    "LiberationSans-Regular.ttf", "LiberationSans-Bold.ttf", "LiberationSansNarrow-Bold.ttf",
    "NotoSans-Regular.ttf", "NotoSans-Bold.ttf", "Rubik-Regular.ttf", "Rubik-Bold.ttf",
]

SERIF_TRAIN_FONTS = [
    "times.ttf", "timesbd.ttf", "georgia.ttf", "georgiab.ttf", "cambriab.ttf",
    "pala.ttf", "palab.ttf", "BOOKOS.TTF", "BOOKOSB.TTF", "constan.ttf", "constanb.ttf",
    "GARA.TTF", "GARABD.TTF", "BASKVILL.TTF", "ANTQUAB.TTF", "BKANT.TTF",
    "CENTURY.TTF", "CENSCBK.TTF", "SCHLBKB.TTF",
    "BOD_R.TTF", "BOD_B.TTF", "BOD_CB.TTF", "BOD_BLAR.TTF",
    "CALIST.TTF", "CALISTB.TTF", "ROCK.TTF", "ROCKB.TTF", "ROCKEB.TTF", "ROCCB___.TTF",
    "DejaVuSerif.ttf", "DejaVuSerif-Bold.ttf", "DejaVuSerifCondensed-Bold.ttf",
    "LiberationSerif-Regular.ttf", "LiberationSerif-Bold.ttf",
    "NotoSerif-Regular.ttf", "NotoSerif-Bold.ttf", "Caladea-Regular.ttf", "Caladea-Bold.ttf",
    "LinLibertine_R_G.ttf", "LinLibertine_RB_G.ttf", "PER_____.TTF", "PERB____.TTF",
    "GOUDOS.TTF", "GOUDOSB.TTF", "LBRITE.TTF", "LBRITED.TTF", "BELL.TTF", "BELLB.TTF", "sylfaen.ttf",
    "courbd.ttf", "DejaVuSansMono-Bold.ttf", "LiberationMono-Bold.ttf",
    "DavidLibre-Bold.ttf", "STENCIL.TTF", "BERNHC.TTF",
]

# Fuentes slab-serif / display gruesas que además se renderizan con engrosado bold (clave para C/R/F/I con barra arriba/abajo!)
SLAB_HEAVY_FONTS = [
    "ROCKB.TTF", "ROCKEB.TTF", "ROCCB___.TTF", "courbd.ttf", "DejaVuSerif-Bold.ttf",
    "LiberationSerif-Bold.ttf", "BOOKOSB.TTF", "GARABD.TTF", "SCHLBKB.TTF", "BOD_B.TTF",
    "BOD_BLAR.TTF", "timesbd.ttf", "georgiab.ttf", "cambriab.ttf", "constanb.ttf",
    "DejaVuSansMono-Bold.ttf", "LiberationMono-Bold.ttf", "ariblk.ttf", "impact.ttf",
]

# Fuentes serif / display ESTRICTAMENTE apartadas para validación sin fuga (zero leakage)
SERIF_UNSEEN_VAL_FONTS = [
    "ELEPHNT.TTF", "COOPBL.TTF", "SitkaVF.ttf", "GenBkBasB.ttf", "GenBasB.ttf",
    "Amiri-Bold.ttf", "FELIXTI.TTF", "GLSNECB.TTF", "BRITANIC.TTF", "BOD_PSTC.TTF",
]

HAND_PRINT_FONTS = [
    "comic.ttf", "comicbd.ttf", "Inkfree.ttf", "segoepr.ttf", "segoeprb.ttf",
    "segoesc.ttf", "segoescb.ttf", "mvboli.ttf", "TEMPSITC.TTF", "BRADHITC.TTF", "ITCKRIST.TTF",
]

SEED = 42


def normalize_64(gray_ink: np.ndarray, size: int = 64, padding_pct: int = 14) -> np.ndarray | None:
    ys, xs = np.where(gray_ink > 18)
    if len(xs) < 8:
        return None
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop = gray_ink[y0:y1, x0:x1]
    bh, bw = crop.shape
    pad = round(size * (padding_pct / 100.0))
    inner = max(8, size - 2 * pad)
    scale = min(inner / bw, inner / bh)
    nw = max(1, round(bw * scale))
    nh = max(1, round(bh * scale))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(crop, (nw, nh), interpolation=interp)
    mv = float(resized.max())
    if mv > 0:
        resized = np.clip((resized.astype(np.float32) / mv) * 255.0, 0, 255).astype(np.uint8)
    canvas = np.zeros((size, size), dtype=np.uint8)
    ox = (size - nw) // 2
    oy = (size - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = resized
    return canvas


def engine_extract_ink(bgr: np.ndarray, threshold_c: float = 11.0) -> np.ndarray:
    """Replica exacta de rgbaToGray + extractInkMask de app/engine.js (sin borrado de renglones)."""
    b = bgr[:, :, 0].astype(np.float32)
    g = bgr[:, :, 1].astype(np.float32)
    r = bgr[:, :, 2].astype(np.float32)
    gray = 0.35 * r + 0.55 * g + 0.10 * b
    h, w = gray.shape
    win = max(41, min(89, int(round(min(w, h) * 0.085)) | 1))
    mean = cv2.boxFilter(gray, ddepth=cv2.CV_32F, ksize=(win, win), borderType=cv2.BORDER_REPLICATE)
    diff = mean - gray
    ink = np.where(diff > threshold_c, np.clip(diff * 3.1, 0, 255), 0).astype(np.uint8)
    return ink


def render_font_char(font_path: Path, ch: str, rng: random.Random, clean: bool = False, size: int = 64, heavy_bold: bool = False) -> np.ndarray | None:
    pt = 128 if size >= 96 else 96
    box = 220 if size >= 96 else 180
    try:
        font = ImageFont.truetype(str(font_path), pt)
    except Exception:
        return None
    im = Image.new("L", (box, box), 0)
    draw = ImageDraw.Draw(im)
    bbox = draw.textbbox((0, 0), ch, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    if tw < 4 or th < 6:
        return None
    tx = (box - tw) // 2 - bbox[0]
    ty = (box - th) // 2 - bbox[1]
    draw.text((tx, ty), ch, fill=255, font=font)
    arr = np.array(im, dtype=np.uint8)

    if heavy_bold:
        # Engrosamiento realista de imprenta slab-serif / display pesada + grano/suavizado fotográfico
        k_sz = rng.choice([5, 7]) if size >= 96 else rng.choice([3, 5])
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz))
        arr = cv2.dilate(arr, k, iterations=1)
        arr = cv2.GaussianBlur(arr, (3, 3), rng.uniform(0.5, 1.1))
    elif not clean:
        if rng.random() < 0.30:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            arr = cv2.dilate(arr, k, iterations=1) if rng.random() < 0.55 else cv2.erode(arr, k, iterations=1)
        if rng.random() < 0.45:
            arr = cv2.GaussianBlur(arr, (3, 3), rng.uniform(0.45, 0.85))
    return normalize_64(arr, size=size, padding_pct=14)


def generate_synth_group(
    out_root: Path,
    rel_prefix: str,
    font_groups: list[tuple[str, list[str]]],
    rng: random.Random,
    clean: bool = False,
    size: int = 64,
) -> list[dict]:
    entries = []
    for ch in CLASSES:
        safe = "ENYE" if ch == "Ñ" else ch
        out_dir = out_root / safe
        if out_dir.exists():
            for old in out_dir.glob("*.png"):
                old.unlink()
        out_dir.mkdir(parents=True, exist_ok=True)

        idx = 0
        for style_tag, font_list in font_groups:
            is_heavy = (style_tag == "serif_heavy")
            save_src = "synth_serif" if is_heavy else f"synth_{style_tag}"
            for fn in font_list:
                fp = FONTS_DIR / fn
                if not fp.exists():
                    continue
                norm = render_font_char(fp, ch, rng, clean=clean, size=size, heavy_bold=is_heavy)
                if norm is None:
                    continue
                fname = f"{style_tag}_{safe}_{idx:03d}.png"
                cv2.imwrite(str(out_dir / fname), norm)
                entries.append(
                    {
                        "label": ch,
                        "file": f"{rel_prefix}/{safe}/{fname}",
                        "source": save_src,
                        "font": fn,
                    }
                )
                idx += 1
    return entries


def make_synthetic_noise(rng: random.Random, count: int = 420, size: int = 64) -> list[tuple[np.ndarray, str]]:
    """Formas sintéticas inequívocamente NO-letra (sin imitar I, 1, C, L, O, 0, V)."""
    samples = []
    kinds = [
        "hline",
        "double_hline",
        "dashed_hline",
        "grid_cross",
        "grid_patch",
        "blob",
        "highlighter_bar",
        "dots",
        "glare_specks",
        "frame_corner",
        "frame_strip",
        "scribble",
        "spiral_coil",
        "hatch",
        "wavy_underline",
        "arrow_long",
        "wood_grain",
        "punch_hole",
        "colon",
        "semicolon",
        "quotes",
        "slash_steep",
        "spiral_double_arc",
    ]
    for _ in range(count):
        canvas = np.zeros((64, 64), dtype=np.uint8)
        kind = rng.choice(kinds)
        if kind == "hline":
            # Línea horizontal claramente ancha (w/h > 4)
            y = rng.randint(14, 50)
            dy = rng.randint(-3, 3)
            cv2.line(canvas, (rng.randint(2, 10), y), (rng.randint(54, 62), y + dy), 255, rng.randint(1, 4))
        elif kind == "double_hline":
            y1 = rng.randint(12, 30)
            y2 = y1 + rng.randint(10, 22)
            cv2.line(canvas, (4, y1), (60, y1 + rng.randint(-2, 2)), 255, rng.randint(1, 3))
            cv2.line(canvas, (4, y2), (60, y2 + rng.randint(-2, 2)), 255, rng.randint(1, 3))
        elif kind == "dashed_hline":
            y = rng.randint(20, 44)
            x = rng.randint(4, 10)
            while x < 54:
                seg = rng.randint(6, 12)
                cv2.line(canvas, (x, y), (min(60, x + seg), y), 255, rng.randint(1, 3))
                x += seg + rng.randint(5, 9)
        elif kind == "grid_cross":
            # Múltiples cruces / intersecciones de hoja cuadriculada
            step = rng.randint(14, 24)
            ox = rng.randint(6, 18)
            oy = rng.randint(6, 18)
            thick = rng.randint(1, 2)
            for gx in range(ox, 60, step):
                cv2.line(canvas, (gx, 4), (gx, 60), rng.randint(160, 255), thick)
            for gy in range(oy, 60, step):
                cv2.line(canvas, (4, gy), (60, gy), rng.randint(160, 255), thick)
        elif kind == "grid_patch":
            # Fragmento de grilla parcial con T-junctions y líneas cortadas
            y1, y2 = rng.randint(10, 24), rng.randint(38, 54)
            x1, x2 = rng.randint(10, 24), rng.randint(38, 54)
            cv2.line(canvas, (3, y1), (61, y1), 220, rng.randint(1, 2))
            cv2.line(canvas, (3, y2), (61, y2), 220, rng.randint(1, 2))
            cv2.line(canvas, (x1, 3), (x1, 61), 220, rng.randint(1, 2))
            if rng.random() < 0.7:
                cv2.line(canvas, (x2, 3), (x2, 61), 220, rng.randint(1, 2))
        elif kind == "blob":
            cx, cy = rng.randint(20, 44), rng.randint(20, 44)
            rx, ry = rng.randint(10, 22), rng.randint(8, 22)
            cv2.ellipse(canvas, (cx, cy), (rx, ry), rng.randint(0, 180), 0, 360, 255, -1)
            if rng.random() < 0.5:
                cv2.circle(canvas, (cx + rng.randint(-10, 10), cy + rng.randint(-10, 10)), rng.randint(6, 14), 255, -1)
        elif kind == "highlighter_bar":
            y0 = rng.randint(14, 34)
            h_bar = rng.randint(10, 22)
            cv2.rectangle(canvas, (4, y0), (60, min(60, y0 + h_bar)), 255, -1)
            # Ruido irregular en bordes
            for _k in range(6):
                cv2.circle(canvas, (rng.randint(4, 60), rng.choice([y0, min(60, y0 + h_bar)])), rng.randint(2, 5), 0, -1)
        elif kind == "dots":
            for _d in range(rng.randint(3, 12)):
                cv2.circle(canvas, (rng.randint(8, 56), rng.randint(8, 56)), rng.randint(1, 4), 255, -1)
        elif kind == "glare_specks":
            # Pequeñas manchas irregulares tipo reflejo de folio plástico
            for _d in range(rng.randint(4, 14)):
                cx, cy = rng.randint(6, 58), rng.randint(6, 58)
                cv2.ellipse(canvas, (cx, cy), (rng.randint(1, 6), rng.randint(1, 3)), rng.randint(0, 180), 0, 360, rng.randint(140, 255), -1)
        elif kind == "frame_corner":
            # Esquina fina de recuadro / borde de tabla (distinta a L porque ocupa borde completo o doble línea)
            thick = rng.randint(1, 3)
            side = rng.choice(["tl", "tr", "br"])
            if side == "tl":
                cv2.line(canvas, (6, 8), (60, 8), 255, thick)
                cv2.line(canvas, (6, 8), (6, 58), 255, thick)
                cv2.line(canvas, (14, 16), (56, 16), 180, 1)
            elif side == "tr":
                cv2.line(canvas, (4, 8), (58, 8), 255, thick)
                cv2.line(canvas, (58, 8), (58, 58), 255, thick)
                cv2.line(canvas, (8, 16), (50, 16), 180, 1)
            else:
                cv2.line(canvas, (4, 56), (58, 56), 255, thick)
                cv2.line(canvas, (58, 6), (58, 56), 255, thick)
                cv2.line(canvas, (8, 48), (50, 48), 180, 1)
        elif kind == "frame_strip":
            # Marco rectangular completo o caja de tabla con líneas internas
            cv2.rectangle(canvas, (rng.randint(4, 10), rng.randint(4, 10)), (rng.randint(54, 60), rng.randint(54, 60)), 255, rng.randint(1, 3))
            cv2.line(canvas, (4, rng.randint(24, 40)), (60, rng.randint(24, 40)), 255, rng.randint(1, 2))
            if rng.random() < 0.5:
                cv2.line(canvas, (rng.randint(24, 40), 4), (rng.randint(24, 40), 60), 255, rng.randint(1, 2))
        elif kind == "scribble":
            # Tachón denso de múltiples trazos cruzados
            pts = np.array([[rng.randint(6, 58), rng.randint(6, 58)] for _p in range(rng.randint(9, 18))], dtype=np.int32)
            cv2.polylines(canvas, [pts], False, 255, rng.randint(2, 4))
        elif kind == "spiral_coil":
            # Espiral de cuaderno (varios anillos repetidos)
            n_loops = rng.randint(3, 5)
            horiz = rng.random() < 0.5
            for k in range(n_loops):
                if horiz:
                    cx = int(10 + k * (44 / max(1, n_loops - 1)))
                    cv2.ellipse(canvas, (cx, 32), (6, rng.randint(14, 22)), 0, 0, 360, 255, rng.randint(2, 3))
                else:
                    cy = int(10 + k * (44 / max(1, n_loops - 1)))
                    cv2.ellipse(canvas, (32, cy), (rng.randint(14, 22), 6), 0, 0, 360, 255, rng.randint(2, 3))
        elif kind == "hatch":
            n_lines = rng.randint(4, 7)
            diag = rng.random() < 0.5
            for k in range(n_lines):
                if diag:
                    off = -24 + k * 12
                    cv2.line(canvas, (max(2, off), 4), (min(62, off + 44), 60), 255, rng.randint(1, 2))
                else:
                    y = 8 + k * 8
                    if y < 60:
                        cv2.line(canvas, (4, y), (60, y + rng.randint(-3, 3)), 255, rng.randint(1, 2))
        elif kind == "wavy_underline":
            y0 = rng.randint(22, 42)
            amp = rng.randint(3, 7)
            freq = rng.uniform(0.25, 0.55)
            pts = [[x, int(y0 + amp * np.sin(x * freq))] for x in range(4, 60, 2)]
            cv2.polylines(canvas, [np.array(pts, dtype=np.int32)], False, 255, rng.randint(1, 3))
        elif kind == "arrow_long":
            y = rng.randint(22, 42)
            cv2.line(canvas, (6, y), (56, y), 255, rng.randint(1, 3))
            if rng.random() < 0.5:
                cv2.line(canvas, (46, y - 8), (56, y), 255, rng.randint(1, 3))
                cv2.line(canvas, (46, y + 8), (56, y), 255, rng.randint(1, 3))
            else:
                cv2.line(canvas, (16, y - 8), (6, y), 255, rng.randint(1, 3))
                cv2.line(canvas, (16, y + 8), (6, y), 255, rng.randint(1, 3))
        elif kind == "wood_grain":
            # Vetas paralelas de mesa de madera (p20/p22)
            n_lines = rng.randint(4, 9)
            ang = rng.uniform(-0.35, 0.35)
            for k in range(n_lines):
                y0 = int(6 + k * (52.0 / max(1, n_lines - 1)) + rng.randint(-2, 2))
                y1 = int(np.clip(y0 + ang * 56, 2, 61))
                pts = [[x, int(np.clip(y0 + (y1 - y0) * (x - 4) / 56.0 + rng.uniform(-1.5, 1.5), 1, 62))] for x in range(4, 61, 6)]
                cv2.polylines(canvas, [np.array(pts, dtype=np.int32)], False, rng.randint(110, 255), rng.randint(1, 2))
        elif kind == "punch_hole":
            # Perforación redonda de hoja de carpeta (círculo relleno con sombra interna, distinto a O hueca)
            r = rng.randint(14, 23)
            cx, cy = rng.randint(28, 36), rng.randint(28, 36)
            cv2.circle(canvas, (cx, cy), r, rng.randint(140, 220), -1)
            cv2.circle(canvas, (cx + rng.randint(-2, 2), cy + rng.randint(-2, 2)), max(4, r - 3), rng.randint(200, 255), -1)
        elif kind == "colon":
            # Dos puntos ":" (VERDADERO: -> evita VERDADEROI)
            cx = rng.randint(26, 38)
            r1 = rng.randint(3, 6)
            r2 = rng.randint(3, 6)
            cv2.circle(canvas, (cx + rng.randint(-2, 2), rng.randint(14, 22)), r1, 255, -1)
            cv2.circle(canvas, (cx + rng.randint(-2, 2), rng.randint(42, 50)), r2, 255, -1)
        elif kind == "semicolon":
            # Punto y coma ";"
            cx = rng.randint(28, 38)
            cv2.circle(canvas, (cx, rng.randint(14, 21)), rng.randint(3, 5), 255, -1)
            cv2.circle(canvas, (cx, rng.randint(38, 44)), rng.randint(3, 5), 255, -1)
            cv2.line(canvas, (cx + 1, 42), (cx - rng.randint(5, 9), rng.randint(52, 57)), 255, rng.randint(2, 3))
        elif kind == "quotes":
            # Comillas dobles "" ("VERDADERO" -> evita 7/I/1)
            gap = rng.randint(12, 20)
            x0 = 32 - gap // 2
            x1 = 32 + gap // 2
            y0 = rng.randint(12, 22)
            ln = rng.randint(14, 24)
            dx = rng.randint(-6, 6)
            th = rng.randint(2, 4)
            cv2.line(canvas, (x0, y0), (x0 + dx, y0 + ln), 255, th)
            cv2.line(canvas, (x1, y0), (x1 + dx, y0 + ln), 255, th)
        elif kind == "slash_steep":
            # Barra inclinada "/" o "\" (35°-58° de la vertical, distinta a I/1 vertical; arregla NARIOS/ -> NARIOSI)
            if rng.random() < 0.75:
                x0, y0 = rng.randint(42, 56), rng.randint(8, 18)
                x1, y1 = rng.randint(8, 22), rng.randint(46, 56)
            else:
                x0, y0 = rng.randint(8, 22), rng.randint(8, 18)
                x1, y1 = rng.randint(42, 56), rng.randint(46, 56)
            cv2.line(canvas, (x0, y0), (x1, y1), 255, rng.randint(2, 4))
        elif kind == "comma":
            # Coma manuscrita corta con cabeza redonda + colita curva (SOLO, -> evita SOLOI)
            cx, cy = rng.randint(30, 38), rng.randint(20, 28)
            cv2.circle(canvas, (cx, cy), rng.randint(4, 7), 255, -1)
            pts = np.array([[cx + 2, cy + 2], [cx, cy + 12], [cx - rng.randint(7, 13), cy + rng.randint(18, 24)]], dtype=np.int32)
            cv2.polylines(canvas, [pts], False, 255, rng.randint(2, 4))
        elif kind == "spiral_double_arc":
            # Alambre doble de espiral de cuaderno (borde izquierdo de p18/p02/p16)
            y1 = rng.randint(14, 26)
            y2 = y1 + rng.randint(12, 20)
            thick = rng.randint(2, 4)
            cv2.ellipse(canvas, (32, y1 + 8), (24, 10), rng.randint(-12, 12), 180, 360, 255, thick)
            cv2.ellipse(canvas, (32, y2 + 8), (24, 10), rng.randint(-12, 12), 180, 360, 255, thick)
            if rng.random() < 0.6:
                cv2.circle(canvas, (rng.choice([12, 52]), (y1 + y2) // 2 + 4), rng.randint(5, 9), 180, -1)
        elif kind == "checkmark_wide":
            # Tilde de corrección asimétrica ancha (cola derecha larga, nunca simétrica como V)
            x0, y0 = rng.randint(6, 12), rng.randint(34, 44)
            xm, ym = rng.randint(16, 23), rng.randint(46, 55)
            x1, y1 = rng.randint(50, 60), rng.randint(8, 20)
            th = rng.randint(2, 4)
            cv2.line(canvas, (x0, y0), (xm, ym), 255, th)
            cv2.line(canvas, (xm, ym), (x1, y1), 255, th)

        if rng.random() < 0.7:
            canvas = cv2.GaussianBlur(canvas, (3, 3), rng.uniform(0.4, 0.9))
        norm = normalize_64(canvas, size=size, padding_pct=14)
        if norm is not None:
            samples.append((norm, f"syn_{kind}"))
    return samples


def harvest_real_noise_from_pages(rng: random.Random, size: int = 64) -> list[tuple[np.ndarray, str, str]]:
    """Extrae recortes reales 100% PUROS de _NOISE_ usando la binarización exacta de engine.js:
    1) Renglones horizontales continuos (w/h >= 5.0, espesor vertical <= 3.5px, cobertura >= 70%)
    2) Manchas sólidas / bordes de mesa / dedos / sombras en los bordes (fill >= 0.56, nunca trazos ni letras)
    3) Parches puros de grilla / rayas finas en hoja cuadriculada p20 (sin trazos gruesos de letras)
    """
    pngs = sorted(PNG_DIR.glob("*.png"))
    collected: list[tuple[np.ndarray, str, str]] = []

    for p in pngs:
        bgr = cv2.imread(str(p))
        if bgr is None:
            continue
        h, w = bgr.shape[:2]
        scale = 1400.0 / max(w, h)
        small = cv2.resize(bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        sh, sw = small.shape[:2]
        ink = engine_extract_ink(small, threshold_c=11.0)

        n_lbl, lbl_map, stats, _ = cv2.connectedComponentsWithStats((ink > 0).astype(np.uint8), connectivity=8)
        bx_lim = max(8, int(sw * 0.05))
        by_lim = max(8, int(sh * 0.05))

        blob_cands = []
        hline_cands = []

        for cid in range(1, n_lbl):
            x, y, bw, bh, area = stats[cid]
            if area < 30 or bw < 8 or bh < 2:
                continue
            if bw > sw * 0.45 or bh > sh * 0.45:
                continue

            sub_mask = (lbl_map[y : y + bh, x : x + bw] == cid)
            aspect = bw / max(1.0, float(bh))
            fill = area / float(bw * bh)

            # 1) Renglón horizontal fino continuo (jamás palabras impresas ni letras)
            if bw >= 48 and bh <= 12 and aspect >= 5.0:
                col_counts = sub_mask.sum(axis=0)
                col_cov = float((col_counts > 0).mean())
                med_thick = float(np.median(col_counts[col_counts > 0])) if (col_counts > 0).any() else 99.0
                if col_cov >= 0.75 and med_thick <= 3.5:
                    sub_ink = np.where(sub_mask, ink[y : y + bh, x : x + bw], 0)
                    norm = normalize_64(sub_ink, size=size, padding_pct=14)
                    if norm is not None:
                        hline_cands.append(norm)
                    continue

            # 2) Manchas sólidas / bordes de mesa / dedos / sombras en franja exterior (jamás letras huecas ni palos I/1)
            in_outer = (x <= bx_lim) or (x + bw >= sw - bx_lim) or (y <= by_lim) or (y + bh >= sh - by_lim)
            if in_outer and area >= 220 and fill >= 0.58 and 0.45 <= aspect <= 3.2:
                # Verificar que el núcleo sea realmente sólido (distancia al borde alta), no una letra gruesa
                sub_u8 = sub_mask.astype(np.uint8)
                # Sin huecos internos grandes: las letras O/A/B/D/P/R/8 tienen huecos; manchas sólidas no
                num_holes_lbl, _ = cv2.connectedComponents(1 - np.pad(sub_u8, 1, constant_values=0))
                if num_holes_lbl <= 2:  # Solo fondo exterior, sin huecos de letras
                    sub_ink = np.where(sub_mask, ink[y : y + bh, x : x + bw], 0)
                    norm = normalize_64(sub_ink, size=size, padding_pct=14)
                    if norm is not None:
                        blob_cands.append(norm)

        rng.shuffle(blob_cands)
        for norm in blob_cands[:14]:
            collected.append((norm, "real_blob_cc", p.name))

        rng.shuffle(hline_cands)
        for norm in hline_cands[:12]:
            collected.append((norm, "real_hline_cc", p.name))

    return collected


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=64)
    args = ap.parse_args()
    size = int(args.size)
    suf = "" if size == 64 else f"_{size}"

    synth_dir = ROOT / "datos" / f"extra_synth{suf}"
    synth_unseen_dir = ROOT / "datos" / f"extra_synth_unseen{suf}"
    noise_dir = ROOT / "datos" / f"extra_noise{suf}"

    rng = random.Random(SEED)

    # 1. Sintéticas de entrenamiento/val estándar (sans + serif + slab-serif pesadas + hand_print)
    synth_entries = generate_synth_group(
        synth_dir,
        f"extra_synth{suf}",
        [
            ("sans", SANS_FONTS),
            ("serif", SERIF_TRAIN_FONTS),
            ("serif_heavy", SLAB_HEAVY_FONTS),
            ("hand", HAND_PRINT_FONTS),
        ],
        rng,
        clean=False,
        size=size,
    )
    print(f"Generadas {len(synth_entries)} muestras sintéticas {size}x{size} (sans+serif+hand) en {synth_dir}")

    # 2. Sintéticas SERIF/DISPLAY ESTRICTAMENTE NO VISTAS para benchmark zero-leakage
    unseen_entries = generate_synth_group(
        synth_unseen_dir,
        f"extra_synth_unseen{suf}",
        [("serif_unseen", SERIF_UNSEEN_VAL_FONTS)],
        rng,
        clean=True,
        size=size,
    )
    print(f"Generadas {len(unseen_entries)} muestras SERIF/DISPLAY NO VISTAS {size}x{size} en {synth_unseen_dir}")

    # 3. Clase _NOISE_ (sintéticas duras + reales extraídas con engine_extract_ink)
    if noise_dir.exists():
        for old in noise_dir.glob("*.png"):
            old.unlink()
    noise_dir.mkdir(parents=True, exist_ok=True)

    noise_entries = []
    idx = 0
    for norm, tag in make_synthetic_noise(rng, count=420, size=size):
        fname = f"noise_{tag}_{idx:04d}.png"
        cv2.imwrite(str(noise_dir / fname), norm)
        noise_entries.append({"label": "_NOISE_", "file": f"extra_noise{suf}/{fname}", "source": tag, "page": "synth"})
        idx += 1

    real_noise = harvest_real_noise_from_pages(rng, size=size)
    for norm, tag, page_name in real_noise:
        fname = f"noise_{tag}_{idx:04d}.png"
        cv2.imwrite(str(noise_dir / fname), norm)
        noise_entries.append({"label": "_NOISE_", "file": f"extra_noise{suf}/{fname}", "source": tag, "page": page_name})
        idx += 1

    print(f"Generadas {len(noise_entries)} muestras _NOISE_ {size}x{size} ({len(noise_entries) - len(real_noise)} syn + {len(real_noise)} real) en {noise_dir}")

    meta = {
        "version": 4 if size != 64 else 3,
        "imageSize": size,
        "synth": synth_entries,
        "synth_unseen": unseen_entries,
        "noise": noise_entries,
    }
    out = ROOT / "datos" / f"extra_meta{suf}.json"
    out.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Metadatos guardados en {out}")


if __name__ == "__main__":
    main()
