"""Preprocesamiento y segmentación de fotos de cuadernos a recortes 64x64.

Contrato unificado (Python <-> JS):
- Tamaño: 64x64 (configurable)
- Canales: 1 (escala de grises, uint8 0..255)
- Fondo: 0 (negro), Tinta: 255 (blanco)
- Encuadre: bounding box ajustado, aspect ratio preservado, centrado con paddingPct (14%)
"""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw

PNG_DIR = Path("datos/png")
OUT_CROPS = Path("datos/recortes")
OUT_PREVIEWS = Path("datos/previews")

# Páginas ricas en texto manuscrito en imprenta mayúscula (excluye carátula/impresos).
# rotate_cw: cantidad de rotaciones de 90° en sentido horario para dejar el texto horizontal.
CURATED_PAGES = {
    "01_20261226_212201.png": {"rotate_cw": 0, "crop": (0.04, 0.06, 0.96, 0.80)},
    "02_20261226_212204.png": {"rotate_cw": 0, "crop": (0.16, 0.08, 0.96, 0.90)},
    "04_20261226_212216.png": {"rotate_cw": 0, "crop": (0.06, 0.08, 0.96, 0.72)},
    "05_20261226_212218.png": {"rotate_cw": 0, "crop": (0.06, 0.06, 0.96, 0.78)},
    "07_20261226_212222.png": {"rotate_cw": 0, "crop": (0.08, 0.14, 0.94, 0.70)},
    "11_20261226_212302.png": {"rotate_cw": 0, "crop": (0.06, 0.12, 0.96, 0.76)},
    "13_20261226_212306.png": {"rotate_cw": 0, "crop": (0.04, 0.08, 0.96, 0.82)},
    "14_20261226_212307.png": {"rotate_cw": 0, "crop": (0.06, 0.12, 0.94, 0.62)},
    "15_20261226_212325.png": {"rotate_cw": 3, "crop": (0.08, 0.10, 0.92, 0.88)},
    "16_20261226_212329.png": {"rotate_cw": 3, "crop": (0.12, 0.08, 0.94, 0.84)},
    "17_20261226_212330.png": {"rotate_cw": 3, "crop": (0.08, 0.08, 0.94, 0.84)},
    "18_20261226_212359.png": {"rotate_cw": 3, "crop": (0.12, 0.08, 0.92, 0.84)},
}


def rotate_image(img: np.ndarray, k_cw: int) -> np.ndarray:
    k = k_cw % 4
    if k == 1:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if k == 2:
        return cv2.rotate(img, cv2.ROTATE_180)
    if k == 3:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return img


def binarize_and_clean(bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Devuelve (mask_binaria_tinta, gray_invertido_suave) quitando sombras, resaltador y renglones."""
    # Canal L de LAB ignora el matiz del resaltador amarillo/verde y preserva la tinta oscura
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_chan = lab[:, :, 0]

    # Suavizado leve para reducir grano de foto sin borrar trazos finos
    blur = cv2.GaussianBlur(l_chan, (3, 3), 0)

    # Binarización adaptativa local: tinta = 255, fondo = 0
    binary = cv2.adaptiveThreshold(
        blur,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        blockSize=41,
        C=13,
    )

    # Estimar iluminación local para obtener intensidad suave de tinta (para 64x64 con antialiasing)
    bg = cv2.GaussianBlur(l_chan, (51, 51), 0).astype(np.float32)
    ink_soft = np.clip((bg - l_chan.astype(np.float32)) * 3.0, 0, 255).astype(np.uint8)

    # Detectar y remover renglones largos horizontales (ancho >= 110px, mucho más ancho que una letra)
    horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (110, 1))
    long_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, horiz_kernel)
    # Engrosar un poco la máscara de renglón para borrar sus bordes
    long_lines_dil = cv2.dilate(long_lines, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3)))

    # Quitar los renglones y reparar cortes de 1-2px verticales donde la letra cruzaba el renglón
    cleaned = cv2.bitwise_and(binary, cv2.bitwise_not(long_lines_dil))
    cleaned = cv2.morphologyEx(
        cleaned, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3))
    )

    # Quitar motas diminutas (ruido de papel)
    cleaned = cv2.morphologyEx(
        cleaned, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    )

    # Aplicar la máscara limpia sobre la intensidad suave
    ink_masked = cv2.bitwise_and(ink_soft, cleaned)
    return cleaned, ink_masked


def split_touching_box(
    mask_crop: np.ndarray, median_h: float
) -> list[tuple[int, int]]:
    """Si un componente es muy ancho (2+ letras pegadas), sugiere cortes por mínimos locales."""
    h, w = mask_crop.shape
    # Dejar intactas letras anchas individuales (M, W, H, N)
    if w <= median_h * 1.45:
        return [(0, w)]

    expected_w = max(16.0, median_h * 0.80)
    proj = (mask_crop > 0).sum(axis=0).astype(np.float32)
    kernel_size = max(3, int(expected_w * 0.15) | 1)
    proj_smooth = cv2.GaussianBlur(proj.reshape(1, -1), (kernel_size, 1), 0).ravel()

    n_est = max(2, int(round(w / expected_w)))
    cuts = [0]
    for k in range(1, n_est):
        center = int(round(k * w / n_est))
        margin = max(4, int(expected_w * 0.35))
        lo = max(cuts[-1] + int(expected_w * 0.40), center - margin)
        hi = min(w - int(expected_w * 0.40), center + margin)
        if lo >= hi:
            continue
        best_x = lo + int(np.argmin(proj_smooth[lo:hi]))
        if proj_smooth[best_x] <= h * 0.25:
            cuts.append(best_x)
    cuts.append(w)

    segments = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        if b - a >= max(8, int(expected_w * 0.30)):
            segments.append((a, b))
    return segments if segments else [(0, w)]


def merge_detached_strokes(boxes: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
    """Une trazos sueltos (ej. barra superior de T/E/F o tilde de Ñ) que se superponen en X y están muy cerca en Y."""
    if not boxes:
        return []
    merged = [list(b) for b in boxes]
    changed = True
    while changed:
        changed = False
        out = []
        used = [False] * len(merged)
        for i in range(len(merged)):
            if used[i]:
                continue
            x1, y1, w1, h1 = merged[i]
            for j in range(i + 1, len(merged)):
                if used[j]:
                    continue
                x2, y2, w2, h2 = merged[j]
                # Superposición horizontal relativa al componente más angosto
                ox = min(x1 + w1, x2 + w2) - max(x1, x2)
                min_w = max(1, min(w1, w2))
                if ox / min_w < 0.45:
                    continue
                # Distancia vertical (o superposición vertical)
                vy_gap = max(0, max(y1, y2) - min(y1 + h1, y2 + h2))
                max_h = max(h1, h2)
                if vy_gap <= max(10, int(max_h * 0.28)):
                    nx0 = min(x1, x2)
                    ny0 = min(y1, y2)
                    nx1 = max(x1 + w1, x2 + w2)
                    ny1 = max(y1 + h1, y2 + h2)
                    # Evitar fusionar dos renglones distintos
                    if (ny1 - ny0) <= 135:
                        x1, y1, w1, h1 = nx0, ny0, nx1 - nx0, ny1 - ny0
                        used[j] = True
                        changed = True
            out.append([x1, y1, w1, h1])
        merged = out
    return [(b[0], b[1], b[2], b[3]) for b in merged]


def normalize_glyph(
    glyph_gray: np.ndarray, size: int = 64, padding_pct: int = 14
) -> np.ndarray | None:
    """Normaliza un recorte de tinta al contrato exacto 64x64 fondo negro / tinta blanca."""
    ys, xs = np.where(glyph_gray > 20)
    if len(xs) < 10:
        return None
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop = glyph_gray[y0:y1, x0:x1]
    bh, bw = crop.shape

    pad_px = round(size * (padding_pct / 100.0))
    inner = max(8, size - 2 * pad_px)
    scale = min(inner / bw, inner / bh)
    nw = max(1, round(bw * scale))
    nh = max(1, round(bh * scale))

    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(crop, (nw, nh), interpolation=interp)

    # Normalizar contraste para que el trazo quede bien blanco (255) y el fondo 0
    max_v = float(resized.max())
    if max_v > 0:
        resized = np.clip((resized.astype(np.float32) / max_v) * 255.0, 0, 255).astype(np.uint8)

    canvas = np.zeros((size, size), dtype=np.uint8)
    ox = (size - nw) // 2
    oy = (size - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = resized
    return canvas


def build_contact_sheet(glyphs: list[np.ndarray], out_path: Path, max_items: int = 160):
    if not glyphs:
        return
    subset = glyphs[:max_items]
    cols = 16
    rows = (len(subset) + cols - 1) // cols
    cell = 68
    sheet = Image.new("L", (cols * cell, rows * cell), 32)
    for idx, g in enumerate(subset):
        r, c = divmod(idx, cols)
        sheet.paste(Image.fromarray(g), (c * cell + 2, r * cell + 2))
    sheet.save(out_path, quality=90)


def process_page(
    img_path: Path,
    rotate_cw: int,
    crop_box: tuple[float, float, float, float],
    target_width: int,
    glyph_size: int,
    padding_pct: int,
) -> dict:
    bgr = cv2.imread(str(img_path))
    if bgr is None:
        raise RuntimeError(f"No se pudo abrir {img_path}")

    bgr = rotate_image(bgr, rotate_cw)
    H, W = bgr.shape[:2]
    x0, y0, x1, y1 = crop_box
    bgr = bgr[int(H * y0) : int(H * y1), int(W * x0) : int(W * x1)]

    # Escalar a ancho fijo de trabajo
    h, w = bgr.shape[:2]
    scale = target_width / float(w)
    bgr = cv2.resize(bgr, (target_width, int(round(h * scale))), interpolation=cv2.INTER_AREA)

    cleaned, ink_soft = binarize_and_clean(bgr)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(cleaned, connectivity=8)

    # Filtrar componentes iniciales (incluyendo trazos sueltos chicos para poder unirlos a su letra)
    raw_boxes = []
    for i in range(1, num_labels):
        x, y, bw, bh, area = stats[i]
        if area < 35:
            continue
        if bh < 6 or bh > 125:
            continue
        if bw < 5 or bw > 280:
            continue
        fill = area / float(bw * bh)
        if fill < 0.06 or fill > 0.88:
            continue
        raw_boxes.append((int(x), int(y), int(bw), int(bh)))

    if not raw_boxes:
        return {"page": img_path.name, "count": 0}

    # Unir trazos sueltos de una misma letra (barras de E/F/T, tilde de Ñ)
    merged_boxes = merge_detached_strokes(raw_boxes)

    # Estimar altura mediana de letras reales (ignorando guiones muy bajos)
    tall_hs = [b[3] for b in merged_boxes if b[3] >= 22]
    median_h = float(np.median(tall_hs)) if tall_hs else float(np.median([b[3] for b in merged_boxes]))

    # Filtrar restos chicos (puntos, comas, guiones sueltos) por altura relativa a la página
    min_h = max(18, int(median_h * 0.48))
    final_boxes = []
    for x, y, bw, bh in merged_boxes:
        if bh < min_h or bh > median_h * 2.3:
            continue
        aspect = bw / float(bh)
        if aspect > 4.2 or aspect < 0.08:
            continue
        final_boxes.append((x, y, bw, bh))

    if not final_boxes:
        return {"page": img_path.name, "count": 0}

    # Ordenar aproximadamente por renglón (bandas verticales) y luego de izquierda a derecha
    band_h = max(18.0, median_h * 1.1)
    final_boxes.sort(key=lambda b: (int(b[1] / band_h), b[0]))

    page_stem = img_path.stem
    page_dir = OUT_CROPS / page_stem
    if page_dir.exists():
        for old in page_dir.glob("*.png"):
            old.unlink()
    page_dir.mkdir(parents=True, exist_ok=True)

    debug_img = bgr.copy()
    glyphs = []
    saved_meta = []

    for x, y, bw, bh in final_boxes:
        comp_mask = cleaned[y : y + bh, x : x + bw]
        comp_ink = ink_soft[y : y + bh, x : x + bw]

        sub_ranges = split_touching_box(comp_mask, median_h)
        for sx0, sx1 in sub_ranges:
            sub_ink = comp_ink[:, sx0:sx1]
            norm = normalize_glyph(sub_ink, size=glyph_size, padding_pct=padding_pct)
            if norm is None:
                continue
            idx = len(glyphs)
            fname = f"{page_stem}_{idx:04d}.png"
            cv2.imwrite(str(page_dir / fname), norm)
            glyphs.append(norm)
            saved_meta.append(
                {
                    "file": f"{page_stem}/{fname}",
                    "bbox": [int(x + sx0), int(y), int(sx1 - sx0), int(bh)],
                    "split": len(sub_ranges) > 1,
                }
            )
            color = (0, 180, 255) if len(sub_ranges) > 1 else (0, 220, 80)
            cv2.rectangle(debug_img, (x + sx0, y), (x + sx1, y + bh), color, 2)

    OUT_PREVIEWS.mkdir(parents=True, exist_ok=True)
    build_contact_sheet(glyphs, OUT_PREVIEWS / f"{page_stem}_recortes.jpg")
    cv2.imwrite(
        str(OUT_PREVIEWS / f"{page_stem}_cajas.jpg"),
        debug_img,
        [int(cv2.IMWRITE_JPEG_QUALITY), 82],
    )
    return {
        "page": img_path.name,
        "count": len(glyphs),
        "median_h": round(median_h, 1),
        "items": saved_meta,
    }


def main():
    parser = argparse.ArgumentParser(description="Segmenta fotos de cuadernos a recortes 64x64.")
    parser.add_argument("--pages", nargs="*", help="Nombres específicos en datos/png/ (opcional)")
    parser.add_argument("--size", type=int, default=64, choices=[64, 96])
    parser.add_argument("--padding", type=int, default=14)
    parser.add_argument("--width", type=int, default=2000)
    args = parser.parse_args()

    OUT_CROPS.mkdir(parents=True, exist_ok=True)
    OUT_PREVIEWS.mkdir(parents=True, exist_ok=True)

    targets = args.pages if args.pages else list(CURATED_PAGES.keys())
    summary = []
    total = 0

    for name in targets:
        path = PNG_DIR / name
        if not path.exists():
            print(f"[SKIP] No existe {path}")
            continue
        cfg = CURATED_PAGES.get(name, {"rotate_cw": 0, "crop": (0.05, 0.05, 0.95, 0.95)})
        res = process_page(
            path,
            rotate_cw=cfg["rotate_cw"],
            crop_box=cfg["crop"],
            target_width=args.width,
            glyph_size=args.size,
            padding_pct=args.padding,
        )
        total += res["count"]
        print(f"  {name}: {res['count']} recortes (altura mediana: {res.get('median_h', '-')}px)")
        summary.append(res)

    meta_out = OUT_CROPS / "metadata.json"
    meta_out.write_text(
        json.dumps(
            {
                "contract": {
                    "imageSize": args.size,
                    "channels": 1,
                    "background": 0,
                    "ink": 255,
                    "aspectRatioPreserved": True,
                    "paddingPct": args.padding,
                },
                "totalCrops": total,
                "pages": summary,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\nListo: {total} recortes 64x64 guardados en {OUT_CROPS} y previews en {OUT_PREVIEWS}.")


if __name__ == "__main__":
    main()
