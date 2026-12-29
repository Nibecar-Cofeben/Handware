"""Servidor local para recorte y etiquetado manual sobre las fotos de cuadernos.

Uso:
    .\.venv\Scripts\python.exe recortador_manual.py
Luego abrir http://127.0.0.1:8765 en el navegador.
"""
import base64
import json
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

PNG_DIR = Path("datos/png")
DATASET_DIR = Path("datos/dataset")
LABELS_FILE = DATASET_DIR / "labels.json"
UI_FILE = Path("recortador_ui.html")

# Caché en memoria de la imagen actual para que los recortes sean instantáneos
_IMAGE_CACHE: dict[str, tuple[int, np.ndarray]] = {}

DEFAULT_ROTATIONS = {
    "15_20261226_212325.png": 3,
    "16_20261226_212329.png": 3,
    "17_20261226_212330.png": 3,
    "18_20261226_212359.png": 3,
    "19_20261226_212407.png": 3,
    "20_20261226_212413.png": 3,
}


def load_labels() -> list[dict]:
    if not LABELS_FILE.exists():
        return []
    try:
        return json.loads(LABELS_FILE.read_text(encoding="utf-8"))
    except Exception:
        return []


def save_labels(items: list[dict]) -> None:
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    LABELS_FILE.write_text(
        json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def rotate_img(img: np.ndarray, k_cw: int) -> np.ndarray:
    k = k_cw % 4
    if k == 1:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if k == 2:
        return cv2.rotate(img, cv2.ROTATE_180)
    if k == 3:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return img


def get_page_image(name: str, rot: int, max_width: int = 2200) -> np.ndarray:
    key = f"{name}:{rot % 4}"
    if key in _IMAGE_CACHE:
        return _IMAGE_CACHE[key][1]
    path = PNG_DIR / name
    bgr = cv2.imread(str(path))
    if bgr is None:
        raise FileNotFoundError(name)
    bgr = rotate_img(bgr, rot)
    h, w = bgr.shape[:2]
    if w > max_width:
        scale = max_width / float(w)
        bgr = cv2.resize(
            bgr, (max_width, int(round(h * scale))), interpolation=cv2.INTER_AREA
        )
    # Mantener caché chico (últimas 3 imágenes)
    if len(_IMAGE_CACHE) >= 3:
        _IMAGE_CACHE.pop(next(iter(_IMAGE_CACHE)))
    _IMAGE_CACHE[key] = (int(time.time()), bgr)
    return bgr


def extract_clean_64(
    bgr_crop: np.ndarray,
    size: int = 64,
    padding_pct: int = 14,
    threshold_c: int = 12,
    remove_lines: bool = True,
) -> np.ndarray | None:
    """Extrae la tinta del recorte manual y la normaliza al contrato unificado 64x64."""
    if bgr_crop.size == 0:
        return None

    lab = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2LAB)
    l_chan = lab[:, :, 0]
    h, w = l_chan.shape

    # Suavizado mínimo
    blur = cv2.GaussianBlur(l_chan, (3, 3), 0) if min(h, w) >= 5 else l_chan

    # Tamaño de bloque adaptativo proporcional al recorte (impar >= 11)
    blk = max(11, (min(h, w) // 2) | 1)
    if blk > 51:
        blk = 51
    binary = cv2.adaptiveThreshold(
        blur,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        blockSize=blk,
        C=threshold_c,
    )

    # Opcional: borrar líneas horizontales que cruzan casi todo el ancho del recorte (renglón)
    if remove_lines and w >= 28:
        line_w = max(20, int(w * 0.88))
        hk = cv2.getStructuringElement(cv2.MORPH_RECT, (line_w, 1))
        lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, hk)
        lines_dil = cv2.dilate(lines, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 2)))
        binary = cv2.bitwise_and(binary, cv2.bitwise_not(lines_dil))

    # Intensidad suave respecto al fondo local del recorte
    bg_k = max(15, (max(h, w) // 2) | 1)
    if bg_k > 61:
        bg_k = 61
    bg = cv2.GaussianBlur(l_chan, (bg_k, bg_k), 0).astype(np.float32)
    ink_soft = np.clip((bg - l_chan.astype(np.float32)) * 3.2, 0, 255).astype(np.uint8)
    masked = cv2.bitwise_and(ink_soft, binary)

    ys, xs = np.where(masked > 20)
    if len(xs) < 6:
        return None
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    tight = masked[y0:y1, x0:x1]
    bh, bw = tight.shape

    pad_px = round(size * (padding_pct / 100.0))
    inner = max(8, size - 2 * pad_px)
    scale = min(inner / bw, inner / bh)
    nw = max(1, round(bw * scale))
    nh = max(1, round(bh * scale))

    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(tight, (nw, nh), interpolation=interp)

    max_v = float(resized.max())
    if max_v > 0:
        resized = np.clip((resized.astype(np.float32) / max_v) * 255.0, 0, 255).astype(
            np.uint8
        )

    canvas = np.zeros((size, size), dtype=np.uint8)
    ox = (size - nw) // 2
    oy = (size - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = resized
    return canvas


def to_data_url(gray_img: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", gray_img)
    if not ok:
        return ""
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass  # Silenciar logs ruidosos por cada request

    def _send_json(self, obj, status=200):
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        return json.loads(raw.decode("utf-8"))

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/" or parsed.path == "/index.html":
            html = UI_FILE.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
            return

        if parsed.path == "/api/pages":
            files = sorted(p.name for p in PNG_DIR.glob("*.png"))
            pages = [
                {"name": f, "defaultRot": DEFAULT_ROTATIONS.get(f, 0)} for f in files
            ]
            self._send_json({"pages": pages})
            return

        if parsed.path == "/api/labels":
            self._send_json({"items": load_labels()})
            return

        if parsed.path == "/api/image":
            qs = parse_qs(parsed.query)
            name = qs.get("name", [""])[0]
            rot = int(qs.get("rot", ["0"])[0])
            try:
                bgr = get_page_image(name, rot)
                ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
                if not ok:
                    raise RuntimeError("encode failed")
                data = buf.tobytes()
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            except Exception as e:
                self._send_json({"error": str(e)}, status=404)
            return

        self.send_error(404)

    def do_POST(self):
        parsed = urlparse(self.path)

        if parsed.path == "/api/preview":
            body = self._read_json()
            name = body["page"]
            rot = int(body.get("rot", 0))
            x, y, w, h = [int(round(body[k])) for k in ("x", "y", "w", "h")]
            c_val = int(body.get("c", 12))
            rem = bool(body.get("removeLines", True))
            size = int(body.get("size", 64))

            bgr = get_page_image(name, rot)
            H, W = bgr.shape[:2]
            x0, y0 = max(0, x), max(0, y)
            x1, y1 = min(W, x + w), min(H, y + h)
            crop = bgr[y0:y1, x0:x1]
            norm = extract_clean_64(crop, size=size, threshold_c=c_val, remove_lines=rem)
            if norm is None:
                self._send_json({"ok": False, "dataUrl": ""})
            else:
                self._send_json({"ok": True, "dataUrl": to_data_url(norm)})
            return

        if parsed.path == "/api/save":
            body = self._read_json()
            name = body["page"]
            rot = int(body.get("rot", 0))
            label = str(body["label"]).upper()
            x, y, w, h = [int(round(body[k])) for k in ("x", "y", "w", "h")]
            c_val = int(body.get("c", 12))
            rem = bool(body.get("removeLines", True))
            size = int(body.get("size", 64))

            bgr = get_page_image(name, rot)
            H, W = bgr.shape[:2]
            x0, y0 = max(0, x), max(0, y)
            x1, y1 = min(W, x + w), min(H, y + h)
            crop = bgr[y0:y1, x0:x1]
            norm = extract_clean_64(crop, size=size, threshold_c=c_val, remove_lines=rem)
            if norm is None:
                self._send_json({"ok": False, "error": "Recorte vacío"}, status=400)
                return

            safe_dir = "ENYE" if label == "Ñ" else label
            out_dir = DATASET_DIR / safe_dir
            out_dir.mkdir(parents=True, exist_ok=True)
            ts = int(time.time() * 1000)
            fname = f"{safe_dir}_{ts}.png"
            rel_path = f"{safe_dir}/{fname}"
            cv2.imwrite(str(out_dir / fname), norm)

            items = load_labels()
            entry = {
                "id": ts,
                "label": label,
                "file": rel_path,
                "page": name,
                "rot": rot % 4,
                "bbox": [x0, y0, x1 - x0, y1 - y0],
                "size": size,
            }
            items.append(entry)
            save_labels(items)
            self._send_json({"ok": True, "item": entry, "total": len(items)})
            return

        if parsed.path == "/api/undo":
            items = load_labels()
            if not items:
                self._send_json({"ok": False, "total": 0})
                return
            last = items.pop()
            fp = DATASET_DIR / last["file"]
            if fp.exists():
                fp.unlink()
            save_labels(items)
            self._send_json({"ok": True, "removed": last, "total": len(items)})
            return

        self.send_error(404)


def main():
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    host, port = "127.0.0.1", 8765
    server = HTTPServer((host, port), Handler)
    print(f"Recortador manual listo en http://{host}:{port}")
    print("Presioná Ctrl+C para cerrar.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nCerrado.")


if __name__ == "__main__":
    main()
