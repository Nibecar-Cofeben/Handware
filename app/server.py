"""Servidor local estático sin dependencias para Handware (100% offline).

Uso:
    .\.venv\Scripts\python.exe app/server.py
Luego abrir http://127.0.0.1:8770
"""
import mimetypes
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent

mimetypes.add_type("application/wasm", ".wasm")
mimetypes.add_type("text/javascript", ".mjs")
mimetypes.add_type("application/octet-stream", ".onnx")


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, format, *args):
        pass


def main():
    host, port = "127.0.0.1", 8770
    handler = partial(QuietHandler, directory=str(APP_DIR))
    server = ThreadingHTTPServer((host, port), handler)
    print(f"Handware (offline) listo en http://{host}:{port}")
    print("Presioná Ctrl+C para cerrar.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nCerrado.")


if __name__ == "__main__":
    main()
