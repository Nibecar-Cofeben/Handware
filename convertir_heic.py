"""Convierte las fotos .heic de datos/fotos/ a .png en datos/png/ respetando orientación EXIF."""
from pathlib import Path
from PIL import Image, ImageOps
import pillow_heif

pillow_heif.register_heif_opener()

SRC_DIR = Path("datos/fotos")
OUT_DIR = Path("datos/png")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    heic_files = sorted(SRC_DIR.glob("*.heic"))
    print(f"Convirtiendo {len(heic_files)} archivos .heic...")
    for idx, src in enumerate(heic_files, start=1):
        out = OUT_DIR / f"{idx:02d}_{src.stem}.png"
        with Image.open(src) as img:
            img = ImageOps.exif_transpose(img).convert("RGB")
            img.save(out, format="PNG")
            print(f"  [{idx:02d}] {src.name} -> {out.name} ({img.width}x{img.height})")
    print("Conversión completa.")


if __name__ == "__main__":
    main()
