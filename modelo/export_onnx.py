"""Exporta HandwareEmbeddingNet v3 a un único archivo ONNX autocontenido (<= 5 MB) y verifica
equivalencia numérica exacta PyTorch <-> ONNX Runtime + métricas completas.

Uso:
    .\.venv\Scripts\python.exe modelo/export_onnx.py
"""
import json
import time
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
from sklearn.model_selection import StratifiedShuffleSplit

from model import HandwareEmbeddingNet

ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "datos" / "dataset"
LABELS_FILE = DATASET_DIR / "labels.json"
OUT_DIR = Path(__file__).resolve().parent
BEST_CKPT = OUT_DIR / "handware_best.pt"
PROTOS_FILE = OUT_DIR / "prototypes.json"
REPORT_FILE = OUT_DIR / "eval_report.json"
ONNX_FILE = OUT_DIR / "handware.onnx"


def load_val_split(classes: list[str], seed: int = 42, img_size: int = 64):
    items = json.loads(LABELS_FILE.read_text(encoding="utf-8"))
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    images = []
    labels = []
    for it in items:
        p_im = DATASET_DIR / it["file"]
        if not p_im.exists():
            continue
        im = cv2.imread(str(p_im), cv2.IMREAD_GRAYSCALE)
        if im.shape != (img_size, img_size):
            interp = cv2.INTER_CUBIC if img_size > im.shape[0] else cv2.INTER_AREA
            im = cv2.resize(im, (img_size, img_size), interpolation=interp)
        images.append(im)
        labels.append(cls_to_idx[it["label"]])
    images = np.stack(images, axis=0)
    labels = np.array(labels, dtype=np.int64)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    _, val_idx = next(sss.split(images, labels))
    return images[val_idx], labels[val_idx]


def score_with_prototypes(embs: np.ndarray, protos_data: dict) -> np.ndarray:
    classes = protos_data["classes"]
    protos = protos_data["prototypes"]
    scores = np.empty((len(embs), len(classes)), dtype=np.float32)
    for c, name in enumerate(classes):
        mat = np.array(protos[name], dtype=np.float32)
        scores[:, c] = (embs @ mat.T).max(axis=1)
    return scores


def main():
    if not BEST_CKPT.exists():
        raise FileNotFoundError(f"Falta checkpoint: {BEST_CKPT}")
    ckpt = torch.load(BEST_CKPT, map_location="cpu", weights_only=False)
    classes = ckpt["classes"]
    emb_dim = int(ckpt["emb_dim"])
    seed = int(ckpt.get("split_seed", 42))
    channels = tuple(ckpt.get("channels", (32, 64, 96, 128)))
    blocks = tuple(ckpt.get("blocks", (1, 2, 2, 2)))
    spatial_ch = int(ckpt.get("spatial_ch", 48))
    dropout = float(ckpt.get("dropout", 0.28))
    image_size = int(ckpt.get("image_size", 64))

    model = HandwareEmbeddingNet(
        emb_dim=emb_dim,
        dropout=dropout,
        channels=channels,
        blocks=blocks,
        spatial_ch=spatial_ch,
        input_size=image_size,
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    # Exportar a archivo único autocontenido (opset 17, compatible con onnxruntime-web WASM)
    dummy = torch.randn(1, 1, image_size, image_size, dtype=torch.float32)
    export_kwargs = dict(
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["image"],
        output_names=["embedding"],
        dynamic_axes={"image": {0: "batch"}, "embedding": {0: "batch"}},
    )
    try:
        torch.onnx.export(model, dummy, str(ONNX_FILE), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(model, dummy, str(ONNX_FILE), **export_kwargs)

    # Consolidar en un único .onnx sin sidecar .data
    data_sidecar = Path(str(ONNX_FILE) + ".data")
    onnx_model = onnx.load(str(ONNX_FILE), load_external_data=True)
    onnx.save_model(onnx_model, str(ONNX_FILE), save_as_external_data=False)
    if data_sidecar.exists():
        data_sidecar.unlink()
    onnx.checker.check_model(str(ONNX_FILE))

    size_bytes = ONNX_FILE.stat().st_size
    size_mb = size_bytes / (1024 * 1024)
    print(f"Exportado: {ONNX_FILE}")
    print(f"Tamaño único archivo: {size_bytes / 1024:.1f} KB ({size_mb:.2f} MB)")
    print(f"Sidecar .onnx.data presente: {data_sidecar.exists()}")
    if size_mb > 5.0:
        raise RuntimeError(f"Tamaño ONNX excede el límite de 5.0 MB: {size_mb:.2f} MB")

    # Verificación 1: equivalencia numérica PyTorch vs ONNX Runtime en 32 imágenes de val
    val_imgs, val_lbls = load_val_split(classes, seed=seed, img_size=image_size)
    val_f = val_imgs.astype(np.float32) / 255.0
    batch32 = val_f[:32, None, :, :]

    with torch.no_grad():
        pt_out = model(torch.from_numpy(batch32)).numpy()

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(ONNX_FILE), sess_options=so, providers=["CPUExecutionProvider"])
    ort_out = sess.run(["embedding"], {"image": batch32})[0]

    max_diff = float(np.max(np.abs(pt_out - ort_out)))
    norms = np.linalg.norm(ort_out, axis=1)
    print(
        f"Equivalencia PyTorch <-> ONNX (32 imgs): max_abs_diff={max_diff:.2e} | "
        f"norma L2 min={norms.min():.6f}, max={norms.max():.6f}"
    )
    if max_diff >= 1e-4:
        raise RuntimeError(f"Diferencia numérica excesiva: {max_diff}")

    # Benchmark de latencia single-thread (proxy WASM)
    for _ in range(3):
        sess.run(["embedding"], {"image": batch32})
    t0 = time.perf_counter()
    for _ in range(12):
        sess.run(["embedding"], {"image": batch32})
    ms_b32 = (time.perf_counter() - t0) / 12.0 * 1000.0
    print(f"Latencia 1T-CPU batch-32: {ms_b32:.1f} ms")

    # Verificación 2: métricas de validación con onnxruntime + prototypes.json (regla exacta engine.js)
    protos_data = json.loads(PROTOS_FILE.read_text(encoding="utf-8"))
    all_val = val_f[:, None, :, :]
    val_embs = sess.run(["embedding"], {"image": all_val})[0]
    scores = score_with_prototypes(val_embs, protos_data)
    noise_idx = protos_data["classes"].index(protos_data.get("noiseClass", "_NOISE_"))
    char_scores = scores.copy()
    char_scores[:, noise_idx] = -999.0
    order = np.argsort(-char_scores, axis=1)
    top1 = float((order[:, 0] == val_lbls).mean())
    top3 = float(np.any(order[:, :3] == val_lbls[:, None], axis=1).mean())
    top5 = float(np.any(order[:, :5] == val_lbls[:, None], axis=1).mean())

    report = json.loads(REPORT_FILE.read_text(encoding="utf-8"))
    print(
        f"Validación ONNX Runtime -> Top-1: {top1*100:.2f}% | "
        f"Top-3: {top3*100:.2f}% | Top-5: {top5*100:.2f}%"
    )
    print(
        f"Validación eval_report  -> Top-1: {report['val_top1']*100:.2f}% | "
        f"Top-3: {report['val_top3']*100:.2f}% | Top-5: {report['val_top5']*100:.2f}%"
    )
    if (
        abs(round(top1, 4) - report["val_top1"]) > 1e-4
        or abs(round(top3, 4) - report["val_top3"]) > 1e-4
        or abs(round(top5, 4) - report["val_top5"]) > 1e-4
    ):
        raise RuntimeError("Las métricas de ONNX Runtime no coinciden con eval_report.json")
    print("VERIFICACION OK: PyTorch y ONNX Runtime coinciden exactamente.")


if __name__ == "__main__":
    main()
