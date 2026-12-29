# Handware

100% local, offline handwriting recognizer focused on **uppercase block handwriting (`A–Z`, `Ñ`, `0–9`)**, tailored to dysgraphia. Runs entirely in the browser (PWA) and as an Android APK with **zero `INTERNET` permission** — no external APIs, no LLMs, no cloud calls.

## Architecture (v1 / `v9`)

The pipeline separates visual geometry from language validation:

1. **Preprocessing & Detection (`app/modelo/detector.onnx`)**: Adaptive binarization and text-region detection (`809 KB`), tuned against glare, graph grids, and illustrations.
2. **Character Vector Classifier (`app/modelo/handware.onnx` + `prototypes.json`)**: `96×96` CNN embedding model (`~3 MB`, 9 sub-prototypes per class across `38` classes) returning ranked visual candidates via cosine similarity.
3. **Linguistic Filtering (`app/engine.js` + `app/datos/`)**: Beam Search / Viterbi with a **Visual Anchor Guard** (prevents low-probability dictionary overrides) filtered against static offline Spanish (`636K+`) and English (`370K+`) dictionaries with automatic language detection.
4. **Inspection UI (`app/`)**: Clean white neutral UI with an interactive **`Árbol y procedimiento`** inspector showing per-character crops, cosine scores, segmentation hypotheses, and binarized mask.

## Structure

- `app/` — Offline PWA (HTML/CSS/JS vanilla, `sw.js`, ONNX Runtime Web WASM vendor files, static dictionaries, exported ONNX models).
- `modelo/` — PyTorch training, calibration, hard-example mining, and ONNX export scripts (`train.py`, `train_detector.py`, `export_onnx.py`).
- `android/` — Android WebView wrapper with zero `INTERNET` permission.
- `bench/` — Benchmark harness (`run_bench.mjs`, `score.py`, `diff_reports.py`) and JSON evaluation reports.
- `preprocesar.py`, `recortador_manual.py`, `recortador_ui.html`, `convertir_heic.py` — Local preprocessing, HEIC conversion, and manual cropping tools.
- `build-apk.ps1` — Syncs `app/` into Android assets and builds `builds/Handware.apk` + `builds/Handware-apk.zip`.

> **Note:** Personal handwriting photos and training datasets (`datos/`), Python virtualenv (`.venv/`), and compiled APK outputs (`builds/`) are excluded via `.gitignore`.

## Local Development

Serve `app/` locally:

```powershell
.\.venv\Scripts\python.exe app\server.py
```

Build the Android APK:

```powershell
.\build-apk.ps1
```

## Live Web App

- Custom domain: https://handware.nibecarcofeben.com/
- Firebase Hosting: https://handware-nibecarcofeben.web.app/
