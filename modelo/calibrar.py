"""Calibra temperatura del softmax (37 clases de caracteres, excluyendo _NOISE_ igual que app/engine.js)
y umbral óptimo minCharSim usando validación real limpia + perturbada (stress) + serif no vistas + _NOISE_.
"""
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from sklearn.model_selection import StratifiedShuffleSplit

from train import VAL_NOISE_PAGES, build_deterministic_stress_val

ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = ROOT / "datos"
DATASET_DIR = DATA_ROOT / "dataset"
LABELS_FILE = DATASET_DIR / "labels.json"
EXTRA_META = DATA_ROOT / "extra_meta.json"
PROTOS_FILE = Path(__file__).resolve().parent / "prototypes.json"
ONNX_FILE = Path(__file__).resolve().parent / "handware.onnx"


def read_gray_sz(path: Path, sz: int = 64) -> np.ndarray:
    im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if im.shape != (sz, sz):
        interp = cv2.INTER_CUBIC if sz > im.shape[0] else cv2.INTER_AREA
        im = cv2.resize(im, (sz, sz), interpolation=interp)
    return im


def load_val_sets(classes: list[str], seed: int = 42, img_size: int = 64):
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    items = [it for it in json.loads(LABELS_FILE.read_text(encoding="utf-8")) if (DATASET_DIR / it["file"]).exists()]
    images = np.stack([read_gray_sz(DATASET_DIR / it["file"], img_size) for it in items], axis=0)
    labels = np.array([cls_to_idx[it["label"]] for it in items], dtype=np.int64)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    _, val_idx = next(sss.split(images, labels))
    real_va = images[val_idx]
    real_lbls = labels[val_idx]
    stress_va = build_deterministic_stress_val(real_va, seed=999)

    meta_path = DATA_ROOT / f"extra_meta_{img_size}.json" if img_size != 64 else EXTRA_META
    if not meta_path.exists():
        meta_path = EXTRA_META
    extra = json.loads(meta_path.read_text(encoding="utf-8"))
    unseen_va = np.stack([read_gray_sz(DATA_ROOT / it["file"], img_size) for it in extra.get("synth_unseen", [])], axis=0)
    unseen_lbls = np.array([cls_to_idx[it["label"]] for it in extra.get("synth_unseen", [])], dtype=np.int64)

    syn_items = [it for it in extra["noise"] if it.get("page") == "synth"]
    real_n_items = [it for it in extra["noise"] if it.get("page") != "synth"]
    rng_n = np.random.RandomState(seed)
    perm_s = rng_n.permutation(len(syn_items))
    cut_s = int(len(syn_items) * 0.8)
    n_va = [read_gray_sz(DATA_ROOT / syn_items[i]["file"], img_size) for i in perm_s[cut_s:]]
    n_va += [read_gray_sz(DATA_ROOT / it["file"], img_size) for it in real_n_items if it.get("page") in VAL_NOISE_PAGES]
    noise_va = np.stack(n_va, axis=0)
    return real_va, real_lbls, stress_va, unseen_va, unseen_lbls, noise_va


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def run_scores(sess: ort.InferenceSession, imgs: np.ndarray, protos_data: dict) -> np.ndarray:
    x = (imgs.astype(np.float32) / 255.0)[:, None, :, :]
    embs = sess.run(["embedding"], {"image": x})[0]
    classes = protos_data["classes"]
    protos = protos_data["prototypes"]
    scores = np.empty((len(embs), len(classes)), dtype=np.float32)
    for c, name in enumerate(classes):
        mat = np.array(protos[name], dtype=np.float32)
        scores[:, c] = (embs @ mat.T).max(axis=1)
    return scores


def main():
    protos_data = json.loads(PROTOS_FILE.read_text(encoding="utf-8"))
    classes = protos_data["classes"]
    img_size = int(protos_data.get("imageSize", 64))
    noise_idx = classes.index(protos_data.get("noiseClass", "_NOISE_"))
    char_indices = [i for i in range(len(classes)) if i != noise_idx]
    orig_to_char = {orig_i: k for k, orig_i in enumerate(char_indices)}

    real_va, real_lbls, stress_va, unseen_va, unseen_lbls, noise_va = load_val_sets(classes, seed=42, img_size=img_size)
    sess = ort.InferenceSession(str(ONNX_FILE), providers=["CPUExecutionProvider"])

    s_real = run_scores(sess, real_va, protos_data)
    s_stress = run_scores(sess, stress_va, protos_data)
    s_unseen = run_scores(sess, unseen_va, protos_data)
    s_noise = run_scores(sess, noise_va, protos_data)

    # 1. Calibrar softmaxScale sobre las 37 clases de caracteres (excluyendo _NOISE_, EXACTO como engine.js)
    # Combinar 60% real limpia + 40% real stress para que el Beam Search no reciba probabilidades sobreconfiadas en recortes ruidosos
    cs_real = s_real[:, char_indices]
    cs_stress = s_stress[:, char_indices]
    y_char = np.array([orig_to_char[int(y)] for y in real_lbls], dtype=np.int64)

    best_s, best_obj = 10.0, float("inf")
    for s in np.linspace(4.0, 26.0, 111):
        p_r = np.clip(softmax(cs_real * s)[np.arange(len(y_char)), y_char], 1e-8, 1.0)
        p_st = np.clip(softmax(cs_stress * s)[np.arange(len(y_char)), y_char], 1e-8, 1.0)
        nll_r = float(-np.log(p_r).mean())
        nll_st = float(-np.log(p_st).mean())
        obj = 0.60 * nll_r + 0.40 * nll_st
        if obj < best_obj:
            best_obj = obj
            best_s = float(s)

    p_clean = softmax(cs_real * best_s)
    p_st_m = softmax(cs_stress * best_s)
    temp = 1.0 / best_s
    print(
        f"softmaxScale óptimo (37 chars, clean+stress): {best_s:.2f} | T={temp:.4f} | "
        f"NLL clean={-np.log(np.clip(p_clean[np.arange(len(y_char)), y_char],1e-8,1)).mean():.4f} | "
        f"NLL stress={-np.log(np.clip(p_st_m[np.arange(len(y_char)), y_char],1e-8,1)).mean():.4f} | "
        f"conf media clean={p_clean.max(1).mean()*100:.1f}%, stress={p_st_m.max(1).mean()*100:.1f}%"
    )

    # 2. Calibrar minCharSim bajo la regla exacta de app/engine.js:
    #    isNoise = (noiseSim > bestCharSim + 0.04) || (bestCharSim < minCharSim)
    #    Incluye rechazo de letras rotadas 90° (evita que texto de costado venza al texto derecho en auto-orientación)
    rot90_real = np.rot90(real_va, k=1, axes=(1, 2)).copy()
    rot90_serif = np.rot90(unseen_va, k=1, axes=(1, 2)).copy()
    s_rot90 = run_scores(sess, np.concatenate([rot90_real, rot90_serif], axis=0), protos_data)

    def eval_min_sim(thr: float):
        def rej_rate(sc):
            bc = sc[:, char_indices].max(axis=1)
            ns = sc[:, noise_idx]
            return float(((ns > bc + 0.04) | (bc < thr)).mean())
        fn_real = rej_rate(s_real)
        fn_stress = rej_rate(s_stress)
        fn_unseen = rej_rate(s_unseen)
        tp_noise = rej_rate(s_noise)
        tp_rot90 = rej_rate(s_rot90)
        return tp_noise, tp_rot90, fn_real, fn_stress, fn_unseen

    best_thr, best_j = 0.40, -1e9
    for thr in np.linspace(0.32, 0.44, 25):
        tp_n, tp_r90, fn_r, fn_st, fn_u = eval_min_sim(float(thr))
        # Rechazar ruido real + basura rotada 90°, penalizando fuertemente rechazar letras derechas reales o serif
        if fn_r > 0.005 or fn_st > 0.005 or fn_u > 0.005:
            continue
        score_j = tp_n + 0.35 * tp_r90 - 4.0 * fn_r - 2.0 * fn_st - 3.0 * fn_u
        if score_j > best_j:
            best_j = score_j
            best_thr = float(thr)

    tp_n, tp_r90, fn_r, fn_st, fn_u = eval_min_sim(best_thr)
    print(
        f"minCharSim óptimo: {best_thr:.3f} | NOISE reject={tp_n*100:.2f}% | rot90 reject={tp_r90*100:.1f}% | "
        f"FalseNoise real={fn_r*100:.2f}%, stress={fn_st*100:.2f}%, unseen_serif={fn_u*100:.2f}%"
    )

    protos_data["softmaxScale"] = round(best_s, 4)
    protos_data["softmaxTemp"] = round(temp, 5)
    protos_data["minCharSim"] = round(best_thr, 4)
    PROTOS_FILE.write_text(json.dumps(protos_data, ensure_ascii=False), encoding="utf-8")
    print(f"Actualizado {PROTOS_FILE}")


if __name__ == "__main__":
    main()
