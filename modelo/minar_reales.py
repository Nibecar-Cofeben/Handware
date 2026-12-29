"""Mina recortes manuscritos reales ESTRICTAMENTE VERIFICADOS contra bench/ground_truth.json
desde las 13 páginas NO presentes en datos/dataset/ (01..08, 11, 14, 16, 18, 20) hacia
datos/extra_mined/ (SIN tocar jamás datos/dataset/ ni fugar nada al split de validación de 307 muestras).

v2: Alineación 1-a-1 por DP (Needleman-Wunsch / Levenshtein) por palabra y por renglón,
prohibiendo prefijos de 1 letra pegados (elimina paréntesis A)/B)/1)) y exigiendo vecinos
exactos para todo hard-positive. Genera grillas visuales para auditoría manual obligatoria.
"""
import base64
import collections
import json
import random
import re
import unicodedata
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SCRATCH = Path(r"C:\Users\nibec\.gemini\antigravity\brain\934dd420-f02d-4306-bc50-a82ccfe6f30f\scratch")
RAW_JSON = SCRATCH / "mined_raw.json"
OUT_DIR = ROOT / "datos" / "extra_mined"
OUT_META = ROOT / "datos" / "extra_mined_meta.json"

VALID_CHARS = set("0123456789ABCDEFGHIJKLMNÑOPQRSTUVWXYZ")

PLAUSIBLE_CONF = {
    "C": set("LGEOU0I"),
    "U": set("VJYO08NH"),
    "V": set("UYJNW"),
    "D": set("POB0QCR"),
    "G": set("6CQ90OBSE"),
    "O": set("0DQCUP86B"),
    "A": set("4HRNM7Q"),
    "S": set("589JCEB2"),
    "B": set("8RPDS3E6"),
    "E": set("FSCLB38G"),
    "R": set("PBKANF8H"),
    "I": set("1LTJ7YE"),
    "L": set("CITE1JU"),
    "N": set("MHRUWAI"),
    "M": set("NWHAR"),
    "T": set("I7FL1YJ"),
    "P": set("RBDFO9"),
    "F": set("ETPI7L"),
    "H": set("ANMRUB"),
    "J": set("SUILY1T"),
    "Y": set("V7TU4J9"),
    "Z": set("27S3E"),
    "Q": set("O0GD9A"),
    "K": set("RXHN"),
    "W": set("MVNU"),
    "X": set("KYH"),
    "Ñ": set("NMH"),
    "0": set("ODCQ6"),
    "1": set("IL74TJ"),
    "2": set("Z7S3"),
    "3": set("8BSE5"),
    "4": set("A1HY9"),
    "5": set("S863"),
    "6": set("G80B5"),
    "7": set("T1YZ2"),
    "8": set("BS3609"),
    "9": set("GQ84P"),
}


def norm_gt_word(w: str) -> str:
    w = w.upper().replace("Ñ", "\x01")
    w = unicodedata.normalize("NFD", w)
    w = "".join(ch for ch in w if unicodedata.category(ch) != "Mn")
    w = w.replace("\x01", "Ñ")
    return "".join(ch for ch in w if ch in VALID_CHARS)


def build_page_targets(expected_lines: list[str]) -> list[str]:
    targets = set()
    for line in expected_lines:
        toks = [norm_gt_word(t) for t in re.split(r"\s+", line.strip())]
        toks = [t for t in toks if t]
        for t in toks:
            if len(t) >= 3:
                targets.add(t)
        # Pares pegados SOLO de palabras >= 2 letras (evita A)VEMOS, B)ROMA, 1)PROYECCION)
        for i in range(len(toks) - 1):
            if len(toks[i]) >= 2 and len(toks[i + 1]) >= 2:
                pair = toks[i] + toks[i + 1]
                if 5 <= len(pair) <= 18:
                    targets.add(pair)
        for i in range(len(toks) - 2):
            if len(toks[i]) >= 2 and len(toks[i + 1]) >= 2 and len(toks[i + 2]) >= 2:
                tri = toks[i] + toks[i + 1] + toks[i + 2]
                if 6 <= len(tri) <= 18:
                    targets.add(tri)
    return sorted(targets)


def levenshtein_align(a: str, b: str) -> tuple[int, list[tuple[int | None, int | None]]]:
    """Devuelve (edit_distance, lista de pares alineados (i_en_a, j_en_b))."""
    m, n = len(a), len(b)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        ai = a[i - 1]
        row = dp[i]
        prow = dp[i - 1]
        for j in range(1, n + 1):
            cost = 0 if ai == b[j - 1] else 1
            v_sub = prow[j - 1] + cost
            v_del = prow[j] + 1
            v_ins = row[j - 1] + 1
            row[j] = v_sub if (v_sub <= v_del and v_sub <= v_ins) else (v_del if v_del <= v_ins else v_ins)
    # Backtrack
    pairs = []
    i, j = m, n
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            cost = 0 if a[i - 1] == b[j - 1] else 1
            if dp[i][j] == dp[i - 1][j - 1] + cost:
                pairs.append((i - 1, j - 1))
                i -= 1
                j -= 1
                continue
        if i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            pairs.append((i - 1, None))
            i -= 1
        else:
            pairs.append((None, j - 1))
            j -= 1
    pairs.reverse()
    return dp[m][n], pairs


def decode_data_url(url: str) -> np.ndarray | None:
    if not url or "," not in url:
        return None
    raw = base64.b64decode(url.split(",", 1)[1])
    arr = np.frombuffer(raw, dtype=np.uint8)
    im = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if im is None or im.shape != (64, 64):
        return None
    return im


def save_montage(tiles: list[tuple[np.ndarray, str]], out_path: Path, cols: int = 10) -> None:
    if not tiles:
        return
    rows = (len(tiles) + cols - 1) // cols
    tw, th = 84, 86
    grid = np.zeros((rows * th, cols * tw, 3), dtype=np.uint8)
    for idx, (im, lbl) in enumerate(tiles):
        r, c = divmod(idx, cols)
        y0, x0 = r * th, c * tw
        grid[y0 + 18 : y0 + 82, x0 + 10 : x0 + 74] = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
        cv2.putText(grid, lbl[:13], (x0 + 2, y0 + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.rectangle(grid, (x0 + 10, y0 + 18), (x0 + 74, y0 + 82), (70, 70, 70), 1)
    cv2.imwrite(str(out_path), grid)


def main():
    pages = json.loads(RAW_JSON.read_text(encoding="utf-8"))

    if OUT_DIR.exists():
        for p in OUT_DIR.rglob("*.png"):
            p.unlink()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    entries = []
    hard_tiles = []
    exact_tiles = []
    per_page_counts = collections.Counter()
    per_char_counts = collections.Counter()
    per_char_hard = collections.Counter()
    seen_box_keys = set()
    idx_global = 0

    for pinfo in pages:
        pid = pinfo["id"]
        targets = build_page_targets(pinfo["expected_lines"])

        # Construir candidatos: cada palabra detectada + pares de palabras adyacentes del mismo renglón
        cand_words = []
        by_line: dict[int, list[dict]] = collections.defaultdict(list)
        for w in pinfo["words"]:
            if len(w.get("glyphs", [])) >= 1:
                by_line[w.get("lineIndex", 0)].append(w)
                if len(w["glyphs"]) >= 3:
                    cand_words.append((w["glyphs"], w.get("text", "")))
        for li, wlist in by_line.items():
            for k in range(len(wlist) - 1):
                g2 = wlist[k]["glyphs"] + wlist[k + 1]["glyphs"]
                if 5 <= len(g2) <= 18:
                    cand_words.append((g2, (wlist[k].get("text", "") + wlist[k + 1].get("text", ""))))

        for glyphs, dec_text in cand_words:
            L = len(glyphs)
            raw_str = "".join(g["topK"][0]["c"] if g.get("topK") else "?" for g in glyphs)
            dec_str = norm_gt_word(dec_text)
            if len(raw_str) != L:
                continue

            # Buscar mejor target GT en la misma página (permitiendo ±1-2 en largo para palabras largas)
            best = None
            second_ed = 99
            for gt_w in targets:
                if abs(len(gt_w) - L) > (0 if L <= 4 else (1 if L <= 7 else 2)):
                    continue
                ed_raw, pairs_raw = levenshtein_align(raw_str, gt_w)
                ed_dec = levenshtein_align(dec_str, gt_w)[0] if len(dec_str) == L else ed_raw
                # Exigir buena coincidencia en raw (o en dec si es casi exacto)
                key = (ed_raw, ed_dec, abs(len(gt_w) - L))
                if best is None or key < best[0]:
                    if best is not None:
                        second_ed = min(second_ed, best[0][0])
                    best = (key, gt_w, pairs_raw)
                else:
                    second_ed = min(second_ed, ed_raw)

            if best is None:
                continue
            (ed_raw, ed_dec, len_diff), gt_w, pairs = best
            max_len = max(L, len(gt_w))

            # Umbrales estrictos por longitud
            if max_len == 3:
                if ed_raw != 0 or len_diff != 0:
                    continue
                if min(g.get("bestCharSim", 0.0) for g in glyphs) < 0.55:
                    continue
            elif max_len in (4, 5):
                if ed_raw > 1 or len_diff > 0 or (ed_raw > 0 and second_ed <= ed_raw):
                    continue
            elif max_len in (6, 7):
                if ed_raw > 2 or len_diff > 1 or (ed_raw > 0 and second_ed <= ed_raw):
                    continue
            else:
                # Palabras largas (>=8 chars): exigir >= 70% coincidencias exactas en raw_str (o >=75% en dec_str y >=62% en raw)
                exact_cnt = sum(1 for i, j in pairs if i is not None and j is not None and raw_str[i] == gt_w[j])
                if exact_cnt / max_len < 0.65:
                    continue
                if ed_raw > max(2, int(max_len * 0.32)):
                    continue
                if second_ed <= ed_raw and ed_raw > 0:
                    continue

            # Verificar cada posición alineada 1-a-1
            exact_pair_set = {
                (i, j) for i, j in pairs if i is not None and j is not None and raw_str[i] == gt_w[j]
            }
            if len(exact_pair_set) < (3 if max_len >= 4 else 3):
                continue

            matched_sims = [glyphs[i].get("bestCharSim", 0.0) for i, _ in exact_pair_set]
            if float(np.mean(matched_sims)) < 0.54:
                continue

            for idx_p, (i, j) in enumerate(pairs):
                if i is None or j is None:
                    continue
                g = glyphs[i]
                rc = raw_str[i]
                gc = gt_w[j]
                if gc not in VALID_CHARS:
                    continue

                # Dedup por caja exacta en la página
                bx = g.get("box", {})
                bkey = (pid, bx.get("x"), bx.get("y"), bx.get("w"), bx.get("h"))
                if bkey in seen_box_keys:
                    continue

                # Verificar anclaje por vecinos inmediatos
                left_ok = (idx_p > 0 and pairs[idx_p - 1] == (i - 1, j - 1) and (i - 1, j - 1) in exact_pair_set)
                right_ok = (idx_p + 1 < len(pairs) and pairs[idx_p + 1] == (i + 1, j + 1) and (i + 1, j + 1) in exact_pair_set)

                is_hard = (rc != gc)
                if is_hard:
                    # Hard positive: exigir len_diff==0 + vecinos exactos para 0% desalineación por indels
                    if len_diff != 0:
                        continue
                    if 0 < idx_p < len(pairs) - 1:
                        if not (left_ok and right_ok):
                            continue
                    else:
                        if not (left_ok or right_ok):
                            continue
                    topk_chars = [t["c"] for t in g.get("topK", [])]
                    if not (gc in topk_chars or rc in PLAUSIBLE_CONF.get(gc, set())):
                        continue
                    if bx.get("w", 1) / max(1, bx.get("h", 1)) > 1.85:
                        continue
                else:
                    if not (left_ok or right_ok):
                        continue
                    if g.get("bestCharSim", 0.0) < 0.46:
                        continue

                im = decode_data_url(g.get("tileUrl", ""))
                if im is None:
                    continue
                nz = float((im > 20).mean())
                if nz < 0.018 or nz > 0.46 or int(im.max()) < 180:
                    continue

                seen_box_keys.add(bkey)
                safe = "ENYE" if gc == "Ñ" else gc
                cdir = OUT_DIR / safe
                cdir.mkdir(parents=True, exist_ok=True)
                fname = f"mined_p{pid}_{safe}_{idx_global:05d}.png"
                cv2.imwrite(str(cdir / fname), im)
                entries.append(
                    {
                        "label": gc,
                        "file": f"extra_mined/{safe}/{fname}",
                        "page": pid,
                        "word": gt_w,
                        "raw": rc,
                        "hard": is_hard,
                        "sim": g.get("bestCharSim", 0.0),
                    }
                )
                per_page_counts[pid] += 1
                per_char_counts[gc] += 1
                if is_hard:
                    per_char_hard[gc] += 1
                    hard_tiles.append((im, f"p{pid} {gc}<-{rc} {gt_w[:4]}"))
                else:
                    exact_tiles.append((im, f"p{pid} {gc} {gt_w[:6]}"))
                idx_global += 1

    # Paso 2: Alineación por renglón completo (rescata palabras pegadas o partidas en 01, 04, 05, 16, 20)
    for pinfo in pages:
        pid = pinfo["id"]
        gt_lines_clean = ["".join(norm_gt_word(t) for t in re.split(r"\s+", ln.strip()) if len(norm_gt_word(t)) >= 2) for ln in pinfo["expected_lines"]]
        gt_lines_clean = [s for s in gt_lines_clean if len(s) >= 6]
        by_line: dict[int, list[dict]] = collections.defaultdict(list)
        for w in pinfo["words"]:
            if w.get("glyphs"):
                by_line[w.get("lineIndex", 0)].append(w)

        for li, wlist in by_line.items():
            line_glyphs = [g for w in wlist for g in w["glyphs"]]
            if len(line_glyphs) < 6:
                continue
            raw_line = "".join(g["topK"][0]["c"] if g.get("topK") else "?" for g in line_glyphs)
            if len(raw_line) != len(line_glyphs):
                continue

            # Buscar mejor línea GT con alineación DP global/semi-global (máxima cantidad de corridas exactas >= 3)
            best_ln = None
            for gt_ln in gt_lines_clean:
                if abs(len(gt_ln) - len(raw_line)) > max(12, int(len(gt_ln) * 0.55)):
                    continue
                ed, pairs = levenshtein_align(raw_line, gt_ln)
                # Contar solo posiciones en corridas exactas de >= 3 consecutivos (anclaje inconfundible)
                run_exact = 0
                cur_run = 0
                for i, j in pairs:
                    if i is not None and j is not None and raw_line[i] == gt_ln[j]:
                        cur_run += 1
                    else:
                        if cur_run >= 3:
                            run_exact += cur_run
                        cur_run = 0
                if cur_run >= 3:
                    run_exact += cur_run
                if run_exact >= 6 and (best_ln is None or run_exact > best_ln[0]):
                    best_ln = (run_exact, gt_ln, pairs)

            if best_ln is None:
                continue
            run_exact, gt_ln, pairs = best_ln
            # Identificar todas las corridas exactas de largo >= 3
            in_anchor_run = [False] * len(pairs)
            k = 0
            while k < len(pairs):
                start = k
                while k < len(pairs) and pairs[k][0] is not None and pairs[k][1] is not None and raw_line[pairs[k][0]] == gt_ln[pairs[k][1]]:
                    k += 1
                if k - start >= 3:
                    for m in range(start, k):
                        in_anchor_run[m] = True
                if k == start:
                    k += 1

            for idx_p, (i, j) in enumerate(pairs):
                if i is None or j is None:
                    continue
                g = line_glyphs[i]
                rc, gc = raw_line[i], gt_ln[j]
                if gc not in VALID_CHARS:
                    continue
                bx = g.get("box", {})
                bkey = (pid, bx.get("x"), bx.get("y"), bx.get("w"), bx.get("h"))
                if bkey in seen_box_keys:
                    continue

                is_hard = (rc != gc)
                if not is_hard:
                    if not in_anchor_run[idx_p] or g.get("bestCharSim", 0.0) < 0.48:
                        continue
                else:
                    # Exigir >= 2 exactos a izquierda Y >= 2 exactos a derecha en alineación 1-a-1 (cero indels vecinos!)
                    if idx_p < 2 or idx_p + 2 >= len(pairs):
                        continue
                    l2 = all(pairs[idx_p - d] == (i - d, j - d) and raw_line[i - d] == gt_ln[j - d] for d in (1, 2))
                    r2 = all(pairs[idx_p + d] == (i + d, j + d) and raw_line[i + d] == gt_ln[j + d] for d in (1, 2))
                    if not (l2 and r2):
                        continue
                    topk_chars = [t["c"] for t in g.get("topK", [])]
                    if not (gc in topk_chars or rc in PLAUSIBLE_CONF.get(gc, set())):
                        continue
                    if bx.get("w", 1) / max(1, bx.get("h", 1)) > 1.85:
                        continue

                im = decode_data_url(g.get("tileUrl", ""))
                if im is None:
                    continue
                nz = float((im > 20).mean())
                if nz < 0.018 or nz > 0.46 or int(im.max()) < 180:
                    continue

                seen_box_keys.add(bkey)
                safe = "ENYE" if gc == "Ñ" else gc
                cdir = OUT_DIR / safe
                cdir.mkdir(parents=True, exist_ok=True)
                fname = f"mined_p{pid}_{safe}_{idx_global:05d}.png"
                cv2.imwrite(str(cdir / fname), im)
                entries.append(
                    {
                        "label": gc,
                        "file": f"extra_mined/{safe}/{fname}",
                        "page": pid,
                        "word": gt_ln[max(0, j - 3) : j + 4],
                        "raw": rc,
                        "hard": is_hard,
                        "sim": g.get("bestCharSim", 0.0),
                    }
                )
                per_page_counts[pid] += 1
                per_char_counts[gc] += 1
                if is_hard:
                    per_char_hard[gc] += 1
                    hard_tiles.append((im, f"p{pid} {gc}<-{rc} {gt_ln[max(0,j-2):j+3]}"))
                else:
                    exact_tiles.append((im, f"p{pid} {gc} {gt_ln[max(0,j-2):j+3]}"))
                idx_global += 1

    OUT_META.write_text(json.dumps({"version": 3, "items": entries}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Total minados verificados v2: {len(entries)} (exactos={len(exact_tiles)}, hard_pos={len(hard_tiles)})")
    print("Por página:", sorted(per_page_counts.items()))
    print("Por carácter:", sorted(per_char_counts.items()))
    print("Hard positives por carácter:", per_char_hard.most_common(25))

    save_montage(hard_tiles[:160], SCRATCH / "audit_mined_hard_v2.png", cols=10)
    rng = random.Random(42)
    rng.shuffle(exact_tiles)
    save_montage(exact_tiles[:100], SCRATCH / "audit_mined_sample_v2.png", cols=10)
    print("Guardadas grillas audit_mined_hard_v2.png y audit_mined_sample_v2.png en scratch")


if __name__ == "__main__":
    main()
