"""Handware End-to-End Benchmark Scorer.

Reads bench/ground_truth.json + bench/raw_results.json, computes per-image and
aggregate metrics (orientation, CER, CER-nospace, raw Top-1 CER, WER,
Key-Word Recall exact / ed<=1 / glued-substring, line/glyph counts, runtime),
assigns concrete root-cause failure diagnoses, writes bench/report.json, and
prints a concise Markdown summary table.
"""
import argparse
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path


def norm_text(s: str) -> str:
    """Uppercase, preserve Ñ, strip accents and non-alphanumeric punctuation."""
    s = (s or "").upper().replace("Ñ", "\x01")
    s = unicodedata.normalize("NFD", s)
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    s = s.replace("\x01", "Ñ")
    s = re.sub(r"[^A-ZÑ0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def norm_nospace(s: str) -> str:
    return norm_text(s).replace(" ", "")


def edit_distance(a, b) -> int:
    """Fast Myers/Wagner-Fischer Levenshtein distance for strings or token lists."""
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    if la < lb:
        a, b = b, a
        la, lb = lb, la
    prev = list(range(lb + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * lb
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[lb]


def keyword_recall(key_words, pred_tokens, pred_nospace):
    """Compute multiset exact recall, edit-distance<=1 recall, and glued-substring recall."""
    norm_kws = [norm_text(w) for w in key_words if norm_text(w)]
    if not norm_kws:
        return None, None, None, []

    pred_pool_exact = Counter(pred_tokens)
    exact_hits = 0
    ed1_hits = 0
    glued_hits = 0
    missed = []

    # Exact multiset matching
    remaining_for_ed1 = Counter(pred_tokens)
    unmatched_kws = []
    for kw in norm_kws:
        if pred_pool_exact[kw] > 0:
            pred_pool_exact[kw] -= 1
            remaining_for_ed1[kw] -= 1
            exact_hits += 1
            ed1_hits += 1
            glued_hits += 1
        else:
            unmatched_kws.append(kw)

    # ED<=1 matching on remaining tokens (min len >= 3 for ed1 to avoid 2-char accidental matches)
    pred_list = list(remaining_for_ed1.elements())
    used_idx = set()
    for kw in unmatched_kws:
        best_i = -1
        best_d = 999
        max_d = 1 if len(kw) >= 3 else 0
        if max_d > 0:
            for i, pt in enumerate(pred_list):
                if i in used_idx:
                    continue
                if abs(len(pt) - len(kw)) > max_d:
                    continue
                d = edit_distance(kw, pt)
                if d <= max_d and d < best_d:
                    best_d = d
                    best_i = i
                    if d == 1:
                        break
        if best_i >= 0:
            used_idx.add(best_i)
            ed1_hits += 1
            glued_hits += 1
        else:
            # Check if keyword appears glued inside the spaceless prediction string (len >= 4)
            if len(kw) >= 4 and kw in pred_nospace:
                glued_hits += 1
            missed.append(kw)

    n = len(norm_kws)
    return round(exact_hits / n, 4), round(ed1_hits / n, 4), round(glued_hits / n, 4), missed


def diagnose_item(gt, raw, metrics):
    tags = []
    if raw.get("error"):
        return ["RUNTIME_ERROR"]
    if metrics["orient_ok"] is False:
        tags.append(f"WRONG_ORIENT(got={raw.get('autoRotDeg')}°,exp={gt['true_rot_cw']}°)")
    if abs(gt.get("skew_approx_deg", 0)) >= 12:
        tags.append(f"SEVERE_SKEW({gt['skew_approx_deg']}°)")
    exp_g = metrics["expected_glyph_count"]
    got_g = metrics["glyph_count"]
    if exp_g > 0:
        ratio = got_g / exp_g
        if ratio < 0.45:
            tags.append(f"UNDER_SEG(glyphs={got_g}/{exp_g})")
        elif ratio > 1.55:
            tags.append(f"OVER_SEG_NOISE(glyphs={got_g}/{exp_g})")
    rej = raw.get("rejectedCount", 0)
    if got_g + rej > 0 and rej / (got_g + rej) > 0.45:
        tags.append(f"HIGH_REJECT({rej}/{got_g + rej})")
    mean_sim = metrics.get("mean_sim")
    if mean_sim is not None and mean_sim < 0.58:
        tags.append(f"LOW_SIM({mean_sim:.2f})")
    cer_ns = metrics.get("cer_nospace")
    cer = metrics.get("cer")
    raw_cer_ns = metrics.get("raw_top1_cer_nospace")
    if cer is not None and cer_ns is not None and (cer - cer_ns) > 0.12:
        tags.append("BAD_WORD_SPACING")
    if cer_ns is not None and raw_cer_ns is not None and (cer_ns - raw_cer_ns) > 0.04:
        tags.append("BEAM_HURT_CER")
    if (
        metrics.get("kw_recall_ed1") is not None
        and metrics.get("kw_recall_glued") is not None
        and (metrics["kw_recall_glued"] - metrics["kw_recall_ed1"]) >= 0.12
    ):
        tags.append("GLUED_WORDS")
    if not tags and (metrics.get("cer") is None or metrics["cer"] <= 0.15):
        tags.append("GOOD")
    elif not tags:
        tags.append("CLASSIFIER_OR_SPLIT_ERR")
    return tags


def score_all(gt_path: Path, raw_path: Path, out_path: Path):
    gt_data = json.loads(gt_path.read_text(encoding="utf-8"))
    raw_data = json.loads(raw_path.read_text(encoding="utf-8"))

    raw_by_id = {r["id"]: r for r in raw_data.get("results", [])}
    scored_items = []

    for gt in gt_data["items"]:
        iid = gt["id"]
        if iid not in raw_by_id:
            continue
        raw = raw_by_id[iid]

        exp_lines = [norm_text(l) for l in gt.get("expected_lines", []) if norm_text(l)]
        exp_text = " ".join(exp_lines)
        exp_nospace = exp_text.replace(" ", "")
        exp_words = exp_text.split() if exp_text else []

        pred_lines_raw = raw.get("lines") or []
        pred_lines = [norm_text(l) for l in pred_lines_raw if norm_text(l)]
        pred_text = " ".join(pred_lines)
        pred_nospace = pred_text.replace(" ", "")
        pred_words = pred_text.split() if pred_text else []

        # Raw Top-1 (pre-beam) string from word diagnostics
        raw_top1_words = [norm_text(w.get("top1Raw", "")) for w in raw.get("words", [])]
        raw_top1_text = " ".join(w for w in raw_top1_words if w)
        raw_top1_nospace = raw_top1_text.replace(" ", "")

        auto_rot_deg = raw.get("autoRotDeg", (raw.get("autoRotCw", 0) or 0) * 90) % 360
        orient_ok = (auto_rot_deg == gt["true_rot_cw"] % 360)

        cer = round(edit_distance(exp_text, pred_text) / len(exp_text), 4) if exp_text else None
        cer_nospace = (
            round(edit_distance(exp_nospace, pred_nospace) / len(exp_nospace), 4)
            if exp_nospace
            else None
        )
        raw_top1_cer = (
            round(edit_distance(exp_text, raw_top1_text) / len(exp_text), 4)
            if exp_text and raw_top1_text
            else None
        )
        raw_top1_cer_nospace = (
            round(edit_distance(exp_nospace, raw_top1_nospace) / len(exp_nospace), 4)
            if exp_nospace and raw_top1_nospace
            else None
        )
        wer = round(edit_distance(exp_words, pred_words) / len(exp_words), 4) if exp_words else None

        kw_exact, kw_ed1, kw_glued, kw_missed = keyword_recall(
            gt.get("key_words", []), pred_words, pred_nospace
        )

        words_meta = raw.get("words", [])
        sims = [w["meanSim"] for w in words_meta if w.get("meanSim") is not None]
        mean_sim = round(sum(sims) / len(sims), 4) if sims else None
        conf_count = sum(1 for w in words_meta if w.get("isConfirmed"))
        conf_ratio = round(conf_count / len(words_meta), 4) if words_meta else 0.0

        metrics = {
            "orient_ok": orient_ok,
            "pred_rot_deg": auto_rot_deg,
            "true_rot_deg": gt["true_rot_cw"],
            "deskew_deg": raw.get("deskewDeg", 0),
            "polarity": raw.get("polarityUsed", ""),
            "cer": cer,
            "cer_nospace": cer_nospace,
            "raw_top1_cer": raw_top1_cer,
            "raw_top1_cer_nospace": raw_top1_cer_nospace,
            "wer": wer,
            "kw_recall_exact": kw_exact,
            "kw_recall_ed1": kw_ed1,
            "kw_recall_glued": kw_glued,
            "line_count": len(pred_lines),
            "expected_line_count": len(exp_lines),
            "word_count": len(pred_words),
            "expected_word_count": len(exp_words),
            "glyph_count": raw.get("glyphCount", 0),
            "expected_glyph_count": len(exp_nospace),
            "rejected_count": raw.get("rejectedCount", 0),
            "confirmed_ratio": conf_ratio,
            "mean_sim": mean_sim,
            "elapsed_ms": raw.get("elapsedMs", 0),
        }
        diagnoses = diagnose_item(gt, raw, metrics)

        scored_items.append(
            {
                "id": iid,
                "category": gt["category"],
                "file": gt["file"],
                "challenges": gt.get("challenges", []),
                "metrics": metrics,
                "diagnoses": diagnoses,
                "sample_pred_lines": pred_lines[:4],
                "sample_missed_kw": kw_missed[:10],
                "debug_image": raw.get("debugImage", ""),
                "error": raw.get("error"),
            }
        )

    def agg_group(items):
        if not items:
            return {}
        def mean_of(key):
            vals = [it["metrics"][key] for it in items if it["metrics"].get(key) is not None]
            return round(sum(vals) / len(vals), 4) if vals else None

        orient_ok_n = sum(1 for it in items if it["metrics"]["orient_ok"])
        total_ms = sum(it["metrics"]["elapsed_ms"] for it in items)
        return {
            "count": len(items),
            "orient_acc": round(orient_ok_n / len(items), 4),
            "orient_ok_str": f"{orient_ok_n}/{len(items)}",
            "mean_cer": mean_of("cer"),
            "mean_cer_nospace": mean_of("cer_nospace"),
            "mean_raw_top1_cer_nospace": mean_of("raw_top1_cer_nospace"),
            "mean_wer": mean_of("wer"),
            "mean_kw_exact": mean_of("kw_recall_exact"),
            "mean_kw_ed1": mean_of("kw_recall_ed1"),
            "mean_kw_glued": mean_of("kw_recall_glued"),
            "mean_sim": mean_of("mean_sim"),
            "mean_elapsed_ms": round(total_ms / len(items), 1),
            "total_elapsed_ms": total_ms,
        }

    by_cat = {}
    for cat in ["handwritten_page", "real_photo", "letter_sheet", "cover_or_printed"]:
        grp = [it for it in scored_items if it["category"] == cat]
        if grp:
            by_cat[cat] = agg_group(grp)

    primary = [it for it in scored_items if it["category"] in ("handwritten_page", "real_photo")]
    report = {
        "meta": raw_data.get("meta", {}),
        "summary": {
            "primary_handwritten_plus_real": agg_group(primary),
            "all": agg_group(scored_items),
            "by_category": by_cat,
        },
        "items": scored_items,
    }
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Print crisp Markdown summary table
    def fmt_pct(v):
        return "-" if v is None else f"{v * 100:.1f}%"

    print("\n=== HANDWARE BENCHMARK REPORT ===")
    print("| ID | Cat | Rot (got/exp) | Deskew | CER | CER-ns | Raw1-ns | WER | KW-Ex | KW<=1 | Glyphs (got/exp) | Rej | ms | Diagnoses |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for it in scored_items:
        m = it["metrics"]
        rot_s = f"{m['pred_rot_deg']}/{m['true_rot_deg']}" + (" OK" if m["orient_ok"] else " X")
        cat_s = {"handwritten_page": "HW", "real_photo": "REAL", "letter_sheet": "LTR", "cover_or_printed": "PRT"}[it["category"]]
        print(
            f"| {it['id']} | {cat_s} | {rot_s} | {m['deskew_deg']:.1f} | "
            f"{fmt_pct(m['cer'])} | {fmt_pct(m['cer_nospace'])} | {fmt_pct(m['raw_top1_cer_nospace'])} | "
            f"{fmt_pct(m['wer'])} | {fmt_pct(m['kw_recall_exact'])} | {fmt_pct(m['kw_recall_ed1'])} | "
            f"{m['glyph_count']}/{m['expected_glyph_count']} | {m['rejected_count']} | {m['elapsed_ms']} | "
            f"{', '.join(it['diagnoses'][:3])} |"
        )

    print("\n--- AGGREGATES ---")
    for label, grp in [
        ("PRIMARY (HW+REAL)", report["summary"]["primary_handwritten_plus_real"]),
        ("HANDWRITTEN PAGES", by_cat.get("handwritten_page", {})),
        ("REAL PHOTOS", by_cat.get("real_photo", {})),
    ]:
        if not grp:
            continue
        print(
            f"{label}: n={grp['count']} | Orient={grp['orient_ok_str']} ({fmt_pct(grp['orient_acc'])}) | "
            f"CER={fmt_pct(grp['mean_cer'])} (ns={fmt_pct(grp['mean_cer_nospace'])}, raw1_ns={fmt_pct(grp['mean_raw_top1_cer_nospace'])}) | "
            f"WER={fmt_pct(grp['mean_wer'])} | KW_Ex={fmt_pct(grp['mean_kw_exact'])} KW<=1={fmt_pct(grp['mean_kw_ed1'])} KW_Glued={fmt_pct(grp['mean_kw_glued'])} | "
            f"avg={grp['mean_elapsed_ms']}ms"
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", default="bench/ground_truth.json")
    ap.add_argument("--raw", default="bench/raw_results.json")
    ap.add_argument("--out", default="bench/report.json")
    args = ap.parse_args()
    score_all(Path(args.gt), Path(args.raw), Path(args.out))
