"""Compare two Handware benchmark runs and inspect word/character confusions."""
import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("old_report")
    ap.add_argument("new_report")
    ap.add_argument("--new-raw", default=None)
    args = ap.parse_args()

    rep_old = {r["id"]: r for r in json.loads(Path(args.old_report).read_text(encoding="utf-8"))["items"]}
    rep_new = {r["id"]: r for r in json.loads(Path(args.new_report).read_text(encoding="utf-8"))["items"]}

    print("=== HEAD-TO-HEAD DIFF ===")
    for iid in sorted(rep_new.keys()):
        if iid not in rep_old:
            continue
        o, n = rep_old[iid]["metrics"], rep_new[iid]["metrics"]
        def p(v): return "-" if v is None else f"{v*100:.1f}%"
        print(
            f"{iid:6s} | rot:{o['pred_rot_deg']}->{n['pred_rot_deg']} dsk:{o['deskew_deg']}->{n['deskew_deg']} | "
            f"CER-ns:{p(o['cer_nospace'])}->{p(n['cer_nospace'])} | Raw1:{p(o['raw_top1_cer_nospace'])}->{p(n['raw_top1_cer_nospace'])} | "
            f"KW_Ex:{p(o['kw_recall_exact'])}->{p(n['kw_recall_exact'])} KW<=1:{p(o['kw_recall_ed1'])}->{p(n['kw_recall_ed1'])} | "
            f"sim:{o['mean_sim']}->{n['mean_sim']} | rej:{o['rejected_count']}->{n['rejected_count']} | ms:{o['elapsed_ms']}->{n['elapsed_ms']}"
        )

    if args.new_raw:
        raw_new = {r["id"]: r for r in json.loads(Path(args.new_raw).read_text(encoding="utf-8"))["results"]}
        print("\n=== SAMPLE OUTPUTS & UNCONFIRMED WORDS ===")
        for iid in ["13", "17", "14", "01", "amigos"]:
            if iid not in raw_new:
                continue
            r = raw_new[iid]
            m = rep_new[iid]["metrics"]
            print(f"\n--- {iid} (rot={r.get('autoRotDeg')} dsk={r.get('deskewDeg')} sim={m['mean_sim']} ms={r.get('elapsedMs')}) ---")
            for l in (r.get("lines") or [])[:8]:
                print("  ", l)
            unconf = [
                f"{w['text']}(raw:{w['top1Raw']},s={w['meanSim']})"
                for w in r.get("words", [])
                if not w.get("isConfirmed") and len(w.get("text", "")) >= 3
            ][:14]
            print("  Unconfirmed:", ", ".join(unconf))
            conf_short = [
                f"{w['text']}({w['meanSim']})"
                for w in r.get("words", [])
                if w.get("isConfirmed") and len(w.get("text", "")) <= 2
            ][:12]
            if conf_short:
                print("  Short confirmed:", ", ".join(conf_short))


if __name__ == "__main__":
    main()
