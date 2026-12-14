"""Build human-scored eval triples from wmt25-genmt-humeval.jsonl and normalise to 1/3/5.

Bins (half-open): <40 -> 1 (bad), 40..<70 -> 3 (average), >=70 -> 5 (good).
Also writes label_lo / label_hi with cutoffs shifted by -5 / +5 for a sensitivity check.

Usage:
  python build_eval_set.py --file wmt25-general-mt/data/wmt25-genmt-humeval.jsonl --lps en-bho_IN en-is_IS en-zh_CN cs-de_DE
"""
import argparse, json
from collections import Counter

import numpy as np
import pandas as pd


def bin_label(s, lo=40, hi=70):
    return 1 if s < lo else (3 if s < hi else 5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", required=True)
    ap.add_argument("--lps", nargs="+", default=["en-bho_IN", "en-is_IS", "en-zh_CN", "cs-de_DE"])
    ap.add_argument("--lo", type=float, default=40)
    ap.add_argument("--hi", type=float, default=70)
    a = ap.parse_args()

    rows = []
    with open(a.file, encoding="utf-8") as f:
        for line in f:
            e = json.loads(line)
            lp = e["doc_id"].split("_#_")[0]
            if lp not in a.lps:
                continue
            for system, sc_list in e["scores"].items():
                if system == "refA":
                    continue
                vals = [s["score"] for s in (sc_list or []) if s and s.get("score") is not None]
                mt = (e.get("tgt_text") or {}).get(system)
                if not vals or not mt:
                    continue
                rows.append({"lp": lp, "doc_id": e["doc_id"], "system": system, "src": e["src_text"],
                             "mt": mt, "human": float(np.mean(vals)), "n_annot": len(vals)})

    df = pd.DataFrame(rows)
    df["label"] = df.human.apply(lambda s: bin_label(s, a.lo, a.hi))
    df["label_lo"] = df.human.apply(lambda s: bin_label(s, a.lo - 5, a.hi - 5))
    df["label_hi"] = df.human.apply(lambda s: bin_label(s, a.lo + 5, a.hi + 5))

    for lp, g in df.groupby("lp"):
        print(f"\n== {lp}: {len(g)} triples ==")
        print("human score percentiles (10/25/50/75/90):", np.percentile(g.human, [10, 25, 50, 75, 90]).round(1))
        cnt = Counter(g.label)
        print("label share:", {k: f"{cnt[k] / len(g):.1%} (n={cnt[k]})" for k in (1, 3, 5)})
        print("histogram (0-100, bins of 10):", np.histogram(g.human, bins=range(0, 101, 10))[0].tolist())
        g.to_csv(f"judge_eval_{lp}.csv", index=False)
    print("\nSaved judge_eval_<lp>.csv per language pair")


if __name__ == "__main__":
    main()
