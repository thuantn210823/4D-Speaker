#!/usr/bin/env python
"""Step 4: merge the evaluate.py JSON files into one Markdown table and one CSV.

    python summarize.py results/*.json --out results/summary
"""
import argparse
import json

COLS = ["size_MB", "s_per_chunk", "eer_chunk", "mindcf_chunk", "eer_utt", "mindcf_utt", "cos_mean", "cos_min"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jsons", nargs="+")
    ap.add_argument("--out", default="summary", help="writes <out>.md and <out>.csv")
    a = ap.parse_args()
    md = ["| model | system | " + " | ".join(COLS) + " |", "|" + "---|" * (len(COLS) + 2)]
    csv = ["model,system," + ",".join(COLS)]
    for f in a.jsons:
        r = json.load(open(f))
        for i, (name, s) in enumerate(r["systems"].items()):
            md.append("| %s | %s | %s |" % (r["model"] if i == 0 else "", name, " | ".join(str(s[c]) for c in COLS)))
            csv.append(",".join([r["model"], name] + [str(s[c]) for c in COLS]))
    open(a.out + ".md", "w").write("\n".join(md) + "\n")
    open(a.out + ".csv", "w").write("\n".join(csv) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
