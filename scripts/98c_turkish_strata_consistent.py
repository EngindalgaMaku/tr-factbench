"""Held-out encoder errors by label x -Abil- marker, computed in the SAME analyzer run as
scripts/94_turkish_phenomena.py (Table 18 of the LRE manuscript).

Why: zeyrek's output for a token can depend on which tokens it analyzed before. Script 98b
analyzes the held-out claims first and marks more tokens than script 94, which analyzes the
training and development splits first. This script repeats script 94's exact call sequence
(all splits in the same order, claims, contexts and overlaps) and only then computes the
strata, so its counts agree with Table 18. It checks that agreement before writing.

Usage (Windows, repo root): python scripts/98c_turkish_strata_consistent.py
Output: results/statistics/POST_REVIEW_TURKISH_STRATA_v2.json
"""
import importlib.util
import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

if os.environ.get("PYTHONHASHSEED") != "0":   # same convention as script 98b
    sys.exit(subprocess.call([sys.executable] + sys.argv, env={**os.environ, "PYTHONHASHSEED": "0"}))

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("tp94", ROOT / "scripts" / "94_turkish_phenomena.py")
tp = importlib.util.module_from_spec(spec)
_argv = sys.argv
sys.argv = [sys.argv[0]]
spec.loader.exec_module(tp)   # helpers only; main() is not called on import
sys.argv = _argv

OUT = ROOT / "results/statistics/POST_REVIEW_TURKISH_STRATA_v2.json"
LABELS = tp.LABELS


def main():
    # 1) replay script 94's call sequence so the analyzer reaches the same state
    able_share = {}
    gold_rows = None
    for name, rel in tp.SPLITS.items():
        rows = tp.load_jsonl(ROOT / rel)
        if name == "gold480":
            gold_rows = rows
        seen = set()
        cnt = defaultdict(lambda: [0, 0])
        for r in rows:
            cm = tp.markers(r["claim"])
            if r["context"] not in seen:
                seen.add(r["context"])
                tp.markers(r["context"])
            tp.overlaps(r["claim"], r["context"])
            c = cnt[r["gold_label"]]
            c[0] += 1
            c[1] += "able" in cm
        able_share[name] = {lab: cnt[lab][1] for lab in LABELS}

    # 2) check against the published Table 18 counts (held-out: 44/39/19/9 of 120/119/121/120)
    expected = {"supported": 44, "partially_supported": 39, "contradicted": 19, "unverifiable": 9}
    got = able_share["gold480"]
    print("held-out -Abil- counts:", got, "| Table 18:", expected)
    if got != expected:
        sys.exit("STOP: counts differ from Table 18; nothing written.")

    # 3) strata on the held-out set, same marker results (cached in tp._feat)
    pred = {r.get("release_example_id") or r["example_id"]: r["predicted_label"]
            for r in tp.load_jsonl(tp.ENCODER)}
    strata = defaultdict(lambda: [0, 0])
    for r in gold_rows:
        m = tp.markers(r["claim"])
        lab = r["gold_label"]
        err = pred[r["release_example_id"]] != lab
        groups = ["any", "able" if "able" in m else "no_able"]
        if not any(k in m for k in tp.MARKERS):
            groups.append("none_of_three")
        if "neg" in m:
            groups.append("neg")
        for g in groups:
            strata[(lab, g)][0] += err
            strata[(lab, g)][1] += 1
            strata[("all", g)][0] += err
            strata[("all", g)][1] += 1
    res = {"note": "same analyzer run as script 94 / Table 18",
           "heldout_encoder_error_by_label_and_marker": {
               lab: {g: {"errors": strata[(lab, g)][0], "n": strata[(lab, g)][1],
                         "rate": round(strata[(lab, g)][0] / strata[(lab, g)][1], 3) if strata[(lab, g)][1] else None}
                     for g in ("any", "able", "no_able", "none_of_three", "neg")}
               for lab in LABELS + ["all"]}}
    OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=1, ensure_ascii=False))
    print("written:", OUT)


if __name__ == "__main__":
    main()
