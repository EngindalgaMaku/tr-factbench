"""
scripts/101_score_gold_eval_view.py  (release v1.2.2)

Scores predictions on the shuffled Gold-480 evaluation view.

Input: a JSONL file with one object per line, {"eval_id": ..., "label": ...},
where label is one of supported, partially_supported, contradicted, unverifiable.
Every eval_id of the view must be present exactly once; a missing or invalid
label counts as an error.

Reports accuracy, Macro-F1, per-class F1, and group accuracy (the share of the
120 context groups whose four claims are all labeled correctly).
Usage: python scripts/101_score_gold_eval_view.py predictions.jsonl
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KEY = ROOT / "data/evaluation/gold_v1.0_eval_view/GOLD480_EVAL_KEY_v1.csv"
LABELS = ["supported", "partially_supported", "contradicted", "unverifiable"]


def f1(gold, pred, lab):
    tp = sum(g == lab and p == lab for g, p in zip(gold, pred))
    fp = sum(g != lab and p == lab for g, p in zip(gold, pred))
    fn = sum(g == lab and p != lab for g, p in zip(gold, pred))
    return 0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn)


def main(path):
    key = list(csv.DictReader(open(KEY, encoding="utf-8")))
    preds = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            o = json.loads(line)
            if o["eval_id"] in preds:
                sys.exit(f"duplicate eval_id {o['eval_id']}")
            preds[o["eval_id"]] = o.get("label")
    unknown = set(preds) - {k["eval_id"] for k in key}
    if unknown:
        sys.exit(f"{len(unknown)} unknown eval_id values, e.g. {sorted(unknown)[0]}")
    gold = [k["gold_label"] for k in key]
    pred = [preds.get(k["eval_id"]) if preds.get(k["eval_id"]) in LABELS else "<invalid>" for k in key]
    missing = sum(k["eval_id"] not in preds for k in key)
    per = {lab: f1(gold, pred, lab) for lab in LABELS}
    grp = defaultdict(list)
    for k, p in zip(key, pred):
        grp[k["context_group"]].append(p == k["gold_label"])
    out = {
        "n": len(key), "missing": missing,
        "accuracy": round(sum(g == p for g, p in zip(gold, pred)) / len(key), 4),
        "macro_f1": round(sum(per.values()) / 4, 4),
        "per_class_f1": {k: round(v, 4) for k, v in per.items()},
        "group_accuracy": round(sum(all(v) for v in grp.values()) / len(grp), 4),
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
