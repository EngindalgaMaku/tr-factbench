"""
scripts/100_build_gold_eval_view.py  (release v1.2.2)

Builds a shuffled evaluation view of the frozen Gold-480 held-out set.

Why: in the frozen file the rows of each context group follow the order
supported, partially_supported, contradicted, unverifiable, and the numeric part
of release_example_id gives the same cycle. A system that sees row order or IDs
could recover the label without reading the claim. The frozen file is kept
unchanged so that all reported results stay reproducible; this view is the
recommended input for new evaluations.

Outputs (data/evaluation/gold_v1.0_eval_view/):
  GOLD480_EVAL_VIEW_v1.jsonl   eval_id, context, question, claim  (no label, no original ID, shuffled)
  GOLD480_EVAL_KEY_v1.csv      eval_id, release_example_id, context_group, gold_label
Score predictions with scripts/101_score_gold_eval_view.py.

The shuffle is fixed (seed 20261213), so the files can be rebuilt byte for byte.
Usage: python scripts/100_build_gold_eval_view.py
"""
import csv
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GOLD = ROOT / "data/evaluation/gold_v1.0/gold/TR-FactBench_controlled480_GOLD_v1.0.jsonl"
OUT = ROOT / "data/evaluation/gold_v1.0_eval_view"
SEED = 20261213


def main():
    rows = [json.loads(l) for l in GOLD.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rows) == 480
    groups = {}
    for r in rows:
        groups.setdefault(r["context"], f"ctx_{len(groups) + 1:03d}")
    assert len(groups) == 120
    rng = random.Random(SEED)
    order = list(range(len(rows)))
    rng.shuffle(order)
    codes = rng.sample(range(1000, 10000), len(rows))
    OUT.mkdir(parents=True, exist_ok=True)
    view, key = [], []
    for pos, i in enumerate(order):
        r = rows[i]
        eid = f"g480_{codes[pos]}"
        view.append({"eval_id": eid, "context": r["context"], "question": r["question"], "claim": r["claim"]})
        key.append({"eval_id": eid, "release_example_id": r["release_example_id"],
                    "context_group": groups[r["context"]], "gold_label": r["gold_label"]})
    with open(OUT / "GOLD480_EVAL_VIEW_v1.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for v in view:
            f.write(json.dumps(v, ensure_ascii=False) + "\n")
    with open(OUT / "GOLD480_EVAL_KEY_v1.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["eval_id", "release_example_id", "context_group", "gold_label"],
                           lineterminator="\n")
        w.writeheader()
        w.writerows(sorted(key, key=lambda k: k["eval_id"]))
    print(f"wrote {len(view)} rows to {OUT}")


if __name__ == "__main__":
    main()
