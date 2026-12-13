# Gold-480 evaluation view (from v1.2.2)

This folder holds a shuffled view of the frozen held-out set (Gold-480). **Use it as the input for new evaluations.**

## Why

In the frozen file `data/evaluation/gold_v1.0/gold/TR-FactBench_controlled480_GOLD_v1.0.jsonl`, the four claims of each context follow the order supported, partially supported, contradicted, unverifiable, and the number in `release_example_id` gives the same cycle. Row order or ID alone therefore predicts the label (479 of 480 final labels). The results reported for TR-FactBench are not affected: the encoder input contained only context, question, and claim, and the LLM requests contained no ID or label (their SHA-256 hashes are in the run records). The frozen file is kept unchanged so that these results stay reproducible.

## Files

| File | Content |
|---|---|
| `GOLD480_EVAL_VIEW_v1.jsonl` | `eval_id`, `context`, `question`, `claim`. Rows are shuffled across groups. No label, no original ID. |
| `GOLD480_EVAL_KEY_v1.csv` | `eval_id`, `release_example_id`, `context_group`, `gold_label`. Used only for scoring. |

Built by `scripts/100_build_gold_eval_view.py` with a fixed seed. Labels are the frozen gold labels of v1.0.

## How to evaluate

1. Give your system one row of the view at a time. Do not pass `eval_id`, the row position, or the other claims of the same context.
2. Write one line per row: `{"eval_id": "g480_1234", "label": "supported"}`.
3. Score: `python scripts/101_score_gold_eval_view.py predictions.jsonl`. It reports accuracy, Macro-F1, per-class F1, and group accuracy (all four claims of a context correct).

The view does not stop a model from having memorized the public test set. It only removes the order and ID cue.
