# Changelog

## v1.2.3 (2026-12)

Data files are unchanged from v1.2.0.

- **Atom-consistency analysis.** `scripts/102_atom_consistency.py` reapplies the four-way decision rule of the original LLM prompts (`llm_baselines/prompts/system_tr_v1.txt`) to each prompted model's own atom relations and compares the derived label with the reported label, on Gold-480 and on the pre-review general and stress development files. The analysis is post hoc and uses only released responses, with no new inference. Its output is `results/statistics/ATOM_CONSISTENCY_v1.json`. On Gold-480, zero-shot GPT-4.1 mini rises from 0.762 to 0.971 Macro-F1 under the derived labels, and its gain from eight demonstrations falls from 0.148 to 0.006. The reported results are unchanged.

## v1.2.2 (2026-12)

Data files are unchanged from v1.2.0.

- **Shuffled evaluation view of Gold-480.** In the frozen gold file the four claims of each context follow the order supported, partially supported, contradicted, unverifiable, and the ID number gives the same cycle, so row position or ID reveals the label (479 of 480 final labels). The reported results are not affected: the encoder input held only context, question, and claim, and the LLM requests held no ID or label (verified against the SHA-256 hashes in the run records). The frozen file is unchanged. New: `data/evaluation/gold_v1.0_eval_view/` (shuffled rows with new `eval_id` values, no label or original ID; a separate key for scoring), `scripts/100_build_gold_eval_view.py`, and `scripts/101_score_gold_eval_view.py`. Scoring the frozen encoder predictions through the view gives the reported 0.830 Macro-F1.
- **Post-review encoder runs.** `eval.json` and prediction files of the runs in `runs/post_review/`, `runs/post_review_v12/`, `runs/diag_v12/`, and `runs/recheck_v11/` are now released (weights are not).
- **Training file pinned in retraining scripts.** `scripts/98_post_review_runs.py` reproduces runs trained on the v1.1.0 training split, which is not masked. It now expects `data/primary/train_v1.1.0.jsonl` (recreate it with `git show v1.1.0:data/primary/train.jsonl`; it is git-ignored) and checks its SHA-256. `scripts/98c_v12_control_runs.py` checks that `data/primary/train.jsonl` is the v1.2.0 split.

## v1.2.1 (2026-12)

Data files are unchanged from v1.2.0; this release adds files that the LRE manuscript refers to.

- Held-out atom relations: the atom-level relations recorded during construction for every held-out claim (`results/annotation/heldout_atoms/HELDOUT_ATOM_RELATIONS_v1.jsonl`).
- Analysis scripts and outputs used in the manuscript: development similarity sensitivity (`scripts/97b_dev_similarity_sensitivity.py`), Turkish marker strata from a single analyzer run (`scripts/98c_turkish_strata_consistent.py`, `results/statistics/POST_REVIEW_TURKISH_STRATA_v2.json`), and second-review analyses (`scripts/99b_post_review_r2.py`, `results/statistics/POST_REVIEW_R2_v1.json`).
- LLM baselines: optional `--endpoint` for OpenAI-compatible servers (for example Ollama).
- Documentation: added a disclaimer (constructed claims, possible errors and incomplete masking, no professional advice, no warranty) to `README.md`, `README_TR.md`, `DATA_CARD.md`, and `data/NOTICE.md`.
- Documentation: the one-claim-per-label group statement now reports the groups changed by human review. Data files are unchanged.

## v1.2.0 (2026-11)

- **Entity masking in the training split.** In v1.0.0 and v1.1.0 only the held-out set was masked, by design; a review of the training split found private names, some in contradicted or unverifiable claims. Names of private companies, brands, and private persons in 47 training context groups (188 instances; contexts, questions, and claims) were replaced with typed aliases local to each group (for example *Banka A*, *Şirket B*, *Portföy Şirketi A*, *Aracı Kurum A*, *Kişi A*), following the masking policy of the held-out set. Labels, identifiers, group structure, and all other text are unchanged. Public authorities, courts, laws, public systems, international organizations, places, and historical figures were not masked.
- The same replacement was applied to every derived or audit file that repeats these instances (`data/derived/`, `results/annotation/train/`, `results/annotation/train_audit_600/`, `results/annotation/deprecated/legacy_iaa_sample_500/`).
- The development sets and the held-out set (Gold-480) are byte-identical to v1.1.0.
- The map from aliases to real names is kept outside the public repository.
- Models and results reported for v1.1.0 were trained on the v1.1.0 training split; a control retraining on v1.2.0 (five converged seeds) reaches 0.851 ± 0.029 held-out Macro-F1 against 0.840 ± 0.010 on v1.1.0 (`results/statistics/POST_REVIEW_V12_CONTROL_v1.json`). Two v1.2.0 runs collapsed to a single class and were replaced by the next seed under a rule defined after these runs (more than 95% of general-development predictions in one class); no v1.1.0 run met it.
- Added a content removal (takedown) policy (`data/NOTICE.md`).

## v1.1.0

- Third-annotator package and sensitivity analysis for the 48 disputed held-out examples.

## v1.0.0

- Citable release with the frozen Gold-480 held-out set and all reported results.
