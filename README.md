# TR-FactBench

**A Multi-Domain Benchmark for Source-Grounded Factuality Verification in Turkish**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23456359.svg)](https://doi.org/10.5281/zenodo.23456359)
[![License: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)
[![Release](https://img.shields.io/badge/release-v1.1.0-green.svg)](CITATION.cff)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](requirements.txt)
[![Selected checkpoint](https://img.shields.io/badge/selected_checkpoint-H1_DROP10_S45-green.svg)](final_config.lock.yaml)
[![K1 Model on HF](https://img.shields.io/badge/🤗%20K1%20Model-angeldust007%2Ftr--factbench--electra--lora-yellow.svg)](https://huggingface.co/angeldust007/tr-factbench-electra-lora)
[![Atomizer on HF](https://img.shields.io/badge/🤗%20Atomizer-angeldust007%2Ftr--factbench--gemma--atomizer-orange.svg)](https://huggingface.co/angeldust007/tr-factbench-gemma-atomizer)

**[Türkçe dokümantasyon](README_TR.md)**

> **v1.1.0** adds a post-release sensitivity analysis of the Gold-480 adjudication. A third annotator, independent of A and B, blind-labeled the 48 A/B disagreements mixed with 32 agreed examples under a pre-registered analysis plan (`results/annotation/gold480_annotator_c/`, `scripts/95`, `scripts/96`). The third annotator chose the adjudicated label on 46 of the 48 disagreements, and majority labels change 2 of the 480 gold labels. Gold labels and data files are unchanged.

> **v1.0.1** adds the human-reference analysis (Annotator B scored against the adjudicated labels, with the same bootstrap; `scripts/92`), Turkish-aware lower-casing in the dataset profile (`scripts/93`), and the Turkish morphological-marker and lemma-overlap analysis (`scripts/94_turkish_phenomena.py`, outputs in `results/statistics/`). Data files are unchanged.
>
> **Release v1.0.0.** This is the citable release of TR-FactBench. It freezes the four splits and adds the Gold-480 held-out results: the frozen predictions of the encoder and of eight prompted LLM conditions (`results/llm_baselines/gold_v1.0/`), the paired context-group bootstrap (`scripts/46_gold_group_bootstrap.py`), the Gold-480 context ablation (`scripts/91_gold480_context_ablation.py`), the per-class, annotator-robustness and error-overlap analyses (`scripts/92_gold480_supplementary_analyses.py`), and the dataset profile (`scripts/93_dataset_profile.py`). Directory names such as `preview_v0.1/` are kept unchanged so that earlier paths remain valid.
>
> **Annotation status.** The first blind-human review pass is complete: DEV960 960/960 and Dev600 600/600. Use `data/evaluation/preview_v0.1/` for new evaluations. A frozen 480-example dual-annotator gold set is in `data/evaluation/gold_v1.0/`. Training labels remain construction-time (silver); a frozen 600-example prefix of train is a noise estimate, not gold.
>
> **Selected model:** `H1_DROP10_S45` — ELECTRA-TR, LoRA r=16, dropout=0.10, seed=45. DEV960=0.9014, DEV600=0.8675. See [`final_config.lock.yaml`](final_config.lock.yaml).

## Overview

TR-FactBench evaluates whether a Turkish claim is supported by a supplied source passage. It covers **finance, legal, and medical** content and uses four labels: `supported`, `partially_supported`, `contradicted`, and `unverifiable`. For definitions and decision rules see [Label definitions](#label-definitions) and the [Label Guide](docs/LABEL_GUIDE.md).

## Key results at a glance

**Held-out set (Gold-480, the reference evaluation).** Two annotators agreed on 432 of 480 examples (Cohen's κ = 0.867). The selected ELECTRA-TR encoder reaches **0.830 Macro-F1** (95% CI [0.798, 0.860]); the four strongest prompted LLM conditions reach 0.899–0.910, and the second annotator scored against the adjudicated labels reaches 0.900. Details: `results/llm_baselines/gold_v1.0/` and `scripts/46`, `scripts/92`.

**Development sets.**

TR-FactBench compares a locally deployable Turkish encoder with four general-purpose LLMs under zero-shot and 8-shot prompting. The table below reports the best prompting condition observed for each LLM alongside the selected ELECTRA checkpoint. Full per-condition results are in the [LLM baselines](#llm-baselines) section.

The reported scores were obtained on the archived pre-review evaluation files retained under `data/evaluation/legacy_experiment_version/`.

| System | DEV960-GEN Macro-F1 | DEV600-STR Macro-F1 |
|---|---:|---:|
| Gemma 4 26B MoE | **0.9699** (8-shot) | **0.9599** (zero-shot) |
| LLaMA 3.3 70B | 0.9678 (8-shot) | 0.8481 (8-shot) |
| GPT-4.1 mini | 0.9443 (8-shot) | 0.8885 (8-shot) |
| Qwen2.5 72B | 0.9310 (8-shot) | 0.7812 (8-shot) |
| **Selected ELECTRA-TR** (H1_DROP10_S45) | **0.9014** | **0.8675** |

Key observations: Gemma 4 26B achieves the strongest overall performance across both sets. The selected local ELECTRA checkpoint remains competitive on the stress set, outperforming the best Qwen and matching GPT-4.1 mini. Few-shot prompting is not uniformly beneficial — Gemma performs better zero-shot than 8-shot on DEV600-STR. ELECTRA provides local inference without per-example API calls.

The repository keeps the dataset, deterministic derived views, training and evaluation code, run-level predictions, validation reports, and canonical benchmark results together. Model weights are not stored in Git; the selected K1 LoRA adapter is published at [angeldust007/tr-factbench-electra-lora](https://huggingface.co/angeldust007/tr-factbench-electra-lora), and the companion K2 proposition atomizer QLoRA adapter is published at [angeldust007/tr-factbench-gemma-atomizer](https://huggingface.co/angeldust007/tr-factbench-gemma-atomizer).

## What is included

- **Primary dataset splits:** 6,360 examples in 1,590 context groups
- **Frozen gold set:** 480 dual-annotator examples in 120 groups (`data/evaluation/gold_v1.0/`)
- **Derived experiment views:** domain-specific, mixed-domain, and leave-one-domain-out splits
- **Training pipeline:** full fine-tuning, freezing, and LoRA configurations
- **Evaluation pipeline:** general, stress, and domain-specific evaluation sets
- **Run archive:** predictions, metrics, configuration records, and validation outputs
- **Canonical results:** one machine-readable metrics table rebuilt from run-level predictions

## Dataset overview

### Primary splits

| Split | File | Examples | Context groups | Per-class count |
|---|---|---:|---:|---:|
| Train | `data/primary/train.jsonl` | 4,800 | 1,200 | 1,200 |
| General development | `data/evaluation/preview_v0.1/dev_general.jsonl` | 960 | 240 | ~240 |
| Stress development | `data/evaluation/preview_v0.1/dev_stress.jsonl` | 600 | 150 | ~150 |
| Gold-480 (frozen) | `data/evaluation/gold_v1.0/gold/TR-FactBench_controlled480_GOLD_v1.0.jsonl` | 480 | 120 | ~120 |
| **Total (primary + eval)** |  | **6,840** | **1,710** |  |

For **new evaluations**, use:

- `data/evaluation/preview_v0.1/dev_general.jsonl`
- `data/evaluation/preview_v0.1/dev_stress.jsonl`
- `data/evaluation/gold_v1.0/` for the frozen dual-annotator gold set
- `data/evaluation/gold_v1.0_eval_view/` as the **input** for new held-out evaluations: the same 480 examples, shuffled, without IDs or labels, scored with `scripts/101_score_gold_eval_view.py` (from v1.2.2)

Gold-480 is a separate held-out set; it does not overlap train, DEV960, or Dev600.

> **Row order in the frozen gold file.** In `TR-FactBench_controlled480_GOLD_v1.0.jsonl` the four claims of each context appear in the order supported, partially supported, contradicted, unverifiable, and the ID number follows the same cycle. A system that sees row positions or IDs can recover the label. The reported results are not affected (no ID, position, or label reached any system), but new evaluations should use the shuffled view in `data/evaluation/gold_v1.0_eval_view/` and process each example on its own.

Domain-specific preview views are available under `data/evaluation/preview_v0.1/domain/`.

Each `context_id` is paired with four claims, constructed to target one `supported`, one `partially_supported`, one `contradicted`, and one `unverifiable` example. After human review, a few groups no longer contain one claim of each label (DEV960 2/240, Dev600 3/150, held-out 1/120; training 0). This grouped design keeps the source passage fixed while varying the factual relation between context and claim.

Files under `data/derived/` are deterministic subsets or combinations of the primary splits. They support domain-transfer and data-composition experiments but **do not add new examples** to the benchmark.

### Label definitions

| Label | Definition |
|---|---|
| `supported` | All atomic propositions in the claim are supported by the context. |
| `partially_supported` | A multi-atom claim has at least one supported atom and at least one unsupported or contradicted atom. |
| `contradicted` | No atom is supported; at least one atom explicitly conflicts with the context. |
| `unverifiable` | All atoms are absent from or underdetermined by the context; no explicit contradiction. |

For decision rules, boundary examples, and guidance on commonly confused pairs, see the [Label Guide](docs/LABEL_GUIDE.md).

### Record format

The primary JSONL files contain the core fields below. `data/example_metadata.csv` describes the archived experiment version. The preview evaluation files carry their review metadata directly, and Dev600 cross-version identifiers are listed in `data/manifests/dev600_legacy_to_preview_id_map.csv`.

```json
{
  "example_id": "fin_1200_supported",
  "context_id": "fin_1200",
  "domain": "finance",
  "context": "...",
  "question": "...",
  "claim": "...",
  "gold_label": "supported"
}
```

The field name `gold_label` is retained for pipeline compatibility. In the two provisional evaluation files, it records the completed first blind-human pass and `annotation_status=single_annotator_provisional`. Training labels remain construction-time candidate labels and are documented separately.

### Loading the dataset

No external dataset library is required:

```python
import json
from pathlib import Path


def read_jsonl(path: str):
    with Path(path).open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


train = read_jsonl("data/primary/train.jsonl")
print(len(train))  # 4800

first_context_id = train[0]["context_id"]
context_group = [row for row in train if row["context_id"] == first_context_id]
print([row["gold_label"] for row in context_group])
# ['supported', 'partially_supported', 'contradicted', 'unverifiable']
```

## How the dataset was built

The current release was prepared as a structured research dataset rather than collected as a naturally occurring four-label corpus.

1. **Context preparation:** Publicly available Turkish domain materials (medical, financial, legal) were collected, then rewritten, simplified, and controllably adapted into self-contained context groups. Materials are substantially transformed and not verbatim reproductions. Item-level source URLs were not preserved for train and general-development splits (see [Provenance](#annotation-and-provenance-status)); the stress split includes source URLs.
2. **Claim construction:** Each context group was paired with four claims designed to represent the four factuality relations while keeping the underlying passage fixed.
3. **LLM-assisted drafting:** Candidate questions and claims were produced with language-model assistance. The language model was used as a construction aid, not as an independent gold annotator.
4. **Automated validation:** Scripts checked JSONL structure, label and domain balance, context-group completeness, identifier uniqueness, split overlap, and deterministic regeneration of derived views.
5. **Selection and balancing:** The released primary splits were selected to maintain exact class balance and equal domain coverage. Automatic selection does not replace human semantic verification.
6. **Candidate-label refinement and blind review:** Dev600 completed the LLM-assisted human candidate-label quality-control pass and the first independent blind-human pass (600/600). DEV960 also completed its first independent blind-human pass (960/960). The second Dev600 pass is 80/600 leftover; the second DEV960 pass was not started. That second pass is a known limitation of this frozen release, not remaining work. Training labels remain construction-time candidates. A predeclared 600-example prefix of the full train blind pack (150 groups, seed 42, one annotator) is frozen as a silver-train noise estimate (45/600 mismatch vs construction; not IAA, not gold). Full Gate 1 4,800 and the stratified two-person `train_audit_600` pack are cancelled / out of scope.

The construction scripts, manifests, checksums, and audit outputs are included so that later corrections can be tracked without silently replacing the original release.

## Annotation and provenance status

TR-FactBench v1.0.0 includes one completed independent blind annotation pass for both development sets, plus a frozen dual-annotator gold set. Training labels are still construction-time (silver):

- DEV960: 960/960 examples reviewed (single-annotator preview)
- Dev600: 600/600 examples reviewed (single-annotator preview)
- Gold-480: 480/480 Annotator A and 480/480 Annotator B; 48 disagreements adjudicated; frozen
- Train prefix-150: 600/600 frozen (one annotator vs construction; 45 mismatches). Not gold, not IAA, not `train_audit_600`. Summary: [`results/annotation/TRAIN_4800_PREFIX150_FREEZE.md`](results/annotation/TRAIN_4800_PREFIX150_FREEZE.md)

The human-reviewed evaluation files are available at:

- `data/evaluation/preview_v0.1/dev_general.jsonl`
- `data/evaluation/preview_v0.1/dev_stress.jsonl`
- `data/evaluation/gold_v1.0/`

## Benchmark protocol and current results

The single canonical result source is `results/csv/metrics_long_canonical.csv`. It is rebuilt from run-level `predictions_*.jsonl` files by `scripts/13_collect_results.py`.

Current repository state:

- 144 run directories and 144 validated runs, including the three-run ModernBERT series, H1 and historical G1 sentinels, and the five-run H2 comparison series
- 432 canonical `(run_id, eval_set)` rows
- 126 successful runs
- 17 historical class-collapse runs and 1 severely skewed run; all five seed-fixed H2/dropout=0.00 runs completed successfully
- **Reproducibility sentinel PASS:** `H1_SENTINEL_DROP10_S45_RERUN` — DEV960 Δ=+0.0013, DEV600 Δ=−0.0094 (within the predeclared 0.010 threshold)
- 24 domain-analysis runs evaluated on eight sets; the remaining 120 runs evaluated on the two main development sets

### Model-family screening

Three-seed screening results from the clean `F1_*` series:

| Model | Method | Trainable parameters | Trainable % | DEV960 Macro F1 | DEV600 Macro F1 | Seeds |
|---|---|---:|---:|---:|---:|---|
| **ELECTRA-TR** | LoRA r=16, q/k/v/dense/out_proj | 3,247,876 | 2.85% | **0.9058** | **0.8782** | 42/43/44 |
| ModernBERT-TR | LoRA r=16, all-linear | 3,406,852 | 2.23% | 0.8806 | 0.7911 | 42/43/44 |
| ConvBERT-TR | LoRA r=16, q/k/v/dense/out_proj | 3,026,692 | 2.74% | 0.8735 | 0.7995 | 42/43/44 |
| BERT-32k | Full fine-tuning | 110,620,420 | 100.00% | 0.8444 | 0.7598 | 43/44/45 |
| BERT-32k | LoRA r=32, q/k/v/dense | 5,360,644 | 4.62% | 0.8359 | 0.7255 | 42/43/44 |
| BERT-128k | LoRA r=16, q/k/v/dense | 2,681,860 | 1.43% | 0.8097 | 0.7187 | 42/43/44 |
| mBERT | LoRA r=16, q/k/v/dense | 2,681,860 | 1.49% | 0.7759 | 0.6739 | 42/43/44 |

BERT-32k full fine-tuning uses seeds 43/44/45, so this remains a model-selection screening table rather than a fully paired statistical comparison. The registered ModernBERT-TR series uses `all-linear` LoRA with dropout=0.10. Separate dropout=0.05 pilot attempts were reported to collapse but are not archived as canonical runs; no causal claim is made from those pilots.

Seven additional backbone families were tested at single-seed and did not advance: DistilBERT-TR (success but weak, DEV960=0.5497), RoBERTa-TR, XLM-RoBERTa, mDeBERTa-v3, TabiBERT, Turkish-Large-BERT, and BERT-128k uncased (B2 variant). Full observed outcomes under the tested configurations are listed in [`reports/MODEL_INVENTORY.md`](reports/MODEL_INVENTORY.md); the inventory avoids assigning untested root causes to failed runs.

![Model comparison](results/figures/en/fig_01_model_comparison_bar.png)

### ELECTRA rank screening

Single-seed screening (`seed=42`, `alpha=2r`, all-linear):

| Rank | Trainable parameters | DEV960 | DEV600 |
|---:|---:|---:|---:|
| 4 | 1,257,220 | 0.8825 | 0.8530 |
| 8 | 1,920,772 | 0.9031 | 0.8307 |
| **16** | **3,247,876** | **0.9086** | **0.8545** |
| 32 | 5,902,084 | 0.8866 | 0.8525 |

This screening identifies r=16 as the current candidate. It is not a substitute for multi-seed validation.

### Adaptation-strategy screening (ELECTRA-TR)

Three adaptation strategies were evaluated for ELECTRA-TR. Partial encoder freezing
(Freeze-50) freezes the embedding layer and the lower six encoder layers (of twelve),
leaving the upper six layers and the classifier trainable.

| Strategy | Trainable params | Seeds | DEV960 F1 | DEV600 F1 |
|---|---:|---:|---:|---:|
| **LoRA r=16 all-linear** | **3,247,876** | **5** | **0.8930 ± 0.0071** | **0.8587 ± 0.0155** |
| Freeze-50 (lower 6 layers frozen) | 43,237,059 | 5 | 0.8734 ± 0.0067 | 0.8165 ± 0.0140 |
| Full fine-tuning | 110,620,420 | 3 | ~0.849 | ~0.793 |

Freeze-50 and full fine-tuning results come from an earlier experimental stage with slightly different hyperparameters and should be read as exploratory, not as a final controlled comparison. Complete freeze-ratio, alpha, and target-module ablation data are in [`reports/MODEL_INVENTORY.md`](reports/MODEL_INVENTORY.md).

### Final seed-fixed dropout comparison

H1 and H2 use the same current training pipeline, the same seeds (42–46), and explicit Trainer `seed`/`data_seed` values. The intended configuration difference is LoRA dropout.

| Series | Dropout | Seeds | DEV960 mean ± SD | DEV600 mean ± SD | Two-set mean | Decision |
|---|---:|---:|---:|---:|---:|---|
| **H1** | **0.10** | **42–46** | 0.8930 ± 0.0071 | **0.8587 ± 0.0155** | **0.8759** | **Selected** |
| H2 | 0.00 | 42–46 | **0.9041 ± 0.0081** | 0.8433 ± 0.0280 | 0.8737 | Not selected |

H2/dropout=0.00 is stronger on the general development set. H1/dropout=0.10 is stronger and more stable on the stress set and has a slightly higher two-set mean. The selection therefore remains H1/dropout=0.10. This decision is based on five-seed configuration-level behavior, not the strongest individual run. `H2_DROP0_S45` is a strong single checkpoint (0.9058/0.8803), but it does not replace that predeclared selection criterion.

![Final dropout comparison](results/figures/en/fig_08_final_dropout_comparison.png)

![Final seed stability](results/figures/en/fig_09_final_seed_stability.png)

The earlier G1 pipeline recorded a seed-46 class collapse for dropout=0.00. That failure was real in the archived G1 run, but it did **not** recur in any of the five seed-fixed H2 repetitions. G1 is retained as historical evidence rather than used to disqualify dropout=0.00. Its all-seed dropout=0.00 mean was 0.7443 ± 0.3603 on DEV960 and 0.7133 ± 0.3434 on DEV600 because the failed seed is included. The historical dropout=0.05 result remains a three-seed screening result only.

The selected checkpoint confusion matrices are generated from `H1_DROP10_S45`, not from the earlier F1 screening series.

![Selected checkpoint confusion matrix — DEV600](results/figures/en/fig_06_confusion_matrix_selected_dev600.png)

### Context-dependence ablation (inference-only)

To test whether the classifier depends on the supplied evidence rather than only on claim-level cues, the same trained ELECTRA checkpoint was evaluated on the human-reviewed preview sets under three inference conditions. No retraining was performed between conditions.

| Input condition | DEV960-GEN Macro-F1 | DEV600-STR Macro-F1 |
|---|---:|---:|
| **Full input**: original context + question + claim | **0.8994** | **0.8686** |
| No context: question + claim (empty context; original question + claim retained) | 0.4043 | 0.3858 |
| Shuffled context: different context; original question + claim retained | 0.3740 | 0.3508 |

Removing the context entirely (while retaining the original question and claim) lowers Macro-F1 by 0.4951 on DEV960-GEN and 0.4828 on DEV600-STR. Replacing it with an unrelated shuffled context produces an even larger reduction: 0.5254 and 0.5177 points, respectively. The result indicates that context-free question–claim cues are insufficient to explain the full-input performance; the model relies on the supplied evidence rather than claim-level shortcuts.

The shuffled condition uses a fixed seed of 0 and permutes contexts across each complete evaluation set while preventing self-matches; it is not restricted to same-domain contexts. Machine-readable and publication-ready versions are available in [`table_J_context_dependence_ablation.csv`](results/tables/table_J_context_dependence_ablation.csv) and [`table_J_context_dependence_ablation.md`](results/tables/table_J_context_dependence_ablation.md). These diagnostic rows are kept separate from the 144-run canonical training archive because they are inference-time transformations of one fixed checkpoint.

### Domain analysis and exploratory ablations

Cross-domain transfer, leave-one-domain-out, data-composition, target-module, and historical stability results are documented in [`reports/BENCHMARK_RESULTS.md`](reports/BENCHMARK_RESULTS.md). Exploratory target-module results are kept out of the main README because the available runs are not yet a parameter-matched, multi-seed isolation of FFN effects.

![Cross-domain evaluation](results/figures/en/fig_07_cross_domain_heatmap.png)

## Repository layout

```text
tr-factbench/
├── data/
│   ├── primary/              # Published train split
│   ├── evaluation/
│   │   ├── preview_v0.1/     # Reviewed DEV960 and Dev600
│   │   └── gold_v1.0/        # Frozen dual-annotator gold-480
│   ├── derived/              # Deterministically generated experiment views
│   ├── example_metadata.csv
│   ├── sources_manifest.csv
│   └── checksums.sha256
├── runs/completed/           # Run-level configs, predictions, and metrics
├── results/
│   ├── csv/                  # Canonical run and metric tables
│   ├── tables/
│   ├── statistics/
│   ├── figures/
│   └── annotation/
├── reports/BENCHMARK_RESULTS.md
├── scripts/                  # Data, training, evaluation, and release scripts
├── src/                      # Training implementation
├── DATA_CARD.md
└── MODEL_CARD.md
```

## Quick start and reproducibility

```bash
git clone https://github.com/EngindalgaMaku/tr-factbench.git
cd tr-factbench
pip install -r requirements.txt

python scripts/00_preflight.py
python scripts/04_build_derived_splits.py
python scripts/14_validate_runs.py
python scripts/13_collect_results.py
python scripts/15_generate_tables.py
python scripts/16_generate_statistics.py
python scripts/18_generate_figures.py
python scripts/37_final_dropout_report.py
python scripts/35_generate_lock_yaml.py
python scripts/99_validate_release.py
```

Start a new ELECTRA run:

```bash
python scripts/10_run_experiment.py \
  --run_id MY_ELECTRA_TEST \
  --model_name dbmdz/electra-base-turkish-cased-discriminator \
  --method lora \
  --lora_r 16 \
  --lora_alpha 32 \
  --lora_target_modules all-linear \
  --lora_dropout 0.10 \
  --learning_rate 2e-4 \
  --seed 42
```

Model checkpoints are excluded from Git. Run-level predictions and metrics remain in the repository so that reported scores can be recomputed.

## Selected model

The selected TR-FactBench classifier is built on the Turkish ELECTRA discriminator
[`dbmdz/electra-base-turkish-cased-discriminator`](https://huggingface.co/dbmdz/electra-base-turkish-cased-discriminator).

| Component | Selected configuration |
|---|---|
| Base encoder | `dbmdz/electra-base-turkish-cased-discriminator` |
| Task | Four-class source-grounded factuality classification |
| Labels | `supported`, `partially_supported`, `contradicted`, `unverifiable` |
| Adaptation method | LoRA |
| LoRA target modules | All linear layers (`all-linear`) |
| LoRA rank / alpha | 16 / 32 |
| LoRA dropout | 0.10 |
| Maximum sequence length | 512 tokens |
| Learning rate | 2 × 10⁻⁴ |
| Batch size | 8 |
| Training epochs | 5 |
| Weight decay | 0.01 |
| Warmup ratio | 0.06 |
| Selected checkpoint | `H1_DROP10_S45` |
| Checkpoint seed | 45 |

The table below shows five-seed aggregate performance alongside the published checkpoint result.
The five-seed figure is the main scientific result; `H1_DROP10_S45` (seed 45) is the representative
checkpoint planned for release.

| Evaluation set | Five-seed Macro-F1 (mean ± std) | Selected checkpoint (S45) |
|---|---:|---:|
| DEV960-GEN | 0.8930 ± 0.0071 | **0.9014** |
| DEV600-STR | 0.8587 ± 0.0155 | **0.8675** |

All values above are scored on the original experimental evaluation files (legacy). To assess robustness to the 5 label revisions and 1 claim correction, the **same configuration and seed** (H1_DROP10_S45) were retrained and evaluated on the human-reviewed preview files (`data/evaluation/preview_v0.1/`). Note: this is a retraining run, not inference from the same checkpoint; consequently, the performance difference reflects both the label changes and natural variation from a new training run.

| Evaluation set | Legacy Macro-F1 | Preview Macro-F1 | Δ |
|---|---:|---:|---:|
| DEV960-GEN | 0.9014 | **0.8965** | −0.0049 |
| DEV600-STR | 0.8675 | **0.8522** | −0.0153 |

The retraining run is archived under `runs/preview_evaluations/H1_DROP10_S45_PREVIEW`. The small performance difference is consistent with the limited annotation changes; causal attribution to those changes alone is not warranted since the checkpoint also differs.

Dropout 0.00 achieved higher average performance on DEV960-GEN, while dropout 0.10 produced
stronger and more stable results on DEV600-STR. The latter was therefore retained as the
selected release configuration.

The screening stage additionally covered ModernBERT-TR, ConvBERT-TR, BERT-32k, BERT-128k, mBERT, and full
fine-tuning baselines; complete run-level results are provided in [`reports/BENCHMARK_RESULTS.md`](reports/BENCHMARK_RESULTS.md).

See [`MODEL_CARD.md`](MODEL_CARD.md) for model-level documentation and
[`final_config.lock.yaml`](final_config.lock.yaml) for the frozen configuration and reproducibility metadata.

## LLM baselines

Four general-purpose LLMs were evaluated in two prompting conditions: instruction-only
zero-shot and fixed 8-shot. Each request contains exactly one context-claim pair. Gold
labels, candidate labels, example IDs, and context IDs are not exposed to the model.
Strict Macro-F1 counts missing or invalid outputs as errors.

### DEV960-GEN

| Model | Prompt | Macro-F1 | Accuracy | Coverage | Invalid/missing |
|---|---|---:|---:|---:|---:|
| Gemma 4 26B A4B IT | 8-shot | 0.9699 | 0.9698 | 1.0000 | 0 |
| Llama 3.3 70B Instruct | 8-shot | 0.9678 | 0.9677 | 1.0000 | 0 |
| GPT-4.1 mini | 8-shot | 0.9443 | 0.9437 | 1.0000 | 0 |
| Gemma 4 26B A4B IT | Zero-shot | 0.9433 | 0.9427 | 1.0000 | 0 |
| Qwen2.5 72B Instruct | 8-shot | 0.9310 | 0.9302 | 1.0000 | 0 |
| Qwen2.5 72B Instruct | Zero-shot | 0.8738 | 0.8750 | 1.0000 | 0 |
| GPT-4.1 mini | Zero-shot | 0.8106 | 0.8146 | 1.0000 | 0 |
| Llama 3.3 70B Instruct | Zero-shot | 0.8067 | 0.8052 | 1.0000 | 0 |

Selected ELECTRA checkpoint (`H1_DROP10_S45`): **0.9014 Macro-F1**.

### DEV600-STR

| Model | Prompt | Macro-F1 | Accuracy | Coverage | Invalid/missing |
|---|---|---:|---:|---:|---:|
| Gemma 4 26B A4B IT | Zero-shot | 0.9599 | 0.9600 | 1.0000 | 0 |
| Gemma 4 26B A4B IT | 8-shot | 0.9168 | 0.9183 | 1.0000 | 0 |
| GPT-4.1 mini | 8-shot | 0.8885 | 0.8883 | 1.0000 | 0 |
| Llama 3.3 70B Instruct | 8-shot | 0.8481 | 0.8567 | 1.0000 | 0 |
| Qwen2.5 72B Instruct | 8-shot | 0.7812 | 0.8017 | 0.9983 | 1 |
| Qwen2.5 72B Instruct | Zero-shot | 0.7800 | 0.7933 | 0.9983 | 1 |
| GPT-4.1 mini | Zero-shot | 0.6581 | 0.6850 | 1.0000 | 0 |
| Llama 3.3 70B Instruct | Zero-shot | 0.5953 | 0.6300 | 1.0000 | 0 |

Selected ELECTRA checkpoint (`H1_DROP10_S45`): **0.8675 Macro-F1**.

### Interpretation

- Few-shot prompting strongly improves GPT-4.1 mini and Llama 3.3 70B on both sets.
- Qwen2.5 72B improves on DEV960 but changes little on DEV600; one output is invalid or
  missing in each DEV600 prompting condition.
- Gemma is strongest overall in these runs. On DEV600 its zero-shot score exceeds its
  8-shot score, so demonstrations are not uniformly beneficial.
- The selected local ELECTRA checkpoint remains competitive with several API baselines,
  especially on DEV600, while avoiding per-example API inference.

### Protocol notes

- The exact requested and resolved model IDs are preserved in each run manifest and in
  `results/llm_baselines/experiment_matrix.csv`.
- DEV600 Gemma runs requested the OpenRouter `:free` route, whereas DEV960 requested the
  standard model route. These are reported transparently rather than treated as an
  identical provider-routing condition.
- All few-shot runs used the same fixed demonstration file with SHA-256
  `2b30bc4360ea5922d3b969a1fcc65528cf10df481afecdd7ace968142d78e8ba`.
- Archived scores were produced on the original pre-review evaluation files. The single-annotator preview changes 2/960 DEV960 labels and 3/600 Dev600 labels, with one additional Dev600 claim correction. The canonical 144-run encoder archive and the API-based LLM experiments were not repeated. A separate single-seed retraining of the selected configuration on the reviewed preview files is archived under `runs/preview_evaluations/` (see the preview results table above).

Machine-readable results are available in `results/tables/table_I_llm_baselines.csv` and
`results/llm_baselines/leaderboard.csv`.

![LLM baselines — DEV960](results/figures/en/fig_10_llm_baselines_dev960.png)

![LLM baselines — DEV600](results/figures/en/fig_10_llm_baselines_dev600.png)

## Model release

The selected LoRA adapter is publicly available on Hugging Face:

**[🤗 angeldust007/tr-factbench-electra-lora](https://huggingface.co/angeldust007/tr-factbench-electra-lora)**

**Selected checkpoint configuration:** `H1_DROP10_S45` (ELECTRA-TR, LoRA r=16 all-linear, dropout=0.10, seed=45). DEV960=0.9014, DEV600-STR=0.8675. Reproducibility sentinel `H1_SENTINEL_DROP10_S45_RERUN` PASS (Δ < 0.010). Hub load and inference verified — see `hf_release/_test_hub_load.py`. This resource is frozen as-is; a second development-set pass is not required to close it.

```python
from peft import PeftModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer

BASE  = "dbmdz/electra-base-turkish-cased-discriminator"
REPO  = "angeldust007/tr-factbench-electra-lora"
ID2LABEL = {0: "supported", 1: "partially_supported", 2: "contradicted", 3: "unverifiable"}

tokenizer  = AutoTokenizer.from_pretrained(BASE, revision="44ba696463e4d853078f3094cec76ba4e924cfd1")
base_model = AutoModelForSequenceClassification.from_pretrained(BASE, num_labels=4, ignore_mismatched_sizes=True)
model      = PeftModel.from_pretrained(base_model, REPO).eval()
```

See [`hf_release/inference_example.py`](hf_release/inference_example.py) for a complete loading and verification script.

## Release roadmap

This resource is frozen as-is. Training uses construction-time labels plus the 600-example prefix-150 silver audit (12.5% of train). A second blind-human pass on DEV960/Dev600 is **not** required to close the resource.

Completed:

- ~~aligned multi-seed model comparison~~ ✓
- ~~final dropout comparison~~ ✓ (H1/dropout=0.10 vs H2/dropout=0.00, five seeds each; H1 selected)
- ~~reproducibility rerun of the selected configuration~~ ✓ (sentinel PASS)
- ~~clean-environment adapter loading/inference verification~~ ✓ (Hub PASS)
- ~~Hugging Face publication of the selected LoRA adapter~~ ✓ ([angeldust007/tr-factbench-electra-lora](https://huggingface.co/angeldust007/tr-factbench-electra-lora))
- ~~frozen 480-example dual-annotator gold set~~ ✓ (`data/evaluation/gold_v1.0/`)
- ~~train prefix-150 silver audit~~ ✓ (600/600; full Gate 1 4,800 and `train_audit_600` cancelled)

## Ecosystem & Modular Extensions

* **K1 Direct Verifier:** Sequence-pair ELECTRA-TR + LoRA verifier benchmarked in this repository and accepted for IEEE ISMSIT 2026.
* **K2 Modular Pipeline:** Fine-grained atomic claim decomposition (Gemma-4 QLoRA) and NLI aggregation framework is available in the companion repository: [tr-factbench-k2-nli](https://github.com/EngindalgaMaku/tr-factbench-k2-nli).

## Version history

| Version | Change |
|---|---|
| v1.0.0 | Citable release: four frozen splits and the Gold-480 held-out set. In the held-out set, identifying names of real institutions, companies, and people were replaced with group-local aliases by design. The training and development splits were not masked. |
| v1.1.0 | Third-annotator package and sensitivity analysis for the 48 disputed held-out examples. Data files unchanged. |
| v1.2.0 | A review of the training split found names of private companies, brands, and private persons, some of them in contradicted or unverifiable claims. The masking policy of the held-out set was extended to these names in 47 training context groups (188 instances). Labels, identifiers, and all other text are unchanged; the development and held-out sets are identical to v1.1.0. Public authorities, courts, laws, public systems, and places are kept because the passages cannot be read without them. Earlier versions remain in the repository history and on Zenodo; please use v1.2.0 or later. Details and a control retraining are in [`CHANGELOG.md`](CHANGELOG.md). |
| v1.2.1 | Adds the held-out atom relations and the analysis scripts used in the journal article. Data files are unchanged from v1.2.0. |
| v1.2.2 | Adds a shuffled evaluation view of Gold-480 without IDs or labels, with a scoring script, because row order and IDs of the frozen file reveal the label. Adds the predictions of the post-review encoder runs and pins the training file that each retraining script expects. Data files are unchanged from v1.2.0. |
| v1.2.3 | Adds the script and output of the post hoc atom-consistency analysis, which derives a label from each prompted model's own atom relations and compares it with the reported label. Data files are unchanged from v1.2.0. |

## Licensing and citation

- Code: MIT (`LICENSE`)
- Project-created claims, questions, labels, and metadata: CC BY 4.0 (`data/DATA_LICENSE.md`)
- Context passages: source-dependent rights (`data/NOTICE.md`, `data/sources_manifest.csv`)

### Disclaimer

TR-FactBench is a research dataset for evaluating factuality-verification systems. Please read the following before using it.

- **Claims are constructed test items, not statements of fact.** Questions and claims were drafted with language-model assistance and then edited by the author. By design, `contradicted` and `unverifiable` claims are false or unsupported with respect to their context, and `partially_supported` claims contain such parts. No claim in the dataset, whatever its label, should be read as a statement of fact about a real institution, company, or person, or as an opinion of the authors.
- **Contexts may contain errors and may be outdated.** Training and general-development contexts are rewritten adaptations of public sources and may differ from the original wording or meaning. Source documents may have changed since retrieval. Labels describe only the relation between a claim and the context given with it; they say nothing about whether the original source or the claim is true in the real world.
- **Masking may be incomplete.** Names of real institutions, companies, and persons were replaced with aliases in the held-out set, and names of private companies, brands, and private persons in 47 training context groups (v1.2.0). Public authorities, laws, and places were kept. Despite these checks, some names may have been missed. If you find one, please report it under the content removal policy below and it will be masked or removed in the next release.
- **Not professional advice.** The data must not be used as a source of legal, medical, or financial information or advice.
- **No warranty.** The dataset is provided "as is", without warranty of any kind, including accuracy, completeness, or fitness for a particular purpose. To the extent permitted by applicable law, the authors accept no liability for any use of the data or for decisions based on it.

### Content removal (takedown) policy

TR-FactBench redistributes context passages taken or adapted from publicly accessible Turkish sources. If you hold rights in a source text, or represent an organization or person named in the data, and object to its redistribution here, please open an issue at https://github.com/EngindalgaMaku/tr-factbench/issues or e-mail the maintainer (mackaengin@gmail.com), identifying the affected `context_id`, example identifier, or source. We will acknowledge the request, remove the affected passages together with their claims from the next release, and record the removal in the changelog. Where possible, we will also ask the archive to restrict access to earlier versions.

Citation metadata is provided in [`CITATION.cff`](CITATION.cff).

If you use TR-FactBench or its modular extensions in your research, please cite our foundational paper:

```bibtex
@inproceedings{dalga2026source,
  title={Source-Grounded Factuality Verification in Turkish: A Multi-Domain Experimental Study},
  author={Dalga, Engin and Ball{\i}, Serkan},
  booktitle={2026 10th International Symposium on Multidisciplinary Studies and Innovative Technologies (ISMSIT)},
  year={2026},
  pages={1--6},
  publisher={IEEE}
}
```

