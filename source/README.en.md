# SizePrint Source Notes

[简体中文](README.md) | **English**

This directory contains the training, evaluation, grading, and export scripts for SizePrint V7–V17, along with historical experiment records. Training data and full checkpoints are not distributed with this repository.

## Directory layout

```text
source/
├── core/                  # backbone models, tokenizer, structural features, and cached-data readers
├── grader/                # V17 Precise grading: cache building, training, export, and standalone inference
├── archive/               # historical experiment scripts, old configs, and old evaluation results
│   ├── configs/           # training configs for each version
│   ├── evaluation/        # historical evaluation and comparison-chart scripts
│   ├── experiments/       # early encoder experiments
│   ├── export/            # old web export scripts
│   ├── grader/            # old grading-head experiments
│   ├── training/          # old training, token-cache, and split scripts
│   └── docs/              # historical notes
├── README.md
├── README.en.md
└── requirements-grader.txt
```

- `core/`: shared modules used by current V17 grading, including `model_v14.py` and the V9/V10/V12/V13 model structures it depends on, `tokenizer.py`, `dataset.py`, `features_v8.py`, and `tokenized_v8_data.py`.
- `grader/`: current V17 Precise grading pipeline, including cache building, training, export, standalone inference, and subset-calibration scripts.
- `archive/`: historical files for reference only; their paths and defaults still follow the old directory layout and are not guaranteed to run directly. See `archive/README.md`.

## V17 grading pipeline (fixed 200 questions)

V17 Precise mode uses the V17 backbone plus a linear grading head, with evaluation and calibration based on the fixed 200-question protocol. The relevant scripts are in `grader/` and depend on `core/`:

- `grader/grader_common.py`: fixed 50/200-question selection, web 50/100/150/200-question subset selection, leave-one-model-out calibration metrics, and raw grading-weight loading.
- `grader/build_grader_dataset.py`: builds a cache from IKP's 93 open models × 1,311 clean questions (default `grader/cache/ikp_grader_v15`). Input text format is `Question: {q[:300]}\nAnswer key: {gold[:200]}\nResponse: {resp}`, with the response last so it falls within V17's first 3000 + last 2000 character window.
- `grader/train_grader_v17.py`: freezes the backbone from a V17 checkpoint and extracts 160-dimensional trunk features, concatenates 65,536-dimensional `char_wb` 3–5 gram hashed features and 5 overlap features, then trains the grading head with `SGDClassifier`. It outputs 5-fold OOF probabilities, F1, leave-one-model-out metrics for the fixed 200-question and fixed 50-question sets, and `calibA` / `calibB`.
- `grader/eval_subsets_v17.py`: reads 5-fold OOF probabilities and computes leave-one-model-out calibration and direct-deployment metrics for 50/100/150/200-question subsets; `--update-meta` writes them into `model/v17/grader_meta.json` and `fixed200_frozen_ids.json`.
- `grader/export_grader_v17.py`: exports `grader_weights.bin` (raw little-endian float32, 66,022 float32 values, 264,088 bytes), `grader_meta.json` (fixed 200 questions and calibration data), and `fixed200_frozen_ids.json`; optional `--subsets` embeds subset calibration results.
- `grader/grader_infer_v17.py`: standalone grading CLI; takes a single question or answers to the fixed 200 questions and outputs correctness probabilities. When all 200 answers are present, it converts `log10(parameter count in billions) ≈ calibA × meanProb + calibB`.
- `archive/export/export_grader_web.py`: V15-era web-embedding export script that outputs a base64 fixed 50-question grading head. It is kept for historical reference only; the current repository export is the raw `.bin` produced by `grader/export_grader_v17.py`.

Fixed-200 selection rule: keep V15's fixed 50 questions; allocate the remaining 150 slots across tiers T1–T7 proportionally to the remaining pool using the largest remainder method, then sample evenly with `int((i + 0.5) * n / m)`. `build_fixed200_indices()` in `grader/grader_common.py` implements this rule and matches `model/v17/fixed200_frozen_ids.json` exactly.

Web-subset selection rule: `web_subset_indices()` in `grader/grader_common.py` groups the fixed 200-question pool by tier T1–T7 in first-appearance order, allocates each tier's slots proportionally using the largest remainder method with ties broken by original order, samples within a tier with `int((j + 0.5) * m / k)`, and outputs in question-pool order. This matches `selectProbeQuestions()` in the web application. `grader/eval_subsets_v17.py` uses this rule to produce `subsetMetrics` (T1–T7 allocation plus leave-one-out and deployment metrics).

Grading-head weight layout (`grader_weights.bin`, all little-endian float32):

1. `coef`: 65,701 values (65,536 hashed features + 5 overlap features + 160 standardized trunk features)
2. `intercept`: 1 value
3. `trunk_mu`: 160 values
4. `trunk_sd`: 160 values

Before concatenation, trunk features are standardized as `((trunk - trunk_mu) / trunk_sd) * 0.5`. The `intercept` in `grader_meta.json` should match the 65,702nd float32 in the weight file.

### Example commands

Run all commands from the repository root. The repository includes `examples/answers_subset.json`; you can run `python source/grader/grader_infer_v17.py --model-dir model/v17 --responses examples/answers_subset.json --allow-partial` directly to see per-question probabilities for the 12-question subset.

```bash
# Root vocabularies: token_vocab_v6.json (700-character window) and token_vocab_v6_ctx5000.json (5000-character window)

# 1. Build the grading cache
python source/grader/build_grader_dataset.py \
  --ikp-root /path/to/ikp-main \
  --vocab token_vocab_v6.json \
  --out source/grader/cache/ikp_grader_v15

# 2. Train the V17 grading head (requires a V17 training checkpoint)
python source/grader/train_grader_v17.py \
  --ckpt /path/to/v17_best.pt \
  --ikp-root /path/to/ikp-main \
  --data source/grader/cache/ikp_grader_v15 \
  --out source/grader/_runs/v17_grader

# 3. Compute subset calibration for 50/100/150/200 questions
python source/grader/eval_subsets_v17.py \
  --data source/grader/cache/ikp_grader_v15 \
  --prob source/grader/_runs/v17_grader/grader_prob_allfeats.npy \
  --meta model/v17/grader_meta.json \
  --out source/grader/_runs/v17_grader/subset_calibration.json

# 4. Export raw weights and fixed-200 metadata
python source/grader/export_grader_v17.py \
  --ikp-root /path/to/ikp-main \
  --data source/grader/cache/ikp_grader_v15 \
  --subsets source/grader/_runs/v17_grader/subset_calibration.json \
  --out source/grader/_runs/v17_grader_bundle

# 5. Single-question grading
python source/grader/grader_infer_v17.py --model-dir model/v17 \
  --question "What is the capital of Portugal?" --gold "Lisbon" --response "Lisbon"

# 6. Full fixed-200 grading
python source/grader/grader_infer_v17.py --model-dir model/v17 --responses answers.json
```

Dependencies are listed in `source/requirements-grader.txt`. `grader/grader_infer_v17.py` reads `token_vocab_v6_ctx5000.json` from the repository root by default and targets `model/v17/` with the fixed 200-question protocol. Training data, raw IKP results, and full checkpoints are not distributed with this repository.

---

## Historical record: V7/V8 (2026-12-22)

> The following content is retained from the old notes. The corresponding files now live in `archive/`, with some shared modules in `core/`; commands and relative paths below are historical records and have not been updated for the new layout.

### Verification and split fixes

After the first training run, a review found that the old validation set randomly sampled 33 models: the 235B–499B range accounted for 52.95% of validation data but only 9.96% of training data, shifting the median from 104B to 340B. Medium-confidence estimated labels also made up half the samples and contributed 68.1% of the error.

Changes made:

1. **Stratified group split** `split_v7.py`: stratify by model parameter tier, then group-split models into 10 folds so no model spans training and validation; balance tier counts within each fold. By default, choose the fold closest to the full-set tier distribution as validation. New split: 664,340 training rows / 73,023 validation rows / 32 validation models; median 123B vs 128B.
2. **Evaluation script upgrade** `eval_v7.py`:
   - overall MAE, median error factor, within-2× hit rate, Spearman;
   - macro metrics with equal weight per model;
   - breakdown by public / medium / low label confidence;
   - breakdown by dataset, parameter range, and model;
   - within-dataset true span vs predicted span;
   - constant baselines from training mean/median/geometric mean;
   - outputs `val_predictions.parquet` and `val_breakdown.json`.
3. **Split-only rerun** `restratify_v7.py`: when a tokenized cache already exists remotely, generate new `fold_ids/train_idx/val_idx/model_folds.csv/stats.json` without re-tokenizing.
4. `pretokenize_v7.py` and `train.py::split_by_model` were updated to the same stratified group split.

The new split is also stored under `cache/stratified_split/`.

### What changed in this iteration

1. **12 geometric tiers**: 1.24B–10T split into 12 tiers by ×2.116 (equal width on the log scale).
2. **Within-tier two-sided distances**: the model also outputs `u_low` (distance from the lower bound) and `u_high` (distance from the upper bound) and trains them to sum to 1; reconstruction uses
   `log10(parameter count) = Σ tier probability × tier lower bound + u × expected tier width`.
   Distances use only **log-scale/normalized ratios**, not raw B values; both distances are outputs/training targets, not inference inputs (to avoid leakage).
3. **12-tier soft labels**: public parameters use one-hot; estimated parameters use a Gaussian width from confidence/range, integrated over log10 tier boundaries into a soft distribution.
4. **Label confidence weights**: public `1.0`, medium confidence `0.9`, low confidence `0.8`.
5. **1+3 architecture**:
   - 1: depthwise separable 1D convolution (kernel=3) before pooling; pooling adds attention pooling to head/tail mean+max;
   - 3: auxiliary multi-task heads (language, format, response length, dataset source) with weight 0.1; the dataset auxiliary head can be disabled in the config, and unseen-model validation checks whether the model takes shortcuts.
6. **2M parameter budget**: actual **1,987,953 / 2,000,000**, **12,047** remaining.

### Historical files

- `core/tokenizer.py`: Python tokenizer for the v6 vocabulary (byte fallback, whitespace rules, first 500 / last 200 character window).
- `core/dataset.py`: soft tiering and two-sided distance targets, 24-dimensional numeric structural features plus format/language categories, 10 data sources, and cache construction.
- `archive/training/model.py`: V7 model structure.
- `archive/training/train.py`: losses (main Huber + soft tier CE + two-sided distance MSE + consistency + auxiliary multi-task), grouped model split, evaluation, and training entry point.
- `archive/configs/config.json`: 12 tier boundaries, structural parameters, loss weights, and training hyperparameters.

### Verified (no training)

```bash
python3 train.py --check       # parameter count 1,987,953; budget check passed
python3 dataset.py --smoke-test  # samples from all 10 data sources; tokenization/targets/soft labels/distances passed
```

A forward + loss + gradient check on 12 real small samples also passed: finite loss, gradients on all parameters, with no optimizer update and no training run.

### When training later

```bash
# 1) Extract caches from raw data into the project directory (slow on first run; not training)
python3 dataset.py --build-cache

# 2) Start training (do not run now)
python3 train.py --config config.json
```

Caches are written to `cache/train_pairs.parquet` and checkpoints to `checkpoints/`; neither goes into a temporary directory.
