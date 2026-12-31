# SizePrint Model

[简体中文](README.md) | **English**

<p align="center">
  <img src="assets/logo.png" width="96" alt="SizePrint logo">
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue.svg" alt="License"></a>
  <img src="https://img.shields.io/badge/models-V7%20%2F%20V15%20%2F%20V16%20%2F%20V17-orange.svg" alt="Models">
  <img src="https://img.shields.io/badge/weights-raw%20float32-green.svg" alt="Weights">
  <img src="https://img.shields.io/badge/framework-PyTorch-orange.svg" alt="PyTorch">
  <a href="https://github.com/why-is-this-username-already-taken/SizePrint-Model/actions/workflows/smoke.yml"><img src="https://github.com/why-is-this-username-already-taken/SizePrint-Model/actions/workflows/smoke.yml/badge.svg?branch=main" alt="Smoke test"></a>
</p>

> **AI assistance disclosure**: DeepSeek V4.1 Flash and Kimi K3.2 Flash were used to assist with model training and development for SizePrint.

SizePrint is a parameter-scale estimator that estimates the parameter scale behind a model from the text of its response. This repository contains the model weights and training and export source code; the web application is not included in this repository.

- Model scale: about 1.98M–2.00M parameters (V7 / V15 / V16 / V17 backbones); V17 with the grading head totals about 2.06M
- Inference modes: Fast (the regression head reads the response text directly) / Precise (calibrated by grading answers to a fixed question set)
- Weight format: raw, uncompressed little-endian float32 (`.bin`), with no compression or base64 encoding
- License: Apache License 2.0 (the SizePrint name and black/orange logo are not covered)

Online demos:

- Main demo: https://4kn3thj2nryk4.doubao.link/app/app_17me0v83h09
- Detailed disclaimer: https://4kn3thj2nryk4.doubao.link/app/app_17mm8ppqckh

## One-command local deploy

Model weights are already included in this repository, so `git clone` downloads them together with the code. Make sure Python 3.10 or newer is installed, then run from the repository root:

```bash
git clone https://github.com/why-is-this-username-already-taken/SizePrint-Model.git
cd SizePrint-Model
python3 deploy.py
```

On Windows, if `python3` is not available, use `py deploy.py` or `python deploy.py`.

`deploy.py` automatically:

1. Creates or reuses a `.venv` virtual environment;
2. Installs only `numpy` and CPU-only `torch` (Linux / Windows use the PyTorch CPU index by default; macOS uses the default index) — local inference no longer needs `pandas`, `scipy`, or `scikit-learn`, so installation is lighter and smaller;
3. Compiles and checks the Python files under `source/`;
4. Runs a 12-question smoke test using `examples/answers_subset.json` to verify that the weights and dependencies work;
5. Prints the virtual-environment activation command and grading examples.

After deployment, you can also activate the environment manually:

```bash
# Linux / macOS
source .venv/bin/activate

# Windows
.venv\Scripts\activate
```

> This repository contains the model weights, training/export source code, and the V17 grading CLI; the web application is not included.

## Minimum requirements

The following applies only to running V17 grading locally with the `deploy.py` dependency set. The full training pipeline has higher requirements.

| Item | Minimum | Recommended |
|---|---|---|
| OS | 64-bit Windows 10/11, macOS, or Linux | Common 64-bit systems |
| Python | 3.10 or newer | 3.10–3.12 |
| CPU | Ordinary dual-core CPU | 4 cores or more |
| RAM | 1 GB (starts, but tight) | 2 GB or more |
| Disk | At least 1.5 GB free | 2 GB or more |
| GPU | Not required | CPU inference is sufficient |

- The V17 weights are about 8 MB, and the model and code total only tens of MB; most disk usage comes from CPU-only PyTorch in `.venv`.
- The 12-question smoke test measured about 650 MB peak RAM and about 4.7 seconds (including startup and dependency loading).
- Internet access is only needed for the first `git clone` and for `python3 deploy.py` to install dependencies; after deployment it can run offline.

## Contents

- [One-command local deploy](#one-command-local-deploy)
- [Minimum requirements](#minimum-requirements)
- [Repository structure](#repository-structure)
- [Models](#models)
- [Mode diagrams](#mode-diagrams)
- [File formats for V15 and V16](#file-formats-for-v15-and-v16)
- [File formats for V17 Fast and Precise](#file-formats-for-v17-fast-and-precise)
- [Grader source and standalone usage](#grader-source-and-standalone-usage)
- [Evaluation](#evaluation)
- [Model architecture](#model-architecture)
- [Training data](#training-data)
- [Notes](#notes)
- [License and trademark](#license-and-trademark)

## Repository structure

```text
.github/
└── workflows/         # GitHub Actions smoke test
model/                 # weights, vocabularies, and metadata for V7 / V15 / V16 / V17
assets/                # README images and social preview
examples/              # runnable example responses for a V17 fixed-question subset
source/
├── core/              # backbone model, tokenizer, structural features, and cached-data readers
├── grader/            # V17 Precise grading: cache building, training, export, and standalone inference
├── archive/           # historical experiment scripts, old configs, and old evaluation results (reference only)
│   ├── configs/
│   ├── evaluation/
│   ├── experiments/
│   ├── export/
│   ├── grader/
│   ├── training/
│   └── docs/
├── README.md
├── README.en.md
└── requirements-grader.txt
token_vocab_v6.json           # 700-character-window training vocabulary
token_vocab_v6_ctx5000.json   # 5000-character-window training vocabulary
deploy.py                     # one-command local deployment script
```

V17 grading files are in `source/grader/` and depend on the backbone, tokenizer, and feature modules in `source/core/`. Files under `source/archive/` are historical and still use the old directory layout for paths and defaults; they are not guaranteed to run directly.

## Models

| Tier | Model | Required files | Notes |
|---|---|---|---|
| Flash | V7.2 | `model/v7/weights.bin`, `meta.json`, `vocab.json` | about 1.98M parameters |
| Pro V15 Fast | V15 backbone | `model/v15/weights.bin`, `meta.json`, `vocab.json` | about 1.99M parameters, 700-character window (first 500 + last 200), regression head |
| Pro V15 Precise | V15 backbone + grading head | `model/v15/weights.bin`, `meta.json`, `vocab.json`, `grader_weights.bin`, `grader_meta.json` | same V15 backbone, calibrated with a fixed 50-question grading head |
| Pro V16 Fast | V16 backbone (reuses V15 weights) | `model/v16/weights.bin`, `meta.json`, `vocab.json` | about 1.99M parameters, 5000-character window (first 3000 + last 2000), regression head |
| Pro V16 Precise | V16 backbone + grading head | `model/v16/weights.bin`, `meta.json`, `vocab.json`, `grader_weights.bin`, `grader_meta.json` | same V16 backbone, reuses the fixed 50-question grading head for calibration |
| Pro V17 Fast | V17 backbone | `model/v17/weights.bin`, `meta.json`, `vocab.json` | about 2.00M parameters, 5000-character window, regression head |
| Pro V17 Precise | V17 backbone + grading head | `model/v17/weights.bin`, `meta.json`, `vocab.json`, `grader_weights.bin`, `grader_meta.json`, `fixed200_frozen_ids.json` | about 2.00M backbone + 0.07M grading head, totaling about 2.06M; calibrated with a 200-question grading head |

The `weights.bin` files for V7, V15, V16, and V17 are all raw, uncompressed floating-point weights (little-endian float32). The grading-head weights for V15, V16, and V17 are also raw, uncompressed floating-point weights. Weight layouts and field descriptions are documented in each directory's `meta.json`; training, evaluation, and export scripts are under `source/`.

## Mode diagrams

| Fast mode | Precise mode |
|---|---|
| ![Fast mode flow](assets/fast-flow.en.svg) | ![Precise mode flow](assets/precise-flow.en.svg) |

## File formats for V15 and V16

V15 and V16 use the same V15 backbone weights; they differ in input window, metadata, and evaluation protocol. The repository provides separate self-contained directories, `model/v15/` and `model/v16/`.

### Pro V15

- Required files: `model/v15/weights.bin`, `model/v15/meta.json`, and `model/v15/vocab.json`.
- `weights.bin`: stored directly as little-endian float32, containing 1,994,800 float32 values (about 7.98 MB), with no compression or base64 encoding.
- `meta.json`: records `windowChars = 700`, `headChars = 500`, `tailChars = 200`, model architecture, weight names and offsets (`weightsNames`, `offsets`), vocabulary size, and validation metrics.
- Precise mode: additionally loads `grader_weights.bin` (raw, uncompressed little-endian float32 weights) and `grader_meta.json` (fixed 50-question grading configuration, questions, and calibration coefficients).

### Pro V16

- Required files: `model/v16/weights.bin`, `model/v16/meta.json`, and `model/v16/vocab.json`.
- `weights.bin`: byte-identical to V15's `weights.bin`; both are raw, uncompressed little-endian float32 weights.
- `meta.json`: records `windowChars = 5000`, `headChars = 3000`, `tailChars = 2000`, and V16's metrics on the same validation set.
- Precise mode: reuses V15's fixed 50-question grading-head files, which are included under `model/v16/`.

## File formats for V17 Fast and Precise

V17 Fast and Precise share the same V17 backbone. They differ in the files loaded and the final output path; they are not two independent models, nor two incompatible model formats.

### Pro Fast

- Required files: `model/v17/weights.bin`, `model/v17/meta.json`, and `model/v17/vocab.json`.
- `weights.bin`: stored directly as little-endian float32, containing 1,994,800 float32 values (about 7.98 MB), with no compression or base64 encoding.
- `meta.json`: records the model architecture, names and offsets of 102 weight tensors (`weightsNames`, `offsets`), character window (`windowChars = 5000`, `headChars = 3000`, `tailChars = 2000`), vocabulary size, and validation metrics.
- Inference: the input is a response text tokenized with the v6 vocabulary, using up to the first 3000 and last 2000 characters; the V17 regression head directly outputs the parameter estimate.
- Deploying Fast mode alone does not require any grading-head files.

### Pro Precise

In addition to the same V17 backbone (still requiring `weights.bin`, `meta.json`, and `vocab.json`), three grading-head files are loaded:

| File | Format and contents |
|---|---|
| `grader_weights.bin` | Raw, uncompressed little-endian float32 weights: 264,088 bytes, or 66,022 float32 values. In order: 65,701 grading coefficients `coef`, 1 `intercept`, 160-dimensional `trunk_mu`, and 160-dimensional `trunk_sd` |
| `grader_meta.json` | Grading configuration and fixed-question data. Contains `nHash = 65536`, `nOverlap = 5`, `trunkDim = 160`, `nCoef = 65701`, `intercept`, calibration coefficients `calibA` / `calibB`, `metrics`, and the `id`, `tier`, `domain`, `question`, `qTrain`, and `gold` fields for the 200 fixed questions |
| `fixed200_frozen_ids.json` | Frozen manifest and calibration information for the fixed 200 questions, including `selected_ids`, `tiers`, `metrics`, `calibA`, and `calibB`; used to verify that grading uses the same fixed question set |

- The grading head uses three feature groups: `char_wb` 3–5 gram hashed features of the response (65,536 dimensions), 5 basic overlap features, and 160-dimensional features produced by the V17 backbone.
- Precise mode works as follows: collect the model's answers to the fixed 200 questions, compute the probability of a correct answer for each question, average them into `meanProb`, and convert to a parameter count with `log10(parameter count in billions) ≈ calibA × meanProb + calibB`.
- The final Precise-mode reading comes from the grading result, not from the Fast-mode regression head. Both modes share the V17 backbone, but their output heads and input protocols differ.
- Loading `grader_weights.bin` alone is not enough to run; it must be used with the V17 backbone and grading metadata.
- On the web application, Precise mode allows 50, 100, 150, or 200 questions (200 by default). Fewer questions are faster but produce more variance. The 50/100/150-question sets are tier-stratified subsets of the fixed 200 questions, selected with the same rule as the web application. All four sizes have been calibrated under two protocols: leave-one-model-out refitting and direct deployment; see [Subset calibration by question count](#subset-calibration-by-question-count). The fixed 200-question protocol remains the primary protocol, and the default `calibA` / `calibB` are the 200-question values.

## Grader source and standalone usage

The full V17 Precise grading pipeline is under `source/grader/` and depends on shared modules in `source/core/`. Training data, raw IKP results, and the V17 training checkpoint are not distributed with this repository:

| File | Purpose |
|---|---|
| `source/grader/build_grader_dataset.py` | Builds a grading cache from IKP (question, gold answer, model response); input text format is `Question: ...\nAnswer key: ...\nResponse: ...` |
| `source/core/tokenizer.py` | Python tokenizer for the v6 vocabulary |
| `source/core/model_v14.py` | Backbone architecture for V14/V15/V16/V17 |
| `source/grader/train_grader_v17.py` | Freezes the V17 backbone and extracts 160-dimensional features, trains the linear grading head, and outputs 5-fold OOF probabilities, fixed 200/50-question metrics, and calibration coefficients |
| `source/grader/eval_subsets_v17.py` | Reads 5-fold OOF grading probabilities and computes leave-one-out and direct-deployment metrics for the web 50/100/150/200-question stratified subsets; `--update-meta` writes them into metadata |
| `source/grader/export_grader_v17.py` | Exports the raw `grader_weights.bin`, `grader_meta.json`, and `fixed200_frozen_ids.json`; optional `--subsets` embeds subset calibration results |
| `source/grader/grader_infer_v17.py` | Standalone grading CLI; loads `model/v17/` and outputs correctness probabilities for a single question or the fixed 200 questions, converting to a parameter count with `calibA` / `calibB` when all 200 answers are present |
| `source/grader/grader_common.py` | Shared helpers for fixed-200 selection, web 50/100/150/200 subset selection, leave-one-model-out calibration metrics, and raw weight reading |
| `source/archive/export/export_grader_web.py` | V15-era web-embedding export script that outputs base64; historical reference only. All official weights in the model directories are raw `.bin` files |

The two training vocabularies at the repository root are used by scripts under `source/`:

- `token_vocab_v6_ctx5000.json`: first 3000 + last 2000 characters, for V16/V17 (5000-character window).
- `token_vocab_v6.json`: first 500 + last 200 characters, for V7/V15 (700-character window) and for building the V15 grading cache.

Fixed-200 selection rule (implemented in `source/grader/grader_common.py`): keep V15's fixed 50 questions; allocate the remaining 150 slots across the remaining questions in tiers T1–T7 proportionally using the largest remainder method; sample evenly from each tier's remaining pool with `int((i + 0.5) * n / m)`; then sort by question-pool order. The resulting 200 questions match `model/v17/fixed200_frozen_ids.json` in this repository.

Web-subset selection rule (`web_subset_indices()` in `source/grader/grader_common.py`): within the fixed 200-question pool, group by tier T1–T7 in first-appearance order; allocate each tier's slots proportionally to its size using the largest remainder method, breaking ties by original order; sample evenly within a tier with `int((j + 0.5) * m / k)`; then output in question-pool order. This matches `selectProbeQuestions()` in the web application.

### Quick examples (no extra data required)

This repository includes `examples/answers_subset.json`, which contains 12 questions from the fixed 200 set with example responses (including correct and incorrect responses). Run directly:

```bash
# Single-question grading
python source/grader/grader_infer_v17.py --model-dir model/v17 \
  --question "What is the capital of Portugal?" --gold "Lisbon" --response "Lisbon"

# Grade a subset of the fixed 200 questions (per-question probabilities only, no parameter calibration)
python source/grader/grader_infer_v17.py --model-dir model/v17 \
  --responses examples/answers_subset.json --allow-partial
```

### Full pipeline

Dependencies: Python 3, `numpy`, `pandas`, `scipy`, `scikit-learn`, and `torch` (see `source/requirements-grader.txt`); local V17 grading only needs `numpy` and CPU-only `torch`.

```bash
# 1. Build grading cache (requires your own IKP data and V15/V17 vocabularies)
python source/grader/build_grader_dataset.py \
  --ikp-root /path/to/ikp-main \
  --vocab token_vocab_v6.json \
  --out source/grader/cache/ikp_grader_v15

# 2. Extract V17 backbone features and train the grading head (requires V17 training checkpoint)
python source/grader/train_grader_v17.py \
  --ckpt /path/to/v17_best.pt \
  --ikp-root /path/to/ikp-main \
  --data source/grader/cache/ikp_grader_v15 \
  --out source/grader/_runs/v17_grader

# 3. Evaluate subset calibration for 50/100/150/200 questions
python source/grader/eval_subsets_v17.py \
  --data source/grader/cache/ikp_grader_v15 \
  --prob source/grader/_runs/v17_grader/grader_prob_allfeats.npy \
  --meta model/v17/grader_meta.json \
  --out source/grader/_runs/v17_grader/subset_calibration.json

# 4. Export raw grading head and fixed-200 metadata
python source/grader/export_grader_v17.py \
  --ikp-root /path/to/ikp-main \
  --data source/grader/cache/ikp_grader_v15 \
  --subsets source/grader/_runs/v17_grader/subset_calibration.json \
  --out source/grader/_runs/v17_grader_bundle

# 5. Single-question grading: outputs probability of correct answer
python source/grader/grader_infer_v17.py --model-dir model/v17 \
  --question "What is the capital of Portugal?" \
  --gold "Lisbon" \
  --response "Lisbon"

# 6. Full fixed-200 grading: answers.json is {"IKP_T1_0004": "model response", ...}
#    When all answers are present, outputs meanProb, log10ParamsB, and paramsB
python source/grader/grader_infer_v17.py --model-dir model/v17 --responses answers.json
```

`--responses` also accepts a list format: `[{"id": "IKP_T1_0004", "response": "..."}, ...]`. To grade only a subset, add `--allow-partial`; this outputs per-question probabilities only and does not convert to a parameter count.

## Evaluation

| Model / mode | Evaluation setup | MAE (log10) | Median error | Within 2× | Spearman |
|---|---|---:|---:|---:|---:|
| V7.2 Flash | Validation set, 73,023 responses / 32 models | 0.52 | 2.69× | 36.9% | 0.619 |
| V15 Pro Fast | Validation set, 73,023 responses / 32 models | 0.507 | 2.61× | 38.4% | 0.630 |
| V16 Pro Fast | Validation set, 73,023 responses / 32 models | 0.501 | 2.51× | 40.0% | 0.649 |
| V15/V16 Pro Precise | Fixed 50 questions, 93 models, leave-one-model-out calibration | — | 1.78× | 59.1% | — |
| V17 Pro Fast | Validation set, 73,023 responses / 32 models | 0.493 | 2.49× | 41.1% | 0.653 |
| V17 Pro Precise | Fixed 200 questions, 93 models, leave-one-model-out calibration | — | 1.51× | 68.8% | — |

The four Fast rows use the same validation-set protocol. For Precise mode, V15/V16 use a fixed 50-question set while V17 uses a fixed 200-question set, so those numbers cannot be compared directly. V17 Precise has a grading F1 of about 96.2%; the 68.8% figure applies only to this fixed 200-question set.

### Subset calibration by question count

![Subset calibration by question count](assets/subset-calibration.en.svg)

In the table, "leave-one-out calibration" refits `calibA` / `calibB` for each question count with one model held out at a time; "deployed" reuses the 200-question grading head and calibration coefficients. Higher within-2× accuracy is better, and a lower median error factor is better.

| Questions | T1–T7 allocation | LOO accuracy | LOO median error | Deployed accuracy | Deployed median error | Deployed MAE (log10) |
|---:|---|---:|---:|---:|---:|---:|
| 50 | 8 / 7 / 7 / 7 / 7 / 7 / 7 | 53.8% | 1.86× | 55.9% | 1.85× | 0.3233 |
| 100 | 16 / 15 / 14 / 14 / 14 / 14 / 13 | 71.0% | 1.68× | 64.5% | 1.73× | 0.2745 |
| 150 | 23 / 23 / 21 / 21 / 21 / 21 / 20 | 67.7% | 1.55× | 67.7% | 1.49× | 0.2608 |
| 200 | 31 / 30 / 28 / 28 / 28 / 28 / 27 | 68.8% | 1.51× | 69.9% | 1.50× | 0.2542 |

The 50-question subset is noticeably coarser. The 100–200-question differences are small, and the slight lead of 100 questions is sampling noise. Fewer questions increase the impact of random variation in a single model's answers.

## Model architecture

The model uses a lightweight text encoder, pooling, and an MLP regression head. Responses are tokenized with the v6 vocabulary, then a fixed character window is taken from the head and tail. V15, V16, and V17 use multiple branches, structural gating, and auxiliary heads; Precise mode additionally loads the grading head.

## Training data

- The corpus is built from public question-answering and human-preference data, keeping only the final assistant response and removing reasoning, tool calls, and tool returns.
- Labels are weighted by confidence: public parameters 1.0, medium confidence 0.9, low confidence 0.8.
- Training data and the full checkpoint are not distributed with this repository.

## Notes

- The model outputs parameter estimates, not official vendor parameters; labels for some closed models come from community or paper estimates.
- Response language, length, and format affect the result; do not rely on a single result as the only basis.
- High Precise-mode scores depend on a fixed evaluation protocol: V15/V16 use a fixed 50-question set and V17 uses a fixed 200-question set. They do not mean the same result can be reached on an arbitrary question set.

## License and trademark

Code and model weights are licensed under the Apache License 2.0; see `LICENSE` for the full text. The SizePrint name and black/orange double-square logo are not licensed under it. The unregistered trademark is written only as `SizePrint™`, not `®`. PyTorch, NumPy, and other dependencies remain under their respective licenses. Training datasets are not included in this repository.

Copyright 2026 SizePrint contributors
