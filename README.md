# SizePrint Model

**简体中文** | [English](README.en.md)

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

> **AI 协助说明**：SizePrint 的模型训练和开发过程中使用了 DeepSeek V4.1 Flash 与 Kimi K3.2 Flash 模型协助。

SizePrint 是一个参数称重器，根据一段模型回答的文本估算其背后的参数规模。本仓库包含模型权重、训练与导出源码；网页端不在这个仓库中。

- 模型规模：约 1.98M–2.00M 参数（V7 / V15 / V16 / V17 主干）；V17 含判卷头合计约 2.06M
- 推理模式：快速（回归头直接读回答文本）/ 精准（固定题库判卷校准）
- 权重格式：未压缩 little-endian float32（`.bin`），未做压缩或 base64 编码
- 开源许可：Apache License 2.0（名称与黑橙标识不在许可范围内）

在线体验：

- 主称重台：https://4kn3thj2nryk4.doubao.link/app/app_17me0v83h09
- 详细免责声明：https://4kn3thj2nryk4.doubao.link/app/app_17mm8ppqckh

## 目录

- [本地部署（一键）](#本地部署一键)
- [最低配置要求](#最低配置要求)
- [仓库结构](#仓库结构)
- [模型](#模型)
- [模式示意图](#模式示意图)
- [V15 与 V16 的文件格式](#v15-与-v16-的文件格式)
- [V17 快速与精准的文件格式](#v17-快速与精准的文件格式)
- [判卷源码与独立运行](#判卷源码与独立运行)
- [评测](#评测)
- [模型结构](#模型结构)
- [训练数据](#训练数据)
- [注意事项](#注意事项)
- [许可证与商标](#许可证与商标)

## 本地部署（一键）

模型权重已经随仓库提供，`git clone` 后不需要再单独下载权重。先确认电脑装有 Python 3.10 或更高版本，然后在仓库根目录运行：

```bash
git clone https://github.com/why-is-this-username-already-taken/SizePrint-Model.git
cd SizePrint-Model
python3 deploy.py
```

Windows 如果 `python3` 不可用，把最后一行换成 `py deploy.py` 或 `python deploy.py`。

`deploy.py` 会自动完成：

1. 创建并复用 `.venv` 虚拟环境；
2. 只安装 `numpy` 和 CPU 版 `torch`（Linux / Windows 默认从 PyTorch CPU 源下载；macOS 使用默认源）——本地推理不再需要 `pandas`、`scipy`、`scikit-learn`，安装更轻、更少；
3. 编译检查 `source/` 下的 Python 文件；
4. 用仓库自带的 `examples/answers_subset.json` 跑一遍 12 题冒烟测试，确认模型权重和依赖都正常；
5. 打印虚拟环境激活命令和判卷示例。

部署完成后会打印虚拟环境激活命令。也可以手动激活：

```bash
# Linux / macOS
source .venv/bin/activate

# Windows
.venv\Scripts\activate
```

> 本仓库提供的是模型权重、训练/导出源码和 V17 判卷命令行；网页端不在本仓库中。

## 最低配置要求

下面只针对本地运行 V17 判卷（`deploy.py` 这套依赖），完整训练流程的配置要求更高。

| 项目 | 最低要求 | 建议配置 |
|---|---|---|
| 系统 | 64 位 Windows 10/11、macOS 或 Linux | 常用 64 位系统均可 |
| Python | 3.10 或更高版本 | 3.10–3.12 |
| CPU | 普通双核 CPU | 4 核更舒适 |
| 内存 | 1 GB（可启动，但余量较紧） | 2 GB 以上 |
| 磁盘 | 至少 1.5 GB 空闲空间 | 2 GB 以上 |
| 显卡 | 不需要 | 纯 CPU 推理即可 |

- V17 权重文件约 8 MB，模型和代码合计几十 MB；磁盘占用主要来自 `.venv` 中的 CPU 版 PyTorch。
- 实测 12 题冒烟测试峰值内存约 650 MB、耗时约 4.7 秒（包含启动和加载依赖时间）。
- 仅首次 `git clone` 和运行 `python3 deploy.py` 安装依赖时需要联网，部署完成后可离线运行。

## 仓库结构

```text
.github/
└── workflows/         # GitHub Actions 冒烟测试
model/                 # V7 / V15 / V16 / V17 权重、词表与元数据
assets/                # README 配图与社交预览图
examples/              # 可直接运行的 V17 固定题子集示例回答
source/
├── core/              # 主干模型、分词器、结构特征与缓存数据读取
├── grader/            # V17 精准模式判卷：建缓存、训练、导出、独立推理
├── archive/           # 历史实验脚本、旧配置与旧评测结果（仅作参考）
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
token_vocab_v6.json           # 700 字窗口训练词表
token_vocab_v6_ctx5000.json   # 5000 字窗口训练词表
deploy.py                     # 本地一键部署脚本
```

V17 判卷相关文件在 `source/grader/`，依赖 `source/core/` 中的主干、分词和特征模块；`source/archive/` 为历史文件，路径与默认值仍按旧目录结构编写，不保证直接运行。

## 模型

| 档位 | 模型 | 必需文件 | 说明 |
|---|---|---|---|
| Flash | V7.2 | `model/v7/weights.bin`、`meta.json`、`vocab.json` | 约 1.98M 参数 |
| Pro V15 快速 | V15 主干 | `model/v15/weights.bin`、`meta.json`、`vocab.json` | 约 1.99M 参数，700 字窗口（头 500 + 尾 200），使用回归头 |
| Pro V15 精准 | V15 主干 + 判卷头 | `model/v15/weights.bin`、`meta.json`、`vocab.json`、`grader_weights.bin`、`grader_meta.json` | 同一 V15 主干，改用固定 50 题判卷头校准 |
| Pro V16 快速 | V16 主干（复用 V15 权重） | `model/v16/weights.bin`、`meta.json`、`vocab.json` | 约 1.99M 参数，5000 字窗口（头 3000 + 尾 2000），使用回归头 |
| Pro V16 精准 | V16 主干 + 判卷头 | `model/v16/weights.bin`、`meta.json`、`vocab.json`、`grader_weights.bin`、`grader_meta.json` | 同一 V16 主干，复用固定 50 题判卷头校准 |
| Pro V17 快速 | V17 主干 | `model/v17/weights.bin`、`meta.json`、`vocab.json` | 约 2.00M 参数，5000 字窗口，使用回归头 |
| Pro V17 精准 | V17 主干 + 判卷头 | `model/v17/weights.bin`、`meta.json`、`vocab.json`、`grader_weights.bin`、`grader_meta.json`、`fixed200_frozen_ids.json` | 主干约 2.00M + 判卷头约 0.07M，合计约 2.06M；改用 200 题判卷头校准 |

V7、V15、V16 和 V17 的 `weights.bin` 均为未压缩的原始浮点权重（little-endian float32）；V15、V16 和 V17 的判卷头权重同样为未压缩的原始浮点权重。权重布局和字段说明见各目录的 `meta.json`，训练、评估和导出脚本都在 `source/` 下。

## 模式示意图

| 快速模式 | 精准模式 |
|---|---|
| ![快速模式流程](assets/fast-flow.svg) | ![精准模式流程](assets/precise-flow.svg) |

## V15 与 V16 的文件格式

V15 和 V16 使用同一套 V15 主干权重，区别在输入窗口、元数据和评测口径；仓库为两者分别提供自包含目录 `model/v15/` 与 `model/v16/`。

### Pro V15

- 必需文件：`model/v15/weights.bin`、`model/v15/meta.json`、`model/v15/vocab.json`。
- `weights.bin`：按 little-endian float32 直接存放，共 1,994,800 个 float32，约 7.98 MB，未做压缩或 base64 编码。
- `meta.json`：记录 `windowChars = 700`、`headChars = 500`、`tailChars = 200`，以及模型结构、权重名称与偏移（`weightsNames`、`offsets`）、词表大小和验证集指标。
- 精准模式：额外加载 `grader_weights.bin`（未压缩 little-endian float32 原始权重）和 `grader_meta.json`（固定 50 题判卷配置、题目与校准系数）。

### Pro V16

- 必需文件：`model/v16/weights.bin`、`model/v16/meta.json`、`model/v16/vocab.json`。
- `weights.bin`：与 V15 的 `weights.bin` 字节一致，都是未压缩的 little-endian float32 原始权重。
- `meta.json`：记录 `windowChars = 5000`、`headChars = 3000`、`tailChars = 2000`，并记录 V16 在同一验证集上的指标。
- 精准模式：复用 V15 的固定 50 题判卷头文件，仓库中已放在 `model/v16/` 下。

## V17 快速与精准的文件格式

V17 的快速与精准共用同一套 V17 主干，区别在于加载的文件与最终输出路径，并非两套独立模型，也不是两种互不兼容的模型格式。

### Pro 快速

- 必需文件：`model/v17/weights.bin`、`model/v17/meta.json`、`model/v17/vocab.json`。
- `weights.bin`：按 little-endian float32 直接存放，共 1,994,800 个 float32，约 7.98 MB，未做压缩或 base64 编码。
- `meta.json`：记录模型结构、102 个权重张量的名称与偏移（`weightsNames`、`offsets`）、字符窗口（`windowChars = 5000`、`headChars = 3000`、`tailChars = 2000`）、词表大小和验证集指标。
- 推理方式：输入一段回答文本，按 v6 词表编码，最多取头 3000 字和尾 2000 字，由 V17 的回归头直接输出参数量估计。
- 只部署快速模式时，不需要判卷头相关文件。

### Pro 精准

同一套 V17 主干（仍需要 `weights.bin`、`meta.json` 和 `vocab.json`）之外，还要加载三个判卷头文件：

| 文件 | 格式与内容 |
|---|---|
| `grader_weights.bin` | 未压缩的 little-endian float32 原始权重，共 264,088 字节，即 66,022 个 float32；按顺序是 65,701 个判卷系数 `coef`、1 个 `intercept`、160 维 `trunk_mu`、160 维 `trunk_sd` |
| `grader_meta.json` | 判卷配置和固定题数据。包含 `nHash = 65536`、`nOverlap = 5`、`trunkDim = 160`、`nCoef = 65701`、`intercept`、校准系数 `calibA` / `calibB`、`metrics`，以及 200 道固定题的 `id`、`tier`、`domain`、`question`、`qTrain`、`gold` |
| `fixed200_frozen_ids.json` | 固定 200 题的冻结清单和校准信息，包含 `selected_ids`、`tiers`、`metrics`、`calibA`、`calibB`，用于核对判卷使用的是同一套固定题 |

- 判卷头使用三类特征：回答的 `char_wb` 3–5 gram 哈希特征（65,536 维）、5 维基础重叠特征，以及 V17 主干输出的 160 维特征。
- 精准模式的流程是：收集模型对固定 200 题的回答，逐题算出判对概率，取平均判对概率 `meanProb`，再按 `log10(参数量B) ≈ calibA × meanProb + calibB` 换算参数量。
- 精准模式最终读数来自判卷结果，不使用快速模式回归头的输出；两种模式共用 V17 主干，但输出头和输入协议不同。
- 只加载 `grader_weights.bin` 不能独立运行，必须配合 V17 主干和判卷元数据。
- 网页端精准模式可在 50、100、150、200 题之间选择（默认 200 题）；题量越少越快，但读数波动更大。50/100/150 题是从固定 200 题中按难度档 T1–T7 分层抽取的子集，分层规则与网页一致；四档均已完成按模型留一校准与直接部署两套标定，结果见[不同题量的子集标定](#不同题量的子集标定)。200 题仍是官方主口径，`calibA` / `calibB` 默认取 200 题结果。

## 判卷源码与独立运行

V17 精准模式的完整判卷流程放在 `source/grader/` 下，依赖 `source/core/` 中的公共模块；训练数据、IKP 原始结果和 V17 训练 checkpoint 不随仓库分发：

| 文件 | 作用 |
|---|---|
| `source/grader/build_grader_dataset.py` | 把 IKP 的（题目、标准答案、模型回答）整理成判卷缓存；输入文本格式为 `Question: ...\nAnswer key: ...\nResponse: ...` |
| `source/core/tokenizer.py` | v6 词表 Python 分词器 |
| `source/core/model_v14.py` | V14/V15/V16/V17 主干模型结构 |
| `source/grader/train_grader_v17.py` | 冻结 V17 主干并提取 160 维特征，训练线性判卷头，输出 5 折 OOF 概率、固定 200/50 题指标和校准系数 |
| `source/grader/eval_subsets_v17.py` | 读取 5 折 OOF 判卷概率，按网页 50/100/150/200 题分层规则计算留一校准与直接部署指标，可用 `--update-meta` 写入元数据 |
| `source/grader/export_grader_v17.py` | 导出未编码的 `grader_weights.bin`、`grader_meta.json` 和 `fixed200_frozen_ids.json`；可选 `--subsets` 写入子集标定结果 |
| `source/grader/grader_infer_v17.py` | 独立判卷推理程序，加载 `model/v17/` 后对单题或固定 200 题输出判对概率；固定 200 题回答齐全时按 `calibA` / `calibB` 换算参数量 |
| `source/grader/grader_common.py` | 固定 200 题选择、网页 50/100/150/200 题分层抽取、留一校准指标与未编码权重读取等公共函数 |
| `source/archive/export/export_grader_web.py` | V15 时期的网页内嵌导出脚本，输出 base64；仅作为历史流程参考，仓库模型目录中的正式权重均为未编码 `.bin` |

根目录的两份训练词表供 `source/` 下脚本使用：

- `token_vocab_v6_ctx5000.json`：头 3000 + 尾 2000 字，适用于 V16/V17（5000 字窗口）。
- `token_vocab_v6.json`：头 500 + 尾 200 字，适用于 V7/V15（700 字窗口）以及 V15 判卷缓存构建。

固定 200 题的选择规则（`source/grader/grader_common.py` 已实现）：先保留 V15 的固定 50 题，其余 150 个名额按 T1–T7 剩余题量比例用最大余数法分配，再在各档剩余题池中按 `int((i + 0.5) * n / m)` 等距抽取，最后按题池顺序排序。这样得到的 200 题与仓库中的 `model/v17/fixed200_frozen_ids.json` 一致。

网页子集的选择规则（`source/grader/grader_common.py` 的 `web_subset_indices()`）：在固定 200 题池内按 T1–T7 首次出现顺序分组，各档名额按题量比例用最大余数法分配，余数相同按原顺序；档内再按 `int((j + 0.5) * m / k)` 等距抽取，最后按题池顺序输出。该规则与网页 `selectProbeQuestions()` 一致。

### 快速示例（无需额外数据）

仓库自带 `examples/answers_subset.json`，包含 12 道固定 200 题及示例回答（含正确与错误回答），可直接运行：

```bash
# 单题判卷
python source/grader/grader_infer_v17.py --model-dir model/v17 \
  --question "What is the capital of Portugal?" --gold "Lisbon" --response "Lisbon"

# 固定 200 题的子集判卷（只输出逐题概率，不做参数量校准）
python source/grader/grader_infer_v17.py --model-dir model/v17 \
  --responses examples/answers_subset.json --allow-partial
```

### 完整流程

依赖：Python 3、`numpy`、`pandas`、`scipy`、`scikit-learn`、`torch`（见 `source/requirements-grader.txt`）；只做 V17 本地判卷时只需要 `numpy` 和 CPU 版 `torch`。

```bash
# 1. 构建判卷缓存（需要自备 IKP 数据和 V15/V17 词表）
python source/grader/build_grader_dataset.py \
  --ikp-root /path/to/ikp-main \
  --vocab token_vocab_v6.json \
  --out source/grader/cache/ikp_grader_v15

# 2. 提取 V17 主干特征并训练判卷头（需要 V17 训练 checkpoint）
python source/grader/train_grader_v17.py \
  --ckpt /path/to/v17_best.pt \
  --ikp-root /path/to/ikp-main \
  --data source/grader/cache/ikp_grader_v15 \
  --out source/grader/_runs/v17_grader

# 3. 评估 50/100/150/200 题子集标定
python source/grader/eval_subsets_v17.py \
  --data source/grader/cache/ikp_grader_v15 \
  --prob source/grader/_runs/v17_grader/grader_prob_allfeats.npy \
  --meta model/v17/grader_meta.json \
  --out source/grader/_runs/v17_grader/subset_calibration.json

# 4. 导出未编码判卷头与固定 200 题元数据
python source/grader/export_grader_v17.py \
  --ikp-root /path/to/ikp-main \
  --data source/grader/cache/ikp_grader_v15 \
  --subsets source/grader/_runs/v17_grader/subset_calibration.json \
  --out source/grader/_runs/v17_grader_bundle

# 5. 单题判卷：输出判对概率
python source/grader/grader_infer_v17.py --model-dir model/v17 \
  --question "What is the capital of Portugal?" \
  --gold "Lisbon" \
  --response "Lisbon"

# 6. 固定 200 题完整判卷：answers.json 为 {"IKP_T1_0004": "模型回答", ...}
#    回答齐全时输出 meanProb、log10ParamsB 和 paramsB
python source/grader/grader_infer_v17.py --model-dir model/v17 --responses answers.json
```

`--responses` 也支持列表格式：`[{"id": "IKP_T1_0004", "response": "..."}, ...]`。如果只提供部分题目，可加 `--allow-partial`，此时只输出逐题概率，不输出参数量换算结果。

## 评测

| 模型 / 模式 | 评测口径 | MAE（log10） | 中位误差 | 两倍以内 | Spearman |
|---|---|---:|---:|---:|---:|
| V7.2 Flash | 验证集 73,023 条回答 / 32 个模型 | 0.52 | 2.69× | 36.9% | 0.619 |
| V15 Pro 快速 | 验证集 73,023 条回答 / 32 个模型 | 0.507 | 2.61× | 38.4% | 0.630 |
| V16 Pro 快速 | 验证集 73,023 条回答 / 32 个模型 | 0.501 | 2.51× | 40.0% | 0.649 |
| V15/V16 Pro 精准 | 固定 50 题、93 个模型，按模型留一校准 | — | 1.78× | 59.1% | — |
| V17 Pro 快速 | 验证集 73,023 条回答 / 32 个模型 | 0.493 | 2.49× | 41.1% | 0.653 |
| V17 Pro 精准 | 固定 200 题、93 个模型，按模型留一校准 | — | 1.51× | 68.8% | — |

快速模式的四行使用同一验证集口径；精准模式中 V15/V16 使用固定 50 题、V17 使用固定 200 题，数字不能直接横向比较。V17 精准模式的判卷 F1 约为 96.2%，68.8% 只对应这套固定 200 题。

### 不同题量的子集标定

![不同题量的子集标定](assets/subset-calibration.svg)

表中“留一校准”对每个题量重新按模型留一拟合 `calibA` / `calibB`；“直接部署”沿用 200 题的判卷头与校准系数。两倍以内命中率越高越好，中位误差倍数越低越好。

| 题量 | T1–T7 配额 | 留一命中率 | 留一中位误差 | 部署命中率 | 部署中位误差 | 部署 MAE（log10） |
|---:|---|---:|---:|---:|---:|---:|
| 50 | 8 / 7 / 7 / 7 / 7 / 7 / 7 | 53.8% | 1.86× | 55.9% | 1.85× | 0.3233 |
| 100 | 16 / 15 / 14 / 14 / 14 / 14 / 13 | 71.0% | 1.68× | 64.5% | 1.73× | 0.2745 |
| 150 | 23 / 23 / 21 / 21 / 21 / 21 / 20 | 67.7% | 1.55× | 67.7% | 1.49× | 0.2608 |
| 200 | 31 / 30 / 28 / 28 / 28 / 28 / 27 | 68.8% | 1.51× | 69.9% | 1.50× | 0.2542 |

50 题明显更粗；100–200 题差距较小，100 题略高属于抽样波动。题量越少，单个模型答题结果的随机性影响越大。

## 模型结构

模型采用轻量文本编码、池化和 MLP 回归结构。回答文本按 v6 词表分词后，取固定字符窗口的头尾内容；V15、V16 和 V17 使用多分支、结构门控和辅助头，精准模式会额外加载判卷头。

## 训练数据

- 语料来自公开问答和人类偏好数据整理，只保留 assistant 的最终回答正文，去除思考过程、工具调用和工具返回。
- 标签按可信度区分：公开参数 1.0，中置信 0.9，低置信 0.8。
- 训练数据和完整 checkpoint 没有随仓库分发。

## 注意事项

- 模型输出的是参数量估计，不是厂商官方参数；部分闭源模型的训练标签来自社区或论文估算。
- 回答的语言、长度和格式都会影响结果，不建议作为唯一依据。
- 精准模式的高分依赖固定的评测协议：V15/V16 为固定 50 题，V17 为固定 200 题，不代表任意问题集都能达到同样结果。

## 许可证与商标

代码和模型权重采用 Apache License 2.0，全文见 `LICENSE`。SizePrint 名称和黑橙双正方形标识不随许可证授权；未注册商标只使用 `SizePrint™`，不使用 `®`。PyTorch、NumPy 等依赖遵循各自许可证，训练数据集不在本仓库中。

Copyright 2026 SizePrint contributors
