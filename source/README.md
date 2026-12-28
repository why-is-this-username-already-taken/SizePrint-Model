# SizePrint 源码说明

**简体中文** | [English](README.en.md)

本目录收录 SizePrint V7–V17 的训练、评估、判卷与导出脚本，以及历史实验记录。训练数据与完整 checkpoint 不随本仓库分发。

## 目录结构

```text
source/
├── core/                  # 主干模型、分词器、结构特征与缓存数据读取
├── grader/                # V17 精准模式判卷：建缓存、训练、导出、独立推理
├── archive/               # 历史实验脚本、旧配置与旧评测结果
│   ├── configs/           # 各版本训练配置
│   ├── evaluation/        # 历史评估与对比图脚本
│   ├── experiments/       # 早期编码器试验脚本
│   ├── export/            # 旧版网页导出脚本
│   ├── grader/            # 旧版判卷头试验脚本
│   ├── training/          # 旧版训练、分词缓存与切分脚本
│   └── docs/              # 历史记录
├── README.md
├── README.en.md
└── requirements-grader.txt
```

- `core/`：当前 V17 判卷依赖的公共模块，包括 `model_v14.py` 及其依赖的 V9/V10/V12/V13 模型结构、`tokenizer.py`、`dataset.py`、`features_v8.py`、`tokenized_v8_data.py`。
- `grader/`：当前 V17 精准模式判卷流程，包含建缓存、训练、导出、独立推理和子集标定脚本。
- `archive/`：历史文件仅作参考，其路径与默认值仍按旧目录结构编写，不保证直接运行；详见 `archive/README.md`。

## V17 判卷流程（固定 200 题）

V17 精准模式使用 V17 主干 + 线性判卷头，评测和校准按固定 200 题口径。相关脚本位于 `grader/`，依赖 `core/`：

- `grader/grader_common.py`：固定 50/200 题选择、按模型留一校准指标、未编码判卷权重读取。
- `grader/build_grader_dataset.py`：从 IKP 的 93 个开源模型 × 1,311 道 clean 题构建缓存（默认 `grader/cache/ikp_grader_v15`）。输入文本格式为 `Question: {q[:300]}\nAnswer key: {gold[:200]}\nResponse: {resp}`，回答放在最后，确保落入 V17 的头 3000 + 尾 2000 字窗口。
- `grader/train_grader_v17.py`：从 V17 checkpoint 冻结主干并提取 160 维 trunk 特征，拼接 65,536 维 `char_wb` 3–5 gram 哈希特征和 5 维重叠特征，用 `SGDClassifier` 训练判卷头；输出 5 折 OOF 概率、F1、固定 200 题和固定 50 题的留一校准指标，以及 `calibA` / `calibB`。
- `grader/eval_subsets_v17.py`：读取 5 折 OOF 概率，对 50/100/150/200 题分别计算留一校准与直接沿用 200 题系数的部署指标；`--update-meta` 可写入 `model/v17/grader_meta.json` 与 `fixed200_frozen_ids.json`。
- `grader/export_grader_v17.py`：导出 `grader_weights.bin`（未压缩 little-endian float32，66,022 个 float32，264,088 字节）、`grader_meta.json`（固定 200 题与校准信息）和 `fixed200_frozen_ids.json`；可选 `--subsets` 写入子集标定结果。
- `grader/grader_infer_v17.py`：独立判卷命令行程序，输入单题或固定 200 题回答，输出判对概率；200 题回答齐全时按 `log10(参数量B) ≈ calibA × meanProb + calibB` 换算参数量。
- `archive/export/export_grader_web.py`：V15 时期网页内嵌导出脚本，输出 base64 的固定 50 题判卷头；保留仅作历史参考，当前仓库标准导出为 `grader/export_grader_v17.py` 的未编码 `.bin`。

固定 200 题选择规则：保留 V15 的固定 50 题；其余 150 个名额按 T1–T7 剩余题量比例用最大余数法分配，再在各档剩余题池中按 `int((i + 0.5) * n / m)` 等距抽取。`grader/grader_common.py` 中的 `build_fixed200_indices()` 实现了该规则，输出与 `model/v17/fixed200_frozen_ids.json` 完全一致。

网页子集选择规则：`grader/grader_common.py` 的 `web_subset_indices()` 在固定 200 题池内按 T1–T7 首次出现顺序分组，各档名额按题量比例用最大余数法分配，余数相同按原顺序，档内按 `int((j + 0.5) * m / k)` 等距抽取，最后按题池顺序输出；与网页 `selectProbeQuestions()` 一致。`grader/eval_subsets_v17.py` 使用该规则输出 `subsetMetrics`（包含 T1–T7 配额、留一与部署两套指标）。

判卷头权重布局（`grader_weights.bin`，全部 little-endian float32）：

1. `coef`：65,701 个（65,536 维哈希特征 + 5 维重叠特征 + 160 维标准化 trunk 特征）
2. `intercept`：1 个
3. `trunk_mu`：160 个
4. `trunk_sd`：160 个

trunk 特征在拼接前按 `((trunk - trunk_mu) / trunk_sd) * 0.5` 标准化。`grader_meta.json` 中的 `intercept` 应与权重文件中的第 65,702 个 float32 一致。

### 命令示例

以下命令均在仓库根目录运行。仓库自带 `examples/answers_subset.json`，可直接运行 `python source/grader/grader_infer_v17.py --model-dir model/v17 --responses examples/answers_subset.json --allow-partial` 查看 12 道固定题子集的逐题概率。

```bash
# 根目录词表：token_vocab_v6.json（700 字窗口）与 token_vocab_v6_ctx5000.json（5000 字窗口）

# 1. 构建判卷缓存
python source/grader/build_grader_dataset.py \
  --ikp-root /path/to/ikp-main \
  --vocab token_vocab_v6.json \
  --out source/grader/cache/ikp_grader_v15

# 2. 训练 V17 判卷头（需要 V17 训练 checkpoint）
python source/grader/train_grader_v17.py \
  --ckpt /path/to/v17_best.pt \
  --ikp-root /path/to/ikp-main \
  --data source/grader/cache/ikp_grader_v15 \
  --out source/grader/_runs/v17_grader

# 3. 计算 50/100/150/200 题子集标定
python source/grader/eval_subsets_v17.py \
  --data source/grader/cache/ikp_grader_v15 \
  --prob source/grader/_runs/v17_grader/grader_prob_allfeats.npy \
  --meta model/v17/grader_meta.json \
  --out source/grader/_runs/v17_grader/subset_calibration.json

# 4. 导出未编码权重与固定 200 题元数据
python source/grader/export_grader_v17.py \
  --ikp-root /path/to/ikp-main \
  --data source/grader/cache/ikp_grader_v15 \
  --subsets source/grader/_runs/v17_grader/subset_calibration.json \
  --out source/grader/_runs/v17_grader_bundle

# 5. 单题判卷
python source/grader/grader_infer_v17.py --model-dir model/v17 \
  --question "What is the capital of Portugal?" --gold "Lisbon" --response "Lisbon"

# 6. 固定 200 题完整判卷
python source/grader/grader_infer_v17.py --model-dir model/v17 --responses answers.json
```

依赖见 `source/requirements-grader.txt`。`grader/grader_infer_v17.py` 默认读取根目录的 `token_vocab_v6_ctx5000.json`，面向 `model/v17/` 与固定 200 题判卷协议。训练数据、IKP 原始结果和完整 checkpoint 不随仓库分发。

---

## 历史记录：V7/V8（2026-12-22）

> 以下内容保留自旧版说明，对应文件现位于 `archive/`，部分公共模块位于 `core/`；文中的命令与相对路径为当时记录，未按新目录更新。

### 验证与切分修正

第一版训练后复盘发现：旧验证集按模型随机抽 33 个，结果 235B–499B 档占验证集 52.95%，训练集只占 9.96%，中位置从 104B 偏到 340B；同时中置信估算标签占一半样本、贡献 68.1% 误差。

已改：

1. **分层分组切分** `split_v7.py`：先按模型所在参数档位分层，再按模型分组分 10 折，保证同一模型不跨训练/验证；每折内尽量平衡各档位行数。默认自动选与全集档位分布最接近的一折做验证集。新切分：训练 664,340 行 / 验证 73,023 行 / 32 个验证模型；中位数 123B vs 128B。
2. **评估脚本升级** `eval_v7.py`：
   - 总体 MAE、中位误差倍数、2 倍以内命中率、Spearman；
   - 每个模型等权的 macro 指标；
   - 按 public / medium / low 标签可信度拆分；
   - 按数据集、参数档位、模型拆分；
   - 输出数据集内真实跨度 vs 预测跨度；
   - 附带训练集均值/中位数/几何均值常数基线；
   - 输出 `val_predictions.parquet`、`val_breakdown.json`。
3. **只重做切分** `restratify_v7.py`：远程已有 tokenized cache 时，无需重新预分词，直接生成新的 `fold_ids/train_idx/val_idx/model_folds.csv/stats.json`。
4. `pretokenize_v7.py` 与 `train.py::split_by_model` 已同步改用分层分组切分。

新切分结果另存在 `cache/stratified_split/`。

### 这次改了什么

1. **12 档等比边界**：1.24B–10T 按 ×2.116 均分 12 档（每档在对数刻度上等宽）。
2. **档内双边距离**：模型额外输出 `u_low`（离下界比例）和 `u_high`（离上界比例），训练时要求两者相加为 1；最后用
   `log10(参数量) = Σ 档位概率 × 档位下界 + u × 期望档宽` 还原连续值。
   距离只用**对数刻度/归一化比例**，不直接给 B 数；双边距离只作为输出/训练目标，不作为推理输入（否则泄题）。
3. **12 档软标签**：公开参数用 one-hot；估算参数按置信度/范围算高斯宽度，在 log10 档位边界上积分成软分布。
4. **标签可信度权重**：公开 `1.0`、中置信 `0.9`、低置信 `0.8`。
5. **1+3 架构**：
   - 1：池化前加深度可分离 1D 卷积（kernel=3）；池化在头/尾 mean+max 基础上增加注意力池化；
   - 3：多任务辅助头（语言、格式、回答长度、数据集来源），权重 0.1；数据集辅助头可以在 config 里单独关掉，训练后用未见模型验证集检查是否走捷径。
6. **2M 参数预算**：实际 **1,987,953 / 2,000,000**，剩余 **12,047**。

### 历史文件

- `core/tokenizer.py`：v6 词表 Python 分词器（字节兜底、空白规则、头 500/尾 200 字窗口）。
- `core/dataset.py`：标签软分档/双边距离目标、24 维数值结构特征 + 格式/语言类别、10 个数据源读取和缓存构建。
- `archive/training/model.py`：v7 模型结构。
- `archive/training/train.py`：损失函数（主 Huber + 软档位 CE + 双边距离 MSE + 一致性 + 多任务辅助）、按模型分组切分、评估与训练入口。
- `archive/configs/config.json`：12 档边界、结构参数、损失权重和训练超参。

### 已验证（没有训练）

```bash
python3 train.py --check       # 输出参数量 1,987,953，预算检查通过
python3 dataset.py --smoke-test  # 10 个数据源各抽几条，分词/标签/软标签/双边距离全部通过
```

另外用 12 条真实小样本做过一次前向 + 损失 + 梯度检查：loss 有限、所有参数都有梯度，但没有执行优化器更新，也没有开始训练。

### 之后要训练时

```bash
# 1) 从原始数据抽缓存到项目目录（首次较久；不是训练）
python3 dataset.py --build-cache

# 2) 启动训练（现在不要跑）
python3 train.py --config config.json
```

缓存写在 `cache/train_pairs.parquet`，检查点写在 `checkpoints/`，都不放临时目录。