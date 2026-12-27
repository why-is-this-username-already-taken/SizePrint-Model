# SizePrint Model

> **AI 协助说明**：SizePrint 的模型训练和开发过程中使用了 DeepSeek V4.1 Flash 与 Kimi K3.2 Flash 模型协助。

SizePrint 是一个参数称重器，根据一段模型回答的文本估算其背后的参数规模。本仓库包含模型权重、训练与导出源码；网页端不在这个仓库中。

在线体验：

- 主称重台：https://4kn3thj2nryk4.doubao.link/app/app_17me0v83h09
- 详细免责声明：https://4kn3thj2nryk4.doubao.link/app/app_17mm8ppqckh

## 模型

| 档位 | 模型 | 必需文件 | 说明 |
|---|---|---|---|
| Flash | V7.2 | `model/v7/weights.bin`、`meta.json`、`vocab.json` | 约 1.98M 参数 |
| Pro 快速 | V17 主干 | `model/v17/weights.bin`、`meta.json` | 约 1.99M 参数，使用回归头，按回答文本估计 |
| Pro 精准 | V17 主干 + 判卷头 | `model/v17/weights.bin`、`meta.json`、`grader_weights.b64`、`grader_meta.json`、`fixed200_frozen_ids.json` | 同一 V17 主干，改用 200 题判卷头校准 |

V7 和 V17 的 `weights.bin` 均为未压缩的原始浮点权重（little-endian float32）；V17 判卷头权重使用纯 `base64` 编码，未做 zlib 压缩。权重布局和字段说明见各目录的 `meta.json`，训练、评估和导出脚本都在 `source/` 下。

## V17 快速与精准的文件格式

V17 的快速与精准共用同一套 V17 主干，区别在于加载的文件与最终输出路径，并非两套独立模型，也不是两种互不兼容的模型格式。

### Pro 快速

- 必需文件：`model/v17/weights.bin`、`model/v17/meta.json`。
- `weights.bin`：按 little-endian float32 直接存放，共 1,994,800 个 float32，约 7.98 MB，未做压缩或 base64 编码。
- `meta.json`：记录模型结构、102 个权重张量的名称与偏移（`weightsNames`、`offsets`）、字符窗口（`windowChars = 5000`）、词表大小和验证集指标。
- 推理方式：输入一段回答文本，按 v6 词表编码，最多取头 3000 字和尾 2000 字，由 V17 的回归头直接输出参数量估计。
- 只部署快速模式时，不需要判卷头相关文件。

### Pro 精准

同一套 V17 主干（仍需要 `weights.bin` 和 `meta.json`）之外，还要加载三个判卷头文件：

| 文件 | 格式与内容 |
|---|---|
| `grader_weights.b64` | 纯 base64 的 little-endian float32，**没有 zlib 压缩**。解码后为 264,088 字节，即 66,022 个 float32；按顺序是 65,701 个判卷系数 `coef`、1 个 `intercept`、160 维 `trunk_mu`、160 维 `trunk_sd` |
| `grader_meta.json` | 判卷配置和固定题数据。包含 `nHash = 65536`、`nOverlap = 5`、`trunkDim = 160`、`nCoef = 65701`、`intercept`、校准系数 `calibA` / `calibB`、`metrics`，以及 200 道固定题的 `id`、`tier`、`domain`、`question`、`qTrain`、`gold` |
| `fixed200_frozen_ids.json` | 固定 200 题的冻结清单和校准信息，包含 `selected_ids`、`tiers`、`metrics`、`calibA`、`calibB`，用于核对判卷使用的是同一套固定题 |

- 判卷头使用三类特征：回答的 `char_wb` 3–5 gram 哈希特征（65,536 维）、5 维基础重叠特征，以及 V17 主干输出的 160 维特征。
- 精准模式的流程是：收集模型对固定 200 题的回答，逐题算出判对概率，取平均判对概率 `meanProb`，再按 `log10(参数量B) ≈ calibA × meanProb + calibB` 换算参数量。
- 精准模式最终读数来自判卷结果，不使用快速模式回归头的输出；两种模式共用 V17 主干，但输出头和输入协议不同。
- 只加载 `grader_weights.b64` 不能独立运行，必须配合 V17 主干和判卷元数据。

## 评测

| 模型 / 模式 | 评测口径 | MAE（log10） | 中位误差 | 两倍以内 | Spearman |
|---|---|---:|---:|---:|---:|
| V7.2 Flash | 验证集 73,023 条回答 / 32 个模型 | 0.52 | 2.69× | 36.9% | 0.619 |
| V17 Pro 快速 | 验证集 73,023 条回答 / 32 个模型 | 0.493 | 2.49× | 41.1% | 0.653 |
| V17 Pro 精准 | 固定 200 题、93 个模型，按模型留一校准 | — | 1.51× | 68.8% | — |

V17 Pro 快速和精准使用不同的评测口径，不能直接横向比较。精准模式的判卷 F1 约为 96.2%，68.8% 也只对应这套固定 200 题。

## 模型结构

模型采用轻量文本编码、池化和 MLP 回归结构。回答文本按 v6 词表分词后，取固定字符窗口的头尾内容；V17 增加了多分支、结构门控和辅助头，精准模式会额外加载判卷头。

## 训练数据

- 语料来自公开问答和人类偏好数据整理，只保留 assistant 的最终回答正文，去除思考过程、工具调用和工具返回。
- 标签按可信度区分：公开参数 1.0，中置信 0.9，低置信 0.8。
- 训练数据和完整 checkpoint 没有随仓库分发。

## 注意事项

- 模型输出的是参数量估计，不是厂商官方参数；部分闭源模型的训练标签来自社区或论文估算。
- 回答的语言、长度和格式都会影响结果，不建议作为唯一依据。
- 精准模式的高分依赖固定的 200 题评测协议，不代表任意问题集都能达到同样结果。

## 许可证与商标

代码和模型权重采用 Apache License 2.0，全文见 `LICENSE`。SizePrint 名称和黑橙双正方形标识不随许可证授权；未注册商标只使用 `SizePrint™`，不使用 `®`。PyTorch、NumPy 等依赖遵循各自许可证，训练数据集不在本仓库中。

Copyright 2026 SizePrint contributors