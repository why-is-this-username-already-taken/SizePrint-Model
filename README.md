# SizePrint Model

SizePrint 参数称重器：输入一段模型的最终回答文本，估算它背后的模型参数量。

本仓库只包含 **模型权重、推理/训练/导出源码与说明**。网页前端和在线服务不在此仓库。

## 模型分档

| 档位 | 模型文件 | 说明 |
|---|---|---|
| **Flash** | `model/v7/` | V7.2，轻量文本模型，约 1.98M 参数 |
| **Pro 快速** | `model/v17/weights.b64` + `meta.json` | V17，仅文笔估计，约 1.99M 参数 |
| **Pro 精准** | V17 + `grader_weights.b64` + `grader_meta.json` + `fixed200_frozen_ids.json` | 判卷头 + 固定 200 题，按答题正确率辅助估计 |

## 仓库内容

- `model/v7/`：V7.2 权重 `weights.bin`、`meta.json`、`vocab.json`
- `model/v17/`：V17 权重 `weights.b64`、判卷头 `grader_weights.b64`、元数据与固定 200 题信息
- `source/`：V7/V8/V17 训练、评估、导出脚本、配置文件与历史实验记录
- `LICENSE`：Apache License 2.0
- `NOTICE`：版权与商标说明

## 评测结果

| 模型 / 模式 | 评测口径 | MAE（log10） | 中位误差 | 两倍以内 | Spearman |
|---|---|---:|---:|---:|---:|
| V7.2 Flash | 验证集 73,023 条回答 / 32 个模型 | 0.52 | 2.69× | 36.9% | 0.619 |
| V17 Pro 快速 | 验证集 73,023 条回答 / 32 个模型 | 0.493 | 2.49× | 41.1% | 0.653 |
| V17 Pro 精准 | 固定 200 题，93 个模型，按模型留一校准 | — | 1.51× | 68.8% | — |

> 注意：V17 Pro 快速和精准是两种不同统计口径，不能直接横向比较。精准模式使用固定 200 题判卷协议，判卷 F1 约 96.2%。

## 模型原理

- 对回答文本做 v6 词表分词，取固定字符窗口的头尾内容并拼成特征
- 通过轻量文本编码、池化与 MLP 回归头，输出连续的参数量估计
- V17 在主干上加入多分支结构、结构门控和辅助头；精准模式额外加载判卷头
- 训练语料来自公开问答与人类偏好数据整理，只保留 assistant 最终回答正文；训练数据与完整 checkpoint 不随仓库分发
- 标签按可信度区分：公开参数 1.0、中置信 0.9、低置信 0.8

## 使用说明

网页运行时不在本仓库中。在线体验入口：

- 主称重台：https://4kn3thj2nryk4.doubao.link/app/app_17me0v83h09
- 详细免责声明：https://4kn3thj2nryk4.doubao.link/app/app_17mm8ppqckh

`model/v17/weights.b64` 与 `grader_weights.b64` 使用 `zlib + base64` 编码；V7 的 `weights.bin` 为原始浮点权重。具体编码和布局见各目录的 `meta.json`。

## 限制

- SizePrint 只给出参数量估计，不是厂商官方参数；闭源模型的训练标签可能来自社区或论文估算
- 估算结果受回答语言、长度、格式和文本分布影响，不应作为唯一依据
- V17 Pro 精准的 68.8% 是特定固定 200 题协议下的模型级结果，不代表任意问题集都能达到同样表现

## 许可证与商标

- 本仓库中的代码与模型权重按 **Apache License 2.0** 授权，全文见 `LICENSE`
- `SizePrint` 名称与黑橙双正方形标识不随 Apache-2.0 授权；未注册商标仅使用 `SizePrint™`，不使用 `®`
- 第三方依赖（如 PyTorch、NumPy）保留各自许可证；本仓库不包含训练数据集

Copyright 2026 SizePrint contributors