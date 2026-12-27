# SizePrint V8 训练准备、目标修正与验证记录

训练代码在 `推测参数模型/sizeprint_v7/`，全部输出都留在项目目录，不写 `/tmp`。

## 1. 这次修正了什么

旧 V8 的输出和损失有两个问题：

1. `log10_pred` 是 60 个细档 softmax 的期望值，`offset` 只能修正半个细档，预测容易被概率分布压向中间；
2. 60 细档 CE 的量级远大于 Huber 主损失，V7 里主回归只占总 loss 约 12%，V8 旧配置更降到约 5%，模型主要在学分类而不是连续参数量。

修正后的 V8：

- `model_v8.py` 新增独立连续回归头 `reg_head`，最终 `log10_pred` 直接由 `reg_head(trunk)` 输出；
- 60 细档分布头保留为辅助监督，不再决定最终输出；
- `config_v8_main.json`：`direct_regression: true`，`w_bin: 0.03`，`w_language/format/length: 0.02`；
- `train_v8.py` 的逐 step 日志增加 `loss_main`、`loss_bin`、`loss_reg_share`、`loss_aux_*`、`expect_mae_log10`、`pred_std_log10`，可以直接看出主回归是否被辅助损失压住；
- `export_web_v8.py` 和 `v8_runtime.js` 已同步支持 `direct` 回归头；
- 保留 `config_v8_legacy.json`（旧期望输出 + 高辅助权重）仅用于对照复现。

## 2. 小样本 A/B 对照结果

当前机器只有 2 核 CPU、4 GB 内存、无 GPU/NPU，全量 737,363 行训练不在本机跑。这里做了 80 个模型、3,486 条样本的分层抽样对照（3,150 训练 / 336 验证、9 个验证模型、batch 64、2 epochs、同一套切分和初始化），绝对数值不能直接和全量 V7 的 `0.5196` 比，只看同一验证集上的相对变化。

| 指标 | 旧目标（期望输出+高辅助损失） | 新目标（直接回归+弱辅助） | 变化 |
| --- | ---: | ---: | ---: |
| 验证 `mae_log10` | 0.4220 | **0.3579** | -15.2% |
| 中位误差倍数 | 2.3659× | **2.1143×** | 降低 |
| 2 倍以内命中率 | 35.12% | **45.54%** | +10.4pp |
| 仅公开标签 `mae_log10` | 0.3175 | **0.2645** | -16.7% |
| 仅公开标签 2 倍以内 | 45.21% | **58.24%** | +13.0pp |
| 模型级 macro MAE | 0.6093 | **0.4824** | -20.8% |
| Spearman | 0.5940 | **0.6149** | 略升 |
| 预测 log10 标准差 | 0.1015 | **0.2627** | 从过度压缩恢复 |
| 主回归损失占比（平均） | 6.38% | **34.69%** | 不再被分类损失淹没 |

结论：在同一验证集上，直接回归头 + 弱辅助损失把 MAE、2 倍命中率、模型级指标和预测离散度都拉好了，且主回归重新成为主要训练信号。

完整记录见 `v8_ab_results.json`。

## 3. 导出与网页运行时一致性

用新目标检查点执行 `export_web_v8.py` 导出到 `web_export_v8_small`，再用 Node 加载 `v8_runtime.js` 对比 Python 模型对 8 条验证文本的输出：

- `meta.json` 中 `regressionHead = "direct"`，`reg_head.weight/bias` 已包含在权重表；
- Python 与 JS 的 `log10` 最大绝对差：`8.71e-8`；
- 说明直接回归头的导出权重、JS 前向公式和 Python 训练端一致。

## 4. 全量训练命令（910B 开机后执行）

```bash
cd 推测参数模型/sizeprint_v7

# 1. 全量预分词（737,363 行，输出 cache/tokenized_v8）
python3 pretokenize_v8.py \
  --config config_v8_main.json \
  --out cache/tokenized_v8 \
  --workers 12 \
  --batch-rows 2000

# 2. 用修正后的目标训练
python3 train_v8.py \
  --config config_v8_main.json \
  --data-dir cache/tokenized_v8 \
  --ckpt-dir checkpoints_v8_main \
  --device npu \
  --npu-id 0 \
  --num-workers 4 \
  --log-every 200

# 3. 训练后评估与导出
python3 eval_v8.py --ckpt checkpoints_v8_main/best.pt --data-dir cache/tokenized_v8 --out checkpoints_v8_main/eval_val.json --device npu --npu-id 0
python3 export_web_v8.py --ckpt checkpoints_v8_main/best.pt --out-dir web_export_v8
```

默认配置：10 个 epoch、batch size 128、AdamW、lr 1e-3、warmup 200 步、余弦退火、梯度裁剪 1.0。

## 5. 每一步记录什么

训练启动后，`ckpt-dir` 下会生成：

- `train_steps.jsonl`：每一步一行，写完立即 `flush`；
- `train_log.jsonl`：每个 epoch 的训练/验证汇总；
- `train_meta.json`：配置、数据量、参数量、设备、PyTorch 版本等；
- `best.pt` / `last.pt`：按验证集 `mae_log10` 保存。

除原有字段外，新增的损失拆解字段：

| 字段 | 含义 |
| --- | --- |
| `loss` | 总损失 |
| `main_huber` | 主回归 Huber 损失（加权平均） |
| `loss_main` | 主回归加权贡献 |
| `loss_bin` | 60 细档 CE 的加权贡献 |
| `loss_reg_share` | 主回归贡献占总 loss 的比例 |
| `loss_aux_language` / `loss_aux_format` / `loss_aux_length` | 各辅助头加权贡献 |
| `expect_mae_log10` | 旧版细档期望输出的 MAE，仅作诊断 |
| `pred_std_log10` | 当前 batch 预测 log10 的标准差，用于观察预测是否被压扁 |