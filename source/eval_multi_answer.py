import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
z = np.load(ROOT / "_runs/combo_val_preds.npz")
t = np.load(ROOT / "cache/style_model_val_preds.npz")
lines = (ROOT / "cache/tokenized_v8_cap2000_mix/models.txt").read_text().splitlines()

val_idx = z["val_idx"]
names = np.array([lines[i] for i in val_idx])
true_log10 = np.log10(z["true_b"].astype(float))
pred_a = np.log10(z["pred_A"].astype(float))
pred_c = np.log10(z["pred_C"].astype(float))
tree_pred = t["val_pred"].astype(float)
log2 = np.log10(2.0)
log15 = np.log10(1.5)

# 当前最佳单条集成：A/C 几何平均（log10 空间算术平均）占 75%，树模型占 25%。
final = 0.75 * 0.5 * (pred_a + pred_c) + 0.25 * tree_pred

by_model = defaultdict(list)
for i, name in enumerate(names):
    by_model[name].append(i)


def metrics(pred, y):
    err = np.abs(pred - y)
    return {
        "mae_log10": float(err.mean()),
        "within_2x": float((err <= log2).mean() * 100),
        "within_1_5x": float((err <= log15).mean() * 100),
    }


summary = {
    "note": "同一模型的多条回答先聚合预测，再计算指标；随机分组 seed=0，不重叠。",
    "row_level": metrics(final, true_log10),
    "models": len(by_model),
    "rows_per_model": sorted(len(v) for v in by_model.values()),
    "by_k": [],
}

for k in (1, 2, 3, 4, 6, 8, 12, 16):
    for agg in ("mean", "median"):
        rng = np.random.default_rng(0)
        errors = []
        per_model_w2 = []
        per_model_mae = []
        covered_models = 0
        for name in sorted(by_model):
            idx = np.array(by_model[name])
            n = len(idx)
            if n < k:
                continue
            perm = rng.permutation(n)
            usable = n // k * k
            groups = idx[perm[:usable]].reshape(-1, k)
            vals = final[groups]
            y = true_log10[groups[:, 0]]
            pred = vals.mean(axis=1) if agg == "mean" else np.median(vals, axis=1)
            err = np.abs(pred - y)
            errors.append(err)
            per_model_w2.append((err <= log2).mean() * 100)
            per_model_mae.append(err.mean())
            covered_models += 1
        if not errors:
            continue
        err = np.concatenate(errors)
        summary["by_k"].append({
            "k": k,
            "agg": agg,
            "groups": int(len(err)),
            "covered_models": covered_models,
            "micro_mae_log10": float(err.mean()),
            "micro_within_2x": float((err <= log2).mean() * 100),
            "macro_within_2x": float(np.mean(per_model_w2)),
            "macro_mae_log10": float(np.mean(per_model_mae)),
        })

out = ROOT / "_runs/multi_answer_eval.json"
out.write_text(json.dumps(summary, ensure_ascii=False, indent=2))
print(json.dumps({
    "row_level": summary["row_level"],
    "best_micro": max(summary["by_k"], key=lambda r: r["micro_within_2x"]),
    "best_macro": max(summary["by_k"], key=lambda r: r["macro_within_2x"]),
}, ensure_ascii=False, indent=2))