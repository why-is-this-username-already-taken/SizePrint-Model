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
final = 0.75 * 0.5 * (pred_a + pred_c) + 0.25 * tree_pred
# 两种视图的分歧越大，说明这条回答的写法给树模型和神经模型的信号越不一致。
disagree = np.abs(pred_c - tree_pred)

by_model = defaultdict(list)
for i, name in enumerate(names):
    by_model[name].append(i)


def run(k, m, seed=0):
    rng = np.random.default_rng(seed)
    errors, hits = [], []
    models = 0
    for name in sorted(by_model):
        idx = np.array(by_model[name])
        if len(idx) < k:
            continue
        models += 1
        perm = rng.permutation(len(idx))
        usable = len(idx) // k * k
        groups = idx[perm[:usable]].reshape(-1, k)
        for g in groups:
            sel = g[np.argsort(disagree[g])[-m:]]
            pred = np.median(final[sel])
            err = abs(pred - true_log10[g[0]])
            errors.append(err)
            hits.append(err <= np.log10(2))
    return {
        "k": k,
        "keep_m": m,
        "seed": seed,
        "groups": len(errors),
        "covered_models": models,
        "mae_log10": float(np.mean(errors)),
        "within_2x": float(np.mean(hits) * 100),
    }


out = {
    "note": "从同一模型随机抽取 k 条回答，保留神经模型与树模型分歧最大的 m 条，取中位数；只统计能提供 k 条回答的模型。",
    "grid": [run(k, m) for k, m in [(8, 4), (16, 5), (24, 5), (32, 8), (40, 8)]],
    "stability_k32_m8": [run(32, 8, s) for s in range(5)],
    "stability_k40_m8": [run(40, 8, s) for s in range(5)],
}
(ROOT / "_runs/active_selection_eval.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))
print(json.dumps({
    "grid": [(r["k"], r["keep_m"], round(r["mae_log10"], 4), round(r["within_2x"], 2), r["covered_models"]) for r in out["grid"]],
    "k32_mean_w2": float(np.mean([r["within_2x"] for r in out["stability_k32_m8"]])),
    "k40_mean_w2": float(np.mean([r["within_2x"] for r in out["stability_k40_m8"]])),
}, ensure_ascii=False, indent=2))