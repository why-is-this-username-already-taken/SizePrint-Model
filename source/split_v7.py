#!/usr/bin/env python3
"""V7 数据切分：按参数档位分层、按模型分组，避免验证集偏向大模型。

做法：
1. 每个模型先归到它所在的参数量档位（同一模型所有行参数相同）。
2. 按档位总行数从多到少、档内模型行数从多到少排序，打乱同规模顺序。
3. 把模型分给 K 个折叠：优先放进“这一档还没分到模型”且“当前总行数最少”的折叠，
   这样每一折都包含各档位模型，且行数尽量接近；同一模型不会跨训练/验证。
4. 默认从 K 折里选与全集档位分布最接近的一折作为验证集（val_fold=None），
   也可以显式指定 val_fold。
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def stratified_model_folds(models, bin_index, params_b=None, n_folds: int = 10, seed: int = 42):
    """返回逐行 fold_id（0..n_folds-1）和每个模型的分档信息。"""
    models = np.asarray(models).astype(str)
    bin_index = np.asarray(bin_index).astype(int)
    n_folds = int(max(2, n_folds))

    # 每个模型取第一行的档位和行数
    model_rows = []
    seen = set()
    for m, b in zip(models.tolist(), bin_index.tolist()):
        if m in seen:
            continue
        seen.add(m)
        model_rows.append((m, int(b)))
    row_count = pd.Series(models).value_counts().to_dict()
    mdf = pd.DataFrame([(m, b, int(row_count[m])) for m, b in model_rows], columns=["model", "bin", "rows"])
    if params_b is not None:
        pmap = {}
        for m, p in zip(models.tolist(), np.asarray(params_b).tolist()):
            if m not in pmap:
                pmap[m] = float(p)
        mdf["params_b"] = mdf["model"].map(pmap)

    fold_rows = np.zeros(n_folds, dtype=np.int64)
    fold_models = np.zeros(n_folds, dtype=np.int64)
    all_bins = sorted(mdf["bin"].unique())
    bin_fold_rows = {int(b): np.zeros(n_folds, dtype=np.int64) for b in all_bins}
    bin_fold_models = {int(b): np.zeros(n_folds, dtype=np.int64) for b in all_bins}
    assign = {}

    # 先处理大档位，把大块行数铺平；小档位最后填空，平衡总行数
    bin_order = sorted(all_bins, key=lambda b: (-int(mdf[mdf["bin"] == b]["rows"].sum()), int(b)))
    for b in bin_order:
        sub = mdf[mdf["bin"] == b].copy()
        rng = np.random.default_rng(int(seed) + int(b) * 1009)
        sub["tie"] = rng.random(len(sub))
        sub = sub.sort_values(["rows", "tie", "model"], ascending=[False, True, True])

        for _, rec in sub.iterrows():
            m, rows = rec["model"], int(rec["rows"])
            empty = [f for f in range(n_folds) if bin_fold_models[int(b)][f] == 0]
            candidates = empty if empty else list(range(n_folds))
            best = min(
                candidates,
                key=lambda f: (
                    int(bin_fold_rows[int(b)][f]),
                    int(fold_rows[f]),
                    int(bin_fold_models[int(b)][f]),
                    int(fold_models[f]),
                    f,
                ),
            )
            assign[m] = best
            fold_rows[best] += rows
            fold_models[best] += 1
            bin_fold_rows[int(b)][best] += rows
            bin_fold_models[int(b)][best] += 1

    fold_ids = np.array([assign[m] for m in models.tolist()], dtype=np.int64)
    model_info = pd.DataFrame(
        [{"model": m, "bin": b, "fold": assign[m]} for m, b in model_rows]
    )
    if params_b is not None:
        model_info["params_b"] = model_info["model"].map(pmap)
    return fold_ids, model_info


def make_train_val_split(models, bin_index, params_b=None, val_ratio: float = 0.1, seed: int = 42,
                         val_fold: int | None = None):
    n_folds = max(2, int(round(1.0 / max(float(val_ratio), 1e-6))))
    fold_ids, model_info = stratified_model_folds(models, bin_index, params_b, n_folds=n_folds, seed=seed)

    # 默认选与全集档位分布最接近的一折当验证集
    bin_index = np.asarray(bin_index).astype(int)
    global_share = pd.Series(bin_index).value_counts(normalize=True)
    if val_fold is None:
        best_fold, best_score = 0, float("inf")
        for f in range(n_folds):
            m = fold_ids == f
            if not m.any() or m.all():
                continue
            share = pd.Series(bin_index[m]).value_counts(normalize=True)
            keys = sorted(set(global_share.index) | set(share.index))
            tv = float(sum(abs(float(global_share.get(k, 0.0)) - float(share.get(k, 0.0))) for k in keys))
            score = tv
            if params_b is not None:
                pb = np.asarray(params_b, dtype=np.float64)
                score += 0.25 * abs(np.log10(max(np.median(pb[m]), 1e-9)) - np.log10(max(np.median(pb), 1e-9)))
            if score < best_score:
                best_score, best_fold = score, f
        chosen = int(best_fold)
    else:
        chosen = int(val_fold)

    val_mask = fold_ids == chosen
    if val_mask.all() or (~val_mask).all():
        chosen = 0
        val_mask = fold_ids == chosen

    # 把选中的一折编号重排为 0，其余保持；方便后续直接按 fold==0 取验证集
    if chosen != 0:
        remap = fold_ids.copy()
        remap[fold_ids == chosen] = 0
        remap[fold_ids == 0] = chosen
        fold_ids = remap
        model_info["fold"] = model_info["fold"].replace({chosen: 0, 0: chosen})
    return fold_ids, val_mask, model_info, n_folds