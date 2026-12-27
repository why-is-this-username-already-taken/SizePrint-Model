#!/usr/bin/env python3
"""只重做 V7 的分层分组切分，不重新预分词；适用于远程已有 tokenized_v7 缓存。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from dataset import get_bin_index  # noqa: E402
from split_v7 import make_train_val_split  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(HERE / "cache" / "tokenized_v7"))
    ap.add_argument("--config", default=str(HERE / "config.json"))
    args = ap.parse_args()
    data_dir = Path(args.data_dir)
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    tc = cfg["train"]
    with open(data_dir / "models.txt", encoding="utf-8") as f:
        models = [line.rstrip("\n") for line in f]
    params_b = np.load(data_dir / "params_b.npy").astype(np.float64)
    assert len(models) == len(params_b)
    bin_index = np.array([get_bin_index(np.log10(max(x, 1e-9))) for x in params_b], dtype=np.int64)
    fold_ids, val_mask, model_info, n_folds = make_train_val_split(
        models, bin_index, params_b,
        val_ratio=float(tc.get("val_ratio", 0.1)), seed=int(tc["seed"]), val_fold=None,
    )
    train_idx = np.where(~val_mask)[0]
    val_idx = np.where(val_mask)[0]
    val_models = set(models[i] for i in val_idx.tolist())
    np.save(data_dir / "fold_ids.npy", fold_ids)
    np.save(data_dir / "train_idx.npy", train_idx)
    np.save(data_dir / "val_idx.npy", val_idx)
    model_info.to_csv(data_dir / "model_folds.csv", index=False)

    n_tr = max(1, len(train_idx)); n_va = max(1, len(val_idx))
    train_share = {str(int(b)): round(float(c) / n_tr, 4) for b, c in zip(*np.unique(bin_index[train_idx], return_counts=True))}
    val_share = {str(int(b)): round(float(c) / n_va, 4) for b, c in zip(*np.unique(bin_index[val_idx], return_counts=True))}
    stats_path = data_dir / "stats.json"
    stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {}
    stats.update({
        "rows": int(len(models)),
        "unique_models": int(len(set(models))),
        "n_folds": int(n_folds),
        "split": "stratified_by_param_bin_group_by_model",
        "train_rows": int(len(train_idx)),
        "val_rows": int(len(val_idx)),
        "val_models": sorted(val_models),
        "train_params_median_b": float(np.median(params_b[train_idx])),
        "val_params_median_b": float(np.median(params_b[val_idx])),
        "train_params_mean_b": float(np.mean(params_b[train_idx])),
        "val_params_mean_b": float(np.mean(params_b[val_idx])),
        "train_bin_row_share": train_share,
        "val_bin_row_share": val_share,
    })
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: stats[k] for k in (
        "rows", "unique_models", "train_rows", "val_rows", "train_params_median_b",
        "val_params_median_b", "train_params_mean_b", "val_params_mean_b",
        "train_bin_row_share", "val_bin_row_share",
    )}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()