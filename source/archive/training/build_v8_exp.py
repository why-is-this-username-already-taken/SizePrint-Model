#!/usr/bin/env python3
"""从全量 train_pairs.parquet 构建固定的 V8 实验小样本（按官方模型切分采样）。

输出：
  cache/exp_v8_pairs.parquet      采样后的原始行
  cache/exp_v8_split/             供 pretokenize_v8.py 复用的 train_idx / val_idx
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
KEEP = [
    "dataset_id", "model", "text", "params_b", "target_log10", "sigma",
    "weight", "bin_index", "confidence",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(HERE / "cache" / "train_pairs.parquet"))
    ap.add_argument("--out", default=str(HERE / "cache" / "exp_v8_pairs.parquet"))
    ap.add_argument("--split-out", default=str(HERE / "cache" / "exp_v8_split"))
    ap.add_argument("--train-per-model", type=int, default=25)
    ap.add_argument("--val-per-model", type=int, default=30)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    cache = Path(args.cache)
    out = Path(args.out)
    split_out = Path(args.split_out)
    split_out.mkdir(parents=True, exist_ok=True)

    pf = pq.ParquetFile(str(cache))
    meta = pf.read(columns=["model"]).to_pandas()
    models_all = meta["model"].astype(str).to_numpy()
    train_idx_full = np.load(HERE / "cache" / "stratified_split" / "train_idx.npy")
    val_idx_full = np.load(HERE / "cache" / "stratified_split" / "val_idx.npy")

    rng = np.random.default_rng(args.seed)

    def select(idx_full, per_model):
        by_model = {}
        for i in idx_full.tolist():
            by_model.setdefault(models_all[i], []).append(i)
        picked = []
        for model in sorted(by_model):
            rows = np.asarray(by_model[model], dtype=np.int64)
            take = min(per_model, len(rows))
            chosen = rng.choice(rows, size=take, replace=False)
            picked.extend(sorted(chosen.tolist()))
        return picked

    train_pick = select(train_idx_full, args.train_per_model)
    val_pick = select(val_idx_full, args.val_per_model)
    # 交错排列避免同一模型的行在文件里完全连续
    rng.shuffle(train_pick)
    rng.shuffle(val_pick)
    selected = train_pick + val_pick
    selected_set = set(selected)
    row_to_new = {old: new for new, old in enumerate(selected)}

    print(f"selected train={len(train_pick)} val={len(val_pick)} rows={len(selected)}", flush=True)

    tables = []
    seen = 0
    for batch in pf.iter_batches(batch_size=4000, columns=KEEP):
        n = batch.num_rows
        keep_local = [i for i in range(n) if (seen + i) in selected_set]
        if keep_local:
            tables.append(pa.Table.from_batches([batch.take(pa.array(keep_local, type=pa.int64()))]))
        seen += n
    table = pa.concat_tables(tables)
    # 按 selected 顺序重排
    order = np.array([row_to_new[i] for i in sorted(selected_set)], dtype=np.int64)
    # table 行顺序是原始 parquet 顺序；先建立原始行到 table 行的映射
    sorted_sel = sorted(selected_set)
    pos = {old: j for j, old in enumerate(sorted_sel)}
    perm = np.array([pos[old] for old in selected], dtype=np.int64)
    table = table.take(pa.array(perm, type=pa.int64()))
    pq.write_table(table, out)

    train_idx = np.arange(len(train_pick), dtype=np.int64)
    val_idx = np.arange(len(train_pick), len(selected), dtype=np.int64)
    fold_ids = np.zeros(len(selected), dtype=np.int64)
    fold_ids[val_idx] = 1
    np.save(split_out / "train_idx.npy", train_idx)
    np.save(split_out / "val_idx.npy", val_idx)
    np.save(split_out / "fold_ids.npy", fold_ids)

    df_m = table.select(["model"]).to_pandas()
    stats = {
        "train_rows": int(len(train_idx)),
        "val_rows": int(len(val_idx)),
        "train_models": int(df_m.iloc[train_idx]["model"].nunique()),
        "val_models": sorted(df_m.iloc[val_idx]["model"].unique().tolist()),
    }
    (split_out / "split_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)
    print("saved", out, flush=True)


if __name__ == "__main__":
    main()