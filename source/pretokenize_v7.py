#!/usr/bin/env python3
"""把 v7 的 train_pairs.parquet 预分词成 memmap 数组，加速 CPU 训练且不改变模型/标签口径。"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from dataset import get_bin_index, make_sample  # noqa: E402
from split_v7 import make_train_val_split  # noqa: E402
from tokenizer import VocabV6Tokenizer  # noqa: E402

_TOKENIZER = None
_VOCAB = str(HERE.parent / "token_vocab_v6.json")

KEEP_COLUMNS = [
    "dataset_id", "model", "text", "params_b", "target_log10", "confidence",
    "weight", "bin_index", "soft_bins", "u_low", "u_high",
]


def _init_worker(vocab_path: str):
    global _TOKENIZER
    _TOKENIZER = VocabV6Tokenizer(vocab_path)


def _process_batch(rows):
    global _TOKENIZER
    tok = _TOKENIZER
    head_flat = []
    tail_flat = []
    head_lens = np.empty(len(rows), dtype=np.int32)
    tail_lens = np.empty(len(rows), dtype=np.int32)
    struct = np.empty((len(rows), 24), dtype=np.float32)
    fmt = np.empty(len(rows), dtype=np.uint8)
    lang = np.empty(len(rows), dtype=np.uint8)
    length = np.empty(len(rows), dtype=np.uint8)
    dataset = np.empty(len(rows), dtype=np.uint8)
    target = np.empty(len(rows), dtype=np.float32)
    soft = np.empty((len(rows), 12), dtype=np.float32)
    u_low = np.empty(len(rows), dtype=np.float32)
    u_high = np.empty(len(rows), dtype=np.float32)
    weight = np.empty(len(rows), dtype=np.float32)
    params_b = np.empty(len(rows), dtype=np.float32)
    models = []

    for i, row in enumerate(rows):
        sample = make_sample(row["text"], row, tok)
        h = sample["head_ids"]
        t = sample["tail_ids"]
        head_lens[i] = len(h)
        tail_lens[i] = len(t)
        head_flat.extend(h)
        tail_flat.extend(t)
        struct[i] = sample["struct_num"]
        fmt[i] = sample["format_id"]
        lang[i] = sample["language_id"]
        length[i] = sample["length_id"]
        dataset[i] = sample["dataset_id"]
        target[i] = sample["target_log10"]
        soft[i] = sample["soft_bins"]
        u_low[i] = sample["u_low"]
        u_high[i] = sample["u_high"]
        weight[i] = sample["weight"]
        params_b[i] = sample["params_b"]
        models.append(sample["model"])

    return {
        "head": np.asarray(head_flat, dtype=np.uint16).tobytes(),
        "tail": np.asarray(tail_flat, dtype=np.uint16).tobytes(),
        "head_lens": head_lens,
        "tail_lens": tail_lens,
        "struct": struct,
        "fmt": fmt,
        "lang": lang,
        "length": length,
        "dataset": dataset,
        "target": target,
        "soft": soft,
        "u_low": u_low,
        "u_high": u_high,
        "weight": weight,
        "params_b": params_b,
        "models": models,
    }


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(HERE / "cache" / "train_pairs.parquet"))
    ap.add_argument("--out", default=str(HERE / "cache" / "tokenized_v7"))
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--batch-rows", type=int, default=2000)
    ap.add_argument("--limit", type=int, default=0, help="仅用于测试，0=全量")
    args = ap.parse_args()

    cache = Path(args.cache)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    pf = pq.ParquetFile(str(cache))
    total_rows = pf.metadata.num_rows
    if args.limit and args.limit < total_rows:
        total_rows = args.limit
    print(f"rows={total_rows} workers={args.workers}", flush=True)

    def batches():
        seen = 0
        for batch in pf.iter_batches(batch_size=args.batch_rows, columns=KEEP_COLUMNS):
            if seen >= total_rows:
                break
            rows = batch.to_pylist()
            if seen + len(rows) > total_rows:
                rows = rows[: total_rows - seen]
            seen += len(rows)
            yield rows

    head_bin = out / "head_ids.bin"
    tail_bin = out / "tail_ids.bin"
    with open(head_bin, "wb") as fh_head, open(tail_bin, "wb") as fh_tail, open(out / "models.txt", "w", encoding="utf-8") as fh_models:
        parts_lens = []
        parts_struct = []
        parts_fmt = []
        parts_lang = []
        parts_length = []
        parts_dataset = []
        parts_target = []
        parts_soft = []
        parts_u_low = []
        parts_u_high = []
        parts_weight = []
        parts_params = []

        t0 = time.time()
        done = 0
        ctx = mp.get_context("fork")
        with ctx.Pool(processes=args.workers, initializer=_init_worker, initargs=(_VOCAB,)) as pool:
            for res in pool.imap(_process_batch, batches(), chunksize=1):
                fh_head.write(res["head"])
                fh_tail.write(res["tail"])
                fh_models.write("\n".join(res["models"]) + "\n")
                parts_lens.append((res["head_lens"], res["tail_lens"]))
                parts_struct.append(res["struct"])
                parts_fmt.append(res["fmt"])
                parts_lang.append(res["lang"])
                parts_length.append(res["length"])
                parts_dataset.append(res["dataset"])
                parts_target.append(res["target"])
                parts_soft.append(res["soft"])
                parts_u_low.append(res["u_low"])
                parts_u_high.append(res["u_high"])
                parts_weight.append(res["weight"])
                parts_params.append(res["params_b"])
                done += len(res["models"])
                if done % 20000 == 0 or done == total_rows:
                    el = time.time() - t0
                    print(f"[pretok] {done}/{total_rows} {el:.1f}s ({(done/max(el,1e-6)):.0f} rows/s)", flush=True)

    head_lens = np.concatenate([x[0] for x in parts_lens])
    tail_lens = np.concatenate([x[1] for x in parts_lens])
    assert len(head_lens) == total_rows == len(tail_lens)
    np.save(out / "head_lengths.npy", head_lens)
    np.save(out / "tail_lengths.npy", tail_lens)
    np.save(out / "struct_num.npy", np.concatenate(parts_struct))
    np.save(out / "format_ids.npy", np.concatenate(parts_fmt))
    np.save(out / "language_ids.npy", np.concatenate(parts_lang))
    np.save(out / "length_ids.npy", np.concatenate(parts_length))
    np.save(out / "dataset_ids.npy", np.concatenate(parts_dataset))
    np.save(out / "target_log10.npy", np.concatenate(parts_target))
    np.save(out / "soft_bins.npy", np.concatenate(parts_soft))
    np.save(out / "u_low.npy", np.concatenate(parts_u_low))
    np.save(out / "u_high.npy", np.concatenate(parts_u_high))
    np.save(out / "weight.npy", np.concatenate(parts_weight))
    np.save(out / "params_b.npy", np.concatenate(parts_params))

    # 按参数档位分层、按模型分组切分（避免验证集被大模型集中占据）
    cfg = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
    tc = cfg["train"]
    with open(out / "models.txt", encoding="utf-8") as f:
        models = [line.rstrip("\n") for line in f]
    assert len(models) == total_rows
    params_b = np.concatenate(parts_params).astype(np.float64)
    bin_index = np.array([get_bin_index(np.log10(max(x, 1e-9))) for x in params_b], dtype=np.int64)
    fold_ids, val_mask, model_info, n_folds = make_train_val_split(
        models, bin_index, params_b, val_ratio=float(tc.get("val_ratio", 0.1)), seed=int(tc["seed"]), val_fold=None,
    )
    train_idx = np.where(~val_mask)[0]
    val_idx = np.where(val_mask)[0]
    val_models = set(models[i] for i in val_idx.tolist())
    np.save(out / "fold_ids.npy", fold_ids)
    np.save(out / "train_idx.npy", train_idx)
    np.save(out / "val_idx.npy", val_idx)
    model_info.to_csv(out / "model_folds.csv", index=False)

    train_bin_share = {str(int(b)): round(float(v), 4) for b, v in zip(*np.unique(bin_index[train_idx], return_counts=True))}
    val_bin_share = {str(int(b)): round(float(v), 4) for b, v in zip(*np.unique(bin_index[val_idx], return_counts=True))}
    n_tr = max(1, len(train_idx)); n_va = max(1, len(val_idx))
    train_bin_share = {k: round(v / n_tr, 4) for k, v in train_bin_share.items()}
    val_bin_share = {k: round(v / n_va, 4) for k, v in val_bin_share.items()}
    stats = {
        "rows": int(total_rows),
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
        "train_bin_row_share": train_bin_share,
        "val_bin_row_share": val_bin_share,
        "head_tokens": int(head_lens.sum()),
        "tail_tokens": int(tail_lens.sum()),
        "max_head_len": int(head_lens.max()),
        "max_tail_len": int(tail_lens.max()),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print("done", json.dumps(stats, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()