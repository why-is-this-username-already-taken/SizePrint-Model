#!/usr/bin/env python3
"""预分词并构建 SizePrint V8 缓存：修好的组合词分词 + 60 维结构特征 + 60 细档软标签。

输出目录默认 cache/tokenized_v8，并复用 V7 的分层分组切分索引，保证
与 V7 在同一验证集（73,023 条 / 32 个未见模型）上可直接比较。
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from dataset import (  # noqa: E402
    detect_format_class,
    detect_language_class,
    get_bin_index,
    length_class,
)
from features_v8 import fine_soft_bins, build_numeric_struct_v8  # noqa: E402
from split_v7 import make_train_val_split  # noqa: E402
from tokenizer import VocabV6Tokenizer  # noqa: E402

_TOKENIZER = None
_VOCAB = str(HERE.parent / "token_vocab_v6.json")

KEEP_COLUMNS = [
    "dataset_id", "model", "text", "params_b", "target_log10", "sigma",
    "weight", "bin_index", "confidence",
]


def _init_worker(vocab_path: str):
    global _TOKENIZER
    _TOKENIZER = VocabV6Tokenizer(vocab_path)


def _process_batch(rows):
    global _TOKENIZER
    tok = _TOKENIZER
    head_flat = []
    tail_flat = []
    n = len(rows)
    head_lens = np.empty(n, dtype=np.int32)
    tail_lens = np.empty(n, dtype=np.int32)
    struct = np.empty((n, 60), dtype=np.float32)
    fmt = np.empty(n, dtype=np.uint8)
    lang = np.empty(n, dtype=np.uint8)
    length = np.empty(n, dtype=np.uint8)
    dataset = np.empty(n, dtype=np.uint8)
    target = np.empty(n, dtype=np.float32)
    fine = np.empty((n, 60), dtype=np.float32)
    weight = np.empty(n, dtype=np.float32)
    params_b = np.empty(n, dtype=np.float32)
    bin_index = np.empty(n, dtype=np.int64)
    models = []

    for i, row in enumerate(rows):
        text = row["text"]
        enc = tok.encode_window(text)
        norm = enc["text_norm"]
        h = enc["head_ids"]
        t = enc["tail_ids"]
        head_lens[i] = len(h)
        tail_lens[i] = len(t)
        head_flat.extend(h)
        tail_flat.extend(t)
        struct[i] = build_numeric_struct_v8(norm, enc)
        fmt[i] = detect_format_class(norm)
        lang[i] = detect_language_class(norm)
        length[i] = length_class(int(enc["total_chars"]))
        dataset[i] = int(row.get("dataset_id", 0))
        tl = float(row["target_log10"])
        target[i] = tl
        sigma = float(row.get("sigma") or 0.0)
        fine[i] = fine_soft_bins(tl, sigma)
        weight[i] = float(row["weight"])
        params_b[i] = float(row["params_b"])
        bin_index[i] = int(row["bin_index"])
        models.append(str(row["model"]))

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
        "fine": fine,
        "weight": weight,
        "params_b": params_b,
        "bin_index": bin_index,
        "models": models,
    }


def _copy_or_make_split(out: Path, old_data_dir: Path, models, params_b, cfg: dict):
    tc = cfg["train"]
    candidates = [
        old_data_dir,
        HERE / "cache" / "stratified_split",
    ]
    copied = False
    for cand in candidates:
        if (cand / "train_idx.npy").exists() and (cand / "val_idx.npy").exists() and (cand / "fold_ids.npy").exists():
            train_idx = np.load(cand / "train_idx.npy")
            val_idx = np.load(cand / "val_idx.npy")
            fold_ids = np.load(cand / "fold_ids.npy")
            if len(fold_ids) == len(models):
                np.save(out / "train_idx.npy", train_idx)
                np.save(out / "val_idx.npy", val_idx)
                np.save(out / "fold_ids.npy", fold_ids)
                mf = cand / "model_folds.csv"
                if mf.exists():
                    (out / "model_folds.csv").write_bytes(mf.read_bytes())
                print(f"[split] copied from {cand}", flush=True)
                copied = True
                break
    if not copied:
        bin_index = np.array([get_bin_index(np.log10(max(x, 1e-9))) for x in params_b], dtype=np.int64)
        fold_ids, val_mask, model_info, n_folds = make_train_val_split(
            models, bin_index, params_b,
            val_ratio=float(tc.get("val_ratio", 0.1)), seed=int(tc["seed"]), val_fold=None,
        )
        train_idx = np.where(~val_mask)[0]
        val_idx = np.where(val_mask)[0]
        np.save(out / "fold_ids.npy", fold_ids)
        np.save(out / "train_idx.npy", train_idx)
        np.save(out / "val_idx.npy", val_idx)
        model_info.to_csv(out / "model_folds.csv", index=False)
        print("[split] recomputed", flush=True)
    val_models = set(models[i] for i in val_idx.tolist())
    return train_idx, val_idx, val_models


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(HERE / "cache" / "train_pairs.parquet"))
    ap.add_argument("--out", default=str(HERE / "cache" / "tokenized_v8"))
    ap.add_argument("--old-data-dir", default=str(HERE / "cache" / "tokenized_v7"))
    ap.add_argument("--config", default=str(HERE / "config.json"))
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--batch-rows", type=int, default=2000)
    ap.add_argument("--limit", type=int, default=0, help="仅用于测试，0=全量")
    ap.add_argument("--row-indices", default="", help="可选：仅分词这些原始行号，输出紧凑缓存")
    ap.add_argument("--vocab", default="", help="可选：指定词表文件（默认取配置里的 vocab_file）")
    args = ap.parse_args()

    cfg_for_vocab = json.loads(Path(args.config).read_text(encoding="utf-8"))
    vocab_path = args.vocab or str((Path(args.config).resolve().parent / cfg_for_vocab["vocab_file"]).resolve())
    print("vocab:", vocab_path, flush=True)
    cache = Path(args.cache)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pf = pq.ParquetFile(str(cache))
    total_rows = pf.metadata.num_rows
    if args.limit and args.limit < total_rows:
        total_rows = args.limit
    selected = None
    selected_set = None
    if args.row_indices:
        selected = np.load(args.row_indices).astype(np.int64)
        selected = np.unique(selected)
        selected_set = set(int(x) for x in selected.tolist())
        total_rows = len(selected)
    print(f"rows={total_rows} workers={args.workers}" + (" selected" if args.row_indices else ""), flush=True)

    def batches():
        if selected_set is not None:
            base = 0
            for batch in pf.iter_batches(batch_size=args.batch_rows, columns=KEEP_COLUMNS):
                rows = batch.to_pylist()
                picked = [row for i, row in enumerate(rows) if base + i in selected_set]
                base += len(rows)
                if picked:
                    yield picked
            return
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
        parts_fine = []
        parts_weight = []
        parts_params = []
        parts_bin = []

        t0 = time.time()
        done = 0
        ctx = mp.get_context("fork")
        with ctx.Pool(processes=args.workers, initializer=_init_worker, initargs=(vocab_path,)) as pool:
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
                parts_fine.append(res["fine"])
                parts_weight.append(res["weight"])
                parts_params.append(res["params_b"])
                parts_bin.append(res["bin_index"])
                done += len(res["models"])
                if done % 20000 == 0 or done == total_rows:
                    el = time.time() - t0
                    print(f"[pretok_v8] {done}/{total_rows} {el:.1f}s ({(done/max(el,1e-6)):.0f} rows/s)", flush=True)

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
    np.save(out / "fine_soft_bins.npy", np.concatenate(parts_fine))
    np.save(out / "weight.npy", np.concatenate(parts_weight))
    np.save(out / "params_b.npy", np.concatenate(parts_params))
    np.save(out / "bin_index.npy", np.concatenate(parts_bin))

    with open(out / "models.txt", encoding="utf-8") as f:
        models = [line.rstrip("\n") for line in f]
    assert len(models) == total_rows
    params_b = np.concatenate(parts_params).astype(np.float64)
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if selected is not None:
        old_dir = Path(args.old_data_dir)
        full_train = np.load(old_dir / "train_idx.npy")
        full_val = np.load(old_dir / "val_idx.npy")
        pos = {int(orig): i for i, orig in enumerate(selected.tolist())}
        train_idx = np.array([pos[int(i)] for i in full_train if int(i) in pos], dtype=np.int64)
        val_idx = np.array([pos[int(i)] for i in full_val if int(i) in pos], dtype=np.int64)
        val_models = set(models[i] for i in val_idx.tolist())
        np.save(out / "train_idx.npy", train_idx)
        np.save(out / "val_idx.npy", val_idx)
        print(f"[subset split] train={len(train_idx)} val={len(val_idx)} val_models={len(val_models)}", flush=True)
    else:
        train_idx, val_idx, val_models = _copy_or_make_split(out, Path(args.old_data_dir), models, params_b, cfg)

    bin_index = np.concatenate(parts_bin).astype(np.int64)
    n_tr = max(1, len(train_idx)); n_va = max(1, len(val_idx))
    train_share = {str(int(b)): round(float(c) / n_tr, 4) for b, c in zip(*np.unique(bin_index[train_idx], return_counts=True))}
    val_share = {str(int(b)): round(float(c) / n_va, 4) for b, c in zip(*np.unique(bin_index[val_idx], return_counts=True))}
    fine = np.concatenate(parts_fine)
    stats = {
        "rows": int(total_rows),
        "unique_models": int(len(set(models))),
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
        "head_tokens": int(head_lens.sum()),
        "tail_tokens": int(tail_lens.sum()),
        "max_head_len": int(head_lens.max()),
        "max_tail_len": int(tail_lens.max()),
        "fine_bins": 60,
        "numeric_struct_dim": 60,
        "fine_soft_sum_mean": float(fine.sum(axis=1).mean()),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print("done", json.dumps(stats, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()