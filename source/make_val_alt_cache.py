#!/usr/bin/env python3
"""为已抽样的 V8 缓存构建“验证集专用”的另一个 700 字窗口缓存（训练行不动）。"""
from __future__ import annotations
import argparse, shutil, sys
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from tokenizer import VocabV6Tokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--cache", required=True)
ap.add_argument("--pairs", required=True)
ap.add_argument("--selected-rows", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--mode", choices=["center", "head", "tail"], default="center")
ap.add_argument("--vocab", default=str(HERE.parent / "token_vocab_v6.json"))
ap.add_argument("--max-chars", type=int, default=700)
args = ap.parse_args()
src, out = Path(args.cache), Path(args.out); out.mkdir(parents=True, exist_ok=True)
val_idx = np.load(src / "val_idx.npy")
selected = np.load(args.selected_rows)
orig_ids = selected[val_idx]
orig_set = set(int(x) for x in orig_ids.tolist())
text_by_orig = {}
pf = pq.ParquetFile(args.pairs); base = 0
for b in pf.iter_batches(batch_size=2000, columns=["text"]):
    rows = b.column("text").to_pylist()
    for i, text in enumerate(rows):
        if base + i in orig_set:
            text_by_orig[base + i] = text
    base += len(rows)
texts = [text_by_orig[int(i)] for i in orig_ids]
print("extracted", len(texts), "val texts", flush=True)

tok = VocabV6Tokenizer(args.vocab)
head_flat, tail_flat, hl, tl = [], [], [], []
for text in texts:
    s = tok.normalize(text); L = len(s); W = args.max_chars
    if L <= W:
        sub = s
    elif args.mode == "head":
        sub = s[:W]
    elif args.mode == "tail":
        sub = s[-W:]
    else:
        mid = L // 2; start = max(0, mid - W // 2); sub = s[start:start + W]
    if L > W:
        cps = [ord(ch) for ch in sub]
        h, _ = tok._encode_range(cps, 0, min(500, len(cps)))
        t, _ = tok._encode_range(cps, max(0, len(cps) - 200), len(cps))
    else:
        enc = tok.encode_window(sub); h, t = enc["head_ids"], enc["tail_ids"]
    hl.append(len(h)); tl.append(len(t)); head_flat.extend(h); tail_flat.extend(t)
np.asarray(head_flat, dtype=np.uint16).tofile(out / "head_ids.bin")
np.asarray(tail_flat, dtype=np.uint16).tofile(out / "tail_ids.bin")
np.save(out / "head_lengths.npy", np.asarray(hl, dtype=np.int32))
np.save(out / "tail_lengths.npy", np.asarray(tl, dtype=np.int32))
for name in ["struct_num.npy", "format_ids.npy", "language_ids.npy", "length_ids.npy", "dataset_ids.npy",
             "target_log10.npy", "fine_soft_bins.npy", "weight.npy", "params_b.npy", "bin_index.npy"]:
    arr = np.load(src / name)
    np.save(out / name, arr[val_idx])
fam = src / "family_ids.npy"
if fam.exists():
    np.save(out / "family_ids.npy", np.load(fam)[val_idx])
models = [x.rstrip("\n") for x in (src / "models.txt").open(encoding="utf-8")]
(out / "models.txt").write_text("\n".join(models[int(i)] for i in val_idx) + "\n", encoding="utf-8")
np.save(out / "val_idx.npy", np.arange(len(val_idx), dtype=np.int64))
np.save(out / "train_idx.npy", np.array([], dtype=np.int64))
print("wrote", out, "rows", len(hl), "head", len(head_flat), "tail", len(tail_flat), flush=True)
