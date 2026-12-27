#!/usr/bin/env python3
"""为任意窗口大小构建另一窗口缓存：流式读取 parquet，避免整表进内存。"""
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
ap.add_argument("--out", required=True)
ap.add_argument("--mode", choices=["center", "head", "tail"], default="center")
ap.add_argument("--vocab", default=str(HERE.parent / "token_vocab_v6.json"))
ap.add_argument("--max-chars", type=int, default=1500)
ap.add_argument("--head-chars", type=int, default=1000)
ap.add_argument("--tail-chars", type=int, default=500)
ap.add_argument("--batch-rows", type=int, default=2000)
args = ap.parse_args()
src, out = Path(args.cache), Path(args.out)
out.mkdir(parents=True, exist_ok=True)
for f in src.iterdir():
    if f.name in ("head_ids.bin", "tail_ids.bin", "head_lengths.npy", "tail_lengths.npy"):
        continue
    if f.is_file():
        dst = out / f.name
        if not dst.exists() or dst.stat().st_size != f.stat().st_size:
            shutil.copy2(f, dst)

tok = VocabV6Tokenizer(args.vocab)
W = args.max_chars
hl, tl = [], []
with open(out / "head_ids.bin", "wb") as fh, open(out / "tail_ids.bin", "wb") as ft:
    pf = pq.ParquetFile(args.pairs)
    done = 0
    for batch in pf.iter_batches(batch_size=args.batch_rows, columns=["text"]):
        for text in batch.column("text").to_pylist():
            s = tok.normalize(text)
            L = len(s)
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
                h, _ = tok._encode_range(cps, 0, min(args.head_chars, len(cps)))
                t, _ = tok._encode_range(cps, max(0, len(cps) - args.tail_chars), len(cps))
            else:
                enc = tok.encode_window(sub)
                h, t = enc["head_ids"], enc["tail_ids"]
            hl.append(len(h)); tl.append(len(t))
            fh.write(np.asarray(h, dtype=np.uint16).tobytes())
            ft.write(np.asarray(t, dtype=np.uint16).tobytes())
            done += 1
        print(f"[win_v2] {done} rows", flush=True)
np.save(out / "head_lengths.npy", np.asarray(hl, dtype=np.int32))
np.save(out / "tail_lengths.npy", np.asarray(tl, dtype=np.int32))
print("wrote", out, "rows", done, "head tokens", sum(hl), "tail tokens", sum(tl), flush=True)
