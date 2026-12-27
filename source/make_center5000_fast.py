#!/usr/bin/env python3
"""构建 5000 窗口中心窗口缓存：<=5000 字的行直接复用基础缓存 token，只重算更长文本。"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from tokenizer import VocabV6Tokenizer

SRC = HERE / "cache" / "tokenized_v15_5000"
OUT = HERE / "cache" / "tokenized_v15_5000_center"
PAIRS = HERE / "cache" / "train_pairs_prompt.parquet"
VOCAB = HERE.parent / "token_vocab_v6_ctx5000.json"
W, Hc, Tc = 5000, 3000, 2000

OUT.mkdir(parents=True, exist_ok=True)
for f in SRC.iterdir():
    if f.name in ("head_ids.bin", "tail_ids.bin", "head_lengths.npy", "tail_lengths.npy"):
        continue
    dst = OUT / f.name
    if not dst.exists() or dst.stat().st_size != f.stat().st_size:
        dst.write_bytes(f.read_bytes())

base_h = np.memmap(SRC / "head_ids.bin", dtype=np.uint16, mode="r")
base_t = np.memmap(SRC / "tail_ids.bin", dtype=np.uint16, mode="r")
bhl = np.load(SRC / "head_lengths.npy"); btl = np.load(SRC / "tail_lengths.npy")
bho = np.r_[0, np.cumsum(bhl)]; bto = np.r_[0, np.cumsum(btl)]
tok = VocabV6Tokenizer(str(VOCAB))
hl, tl = [], []
done = long_n = 0
with open(OUT / "head_ids.bin", "wb") as fh, open(OUT / "tail_ids.bin", "wb") as ft:
    for batch in pq.ParquetFile(str(PAIRS)).iter_batches(batch_size=2000, columns=["text"]):
        for text in batch.column("text").to_pylist():
            i = done
            s = tok.normalize(text); L = len(s)
            if L <= W:
                fh.write(base_h[bho[i]:bho[i+1]].tobytes())
                ft.write(base_t[bto[i]:bto[i+1]].tobytes())
                hl.append(int(bhl[i])); tl.append(int(btl[i]))
            else:
                long_n += 1
                mid = L // 2; start = max(0, mid - W // 2); sub = s[start:start + W]
                cps = [ord(ch) for ch in sub]
                h, _ = tok._encode_range(cps, 0, min(Hc, len(cps)))
                t, _ = tok._encode_range(cps, max(0, len(cps) - Tc), len(cps))
                fh.write(np.asarray(h, dtype=np.uint16).tobytes())
                ft.write(np.asarray(t, dtype=np.uint16).tobytes())
                hl.append(len(h)); tl.append(len(t))
            done += 1
        print(f"[center5000] {done} rows, long={long_n}", flush=True)
np.save(OUT / "head_lengths.npy", np.asarray(hl, dtype=np.int32))
np.save(OUT / "tail_lengths.npy", np.asarray(tl, dtype=np.int32))
print("wrote", OUT, "rows", done, "long", long_n, "head tokens", sum(hl), "tail tokens", sum(tl), flush=True)
