#!/usr/bin/env python3
"""从现有 V8 缓存复制一份，仅替换 head/tail token 为整段回答的另一个 700 字窗口，用于窗口实验。"""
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
ap.add_argument("--max-chars", type=int, default=700)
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
texts = pq.read_table(args.pairs, columns=["text"]).column("text").to_pylist()
n = len(texts)
head_flat, tail_flat, hl, tl = [], [], [], []
for text in texts:
    s = tok.normalize(text)
    L = len(s)
    W = args.max_chars
    if L <= W:
        sub = s
    elif args.mode == "head":
        sub = s[:W]
    elif args.mode == "tail":
        sub = s[-W:]
    else:
        mid = L // 2
        start = max(0, mid - W // 2)
        sub = s[start:start + W]
    if L > W:
        cps = [ord(ch) for ch in sub]
        h, _ = tok._encode_range(cps, 0, min(500, len(cps)))
        t, _ = tok._encode_range(cps, max(0, len(cps) - 200), len(cps))
    else:
        enc = tok.encode_window(sub)
        h, t = enc["head_ids"], enc["tail_ids"]
    hl.append(len(h)); tl.append(len(t)); head_flat.extend(h); tail_flat.extend(t)
np.asarray(head_flat, dtype=np.uint16).tofile(out / "head_ids.bin")
np.asarray(tail_flat, dtype=np.uint16).tofile(out / "tail_ids.bin")
np.save(out / "head_lengths.npy", np.asarray(hl, dtype=np.int32))
np.save(out / "tail_lengths.npy", np.asarray(tl, dtype=np.int32))
print("wrote", out, "rows", n, "head tokens", len(head_flat), "tail tokens", len(tail_flat))
