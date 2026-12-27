#!/usr/bin/env python3
"""把全量缓存的训练行一半换成中心窗口，验证行保持原头尾窗口，生成混合训练缓存。"""
from __future__ import annotations
import argparse, shutil
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True)
ap.add_argument("--alt", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()
base, alt, out = Path(args.base), Path(args.alt), Path(args.out)
out.mkdir(parents=True, exist_ok=True)
for f in base.iterdir():
    if f.name in ("head_ids.bin", "tail_ids.bin", "head_lengths.npy", "tail_lengths.npy"):
        continue
    if f.is_file():
        shutil.copy2(f, out / f.name)

def load_ids(root):
    h = np.memmap(root / "head_ids.bin", dtype=np.uint16, mode="r")
    t = np.memmap(root / "tail_ids.bin", dtype=np.uint16, mode="r")
    hl = np.load(root / "head_lengths.npy"); tl = np.load(root / "tail_lengths.npy")
    return h, t, hl, tl, np.r_[0, np.cumsum(hl)], np.r_[0, np.cumsum(tl)]
bh, bt, bhl, btl, bho, bto = load_ids(base)
ah, at, ahl, atl, aho, ato = load_ids(alt)
train_idx = set(int(x) for x in np.load(base / "train_idx.npy").tolist())
n = len(bhl); assert len(ahl) == n
nhl = np.empty(n, dtype=np.int32); ntl = np.empty(n, dtype=np.int32); alt_n = 0
with open(out / "head_ids.bin", "wb") as fh, open(out / "tail_ids.bin", "wb") as ft:
    for i in range(n):
        use_alt = (i in train_idx) and ((((i * 2654435761) >> 7) & 1) == 0)
        if use_alt:
            fh.write(ah[aho[i]:aho[i+1]].tobytes()); ft.write(at[ato[i]:ato[i+1]].tobytes())
            nhl[i] = ahl[i]; ntl[i] = atl[i]; alt_n += 1
        else:
            fh.write(bh[bho[i]:bho[i+1]].tobytes()); ft.write(bt[bto[i]:bto[i+1]].tobytes())
            nhl[i] = bhl[i]; ntl[i] = btl[i]
np.save(out / "head_lengths.npy", nhl); np.save(out / "tail_lengths.npy", ntl)
print("wrote", out, "rows", n, "alt train rows", alt_n, flush=True)
