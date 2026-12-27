#!/usr/bin/env python3
"""按已选行号流式读取原始 parquet，为紧凑缓存生成另一个 700 字窗口的 head/tail token。"""
from __future__ import annotations
import argparse, multiprocessing as mp, sys, time
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from tokenizer import VocabV6Tokenizer

_TOK = None
_MODE = "center"; _W = 700

def _init(vocab, mode, max_chars):
    global _TOK, _MODE, _W
    _TOK = VocabV6Tokenizer(vocab); _MODE = mode; _W = max_chars

def _encode_chunk(texts):
    tok = _TOK; W = _W; mode = _MODE
    head_flat, tail_flat, hl, tl = [], [], [], []
    for text in texts:
        s = tok.normalize(text); L = len(s)
        if L <= W:
            sub = s
        elif mode == "head":
            sub = s[:W]
        elif mode == "tail":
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
    return np.asarray(head_flat, dtype=np.uint16).tobytes(), np.asarray(tail_flat, dtype=np.uint16).tobytes(), np.asarray(hl, dtype=np.int32), np.asarray(tl, dtype=np.int32)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--selected-rows", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=["center", "head", "tail"], default="center")
    ap.add_argument("--vocab", default=str(HERE.parent / "token_vocab_v6.json"))
    ap.add_argument("--max-chars", type=int, default=700)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    src, out = Path(args.cache), Path(args.out); out.mkdir(parents=True, exist_ok=True)
    sel = np.load(args.selected_rows).astype(np.int64)
    sel_set = set(int(x) for x in sel.tolist())
    for name in ["struct_num.npy", "format_ids.npy", "language_ids.npy", "length_ids.npy", "dataset_ids.npy",
                 "target_log10.npy", "fine_soft_bins.npy", "weight.npy", "params_b.npy", "bin_index.npy",
                 "family_ids.npy", "train_idx.npy", "val_idx.npy", "models.txt"]:
        p = src / name
        if p.exists():
            dst = out / name
            if not dst.exists():
                import shutil; shutil.copy2(p, dst)
    pf = pq.ParquetFile(args.pairs)
    written = 0; t0 = time.time()
    ctx = mp.get_context("fork")
    def text_chunks():
        base = 0; cur = []
        for b in pf.iter_batches(batch_size=2000, columns=["text"]):
            rows = b.column("text").to_pylist()
            for i, text in enumerate(rows):
                if base + i in sel_set:
                    cur.append(text)
                    if len(cur) >= 1000:
                        yield cur; cur = []
            base += len(rows)
        if cur:
            yield cur
    with open(out / "head_ids.bin", "wb") as fh, open(out / "tail_ids.bin", "wb") as ft, \
         ctx.Pool(args.workers, initializer=_init, initargs=(args.vocab, args.mode, args.max_chars)) as pool:
        hl_parts, tl_parts = [], []
        for hb, tb, hlen, tlen in pool.imap(_encode_chunk, text_chunks(), chunksize=1):
            fh.write(hb); ft.write(tb); hl_parts.append(hlen); tl_parts.append(tlen)
            written += len(hlen)
            if written % 40000 < 1000:
                print(f"[win] {written}/{len(sel)} {time.time()-t0:.0f}s", flush=True)
    np.save(out / "head_lengths.npy", np.concatenate(hl_parts))
    np.save(out / "tail_lengths.npy", np.concatenate(tl_parts))
    print("done", out, "rows", written, "elapsed", round(time.time()-t0,1), flush=True)

if __name__ == "__main__":
    main()
