#!/usr/bin/env python3
"""把旧网页里的 hashed char_wb 2-4g + Ridge 特征基线放到 V7 的新分层验证集上重评。"""
from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
BACKUP = HERE / "web_export" / "baseline_SizePrint.html"
VAL_PRED = HERE / "checkpoints_tune_hub3" / "val_predictions.parquet"
VAL_IDX = HERE / "cache" / "stratified_split" / "val_idx.npy"
PAIRS = HERE / "cache" / "train_pairs.parquet"


def load_ridge_model():
    html = BACKUP.read_text(encoding="utf-8")
    m = re.search(r'<script id="model-data" type="application/json">(.*?)</script>', html, re.S)
    d = json.loads(m.group(1))
    return d["intercept"], np.asarray(d["coef"], dtype=np.float64), d["dims"]


def fnv1a_utf8(s: str, dims: int) -> int:
    h = 2166136261
    for b in s.encode("utf-8"):
        h ^= b
        h = (h * 16777619) & 0xFFFFFFFF
    return h % dims


def evaluate_ridge(texts, true_b, models):
    intercept, coef, dims = load_ridge_model()
    word_cache = {}

    def hashes_for_word(word):
        hs = word_cache.get(word)
        if hs is not None:
            return hs
        w = " " + word + " "
        wl = len(w)
        hs = []
        for n in range(2, 5):
            if wl < n:
                hs.append(fnv1a_utf8(w[:n], dims))
                break
            for off in range(0, wl - n + 1):
                hs.append(fnv1a_utf8(w[off:off + n], dims))
        word_cache[word] = hs
        return hs

    preds = np.empty(len(texts), dtype=np.float64)
    t0 = time.time()
    for i, text in enumerate(texts):
        # 与旧网页 JS 完全同口径
        t = text.strip()
        chars = list(t)
        if len(chars) > 700:
            doc_text = "".join(chars[:500]) + "\n" + "".join(chars[-200:])
        else:
            doc_text = "".join(chars)
        doc_text = " ".join(doc_text.lower().split())
        counts = {}
        for word in doc_text.split(" "):
            if not word:
                continue
            for idx in hashes_for_word(word):
                counts[idx] = counts.get(idx, 0) + 1
        entries = [(idx, 1.0 + math.log(c)) for idx, c in counts.items()]
        norm = math.sqrt(sum(v * v for _, v in entries)) or 1.0
        score = intercept
        for idx, v in entries:
            score += (v / norm) * coef[idx]
        preds[i] = 10.0 ** score
        if (i + 1) % 10000 == 0:
            print(f"  ridge {i+1}/{len(texts)} {time.time()-t0:.1f}s cache={len(word_cache)}", flush=True)

    true_b = np.asarray(true_b, dtype=np.float64)
    err = np.abs(np.log10(preds) - np.log10(true_b))
    factor = 10.0 ** err
    pred_log = np.log10(np.clip(preds, 1e-9, None))
    true_log = np.log10(true_b)
    rho = float(pd.Series(pred_log).rank().corr(pd.Series(true_log).rank()))
    overall = {
        "rows": int(len(true_b)),
        "mae_log10": float(err.mean()),
        "median_factor_error": float(np.median(factor)),
        "mean_factor_error": float(factor.mean()),
        "p90_factor_error": float(np.percentile(factor, 90)),
        "within_1_5x": float((factor <= 1.5).mean()),
        "within_2x": float((factor <= 2.0).mean()),
        "within_5x": float((factor <= 5.0).mean()),
        "spearman_log10": rho,
        "pred_b_median": float(np.median(preds)),
        "true_b_median": float(np.median(true_b)),
        "pred_log10_std": float(np.std(pred_log)),
    }
    df = pd.DataFrame({"model": models, "params_b": true_b, "pred_b": preds})
    per_model = []
    for name, g in df.groupby("model"):
        e = np.abs(np.log10(g["pred_b"].to_numpy()) - np.log10(g["params_b"].to_numpy()))
        f = 10.0 ** e
        per_model.append({"model": name, "rows": int(len(g)), "mae_log10": float(e.mean()),
                          "median_factor_error": float(np.median(f)), "within_2x": float((f <= 2).mean())})
    macro = {
        "models": len(per_model),
        "macro_model_mae_log10": float(np.mean([m["mae_log10"] for m in per_model])),
        "macro_model_median_factor_error": float(np.mean([m["median_factor_error"] for m in per_model])),
        "macro_model_within_2x": float(np.mean([m["within_2x"] for m in per_model])),
    }
    return overall, macro, df


def main():
    t0 = time.time()
    val_idx = np.load(VAL_IDX)
    vp = pd.read_parquet(VAL_PRED)
    vp = vp.sort_values("row_index").reset_index(drop=True)
    assert np.array_equal(vp["row_index"].to_numpy(), val_idx), "val_predictions 与 val_idx 不一致"
    models = vp["model"].astype(str).to_numpy()
    true_b = vp["params_b"].to_numpy(dtype=np.float64)

    texts = []
    pf = pq.ParquetFile(str(PAIRS))
    offset = 0
    wanted_ptr = 0
    for batch in pf.iter_batches(batch_size=4000, columns=["text"]):
        col = batch.column(0).to_pylist()
        n = len(col)
        lo, hi = offset, offset + n
        while wanted_ptr < len(val_idx) and val_idx[wanted_ptr] < lo:
            wanted_ptr += 1
        p = wanted_ptr
        while p < len(val_idx) and val_idx[p] < hi:
            idx = int(val_idx[p])
            texts.append(col[idx - lo] or "")
            p += 1
        wanted_ptr = p
        offset = hi
        if wanted_ptr >= len(val_idx) and len(texts) >= len(val_idx):
            break
    print("loaded texts", len(texts), "in", round(time.time() - t0, 1), "s", flush=True)
    assert len(texts) == len(val_idx)
    overall, macro, df = evaluate_ridge(texts, true_b, models)
    df.insert(0, "row_index", val_idx)
    out = {"checkpoint": "old_size_print_ridge_2048_from_baseline_html", "split": "stratified_model_holdout_val",
           "n_train_reported_in_old_web": 50000, "val_rows": int(len(val_idx)),
           **overall, **macro}
    (HERE / "baseline_ridge_eval_val.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    df.to_parquet(HERE / "baseline_ridge_val_predictions.parquet", index=False)
    print(json.dumps(out, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()