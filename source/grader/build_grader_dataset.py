#!/usr/bin/env python3
"""把 IKP 93 个开源模型 × 1,311 题的（题目, 标准答案, 回答）整理成 v15 判卷头训练缓存。

输入文本格式（英文，回答放最后，确保落进 500 头 + 200 尾的尾窗口）：
    Question: ...
    Answer key: ...
    Response: ...

输出目录结构兼容 tokenized_v8_data.TokenizedV8Dataset，并额外保存判卷标签：
    grader_correct.npy / grader_verdict.npy / model_index.npy / question_index.npy
    models.json / questions.json / meta.json

支持多进程：--workers 32（按模型分块，每块一次返回）
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CORE = HERE.parent / "core"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(CORE))

from tokenizer import VocabV6Tokenizer  # noqa: E402
from features_v8 import build_numeric_struct_v8, fine_soft_bins  # noqa: E402
from dataset import detect_format_class, detect_language_class, length_class, BIN_EDGES_B  # noqa: E402

EXCLUDE = {
    "minimax-m1-think", "hunyuan-a13b", "hunyuan-a13b-think", "hermes-3-405b",
    "ling-2.6-flash", "deepseek-v3.1-nex-n1", "intellect-3-think",
    "nemotron-ultra-253b",
}
VERDICT_CODE = {"WRONG": 0, "CORRECT": 1, "REFUSAL": 2}


def load_ikp(ikp_root: Path):
    summary = json.loads((ikp_root / "data/results/evaluation_summary.json").read_text())
    configs = json.loads((ikp_root / "configs/all_models.json").read_text())["models"]
    clean_ids = sorted(json.loads((ikp_root / "data/probes/clean_mask.json").read_text())["clean_ids"])
    probes = {p["id"]: p for p in json.loads((ikp_root / "data/probes/final_probe_set_v8.json").read_text())}
    models, rows = [], []
    for m in summary:
        name = m["model"]
        if name in EXCLUDE:
            continue
        cfg = configs.get(name, {})
        pb = cfg.get("params_B") or m.get("params_B")
        mtype = cfg.get("type", m.get("type", "unknown"))
        if mtype != "open" or not pb or float(pb) <= 0:
            continue
        d = json.loads((ikp_root / f"data/results/{name}.json").read_text())
        rmap = {r["probe_id"]: r for r in d["results"]}
        models.append({"name": name, "params_B": float(pb)})
        rows.append([rmap.get(pid, {}) for pid in clean_ids])
    return models, rows, clean_ids, probes


def _process_model(task):
    (i, model, mrows, probe_pairs, vocab_path, max_q, max_g) = task
    tok = VocabV6Tokenizer(vocab_path)
    K = len(probe_pairs)
    lp = float(np.log10(model["params_B"]))
    head_flat, tail_flat = [], []
    head_lens = np.zeros(K, dtype=np.int32)
    tail_lens = np.zeros(K, dtype=np.int32)
    struct = np.zeros((K, 60), dtype=np.float32)
    fmt = np.zeros(K, dtype=np.uint8)
    lang = np.zeros(K, dtype=np.uint8)
    length = np.zeros(K, dtype=np.uint8)
    correct = np.zeros(K, dtype=np.int8)
    verdict = np.zeros(K, dtype=np.int8)
    for j in range(K):
        question, gold = probe_pairs[j]
        rec = mrows[j] if j < len(mrows) else {}
        resp = (rec.get("model_response") or "").strip()
        text = f"Question: {question[:max_q]}\nAnswer key: {gold[:max_g]}\nResponse: {resp}"
        enc = tok.encode_window(text)
        norm = enc["text_norm"]
        h, t = enc["head_ids"], enc["tail_ids"]
        head_flat.extend(h)
        tail_flat.extend(t)
        head_lens[j] = len(h)
        tail_lens[j] = len(t)
        struct[j] = build_numeric_struct_v8(norm, enc)
        fmt[j] = detect_format_class(norm)
        lang[j] = detect_language_class(norm)
        length[j] = length_class(int(enc["total_chars"]))
        v = str(rec.get("verdict") or "WRONG").upper()
        correct[j] = 1 if v == "CORRECT" else 0
        verdict[j] = VERDICT_CODE.get(v, 2)
    return {
        "i": i, "lp": lp,
        "head": np.asarray(head_flat, dtype=np.uint16),
        "tail": np.asarray(tail_flat, dtype=np.uint16),
        "head_lens": head_lens, "tail_lens": tail_lens,
        "struct": struct, "fmt": fmt, "lang": lang, "length": length,
        "correct": correct, "verdict": verdict,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ikp-root", default="/tmp/ikp_dl/ikp-main")
    ap.add_argument("--out", default=str(HERE / "cache" / "ikp_grader_v15"))
    ap.add_argument("--vocab", default=str(HERE.parents[1] / "token_vocab_v6.json"))
    ap.add_argument("--max-question-chars", type=int, default=300)
    ap.add_argument("--max-gold-chars", type=int, default=200)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--limit-models", type=int, default=0)
    ap.add_argument("--limit-questions", type=int, default=0)
    args = ap.parse_args()

    t0 = time.time()
    ikp_root = Path(args.ikp_root)
    models, rows, clean_ids, probes = load_ikp(ikp_root)
    if args.limit_models:
        models = models[: args.limit_models]
        rows = rows[: args.limit_models]
    qids = clean_ids[: args.limit_questions] if args.limit_questions else clean_ids
    M, K = len(models), len(qids)
    N = M * K
    probe_pairs = [(str(probes[qid].get("question", "")).strip(), str(probes[qid].get("answer", "")).strip())
                   for qid in qids]
    print(f"models={M} questions={K} rows={N} workers={args.workers}", flush=True)

    tasks = [(i, models[i], rows[i], probe_pairs, args.vocab, args.max_question_chars, args.max_gold_chars)
             for i in range(M)]
    if args.workers > 1:
        with Pool(args.workers) as pool:
            results = list(pool.imap(_process_model, tasks, chunksize=1))
    else:
        results = [_process_model(t) for t in tasks]

    head_parts, tail_parts = [], []
    head_lens = np.concatenate([r["head_lens"] for r in results])
    tail_lens = np.concatenate([r["tail_lens"] for r in results])
    struct = np.concatenate([r["struct"] for r in results])
    fmt = np.concatenate([r["fmt"] for r in results])
    lang = np.concatenate([r["lang"] for r in results])
    length = np.concatenate([r["length"] for r in results])
    correct = np.concatenate([r["correct"] for r in results])
    verdict = np.concatenate([r["verdict"] for r in results])
    model_index = np.concatenate([np.full(K, r["i"], dtype=np.int16) for r in results])
    question_index = np.tile(np.arange(K, dtype=np.int16), M)
    target_log10 = np.concatenate([np.full(K, r["lp"], dtype=np.float32) for r in results])
    fine_bins = np.concatenate([np.tile(fine_soft_bins(r["lp"], 0.0), (K, 1)) for r in results]).astype(np.float32)
    for r in results:
        head_parts.append(r["head"])
        tail_parts.append(r["tail"])
    head_flat = np.concatenate(head_parts) if head_parts else np.zeros(0, dtype=np.uint16)
    tail_flat = np.concatenate(tail_parts) if tail_parts else np.zeros(0, dtype=np.uint16)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if len(head_flat) == 0:
        head_flat = np.zeros(1, dtype=np.uint16)
    if len(tail_flat) == 0:
        tail_flat = np.zeros(1, dtype=np.uint16)
    head_flat.tofile(out / "head_ids.bin")
    tail_flat.tofile(out / "tail_ids.bin")
    np.save(out / "head_lengths.npy", head_lens)
    np.save(out / "tail_lengths.npy", tail_lens)
    np.save(out / "struct_num.npy", struct)
    np.save(out / "format_ids.npy", fmt)
    np.save(out / "language_ids.npy", lang)
    np.save(out / "length_ids.npy", length)
    np.save(out / "dataset_ids.npy", np.zeros(N, dtype=np.uint8))
    np.save(out / "target_log10.npy", target_log10)
    np.save(out / "fine_soft_bins.npy", fine_bins)
    np.save(out / "weight.npy", np.ones(N, dtype=np.float32))
    np.save(out / "params_b.npy", np.repeat(np.array([m["params_B"] for m in models], dtype=np.float32), K))
    bi = np.searchsorted(BIN_EDGES_B, 10.0 ** target_log10, side="right") - 1
    np.save(out / "bin_index.npy", np.clip(bi, 0, len(BIN_EDGES_B) - 2).astype(np.int64))
    np.save(out / "family_ids.npy", np.zeros(N, dtype=np.int64))
    np.save(out / "grader_correct.npy", correct)
    np.save(out / "grader_verdict.npy", verdict)
    np.save(out / "model_index.npy", model_index)
    np.save(out / "question_index.npy", question_index)

    order = np.argsort([m["params_B"] for m in models])
    fold_of = np.zeros(M, dtype=np.int64)
    for rank, mi in enumerate(order):
        fold_of[mi] = rank % 5
    np.save(out / "model_fold.npy", fold_of)

    (out / "models.json").write_text(json.dumps(
        [{"index": i, "name": m["name"], "params_B": m["params_B"], "fold": int(fold_of[i])}
         for i, m in enumerate(models)], ensure_ascii=False, indent=2))
    (out / "questions.json").write_text(json.dumps(qids))
    (out / "meta.json").write_text(json.dumps({
        "n_models": M, "n_questions": K, "n_rows": N,
        "text_format": "Question: {q}\\nAnswer key: {gold}\\nResponse: {resp}",
        "max_question_chars": args.max_question_chars, "max_gold_chars": args.max_gold_chars,
        "label": "grader_correct = 1 if IKP verdict CORRECT else 0",
    }, ensure_ascii=False, indent=2))
    print(f"done rows={N} elapsed={time.time()-t0:.1f}s out={out}", flush=True)


if __name__ == "__main__":
    main()
