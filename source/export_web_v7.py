#!/usr/bin/env python3
"""导出 SizePrint V7（最佳检查点）为网页可用的二进制权重 + 紧凑词表 JSON。"""
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent

# 推理需要的参数顺序（不含训练用辅助头）
WEIGHT_KEYS = [
    "token_emb.weight",
    "local_conv.depthwise.weight",
    "local_conv.depthwise.bias",
    "local_conv.pointwise.weight",
    "local_conv.pointwise.bias",
    "local_conv.norm.weight",
    "local_conv.norm.bias",
    "attn_pool.score.0.weight",
    "attn_pool.score.0.bias",
    "attn_pool.score.2.weight",
    "attn_pool.score.2.bias",
    "format_emb.weight",
    "language_emb.weight",
    "mlp.0.weight",
    "mlp.0.bias",
    "mlp.3.weight",
    "mlp.3.bias",
    "mlp.6.weight",
    "mlp.6.bias",
    "bin_head.weight",
    "bin_head.bias",
    "dist_head.weight",
    "dist_head.bias",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(HERE / "checkpoints_tune_hub3" / "best.pt"))
    ap.add_argument("--vocab", default=str(HERE.parent / "token_vocab_v6.json"))
    ap.add_argument("--out-dir", default=str(HERE / "web_export"))
    args = ap.parse_args()
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    sd = ckpt["model_state"]
    chunks = []
    offsets = {}
    shapes = {}
    cur = 0
    for key in WEIGHT_KEYS:
        arr = sd[key].detach().cpu().numpy().astype("<f4").ravel(order="C")
        offsets[key] = [cur, int(arr.size)]
        shapes[key] = list(sd[key].shape)
        chunks.append(arr.tobytes())
        cur += int(arr.size)
    raw = b"".join(chunks)
    (out / "weights.bin").write_bytes(raw)

    vocab = json.loads(Path(args.vocab).read_text(encoding="utf-8"))
    ranges = vocab["category_ranges"]
    compact_vocab = {
        "tokens": vocab["tokens"],
        "byteToId": vocab["byte_alphabet"]["token_by_byte"],
        "specialIds": vocab["special_ids"],
        "baseStart": int(ranges["digits"][0]),
        "baseEnd": int(ranges["base_oov_topup"][1]),
        "comboStart": int(ranges["combination"][0]),
        "comboEnd": int(ranges["combination"][1]),
        "maxPieceChars": int(vocab["tokenizer"].get("max_piece_chars", 16)),
        "headChars": int(vocab["tokenizer"].get("head_tail_chars", [1000, 500])[0]),
        "tailChars": int(vocab["tokenizer"].get("head_tail_chars", [1000, 500])[1]),
        "maxContextChars": 1500,
        "zeroWidthRanges": vocab["tokenizer"].get("strip_zero_width_ranges", []),
    }
    (out / "vocab.json").write_text(json.dumps(compact_vocab, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    vm = ckpt.get("val_metrics", {})
    eval_path = Path(args.ckpt).parent / "eval_val.json"
    ev = json.loads(eval_path.read_text(encoding="utf-8")) if eval_path.exists() else {}
    mae = float(ev.get("mae_log10", vm.get("mae_log10", 0.5196)))
    within2 = float(ev.get("within_2x", vm.get("within_2x", 0.3688)))
    medf = float(ev.get("median_factor_error", 2.6935))
    rho = float(ev.get("spearman_log10", 0.6186))
    val_rows = int(ev.get("val_rows", 73023))
    val_models = int(ev.get("models", 32))
    meta = {
        "name": "SizePrint V7 (hub3)",
        "version": "v7.2",
        "epoch": int(ckpt.get("epoch", 1)),
        "weightsBytes": len(raw),
        "weightsFloats": cur,
        "offsets": offsets,
        "shapes": shapes,
        "vocabSize": int(cfg["vocab_size"]),
        "embedDim": int(cfg["embedding_dim"]),
        "headChars": int(cfg["head_chars"]),
        "tailChars": int(cfg["tail_chars"]),
        "maxContextChars": int(cfg["max_context_chars"]),
        "bins": cfg["bins"],
        "numericStructDim": int(cfg["model"]["numeric_struct_dim"]),
        "formatClasses": int(cfg["model"]["format_classes"]),
        "formatEmbDim": int(cfg["model"]["format_emb_dim"]),
        "languageClasses": int(cfg["model"]["language_classes"]),
        "languageEmbDim": int(cfg["model"]["language_emb_dim"]),
        "hiddenDim": int(cfg["model"]["hidden_dim"]),
        "trunkDim": int(cfg["model"]["trunk_dim"]),
        "attnHidden": int(cfg["model"]["attn_hidden"]),
        "parameterReport": ckpt.get("parameter_report", {}),
        "webMeta": {
            "samples": 664340,
            "features": "1.98M",
            "mae_log10": round(mae, 4),
            "within_2x": round(within2, 4),
            "median_factor": round(medf, 4),
            "spearman": round(rho, 4),
            "eval_rows": val_rows,
            "eval_models": val_models,
            "split": "按参数档位分层 + 按模型分组",
            "method": "v6 子词分词 -> 词嵌入 104 维 -> 深度可分离卷积 -> 池化 -> MLP -> 12档+连续值",
        },
    }
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("exported", out, "weights", len(raw), "floats", cur)


if __name__ == "__main__":
    main()