#!/usr/bin/env python3
"""导出 SizePrint V8 最佳检查点为网页权重 + 紧凑词表 JSON。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(HERE / "checkpoints_v8_main" / "best.pt"))
    ap.add_argument("--vocab", default=str(HERE.parent / "token_vocab_v6.json"))
    ap.add_argument("--out-dir", default=str(HERE / "web_export_v8"))
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    sd = ckpt["model_state"]
    skip_prefixes = ("language_head.", "format_head.", "length_head.", "dataset_head.")
    weight_keys = [
        k for k in sd.keys()
        if not k.startswith(skip_prefixes) and k.endswith((".weight", ".bias"))
    ]
    chunks = []
    offsets = {}
    shapes = {}
    cur = 0
    for key in weight_keys:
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
    mae = float(ev.get("mae_log10", vm.get("mae_log10", 0.0)))
    within2 = float(ev.get("within_2x", vm.get("within_2x", 0.0)))
    medf = float(ev.get("median_factor_error", 0.0))
    rho = float(ev.get("spearman_log10", 0.0))
    val_rows = int(ev.get("val_rows", 73023))
    val_models = int(ev.get("models", 32))
    mc = cfg["model"]
    meta = {
        "name": "SizePrint V8",
        "version": "v8.0",
        "epoch": int(ckpt.get("epoch", 1)),
        "weightsBytes": len(raw),
        "weightsFloats": cur,
        "weightKeys": weight_keys,
        "offsets": offsets,
        "shapes": shapes,
        "vocabSize": int(cfg["vocab_size"]),
        "embedDim": int(cfg["embedding_dim"]),
        "embedRank": int(mc.get("embed_rank", 48)),
        "numConvBlocks": int(mc.get("num_conv_blocks", 3)),
        "convKernels": [int(x) for x in mc.get("conv_kernels", [3, 5, 7])],
        "numChunks": int(mc.get("num_chunks", 4)),
        "headChars": int(cfg["head_chars"]),
        "tailChars": int(cfg["tail_chars"]),
        "maxContextChars": int(cfg["max_context_chars"]),
        "bins": cfg["bins"],
        "numericStructDim": int(mc["numeric_struct_dim"]),
        "formatClasses": int(mc["format_classes"]),
        "formatEmbDim": int(mc["format_emb_dim"]),
        "languageClasses": int(mc["language_classes"]),
        "languageEmbDim": int(mc["language_emb_dim"]),
        "hiddenDim": int(mc["hidden_dim"]),
        "trunkDim": int(mc["trunk_dim"]),
        "attnHidden": int(mc["attn_hidden"]),
        "fineBins": int(mc.get("fine_bins", 60)),
        "finePerCoarse": 5,
        "regressionHead": "direct" if mc.get("direct_regression", True) else "expectation",
        "parameterReport": ckpt.get("parameter_report", {}),
        "webMeta": {
            "samples": 664340,
            "features": "1.56M",
            "mae_log10": round(mae, 4),
            "within_2x": round(within2, 4),
            "median_factor": round(medf, 4),
            "spearman": round(rho, 4),
            "eval_rows": val_rows,
            "eval_models": val_models,
            "split": "按参数档位分层 + 按模型分组",
            "method": "v6 组合词分词 -> 低秩词嵌入 48→104 -> 3层多尺度卷积 -> 分块池化 -> 直接回归头（60细档辅助）",
        },
    }
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("exported", out, "weights", len(raw), "floats", cur, "keys", len(weight_keys))


if __name__ == "__main__":
    main()