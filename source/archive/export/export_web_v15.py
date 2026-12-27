#!/usr/bin/env python3
"""导出 V15（Pro）网页推理包：权重 base64、元数据 JSON 与一组对比输出。"""
from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from tokenizer import VocabV6Tokenizer  # noqa: E402
from features_v8 import build_numeric_struct_v8  # noqa: E402
from dataset import detect_format_class, detect_language_class, length_class  # noqa: E402
from model_v14 import build_model_v14_from_config  # noqa: E402

OUT_DIR = HERE / "_runs" / "v15_web_bundle"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SKIP = {
    "bin_edges_b", "bin_log_edges", "fine_log_edges", "fine_log_centers",
    "language_head.bias", "language_head.weight",
    "format_head.bias", "format_head.weight",
    "length_head.bias", "length_head.weight",
}


def main():
    ck = torch.load(HERE / "_runs/v15_c_combo_e1/best.pt", map_location="cpu", weights_only=False)
    cfg = ck["config"]
    state = ck["model_state"]

    model = build_model_v14_from_config(cfg)
    model.load_state_dict(state, strict=True)
    model.eval()
    captured = {}
    def _grab(mod, inp):
        captured["trunk"] = inp[0].detach().cpu().numpy()[0].copy()
    model.reg_head.register_forward_pre_hook(_grab)

    names, offsets, chunks = [], {}, []
    off = 0
    for name, t in state.items():
        if name in SKIP:
            continue
        arr = np.ascontiguousarray(t.detach().cpu().numpy().astype(np.float32).ravel())
        offsets[name] = [off, int(arr.size)]
        chunks.append(arr)
        off += int(arr.size)
        names.append(name)
    flat = np.concatenate(chunks)
    total = int(flat.size)
    raw = flat.astype("<f4").tobytes()
    b64 = base64.b64encode(raw).decode("ascii")
    (OUT_DIR / "v15_weights.b64").write_text(b64, encoding="ascii")

    mc = cfg["model"]
    meta = {
        "name": "SizePrint V15 (Pro)",
        "version": "v15",
        "vocabSize": int(cfg["vocab_size"]),
        "embedDim": int(cfg["embedding_dim"]),
        "embedRank": int(mc["embed_rank"]),
        "trunkDim": int(mc["trunk_dim"]),
        "hiddenDim": int(mc["hidden_dim"]),
        "attnHeads": int(mc["attn_heads"]),
        "attnHidden": int(mc["attn_hidden"]),
        "numChunks": int(mc["num_chunks"]),
        "convKernels": [int(x) for x in mc["conv_kernels"]],
        "dilation": int(mc["dilation"]),
        "numFusionLayers": int(mc["num_fusion_layers"]),
        "layerFuseDim": int(mc["layer_fuse_dim"]),
        "lexicalDim": int(mc["lexical_dim"]),
        "familyMoeHidden": int(mc["family_moe_hidden"]),
        "structGateDim": int(mc["struct_gate_dim"]),
        "crossDim": int(mc["cross_dim"]),
        "structHidden": 96,
        "structEmbDim": int(mc["struct_emb_dim"]),
        "numericStructDim": int(mc["numeric_struct_dim"]),
        "structureDim": int(mc["structure_dim"]),
        "fineBins": int(mc["fine_bins"]),
        "familyClasses": int(mc["family_classes"]),
        "openClasses": int(mc["open_classes"]),
        "regDistAlpha": float(mc["reg_dist_alpha"]),
        "useFamilyOffset": bool(mc["use_family_offset"]),
        "useOpenOffset": bool(mc["use_open_offset"]),
        "useFamilyMoe": bool(mc["use_family_moe"]),
        "useOpenExpert": bool(mc["use_open_expert"]),
        "useAttentionGate": bool(mc["use_attention_gate"]),
        "useSeGate": bool(mc["use_se_gate"]),
        "useLexicalBranch": bool(mc["use_lexical_branch"]),
        "useCrossBranch": bool(mc["use_cross_branch"]),
        "useStructGate": bool(mc["use_struct_gate"]),
        "binEdges": [float(x) for x in cfg["bins"]["edges_b"]],
        "weightsFloats": total,
        "weightsNames": names,
        "offsets": offsets,
        "samples": 664340,
        "evalRows": 73023,
        "evalModels": 32,
        "maeLog10": 0.5069927,
        "medianFactor": 2.6117,
        "within2x": 0.38441,
        "spearman": 0.6300,
    }
    (OUT_DIR / "v15_meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

    # ---- 对比样本 ----
    tok = VocabV6Tokenizer(HERE / ".." / "token_vocab_v6.json")
    texts = [
        "先说结论：这个方案可行，但不建议一步到位。\n\n先用最小规模跑通链路，确认数据流和效果，再逐步加量。这样即使中间出错，回退成本也低。",
        "The quick brown fox jumps over the lazy dog. In practice, a transformer language model stack usually combines token embeddings, attention, and feed-forward layers; this response explains the design in plain language with examples and short bullet points.",
        "以下是代码示例：\n\n```python\ndef add(a, b):\n    return a + b\n```\n\n| 名称 | 值 |\n| --- | --- |\n| 参数 | 2M |\n",
        "好的，我来帮你分析一下。这是一个比较长的回答。" + ("内容补充说明：这里继续展开细节，讨论设计取舍与实现步骤，并给出一些实际例子。" * 12),
        "😀 表情与 mixed text 123 年份 2026 和 2025 的 tests — with em dash and ellipsis...",
        "（空）",
        "",
    ]
    refs = []
    for t in texts:
        enc = tok.encode_window(t)
        norm = enc["text_norm"]
        sn = build_numeric_struct_v8(norm, enc)
        fmt = detect_format_class(norm)
        lang = detect_language_class(norm)
        leng = length_class(int(enc["total_chars"]))
        head_ids = torch.tensor([enc["head_ids"]], dtype=torch.long)
        tail_ids = torch.tensor([enc["tail_ids"]], dtype=torch.long)
        with torch.no_grad():
            out = model(
                head_ids, tail_ids,
                torch.tensor([sn], dtype=torch.float32),
                torch.tensor([fmt], dtype=torch.long),
                torch.tensor([lang], dtype=torch.long),
            )
        trunk = model.mlp  # placeholder to keep reference; actual trunk not exposed by forward
        refs.append({
            "text": t,
            "total_chars": int(enc["total_chars"]),
            "truncated": bool(enc["truncated"]),
            "stats": enc["stats"],
            "struct": [round(float(x), 6) for x in sn],
            "format": int(fmt), "language": int(lang), "length": int(leng),
            "log10_pred": float(out["log10_pred"][0]),
            "log10_expect": float(out["log10_expect"][0]),
            "log10_reg": float(out["log10_reg"][0]),
            "bin_probs": [round(float(x), 6) for x in out["bin_probs"][0]],
            "trunk": [round(float(x), 6) for x in captured["trunk"]],
        })
    (OUT_DIR / "v15_ref.json").write_text(json.dumps(refs, ensure_ascii=False), encoding="utf-8")
    print("weights floats", total, "b64 bytes", len(b64))


if __name__ == "__main__":
    main()