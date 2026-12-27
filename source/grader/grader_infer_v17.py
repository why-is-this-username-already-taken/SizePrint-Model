#!/usr/bin/env python3
"""SizePrint V17 精准模式独立判卷程序（PyTorch，CPU 可运行）。

示例（在仓库根目录运行）：
  # 单题判卷：输出判对概率
  python source/grader/grader_infer_v17.py --question "What is the capital of Portugal?" \
      --gold "Lisbon" --response "Lisbon"

  # 固定 200 题完整判卷：answers.json 为 {"IKP_T1_0004": "模型回答", ...}
  python source/grader/grader_infer_v17.py --model-dir model/v17 --responses answers.json

注意：calibA/calibB 的参数量换算只对固定 200 题完整回答有效；题数不足时只输出逐题概率。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import sparse
from sklearn.feature_extraction.text import HashingVectorizer

HERE = Path(__file__).resolve().parent
CORE = HERE.parent / "core"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(CORE))

from dataset import detect_format_class, detect_language_class  # noqa: E402
from features_v8 import build_numeric_struct_v8  # noqa: E402
from grader_common import load_grader_weights  # noqa: E402
from model_v14 import build_model_v14_from_config  # noqa: E402
from test_overlap_head import overlap_feats  # noqa: E402
from tokenizer import VocabV6Tokenizer  # noqa: E402


def config_from_v17_meta(meta: dict) -> dict:
    return {
        "version": "v14",
        "vocab_version": "v6-fixed-combo",
        "vocab_size": int(meta["vocabSize"]),
        "embedding_dim": int(meta["embedDim"]),
        "bins": {
            "count": len(meta["binEdges"]) - 1,
            "edges_b": [float(x) for x in meta["binEdges"]],
        },
        "model": {
            "embed_rank": int(meta["embedRank"]),
            "num_conv_blocks": len(meta["convKernels"]),
            "conv_kernels": [int(x) for x in meta["convKernels"]],
            "num_chunks": int(meta["numChunks"]),
            "numeric_struct_dim": int(meta["numericStructDim"]),
            "format_classes": 8,
            "format_emb_dim": 4,
            "language_classes": 8,
            "language_emb_dim": 4,
            "structure_dim": int(meta["structureDim"]),
            "attn_heads": int(meta["attnHeads"]),
            "attn_hidden": int(meta["attnHidden"]),
            "fine_bins": int(meta["fineBins"]),
            "hidden_dim": int(meta["hiddenDim"]),
            "trunk_dim": int(meta["trunkDim"]),
            "dropout": 0.0,
            "dataset_classes": 10,
            "length_classes": 8,
            "aux_tasks": {
                "dataset": False,
                "language": True,
                "format": True,
                "length": True,
                "family": True,
                "open": True,
            },
            "direct_regression": True,
            "struct_emb_dim": int(meta["structEmbDim"]),
            "family_classes": int(meta["familyClasses"]),
            "use_family_offset": bool(meta["useFamilyOffset"]),
            "open_classes": int(meta["openClasses"]),
            "use_open_offset": bool(meta["useOpenOffset"]),
            "num_fusion_layers": int(meta["numFusionLayers"]),
            "layer_fuse_dim": int(meta["layerFuseDim"]),
            "family_moe_hidden": int(meta["familyMoeHidden"]),
            "use_family_moe": bool(meta["useFamilyMoe"]),
            "use_open_expert": bool(meta["useOpenExpert"]),
            "dilated_blocks": 1,
            "dilation": int(meta["dilation"]),
            "use_cross_branch": bool(meta["useCrossBranch"]),
            "cross_dim": int(meta["crossDim"]),
            "use_struct_gate": bool(meta["useStructGate"]),
            "struct_gate_dim": int(meta["structGateDim"]),
            "use_attention_gate": bool(meta["useAttentionGate"]),
            "use_se_gate": bool(meta["useSeGate"]),
            "use_lexical_branch": bool(meta["useLexicalBranch"]),
            "lexical_dim": int(meta["lexicalDim"]),
            "reg_dist_alpha": float(meta["regDistAlpha"]),
            "use_family_input": False,
            "family_input_dim": 4,
            "family_hard_gate": False,
        },
    }


class V17Grader:
    def __init__(self, model_dir: str | Path, vocab_path: str | Path | None = None):
        self.model_dir = Path(model_dir).resolve()
        self.meta = json.loads((self.model_dir / "meta.json").read_text(encoding="utf-8"))
        self.grader_meta = json.loads(
            (self.model_dir / "grader_meta.json").read_text(encoding="utf-8")
        )
        if vocab_path is None:
            root = self.model_dir.parent.parent
            candidates = [root / "token_vocab_v6_ctx5000.json", root / "token_vocab_v6.json"]
            vocab_path = next((p for p in candidates if p.exists()), candidates[-1])
        self.vocab_path = Path(vocab_path)
        if not self.vocab_path.exists():
            raise FileNotFoundError(f"tokenizer vocab not found: {self.vocab_path}")
        self.tok = VocabV6Tokenizer(self.vocab_path)

        self.device = torch.device("cpu")
        cfg = config_from_v17_meta(self.meta)
        self.model = build_model_v14_from_config(cfg, pad_id=0)
        template = self.model.state_dict()
        raw = np.fromfile(self.model_dir / "weights.bin", dtype="<f4")
        if raw.size != int(self.meta["weightsFloats"]):
            raise ValueError("weights.bin size does not match meta.json")
        state = {}
        for name in self.meta["weightsNames"]:
            off, n = self.meta["offsets"][name]
            ref = template[name]
            if ref.numel() != int(n):
                raise ValueError(f"shape mismatch for {name}: {ref.numel()} vs {n}")
            state[name] = torch.from_numpy(raw[off:off + int(n)].copy()).reshape(ref.shape)
        missing, unexpected = self.model.load_state_dict(state, strict=False)
        if unexpected:
            raise ValueError(f"unexpected weights: {unexpected[:5]}")
        allowed_missing_prefixes = (
            "language_head.", "format_head.", "length_head.",
            "dataset_head.", "bin_edges_b", "bin_log_edges",
            "fine_log_edges", "fine_log_centers",
        )
        bad_missing = [k for k in missing if not k.startswith(allowed_missing_prefixes)]
        if bad_missing:
            raise ValueError(f"missing required weights: {bad_missing[:5]}")
        self.model.to(self.device).eval()

        gw = load_grader_weights(self.model_dir / "grader_weights.bin", self.grader_meta)
        self.coef = gw["coef"]
        self.intercept = float(gw["intercept"])
        self.mu = gw["trunk_mu"]
        self.sd = gw["trunk_sd"]
        if abs(self.intercept - float(self.grader_meta["intercept"])) > 1e-5:
            raise ValueError("grader_weights.bin intercept does not match grader_meta.json")
        self.hasher = HashingVectorizer(
            analyzer="char_wb",
            n_features=int(self.grader_meta["nHash"]),
            ngram_range=(3, 5),
            alternate_sign=False,
            norm="l2",
        )
        self._cap = {}
        self._hook = self.model.fine_head.register_forward_pre_hook(self._capture)

    def _capture(self, module, inp):
        self._cap["trunk"] = inp[0].detach().cpu().numpy()[0].astype(np.float32).copy()

    def grade_one(self, question: str, gold: str, response: str) -> float:
        q_train = str(question).strip()[:300]
        gold_train = str(gold).strip()[:200]
        raw_response = str(response or "")
        resp_for_model = raw_response.strip()
        text = f"Question: {q_train}\nAnswer key: {gold_train}\nResponse: {resp_for_model}"
        enc = self.tok.encode_window(text)
        norm = enc["text_norm"]
        struct = build_numeric_struct_v8(norm, enc).astype(np.float32)
        fmt = int(detect_format_class(norm))
        lang = int(detect_language_class(norm))
        head_ids = torch.tensor([enc["head_ids"]], dtype=torch.long, device=self.device)
        tail_ids = torch.tensor([enc["tail_ids"]], dtype=torch.long, device=self.device)
        with torch.no_grad():
            self.model(
                head_ids,
                tail_ids,
                torch.tensor(np.asarray([struct], dtype=np.float32), dtype=torch.float32, device=self.device),
                torch.tensor([fmt], dtype=torch.long, device=self.device),
                torch.tensor([lang], dtype=torch.long, device=self.device),
            )
        trunk = self._cap["trunk"]
        ngram = self.hasher.transform([raw_response]).toarray().astype(np.float32).ravel()
        overlap = np.asarray(overlap_feats(str(gold).strip(), raw_response), dtype=np.float32)
        trunk_z = ((trunk - self.mu) / self.sd) * 0.5
        x = np.concatenate([ngram, overlap, trunk_z]).astype(np.float32)
        if x.shape[0] != self.coef.shape[0]:
            raise ValueError(f"feature size {x.shape[0]} != {self.coef.shape[0]}")
        logit = float(np.dot(x, self.coef) + self.intercept)
        if logit >= 0:
            return float(1.0 / (1.0 + math.exp(-min(logit, 60.0))))
        ez = math.exp(max(logit, -60.0))
        return float(ez / (1.0 + ez))

    def close(self):
        self._hook.remove()


def _extract_response(value) -> str:
    if isinstance(value, dict):
        if "response" in value:
            return str(value.get("response") or "")
        if "model_response" in value:
            return str(value.get("model_response") or "")
    return str(value or "")


def load_response_mapping(path: str | Path, fixed_ids: list[str]) -> dict[str, str]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict) and "responses" in data and isinstance(data["responses"], (dict, list)):
        data = data["responses"]
    if isinstance(data, dict):
        return {str(k): _extract_response(v) for k, v in data.items()}
    if isinstance(data, list):
        if all(isinstance(x, str) for x in data):
            if len(data) != len(fixed_ids):
                raise ValueError("response list length must equal fixed question count")
            return {qid: resp for qid, resp in zip(fixed_ids, data)}
        out = {}
        for item in data:
            if not isinstance(item, dict):
                raise ValueError("response list items must be objects")
            qid = item.get("id") or item.get("question_id") or item.get("probe_id")
            if not qid:
                raise ValueError("response list item missing id")
            out[str(qid)] = _extract_response(item)
        return out
    raise ValueError("responses file must be a JSON object or list")


def main():
    ap = argparse.ArgumentParser(description="Standalone V17 precise-mode grader")
    ap.add_argument("--model-dir", default=str(HERE.parents[1] / "model" / "v17"))
    ap.add_argument("--vocab", default="", help="optional VocabV6Tokenizer JSON")
    ap.add_argument("--responses", default="", help="JSON mapping fixed question IDs to responses")
    ap.add_argument("--question", default="")
    ap.add_argument("--gold", default="")
    ap.add_argument("--response", default="")
    ap.add_argument("--allow-partial", action="store_true",
                    help="allow missing fixed questions; then no calibrated parameter estimate is printed")
    ap.add_argument("--output", default="", help="optional path to save JSON result")
    args = ap.parse_args()

    grader = V17Grader(args.model_dir, args.vocab or None)
    try:
        if args.responses:
            fixed = grader.grader_meta["questions"]
            fixed_ids = [str(q["id"]) for q in fixed]
            mapping = load_response_mapping(args.responses, fixed_ids)
            unknown = sorted(set(mapping) - set(fixed_ids))
            if unknown:
                raise ValueError(f"unknown fixed question IDs: {unknown[:5]}")
            missing = [qid for qid in fixed_ids if qid not in mapping]
            if missing and not args.allow_partial:
                raise ValueError(
                    f"missing {len(missing)} responses (use --allow-partial to grade a subset)"
                )
            rows = []
            probs = []
            for q in fixed:
                qid = str(q["id"])
                if qid not in mapping:
                    continue
                p = grader.grade_one(q["question"], q.get("gold", ""), mapping[qid])
                rows.append({"id": qid, "tier": q.get("tier", ""), "prob": round(p, 6)})
                probs.append(p)
            result = {
                "mode": "fixed200",
                "answered": len(probs),
                "total": len(fixed),
                "meanProb": round(float(np.mean(probs)), 6) if probs else None,
                "perQuestion": rows,
            }
            if len(probs) == len(fixed) and len(probs) > 0:
                mean_prob = float(np.mean(probs))
                a = float(grader.grader_meta["calibA"])
                b = float(grader.grader_meta["calibB"])
                log10_b = a * mean_prob + b
                result["calibA"] = a
                result["calibB"] = b
                result["log10ParamsB"] = round(log10_b, 6)
                result["paramsB"] = round(10.0 ** log10_b, 4)
            else:
                result["note"] = "subset only; calibrated parameter estimate requires all fixed 200 answers"
        else:
            if not (args.question and args.response):
                ap.error("provide --responses, or provide --question and --response")
            p = grader.grade_one(args.question, args.gold, args.response)
            result = {
                "mode": "single",
                "prob": round(float(p), 6),
                "note": "single-question probability only; parameter calibration requires fixed 200 questions",
            }
        text = json.dumps(result, ensure_ascii=False, indent=2)
        if args.output:
            Path(args.output).write_text(text + "\n", encoding="utf-8")
        print(text)
    finally:
        grader.close()


if __name__ == "__main__":
    main()