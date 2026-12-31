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
import re
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
CORE = HERE.parent / "core"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(CORE))

from features_v8 import build_numeric_struct_v8  # noqa: E402
from grader_common import load_grader_weights  # noqa: E402
from model_v14 import build_model_v14_from_config  # noqa: E402
from tokenizer import VocabV6Tokenizer  # noqa: E402


# ---------------------------------------------------------------------------
# 轻量推理特征：只用 numpy/纯 Python，不再依赖 scikit-learn / scipy / pandas
# 行为与 sklearn 的 HashingVectorizer(analyzer="char_wb", ngram_range=(3, 5),
# alternate_sign=False, norm="l2") 逐位对齐；MurmurHash3 与 sklearn Cython
# 实现相同（32 位有符号、seed=0）。
# ---------------------------------------------------------------------------
_WHITESPACE_RE = re.compile(r"\s\s+")
_MURMUR_C1 = 0xCC9E2D51
_MURMUR_C2 = 0x1B873593
_MURMUR_MASK = 0xFFFFFFFF


def _rotl32(x: int, r: int) -> int:
    return ((x << r) | (x >> (32 - r))) & _MURMUR_MASK


def _fmix32(h: int) -> int:
    h ^= h >> 16
    h = (h * 0x85EBCA6B) & _MURMUR_MASK
    h ^= h >> 13
    h = (h * 0xC2B2AE35) & _MURMUR_MASK
    h ^= h >> 16
    return h


def _murmurhash3_bytes_s32(key: bytes, seed: int = 0) -> int:
    length = len(key)
    nblocks = length // 4
    h1 = seed & _MURMUR_MASK
    for i in range(nblocks):
        k1 = int.from_bytes(key[i * 4:i * 4 + 4], "little")
        k1 = (k1 * _MURMUR_C1) & _MURMUR_MASK
        k1 = _rotl32(k1, 15)
        k1 = (k1 * _MURMUR_C2) & _MURMUR_MASK
        h1 ^= k1
        h1 = _rotl32(h1, 13)
        h1 = (h1 * 5 + 0xE6546B64) & _MURMUR_MASK
    tail = key[nblocks * 4:]
    k1 = 0
    if len(tail) == 3:
        k1 ^= tail[2] << 16
    if len(tail) >= 2:
        k1 ^= tail[1] << 8
    if tail:
        k1 ^= tail[0]
        k1 = (k1 * _MURMUR_C1) & _MURMUR_MASK
        k1 = _rotl32(k1, 15)
        k1 = (k1 * _MURMUR_C2) & _MURMUR_MASK
        h1 ^= k1
    h1 ^= length
    h1 = _fmix32(h1)
    return h1 - 0x100000000 if h1 >= 0x80000000 else h1


def _char_wb_ngrams(text_document: str, ngram_range: tuple[int, int] = (3, 5)):
    text_document = _WHITESPACE_RE.sub(" ", text_document)
    min_n, max_n = ngram_range
    for w in text_document.split():
        w = " " + w + " "
        w_len = len(w)
        for n in range(min_n, max_n + 1):
            offset = 0
            yield w[offset:offset + n]
            while offset + n < w_len:
                offset += 1
                yield w[offset:offset + n]
            if offset == 0:
                break


def char_wb_hash_l2(text: str, n_features: int = 65536) -> np.ndarray:
    """返回 65536 维 char_wb 3-5 gram 哈希特征（L2 归一化，float32）。"""
    vec = np.zeros(int(n_features), dtype=np.float64)
    idxs = []
    for ng in _char_wb_ngrams(str(text).lower()):
        h = _murmurhash3_bytes_s32(ng.encode("utf-8"), 0)
        if h == -2147483648:
            idx = (2147483647 - (int(n_features) - 1)) % int(n_features)
        else:
            idx = abs(h) % int(n_features)
        idxs.append(idx)
    if idxs:
        np.add.at(vec, np.asarray(idxs, dtype=np.int64), 1.0)
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm
    return vec.astype(np.float32)


def _is_cjk_cp(cp: int) -> bool:
    return (
        0x4E00 <= cp <= 0x9FFF
        or 0x3400 <= cp <= 0x4DBF
        or 0x20000 <= cp <= 0x2A6DF
        or 0xF900 <= cp <= 0xFAFF
    )


def detect_format_class(norm: str) -> int:
    """0 plain, 1 markdown, 2 code, 3 table, 4 math, 5 list, 6 mixed technical, 7 empty。"""
    s = norm.strip()
    if not s:
        return 7
    code_fence = s.count("```")
    table_lines = len(re.findall(r"(?m)^\s*\|.*\|\s*$", s))
    math_cnt = len(re.findall(r"\$\$|\\frac|\\sum|\\int|\\sqrt|\\boxed|\\begin\{", s))
    heading = bool(re.search(r"(?m)^#{1,6}\s", s))
    bullet = bool(re.search(r"(?m)^\s*(?:[-*+]|\d+\.)\s", s))
    bold = "**" in s
    if code_fence >= 2 and math_cnt >= 2:
        return 6
    if code_fence >= 2 or "```" in s:
        return 2
    if table_lines >= 2 or s.count("|") >= 6:
        return 3
    if math_cnt >= 2:
        return 4
    if heading or bold:
        return 1
    if bullet:
        return 5
    return 0


def detect_language_class(norm: str) -> int:
    """0 zh, 1 en, 2 ja, 3 ko, 4 zh_en_mix, 5 other_cjk, 6 other, 7 empty。"""
    s = norm.strip()
    if not s:
        return 7
    n = max(len(s), 1)
    cjk = sum(1 for ch in s if _is_cjk_cp(ord(ch)))
    kana = sum(1 for ch in s if 0x3040 <= ord(ch) <= 0x30FF)
    hangul = sum(1 for ch in s if 0xAC00 <= ord(ch) <= 0xD7AF or 0x1100 <= ord(ch) <= 0x11FF)
    ascii_alpha = sum(1 for ch in s if ch.isascii() and ch.isalpha())
    if kana >= max(2, 0.04 * n):
        return 2
    if hangul >= max(2, 0.04 * n):
        return 3
    if cjk >= max(2, 0.08 * n):
        if ascii_alpha >= max(4, 0.15 * n):
            return 4
        return 0
    if ascii_alpha >= 0.25 * n:
        return 1
    if cjk > 0:
        return 4
    return 6


def overlap_feats(gold, resp):
    g = [x for x in re.split(r";", str(gold)) if x.strip()]
    rl = resp.lower()
    best_sub = 0.0
    best_j = 0.0
    rt = set(re.findall(r"[a-z0-9]+", rl))
    for alt in g:
        a = re.sub(r"[^\w\s]", " ", alt.lower())
        at = set(a.split())
        if not at:
            continue
        if a.strip() and a.strip() in rl:
            best_sub = 1.0
        best_j = max(best_j, len(at & rt) / len(at))
    r_ref = 1.0 if any(x in rl for x in ["don't know", "do not know", "not sure", "cannot determine",
                                          "can't determine", "unsure", "unknown"]) else 0.0
    words = len(resp.split())
    return [best_sub, best_j, r_ref, min(words, 100) / 100.0,
            1.0 if re.search(r"\b(19|20)\d\d\b", resp) else 0.0]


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
        self.n_hash = int(self.grader_meta["nHash"])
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
        ngram = char_wb_hash_l2(raw_response, self.n_hash)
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
