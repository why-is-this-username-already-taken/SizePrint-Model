#!/usr/bin/env python3
"""SizePrint V8：低秩词嵌入 + 多尺度卷积 + 分块池化 + 连续回归头。

主力组合改动：
1. 低秩词嵌入：17,781×48 + Linear(48→104)，替代 17,781×104 的大表；
2. 参数让给理解层：3 层多尺度深度可分离卷积（k=3/5/7）+ 头尾全局/分块池化；
3. 60 维数值结构特征 + 格式/语言嵌入；
4. 独立连续回归头直接输出 log10(参数量)，60 细档分布只做辅助监督，
   避免最终预测被档位概率期望压向均值。
总参数严格控制在 2M 以内。
"""
from __future__ import annotations

import math
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F

from features_v8 import (
    FINE_LOG_CENTER,
    FINE_LOG_EDGES,
    FINE_LOG_WIDTH_SCALAR,
    NUM_FINE_BINS,
    NUMERIC_STRUCT_DIM_V8,
)


class LowRankTokenEmbedding(nn.Module):
    """词表嵌入压到 Rank 维，再线性投影到 embed_dim。"""

    def __init__(self, vocab_size: int, rank: int, out_dim: int, pad_id: int = 0):
        super().__init__()
        self.rank = int(rank)
        self.out_dim = int(out_dim)
        self.pad_id = int(pad_id)
        self.emb = nn.Embedding(vocab_size, self.rank, padding_idx=self.pad_id)
        self.proj = nn.Linear(self.rank, self.out_dim, bias=False)
        nn.init.normal_(self.emb.weight, mean=0.0, std=1.0 / math.sqrt(max(self.rank, 1)))
        nn.init.xavier_uniform_(self.proj.weight)
        with torch.no_grad():
            self.emb.weight[self.pad_id].zero_()

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.proj(self.emb(ids))


class MultiScaleConvBlock(nn.Module):
    """多分支深度可分离卷积（k=3/5/7 平均融合）+ pointwise 1×1 + 残差 + LayerNorm。"""

    def __init__(self, dim: int, kernels: tuple[int, ...] = (3, 5, 7)):
        super().__init__()
        self.kernels = tuple(int(k) for k in kernels)
        self.depthwise = nn.ModuleList(
            [nn.Conv1d(dim, dim, kernel_size=k, padding=k // 2, groups=dim, bias=True) for k in self.kernels]
        )
        self.pointwise = nn.Linear(dim, dim, bias=True)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        m = mask.unsqueeze(-1).to(x.dtype)
        h = (x * m).transpose(1, 2)  # [B, D, L]
        acc = None
        for conv in self.depthwise:
            y = conv(h)
            acc = y if acc is None else acc + y
        acc = acc / float(len(self.depthwise))
        acc = F.gelu(acc)
        y = self.pointwise(acc.transpose(1, 2))  # [B, L, D]
        y = y * m
        return self.norm(x + y) * m


class AttentionPool(nn.Module):
    """小打分器：Linear(D, hidden) -> Tanh -> Linear(hidden, 1)。"""

    def __init__(self, dim: int, hidden: int = 24):
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        logits = self.score(x).squeeze(-1)
        logits = logits.masked_fill(~mask, -1e9)
        weights = torch.softmax(logits, dim=1) * mask.to(x.dtype)
        return torch.bmm(weights.unsqueeze(1), x).squeeze(1)


def mean_max_chunk_pool(x: torch.Tensor, mask: torch.Tensor, num_chunks: int = 4):
    """返回全局 mean/max、注意力池化以及 4 个连续分块的 mean/max。

    分块边界与 JS 端一致：第 c 块为 [c*L//C, (c+1)*L//C)。
    """
    m = mask.to(x.dtype).unsqueeze(-1)
    denom = m.sum(dim=1).clamp(min=1.0)
    mean = (x * m).sum(dim=1) / denom
    has_any = mask.any(dim=1, keepdim=True).to(x.dtype)
    neg = torch.full_like(x, -1e4)
    maxv = torch.max(torch.where(mask.unsqueeze(-1), x, neg), dim=1).values
    maxv = maxv * has_any

    bsz, seq_len, _ = x.shape
    pos = torch.arange(seq_len, device=x.device).unsqueeze(0)  # [1, L]
    lengths = mask.sum(dim=1)  # [B]
    chunk_means: List[torch.Tensor] = []
    chunk_maxs: List[torch.Tensor] = []
    for c in range(num_chunks):
        start = (lengths * c) // num_chunks
        end = (lengths * (c + 1)) // num_chunks
        mc = mask & (pos >= start.unsqueeze(1)) & (pos < end.unsqueeze(1))
        mm = mc.to(x.dtype).unsqueeze(-1)
        cm_sum = (x * mm).sum(dim=1)
        cm_den = mm.sum(dim=1).clamp(min=1.0)
        chunk_means.append(cm_sum / cm_den)
        cm_has = mc.any(dim=1, keepdim=True).to(x.dtype)
        cm_max = torch.max(torch.where(mc.unsqueeze(-1), x, neg), dim=1).values
        chunk_maxs.append(cm_max * cm_has)
    chunk_mean = torch.cat(chunk_means, dim=-1)
    chunk_max = torch.cat(chunk_maxs, dim=-1)
    return mean, maxv, chunk_mean, chunk_max


class SizePrintV8(nn.Module):
    def __init__(
        self,
        vocab_size: int = 17781,
        embed_dim: int = 104,
        embed_rank: int = 48,
        num_conv_blocks: int = 3,
        conv_kernels: tuple[int, ...] = (3, 5, 7),
        num_chunks: int = 4,
        bin_edges_b: List[float] | None = None,
        fine_bins: int = NUM_FINE_BINS,
        numeric_struct_dim: int = NUMERIC_STRUCT_DIM_V8,
        format_classes: int = 8,
        format_emb_dim: int = 4,
        language_classes: int = 8,
        language_emb_dim: int = 4,
        hidden_dim: int = 256,
        trunk_dim: int = 160,
        attn_hidden: int = 24,
        dropout: float = 0.1,
        dataset_classes: int = 10,
        length_classes: int = 8,
        use_dataset_aux: bool = False,
        use_language_aux: bool = True,
        use_format_aux: bool = True,
        use_length_aux: bool = True,
        direct_regression: bool = True,
        pad_id: int = 0,
    ):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.embed_dim = int(embed_dim)
        self.embed_rank = int(embed_rank)
        self.num_conv_blocks = int(num_conv_blocks)
        self.conv_kernels = tuple(int(k) for k in conv_kernels)
        self.num_chunks = int(num_chunks)
        self.numeric_struct_dim = int(numeric_struct_dim)
        self.format_emb_dim = int(format_emb_dim)
        self.language_emb_dim = int(language_emb_dim)
        self.struct_dim = self.numeric_struct_dim + self.format_emb_dim + self.language_emb_dim
        self.hidden_dim = int(hidden_dim)
        self.trunk_dim = int(trunk_dim)
        self.pad_id = int(pad_id)
        self.direct_regression = bool(direct_regression)

        if bin_edges_b is None:
            lo, hi, n_bins = 1.24, 10000.0, 12
            r = (hi / lo) ** (1.0 / n_bins)
            bin_edges_b = [lo * (r ** i) for i in range(n_bins + 1)]
        self.n_bins = len(bin_edges_b) - 1
        edges = torch.tensor(bin_edges_b, dtype=torch.float32)
        self.register_buffer("bin_edges_b", edges)
        self.register_buffer("bin_log_edges", torch.log10(edges))

        self.n_fine_bins = int(fine_bins)
        assert self.n_fine_bins == NUM_FINE_BINS
        self.register_buffer("fine_log_edges", torch.tensor(FINE_LOG_EDGES, dtype=torch.float32))
        self.register_buffer("fine_log_centers", torch.tensor(FINE_LOG_CENTER, dtype=torch.float32))
        self.fine_log_width = float(FINE_LOG_WIDTH_SCALAR)
        self.fine_per_coarse = self.n_fine_bins // self.n_bins
        assert self.fine_per_coarse * self.n_bins == self.n_fine_bins

        self.token_low_rank = LowRankTokenEmbedding(self.vocab_size, self.embed_rank, self.embed_dim, pad_id=self.pad_id)
        self.conv_blocks = nn.ModuleList(
            [MultiScaleConvBlock(self.embed_dim, kernels=self.conv_kernels) for _ in range(self.num_conv_blocks)]
        )
        self.attn_pool = AttentionPool(self.embed_dim, hidden=attn_hidden)

        self.format_emb = nn.Embedding(format_classes, format_emb_dim)
        self.language_emb = nn.Embedding(language_classes, language_emb_dim)

        # 每段：mean+max+attn (3) + 4 块 mean + 4 块 max = 11×D
        self.seg_pool_vectors = 3 + 2 * self.num_chunks
        self.input_dim = self.seg_pool_vectors * 2 * self.embed_dim + self.struct_dim

        self.mlp = nn.Sequential(
            nn.Linear(self.input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, trunk_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(trunk_dim),
        )
        self.fine_head = nn.Linear(trunk_dim, self.n_fine_bins)
        self.offset_head = nn.Linear(trunk_dim, 1)
        self.reg_head = nn.Linear(trunk_dim, 1)
        with torch.no_grad():
            nn.init.normal_(self.reg_head.weight, mean=0.0, std=0.01)
            self.reg_head.bias.fill_(
                0.5 * (float(torch.log10(edges[0])) + float(torch.log10(edges[-1])))
            )

        self.use_dataset_aux = bool(use_dataset_aux)
        self.use_language_aux = bool(use_language_aux)
        self.use_format_aux = bool(use_format_aux)
        self.use_length_aux = bool(use_length_aux)
        self.dataset_head = nn.Linear(trunk_dim, dataset_classes) if self.use_dataset_aux else None
        self.language_head = nn.Linear(trunk_dim, language_classes) if self.use_language_aux else None
        self.format_head = nn.Linear(trunk_dim, format_classes) if self.use_format_aux else None
        self.length_head = nn.Linear(trunk_dim, length_classes) if self.use_length_aux else None
        self.dataset_classes = dataset_classes
        self.language_classes = language_classes
        self.format_classes = format_classes
        self.length_classes = length_classes

    def _encode_segment(self, ids: torch.Tensor) -> torch.Tensor:
        bsz = ids.shape[0]
        if ids.shape[1] == 0:
            return torch.zeros(
                bsz, self.seg_pool_vectors * self.embed_dim,
                device=ids.device, dtype=self.token_low_rank.proj.weight.dtype,
            )
        mask = ids.ne(self.pad_id)
        x = self.token_low_rank(ids) * mask.unsqueeze(-1).to(self.token_low_rank.proj.weight.dtype)
        for block in self.conv_blocks:
            x = block(x, mask)
        mean, maxv, chunk_mean, chunk_max = mean_max_chunk_pool(x, mask, self.num_chunks)
        attn = self.attn_pool(x, mask)
        return torch.cat([mean, maxv, attn, chunk_mean, chunk_max], dim=-1)

    def forward(
        self,
        head_ids: torch.Tensor,
        tail_ids: torch.Tensor,
        struct_num: torch.Tensor,
        format_ids: torch.Tensor,
        language_ids: torch.Tensor,
    ) -> Dict[str, object]:
        if struct_num.shape[-1] != self.numeric_struct_dim:
            raise ValueError(
                f"struct_num last dim must be {self.numeric_struct_dim}, got {tuple(struct_num.shape)}"
            )
        head_pool = self._encode_segment(head_ids)
        tail_pool = self._encode_segment(tail_ids)
        fmt = self.format_emb(format_ids)
        lang = self.language_emb(language_ids)
        struct = torch.cat([struct_num, fmt, lang], dim=-1)

        pooled = torch.cat([head_pool, tail_pool, struct], dim=-1)
        trunk = self.mlp(pooled)

        fine_logits = self.fine_head(trunk)
        fine_probs = torch.softmax(fine_logits, dim=-1)
        base_log10 = (fine_probs * self.fine_log_centers).sum(dim=-1)
        offset = 0.5 * self.fine_log_width * torch.tanh(self.offset_head(trunk).squeeze(-1))
        log10_expect = base_log10 + offset
        log10_reg = self.reg_head(trunk).squeeze(-1)
        log10_pred = log10_reg if self.direct_regression else log10_expect
        pred_b = torch.pow(10.0, log10_pred)
        coarse_probs = fine_probs.view(-1, self.n_bins, self.fine_per_coarse).sum(dim=-1)

        out: Dict[str, object] = {
            "fine_logits": fine_logits,
            "fine_probs": fine_probs,
            "bin_probs": coarse_probs,
            "log10_pred": log10_pred,
            "log10_expect": log10_expect,
            "log10_reg": log10_reg,
            "pred_b": pred_b,
            "offset": offset,
        }
        aux_logits: Dict[str, torch.Tensor] = {}
        if self.dataset_head is not None:
            aux_logits["dataset"] = self.dataset_head(trunk)
        if self.language_head is not None:
            aux_logits["language"] = self.language_head(trunk)
        if self.format_head is not None:
            aux_logits["format"] = self.format_head(trunk)
        if self.length_head is not None:
            aux_logits["length"] = self.length_head(trunk)
        out["aux_logits"] = aux_logits
        return out

    def parameter_report(self) -> Dict[str, int]:
        def n(m):
            return sum(p.numel() for p in m.parameters()) if m is not None else 0

        parts = {
            "token_embedding_lowrank": n(self.token_low_rank),
            "conv_blocks": n(self.conv_blocks),
            "attention_pool": n(self.attn_pool),
            "format_language_embeddings": n(self.format_emb) + n(self.language_emb),
            "mlp": n(self.mlp),
            "fine_head": n(self.fine_head),
            "offset_head": n(self.offset_head),
            "reg_head": n(self.reg_head),
            "aux_heads": n(self.dataset_head) + n(self.language_head) + n(self.format_head) + n(self.length_head),
        }
        parts["total"] = sum(parts.values())
        return parts


def build_model_v8_from_config(config: dict, pad_id: int = 0) -> SizePrintV8:
    mc = config["model"]
    aux = mc.get("aux_tasks", {})
    return SizePrintV8(
        vocab_size=int(config["vocab_size"]),
        embed_dim=int(config["embedding_dim"]),
        embed_rank=int(mc.get("embed_rank", 48)),
        num_conv_blocks=int(mc.get("num_conv_blocks", 3)),
        conv_kernels=tuple(int(x) for x in mc.get("conv_kernels", [3, 5, 7])),
        num_chunks=int(mc.get("num_chunks", 4)),
        bin_edges_b=[float(x) for x in config["bins"]["edges_b"]],
        fine_bins=int(mc.get("fine_bins", 60)),
        numeric_struct_dim=int(mc["numeric_struct_dim"]),
        format_classes=int(mc["format_classes"]),
        format_emb_dim=int(mc["format_emb_dim"]),
        language_classes=int(mc["language_classes"]),
        language_emb_dim=int(mc["language_emb_dim"]),
        hidden_dim=int(mc["hidden_dim"]),
        trunk_dim=int(mc["trunk_dim"]),
        attn_hidden=int(mc["attn_hidden"]),
        dropout=float(mc["dropout"]),
        dataset_classes=int(mc["dataset_classes"]),
        length_classes=int(mc["length_classes"]),
        use_dataset_aux=bool(aux.get("dataset", False)),
        use_language_aux=bool(aux.get("language", True)),
        use_format_aux=bool(aux.get("format", True)),
        use_length_aux=bool(aux.get("length", True)),
        direct_regression=bool(mc.get("direct_regression", True)),
        pad_id=pad_id,
    )


def check_budget_v8(model: nn.Module, max_params: int = 2_000_000) -> int:
    total = sum(p.numel() for p in model.parameters())
    if total > max_params:
        raise ValueError(f"Parameter budget exceeded: {total:,} > {max_params:,}")
    return total


if __name__ == "__main__":
    m = SizePrintV8()
    print(m.parameter_report())
    print("total actual:", sum(p.numel() for p in m.parameters()))
    check_budget_v8(m)
    B = 2
    out = m(
        head_ids=torch.randint(1, 17781, (B, 10)),
        tail_ids=torch.zeros((B, 0), dtype=torch.long),
        struct_num=torch.zeros((B, 60)),
        format_ids=torch.zeros((B,), dtype=torch.long),
        language_ids=torch.zeros((B,), dtype=torch.long),
    )
    print({k: tuple(v.shape) for k, v in out.items() if isinstance(v, torch.Tensor)})
    print("aux:", {k: tuple(v.shape) for k, v in out["aux_logits"].items()})