#!/usr/bin/env python3
"""SizePrint v7 模型：局部卷积 + 注意力池化 + 12 档软分类 + 双边距离。

结构（2M 参数预算内）：
  文本头/尾 -> token embedding(104) -> 深度可分离 1D 卷积(k=3)
           -> [头/尾各自 mean / max / attention pooling] 6×104
           -> 拼 32 维结构特征（24 数值 + 4 格式嵌入 + 4 语言嵌入）= 656
           -> MLP 656 -> 160 -> 96
           -> 12 档分类头 + 双边距离头（u_low, u_high）+ 多任务辅助头
  最终 log10(参数量) = Σ p_i·log10(下界_i) + u·Σ p_i·档宽_i
  其中 u = 0.5 * (u_low + (1 - u_high))，训练时额外约束 u_low + u_high ≈ 1。

注意：双边距离是模型输出/训练目标，不能作为推理输入（否则泄题）。
"""
from __future__ import annotations

import math
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F


class LocalConvBlock(nn.Module):
    """深度可分离 1D 卷积（depthwise k=3 + pointwise 1x1）+ 残差 + LayerNorm。"""

    def __init__(self, dim: int, kernel_size: int = 3):
        super().__init__()
        self.depthwise = nn.Conv1d(
            dim, dim, kernel_size=kernel_size, padding=kernel_size // 2, groups=dim, bias=True
        )
        self.pointwise = nn.Conv1d(dim, dim, kernel_size=1, bias=True)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x: [B, L, D], mask: [B, L] bool
        h = x * mask.unsqueeze(-1).to(x.dtype)
        h = h.transpose(1, 2)  # [B, D, L]
        h = self.depthwise(h)
        h = F.gelu(h)
        h = self.pointwise(h)
        h = h.transpose(1, 2)  # [B, L, D]
        h = h * mask.unsqueeze(-1).to(x.dtype)
        return self.norm(x + h) * mask.unsqueeze(-1).to(x.dtype)


class AttentionPool(nn.Module):
    """共享的小打分器：Linear(D, hidden) -> Tanh -> Linear(hidden, 1)。"""

    def __init__(self, dim: int, hidden: int = 16):
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x: [B, L, D], mask: [B, L] bool
        logits = self.score(x).squeeze(-1)
        logits = logits.masked_fill(~mask, -1e9)
        weights = torch.softmax(logits, dim=1) * mask.to(x.dtype)
        return torch.bmm(weights.unsqueeze(1), x).squeeze(1)

    @staticmethod
    def mean_max(x: torch.Tensor, mask: torch.Tensor):
        m = mask.to(x.dtype).unsqueeze(-1)
        denom = m.sum(dim=1).clamp(min=1.0)
        mean = (x * m).sum(dim=1) / denom
        has_any = mask.any(dim=1, keepdim=True).to(x.dtype)
        neg = torch.full_like(x, -1e4)
        maxv = torch.max(torch.where(mask.unsqueeze(-1), x, neg), dim=1).values
        maxv = maxv * has_any
        return mean, maxv


class SizePrintV7(nn.Module):
    def __init__(
        self,
        vocab_size: int = 17781,
        embed_dim: int = 104,
        bin_edges_b: List[float] | None = None,
        numeric_struct_dim: int = 24,
        format_classes: int = 8,
        format_emb_dim: int = 4,
        language_classes: int = 8,
        language_emb_dim: int = 4,
        hidden_dim: int = 160,
        trunk_dim: int = 96,
        attn_hidden: int = 16,
        dropout: float = 0.1,
        dataset_classes: int = 10,
        length_classes: int = 8,
        use_dataset_aux: bool = True,
        use_language_aux: bool = True,
        use_format_aux: bool = True,
        use_length_aux: bool = True,
        pad_id: int = 0,
    ):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.embed_dim = int(embed_dim)
        self.numeric_struct_dim = int(numeric_struct_dim)
        self.format_emb_dim = int(format_emb_dim)
        self.language_emb_dim = int(language_emb_dim)
        self.struct_dim = self.numeric_struct_dim + self.format_emb_dim + self.language_emb_dim
        assert self.struct_dim == 32, f"struct_dim should be 32, got {self.struct_dim}"
        self.hidden_dim = int(hidden_dim)
        self.trunk_dim = int(trunk_dim)
        self.pad_id = int(pad_id)

        if bin_edges_b is None:
            lo, hi, n_bins = 1.24, 10000.0, 12
            r = (hi / lo) ** (1.0 / n_bins)
            bin_edges_b = [lo * (r ** i) for i in range(n_bins + 1)]
        self.n_bins = len(bin_edges_b) - 1
        edges = torch.tensor(bin_edges_b, dtype=torch.float32)
        log_edges = torch.log10(edges)
        self.register_buffer("bin_edges_b", edges)
        self.register_buffer("bin_log_lo", log_edges[:-1])
        self.register_buffer("bin_log_width", log_edges[1:] - log_edges[:-1])

        # 词嵌入：17,781 × 104 = 1,849,224
        self.token_emb = nn.Embedding(self.vocab_size, self.embed_dim, padding_idx=self.pad_id)
        nn.init.normal_(self.token_emb.weight, mean=0.0, std=1.0 / math.sqrt(self.embed_dim))
        with torch.no_grad():
            self.token_emb.weight[self.pad_id].zero_()

        # 局部编码：深度可分离卷积
        self.local_conv = LocalConvBlock(self.embed_dim, kernel_size=3)

        # 头/尾池化：mean + max（原有）+ attention（新增）
        self.attn_pool = AttentionPool(self.embed_dim, hidden=attn_hidden)

        # 结构特征里的格式/语言小嵌入（32 维里占 4+4）
        self.format_emb = nn.Embedding(format_classes, format_emb_dim)
        self.language_emb = nn.Embedding(language_classes, language_emb_dim)

        input_dim = self.embed_dim * 6 + self.struct_dim  # 104*6 + 32 = 656
        self.input_dim = input_dim

        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, trunk_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(trunk_dim),
        )

        # 12 档分类头（软标签）+ 双边距离头（u_low, u_high）
        self.bin_head = nn.Linear(trunk_dim, self.n_bins)
        self.dist_head = nn.Linear(trunk_dim, 2)

        # 多任务辅助头（3：语言/格式/长度/数据集）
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

    def _encode_segment(self, ids: torch.Tensor):
        bsz = ids.shape[0]
        if ids.shape[1] == 0:
            z = torch.zeros(bsz, self.embed_dim, device=ids.device, dtype=self.token_emb.weight.dtype)
            return z, z, z
        mask = ids.ne(self.pad_id)
        x = self.token_emb(ids) * mask.unsqueeze(-1).to(self.token_emb.weight.dtype)
        x = self.local_conv(x, mask)
        mean, maxv = AttentionPool.mean_max(x, mask)
        attn = self.attn_pool(x, mask)
        return mean, maxv, attn

    def forward(
        self,
        head_ids: torch.Tensor,
        tail_ids: torch.Tensor,
        struct_num: torch.Tensor,
        format_ids: torch.Tensor,
        language_ids: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        if struct_num.shape[-1] != self.numeric_struct_dim:
            raise ValueError(
                f"struct_num last dim must be {self.numeric_struct_dim}, got {tuple(struct_num.shape)}"
            )
        h_mean, h_max, h_attn = self._encode_segment(head_ids)
        t_mean, t_max, t_attn = self._encode_segment(tail_ids)

        fmt = self.format_emb(format_ids)
        lang = self.language_emb(language_ids)
        struct = torch.cat([struct_num, fmt, lang], dim=-1)

        pooled = torch.cat([h_mean, h_max, h_attn, t_mean, t_max, t_attn, struct], dim=-1)
        trunk = self.mlp(pooled)

        bin_logits = self.bin_head(trunk)
        bin_probs = torch.softmax(bin_logits, dim=-1)
        dist_raw = self.dist_head(trunk)
        u_low = torch.sigmoid(dist_raw[:, 0])
        u_high = torch.sigmoid(dist_raw[:, 1])
        u = torch.clamp(0.5 * (u_low + (1.0 - u_high)), 0.0, 1.0)

        # 档位下界期望 + 档内相对位置 × 期望档宽
        base_log10 = (bin_probs * self.bin_log_lo).sum(dim=-1)
        expected_width = (bin_probs * self.bin_log_width).sum(dim=-1)
        log10_pred = base_log10 + u * expected_width
        pred_b = torch.pow(10.0, log10_pred)

        out = {
            "bin_logits": bin_logits,
            "bin_probs": bin_probs,
            "dist_raw": dist_raw,
            "u_low": u_low,
            "u_high": u_high,
            "u": u,
            "log10_pred": log10_pred,
            "pred_b": pred_b,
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
        def n(m: nn.Module | None) -> int:
            return sum(p.numel() for p in m.parameters()) if m is not None else 0

        parts = {
            "token_embedding": n(self.token_emb),
            "local_conv": n(self.local_conv),
            "attention_pool": n(self.attn_pool),
            "format_language_embeddings": n(self.format_emb) + n(self.language_emb),
            "mlp": n(self.mlp),
            "bin_head": n(self.bin_head),
            "dist_head": n(self.dist_head),
            "aux_heads": n(self.dataset_head) + n(self.language_head) + n(self.format_head) + n(self.length_head),
        }
        parts["total"] = sum(parts.values())
        return parts


def check_budget(model: nn.Module, max_params: int = 2_000_000) -> int:
    total = sum(p.numel() for p in model.parameters())
    if total > max_params:
        raise ValueError(f"Parameter budget exceeded: {total:,} > {max_params:,}")
    return total


if __name__ == "__main__":
    m = SizePrintV7()
    report = m.parameter_report()
    print(report)
    print("total actual:", sum(p.numel() for p in m.parameters()))
    check_budget(m)
    B = 2
    out = m(
        head_ids=torch.randint(1, 17781, (B, 10)),
        tail_ids=torch.zeros((B, 0), dtype=torch.long),
        struct_num=torch.zeros((B, 24)),
        format_ids=torch.zeros((B,), dtype=torch.long),
        language_ids=torch.zeros((B,), dtype=torch.long),
    )
    print({k: tuple(v.shape) for k, v in out.items() if isinstance(v, torch.Tensor)})
    print("aux:", {k: tuple(v.shape) for k, v in out["aux_logits"].items()})
    print("log10_pred:", out["log10_pred"].tolist())