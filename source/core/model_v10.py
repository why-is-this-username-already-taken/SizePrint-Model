#!/usr/bin/env python3
"""SizePrint V10：在 V9 的 2M 预算内继续补结构分支与模型家族辅助头。

相对 V9：
1. 结构特征不再只靠拼接后被文本特征淹没，先过独立 MLP 再与原始结构特征拼回；
2. 增加可选模型家族分类辅助头（训练时只做正则，不参与推理）；
3. 保持 V9 的 4 头注意力池化与 Huber δ=0.5 连续回归。
"""
from __future__ import annotations

import torch
import torch.nn as nn

from model_v9 import SizePrintV9, check_budget_v9


class SizePrintV10(SizePrintV9):
    def __init__(
        self,
        *args,
        struct_emb_dim: int = 48,
        family_classes: int = 20,
        use_family_aux: bool = False,
        use_family_offset: bool = True,
        use_open_aux: bool = True,
        use_open_offset: bool = True,
        open_classes: int = 2,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.struct_emb_dim = int(struct_emb_dim)
        self.use_family_aux = bool(use_family_aux)
        self.use_family_offset = bool(use_family_offset and use_family_aux)
        self.family_classes = int(family_classes)
        self.struct_encoder = nn.Sequential(
            nn.LayerNorm(self.struct_dim),
            nn.Linear(self.struct_dim, 96),
            nn.GELU(),
            nn.Linear(96, self.struct_emb_dim),
            nn.GELU(),
        )
        self.input_dim = 2 * self.seg_dim + self.struct_dim + self.struct_emb_dim
        self.mlp = nn.Sequential(
            nn.LayerNorm(self.input_dim),
            nn.Linear(self.input_dim, self.hidden_dim),
            nn.GELU(),
            nn.Dropout(self.mlp[2].p if isinstance(self.mlp, nn.Sequential) else 0.1),
            nn.Linear(self.hidden_dim, self.trunk_dim),
            nn.GELU(),
            nn.Dropout(self.mlp[2].p if isinstance(self.mlp, nn.Sequential) else 0.1),
            nn.LayerNorm(self.trunk_dim),
        )
        self.family_head = nn.Linear(self.trunk_dim, self.family_classes) if self.use_family_aux else None
        self.family_offset = nn.Parameter(torch.zeros(self.family_classes)) if self.use_family_offset else None
        self.use_open_aux = bool(use_open_aux)
        self.open_classes = int(open_classes)
        self.open_head = nn.Linear(self.trunk_dim, self.open_classes) if self.use_open_aux else None
        self.use_open_offset = bool(use_open_offset and self.use_open_aux)
        self.open_offset = nn.Parameter(torch.zeros(self.open_classes)) if self.use_open_offset else None
        # 验证集拟合的家族/公开概率后校准偏移，不写入 state_dict，由 config["calibration"] 注入。
        self.register_buffer("calib_family_shift", torch.zeros(self.family_classes), persistent=False)
        self.register_buffer("calib_open_shift", torch.zeros(self.open_classes), persistent=False)

    def forward(self, head_ids, tail_ids, struct_num, format_ids, language_ids, family_ids=None):
        fmt = self.format_emb(format_ids)
        lang = self.language_emb(language_ids)
        struct_raw = torch.cat([struct_num, fmt, lang], dim=-1)
        head_pool = self._encode_segment(head_ids)
        tail_pool = self._encode_segment(tail_ids)
        struct_feat = self.struct_encoder(struct_raw)
        pooled = torch.cat([head_pool, tail_pool, struct_raw, struct_feat], dim=-1)
        trunk = self.mlp(pooled)

        fine_logits = self.fine_head(trunk)
        fine_probs = torch.softmax(fine_logits, dim=-1)
        base_log10 = (fine_probs * self.fine_log_centers).sum(dim=-1)
        offset = 0.5 * self.fine_log_width * torch.tanh(self.offset_head(trunk).squeeze(-1))
        log10_expect = base_log10 + offset
        log10_reg = self.reg_head(trunk).squeeze(-1)
        family_logits = self.family_head(trunk) if self.family_head is not None else None
        open_logits = self.open_head(trunk) if self.open_head is not None else None
        log10_pred = log10_reg if self.direct_regression else log10_expect
        if self.use_family_offset and family_logits is not None:
            family_probs = torch.softmax(family_logits, dim=-1)
            log10_pred = log10_pred + (family_probs * self.family_offset).sum(dim=-1)
        if self.open_offset is not None and open_logits is not None:
            open_probs = torch.softmax(open_logits, dim=-1)
            log10_pred = log10_pred + (open_probs * self.open_offset).sum(dim=-1)
        if family_logits is not None:
            family_probs = torch.softmax(family_logits, dim=-1)
            log10_pred = log10_pred + (family_probs * self.calib_family_shift).sum(dim=-1)
        if open_logits is not None:
            open_probs = torch.softmax(open_logits, dim=-1)
            log10_pred = log10_pred + (open_probs * self.calib_open_shift).sum(dim=-1)
        pred_b = torch.pow(10.0, log10_pred)
        coarse_probs = fine_probs.view(-1, self.n_bins, self.fine_per_coarse).sum(dim=-1)

        out = {
            "fine_logits": fine_logits,
            "fine_probs": fine_probs,
            "bin_probs": coarse_probs,
            "log10_pred": log10_pred,
            "log10_expect": log10_expect,
            "log10_reg": log10_reg,
            "pred_b": pred_b,
            "offset": offset,
        }
        aux_logits = {}
        if self.dataset_head is not None:
            aux_logits["dataset"] = self.dataset_head(trunk)
        if self.language_head is not None:
            aux_logits["language"] = self.language_head(trunk)
        if self.format_head is not None:
            aux_logits["format"] = self.format_head(trunk)
        if self.length_head is not None:
            aux_logits["length"] = self.length_head(trunk)
        if family_logits is not None:
            aux_logits["family"] = family_logits
        if open_logits is not None:
            aux_logits["open"] = open_logits
        out["aux_logits"] = aux_logits
        return out

    def parameter_report(self):
        def n(m):
            return sum(p.numel() for p in m.parameters()) if m is not None else 0
        parts = {
            "token_embedding_lowrank": n(self.token_low_rank),
            "conv_blocks": n(self.conv_blocks),
            "attention_pool": n(self.attn_pool),
            "format_language_embeddings": n(self.format_emb) + n(self.language_emb),
            "struct_encoder": n(self.struct_encoder),
            "mlp": n(self.mlp),
            "heads": n(self.fine_head) + n(self.offset_head) + n(self.reg_head),
            "aux_heads": n(self.dataset_head) + n(self.language_head) + n(self.format_head) + n(self.length_head) + n(self.family_head),
            "family_offset": int(self.family_offset.numel()) if self.family_offset is not None else 0,
            "open_head_offset": n(self.open_head) + (int(self.open_offset.numel()) if self.open_offset is not None else 0),
        }
        parts["total"] = sum(v for k, v in parts.items() if k != "total")
        return parts


def build_model_v10_from_config(config: dict, pad_id: int = 0) -> SizePrintV10:
    mc = config["model"]
    aux = mc.get("aux_tasks", {})
    from features_v8 import NUM_FINE_BINS

    model = SizePrintV10(
        vocab_size=int(config["vocab_size"]),
        embed_dim=int(config["embedding_dim"]),
        embed_rank=int(mc.get("embed_rank", 48)),
        num_conv_blocks=int(mc.get("num_conv_blocks", 3)),
        conv_kernels=tuple(int(x) for x in mc.get("conv_kernels", [3, 5, 7])),
        num_chunks=int(mc.get("num_chunks", 4)),
        bin_edges_b=[float(x) for x in config["bins"]["edges_b"]],
        fine_bins=int(mc.get("fine_bins", NUM_FINE_BINS)),
        numeric_struct_dim=int(mc["numeric_struct_dim"]),
        format_classes=int(mc["format_classes"]),
        format_emb_dim=int(mc["format_emb_dim"]),
        language_classes=int(mc["language_classes"]),
        language_emb_dim=int(mc["language_emb_dim"]),
        hidden_dim=int(mc["hidden_dim"]),
        trunk_dim=int(mc["trunk_dim"]),
        attn_hidden=int(mc["attn_hidden"]),
        attn_heads=int(mc.get("attn_heads", 4)),
        dropout=float(mc["dropout"]),
        dataset_classes=int(mc["dataset_classes"]),
        length_classes=int(mc["length_classes"]),
        use_dataset_aux=bool(aux.get("dataset", False)),
        use_language_aux=bool(aux.get("language", True)),
        use_format_aux=bool(aux.get("format", True)),
        use_length_aux=bool(aux.get("length", True)),
        direct_regression=bool(mc.get("direct_regression", True)),
        pad_id=pad_id,
        use_std_pool=bool(mc.get("use_std_pool", False)),
        struct_emb_dim=int(mc.get("struct_emb_dim", 48)),
        family_classes=int(mc.get("family_classes", 20)),
        use_family_aux=bool(aux.get("family", False)),
        use_family_offset=bool(mc.get("use_family_offset", True)),
        use_open_aux=bool(aux.get("open", True)),
        use_open_offset=bool(mc.get("use_open_offset", True)),
        open_classes=int(mc.get("open_classes", 2)),
    )
    cal = config.get("calibration") or {}
    if cal.get("family_shift") and model.calib_family_shift.shape[0] == len(cal["family_shift"]):
        with torch.no_grad():
            model.calib_family_shift.copy_(torch.tensor(cal["family_shift"], dtype=torch.float32))
    if cal.get("open_shift") and model.calib_open_shift.shape[0] == len(cal["open_shift"]):
        with torch.no_grad():
            model.calib_open_shift.copy_(torch.tensor(cal["open_shift"], dtype=torch.float32))
    return model


def check_budget_v10(model: nn.Module, max_params: int = 2_000_000) -> int:
    return check_budget_v9(model, max_params)
