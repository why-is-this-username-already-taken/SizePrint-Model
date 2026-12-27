#!/usr/bin/env python3
"""SizePrint V14：吸收文献中的门控卷积、通道注意力和双路径思路。

在 V13 的“压缩 MLP + 膨胀卷积 + 头尾交互 + 结构门控”基础上新增：
1. 注意力门控残差：depthwise k=3 卷积生成逐位置/逐通道门控，零初始化时等价恒等；
2. SE 通道重标定：全局均值 -> 小瓶颈 MLP -> 通道缩放，零初始化时等价恒等；
3. 词法原始路径：直接用 token 嵌入的 mean/max 经低维投影后残差加入 trunk，
   保留卷积非线性前的词频/搭配指纹，对应文献中的 stylometric + semantic 双路径。
所有新增分支初始输出为 0 或恒等变换，可从 V10/V13 权重暖启动。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from model_v9 import pool_segment
from model_v13 import SizePrintV13


class AttentionGateResidual(nn.Module):
    def __init__(self, dim, kernel=3):
        super().__init__()
        self.conv = nn.Conv1d(dim, dim, kernel_size=kernel, padding=kernel // 2, groups=dim, bias=True)
        nn.init.zeros_(self.conv.weight)
        nn.init.zeros_(self.conv.bias)

    def forward(self, x, mask):
        m = mask.unsqueeze(-1).to(x.dtype)
        h = (x * m).transpose(1, 2)
        gate = self.conv(h).transpose(1, 2)
        scale = 2.0 * torch.sigmoid(gate)
        return x * scale * m


class SEChannelGate(nn.Module):
    def __init__(self, dim, reduction=4):
        super().__init__()
        hidden = max(8, dim // reduction)
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x, mask):
        m = mask.to(x.dtype).unsqueeze(-1)
        denom = m.sum(dim=1).clamp(min=1.0)
        mean = (x * m).sum(dim=1) / denom
        gate = torch.tanh(self.fc2(F.gelu(self.fc1(mean))))
        return x * (1.0 + gate.unsqueeze(1)) * m


class SizePrintV14(SizePrintV13):
    def __init__(self, *args, use_attention_gate: bool = True,
                 use_se_gate: bool = True, use_lexical_branch: bool = True,
                 lexical_dim: int = 32, use_family_input: bool = False,
                 family_input_dim: int = 4, family_hard_gate: bool = True,
                 use_grader_head: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self.use_attention_gate = bool(use_attention_gate)
        self.use_se_gate = bool(use_se_gate)
        self.use_lexical_branch = bool(use_lexical_branch)
        self.attention_gate = AttentionGateResidual(self.embed_dim) if self.use_attention_gate else None
        self.se_gate = SEChannelGate(self.embed_dim) if self.use_se_gate else None
        self.lexical_dim = int(lexical_dim)
        if self.use_lexical_branch:
            self.lex_proj = nn.Sequential(
                nn.LayerNorm(2 * self.embed_dim),
                nn.Linear(2 * self.embed_dim, self.lexical_dim),
                nn.GELU(),
            )
            self.lex_out = nn.Linear(2 * self.lexical_dim, self.trunk_dim)
            nn.init.zeros_(self.lex_out.weight)
            nn.init.zeros_(self.lex_out.bias)
        else:
            self.lex_proj = None
            self.lex_out = None
        self.use_family_input = bool(use_family_input)
        self.family_input_dim = int(family_input_dim)
        self.family_hard_gate = bool(family_hard_gate)
        if self.use_family_input:
            self.family_input_embed = nn.Embedding(self.family_classes, self.family_input_dim)
            nn.init.normal_(self.family_input_embed.weight, mean=0.0, std=0.02)
            self.family_input_proj = nn.Linear(self.family_input_dim, self.trunk_dim)
            nn.init.zeros_(self.family_input_proj.weight)
            nn.init.zeros_(self.family_input_proj.bias)
        else:
            self.family_input_embed = None
            self.family_input_proj = None
        self.use_grader_head = bool(use_grader_head)
        self.grader_head = nn.Linear(self.trunk_dim, 1) if self.use_grader_head else None

    def _encode_segment_v14(self, ids):
        bsz, seq_len = ids.shape
        dtype = self.token_low_rank.proj.weight.dtype
        zero_pool = torch.zeros(bsz, self.seg_dim, device=ids.device, dtype=dtype)
        zero_sum = torch.zeros(
            bsz, self.num_fusion_layers * 2 * self.embed_dim,
            device=ids.device, dtype=dtype,
        )
        zero_raw = torch.zeros(bsz, 2 * self.embed_dim, device=ids.device, dtype=dtype)
        if seq_len == 0:
            return zero_pool, zero_sum, zero_raw
        mask = ids.ne(self.pad_id)
        raw = self.token_low_rank(ids) * mask.unsqueeze(-1).to(dtype)
        x = raw
        layer_summaries = []
        for i, block in enumerate(self.conv_blocks):
            x = block(x, mask)
            if i < self.num_fusion_layers:
                m = mask.to(x.dtype).unsqueeze(-1)
                denom = m.sum(dim=1).clamp(min=1.0)
                mean = (x * m).sum(dim=1) / denom
                has_any = mask.any(dim=1, keepdim=True).to(x.dtype)
                neg = torch.full_like(x, -1e4)
                maxv = torch.max(torch.where(mask.unsqueeze(-1), x, neg), dim=1).values * has_any
                layer_summaries.append(torch.cat([mean, maxv], dim=-1))
        if self.attention_gate is not None:
            x = self.attention_gate(x, mask)
        if self.se_gate is not None:
            x = self.se_gate(x, mask)

        rm = mask.to(raw.dtype).unsqueeze(-1)
        rden = rm.sum(dim=1).clamp(min=1.0)
        rmean = (raw * rm).sum(dim=1) / rden
        rhas = mask.any(dim=1, keepdim=True).to(raw.dtype)
        rneg = torch.full_like(raw, -1e4)
        rmax = torch.max(torch.where(mask.unsqueeze(-1), raw, rneg), dim=1).values * rhas
        raw_summary = torch.cat([rmean, rmax], dim=-1)

        mean, maxv, std, cmean, cmax = pool_segment(x, mask, self.num_chunks, self.use_std_pool)
        pieces = [mean, maxv, self.attn_pool(x, mask)]
        if std is not None:
            pieces.append(std)
        pieces.extend([cmean, cmax])
        pooled = torch.cat(pieces, dim=-1)
        summary = torch.cat(layer_summaries, dim=-1) if layer_summaries else torch.zeros(
            bsz, 0, device=x.device, dtype=x.dtype
        )
        return pooled, summary, raw_summary

    def forward(self, head_ids, tail_ids, struct_num, format_ids, language_ids, family_ids=None):
        fmt = self.format_emb(format_ids)
        lang = self.language_emb(language_ids)
        struct_raw = torch.cat([struct_num, fmt, lang], dim=-1)
        head_pool, head_layers, head_raw = self._encode_segment_v14(head_ids)
        tail_pool, tail_layers, tail_raw = self._encode_segment_v14(tail_ids)
        struct_feat = self.struct_encoder(struct_raw)
        pooled = torch.cat([head_pool, tail_pool, struct_raw, struct_feat], dim=-1)
        trunk = self.mlp(pooled)
        family_provided = None
        if self.use_family_input and family_ids is not None:
            fid = family_ids.long().clamp(min=0, max=self.family_classes - 1)
            fam_emb = self.family_input_embed(fid)
            trunk = trunk + self.family_input_proj(fam_emb)
            if self.family_hard_gate:
                family_provided = F.one_hot(fid, num_classes=self.family_classes).to(dtype=trunk.dtype)

        if self.layer_fuse_proj is not None and self.layer_fuse_out is not None:
            h = self.layer_fuse_proj(head_layers)
            t = self.layer_fuse_proj(tail_layers)
            trunk = trunk + self.layer_fuse_out(torch.cat([h, t], dim=-1))
        if self.cross_proj is not None and self.cross_out is not None:
            hc = head_pool[:, :2 * self.embed_dim]
            tc = tail_pool[:, :2 * self.embed_dim]
            cross_in = torch.cat([hc * tc, (hc - tc).abs()], dim=-1)
            trunk = trunk + self.cross_out(self.cross_proj(cross_in))
        if self.struct_gate is not None:
            gate = self.struct_gate(struct_raw)
            scale, shift = gate.chunk(2, dim=-1)
            trunk = trunk * (1.0 + scale) + shift
        if self.lex_proj is not None and self.lex_out is not None:
            lh = self.lex_proj(head_raw)
            lt = self.lex_proj(tail_raw)
            trunk = trunk + self.lex_out(torch.cat([lh, lt], dim=-1))

        fine_logits = self.fine_head(trunk)
        fine_probs = torch.softmax(fine_logits, dim=-1)
        base_log10 = (fine_probs * self.fine_log_centers).sum(dim=-1)
        offset = 0.5 * self.fine_log_width * torch.tanh(self.offset_head(trunk).squeeze(-1))
        log10_expect = base_log10 + offset
        log10_reg = self.reg_head(trunk).squeeze(-1)
        family_logits = self.family_head(trunk) if self.family_head is not None else None
        open_logits = self.open_head(trunk) if self.open_head is not None else None
        reg_dist_alpha = getattr(self, "reg_dist_alpha", None)
        if reg_dist_alpha is not None:
            a = float(reg_dist_alpha)
            log10_pred = a * log10_reg + (1.0 - a) * log10_expect
        else:
            log10_pred = log10_reg if self.direct_regression else log10_expect
        if self.use_family_offset and family_logits is not None:
            family_probs = family_provided if family_provided is not None else torch.softmax(family_logits, dim=-1)
            log10_pred = log10_pred + (family_probs * self.family_offset).sum(dim=-1)
        if self.open_offset is not None and open_logits is not None:
            open_probs = torch.softmax(open_logits, dim=-1)
            log10_pred = log10_pred + (open_probs * self.open_offset).sum(dim=-1)
        if self.family_moe is not None and family_logits is not None:
            gate_f = (family_provided.detach() if family_provided is not None else torch.softmax(family_logits, dim=-1).detach())
            expert_values = self.family_moe(trunk)
            log10_pred = log10_pred + (gate_f * expert_values).sum(dim=-1)
        if self.open_expert is not None and open_logits is not None:
            gate_o = torch.softmax(open_logits, dim=-1).detach()
            log10_pred = log10_pred + (gate_o * self.open_expert(trunk)).sum(dim=-1)
        if family_logits is not None:
            family_probs = family_provided if family_provided is not None else torch.softmax(family_logits, dim=-1)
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
        if self.grader_head is not None:
            out["grader_logit"] = self.grader_head(trunk).squeeze(-1)
        return out

    def parameter_report(self):
        parts = super().parameter_report()
        def n(m):
            return sum(p.numel() for p in m.parameters()) if m is not None else 0
        parts["attention_gate"] = n(self.attention_gate)
        parts["se_gate"] = n(self.se_gate)
        parts["lexical_branch"] = n(self.lex_proj) + n(self.lex_out)
        parts["family_input"] = n(self.family_input_embed) + n(self.family_input_proj)
        parts["grader_head"] = n(self.grader_head)
        parts["total"] = sum(v for k, v in parts.items() if k != "total")
        return parts


def build_model_v14_from_config(config: dict, pad_id: int = 0) -> SizePrintV14:
    mc = config["model"]
    aux = mc.get("aux_tasks", {})
    from features_v8 import NUM_FINE_BINS

    model = SizePrintV14(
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
        num_fusion_layers=int(mc.get("num_fusion_layers", 3)),
        layer_fuse_dim=int(mc.get("layer_fuse_dim", 32)),
        family_moe_hidden=int(mc.get("family_moe_hidden", 24)),
        use_family_moe=bool(mc.get("use_family_moe", True)),
        use_open_expert=bool(mc.get("use_open_expert", True)),
        dilated_blocks=int(mc.get("dilated_blocks", 1)),
        dilation=int(mc.get("dilation", 2)),
        use_cross_branch=bool(mc.get("use_cross_branch", True)),
        cross_dim=int(mc.get("cross_dim", 32)),
        use_struct_gate=bool(mc.get("use_struct_gate", True)),
        struct_gate_dim=int(mc.get("struct_gate_dim", 32)),
        use_attention_gate=bool(mc.get("use_attention_gate", True)),
        use_se_gate=bool(mc.get("use_se_gate", True)),
        use_lexical_branch=bool(mc.get("use_lexical_branch", True)),
        lexical_dim=int(mc.get("lexical_dim", 32)),
        use_family_input=bool(mc.get("use_family_input", False)),
        family_input_dim=int(mc.get("family_input_dim", 4)),
        family_hard_gate=bool(mc.get("family_hard_gate", True)),
        use_grader_head=bool(mc.get("use_grader_head", False)),
    )
    if mc.get("reg_dist_alpha") is not None:
        model.reg_dist_alpha = float(mc["reg_dist_alpha"])
    cal = config.get("calibration") or {}
    if cal.get("family_shift") and model.calib_family_shift.shape[0] == len(cal["family_shift"]):
        with torch.no_grad():
            model.calib_family_shift.copy_(torch.tensor(cal["family_shift"], dtype=torch.float32))
    if cal.get("open_shift") and model.calib_open_shift.shape[0] == len(cal["open_shift"]):
        with torch.no_grad():
            model.calib_open_shift.copy_(torch.tensor(cal["open_shift"], dtype=torch.float32))
    return model


def check_budget_v14(model: nn.Module, max_params: int = 2_000_000) -> int:
    total = sum(p.numel() for p in model.parameters())
    if total > max_params:
        raise ValueError(f"Parameter budget exceeded: {total:,} > {max_params:,}")
    return total