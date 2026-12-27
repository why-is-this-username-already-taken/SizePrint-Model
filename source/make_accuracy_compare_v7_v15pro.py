#!/usr/bin/env python3
"""精准度对比图：V7（Flash） / V15 Pro 快速（只看文笔） / V15 Pro 精准（判卷+文笔）。"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

HERE = Path(__file__).resolve().parent

PAPER = "#f0ece2"
PANEL = "#f7f3e8"
INK = "#11110f"
MUTED = "#625d52"
ORANGE = "#f4511e"
ORANGE_LIGHT = "#f7a07e"
GRAY = "#9a9384"

FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FONT_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc"
fm.fontManager.addfont(FONT_PATH)
fm.fontManager.addfont(FONT_BOLD)
FONT_NAME = fm.FontProperties(fname=FONT_PATH).get_name()
plt.rcParams["font.family"] = FONT_NAME
plt.rcParams["axes.unicode_minus"] = False

v7 = json.loads((HERE / "checkpoints_tune_hub3" / "eval_val.json").read_text())
v15 = json.loads((HERE / "_runs" / "v15_c_combo_e1" / "eval_best.json").read_text())
cv = json.loads((HERE / "_runs" / "v15_c_grader_final" / "cv_results.json").read_text())

# V15 Pro 精准（判卷 + 文笔）：5 折按模型留出、抽 50 题 × 200 次
fin = [r for r in cv["results"] if "最终" in r["variant"]][0]
acc_exact = fin["k50_mean_w2"]        # 57.31
med_exact = fin["median_factor"]      # 1.806
f1_exact = fin["grader_f1"] * 100     # 96.2
prec_exact = fin["precision"] * 100
rec_exact = fin["recall"] * 100

NAMES = ["V7 · Flash", "V15 Pro · 快速", "V15 Pro · 精准"]
SUB = ["只看文笔 · 行级 7.3 万条", "只看文笔 · 行级 7.3 万条", "判卷 + 文笔 · 模型级 50 题"]
COLORS = [GRAY, ORANGE_LIGHT, ORANGE]


def style(ax, title, hint=None):
    ax.set_facecolor(PANEL)
    ax.set_title(title, loc="left", fontsize=15.5, color=INK, fontweight="bold", pad=16)
    for s in ax.spines.values():
        s.set_color(INK)
        s.set_linewidth(0.8)
        s.set_alpha(0.55)
    ax.tick_params(colors=MUTED, labelsize=10.5, length=3)
    ax.grid(axis="y", color=INK, alpha=0.12, linewidth=0.7)
    ax.set_axisbelow(True)
    if hint:
        ax.text(1.0, 1.012, hint, transform=ax.transAxes, ha="right", va="bottom",
                fontsize=10, color=INK,
                bbox=dict(boxstyle="square,pad=0.32", facecolor=PANEL,
                          edgecolor=INK, linewidth=0.7, alpha=0.9))


def bar3(ax, vals, fmt, ylim_top, split_note, subs=None):
    style(ax, "")
    xs = [0, 1, 2]
    ax.bar(xs, vals, width=0.56, color=COLORS, zorder=2)
    for x, v in zip(xs, vals):
        ax.text(x, v + ylim_top * 0.025, fmt % v, ha="center", va="bottom",
                fontsize=13.5, color=INK, fontweight="bold")
    ax.set_xticks(xs)
    ax.set_xticklabels(NAMES, fontsize=11, color=INK)
    for x, s in zip(xs, subs if subs is not None else SUB):
        ax.text(x, -0.10, s, ha="center", va="top", fontsize=8.8,
                color=MUTED, transform=ax.get_xaxis_transform())
    ax.axvline(1.5, color=INK, linestyle=(0, (4, 3)), linewidth=1.0, alpha=0.35, zorder=1)
    ax.text(1.53, ylim_top * 0.97, split_note, fontsize=9, color=MUTED, ha="left", va="top")
    ax.set_ylim(0, ylim_top)
    ax.set_yticks([])


def main():
    fig = plt.figure(figsize=(16.8, 8.8), dpi=200)
    fig.patch.set_facecolor(PAPER)

    # ---- header ----
    fig.text(0.035, 0.986, "SIZEPRINT / INTERNAL ACCURACY REPORT", fontsize=10.5,
             color=MUTED, ha="left", va="top")
    fig.text(0.965, 0.986, "FIG. A1 · V7 (FLASH) vs V15 PRO 快速 / 精准 · 2026.12.26", fontsize=10.5,
             color=MUTED, ha="right", va="top")
    # SizePrint LOGO：墨色方块 + 右下角橙色小方块（与网页 brand-mark 一致）
    fig.add_artist(plt.Rectangle((0.036, 0.917), 0.0167, 0.0318, transform=fig.transFigure,
                                 facecolor=INK, edgecolor="none", zorder=5))
    fig.add_artist(plt.Rectangle((0.0516, 0.9106), 0.0078, 0.0148, transform=fig.transFigure,
                                 facecolor=ORANGE, edgecolor="none", zorder=6))
    fig.text(0.062, 0.957, "V7 / V15 Pro 快速 / V15 Pro 精准 精准度对比", fontsize=24,
             fontweight="bold", color=INK, ha="left", va="top")
    fig.text(0.062, 0.902,
             "两倍以内命中率 · 快速 = 只看文笔（贴回答）   |   精准 = 判卷 + 文笔（做 50 题）",
             fontsize=11.5, color=MUTED, ha="left", va="top")

    gs = fig.add_gridspec(1, 3, left=0.045, right=0.975, top=0.79, bottom=0.225,
                          width_ratios=[1.75, 1.05, 1.30], wspace=0.22)

    # ---- panel 1: 两倍以内命中率 ----
    ax1 = fig.add_subplot(gs[0, 0])
    w2 = [v7["within_2x"] * 100, v15["within_2x"] * 100, acc_exact]
    bar3(ax1, w2, "%.1f%%", 72, "换尺子 →")
    style(ax1, "两倍以内命中率", "↑ 越高越好")
    ax1.set_xticks([0, 1, 2])

    # ---- panel 2: 中位误差倍数 ----
    ax2 = fig.add_subplot(gs[0, 1])
    med = [v7["median_factor_error"], v15["median_factor_error"], med_exact]
    bar3(ax2, med, "%.2f×", 3.4, "换尺子 →", subs=["行级", "行级", "模型级 50 题"])
    style(ax2, "中位误差倍数", "↓ 越低越好")
    ax2.set_xticks([0, 1, 2])

    # ---- panel 3: 精准模式信息卡 ----
    ax3 = fig.add_subplot(gs[0, 2])
    style(ax3, "V15 Pro 精准 = 判卷 + 文笔")
    ax3.set_xticks([]); ax3.set_yticks([])
    ax3.set_xlim(0, 1); ax3.set_ylim(0, 1)
    ax3.grid(False)

    rows = [
        ("判卷 F1", f"{f1_exact:.1f}%", f"精确率 {prec_exact:.1f}% · 召回率 {rec_exact:.1f}%"),
        ("50 题命中", f"{acc_exact:.2f}%", f"中位误差倍数 {med_exact:.2f}× · 5 折按模型留出"),
        ("判卷头", "65,702 参数", "接在 V15 主干上，总共 2,064,527 参数"),
    ]
    y = 0.90
    for name, val, sub in rows:
        ax3.text(0.04, y, name, fontsize=10.5, color=MUTED, ha="left", va="center")
        ax3.text(0.96, y, val, fontsize=15, color=ORANGE if name != "判卷头" else INK,
                 ha="right", va="center", fontweight="bold")
        ax3.text(0.04, y - 0.075, sub, fontsize=8.8, color=MUTED, ha="left", va="center")
        ax3.plot([0.03, 0.97], [y - 0.135, y - 0.135], color=INK, alpha=0.15, linewidth=0.7)
        y -= 0.20

    ax3.text(0.04, 0.27, "判卷头看三样：", fontsize=9.8, color=INK, ha="left", va="center", fontweight="bold")
    ax3.text(0.04, 0.195, "V15 主干 160 维（文笔） + 答案重叠 5 维", fontsize=9.0, color=MUTED, ha="left", va="center")
    ax3.text(0.04, 0.125, "+ 字符 n-gram 65,536 维 → 线性头", fontsize=9.0, color=MUTED, ha="left", va="center")

    # ---- footer ----
    fig.text(0.045, 0.098,
             "口径：V7 与 V15 Pro 快速 = 行级，同一套 73,023 条验证回答 / 32 个模型；中位误差倍数 = 10^|log10 误差| 的中位数。",
             fontsize=9.2, color=MUTED, ha="left", va="bottom")
    fig.text(0.045, 0.067,
             "V15 Pro 精准 = 模型级，IKP 93 个开源模型 × 1,311 题，每次抽 50 题、重复 200 次，按模型算是否落在 2 倍以内。",
             fontsize=9.2, color=MUTED, ha="left", va="bottom")
    fig.text(0.045, 0.034,
             "注意：前两根柱子和第三根不是同一把尺子（行级 vs 模型级），57.31% 不能直接和 38.44% 相减。",
             fontsize=9.2, color=INK, ha="left", va="bottom")

    out = HERE / "精准度对比_V7_V15Pro快速_精准.png"
    fig.savefig(out, facecolor=PAPER)
    plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    main()