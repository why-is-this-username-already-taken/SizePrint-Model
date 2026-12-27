#!/usr/bin/env python3
"""SizePrint V9 本地筛选对比图（小样本 3 epoch，网页同款视觉，600 dpi）。"""
from pathlib import Path
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
DEFAULT_OUT = HERE / "V9本地筛选对比.png"

FONT_SANS = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FONT_SANS_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc"
FONT_SERIF = "/usr/share/fonts/opentype/noto/NotoSerifCJK-SemiBold.ttc"
for path in (FONT_SANS, FONT_SANS_BOLD, FONT_SERIF):
    fm.fontManager.addfont(path)

SANS = fm.FontProperties(fname=FONT_SANS).get_name()
SERIF = fm.FontProperties(fname=FONT_SERIF)

BG = "#f0ece2"
PANEL = "#f7f3e8"
INK = "#11110f"
MUTED = "#57524a"
GRID = "#ddd6c9"
BORDER = "#2b2723"
ORANGE = "#f4511e"
GRAY = "#8f867b"
TEAL = "#1f6f5c"
OUTER = "#cfc7b8"

plt.rcParams.update({"font.family": SANS, "axes.unicode_minus": False})

# 数据来源：/tmp/sizeprint_arch/runs 与 base_exp_ep5/train_log.jsonl
SERIES = [
    {
        "name": "V8 基线（Huber 3.0）",
        "short": "V8 基线",
        "color": GRAY,
        "mae": [0.694938, 0.649851, 0.621560],
        "within_2x": 0.284534,
        "params_m": 1.558767,
    },
    {
        "name": "V8 + Huber 0.5",
        "short": "Huber 0.5",
        "color": ORANGE,
        "mae": [0.684611, 0.631992, 0.611445],
        "within_2x": 0.315230,
        "params_m": 1.558767,
    },
    {
        "name": "V8 + 4 头注意力（Huber 3.0）",
        "short": "4 头注意力",
        "color": TEAL,
        "mae": [0.696037, 0.651100, 0.620155],
        "within_2x": 0.314050,
        "params_m": 1.718586,
    },
]


def draw_logo(fig):
    fig.add_artist(Rectangle((0.946, 0.052), 0.021, 0.0396, transform=fig.transFigure,
                             facecolor="#141310", edgecolor="none", zorder=5))
    fig.add_artist(Rectangle((0.957, 0.042), 0.0086, 0.0162, transform=fig.transFigure,
                             facecolor=ORANGE, edgecolor="none", zorder=6))


def style_axes(ax):
    ax.set_facecolor(PANEL)
    ax.tick_params(axis="x", length=0, pad=8, labelsize=11.6, colors=INK)
    ax.tick_params(axis="y", length=0, pad=6, labelsize=10.8, colors=MUTED)
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_color(BORDER)
        spine.set_linewidth(1.05)


def badge(ax, text, color=TEAL):
    ax.text(0.985, 1.025, text, transform=ax.transAxes,
            fontsize=10.4, color=color, fontweight="bold",
            ha="right", va="bottom", zorder=8,
            bbox=dict(boxstyle="square,pad=0.30", facecolor=PANEL,
                      edgecolor=color, linewidth=1.0, alpha=0.96))


def make_chart(out_path: Path, dpi: int):
    fig = plt.figure(figsize=(20.85, 11.06), dpi=dpi)
    fig.patch.set_facecolor(BG)
    fig.add_artist(Rectangle((0.010, 0.012), 0.980, 0.976, transform=fig.transFigure,
                             fill=False, edgecolor=OUTER, linewidth=1.15, zorder=10))

    fig.text(0.026, 0.965, "SIZEPRINT / V9 LOCAL SCREEN", fontsize=11.2, color=MUTED,
             ha="left", va="center")
    fig.text(0.974, 0.965, "FIG. 06 · VALIDATION / DEC 25, 2026", fontsize=11.2, color=MUTED,
             ha="right", va="center")
    fig.add_artist(plt.Line2D([0.026, 0.974], [0.951, 0.951], transform=fig.transFigure,
                              color=MUTED, linewidth=1.0, alpha=0.85))

    fig.add_artist(Rectangle((0.028, 0.905), 0.0098, 0.0185, transform=fig.transFigure,
                             facecolor=ORANGE, edgecolor="none", zorder=5))
    fig.text(0.045, 0.914, "V9 本地筛选：基线 vs Huber 0.5 vs 4 头注意力",
             fontsize=30, color=INK, fontproperties=SERIF, ha="left", va="center")
    fig.text(0.028, 0.882,
             "小样本 3 epoch 同口径对照 · 6,772 训练 / 847 验证 · 32 个验证模型 · 2026.12.25",
             fontsize=14.2, color=MUTED, ha="left", va="center")

    fig.subplots_adjust(left=0.050, right=0.982, top=0.810, bottom=0.235,
                        wspace=0.20, hspace=0.47)
    axes = fig.subplots(2, 2)
    ax1, ax2, ax3, ax4 = axes.flat

    # A. 三轮验证 MAE 走势
    style_axes(ax1)
    epochs = [1, 2, 3]
    for s in SERIES:
        label = f"{s['name']} · 第3轮 {s['mae'][-1]:.4f}"
        ax1.plot(epochs, s["mae"], marker="o", markersize=6.2, linewidth=2.8,
                 color=s["color"], label=label, zorder=3)
    ax1.set_title("三轮验证 MAE 走势", fontsize=17.6, color=INK, pad=14, loc="left", fontweight="bold")
    badge(ax1, "↓ 越低越好")
    ax1.set_xticks(epochs)
    ax1.set_xticklabels([f"第 {e} 轮" for e in epochs])
    ax1.set_ylim(0.60, 0.705)
    ax1.set_xlim(0.78, 3.22)
    ax1.legend(loc="lower left", frameon=False, fontsize=9.6, labelcolor=INK,
               handlelength=1.6, borderpad=0.2, labelspacing=0.35)

    # B. 第 3 轮 MAE 柱状
    style_axes(ax2)
    x = range(len(SERIES))
    vals = [s["mae"][-1] for s in SERIES]
    bars = ax2.bar(x, vals, width=0.46, color=[s["color"] for s in SERIES],
                   edgecolor=BORDER, linewidth=1.0, zorder=3)
    ax2.set_title("第 3 轮验证 MAE", fontsize=17.6, color=INK, pad=14, loc="left", fontweight="bold")
    badge(ax2, "↓ 越低越好")
    ax2.set_xticks(list(x))
    ax2.set_xticklabels([s["short"] for s in SERIES], fontsize=11.6)
    ax2.set_ylim(0, 0.72)
    for b, v in zip(bars, vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.014, f"{v:.4f}",
                 ha="center", va="bottom", fontsize=11.4, color=INK, fontweight="bold")
    

    # C. 第 3 轮两倍以内命中率
    style_axes(ax3)
    vals_w = [s["within_2x"] for s in SERIES]
    bars = ax3.bar(x, vals_w, width=0.46, color=[s["color"] for s in SERIES],
                   edgecolor=BORDER, linewidth=1.0, zorder=3)
    ax3.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax3.set_title("第 3 轮两倍以内命中率", fontsize=17.6, color=INK, pad=14, loc="left", fontweight="bold")
    badge(ax3, "↑ 越高越好")
    ax3.set_xticks(list(x))
    ax3.set_xticklabels([s["short"] for s in SERIES], fontsize=11.6)
    ax3.set_ylim(0, 0.40)
    for b, v in zip(bars, vals_w):
        ax3.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.2%}",
                 ha="center", va="bottom", fontsize=11.4, color=INK, fontweight="bold")

    # D. 参数量与 2M 预算
    style_axes(ax4)
    vals_p = [s["params_m"] for s in SERIES]
    bars = ax4.bar(x, vals_p, width=0.46, color=[s["color"] for s in SERIES],
                   edgecolor=BORDER, linewidth=1.0, zorder=3)
    ax4.axhline(2.0, color=ORANGE, linewidth=1.5, linestyle="--", zorder=4)
    ax4.text(0.02, 0.905, "2.0M 参数预算上限", transform=ax4.transAxes,
             ha="left", va="bottom", fontsize=10.2, color=ORANGE, fontweight="bold")
    ax4.set_title("参数量（百万）", fontsize=17.6, color=INK, pad=14, loc="left", fontweight="bold")
    badge(ax4, "↓ 越省预算越好")
    ax4.set_xticks(list(x))
    ax4.set_xticklabels([s["short"] for s in SERIES], fontsize=11.6)
    ax4.set_ylim(0, 2.32)
    for b, v in zip(bars, vals_p):
        ax4.text(b.get_x() + b.get_width() / 2, v + 0.045, f"{v:.2f}M",
                 ha="center", va="bottom", fontsize=11.4, color=INK, fontweight="bold")

    fig.add_artist(plt.Line2D([0.026, 0.974], [0.166, 0.166], transform=fig.transFigure,
                              color=MUTED, linewidth=0.9, alpha=0.7))
    fig.text(0.026, 0.147,
             "关键变化（同口径第 3 轮）：Huber 0.5 把 MAE 从 0.6216 降到 0.6114（−1.63%），"
             "两倍以内从 28.45% 升到 31.52%（+3.07 个百分点）；4 头注意力 MAE 0.6202，基本与基线持平。",
             fontsize=12.4, color=INK, ha="left", va="center")
    fig.text(0.026, 0.114,
             "口径：本地 7,619 行抽样（6,772 训练 / 847 验证，32 个验证模型），batch 64、3 epochs、seed 42，同一验证集；"
             "绝对值不能与全量 V7 的 0.519605 直接比较。",
             fontsize=10.5, color=MUTED, ha="left", va="center")
    fig.text(0.026, 0.086,
             "状态：远程 910B 关机，只做了本地小样本筛选；组合版（4 头注意力 + Huber 0.5）仅跑完第 1 轮，未画入；"
             "V9 尚未全量训练，不能当作已经超过 V7。",
             fontsize=10.5, color=MUTED, ha="left", va="center")

    draw_logo(fig)
    fig.savefig(out_path, dpi=dpi, facecolor=BG, bbox_inches=None)
    plt.close(fig)
    print(f"saved {out_path} ({dpi} dpi)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--dpi", type=int, default=600)
    args = parser.parse_args()
    make_chart(args.out, args.dpi)