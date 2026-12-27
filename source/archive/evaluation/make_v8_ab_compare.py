#!/usr/bin/env python3
"""SizePrint V8 目标修正 A/B 对比图（网页同款视觉，默认 600 dpi 输出）。"""
from pathlib import Path
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import Rectangle
import numpy as np

HERE = Path(__file__).resolve().parent
DATA_PATH = HERE / "v8_ab_results.json"
DEFAULT_OUT = HERE / "V8目标修正对比.png"

FONT_SANS = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FONT_SANS_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc"
FONT_SERIF = "/usr/share/fonts/opentype/noto/NotoSerifCJK-SemiBold.ttc"
for path in (FONT_SANS, FONT_SANS_BOLD, FONT_SERIF):
    fm.fontManager.addfont(path)

SANS = fm.FontProperties(fname=FONT_SANS).get_name()
SERIF = fm.FontProperties(fname=FONT_SERIF).get_name()

BG = "#f0ece2"
PANEL = "#f7f3e8"
INK = "#11110f"
MUTED = "#57524a"
GRID = "#ddd6c9"
BORDER = "#2b2723"
ORANGE = "#f4511e"
OLD_GRAY = "#b8afa4"
OUTER = "#cfc7b8"

plt.rcParams.update({
    "font.family": SANS,
    "axes.unicode_minus": False,
})


def load_data():
    d = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    old = d["legacy_expectation_head_high_aux"]
    new = d["direct_regression_head_low_aux"]
    return old, new


def draw_logo(fig):
    # 炭黑大方块 + 右下橙色小方块
    fig.add_artist(Rectangle((0.946, 0.052), 0.021, 0.0396, transform=fig.transFigure,
                             facecolor="#141310", edgecolor="none", zorder=5))
    fig.add_artist(Rectangle((0.957, 0.042), 0.0086, 0.0162, transform=fig.transFigure,
                             facecolor=ORANGE, edgecolor="none", zorder=6))


def make_chart(out_path: Path, dpi: int):
    old, new = load_data()

    fig = plt.figure(figsize=(20.85, 11.06), dpi=dpi)
    fig.patch.set_facecolor(BG)

    # 外框
    fig.add_artist(Rectangle((0.010, 0.012), 0.980, 0.976, transform=fig.transFigure,
                             fill=False, edgecolor=OUTER, linewidth=1.15, zorder=10))

    # 顶部小字与分隔线
    fig.text(0.026, 0.965, "SIZEPRINT / V8 TARGET A/B", fontsize=11.2, color=MUTED,
             ha="left", va="center")
    fig.text(0.974, 0.965, "FIG. 05 · VALIDATION / DEC 25, 2026", fontsize=11.2, color=MUTED,
             ha="right", va="center")
    fig.add_artist(plt.Line2D([0.026, 0.974], [0.951, 0.951], transform=fig.transFigure,
                              color=MUTED, linewidth=1.0, alpha=0.85))

    # 标题：橙色方块 + 宋体标题
    fig.add_artist(Rectangle((0.028, 0.905), 0.0098, 0.0185, transform=fig.transFigure,
                             facecolor=ORANGE, edgecolor="none", zorder=5))
    fig.text(0.045, 0.914, "旧目标 vs 新目标：V8 参数回归对照",
             fontsize=32, color=INK, fontproperties=fm.FontProperties(fname=FONT_SERIF),
             ha="left", va="center")
    fig.text(0.028, 0.882,
             "同一小样本验证集公平对照 · 80 个模型 / 3,486 条采样 / 9 个验证模型 · 2026.12.25",
             fontsize=14.2, color=MUTED, ha="left", va="center")

    panels = [
        ("平均误差 MAE（log10）", "mae_log10", "{:.4f}", "↓ 越低越好", "#1f6f5c", 1.23),
        ("中位误差倍数", "median_factor_error", "{:.2f}×", "↓ 越低越好", "#1f6f5c", 1.23),
        ("两倍以内命中率", "within_2x", "{:.2%}", "↑ 越高越好", "#1f6f5c", 1.23),
        ("公开标签 MAE（log10）", "public_only_mae_log10", "{:.4f}", "↓ 越低越好", "#1f6f5c", 1.23),
        ("每模型等权 MAE（log10）", "macro_model_mae_log10", "{:.4f}", "↓ 越低越好", "#1f6f5c", 1.23),
        ("主回归损失占比", "loss_reg_share", "{:.2%}", "↑ 越主导越好", "#b23a12", 1.23),
    ]

    fig.subplots_adjust(left=0.045, right=0.985, top=0.815, bottom=0.235,
                        wspace=0.165, hspace=0.46)
    axes = fig.subplots(2, 3)

    values_old = [float(old[k]) if k != "loss_reg_share" else float(old["step_stats"]["avg_loss_reg_share"])
                  for _, k, *_ in panels]
    values_new = [float(new[k]) if k != "loss_reg_share" else float(new["step_stats"]["avg_loss_reg_share"])
                  for _, k, *_ in panels]

    x = np.array([0.0, 1.0])
    colors = [OLD_GRAY, ORANGE]
    xlabels = ["旧目标\n档位期望 + 高辅助", "新目标\n直接回归 + 弱辅助"]

    for ax, (title, key, fmt, direction, dir_color, headroom), v_old, v_new in zip(
            axes.flat, panels, values_old, values_new):
        ax.set_facecolor(PANEL)
        vals = np.array([v_old, v_new], dtype=float)

        if key == "loss_reg_share":
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        elif key == "within_2x":
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))

        bars = ax.bar(x, vals, width=0.36, color=colors, zorder=3,
                      edgecolor=BORDER, linewidth=1.0)

        ax.set_title(title, fontsize=17.6, color=INK, pad=14, loc="left", fontweight="bold")

        ax.text(
            0.985, 1.025, direction, transform=ax.transAxes,
            fontsize=10.4, color=dir_color, fontweight="bold",
            ha="right", va="bottom", zorder=8,
            bbox=dict(boxstyle="square,pad=0.30", facecolor=PANEL,
                      edgecolor=dir_color, linewidth=1.0, alpha=0.96),
        )

        ax.set_xlim(-0.62, 1.62)
        ax.set_xticks(x)
        ax.set_xticklabels(xlabels, fontsize=11.4, color=INK)
        ax.tick_params(axis="x", length=0, pad=7)
        ax.tick_params(axis="y", labelsize=11.2, colors=MUTED, length=0, pad=6)
        ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_color(BORDER)
            spine.set_linewidth(1.05)

        top = max(vals)
        ax.set_ylim(0, top * headroom)

        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + ax.get_ylim()[1] * 0.018,
                    fmt.format(v), ha="center", va="bottom",
                    fontsize=11.6, color=INK, fontweight="bold", zorder=6)

    # 底部：分隔线、结论摘要、口径说明、品牌 LOGO
    fig.add_artist(plt.Line2D([0.026, 0.974], [0.166, 0.166], transform=fig.transFigure,
                              color=MUTED, linewidth=0.9, alpha=0.7))
    fig.text(0.026, 0.147,
             "关键变化：MAE −15.2% · 中位误差 2.37× → 2.11× · 两倍以内 35.12% → 45.54% · "
             "每模型等权 MAE −20.8% · 预测 log10 标准差 0.102 → 0.263",
             fontsize=12.4, color=INK, ha="left", va="center")
    fig.text(0.026, 0.114,
             "口径：80 个模型 / 3,486 条分层抽样（3,150 训练 / 336 验证，9 个验证模型），batch 64、2 epochs、同一初始化；"
             "只比较同一小样本验证集上的相对变化，绝对值不能与全量 V7 的 0.5196 直接比较。",
             fontsize=10.5, color=MUTED, ha="left", va="center")
    fig.text(0.026, 0.086,
             "说明：新目标把 60 细档 CE 降为辅助监督，最终参数量 log10 由独立连续回归头直接输出；"
             "主回归损失占比 6.38% → 34.69%，预测不再被压向均值。全量 737,363 条训练尚未在本机执行。",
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