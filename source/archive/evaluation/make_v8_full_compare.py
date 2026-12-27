#!/usr/bin/env python3
"""SizePrint V8 全量三路训练 vs V7 当前线上验证集对比图（网页同款视觉，默认 600 dpi）。"""
from pathlib import Path
import argparse
import json
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import Rectangle
import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_OUT = HERE / "V8全量三路对比.png"

FONT_SANS = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FONT_SANS_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc"
FONT_SERIF = "/usr/share/fonts/opentype/noto/NotoSerifCJK-SemiBold.ttc"
for path in (FONT_SANS, FONT_SANS_BOLD, FONT_SERIF):
    fm.fontManager.addfont(path)

SANS = fm.FontProperties(fname=FONT_SANS).get_name()
plt.rcParams.update({"font.family": SANS, "axes.unicode_minus": False})

BG = "#f0ece2"
PANEL = "#f7f3e8"
INK = "#11110f"
MUTED = "#57524a"
GRID = "#ddd6c9"
BORDER = "#2b2723"
ORANGE = "#f4511e"
OUTER = "#cfc7b8"
COLORS = ["#b8afa4", ORANGE, "#2f6f5c", "#d99a2b"]


def load_metrics(path: Path):
    """读取完整评估 JSON；兼容已截断的 JSON（顶层指标在文件前部）。"""
    text = path.read_text(encoding="utf-8")
    try:
        d = json.loads(text)
    except json.JSONDecodeError:
        d = {}
        for key in [
            "mae_log10", "median_factor_error", "within_2x", "spearman_log10",
            "macro_model_mae_log10", "macro_model_median_factor_error",
            "macro_model_within_2x", "pred_log10_std",
        ]:
            m = re.search(r'"%s":\s*([-0-9.eE+]+)' % key, text)
            if m:
                d[key] = float(m.group(1))
        m = re.search(r'"epoch":\s*(\d+)', text)
        if m:
            d["epoch"] = int(m.group(1))
    return d


def draw_logo(fig):
    fig.add_artist(Rectangle((0.946, 0.052), 0.021, 0.0396, transform=fig.transFigure,
                             facecolor="#141310", edgecolor="none", zorder=5))
    fig.add_artist(Rectangle((0.957, 0.042), 0.0086, 0.0162, transform=fig.transFigure,
                             facecolor=ORANGE, edgecolor="none", zorder=6))


def make_chart(out_path: Path, dpi: int):
    v7 = load_metrics(HERE / "eval_v7_hub3_summary.json")
    main = load_metrics(HERE / "eval_v8_main_summary.json")
    opt1 = load_metrics(HERE / "eval_v8_opt1_summary.json")
    opt2 = load_metrics(HERE / "eval_v8_opt2_summary.json")
    data = [v7, main, opt1, opt2]

    fig = plt.figure(figsize=(20.85, 11.06), dpi=dpi)
    fig.patch.set_facecolor(BG)

    fig.add_artist(Rectangle((0.010, 0.012), 0.980, 0.976, transform=fig.transFigure,
                             fill=False, edgecolor=OUTER, linewidth=1.15, zorder=10))

    fig.text(0.026, 0.965, "SIZEPRINT / V8 FULL TRAINING", fontsize=11.2, color=MUTED,
             ha="left", va="center")
    fig.text(0.974, 0.965, "FIG. 06 · VALIDATION / DEC 25, 2026", fontsize=11.2, color=MUTED,
             ha="right", va="center")
    fig.add_artist(plt.Line2D([0.026, 0.974], [0.951, 0.951], transform=fig.transFigure,
                              color=MUTED, linewidth=1.0, alpha=0.85))

    fig.add_artist(Rectangle((0.028, 0.905), 0.0098, 0.0185, transform=fig.transFigure,
                             facecolor=ORANGE, edgecolor="none", zorder=5))
    fig.text(0.045, 0.914, "V8 全量三路训练：与 V7 当前线上的验证集对比",
             fontsize=31, color=INK, fontproperties=fm.FontProperties(fname=FONT_SERIF),
             ha="left", va="center")
    fig.text(0.028, 0.882,
             "同一验证集 73,023 条回答 / 32 个未参与训练的模型 · V8 三组均使用全量 664,340 条训练样本 · 2026.12.25",
             fontsize=14.0, color=MUTED, ha="left", va="center")

    panels = [
        ("平均误差 MAE（log10）", "mae_log10", "{:.4f}", "↓ 越低越好", "#1f6f5c", 1.24),
        ("中位误差倍数", "median_factor_error", "{:.2f}×", "↓ 越低越好", "#1f6f5c", 1.24),
        ("两倍以内命中率", "within_2x", "{:.2%}", "↑ 越高越好", "#1f6f5c", 1.24),
        ("秩相关 Spearman", "spearman_log10", "{:.3f}", "↑ 越高越好", "#1f6f5c", 1.24),
        ("每模型等权 MAE（log10）", "macro_model_mae_log10", "{:.4f}", "↓ 越低越好", "#1f6f5c", 1.24),
        ("每模型等权中位误差倍数", "macro_model_median_factor_error", "{:.2f}×", "↓ 越低越好", "#1f6f5c", 1.24),
    ]

    fig.subplots_adjust(left=0.045, right=0.985, top=0.815, bottom=0.235,
                        wspace=0.165, hspace=0.46)
    axes = fig.subplots(2, 3)
    x = np.arange(len(data))
    xlabels = [
        "V7 当前线上\n1.99M · hub3",
        "V8 main\n1.56M · 10 轮",
        "V8 opt1\n1.88M · 10 轮",
        "V8 opt2*\n1.97M · 第 3 轮",
    ]

    for ax, (title, key, fmt, direction, dir_color, headroom) in zip(axes.flat, panels):
        ax.set_facecolor(PANEL)
        vals = np.array([float(d[key]) for d in data], dtype=float)
        bars = ax.bar(x, vals, width=0.60, color=COLORS, zorder=3,
                      edgecolor=BORDER, linewidth=1.0)

        ax.set_title(title, fontsize=17.0, color=INK, pad=14, loc="left", fontweight="bold")
        ax.text(
            0.985, 1.025, direction, transform=ax.transAxes,
            fontsize=10.4, color=dir_color, fontweight="bold",
            ha="right", va="bottom", zorder=8,
            bbox=dict(boxstyle="square,pad=0.30", facecolor=PANEL,
                      edgecolor=dir_color, linewidth=1.0, alpha=0.96),
        )

        ax.set_xlim(-0.62, len(data) - 0.38)
        ax.set_xticks(x)
        ax.set_xticklabels(xlabels, fontsize=10.9, color=INK)
        ax.tick_params(axis="x", length=0, pad=7)
        ax.tick_params(axis="y", labelsize=11.2, colors=MUTED, length=0, pad=6)
        ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_color(BORDER)
            spine.set_linewidth(1.05)

        if key == "within_2x":
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        top = max(vals)
        ax.set_ylim(0, top * headroom)

        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + ax.get_ylim()[1] * 0.018,
                    fmt.format(v), ha="center", va="bottom",
                    fontsize=11.2, color=INK, fontweight="bold", zorder=6)

    fig.add_artist(plt.Line2D([0.026, 0.974], [0.166, 0.166], transform=fig.transFigure,
                              color=MUTED, linewidth=0.9, alpha=0.7))
    fig.text(0.026, 0.147,
             "关键结果：V8 main 相比 V7 当前线上：MAE 0.5196 → 0.5109（−1.7%）· 两倍以内 36.88% → 36.91% · "
             "Spearman 0.619 → 0.628 · 每模型等权 MAE 0.579 → 0.572",
             fontsize=11.6, color=INK, ha="left", va="center")
    fig.text(0.026, 0.116,
             "注意：V8 opt2 仍在训练，本图取 epoch3 的 best.pt（第 3 轮）；main / opt1 已完成 10 轮且最佳均在 epoch3；"
             "opt2 最终结果以训练结束后的 best.pt 为准。",
             fontsize=10.3, color=MUTED, ha="left", va="center")
    fig.text(0.026, 0.086,
             "口径：指标与 V7 评估完全一致。MAE 为 log10 平均绝对误差；中位误差倍数 = 10^|误差| 的中位数；"
             "每模型等权指标先按 32 个模型分别计算再平均。",
             fontsize=10.3, color=MUTED, ha="left", va="center")

    draw_logo(fig)

    fig.savefig(out_path, dpi=dpi, facecolor=BG, bbox_inches=None)
    plt.close(fig)
    print(f"saved {out_path} ({dpi} dpi)")

    combined = {
        "split": "validation 73,023 rows / 32 held-out models; same protocol as V7 eval",
        "sources": {
            "v7_hub3": "eval_v7_hub3_summary.json (from checkpoints_tune_hub3/eval_val.json)",
            "v8_main": "eval_v8_main_summary.json (remote checkpoints_v8_full_main/best.pt)",
            "v8_opt1": "eval_v8_opt1_summary.json (remote checkpoints_v8_full_opt1/best.pt)",
            "v8_opt2": "eval_v8_opt2_summary.json (remote checkpoints_v8_opt2_npu/best.pt, epoch3, training in progress)",
        },
        "metrics": {
            "v7_hub3": {k: v7[k] for k in panels_keys()},
            "v8_main": {k: main[k] for k in panels_keys()},
            "v8_opt1": {k: opt1[k] for k in panels_keys()},
            "v8_opt2_epoch3": {k: opt2[k] for k in panels_keys()},
        },
    }
    (HERE / "v8_full_compare_data.json").write_text(
        json.dumps(combined, ensure_ascii=False, indent=2), encoding="utf-8")
    for name, d in [("v7_hub3", v7), ("v8_main", main), ("v8_opt1", opt1), ("v8_opt2_ep3", opt2)]:
        print(name, {k: round(float(d[k]), 4) for k in panels_keys()})


def panels_keys():
    return [
        "mae_log10", "median_factor_error", "within_2x", "spearman_log10",
        "macro_model_mae_log10", "macro_model_median_factor_error",
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--dpi", type=int, default=600)
    args = parser.parse_args()
    make_chart(args.out, args.dpi)