"""Plot mean four-obstacle success rates and final between-seed variation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from actions import FRESH, HERE, TEST
from plot_results import style_axes
from plot_style import BLUE, GREEN, ORANGE, SLATE, canvas, plt, use_chinese_font

# Order is shared by the two panels and the legend with round-six results.
METHODS = (
    ("feedback", "完整反馈", BLUE, "o", "-", 5.5),
    ("failure_only", "仅告知失败", ORANGE, "^", "--", 4.8),
    ("random_edit", "随机改写", "#855794", "s", ":", 3.5),
    ("no_model", "纯数值搜索", GREEN, "D", "-.", 4.2),
)
SPLITS = (("test", "测试集", len(TEST)), ("fresh", "复测集", len(FRESH)))


def read_rates(file):
    """Return percent success for each search seed and round, on the same scenes."""
    rows = json.loads(file.read_text(encoding="utf-8"))
    index = {(r["mode"], r["search_seed"]): r for r in rows}
    expected = {(mode, seed) for mode, *_ in METHODS for seed in range(42, 47)}
    if len(index) != len(rows) or set(index) != expected:
        raise ValueError("Expected one record for each of four methods and seeds 42–46")
    rates = {}
    for split, _, n in SPLITS:
        for mode, *_ in METHODS:
            scores = np.array([index[mode, seed][split] for seed in range(42, 47)])
            if scores.shape != (5, 7) or not np.all((scores >= 0) & (scores <= n)):
                raise ValueError(f"Invalid success counts for {split}/{mode}")
            rates[split, mode] = 100 * scores / n
    return rates


def line_style(color, marker, line, size):
    return dict(
        color=color,
        marker=marker,
        linestyle=line,
        linewidth=1.45,
        markersize=size,
        markeredgecolor="white",
        markeredgewidth=0.55,
    )


def final_scores(fig, rates):
    """Keep the end-point annotations separate from the overlapping curves."""
    ax = fig.add_axes((0.035, 0.04, 0.945, 0.235))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 3)
    ax.set_axis_off()
    for y, lw in ((2.99, 0.8), (1.94, 0.45), (0.01, 0.8)):
        ax.axhline(y, color=SLATE, lw=lw)
    ax.text(0.082, 2.45, "第 6 轮（%）", ha="center", va="center", fontsize=8.1)
    for row, (_, name, _) in enumerate(SPLITS):
        ax.text(0.082, 1.46 - row, name, ha="center", va="center", fontsize=8.4)
    for i, (mode, name, *style) in enumerate(METHODS):
        x = 0.265 + 0.208 * i
        ax.plot(
            [x - 0.076, x - 0.051, x - 0.026],
            [2.45] * 3,
            markevery=[1],
            **line_style(*style),
        )
        ax.text(x + 0.035, 2.45, name, ha="center", va="center", fontsize=8.2)
        for row, (split, _, _) in enumerate(SPLITS):
            last = rates[split, mode][:, -1]
            label = f"{last.mean():.1f} ± {last.std(ddof=1):.1f}"
            ax.text(x, 1.46 - row, label, ha="center", va="center", fontsize=8.5)


def stability_figure(rates):
    fig = canvas(7.65)
    for i, (split, name, count) in enumerate(SPLITS):
        ax = fig.add_axes((0.093 + i * 0.49, 0.44, 0.4, 0.44))
        style_axes(ax, "平均成功率（%）", "迭代轮次")
        ax.set_xlim(-0.23, 6.23)
        ax.set_xticks(range(7))
        ax.set_ylim(0, 100)
        ax.set_title(f"{name}（{count} 个场景）", fontsize=9.1, weight="bold", pad=5)
        for mode, _, *style in METHODS:
            ax.plot(range(7), rates[split, mode].mean(axis=0), **line_style(*style))
    final_scores(fig, rates)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "results")
    parser.add_argument("--font", type=Path)
    parser.add_argument("--out", type=Path, default=Path("runs/joint/figures"))
    args = parser.parse_args()
    use_chinese_font(args.font)
    args.out.mkdir(parents=True, exist_ok=True)
    rates = read_rates(args.data / "stability.json")
    fig = stability_figure(rates)
    fig.savefig(args.out / "fig6.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
