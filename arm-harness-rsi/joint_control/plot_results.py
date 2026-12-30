"""Plot the retained versions of the joint controller."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from actions import VALID
from plot_style import BLUE, GREEN, ORANGE, SLATE, canvas, plt, use_chinese_font

HERE = Path(__file__).resolve().parent
GRID = "#D7DDE2"


def style_axes(ax, ylabel, xlabel):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=0.5)
    ax.spines[["top", "right"]].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#859098")
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(labelsize=7.8, length=2, pad=2, color="#859098")
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel(ylabel, labelpad=2)
    ax.set_xlabel(xlabel, labelpad=2)


def rate_table(ax, rounds, counts, rates):
    """Display exact rates where test and fresh traces coincide."""
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.5, len(rounds) + 1.4)
    ax.set_axis_off()
    columns = [0.115, 0.36, 0.625, 0.88]
    for i, label in enumerate(("轮次", "验证集", "测试集", "复测集")):
        ax.text(
            columns[i], len(rounds) + 0.75, label, va="center", ha="center", fontsize=8
        )
        if i:
            ax.text(
                columns[i],
                len(rounds) + 0.05,
                f"({counts[i - 1]})",
                va="center",
                ha="center",
                fontsize=7.7,
            )
    for mark, width in (
        (len(rounds) + 1.35, 0.9),
        (len(rounds) - 0.5, 0.5),
        (-0.49, 0.9),
    ):
        ax.axhline(mark, color=SLATE, lw=width)
    for t in rounds:
        y = len(rounds) - 1 - t
        if t in (0, len(rounds) - 1):
            ax.axhspan(y - 0.475, y + 0.475, color="#E9F2F6", lw=0, zorder=-1)
        ax.text(columns[0], y, str(t), va="center", ha="center", fontsize=8.1)
        for x, series, places in zip(columns[1:], rates, [2, 1, 1]):
            ax.text(
                x, y, f"{series[t]:.{places}f}", va="center", ha="center", fontsize=8.1
            )


def mark_endpoints(ax, x, values, direction):
    """Separate labels in display units when two rates differ by less than a line."""
    pixels_per_point = ax.figure.dpi / 72
    last = float("-inf")
    for value in sorted(values):
        y = ax.transData.transform((x, value))[1] / pixels_per_point
        last = max(y, last + 9.5)
        ax.annotate(
            f"{value:.1f}",
            (x, value),
            xytext=(12 * direction, last - y),
            textcoords="offset points",
            ha="left" if direction > 0 else "right",
            va="center",
            fontsize=7.7,
            bbox={"fc": "white", "ec": "none", "pad": 0.25},
            arrowprops={
                "arrowstyle": "-",
                "color": SLATE,
                "lw": 0.55,
                "shrinkB": 3,
                "shrinkA": 1,
            },
        )


def feedback_figure(data):
    runs = json.loads((data / "summary.json").read_text(encoding="utf-8"))["groups"]
    history = json.loads((data / "history.json").read_text(encoding="utf-8"))[
        "feedback"
    ]
    rounds = range(len(history))
    if [row["version"] for row in history] != list(rounds):
        raise ValueError("Missing or out-of-order feedback version")
    group = {(g["split"], g["count"]): g for g in runs}
    rates = {k: [100 * n / g["n"] for n in g["feedback"]] for k, g in group.items()}
    valid = [100 * row["valid"] / len(VALID) for row in history]
    test_n = group["test", 4]["n"]
    fresh_n = group["fresh", 4]["n"]

    fig = canvas(7.4)
    fig.text(
        0.346,
        0.937,
        f"各障碍组的测试成功率（每组 {test_n} 个场景）",
        ha="center",
        va="center",
        weight="bold",
        fontsize=9.1,
    )
    ax = fig.add_axes((0.095, 0.157, 0.535, 0.612))
    style_axes(ax, "成功率（%）", "迭代轮次")
    ax.set_xticks(rounds)
    ax.set_xlim(-1.18, len(rounds) + 0.18)
    ax.set_ylim(0, 110)
    for count, (color, marker, line) in enumerate(
        [
            (BLUE, "o", "-"),
            (GREEN, "s", "--"),
            ("#855794", "^", "-."),
            (ORANGE, "D", "-"),
        ],
        start=1,
    ):
        ax.plot(
            rounds,
            rates["test", count],
            label=f"{count} 个障碍",
            color=color,
            marker=marker,
            ls=line,
            lw=1.35,
            ms=5.5 if count == 1 else 4.1,
            mec="white",
            mew=0.55,
        )
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.47, 1.025),
        ncol=4,
        fontsize=7.65,
        columnspacing=0.95,
        handletextpad=0.35,
        frameon=False,
        borderaxespad=0,
        handlelength=1.8,
    )
    for t, direction in ((0, -1), (rounds[-1], 1)):
        mark_endpoints(
            ax, t, [rates["test", count][t] for count in range(1, 5)], direction
        )

    fig.text(
        0.823,
        0.937,
        "四障碍组成功率（%）",
        ha="center",
        va="center",
        weight="bold",
        fontsize=9.1,
    )
    table = fig.add_axes((0.665, 0.108, 0.319, 0.76))
    rate_table(
        table,
        rounds,
        [len(VALID), test_n, fresh_n],
        [valid, rates["test", 4], rates["fresh", 4]],
    )
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "results")
    parser.add_argument("--font", type=Path)
    parser.add_argument("--out", type=Path, default=Path("runs/joint/figures"))
    args = parser.parse_args()
    use_chinese_font(args.font)
    args.out.mkdir(parents=True, exist_ok=True)
    fig = feedback_figure(args.data)
    fig.savefig(args.out / "fig3.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
