"""Draw the single-scene controller and the six-round update procedure."""

import argparse
from functools import partial
from pathlib import Path

from matplotlib.patches import Rectangle
from plot_style import BLUE, GREEN, ORANGE, canvas, plt, use_chinese_font


def stage(ax, x, y, text, color, tint):
    label = partial(ax.text, ha="center", va="center")
    heading, line1, line2 = text
    ax.add_patch(Rectangle((x - 45, y), 90, 56, facecolor="white", ec=color, lw=0.8))
    ax.add_patch(Rectangle((x - 44.5, y + 0.5), 89, 20, facecolor=tint, ec="none"))
    label(x, y + 10, heading, weight="bold", size=9.2)
    label(x, y + 30, line1, size=8.7)
    label(x, y + 44, line2, size=8.7)


def arrow(ax, start, end, color):
    ax.annotate(
        "",
        xy=end,
        xytext=start,
        arrowprops=dict(
            arrowstyle="-|>",
            color=color,
            lw=1.05,
            shrinkA=0,
            shrinkB=0.5,
            mutation_scale=9,
        ),
    )


def diagram():
    # Coordinates are in typographic points, measured from the upper left.
    fig = canvas(8.0)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 425), ylim=(227, 0))
    ax.set_axis_off()
    label = partial(ax.text, ha="center", va="center")
    xs = [52, 159, 266, 373]
    execution = [
        ("Qwen 生成指令", "两个中间时刻", "共 4 个关节偏移量"),
        ("原始轨迹仿真", "跟踪关节角指令", "记录间隙和帧号"),
        ("修正关节指令", "6 个矩阵分别修正", "仿真 6 条新轨迹"),
        ("判定执行结果", "顺序取首条成功轨迹", "均未通过则记失败"),
    ]
    updates = [
        ("诊断失败原因", "运行 128 个场景", "抽取 8 例失败记录"),
        ("生成候选矩阵", "模型改写与数值扰动", "得到 48 个候选矩阵"),
        ("筛选替换方案", "逐一尝试 6 个位置", "从 288 种中择优"),
        ("验证更新", "在 80 个场景复验", "成功数增加才替换"),
    ]
    for x, item in zip(xs, execution):
        stage(ax, x, 22, item, BLUE, "#E4EFF8")
    for x, item in zip(reversed(xs), updates):
        stage(ax, x, 119, item, GREEN, "#E1F3EE")
    for left, right in zip(xs, xs[1:]):
        arrow(ax, (left + 46, 50), (right - 46, 50), BLUE)
        arrow(ax, (right - 46, 147), (left + 46, 147), GREEN)

    label(212.5, 9, "单场执行    每个场景固定评估 7 条轨迹", size=10.5, weight="bold")
    label(212.5, 98, "跨轮优化    每轮最多替换 1 个矩阵", size=10.5, weight="bold")
    arrow(ax, (373, 79), (373, 118), GREEN)
    label(348, 98, "反馈", size=9)
    arrow(ax, (52, 118), (52, 79), GREEN)
    label(79, 98, "下一轮", size=9)

    arrow(ax, (52, 176), (52, 194), ORANGE)
    ax.add_patch(Rectangle((7, 195), 411, 28, fc="#FCF2E7", ec=ORANGE, lw=0.8))
    label(
        212.5,
        208.5,
        "六轮结束后固定规则    在 800 个场景上测试，另用 200 个四障碍场景复测",
        size=9.4,
    )
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/joint/figures"))
    parser.add_argument("--font", type=Path)
    args = parser.parse_args()
    use_chinese_font(args.font)
    args.out.mkdir(parents=True, exist_ok=True)
    fig = diagram()
    fig.savefig(args.out / "fig1.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
