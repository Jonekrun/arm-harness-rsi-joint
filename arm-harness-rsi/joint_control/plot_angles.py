"""Draw the command and the resulting two joint traces for the worked example."""

import argparse
from pathlib import Path

import numpy as np
from actions import build_scene, canonical
from plot_motion import COUNT, HERE, SEED, read_trials
from plot_style import BLUE, GREEN, ORANGE, canvas, plt, use_chinese_font
from verify_motion import trajectory


def draw(data):
    row = read_trials(data)[0]
    scene = build_scene(SEED, COUNT)
    command = np.array(row["draft"].split(), dtype=int).reshape(2, 2)
    start, end, _ = canonical(scene)
    start, end = np.degrees([start, end])
    angles = np.array(trajectory(scene, row["draft"]))
    sign = np.sign(scene.start[1] + scene.goal[1])
    angles[:, 0] -= (scene.start[0] + scene.goal[0]) / 2
    actual = sign * np.degrees(angles)
    frames = [0, 32, 64, 96, 120]
    baseline = np.vstack([np.linspace(start, end, 4), end])
    target = baseline.copy()
    target[1:3] += command
    fig = canvas(6.6)
    for j, name in enumerate(("肩关节", "肘关节")):
        ax = fig.add_axes((0.096 + j * 0.48, 0.199, 0.389, 0.605))
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#D7DDE2", linewidth=0.5)
        ax.spines[["top", "right"]].set_visible(False)
        for side in ("bottom", "left"):
            ax.spines[side].set_color("#859098")
        ax.plot(
            frames, baseline[:, j], color=GREEN, ls="--", lw=1.3, label="线性插值基准"
        )
        ax.plot(
            frames,
            target[:, j],
            color=ORANGE,
            marker="o",
            markevery=[1, 2],
            ms=5,
            lw=1.5,
            label="模型指定的参考角",
        )
        ax.plot(actual[:, j], color=BLUE, lw=1.35, ls=(0, (3, 1)), label="控制器跟踪角")
        for i, tick in enumerate(frames[1:3]):
            ax.vlines(
                tick, target[i + 1, j], baseline[i + 1, j], color="#556C80", lw=0.9
            )
            ax.annotate(
                f"{command[i, j]:+d}°".replace("-", "−"),
                (tick, target[i + 1, j]),
                xytext=(0, -13),
                textcoords="offset points",
                ha="center",
                fontsize=8,
            )
        ax.set_xlim(-3, 123)
        ax.set_ylim((-53, 41) if not j else (8, 95))
        ax.tick_params(labelsize=8, length=2)
        ax.set_xticks(frames)
        ax.set_ylabel(name + "角度（°）", labelpad=1)
        ax.set_xlabel("仿真帧号", labelpad=2)
        if not j:
            ax.legend(
                loc="lower left",
                bbox_to_anchor=(-0.12, 1.03),
                ncol=3,
                frameon=False,
                handlelength=2.2,
                handletextpad=0.5,
                columnspacing=1.7,
                fontsize=8.6,
            )
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "results")
    parser.add_argument("--out", type=Path, default=Path("runs/joint/figures"))
    parser.add_argument("--font", type=Path)
    args = parser.parse_args()
    use_chinese_font(args.font)
    args.out.mkdir(exist_ok=True, parents=True)
    fig = draw(args.data)
    fig.savefig(args.out / "fig2.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
