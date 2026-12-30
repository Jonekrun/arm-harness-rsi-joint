"""Compare a raw joint command with two held-out replays of the learned repair rules."""

import argparse
import csv
import json
from dataclasses import replace
from math import dist, isclose
from pathlib import Path

from actions import build_scene
from geometry import LINK_RADIUS, gaps, points
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
from plot_style import BLUE, GREEN, ORANGE, canvas, plt, use_chinese_font
from verify_motion import SUBDIVISIONS, TICKS, check, dense_minimum, trajectory

HERE = Path(__file__).resolve().parent
SEED, COUNT = 11062, 4
DISPLAY = (None, 3, 6)  # None is the raw draft, not the initial set of six repairs.
FILL = "#F8C993"


def read_trials(data):
    with (data / "trials.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = [
            r
            for r in csv.DictReader(stream)
            if r["split"] == "test"
            and int(r["seed"]) == SEED
            and int(r["count"]) == COUNT
        ]
    rows.sort(key=lambda row: int(row["version"]))
    if [int(r["version"]) for r in rows] != list(range(7)):
        raise ValueError("Expected all seven versions for the selected four-disk test.")
    if len({(r["request_id"], r["draft"], r["draft_success"]) for r in rows}) != 1:
        raise ValueError("Versions in this comparison must use the same model draft.")
    return rows


def measure_trial(scene, row, raw=False):
    """Replay one selected action and identify the link and disk at minimum clearance."""
    field = "draft" if raw else "action"
    action = list(map(int, row[field].split()))
    path = trajectory(scene, action)
    result = check(scene, action)
    if int(row["draft_success" if raw else "success"]) != result.success:
        raise ValueError("Recorded and replayed outcomes differ.")
    if not raw and (
        int(row["worst_tick"]) != result.worst_tick
        or not isclose(float(row["gap_mm"]), result.gap_mm, abs_tol=0.001)
    ):
        raise ValueError("Recorded minimum clearance does not match the scalar replay.")

    q = path[result.worst_tick]
    gap, disk, link = min(
        (g, d, k)
        for d, circle in enumerate(scene.circles, 1)
        for k, g in enumerate(gaps(replace(scene, circles=(circle,)), q)[:2], 1)
    )
    assert isclose(1000 * gap, result.gap_mm, abs_tol=1e-8)
    dense, tick = dense_minimum(scene, path)
    error = dist(points(path[-1])[1], points(scene.goal)[1]) * 1000
    return {
        "version": None if raw else int(row["version"]),
        "slot": 0 if raw else int(row["slot"]),
        "action_deg": action,
        "success": result.success,
        "gap_mm": result.gap_mm,
        "worst_tick": result.worst_tick,
        "nearest_disk": disk,
        "nearest_link": link,
        "tip_gap_at_worst_tick_mm": gaps(scene, q)[2] * 1000,
        "min_tip_gap_mm": min(gaps(scene, pose)[2] for pose in path) * 1000,
        "error_mm": error,
        "interpolated_gap_mm": dense,
        "interpolated_tick": tick,
        "interpolated_success": dense > 0 and error < 30,
    }


def case(data):
    rows = read_trials(data)
    scene = build_scene(SEED, COUNT)
    draft = measure_trial(scene, rows[0], raw=True)
    versions = [measure_trial(scene, row) for row in rows]
    panels = [draft if v is None else versions[v] for v in DISPLAY]
    assert [v["success"] for v in versions] == [False] * 4 + [True] * 3
    assert all(v["action_deg"] == versions[-1]["action_deg"] for v in versions[4:])
    assert [p["interpolated_success"] for p in panels] == [False, False, True]
    assert len({tuple(p["action_deg"]) for p in panels}) == 3

    record = {
        "split": "test",
        "seed": SEED,
        "count": COUNT,
        "request_id": rows[0]["request_id"],
        "action_order": ["shoulder_1", "elbow_1", "shoulder_2", "elbow_2"],
        "coordinates": "Offsets in canonical degrees. Tip positions and disks in world metres.",
        "start_tip": points(scene.start)[1],
        "goal_tip": points(scene.goal)[1],
        "disks_x_y_radius": scene.circles,
        "frames": TICKS + 1,
        "subdivisions": SUBDIVISIONS,
        "dense_poses": TICKS * SUBDIVISIONS + 1,
        "first_passing_version": 4,
        "display": DISPLAY,
        "draft": draft,
        "versions": versions,
    }
    return scene, panels, record


def draw_motion(ax, scene, path, tick, bounds):
    """Use identical limits and physical link thickness in every panel."""
    ax.set_axis_off()
    ax.set_aspect("equal")
    ax.set_xlim(bounds[:2])
    ax.set_ylim(bounds[2:])
    ax.apply_aspect()
    scale = ax.transData.transform((1, 0))[0] - ax.transData.transform((0, 0))[0]
    width = 2 * LINK_RADIUS * scale * 72 / ax.figure.dpi

    for x, y, r in scene.circles:
        ax.add_patch(Circle((x, y), r, facecolor=FILL, edgecolor="none", zorder=1))
        ax.add_patch(
            Circle((x, y), r, facecolor="none", edgecolor=ORANGE, lw=0.95, zorder=5)
        )
    tips = [points(q)[1] for q in path]
    ax.plot(*zip(*tips), color=BLUE, lw=1.4, linestyle=(0, (2.5, 1.05)), zorder=2)
    elbow, tip = points(path[tick])
    ax.plot(
        *zip((0, 0), elbow, tip),
        color=GREEN,
        lw=width,
        solid_capstyle="round",
        solid_joinstyle="round",
        zorder=3,
    )
    ax.plot(*elbow, "o", color="white", mec=GREEN, mew=1.05, ms=4.1, zorder=4)
    ax.plot(0, 0, "s", color="#253B45", ms=4.3, zorder=4)
    ax.plot(*tips[0], "o", color="white", mec=BLUE, mew=1.15, ms=4.8, zorder=6)
    ax.plot(*points(scene.goal)[1], "*", color="black", ms=7.8, zorder=6)


def compare(scene, panels):
    paths = [trajectory(scene, p["action_deg"]) for p in panels]
    coords = [(0, 0), points(scene.goal)[1]]
    for path, panel in zip(paths, panels):
        coords.append(points(path[panel["worst_tick"]])[0])
        coords.extend(points(q)[1] for q in path)
    for x, y, r in scene.circles:
        coords.extend(((x - r, y - r), (x + r, y + r)))
    xs, ys = zip(*coords)
    bounds = min(xs) - 0.08, max(xs) + 0.08, min(ys) - 0.08, max(ys) + 0.08

    fig = canvas(7.1)
    for i, (path, panel) in enumerate(zip(paths, panels)):
        x = (i + 0.5) / 3
        ax = fig.add_axes((x - 0.153, 0.215, 0.306, 0.585))
        draw_motion(ax, scene, path, panel["worst_tick"], bounds)
        source = (
            "Qwen 原始指令"
            if panel["version"] is None
            else f"第 {panel['version']} 轮规则"
        )
        outcome = "通过" if panel["success"] else "碰撞"
        command = ", ".join(
            f"{a:+d}°" if a else "0°" for a in panel["action_deg"]
        ).replace("-", "−")
        gap = f"{panel['gap_mm']:.1f}".replace("-", "−")
        fig.text(
            x,
            0.944,
            f"{source}，{outcome}",
            ha="center",
            va="center",
            fontsize=9.1,
            weight="bold",
        )
        fig.text(x, 0.856, f"({command})", ha="center", va="center", fontsize=8.5)
        fig.text(
            x,
            0.156,
            f"第 {panel['worst_tick']} 帧，最小间隙 {gap} mm",
            ha="center",
            va="center",
            fontsize=8,
        )
    for x in (1 / 3, 2 / 3):
        fig.add_artist(Line2D([x, x], [0.115, 0.975], lw=0.65, color="#C6CDD4"))

    items = [
        Line2D(
            [], [], color=BLUE, marker="o", mfc="white", lw=0, ms=4.8, label="末端起点"
        ),
        Line2D([], [], color="black", marker="*", lw=0, ms=7.5, label="末端目标"),
        Line2D([], [], color=BLUE, ls="--", lw=1.4, label="全程末端轨迹"),
        Line2D([], [], color=GREEN, lw=3, label="最小间隙时的连杆"),
        Line2D([], [], color=ORANGE, marker="o", mfc=FILL, lw=0, ms=6, label="障碍物"),
    ]
    fig.legend(
        handles=items,
        loc="center",
        bbox_to_anchor=(0.5, 0.05),
        ncol=len(items),
        frameon=False,
        handlelength=1.4,
        handletextpad=0.45,
        columnspacing=1.2,
        fontsize=8,
    )
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "results")
    parser.add_argument("--out", type=Path, default=Path("runs/joint/figures"))
    parser.add_argument("--font", type=Path)
    args = parser.parse_args()
    use_chinese_font(args.font)
    scene, panels, metadata = case(args.data)
    fig = compare(scene, panels)
    args.out.mkdir(exist_ok=True, parents=True)
    fig.savefig(args.out / "fig4.png")
    plt.close(fig)
    (args.out / "case.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
