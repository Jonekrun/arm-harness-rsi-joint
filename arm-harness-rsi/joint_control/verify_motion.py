"""Recompute initial and final joint commands with the scalar servo and link geometry.

The dense check linearly interpolates joint poses between controller ticks. It is
a sampling audit, not a new controller run or a continuous collision certificate.
"""

import argparse
import csv
import json
from itertools import pairwise
from math import dist, isclose, radians
from pathlib import Path
from typing import NamedTuple

from actions import FRESH, TEST, build_scene
from geometry import GAIN, MAX_SPEED, Pair, Scene, gaps, points

TICKS = 120
SEGMENT = 32
HZ = 30
SUBDIVISIONS = 32
VERSIONS = (0, 6)
SEEDS = {"test": TEST, "fresh": FRESH}


class Check(NamedTuple):
    success: bool
    gap_mm: float
    worst_tick: int


def trajectory(scene: Scene, action) -> tuple[Pair, ...]:
    """Track two offset waypoints, returning each original-frame pose including tick 0."""
    values = action.split() if isinstance(action, str) else action
    shoulder1, elbow1, shoulder2, elbow2 = map(float, values)
    sign = 1 if scene.start[1] + scene.goal[1] > 0 else -1

    def waypoint(fraction, shoulder, elbow):
        a, b = scene.start
        return (
            a + (scene.goal[0] - a) * fraction + sign * radians(shoulder),
            b + (scene.goal[1] - b) * fraction + sign * radians(elbow),
        )

    nodes = (
        scene.start,
        waypoint(1 / 3, shoulder1, elbow1),
        waypoint(2 / 3, shoulder2, elbow2),
        scene.goal,
    )

    def step(angle, target):
        speed = max(-MAX_SPEED, min(MAX_SPEED, GAIN * (target - angle)))
        return angle + speed / HZ

    path = [scene.start]
    for tick in range(1, TICKS + 1):
        phase = min(3 * SEGMENT, tick)
        index, remainder = divmod(phase - 1, SEGMENT)
        weight = (remainder + 1) / SEGMENT
        a, b = nodes[index]
        c, d = nodes[index + 1]
        q1, q2 = path[-1]
        path.append((step(q1, a + weight * (c - a)), step(q2, b + weight * (d - b))))
    return tuple(path)


def measure(scene, path):
    """Apply the original >0 clearance and <30 mm endpoint criteria."""
    smallest, tick = min((min(gaps(scene, q)[:2]), i) for i, q in enumerate(path))
    error = dist(points(path[-1])[1], points(scene.goal)[1])
    return Check(smallest > 0 and error < 0.03, 1000 * smallest, tick)


def check(scene: Scene, action) -> Check:
    return measure(scene, trajectory(scene, action))


def dense_minimum(scene, path):
    """Return minimum whole-arm clearance (mm) and fractional controller tick."""
    best = (min(gaps(scene, path[-1])[:2]), TICKS)
    for tick, (left, right) in enumerate(pairwise(path)):
        da = (right[0] - left[0]) / SUBDIVISIONS
        db = (right[1] - left[1]) / SUBDIVISIONS
        for j in range(SUBDIVISIONS):
            q = (left[0] + j * da, left[1] + j * db)
            best = min(best, (min(gaps(scene, q)[:2]), tick + j / SUBDIVISIONS))
    return 1000 * best[0], best[1]


def read_groups(csv_path):
    groups = {}
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            split = row["split"]
            if split not in SEEDS or row["version"] not in {"0", "6"}:
                continue
            count, seed, version = (
                int(row[key]) for key in ("count", "seed", "version")
            )
            group = groups.setdefault((split, count), {})
            if (seed, version) in group:
                raise ValueError(
                    f"Duplicate trial: {split=} {count=} {seed=} {version=}"
                )
            group[seed, version] = row
    if not groups:
        raise ValueError("No initial/final test trials found")
    for (split, count), rows in groups.items():
        expected = {(seed, version) for seed in SEEDS[split] for version in VERSIONS}
        if rows.keys() != expected:
            raise ValueError(f"Incomplete or unexpected trials: {split=} {count=}")
    return groups


def inspect_group(split, count, rows):
    passed = {version: 0 for version in VERSIONS}
    contacts = []
    max_gap_error = 0.0
    for seed in SEEDS[split]:
        scene = build_scene(seed, count)
        for version in VERSIONS:
            row = rows[seed, version]
            path = trajectory(scene, row["action"])
            result = measure(scene, path)
            gap = float(row["gap_mm"])
            if int(row["success"]) != result.success or not isclose(
                gap, result.gap_mm, abs_tol=0.001, rel_tol=0
            ):
                raise ValueError(
                    f"{split=} {count=} {seed=} {version=} expected {row['success']}, "
                    f"{gap:.6f} mm; measured {result}"
                )
            max_gap_error = max(max_gap_error, abs(gap - result.gap_mm))
            passed[version] += result.success
            if version == VERSIONS[-1]:
                dense, tick = dense_minimum(scene, path)
                if dense > result.gap_mm + 1e-8:
                    raise ValueError(
                        f"Dense check missed a recorded minimum: {seed=} {count=}"
                    )
                if result.success and dense <= 0:
                    contacts.append(
                        {
                            "seed": seed,
                            "tick": tick,
                            "gap_mm": dense,
                            "original_gap_mm": result.gap_mm,
                        }
                    )
    return {
        "split": split,
        "count": count,
        "n": len(SEEDS[split]),
        "verified_rows": len(rows),
        "max_gap_error_mm": max_gap_error,
        "initial_success": passed[VERSIONS[0]],
        "final_success": passed[VERSIONS[-1]],
        "interpolated_success": passed[VERSIONS[-1]] - len(contacts),
        "contacts": contacts,
    }


def audit(data):
    by_group = read_groups(data / "trials.csv")
    groups = [
        inspect_group(split, count, by_group[split, count])
        for split in SEEDS
        for count in sorted(n for name, n in by_group if name == split)
    ]
    return {
        "versions": VERSIONS,
        "recorded_poses": TICKS + 1,
        "subdivisions": SUBDIVISIONS,
        "interpolated_poses": TICKS * SUBDIVISIONS + 1,
        "verified_rows": sum(g["verified_rows"] for g in groups),
        "groups": groups,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, default=Path(__file__).resolve().parent / "results"
    )
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = json.dumps(audit(args.data), indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report + "\n", encoding="utf-8")
    else:
        print(report)


if __name__ == "__main__":
    main()
