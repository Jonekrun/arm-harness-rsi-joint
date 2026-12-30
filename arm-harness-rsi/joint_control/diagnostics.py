"""Pair four-obstacle trials by seed and replay the model's raw failure edits."""

import argparse
import csv
import json
from collections import Counter
from itertools import pairwise
from math import isclose
from pathlib import Path

from actions import FRESH, HERE, TEST, build_scene
from verify_motion import check


def compare(before, after):
    return {
        "retained": len(before & after),
        "gained": len(after - before),
        "lost": len(before - after),
        "net": len(after) - len(before),
    }


def draft_profile(drafts):
    """Count angular offsets, not physical trajectories, once per scene."""
    frequencies = Counter(drafts.values())
    return {
        "distinct_commands": len(frequencies),
        "same_offsets_at_both_waypoints": sum(a[:2] == a[2:] for a in drafts.values()),
        "most_frequent": [
            {"degrees": command, "count": n}
            for command, n in frequencies.most_common(5)
        ],
    }


def paired_results(rows, split, seeds, versions):
    successes = [set() for _ in versions]
    seen = set()
    drafts = {}
    for row in rows:
        if row["split"] != split:
            continue
        seed, version = int(row["seed"]), int(row["version"])
        if version not in versions or (seed, version) in seen:
            raise ValueError(f"Invalid trial: {split=} {seed=} {version=}")
        seen.add((seed, version))
        command = tuple(map(int, row["draft"].split()))
        if drafts.setdefault(seed, command) != command:
            raise ValueError(f"Draft changed across versions for {seed=}")
        if int(row["success"]):
            successes[version].add(seed)
    if seen != {(s, v) for s in seeds for v in versions}:
        raise ValueError(f"Incomplete or unexpected four-obstacle trials for {split=}")
    report = {
        "n": len(drafts),
        "drafts": draft_profile(drafts),
        "success_by_version": [len(group) for group in successes],
        "changes": [
            {"version": v, **compare(before, after)}
            for v, (before, after) in enumerate(pairwise(successes), start=1)
        ],
        "initial_to_final": compare(successes[0], successes[-1]),
    }
    return report, successes


def edit_counts(edits):
    return {
        "n": len(edits),
        "repeated_command": sum(e["repeated"] for e in edits),
        "changed_both_waypoints": sum(e["changed_both"] for e in edits),
        "clearance_improved": sum(e["improved"] for e in edits),
        "directly_repaired": sum(e["passed"] for e in edits),
    }


def replay_edits(history):
    """Check revised commands before the rule fit, mutation, and validation steps."""
    edits = []
    for state in history[1:]:
        for item in state.get("edits", []):
            seed = item["seed"]
            scene = build_scene(seed, 4)
            a, b = item["original"], item["revised"]
            before = check(scene, a)
            after = check(scene, b)
            if before.success or not isclose(
                before.gap_mm, item["gap_mm"], abs_tol=1e-6
            ):
                raise ValueError(
                    f"Recorded failure disagrees with simulation for {seed=}"
                )
            edits.append(
                {
                    "version": state["version"],
                    "seed": seed,
                    "request_id": item["request_id"],
                    "repeated": a == b,
                    "changed_both": a[:2] != b[:2] and a[2:] != b[2:],
                    "gap_before_mm": round(before.gap_mm, 6),
                    "gap_after_mm": round(after.gap_mm, 6),
                    "improved": after.gap_mm > before.gap_mm + 1e-6,
                    "passed": after.success,
                }
            )
    unique = {e["request_id"]: e for e in edits}
    return {
        "distinct_seeds": len({e["seed"] for e in edits}),
        "all_uses": edit_counts(edits),
        "distinct_requests": edit_counts(list(unique.values())),
        "edits": edits,
    }


def diagnostics(data):
    history = json.loads((data / "history.json").read_text(encoding="utf-8"))[
        "feedback"
    ]
    versions = range(len(history))
    with (data / "trials.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["count"] == "4"]
    test, _ = paired_results(rows, "test", TEST, versions)
    fresh, _ = paired_results(rows, "fresh", FRESH, versions)
    return {
        "test": test,
        "fresh": fresh,
        "raw_edits": replay_edits(history),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "results")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = json.dumps(diagnostics(args.data), indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report + "\n", encoding="utf-8")
    else:
        print(report)


if __name__ == "__main__":
    main()
