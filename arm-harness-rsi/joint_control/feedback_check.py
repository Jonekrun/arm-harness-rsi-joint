"""Measure the effect of replacing scene-specific simulation features at test time."""

import argparse
import json
from pathlib import Path

import numpy as np
from actions import FRESH, HERE, TEST, TRAIN, Commands
from control import Batch
from experiment import save


def evaluate(data):
    model = Commands(data / "commands.jsonl")
    log = json.loads((data / "history.json").read_text(encoding="utf-8"))["feedback"]
    rules = np.array(log[-1]["rules"])
    mean = Batch(TRAIN, 4, model).features[:, 3:].mean(axis=0)
    report = {"diagnostic_means": mean.tolist(), "groups": []}
    for split, seeds in (("test", TEST), ("fresh", FRESH)):
        batch = Batch(seeds, 4, model)
        inputs = batch.features.copy()
        original = batch.attempt(rules)[2].success
        results = {}
        for name, columns in (("time", [3]), ("gap", [4]), ("both", [3, 4])):
            batch.features[:] = inputs
            batch.features[:, columns] = mean[np.array(columns) - 3]
            changed = batch.attempt(rules)[2].success
            results[name] = {
                "success": int(changed.sum()),
                "lost": int((original & ~changed).sum()),
                "gained": int((~original & changed).sum()),
            }
        report["groups"].append(
            {
                "split": split,
                "n": len(seeds),
                "original": int(original.sum()),
                "replaced": results,
            }
        )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "results")
    parser.add_argument(
        "--out", type=Path, default=Path("runs/joint/feedback_check.json")
    )
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save(args.out, evaluate(args.data))
