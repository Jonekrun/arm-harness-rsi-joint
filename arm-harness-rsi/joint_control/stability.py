"""Repeat four controller variants on four-obstacle scenes with five search seeds."""

import argparse
import json
from pathlib import Path

from actions import FRESH, HERE, TEST, TRAIN, VALID, Commands
from control import Batch
from experiment import save, train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=HERE / "results")
    parser.add_argument("--out", type=Path, default=Path("runs/joint"))
    parser.add_argument(
        "--endpoint", help="Request new repairs for extra seeds, reusing the base run"
    )
    args = parser.parse_args()
    if args.archive.resolve() == args.out.resolve():
        parser.error("Use an output directory separate from the archive")
    args.out.mkdir(parents=True, exist_ok=True)
    extra = (args.out if args.endpoint else args.archive) / "extra_commands.jsonl"
    model = Commands(extra, args.endpoint)
    base = Commands(args.archive / "commands.jsonl")
    if model.log.keys() & base.log.keys():
        raise ValueError("Extra and base requests overlap")
    model.log.update(base.log)
    datasets = {
        use_model: [
            Batch(split, 4, model if use_model else None)
            for split in (TRAIN, VALID, TEST, FRESH)
        ]
        for use_model in (True, False)
    }
    records = []
    for seed in range(42, 47):
        for mode in ("feedback", "failure_only", "random_edit", "no_model"):
            diagnostic, valid, test, fresh = datasets[mode != "no_model"]
            states, log = train(
                diagnostic, valid, model if mode != "no_model" else None, mode, seed
            )
            record = {
                "search_seed": seed,
                "mode": mode,
                "valid": [entry["valid"] for entry in log],
            }
            for label, batch in (("test", test), ("fresh", fresh)):
                record[label] = [
                    int(batch.attempt(state)[2].success.sum()) for state in states
                ]
            print(record, flush=True)
            records.append(record)
    save(args.out / "stability.json", records)
    if not args.endpoint and records != json.loads(
        (args.archive / "stability.json").read_text(encoding="utf-8")
    ):
        raise RuntimeError("Repeated runs differ from the archive")


if __name__ == "__main__":
    main()
