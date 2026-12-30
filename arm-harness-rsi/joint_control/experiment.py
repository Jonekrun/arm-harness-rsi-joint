"""Failure-driven optimization of a two-waypoint controller, with exact model replay."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from actions import FRESH, HERE, LIMIT, TEST, TRAIN, VALID, Commands, encode
from control import FEATURES, SCALE, SLOTS, Batch, initial_rules

ROUNDS = 6
REPAIRS = 8
SEED = 42


def save(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def proposals(batch, rules, model, rng, mode):
    action, _, result, _ = batch.attempt(rules)
    failures = np.flatnonzero(~result.success)
    if not len(failures):
        return [], []
    anchors = rng.choice(failures, REPAIRS, replace=len(failures) < REPAIRS)
    mutations = []
    records = []
    for i in anchors:
        parent = rules[rng.integers(SLOTS)]
        noise = rng.normal(size=(4, FEATURES)) * SCALE[:, None]
        if mode in ("feedback", "failure_only"):
            feedback = (
                f" Current command {encode(action[i])} failed: link {result.link[i]}, "
                f"worst frame {result.tick[i]}/120, clearance {result.gap[i]:.0f} mm, "
                f"end error {result.error[i]:.0f} mm. Write a revised command, changing both via poses."
            )
            if mode == "failure_only":
                feedback = (
                    f" Current command {encode(action[i])} failed. "
                    "Write a revised command, changing both via poses."
                )
            revised, key = model.generate(batch.scenes[i], feedback)
        else:
            # Preserve the proposal budget, drawing an alternative instead of asking Qwen.
            revised = rng.integers(-LIMIT, LIMIT + 1)
            key = ""
        # Refit the intercept so that this controller reproduces the repaired command
        # on the anchor case while retaining the parent's input-dependent slopes.
        rule = parent.copy()
        rule[:, 1:] += noise[:, 1:] * 0.25
        rule[:, 0] = revised - batch.draft[i] - rule[:, 1:] @ batch.features[i, 1:]
        child = parent + noise * 0.45
        mutations.extend([rule, child])
        for scale in (0.25, 0.55):
            jitter = rng.normal(size=(4, FEATURES)) * SCALE[:, None] * scale
            mutations.extend([rule + jitter, child + jitter])
        records.append(
            {
                "seed": int(batch.seeds[i]),
                "original": action[i].tolist(),
                "gap_mm": float(result.gap[i]),
                "tick": int(result.tick[i]),
                "link": int(result.link[i]),
                "revised": revised.tolist(),
                "request_id": key,
            }
        )
    return np.round(mutations, 4), records


def train(trainset, dev, model, mode, seed=SEED):
    rng = np.random.default_rng(seed + 1)
    rules = initial_rules(seed)
    states = [rules.copy()]
    dev_score = int(dev.attempt(rules)[2].success.sum())
    log = [{"version": 0, "valid": dev_score, "rules": rules.tolist()}]
    for v in range(1, ROUNDS + 1):
        candidates, edits = proposals(trainset, rules, model, rng, mode)
        if not len(candidates):
            states.append(rules.copy())
            log.append({"version": v, "valid": dev_score, "reason": "No failures"})
            continue
        # Each challenger replaces exactly one existing repair; all versions have six.
        previous = trainset.attempt(rules)[3].success
        held = np.array(
            [np.delete(previous, i + 1, axis=0).any(axis=0) for i in range(SLOTS)]
        )
        passed = []
        for j in range(0, len(candidates), 8):
            outcomes = trainset.measure(trainset.rewrite(candidates[j : j + 8]))
            passed.append(outcomes.success)
        passed = np.concatenate(passed)
        scores = (passed[:, None, :] | held[None, :, :]).sum(axis=2)
        winner, slot = np.unravel_index(scores.argmax(), scores.shape)
        new = rules.copy()
        new[slot] = candidates[winner]
        score = int(dev.attempt(new)[2].success.sum())
        accepted = score > dev_score
        if accepted:
            rules = new
            dev_score = score
        states.append(rules.copy())
        log.append(
            {
                "version": v,
                "slot": int(slot) + 1,
                "proposal": int(winner),
                "train_before": int(previous.any(axis=0).sum()),
                "train_proposed": int(scores.max()),
                "dev_proposed": score,
                "accepted": accepted,
                "valid": dev_score,
                "candidate_rule": new[slot].tolist(),
                "rules": rules.tolist(),
                "edits": edits,
            }
        )
        print(
            mode,
            v,
            int(previous.any(axis=0).sum()),
            int(scores.max()),
            score,
            dev_score,
            flush=True,
        )
    return np.stack(states), log


def assess(batch, states, split, rows, save_trials):
    scores = []
    for version, rules in enumerate(states):
        a, slots, res, full = batch.attempt(rules)
        scores.append(int(res.success.sum()))
        if save_trials:
            for j, seed in enumerate(batch.seeds):
                rows.append(
                    {
                        "split": split,
                        "count": batch.count,
                        "seed": seed,
                        "version": version,
                        "request_id": batch.ids[j],
                        "draft": " ".join(map(str, batch.draft[j])),
                        "draft_success": int(full.success[0, j]),
                        "slot": int(slots[j]),
                        "action": " ".join(map(str, a[j])),
                        "success": int(res.success[j]),
                        "gap_mm": f"{res.gap[j]:.6f}",
                        "worst_tick": int(res.tick[j]),
                        "error_mm": f"{res.error[j]:.6f}",
                    }
                )
    return scores


def run(out, model):
    diagnostic = Batch(TRAIN, 4, model)
    valid = Batch(VALID, 4, model)
    variants = {}
    history = {}
    for mode in ("feedback", "random_edit", "no_model"):
        use_model = mode != "no_model"
        variants[mode], history[mode] = train(
            diagnostic if use_model else Batch(TRAIN, 4, None),
            valid if use_model else Batch(VALID, 4, None),
            model if use_model else None,
            mode,
        )
    # Selection is closed before any held-out task is evaluated.
    save(out / "history.json", history)
    groups = []
    rows = []
    for label, seeds, counts in [("test", TEST, range(1, 5)), ("fresh", FRESH, [4])]:
        for n in counts:
            batch = Batch(seeds, n, model)
            group = {
                "split": label,
                "count": n,
                "n": len(seeds),
                "direct": int(batch.initial.success.sum()),
            }
            for mode, states in variants.items():
                b = Batch(seeds, n, None) if mode == "no_model" else batch
                group[mode] = assess(b, states, label, rows, mode == "feedback")
            groups.append(group)
            print(group, flush=True)
    save(out / "summary.json", {"requests": len(model.used), "groups": groups})
    with (out / "trials.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/joint"))
    parser.add_argument("--endpoint")
    parser.add_argument("--archive", type=Path, default=HERE / "results")
    parser.add_argument(
        "--resume", action="store_true", help="Reuse an existing live request log"
    )
    args = parser.parse_args()
    if args.out.resolve() == args.archive.resolve():
        parser.error("Output must be separate from the archive")
    args.out.mkdir(parents=True, exist_ok=True)
    log = (args.out if args.endpoint else args.archive) / "commands.jsonl"
    if args.endpoint and log.exists() and not args.resume:
        parser.error("Choose a new output directory or use --resume for a partial run")
    run(args.out, Commands(log, args.endpoint))
    if not args.endpoint:
        for fn in ("history.json", "trials.csv", "summary.json"):
            if (args.out / fn).read_text(encoding="utf-8") != (
                args.archive / fn
            ).read_text(encoding="utf-8"):
                raise RuntimeError(f"Replay differs in {fn}")
        print("All recorded versions and trials reproduced.")


if __name__ == "__main__":
    main()
