"""Two via poses, a 30 Hz rate-limited servo and collision-triggered motion repairs."""

from dataclasses import dataclass
from functools import cache

import numpy as np
from actions import LIMIT, build_scene, canonical

SLOTS = 6
FEATURES = 5
SCALE = np.array([28.0, 40.0, 28.0, 40.0])


@dataclass
class Outcome:
    success: np.ndarray
    gap: np.ndarray
    tick: np.ndarray
    link: np.ndarray
    error: np.ndarray


@cache
def geometry(seeds, count):
    scenes = [build_scene(seed, count) for seed in seeds]
    start, goal, disks = zip(*(canonical(scene) for scene in scenes))
    return scenes, np.array(start), np.array(goal), np.array(disks)


def simulate(start, goal, disks, commands):
    """Evaluate K controllers on N scenes in canonical coordinates, shape (K,N,4)."""
    k, n, _ = commands.shape
    delta = (goal - start) / 3
    via1 = start + delta + np.radians(commands[:, :, :2])
    via2 = start + 2 * delta + np.radians(commands[:, :, 2:])
    q = np.broadcast_to(start, (k, n, 2)).copy()
    path = np.empty((121, k, n, 2))
    path[0] = q
    for tick in range(1, 121):
        if tick <= 32:
            ref = start + (via1 - start) * (tick / 32)
        elif tick <= 64:
            ref = via1 + (via2 - via1) * ((tick - 32) / 32)
        elif tick <= 96:
            ref = via2 + (goal - via2) * ((tick - 64) / 32)
        else:
            ref = goal
        q += np.clip(14 * (ref - q), -1.2, 1.2) / 30
        path[tick] = q
    a, b = path[..., 0], path[..., 1]
    ex, ey = np.cos(a), np.sin(a)
    vx, vy = 0.85 * np.cos(a + b), 0.85 * np.sin(a + b)
    gap = np.full_like(ex, np.inf)
    link = np.zeros_like(ex, dtype=np.int8)
    for idx in range(disks.shape[1]):
        x, y, r = disks[:, idx].T
        t = np.clip(ex * x + ey * y, 0, 1)
        first = (x - t * ex) ** 2 + (y - t * ey) ** 2
        dx, dy = x - ex, y - ey
        t = np.clip((vx * dx + vy * dy) / 0.85**2, 0, 1)
        second = (dx - t * vx) ** 2 + (dy - t * vy) ** 2
        distance = np.sqrt(np.minimum(first, second)) - r - 0.035
        link = np.where(distance < gap, 1 + (second < first).astype(np.int8), link)
        gap = np.minimum(gap, distance)
    tick = gap.argmin(axis=0)
    link = np.take_along_axis(link, tick[None], axis=0)[0]
    gap = gap.min(axis=0) * 1000
    ga, gb = goal.T
    error = (
        np.hypot(
            ex[-1] + vx[-1] - np.cos(ga) - 0.85 * np.cos(ga + gb),
            ey[-1] + vy[-1] - np.sin(ga) - 0.85 * np.sin(ga + gb),
        )
        * 1000
    )
    return Outcome((gap > 0) & (error < 30), gap, tick, link, error)


class Batch:
    """A draft and feedback from one dry run per scene. No access to the reference grid."""

    def __init__(self, seeds, count, model):
        self.seeds = list(seeds)
        self.count = count
        self.scenes, self.start, self.goal, self.disks = geometry(tuple(seeds), count)
        if model is not None:
            pairs = [model.generate(scene) for scene in self.scenes]
            self.draft = np.array([p[0] for p in pairs])
            self.ids = [p[1] for p in pairs]
        else:
            self.draft = np.zeros((len(seeds), 4), dtype=int)
            self.ids = [""] * len(seeds)
        self.initial = self.measure(self.draft[None])
        # Features are derived only from the planned motion and its first simulated execution.
        self.features = np.column_stack(
            [
                np.ones(len(seeds)),
                np.sign(self.goal[:, 0] - self.start[:, 0]),
                (self.start[:, 1] + self.goal[:, 1]) / 2 - 1.25,
                self.initial.tick[0] / 48 - 1,
                self.initial.gap[0] / 120,
            ]
        )

    def measure(self, actions):
        return simulate(self.start, self.goal, self.disks, actions)

    def rewrite(self, rules):
        correction = np.einsum("jaf,nf->jna", rules, self.features)
        return np.clip(np.rint(self.draft + correction), -LIMIT, LIMIT).astype(int)

    def attempt(self, rules):
        actions = np.concatenate([self.draft[None], self.rewrite(rules)])
        repaired = self.measure(actions[1:])
        fields = ("success", "gap", "tick", "link", "error")
        outcomes = Outcome(
            *(
                np.concatenate([getattr(self.initial, key), getattr(repaired, key)])
                for key in fields
            )
        )
        # Six repairs are evaluated together. Select the first pass in priority order.
        accepted = outcomes.success.any(axis=0)
        chosen = np.where(
            accepted, outcomes.success.argmax(axis=0), outcomes.gap.argmax(axis=0)
        )
        coords = chosen, np.arange(len(chosen))
        return (
            actions[coords],
            chosen,
            Outcome(
                *(
                    getattr(outcomes, key)[coords]
                    for key in ("success", "gap", "tick", "link", "error")
                )
            ),
            outcomes,
        )


def initial_rules(seed):
    rng = np.random.default_rng(seed)
    rules = np.zeros((SLOTS, 4, FEATURES))
    rules[:, :, 0] = np.rint(rng.normal(size=(SLOTS, 4)) * SCALE * 0.5)
    return rules
