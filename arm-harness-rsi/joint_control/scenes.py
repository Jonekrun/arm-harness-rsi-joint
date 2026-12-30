"""Paired obstacle layouts with a shrinking set of physically viable reference paths."""

from dataclasses import replace
from functools import cache
from itertools import combinations, product
from math import dist, pi
from random import Random

import numpy as np
from geometry import L1, L2, LINK_RADIUS, Scene, gaps, points, rollout

COUNTS = (1, 2, 3, 4)
FIRST_OFFSETS = (-0.96, -0.72, -0.48, -0.24, 0.0, 0.24, 0.48, 0.72, 0.96)
SECOND_OFFSETS = (-1.4, -1.1, -0.7, -0.35, 0.0, 0.35, 0.7, 1.1, 1.4)


def reference_scene(scene: Scene) -> Scene:
    """Expand the waypoint grid only for measuring task feasibility, never for selection."""
    a, b = scene.routes[scene.direct]
    grid = tuple((a + da, b + db) for da, db in product(FIRST_OFFSETS, SECOND_OFFSETS))
    return replace(scene, routes=grid, direct=grid.index((a, b)))


def line_distance(p, a, b):
    return abs((p[0] - a[0]) * (b[1] - a[1]) - (p[1] - a[1]) * (b[0] - a[0])) / dist(
        a, b
    )


def dispersed(center, disks, start, goal):
    if len(disks) == 1 and line_distance(center, start, goal) < 0.28:
        return False
    if any(dist(center, c[:2]) < 0.38 for c in disks):
        return False
    for left, right in combinations(disks, 2):
        a, b = left[:2], right[:2]
        area2 = line_distance(center, a, b) * dist(a, b)
        if area2 < 0.18 * max(dist(a, b), dist(center, a), dist(center, b)):
            return False
    return True


def reference_poses(scene):
    """Store elbow (ex, ey) and forearm vector (vx, vy) over actual controller rollouts."""
    ref = reference_scene(scene)
    paths = np.asarray([rollout(ref, i) for i in range(len(ref.routes))])
    a, b = paths[:, :, 0], paths[:, :, 1]
    ex, ey = L1 * np.cos(a), L1 * np.sin(a)
    vx, vy = L2 * np.cos(a + b), L2 * np.sin(a + b)
    x, y = points(scene.goal)[1]
    reaches = np.hypot(ex[:, -1] + vx[:, -1] - x, ey[:, -1] + vy[:, -1] - y) < 0.03
    return np.stack([ex, ey, vx, vy], axis=1)[reaches]


def clears_disk(poses, disk):
    """Vectorized distance to both finite links for every frame of the surviving routes."""
    x, y, radius = disk
    ex, ey, vx, vy = poses.transpose(1, 0, 2)
    t = np.clip((ex * x + ey * y) / L1**2, 0, 1)
    squared1 = (x - t * ex) ** 2 + (y - t * ey) ** 2
    dx, dy = x - ex, y - ey
    t = np.clip((vx * dx + vy * dy) / L2**2, 0, 1)
    squared2 = (dx - t * vx) ** 2 + (dy - t * vy) ** 2
    return np.minimum(squared1, squared2).min(axis=1) > (radius + LINK_RADIUS) ** 2


def add_disk(rng, scene, tips, poses):
    start, goal = points(scene.start)[1], points(scene.goal)[1]
    reach = L1 + L2
    for _ in range(350):
        center = rng.uniform(-reach, reach), rng.uniform(-reach, reach)
        radius = rng.uniform(0.063, 0.110)
        if dist((0, 0), center) > reach or not dispersed(
            center, scene.circles, start, goal
        ):
            continue
        if not scene.circles and not any(dist(center, p) < radius for p in tips):
            continue
        disk = (*center, radius)
        alone = replace(scene, circles=(disk,))
        if any(min(gaps(alone, q)[:2]) < 0.03 for q in (scene.start, scene.goal)):
            continue
        clear = clears_disk(poses, disk)
        # The next counts must each remove a path while leaving at least one at the end.
        if len(COUNTS) - len(scene.circles) <= clear.sum() < len(poses):
            return replace(scene, circles=scene.circles + (disk,)), poses[clear]
    return None


@cache
def generate(seed: int):
    """Draw an obstacle layout independently of the learned controller."""
    rng = Random(seed)
    for _ in range(10000):
        a = rng.uniform(-pi, pi)
        b = rng.choice((-1, 1)) * rng.uniform(0.50, 1.95)
        sign = rng.choice((-1, 1))
        da = sign * rng.uniform(0.38, 0.68)
        db = -sign * rng.uniform(0.16, 0.95)
        start, goal = (a - da, b - db), (a + da, b + db)
        if not 1.0 <= dist(points(start)[1], points(goal)[1]) <= 1.95:
            continue
        mid = (a, b)
        # Advance the benchmark random stream to keep published scene seeds stable.
        for bound in (5, 4, 3, 2):
            rng.randrange(bound)
        scene = Scene(start, goal, (), (mid,), 0)
        tips = [points(q)[1] for q in rollout(scene, scene.direct)]
        poses = reference_poses(scene)
        remaining = []
        for _ in COUNTS:
            proposal = add_disk(rng, scene, tips, poses)
            if proposal is None:
                break
            scene, poses = proposal
            remaining.append(len(poses))
        else:
            return scene, tuple(remaining)
    raise RuntimeError(f"Cannot construct a solvable scene for seed {seed}")


@cache
def build_scene(seed: int, count: int) -> Scene:
    if count not in COUNTS:
        raise ValueError("Expected one to four obstacles")
    base, _ = generate(seed)
    return replace(base, circles=base.circles[:count])
