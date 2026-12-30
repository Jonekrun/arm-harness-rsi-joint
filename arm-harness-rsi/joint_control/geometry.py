"""A kinematic two-link arm for workspace sampling and independent trajectory checks.

Positions are in metres, joint angles in radians and time in seconds. The
second angle is relative to the first link. Collision checks use capsules
around the full links. They record contact but do not simulate impact forces.
"""

from dataclasses import dataclass
from functools import lru_cache
from math import ceil, cos, hypot, sin

Pair = tuple[float, float]
Circle = tuple[float, float, float]
L1, L2 = 1.0, 0.85
LINK_RADIUS = 0.035
DURATION = 4.0
GAIN = 14.0
MAX_SPEED = 1.2


@dataclass(frozen=True)
class Scene:
    start: Pair
    goal: Pair
    circles: tuple[Circle, ...]
    routes: tuple[Pair, ...]
    direct: int


def points(q: Pair) -> tuple[Pair, Pair]:
    """Return the elbow and tip of an arm whose base is at (0, 0)."""
    a, b = q
    x, y = L1 * cos(a), L1 * sin(a)
    return (x, y), (x + L2 * cos(a + b), y + L2 * sin(a + b))


def _distance(x: float, y: float, a: Pair, b: Pair) -> float:
    """Distance from (x, y) to the closest point on a finite link."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    rx, ry = x - a[0], y - a[1]
    t = min(1.0, max(0.0, (rx * dx + ry * dy) / (dx * dx + dy * dy)))
    return hypot(rx - t * dx, ry - t * dy)


def gaps(scene: Scene, q: Pair) -> tuple[float, float, float]:
    """Signed minimum clearance of link 1, link 2 and tip, respectively."""
    elbow, tip = points(q)
    first = second = end = float("inf")
    for x, y, radius in scene.circles:
        margin = radius + LINK_RADIUS
        first = min(first, _distance(x, y, (0.0, 0.0), elbow) - margin)
        second = min(second, _distance(x, y, elbow, tip) - margin)
        end = min(end, hypot(x - tip[0], y - tip[1]) - margin)
    return first, second, end


def _advance(q: float, target: float, dt: float) -> float:
    speed = min(MAX_SPEED, max(-MAX_SPEED, GAIN * (target - q)))
    return q + dt * speed


@lru_cache(maxsize=2048)
def rollout(scene: Scene, index: int, steps: int = 120) -> tuple[Pair, ...]:
    """Track one waypoint with a rate-limited proportional servo.

    Return the initial pose and one pose per requested step. Integrate at
    30 Hz or faster even for sparse output. The final 20% is settling time.
    """
    if steps < 1 or not 0 <= index < len(scene.routes):
        raise ValueError("expected a valid route index and positive step count")
    waypoint = scene.routes[index]
    substeps = ceil(120 / steps)
    ticks = steps * substeps
    dt = DURATION / ticks
    a, b = scene.start
    path = [scene.start]
    for tick in range(1, ticks + 1):
        phase = min(2.0, 2.5 * tick / ticks)
        if phase <= 1.0:
            start, end, t = scene.start, waypoint, phase
        else:
            start, end, t = waypoint, scene.goal, phase - 1.0
        a = _advance(a, start[0] + t * (end[0] - start[0]), dt)
        b = _advance(b, start[1] + t * (end[1] - start[1]), dt)
        if tick % substeps == 0:
            path.append((a, b))
    return tuple(path)
