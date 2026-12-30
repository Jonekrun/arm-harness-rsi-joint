"""Constrained Qwen joint commands, canonical scene coordinates, and offline replay."""

import hashlib
import json
import math
import re
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
from scenes import build_scene as build_scene

WEIGHTS_SHA256 = "b46661073c18e5b56a41fa320975f866a00def1ff08feef4718e013258896f8c"

HERE = Path(__file__).resolve().parent
TRAIN = range(12000, 12128)
VALID = range(12200, 12280)
TEST = range(11000, 11200)
FRESH = range(13000, 13200)
LIMIT = np.array([59, 79, 59, 79])
GRAMMAR = "root ::= ([+-] [0-5] [0-9] [+-] [0-7] [0-9]){2}"
SYSTEM = (
    "Control a planar 2R arm with links 100,85 cm and radius 3.5 cm. "
    "Joint angles are shoulder and relative elbow, in degrees. "
    "Command two via poses at 1/3 and 2/3 of the motion by adding offsets to linear joint interpolation. "
    "Return four signed two-digit integers with no spaces: shoulder1 elbow1 shoulder2 elbow2. "
    "Keep both links clear of the disks. Positive elbow offsets fold the arm inward. "
    "Avoid excessive shoulder excursions."
)


def canonical(scene):
    """Rotate to the mean shoulder axis and reflect so the mean elbow is positive."""
    a, b = scene.routes[scene.direct]
    sign = 1 if b > 0 else -1
    c, s = math.cos(a), math.sin(a)
    start = (sign * (scene.start[0] - a), sign * scene.start[1])
    end = (sign * (scene.goal[0] - a), sign * scene.goal[1])
    disks = [(x * c + y * s, sign * (y * c - x * s), r) for x, y, r in scene.circles]
    return start, end, disks


def describe(scene):
    start, end, disks = canonical(scene)
    angles = [tuple(round(math.degrees(v)) for v in pair) for pair in (start, end)]
    circles = [tuple(round(v * 100) for v in disk) for disk in disks]
    return f"Start {angles[0]} goal {angles[1]}. Disks (x,y,r) cm: {circles}."


def encode(action):
    return "".join(f"{x:+03d}" for x in np.rint(action).astype(int))


class Commands:
    """Log every generated four-number action under the exact model request."""

    def __init__(self, path, endpoint=None):
        self.path, self.endpoint = Path(path), endpoint
        self.log = {}
        self.used = set()
        if endpoint:
            with urlopen(endpoint.rstrip("/") + "/health", timeout=30) as reply:
                if json.load(reply).get("weight_sha256") != WEIGHTS_SHA256:
                    raise ValueError("Unexpected GGUF file")
        if self.path.is_file():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                record = json.loads(line)
                key = self.key(record["request"])
                if key != record["id"] or key in self.log:
                    raise ValueError("Invalid request log")
                self.log[key] = record

    @staticmethod
    def key(request):
        return hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()

    def generate(self, scene, feedback=""):
        text = describe(scene) + feedback
        prompt = f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"
        request = {
            "prompt": prompt,
            "temperature": 0,
            "seed": 42,
            "grammar": GRAMMAR,
            "n_predict": 12,
        }
        key = self.key(request)
        if key not in self.log:
            if self.endpoint is None:
                raise KeyError(f"Missing archived request: {key}")
            req = Request(
                self.endpoint.rstrip("/") + "/completion",
                data=json.dumps(request).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urlopen(req, timeout=60) as reply:
                answer = json.load(reply)["content"]
            if not re.fullmatch(r"(?:[+-][0-5]\d[+-][0-7]\d){2}", answer):
                raise ValueError(f"Invalid response {answer!r}")
            self.log[key] = {"id": key, "request": request, "answer": answer}
            with self.path.open("a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(self.log[key]) + "\n")
        self.used.add(key)
        action = self.log[key]["answer"]
        if not re.fullmatch(r"(?:[+-][0-5]\d[+-][0-7]\d){2}", action):
            raise ValueError("Invalid recorded action")
        return np.array([int(action[i : i + 3]) for i in range(0, 12, 3)]), key
