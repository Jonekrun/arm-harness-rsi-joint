"""Replay successful joint commands and sample eight video frames per obstacle count."""

import argparse
import csv
import json
from io import BytesIO
from math import cos, dist, isclose, pi, sin
from pathlib import Path
from struct import pack, unpack_from

from actions import build_scene
from geometry import LINK_RADIUS, points
from PIL import Image, ImageDraw, ImageFont
from verify_motion import HZ, SUBDIVISIONS, check, dense_minimum, trajectory
from verify_motion import TICKS as STEPS

HERE = Path(__file__).resolve().parent
PANEL_W, PANEL_H = 312, 268
VIDEO_SCALE = 2
FPS = HZ
TICKS = (0, 15, 30, 45, 60, 75, 90, 120)
DEFAULT_SEEDS = (11141, 11126, 11044, 11062)
FONT = Path("C:/Windows/Fonts/msyh.ttc")
FONT_BOLD = Path("C:/Windows/Fonts/msyhbd.ttc")

CANVAS = "#ffffff"
PANEL = "#f8fafb"
INK = "#000000"
EDGE = "#ced7de"
LINK = "#08776D"
TRACE = "#326797"
OBSTACLE = "#F8C993"
OBSTACLE_EDGE = "#C16033"


def layouts(data, seeds):
    """Verify the draft, initial and final rule sets on each recorded test example."""
    if len(seeds) != 4 or len(set(seeds)) != 4:
        raise ValueError(
            "Use four distinct seeds in order of increasing obstacle count."
        )
    wanted = set(enumerate(seeds, 1))
    rows = {}
    with (data / "trials.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            pair = int(row["count"]), int(row["seed"])
            if (
                row["split"] == "test"
                and pair in wanted
                and row["version"] in ("0", "6")
            ):
                key = (*pair, int(row["version"]))
                if key in rows:
                    raise ValueError(f"Duplicate test trial for {key}")
                rows[key] = row

    examples = []
    for count, seed in enumerate(seeds, 1):
        initial, final = rows[count, seed, 0], rows[count, seed, 6]
        scene = build_scene(seed, count)
        draft = check(scene, initial["draft"])
        before = check(scene, initial["action"])
        after = check(scene, final["action"])
        if (
            initial["draft"] != final["draft"]
            or initial["request_id"] != final["request_id"]
        ):
            raise ValueError("The two versions must start with the same Qwen draft.")
        if int(initial["draft_success"]) != draft.success or draft.success:
            raise ValueError("The example must have an unsuccessful raw draft.")
        for row, replay in ((initial, before), (final, after)):
            if (
                int(row["success"]) != replay.success
                or int(row["worst_tick"]) != replay.worst_tick
                or not isclose(float(row["gap_mm"]), replay.gap_mm, abs_tol=0.001)
            ):
                raise ValueError(
                    f"Recorded and replayed joint trials differ for {seed}."
                )
        path = trajectory(scene, final["action"])
        dense_gap, dense_tick = dense_minimum(scene, path)
        if (
            before.success
            or not after.success
            or dense_gap <= 0
            or len(path) != STEPS + 1
        ):
            raise ValueError(
                f"Expected a verified failure-to-success transition for {seed}."
            )
        info = {
            "seed": seed,
            "count": count,
            "request_id": final["request_id"],
            "start_tip": points(scene.start)[1],
            "goal_tip": points(scene.goal)[1],
            "circles": scene.circles,
            "draft_deg": list(map(int, final["draft"].split())),
            "draft_success": draft.success,
            "draft_gap_mm": draft.gap_mm,
            "version0_deg": list(map(int, initial["action"].split())),
            "version0_success": before.success,
            "version0_gap_mm": before.gap_mm,
            "version6_deg": list(map(int, final["action"].split())),
            "version6_success": after.success,
            "slot": int(final["slot"]),
            "clearance_mm": after.gap_mm,
            "worst_tick": after.worst_tick,
            "interpolated_gap_mm": dense_gap,
            "interpolated_tick": dense_tick,
            "error_mm": 1000 * dist(points(path[-1])[1], points(scene.goal)[1]),
        }
        examples.append((info, scene, path))
    return examples


def viewport(scene, path, w, h):
    """Fit the entire trajectory and all obstacles in all frames of one row."""
    coords = [(0, 0), points(scene.goal)[1]]
    coords.extend(v for q in path for v in points(q))
    for x, y, r in scene.circles:
        coords += [(x - r, y - r), (x + r, y + r)]
    xs, ys = zip(*coords)
    x_min, x_max, y_min, y_max = min(xs), max(xs), min(ys), max(ys)
    padding = 30
    scale = min(
        (w - 2 * padding) / (x_max - x_min), (h - 2 * padding) / (y_max - y_min)
    )
    cx, cy = (x_min + x_max) / 2, (y_min + y_max) / 2

    def transform(p):
        return (w / 2 + scale * (p[0] - cx), h / 2 - scale * (p[1] - cy))

    return transform, scale


def disk(draw, center, r, fill, outline=None, width=1):
    x, y = center
    draw.ellipse((x - r, y - r, x + r, y + r), fill=fill, outline=outline, width=width)


def star(draw, center, radius, fill, outline=None):
    x, y = center
    pts = []
    for k in range(10):
        theta = k * pi / 5 - pi / 2
        r = radius if k % 2 == 0 else radius * 0.45
        pts.append((x + r * cos(theta), y + r * sin(theta)))
    draw.polygon(pts, fill=fill, outline=outline)


def render_pose(scene, path, tick, camera):
    w, h = PANEL_W * VIDEO_SCALE, PANEL_H * VIDEO_SCALE
    transform, scale = camera
    image = Image.new("RGB", (w, h), PANEL)
    draw = ImageDraw.Draw(image)
    for x, y, r in scene.circles:
        disk(
            draw, transform((x, y)), r * scale, OBSTACLE, OBSTACLE_EDGE, VIDEO_SCALE * 2
        )
    base = transform((0, 0))
    start = transform(points(scene.start)[1])
    target = transform(points(scene.goal)[1])
    elbow, tip = map(transform, points(path[tick]))
    trace = [transform(points(q)[1]) for q in path[: tick + 1]]
    if len(trace) >= 2:
        draw.line(trace, fill=TRACE, width=4 * VIDEO_SCALE, joint="curve")
    radius = max(4, round(LINK_RADIUS * scale))
    draw.line((base, elbow, tip), fill=LINK, width=radius * 2, joint="curve")
    for joint in (elbow, tip):
        disk(draw, joint, radius, LINK)
    disk(draw, base, radius * 1.26, LINK)
    disk(draw, elbow, radius / 2.6, CANVAS)
    disk(draw, tip, radius / 2.6, CANVAS)
    marker_size = 12 * VIDEO_SCALE
    disk(draw, start, marker_size + 2, None, CANVAS, VIDEO_SCALE * 3)
    disk(draw, start, marker_size, None, TRACE, VIDEO_SCALE * 3)
    star(draw, target, marker_size, INK, CANVAS)
    return image


def riff_chunk(code, payload):
    return code + pack("<I", len(payload)) + payload + b"\x00" * (len(payload) % 2)


def write_video(path, frames):
    """Encode 30-fps Motion JPEG in an indexed AVI container."""
    w, h = frames[0].size
    images = []
    for frame in frames:
        buffer = BytesIO()
        frame.save(buffer, format="JPEG", quality=97, subsampling=0)
        images.append(buffer.getvalue())
    largest = max(map(len, images))
    count = len(images)
    main = pack(
        "<14I",
        round(1_000_000 / FPS),
        FPS * largest,
        0,
        16,
        count,
        0,
        1,
        largest,
        w,
        h,
        0,
        0,
        0,
        0,
    )
    stream = pack(
        "<4s4sIHH8I4h",
        b"vids",
        b"MJPG",
        0,
        0,
        0,
        0,
        1,
        FPS,
        0,
        count,
        largest,
        0xFFFFFFFF,
        0,
        0,
        0,
        w,
        h,
    )
    fmt = pack("<IiiHH4sIiiII", 40, w, h, 1, 24, b"MJPG", 3 * w * h, 0, 0, 0, 0)
    stream_list = riff_chunk(
        b"LIST", b"strl" + riff_chunk(b"strh", stream) + riff_chunk(b"strf", fmt)
    )
    header = riff_chunk(b"LIST", b"hdrl" + riff_chunk(b"avih", main) + stream_list)
    offset = 4
    index, chunks = [], []
    for jpeg in images:
        encoded = riff_chunk(b"00dc", jpeg)
        index.append(pack("<4sIII", b"00dc", 16, offset, len(jpeg)))
        chunks.append(encoded)
        offset += len(encoded)
    payload = (
        b"AVI "
        + header
        + riff_chunk(b"LIST", b"movi" + b"".join(chunks))
        + riff_chunk(b"idx1", b"".join(index))
    )
    path.write_bytes(riff_chunk(b"RIFF", payload))


def from_video(path, wanted):
    """Decode the listed frame numbers directly from the indexed video."""
    payload = path.read_bytes()
    assert payload[:4] == b"RIFF" and payload[8:12] == b"AVI "

    def chunks(start, stop):
        while start + 8 <= stop:
            code, size = unpack_from("<4sI", payload, start)
            first = start + 8
            yield start, code, first, first + size
            start = first + size + size % 2

    movie = next(
        first
        for _, code, first, _ in chunks(12, len(payload))
        if code == b"LIST" and payload[first : first + 4] == b"movi"
    )
    index = next(
        first for _, code, first, _ in chunks(12, len(payload)) if code == b"idx1"
    )
    results = []
    for tick in wanted:
        code, _flags, offset, size = unpack_from("<4sIII", payload, index + tick * 16)
        head = movie + offset
        assert code == b"00dc" and unpack_from("<4sI", payload, head) == (code, size)
        with Image.open(BytesIO(payload[head + 8 : head + 8 + size])) as frame:
            results.append(
                frame.convert("RGB").resize(
                    (PANEL_W, PANEL_H), Image.Resampling.LANCZOS
                )
            )
    return results


def font(size, bold=False):
    return ImageFont.truetype(str(FONT_BOLD if bold else FONT), size)


def contact_sheet(examples, output):
    side, header, gutter, ygap, bottom = 194, 76, 10, 12, 86
    w = side + 8 * PANEL_W + 7 * gutter + 8
    h = header + 4 * PANEL_H + 3 * ygap + bottom
    figure = Image.new("RGB", (w, h), CANVAS)
    draw = ImageDraw.Draw(figure)
    axis_font = font(43)
    row_font = font(45, bold=True)
    sub_font = font(33)
    video_dir = output / "motion-videos"
    video_dir.mkdir(exist_ok=True, parents=True)

    draw.text((side / 2, header / 2), "障碍数", fill=INK, font=axis_font, anchor="mm")
    for col, tick in enumerate(TICKS):
        x = side + col * (PANEL_W + gutter)
        draw.text(
            (x + PANEL_W / 2, header / 2),
            f"{tick / FPS:.1f} s",
            fill=INK,
            font=axis_font,
            anchor="mm",
        )
    metadata = []
    for row_no, (row, scene, path) in enumerate(examples):
        seed, count = row["seed"], row["count"]
        y = header + row_no * (PANEL_H + ygap)
        center_y = y + PANEL_H / 2
        draw.text(
            (side / 2, center_y - 26),
            f"{count} 个",
            fill=INK,
            font=row_font,
            anchor="mm",
        )
        draw.text(
            (side / 2, center_y + 29),
            f"种子 {seed}",
            fill=INK,
            font=sub_font,
            anchor="mm",
        )
        camera = viewport(scene, path, PANEL_W * VIDEO_SCALE, PANEL_H * VIDEO_SCALE)
        video_file = video_dir / f"seed-{seed}.avi"
        write_video(
            video_file,
            [render_pose(scene, path, tick, camera) for tick in range(len(path))],
        )
        for col, frame in enumerate(from_video(video_file, TICKS)):
            x = side + col * (PANEL_W + gutter)
            figure.paste(frame, (x, y))
            draw.rectangle(
                (x, y, x + PANEL_W - 1, y + PANEL_H - 1), outline=EDGE, width=2
            )
        metadata.append(row)

    legend_font = font(44)
    legend = [
        ("机械臂", LINK, "thick"),
        ("障碍物", OBSTACLE, "circle"),
        ("末端起点", TRACE, "open"),
        ("末端终点", INK, "star"),
        ("末端已走轨迹", TRACE, "line"),
    ]
    width = sum(
        draw.textlength(label, font=legend_font) + 80 for label, _, _ in legend
    ) + 105 * (len(legend) - 1)
    x = (w - width) / 2
    cy = h - bottom / 2 + 4
    for label, color, style in legend:
        if style == "circle":
            disk(draw, (x + 25, cy), 20, color, OBSTACLE_EDGE, 3)
        elif style == "open":
            disk(draw, (x + 25, cy), 20, None, TRACE, 5)
        elif style == "star":
            star(draw, (x + 25, cy), 24, color)
        else:
            draw.line(
                (x, cy, x + 50, cy), fill=color, width=12 if style == "thick" else 5
            )
        draw.text((x + 64, cy), label, fill=INK, font=legend_font, anchor="lm")
        x += draw.textlength(label, font=legend_font) + 185
    figure.save(output / "fig5.png", dpi=(450, 450), optimize=True)
    figure.thumbnail((1400, 800), Image.Resampling.LANCZOS)
    figure.save(output / "viz5.png")
    (output / "motion-examples.json").write_text(
        json.dumps(
            {
                "split": "test",
                "version": 6,
                "fps": FPS,
                "frames": TICKS,
                "subdivisions": SUBDIVISIONS,
                "examples": metadata,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    for item in metadata:
        print(
            item["seed"],
            item["version6_deg"],
            item["clearance_mm"],
            item["interpolated_gap_mm"],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "results")
    parser.add_argument("--out", type=Path, default=Path("runs/joint/grid"))
    parser.add_argument("--font", type=Path, help="Simplified Chinese font file")
    parser.add_argument("--bold-font", type=Path, help="Optional bold font file")
    parser.add_argument(
        "--seeds",
        type=int,
        nargs=4,
        metavar="SEED",
        default=DEFAULT_SEEDS,
        help="Use one seed for each obstacle count",
    )
    args = parser.parse_args()
    if args.font:
        FONT = args.font
        FONT_BOLD = args.bold_font or args.font
    contact_sheet(layouts(args.data, args.seeds), args.out)
