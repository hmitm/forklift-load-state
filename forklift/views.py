"""Construct Raw, DD, expanded and complementary masked images from RGB pixels."""

import json
import math

from PIL import Image

from .study import ALPHA, MASKS, VIEWS, asset, check, keyed, read, sha, validate_groups, write

FILL = (124, 116, 104)


def bounds(box, view, w, h):
    """Return a clipped, nonempty half-open rectangle using ties-to-even rounding."""
    check(view in VIEWS + MASKS and w > 0 and h > 0, "Invalid view or image dimensions")
    x, y, r, b = box
    check(all(math.isfinite(t) for t in box) and x < r and y < b, "Invalid selected box")
    if view == "raw":
        return [0, 0, w, h]
    a = 0.0 if view == "dd" else ALPHA
    x, y, r, b = map(round, (x - a * (r - x), y - a * (b - y),
                             r + a * (r - x), b + a * (b - y)))
    x, y = max(0, min(x, w - 1)), max(0, min(y, h - 1))
    return [x, y, max(x + 1, min(w, r)), max(y + 1, min(h, b))]


def construct(image, box, view):
    check(image.mode == "RGB", "Expected an RGB image")
    left, top, right, bottom = bounds(box, view, *image.size)
    canvas = image.crop((left, top, right, bottom))
    if view not in MASKS:
        return canvas
    w, h = canvas.size
    x, y, r, b = box
    # On the expanded canvas include every pixel covered by the floating box.
    rect = (max(0, min(w - 1, math.floor(x - left))),
            max(0, min(h - 1, math.floor(y - top))),
            max(1, min(w, math.ceil(r - left))),
            max(1, min(h, math.ceil(b - top))))
    if view == "inside_box_only_exp050":
        result = Image.new("RGB", canvas.size, FILL)
        result.paste(canvas.crop(rect), rect[:2])
        return result
    canvas.paste(FILL, rect)
    return canvas


def image_records(cases, root, *, expected=None):
    fields = ["image_id", "box", "relative_file", "sha256"]
    if expected is not None:
        fields.extend(("label", "group", "split"))
    rows = read(cases, fields)
    check(rows, "No image records")
    if expected is None:
        keyed(rows)
    else:
        validate_groups(rows, expected)
        keyed(rows, "sha256")
    for row in rows:
        row["source"] = asset(root, row["relative_file"], row["sha256"])
        box = json.loads(row["box"])
        check(isinstance(box, list) and len(box) == 4, "Expected an array of four coordinates")
        row["box"] = box
    return rows


def export_views(cases, images, view, output):
    rows = image_records(cases, images)
    results = []
    for number, row in enumerate(rows):
        with Image.open(row["source"]) as image:
            rectangle = bounds(row["box"], view, *image.size)
            canvas = construct(image.convert("RGB"), row["box"], view)
        path = output / f"{number:06d}.png"
        with path.open("xb") as f:
            canvas.save(f, format="PNG", compress_level=6, optimize=False)
        results.append(dict(image_id=row["image_id"], view=view, bounds=json.dumps(rectangle),
                            file=path.name, sha256=sha(path)))
    write(output / "views.csv", results)
    print(f"Constructed {len(rows)} {view} views.")
