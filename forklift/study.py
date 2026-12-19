"""Study constants and shared input checks. No model or numeric imports."""

import csv
import hashlib
import itertools
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables"
MODELS = ("efficientnet_v2_s", "resnet50", "densenet121", "regnet_y_8gf", "fastvit_sa24")
SEEDS = (1009, 2027, 4099, 12289, 16381)
ORIGINAL_SEEDS = (83, 509, 1009, 2027, 4099)
REGIONS = ("Raw", "DD", "Exp")
VIEWS = ("raw", "dd", "exp050")
MASKS = ("inside_box_only_exp050", "outside_box_only_exp050")
SIZES = (224, 448)
ALPHA = 0.50
EXPANSIONS = (*range(5, 91, 5), 125, 160)
DRAWS = 10_000
# Observations, loaded images, and distinct scene or event groups.
DEVELOPMENT = {"A_train": (584, 266, 486), "A_validation": (125, 56, 104)}
SETS = {"A_test": (125, 57, 115), "B416": (416, 248, 376)}
RUNS = tuple(itertools.product(MODELS, SEEDS, SIZES, REGIONS))
# REUSED is a subset of RUNS for provenance checks and adds no fits to the panel.
REUSED = frozenset(run for run in RUNS if run[2] == 224 or run[0] == "resnet50")
XYZ = ("x1", "y1", "x2", "y2")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(path, fields=()):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        names = reader.fieldnames or []
        check(names and len(names) == len(set(names)), f"Invalid headers in {path.name}")
        missing = set(fields).difference(names)
        check(not missing, f"Missing columns in {path.name} {sorted(missing)}")
        rows = list(reader)
    check(all(None not in r and None not in r.values() for r in rows), f"Ragged CSV {path.name}")
    return rows


def keyed(rows, field="image_id"):
    data = {row[field]: row for row in rows}
    check(len(data) == len(rows) and all(data), f"Empty or repeated {field}")
    return data


def write(path, rows):
    check(len(rows) > 0, f"No rows for {path.name}")
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1 << 20), b""):
            digest.update(part)
    return digest.hexdigest()


def fresh(path, *inputs):
    target = Path(path).resolve()
    for root in (ROOT, *inputs):
        check(not target.is_relative_to(Path(root).resolve()),
              "Choose a fresh output directory outside the repository and input directories.")
    target.mkdir(mode=0o700, parents=True, exist_ok=False)
    return target


def asset(root, relative, expected):
    """Resolve and verify an authorized asset within the supplied root."""
    base = Path(root).resolve(strict=True)
    path = Path(relative)
    check(relative and not path.is_absolute() and ".." not in path.parts, "Invalid relative path")
    source = (base / path).resolve(strict=True)
    check(source.is_relative_to(base) and source.is_file(), "Invalid input file")
    check(sha(source) == expected, "Input file digest mismatch")
    return source


def binary(label):
    labels = {"0": 0, "1": 1, "empty": 0, "loaded": 1}
    value = label.strip().lower()
    check(value in labels, "Expected a binary load label")
    return labels[value]


def validate_groups(rows, expected):
    """Confirm split totals and scene separation before seeing any pixels."""
    check({r["split"] for r in rows} == set(expected), "Unexpected split set")
    keyed(rows)
    used = set()
    for split, targets in expected.items():
        part = [r for r in rows if r["split"] == split]
        groups = {r["group"] for r in part}
        check(all(groups) and used.isdisjoint(groups), "Missing group or split leakage")
        used.update(groups)
        totals = len(part), sum(binary(r["label"]) for r in part), len(groups)
        check(totals == targets, f"Incorrect cohort totals for {split}")
