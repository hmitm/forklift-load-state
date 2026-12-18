"""Reapply the five detector operating points before scoring overlap."""

import json
import math
import re
from collections import Counter

from .detectors import DETECTORS, records
from .study import TABLES, XYZ, check, keyed, read, write


def select(detections, threshold, width, height):
    """Choose a box by confidence, then clipped coordinates and original index."""
    check(width > 0 and height > 0 and 0 <= threshold <= 1, "Invalid selection parameters")
    eligible, rejected = [], []
    for d in detections:
        values = [d.get(k) for k in (*XYZ, "score")]
        if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in values):
            rejected.append(dict(index=d.get("index"), reason="nonfinite_or_missing"))
            continue
        if not 0 <= d["score"] <= 1:
            rejected.append(dict(index=d["index"], reason="score_out_of_range"))
            continue
        box = dict(d)
        for key, limit in zip(XYZ, (width, height, width, height), strict=True):
            box[key] = max(0., min(float(d[key]), limit))
        if box["x2"] <= box["x1"] or box["y2"] <= box["y1"]:
            rejected.append(dict(index=d["index"], reason="nonpositive_clipped_area"))
        elif box["score"] >= threshold:
            eligible.append(box)
    eligible.sort(key=lambda b: (-b["score"], *(b[k] for k in XYZ), b["index"]))
    return (eligible[0] if eligible else None), eligible, rejected


def iou(a, b):
    if a is None:
        return 0.
    width = max(0, min(a["x2"], b["x2"]) - max(a["x1"], b["x1"]))
    height = max(0, min(a["y2"], b["y2"]) - max(a["y1"], b["y1"]))
    area = sum((r["x2"] - r["x1"]) * (r["y2"] - r["y1"]) for r in (a, b))
    inter = width * height
    return inter / (area - inter) if area > inter else 0.


def screen(candidates, detections, output, members=None, verify=False):
    cases = keyed(read(candidates, ("image_id", "width", "height", "image_sha256", "gt_box")))
    check(cases, "No detector cases")
    check(all(re.fullmatch(r"[a-f0-9]{64}", r["image_sha256"]) for r in cases.values()),
          "Expected a lowercase SHA-256 for each candidate")
    counts, misses = Counter(), Counter()
    seen, hits = set(), {}
    for r in records(detections):
        model, image = r["candidate"], r["image_id"]
        check(image in cases and (model, image) not in seen, "Unknown or repeated detector case")
        case = cases[image]
        check(r["image_sha256"] == case["image_sha256"], "Detector image digest mismatch")
        seen.add((model, image))
        chosen, valid, _ = select(r["detections"], DETECTORS[model].cutoff,
                                  int(case["width"]), int(case["height"]))
        misses[model] += int(not valid)
        gt = json.loads(case["gt_box"])
        check(all(math.isfinite(gt[k]) for k in XYZ) and gt["x2"] > gt["x1"] and gt["y2"] > gt["y1"],
              "Invalid ground truth rectangle")
        if iou(chosen, gt) >= .50:
            counts[model] += 1
            if model == "glip_tiny":
                hits[image] = [chosen[k] for k in XYZ]
    check(len(seen) == len(cases) * len(DETECTORS), "Missing detector records")
    if members is not None:
        expected = keyed(read(members, ("image_id", "sha256", "box")))
        check(hits.keys() == expected.keys(), "GLIP-T membership mismatch")
        for image, box in hits.items():
            check(box == json.loads(expected[image]["box"]) and
                  expected[image]["sha256"] == cases[image]["image_sha256"],
                  "Selected GLIP-T box or image differs")
    table = []
    for name, point in DETECTORS.items():
        table.append(dict(stage="initial", detector=point.name, score_threshold=f"{point.cutoff:.2f}",
                          candidates=len(cases), selected_iou50=counts[name],
                          no_eligible_box=misses[name]))
    if verify:
        frozen = keyed(read(TABLES / "detector_screen.csv"), "detector")
        for r in table:
            check({k: str(v) for k, v in r.items()} == frozen[r["detector"]],
                  "Detector screen differs from frozen results")
    write(output / "screen.csv", table)
    if hits:
        write(output / "a_boxes.csv", [
            dict(image_id=i, box=json.dumps(hits[i]), sha256=cases[i]["image_sha256"])
            for i in sorted(hits)
        ])
    print(f"Scored {len(seen)} outputs. GLIP-T matched {len(hits)} of {len(cases)} cases.")
