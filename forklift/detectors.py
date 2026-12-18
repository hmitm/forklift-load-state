"""Portable detector settings and conversion of caller-supplied predictions."""

import gzip
import json
import math
from dataclasses import dataclass

from .study import XYZ, check


@dataclass(frozen=True)
class OperatingPoint:
    name: str
    cutoff: float
    prompt: str = "forklift"
    nms_iou: float | None = None
    task: str | None = None
    max_detections: int | None = None


# NMS belongs to the externally supplied detector. These are post-inference cutoffs.
DETECTORS = {
    "glip_tiny": OperatingPoint("GLIP-T", .30, "forklift . ", max_detections=100),
    "grounding_dino_b": OperatingPoint("Grounding DINO-B", .25, "forklift ."),
    "omdet_turbo": OperatingPoint("OmDet-Turbo", .30, nms_iou=.3, task="Detect forklift."),
    "yoloe_11l": OperatingPoint("YOLOE-11L", .05, nms_iou=.7, max_detections=300),
    "yolo_world_v2_x": OperatingPoint("YOLO-World v2-X", .01, nms_iou=.7, max_detections=300),
}
RETENTION_FLOOR = .001


def detection_record(candidate, image_id, image_sha256, width, height, boxes, scores,
                     *, normalized_centers=False):
    """Convert postprocessed boxes without giving the detector access to annotations.

    Pass XYXY pixel boxes from a one-category detector, or normalized center,
    width and height tuples from a grounding model. Preserve original indices.
    """
    check(candidate in DETECTORS and width > 0 and height > 0, "Invalid detector or image size")
    detections = []
    for index, (box, value) in enumerate(zip(boxes, scores, strict=True)):
        a, b, c, d = map(float, box)
        score = float(value)
        check(all(map(math.isfinite, (a, b, c, d, score))) and 0 <= score <= 1,
              "Nonfinite detection or invalid confidence")
        if score < RETENTION_FLOOR:
            continue
        if normalized_centers:
            a, b, c, d = ((a - c / 2) * width, (b - d / 2) * height,
                          (a + c / 2) * width, (b + d / 2) * height)
        if candidate in ("glip_tiny", "omdet_turbo"):
            a, c = (min(width, max(0., x)) for x in (a, c))
            b, d = (min(height, max(0., y)) for y in (b, d))
        coords = dict(zip(XYZ, (a, b, c, d), strict=True))
        detections.append(dict(index=index, score=score, **coords))
    return dict(image_id=image_id, image_sha256=image_sha256, candidate=candidate,
                processed=True, error=None, detections=detections)


def records(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            check(row["candidate"] in DETECTORS, "Unknown detector")
            check(row["processed"] is True and not row["error"], "Unprocessed detector case")
            detections = row["detections"]
            check(isinstance(detections, list), "Expected a list of detections")
            indexes = [d["index"] for d in detections]
            check(all(type(i) is int and i >= 0 for i in indexes)
                  and len(set(indexes)) == len(indexes), "Invalid or repeated detection index")
            yield row
