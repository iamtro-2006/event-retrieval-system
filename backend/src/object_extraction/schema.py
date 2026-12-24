"""One object document per keyframe; counts are always derived from instances."""

from collections import Counter
import math
import re

# Old bundles remain readable; new extraction uses only Detic.
SUPPORTED_OBJECT_ENGINES = frozenset(
    {"detic-swinb-lvis-coco-in21k", "ultralytics-yoloe26x"}
)

COLORS = frozenset(
    "black white red green yellow blue brown orange pink purple gray unknown".split()
)


def summarize(objects, processed_labels):
    counts = []
    for label in sorted(set(processed_labels)):
        instances = [o for o in objects if o["label"] == label]
        counts.append(
            {
                "label": label,
                "total": len(instances),
                "colors": dict(Counter(o["primary_color"] for o in instances)),
            }
        )
    return counts


def validate(document):
    dataset, video, frame = (
        document["dataset"],
        document["video_id"],
        document["keyframe_id"],
    )
    if (
        dataset not in ("V3C", "LHE")
        or not isinstance(video, str)
        or not re.fullmatch(r"\d{5}" if dataset == "V3C" else r"LHE\d{2}", video)
    ):
        raise ValueError("Invalid dataset/video identity")
    if any(type(v) is not int or v < 0 for v in (frame, document["frame_idx"])):
        raise ValueError("Invalid frame identity")
    if not math.isfinite(document["timestamp_sec"]) or document["timestamp_sec"] < 0:
        raise ValueError("Invalid frame timestamp")
    if any(
        type(document["image_size"][k]) is not int or document["image_size"][k] <= 0
        for k in ("width", "height")
    ):
        raise ValueError("Invalid image size")
    objects = document["objects"]
    if len({o["id"] for o in objects}) != len(objects):
        raise ValueError("Duplicate instance IDs")
    for obj in objects:
        if type(obj["id"]) is not int or obj["id"] < 0:
            raise ValueError("Invalid instance ID")
        if "mask_index" in obj and "mask" not in obj:
            if type(obj["mask_index"]) is not int or obj["mask_index"] < 0:
                raise ValueError("Invalid packed mask index")
        elif obj["mask"] != f"masks/{dataset}/{video}/{frame:06d}/{obj['id']}.png":
            raise ValueError("Mask must reference its own keyframe/instance")
        if not isinstance(obj["label"], str) or not re.fullmatch(
            r"[a-z][a-z0-9 _-]*", obj["label"]
        ):
            raise ValueError("Invalid object label")
        if obj["primary_color"] not in COLORS:
            raise ValueError("Invalid primary color")
        colors = obj["colors"]
        if len({c["name"] for c in colors}) != len(colors) or any(
            c["name"] not in COLORS
            or not math.isfinite(c["ratio"])
            or not 0 < c["ratio"] <= 1
            for c in colors
        ):
            raise ValueError("Invalid color distribution")
        if colors:
            if (
                not math.isclose(sum(c["ratio"] for c in colors), 1.0, abs_tol=0.001)
                or obj["primary_color"] != max(colors, key=lambda c: c["ratio"])["name"]
            ):
                raise ValueError("Primary color/distribution mismatch")
        elif obj["primary_color"] != "unknown":
            raise ValueError("Unmeasured colors must be unknown")
        if not math.isfinite(obj["score"]) or not 0 <= obj["score"] <= 1:
            raise ValueError("Invalid detection score")
        x1, y1, x2, y2 = obj["bbox"]
        if not all(math.isfinite(v) for v in obj["bbox"]) or x2 <= x1 or y2 <= y1:
            raise ValueError("Invalid bounding box")
    labels = [c["label"] for c in document["counts"]]
    processed = document.get("processed_labels", labels)
    if any(
        not isinstance(label, str) or not re.fullmatch(r"[a-z][a-z0-9 _-]*", label)
        for label in processed
    ):
        raise ValueError("Invalid processed label")
    if len(processed) != len(set(processed)) or set(labels) - set(processed):
        raise ValueError("Counts contain an unprocessed label")
    if any(
        not isinstance(label, str) or not re.fullmatch(r"[a-z][a-z0-9 _-]*", label)
        for label in labels
    ):
        raise ValueError("Invalid processed label")
    if any(
        type(c["total"]) is not int
        or c["total"] < 0
        or any(
            name not in COLORS or type(value) is not int or value < 0
            for name, value in c["colors"].items()
        )
        for c in document["counts"]
    ):
        raise ValueError("Counts must be nonnegative integers")
    if len(labels) != len(set(labels)) or set(o["label"] for o in objects) - set(
        labels
    ):
        raise ValueError("Invalid count labels")
    expected = summarize(objects, processed)
    if "processed_labels" in document:
        expected = [c for c in expected if c["total"] > 0]
    if expected != sorted(document["counts"], key=lambda c: c["label"]):
        raise ValueError("Counts must agree with object instances")
    return document


def compact(document):
    validate(document)
    result = dict(document)
    result["processed_labels"] = sorted(
        document.get("processed_labels", [c["label"] for c in document["counts"]])
    )
    result["counts"] = [c for c in document["counts"] if c["total"] > 0]
    return validate(result)
