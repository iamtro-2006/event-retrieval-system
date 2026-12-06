"""Check that offline consumers join the same keyframe IDs across artifacts."""

import csv
import math
from pathlib import Path


def validate_keyframe_artifacts(data, dataset, video, require_vectors=False):
    root = Path(data)
    mapping = root / "map_data/map_keyframe" / dataset / f"{video}.csv"
    with mapping.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    keys = [int(row["keyframe_id"]) for row in rows]
    if not keys or len(keys) != len(set(keys)) or min(keys) < 0:
        raise ValueError(f"{video}: empty/duplicate/invalid keyframe IDs in map")
    if any(row.get("video_id", video) != video for row in rows):
        raise ValueError(f"{video}: map belongs to a different video")
    expected = {f"{key:06d}" for key in keys}
    images = root / "keyframes" / dataset / video
    if {p.name for p in images.glob("*.jpg")} != {f"{key}.jpg" for key in expected}:
        raise ValueError(f"{video}: JPG files do not match map_keyframe")
    if any(not (images / f"{key}.jpg").stat().st_size for key in expected):
        raise ValueError(f"{video}: empty keyframe image")
    if require_vectors:
        vectors = (
            root
            / "embeddings/embeddings_qwen3_vl_embedding_2b_vllm/keyframe"
            / dataset
            / video
        )
        if {p.name for p in vectors.glob("*.npy")} != {
            f"{key}.npy" for key in expected
        }:
            raise ValueError(f"{video}: keyframe NPY files do not match JPG/map IDs")
    return len(keys)


def validate_frame_reference(document, row):
    """Reject stale objects when the same keyframe ordinal maps to another frame."""
    timestamp = float(document["timestamp_sec"])
    expected = float(row["timestamp_sec"])
    if (
        int(document["frame_idx"]) != int(row["frame_idx"])
        or not math.isfinite(timestamp)
        or not math.isfinite(expected)
        or abs(timestamp - expected) > 0.001
    ):
        raise ValueError(
            "Object source frame/timestamp differs from map_keyframe; regenerate objects"
        )
