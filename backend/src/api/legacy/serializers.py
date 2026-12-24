"""Serialize metadata rows (DataFrame records) thành response dict cho
frontend cũ — port nguyên `dict_to_result_FAST` + các hàm phụ trợ từ
`main.py` gốc, KHÔNG đổi shape output (frontend đang render trực tiếp field
`image_url`, `video_url`, `map_url`, `matched_sequence`, `temporal`, ...).

Khác biệt duy nhất so với bản gốc: `KEYFRAMES_ROOT` không còn là biến global
ở top-level module (vì giờ nhiều router dùng chung code này, và root path
chỉ có sau khi config được load trong lifespan) — được truyền vào tường minh
qua tham số `keyframes_root` thay vì đọc closure global.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from fastapi import HTTPException

from src.api.legacy.paths import resolve_backend_path
from src.utils.config import resolve_data_path


IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")
VIDEO_EXTENSIONS = (".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v")
if TYPE_CHECKING:
    from src.retrieval.index.faiss_index import FaissIndex


def safe_float(value: Any, default: float = 0.0) -> float:
    """Safely convert a value to float, handling NaNs and exceptions efficiently."""
    if value is None:
        return default
    if isinstance(value, float) and np.isnan(value):
        return default
    try:
        return float(value)
    except (ValueError, TypeError):
        return default


def safe_int(value: Any, default: int = 0) -> int:
    """Safely convert a value to int, handling NaNs and exceptions efficiently."""
    if value is None:
        return default
    if isinstance(value, float) and np.isnan(value):
        return default
    try:
        return int(float(value))
    except (ValueError, TypeError):
        return default


def json_safe(value: Any) -> Any:
    """Convert numpy/pandas types to native Python types for JSON serialization.

    Recurses into dict/list/tuple/set so nested structures (e.g. the raw
    metadata row echoed back under `"raw"` in `dict_to_result_FAST`) are
    fully sanitized too — a single un-sanitized `nan`/`inf` anywhere in the
    tree makes the whole response fail to serialize (`ValueError: Out of
    range float values are not JSON compliant: nan`).
    """
    if value is None:
        return None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        f = float(value)
        return None if (np.isnan(f) or np.isinf(f)) else f
    if isinstance(value, np.ndarray):
        return [json_safe(v) for v in value.tolist()]
    if isinstance(value, float) and (np.isnan(value) or np.isinf(value)):
        return None
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(v) for v in value]
    try:
        if pd.isna(value):
            return None
    except Exception:
        pass
    return value


def format_keyframe_id_from_dict(item: dict[str, Any]) -> str:
    """Extract and format the keyframe ID as a 6-digit zero-padded string."""
    value = item.get("keyframe_id")
    if value is not None:
        value_text = str(value)
        return value_text.zfill(6) if value_text.isdigit() else value_text

    if "keyframe_id_int" in item:
        return f"{safe_int(item.get('keyframe_id_int'), 0):06d}"
    if "frame_idx" in item:
        return f"{safe_int(item.get('frame_idx'), 0):06d}"
    return "000000"


def resolve_keyframe_path_from_dict(item: dict[str, Any], keyframes_root: Path, backend_dir: Path) -> str:
    """Resolve the absolute path for a keyframe image.

    Always prefer rebuilding the path from the *current* `keyframes_root`
    using dataset/video_id/frame_id. The `keyframe_path` column in
    metadata.csv can contain a stale absolute path baked in at index-build
    time (e.g. pointing at an old data location before a folder move), so
    it is only used as a last-resort fallback when dataset/video_id are
    missing.
    """
    dataset = str(item.get("dataset", "") or "")
    video_id = str(item.get("video_id", "") or "")
    frame_id_text = format_keyframe_id_from_dict(item)

    keyframe_path = str(item.get("keyframe_path", "") or "")
    metadata_path = Path(keyframe_path.replace("\\", "/")) if keyframe_path else None
    metadata_suffix = metadata_path.suffix.lower() if metadata_path else ""
    metadata_stem = metadata_path.stem if metadata_path else ""

    # Rebuild under the active dataset root first so stale absolute paths in
    # metadata cannot escape into another collection. Preserve the real image
    # format instead of assuming every keyframe is a JPEG.
    if video_id:
        video_dir = keyframes_root / dataset / video_id if dataset else keyframes_root / video_id
        names = [metadata_stem, str(item.get("source_name", "") or ""), frame_id_text]
        suffixes = [metadata_suffix, *IMAGE_EXTENSIONS]
        seen: set[tuple[str, str]] = set()
        for name in names:
            if not name:
                continue
            for suffix in suffixes:
                suffix = suffix.lower()
                if not suffix or (name, suffix) in seen:
                    continue
                seen.add((name, suffix))
                candidate = video_dir / f"{name}{suffix}"
                if candidate.exists():
                    return str(candidate).replace("\\", "/")

    if keyframe_path:
        keyframe_path = keyframe_path.replace("\\", "/")
        resolved = resolve_data_path(keyframe_path, backend_dir)
        if resolved.exists():
            return str(resolved).replace("\\", "/")
        # The media may live only on a separate host. Keep its source group
        # and video directory even when no local copy exists.
        filename = Path(keyframe_path).name
        if video_id:
            video_dir = keyframes_root / dataset / video_id if dataset else keyframes_root / video_id
            return str(video_dir / filename).replace("\\", "/")
        return str(keyframes_root / filename).replace("\\", "/")

    # Backward-compatible fallback for incomplete metadata. The path may not
    # exist yet, but callers still receive the historical JPEG convention.
    if video_id:
        video_dir = keyframes_root / dataset / video_id if dataset else keyframes_root / video_id
        return str(video_dir / f"{frame_id_text}.jpg").replace("\\", "/")

    return ""


def find_video_path_from_dict(item: dict[str, Any], videos_root: Path | None = None) -> str:
    """Resolve a video from metadata or the mounted videos directory."""
    video_path = str(item.get("video_path", "") or "")
    dataset = str(item.get("dataset", "") or "")
    video_id = str(item.get("video_id", "") or "")
    if videos_root is not None and video_id:
        root = Path(videos_root)
        if video_path:
            normalized = video_path.replace("\\", "/")
            relative = normalized.split("videos/", 1)[-1] if "videos/" in normalized else normalized
            candidate = root / relative
            if candidate.is_file():
                return str(candidate).replace("\\", "/")
        for folder in (root / dataset, root):
            for extension in VIDEO_EXTENSIONS:
                candidate = folder / f"{video_id}{extension}"
                if candidate.is_file():
                    return str(candidate).replace("\\", "/")
    if video_path:
        if videos_root is None:
            return video_path.replace("\\", "/")
        # Remote media need a stable relative path even when the backend has
        # no copy to inspect. Rebuild under the active collection root.
        filename = Path(video_path.replace("\\", "/")).name
        if Path(filename).suffix.lower() in VIDEO_EXTENSIONS:
            folder = Path(videos_root) / dataset if dataset else Path(videos_root)
            return str(folder / filename).replace("\\", "/")
    if not video_id:
        return ""
    # Older N-prefixed source videos use MOV when metadata lacks video_path.
    extension = ".mov" if video_id.upper().startswith("N") else ".mp4"
    if videos_root is not None:
        folder = Path(videos_root) / dataset if dataset else Path(videos_root)
        return str(folder / f"{video_id}{extension}").replace("\\", "/")
    if dataset:
        return f"data/processed/videos/{dataset}/{video_id}{extension}"
    return f"data/processed/videos/{video_id}{extension}"


def _relative_to_media_root(path: str, root: Path) -> str:
    if not path:
        return ""
    try:
        return Path(path).relative_to(root).as_posix()
    except ValueError:
        return ""


def _videos_root_for_collection(keyframes_root: Path, collection: str) -> Path:
    # New layout: data/keyframes/AIC and data/videos/AIC. Preserve the old
    # sibling layout for callers that still provide data/AIC/keyframes.
    if keyframes_root.name.casefold() == collection.casefold() and keyframes_root.parent.name.casefold() == "keyframes":
        return keyframes_root.parent.parent / "videos" / keyframes_root.name
    return keyframes_root.parent / "videos"


def serialize_matched_sequence(
    sequence: list[dict[str, Any]] | Any, keyframes_root: Path, backend_dir: Path, collection: str = ""
) -> list[dict[str, Any]]:
    """Serialize a list of matched temporal sequence frames.

    `sequence` comes straight from a DataFrame record (`get("matched_sequence", [])`),
    so it is NOT guaranteed to be a list: when rows from a `matched_sequence`-less
    source (semantic/ocr/asr) are merged with temporal rows via
    `pd.DataFrame.from_records()` (see `common/scoring.reciprocal_rank_fusion`),
    pandas fills the missing cells with `NaN` (a `float`) instead of leaving the
    key absent — so `.get(..., [])`'s default never kicks in. `bool(nan)` is
    `True`, so `if not sequence` alone does NOT catch this and `enumerate(nan)`
    used to raise `TypeError: 'float' object is not iterable`. Explicitly type-check
    first.
    """
    if not isinstance(sequence, (list, tuple)):
        return []
    if not sequence:
        return []

    rows: list[dict[str, Any]] = []
    for idx, item in enumerate(sequence):
        if not isinstance(item, dict):
            continue

        get = item.get  # Localize method lookup for C-speed access
        raw_k_path = resolve_keyframe_path_from_dict(item, keyframes_root, backend_dir)

        image_rel_path = _relative_to_media_root(raw_k_path, keyframes_root)
        if not image_rel_path:
            dataset = str(get("dataset", "") or "")
            video_id = str(get("video_id", "") or "")
            frame_id_text = format_keyframe_id_from_dict(item)
            image_rel_path = f"{dataset}/{video_id}/{frame_id_text}.jpg" if dataset else f"{video_id}/{frame_id_text}.jpg"

        frame_id_text = format_keyframe_id_from_dict(item)
        timestamp = safe_float(get("timestamp_sec", get("timestamp", 0.0)), 0.0)
        score = safe_float(get("score", get("candidate_score", 0.0)), 0.0)

        rows.append({
            "collection": collection,
            "video_id": str(json_safe(get("video_id", "")) or ""),
            "source_name": str(json_safe(get("source_name", "")) or ""),
            "keyframe_id": frame_id_text,
            "frame_id": safe_int(frame_id_text, 0),
            "frame_idx": safe_int(get("frame_idx", 0), 0),
            "timestamp_sec": timestamp,
            "playback_start": get('playback_start'),
            "fps": safe_float(get("fps", 0), 0.0),
            "keyframe_path": raw_k_path,
            "image_url": f"/static/{collection}/keyframes/{image_rel_path}" if collection and image_rel_path else (f"/static/keyframes/{image_rel_path}" if image_rel_path else ""),
            "image_rel_path": image_rel_path,
            "sub_query_idx": safe_int(get("sub_query_idx", idx), idx),
            "sub_query": str(json_safe(get("sub_query", "")) or ""),
            "score": score,
            "candidate_score": safe_float(get("candidate_score", score), score),
            "candidate_rank": safe_int(get("candidate_rank", 0), 0),
        })
    return rows


def dict_to_result_FAST(item: dict[str, Any], keyframes_root: Path, backend_dir: Path, collection: str = "", videos_root: Path | None = None) -> dict[str, Any]:
    """High-performance serialization of a metadata row to an API response dictionary."""
    get = item.get  # Localize method lookup for C-speed access

    dataset = str(get("dataset", "") or "")
    video_id = str(get("video_id", "unknown_video") or "unknown_video")
    frame_id_text = format_keyframe_id_from_dict(item)
    frame_id_number = safe_int(frame_id_text, 0)

    raw_k_path = resolve_keyframe_path_from_dict(item, keyframes_root, backend_dir)
    image_rel_path = _relative_to_media_root(raw_k_path, keyframes_root)
    if not image_rel_path:
        image_rel_path = f"{dataset}/{video_id}/{frame_id_text}.jpg" if dataset else f"{video_id}/{frame_id_text}.jpg"

    videos_root = Path(videos_root) if videos_root is not None else _videos_root_for_collection(keyframes_root, collection)
    raw_v_path = find_video_path_from_dict(item, videos_root)
    video_rel_path = _relative_to_media_root(raw_v_path, videos_root)
    if not video_rel_path:
        video_rel_path = f"{dataset}/{Path(raw_v_path).name}" if dataset else Path(raw_v_path).name

    timestamp = safe_float(get("timestamp_sec", get("timestamp", 0.0)), 0.0)
    if timestamp == 0.0 and "pts_time" in item:
        timestamp = safe_float(get("pts_time"), 0.0)

    retrieval_score = safe_float(
        get("retrieval_score", get("alignment_score", get("avg_score", get("score", 0.0)))), 0.0
    )
    avg_score = safe_float(get("avg_score", retrieval_score), retrieval_score)

    temporal_start = safe_float(get("temporal_start_time", timestamp), timestamp)
    temporal_end = safe_float(get("temporal_end_time", timestamp), timestamp)

    # OCR-only field: on-screen text strings that matched the query (absent/empty
    # for semantic/temporal results). Kept at top-level, like `caption`, so the
    # frontend can render OCR hits with the exact same result card component.
    matched_texts_raw = get("matched_texts")
    matched_texts = [str(t) for t in matched_texts_raw] if isinstance(matched_texts_raw, (list, tuple)) else []

    return {
        # `dataset` is the physical index/API dataset (v3c/lhe). The metadata
        # row's own `dataset` value is only the source group (e.g. L22) and is
        # preserved inside `raw` for path construction and diagnostics.
        "dataset": collection,
        "collection": collection,
        "id": f"{video_id}_{frame_id_text}",
        "video_id": video_id,
        "frame_id": frame_id_number,
        "frame_name": Path(image_rel_path).name,
        "path": f"{video_id}/{frame_id_text}",
        "keyframe_path": raw_k_path,
        "image_url": f"/static/{collection}/keyframes/{image_rel_path}" if collection else f"/static/keyframes/{image_rel_path}",
        "image_rel_path": image_rel_path,
        "video_url": f"/static/{collection}/videos/{video_rel_path}" if collection else f"/static/videos/{video_rel_path}",
        "video_rel_path": video_rel_path,
        "map_url": (f"/static/{collection}/map-keyframes/{dataset}/{video_id}.csv" if dataset else f"/static/{collection}/map-keyframes/{video_id}.csv") if collection else (f"/static/map-keyframes/{dataset}/{video_id}.csv" if dataset else f"/static/map-keyframes/{video_id}.csv"),
        "map_rel_path": f"{dataset}/{video_id}.csv" if dataset else f"{video_id}.csv",
        "timestamp": timestamp,
        "playback_start": get('playback_start'),
        "similarity": retrieval_score,
        "caption": str(get("caption", "") or ""),
        "rank": safe_int(get("display_rank", get("rank", 0)), 0),
        "model_key": str(get("model_key", "") or ""),
        "search_mode": str(get("search_mode", "") or ""),
        "source_models": json_safe(get("source_models", [])),
        "matched_sequence": serialize_matched_sequence(get("matched_sequence", []), keyframes_root, backend_dir, collection),
        "matched_texts": matched_texts,
        "ocr_score": safe_float(get("ocr_score"), 0.0) if get("ocr_score") is not None else None,
        "asr_score": safe_float(get("asr_score"), 0.0) if get("asr_score") is not None else None,
        "temporal": {
            "video_score": safe_float(get("video_score", 0), 0.0),
            "start_time": temporal_start,
            "end_time": temporal_end,
            "duration_sec": safe_float(get("temporal_duration_sec", max(0.0, temporal_end - temporal_start)), max(0.0, temporal_end - temporal_start)),
            "avg_score": avg_score,
        },
        "raw": json_safe(item),
    }


def find_metadata_row(clip_index: FaissIndex, video_id: str, keyframe_id: int) -> pd.Series:
    """Fetch a specific metadata row using the pre-computed hash map."""
    row_idx = clip_index._row_by_video_frame.get((str(video_id), int(keyframe_id)))
    if row_idx is None:
        raise HTTPException(status_code=404, detail=f"Frame not found: {video_id}/{keyframe_id}")
    return clip_index.metadata.iloc[int(row_idx)]
