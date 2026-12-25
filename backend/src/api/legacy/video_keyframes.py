"""Lightweight keyframe-strip contract shared by real and mock media APIs."""
from math import isfinite


def finite_number(value):
    try:
        number = float(value)
        return number if isfinite(number) else None
    except (TypeError, ValueError, OverflowError):
        return None


def build_video_keyframes(records, serialize):
    items = []
    seen = set()
    for record in records:
        timestamp = next((number for key in ("timestamp_sec", "timestamp", "time_sec", "pts_time")
                          if (number := finite_number(record.get(key))) is not None and number >= 0), None)
        fps = finite_number(record.get("fps"))
        frame_idx = finite_number(record.get("frame_idx"))
        if timestamp is None and fps and fps > 0 and frame_idx is not None and frame_idx >= 0:
            timestamp = frame_idx / fps
        if timestamp is None:
            continue
        source = serialize(record)
        identifier = record.get("keyframe_id")
        if identifier is None or str(identifier) in {"", "nan"}:
            identifier = record.get("keyframe_id_int", source.get("frame_id"))
        if identifier is None or str(identifier) in {"", "nan"} or str(identifier) in seen:
            continue
        seen.add(str(identifier))
        items.append({
            "keyframe_id": str(identifier),
            "frame_idx": int(frame_idx) if frame_idx is not None and frame_idx >= 0 else None,
            "timestamp": timestamp,
            "fps": fps if fps and fps > 0 else None,
            "image_url": source.get("image_url", ""),
            "image_rel_path": source.get("image_rel_path", ""),
            "synthetic_timing": bool(record.get("synthetic_timing", False)),
        })
    return sorted(items, key=lambda item: item["timestamp"])


def surrounding_records(clip_index, video_id, keyframe_id, radius, all_frames=False):
    import numpy as np
    import pandas as pd
    from fastapi import HTTPException

    metadata_df = clip_index.metadata
    radius_val = max(1, min(int(radius), 50))
    target_keyframe_id = int(keyframe_id)

    row_ids = clip_index._rows_by_video.get(str(video_id))
    if row_ids is None or len(row_ids) == 0:
        raise HTTPException(status_code=404, detail=f"Video not found: {video_id}")

    video_df = metadata_df.iloc[row_ids].copy()
    if video_df.empty:
        raise HTTPException(status_code=404, detail=f"Video not found: {video_id}")

    # Vectorized sorting key extraction (replaces slow .apply(lambda))
    sort_col = next((c for c in ["keyframe_id_int", "keyframe_id", "frame_idx"] if c in video_df.columns), None)
    if not sort_col:
        raise HTTPException(status_code=500, detail="Metadata missing keyframe identifier column")

    video_df["_keyframe_sort"] = pd.to_numeric(video_df[sort_col], errors="coerce").fillna(0).astype(np.int32)
    video_df = video_df.sort_values("_keyframe_sort", kind="stable").reset_index(drop=True)

    center_matches = video_df[video_df["_keyframe_sort"] == target_keyframe_id]
    if center_matches.empty:
        raise HTTPException(status_code=404, detail=f"Frame not found: {video_id}/{keyframe_id}")

    center_pos = int(center_matches.index[0])
    start_pos = max(0, center_pos - radius_val)
    end_pos = min(len(video_df), center_pos + radius_val + 1)

    surrounding_df = video_df if all_frames else video_df.iloc[start_pos:end_pos]
    records = surrounding_df.to_dict(orient="records")
    return radius_val, records
