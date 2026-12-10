from __future__ import annotations

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import os
from contextlib import nullcontext

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from .palette import palette_indices
from src.utils.config import resolve_data_path, resolve_metadata_paths

GRID_SIZE = 5


def frame_identity(row: dict) -> str:
    frame_id = row.get(
        "keyframe_id_int", row.get("keyframe_id", row.get("frame_idx", ""))
    )
    try:
        frame_id = str(int(float(frame_id)))
    except (TypeError, ValueError):
        frame_id = str(frame_id)
    return f"{row.get('video_id', '')}\0{frame_id}"


def extract_grid(image: Image.Image, grid_size: int = GRID_SIZE) -> np.ndarray:
    # BOX keeps regional colour proportions while a fixed divisible size
    # bounds CPU cost for large source images.
    sample_size = grid_size * 10
    sampled = (
        ImageOps.exif_transpose(image)
        .convert("RGB")
        .resize((sample_size, sample_size), Image.Resampling.BOX)
    )
    labels = palette_indices(np.asarray(sampled))
    cell_size = sample_size // grid_size
    return np.asarray(
        [
            np.bincount(
                labels[
                    row * cell_size : (row + 1) * cell_size,
                    col * cell_size : (col + 1) * cell_size,
                ].ravel(),
                minlength=11,
            ).argmax()
            for row in range(grid_size)
            for col in range(grid_size)
        ],
        dtype=np.uint8,
    )


def resolve_frame_path(
    row: dict, metadata_path: Path, keyframes_root: Path | None = None
) -> Path:
    raw = str(row.get("keyframe_path") or row.get("path") or "").strip()
    candidate = Path(raw)
    choices = []
    if keyframes_root:
        video_id = str(row.get("video_id") or "")
        dataset = str(row.get("dataset") or "")
        filename = (
            candidate.name
            or f"{int(row.get('keyframe_id_int', row.get('keyframe_id', 0))):06d}.jpg"
        )
        if dataset:
            choices.append(keyframes_root / dataset / video_id / filename)
        else:
            choices.append(keyframes_root / video_id / filename)
        for choice in choices:
            if choice.is_file():
                return choice.resolve()
        raise FileNotFoundError(str(choices[0]))
    if raw:
        choices.append(resolve_data_path(raw))
    for choice in choices:
        if choice.is_file():
            return choice.resolve()
    raise FileNotFoundError(raw or frame_identity(row))


def extract_metadata(
    metadata_path: str | Path,
    output_path: str | Path,
    keyframes_root: str | Path | None = None,
    workers: int | None = None,
    *,
    video_batch_size: int | None = None,
    prepare_batch=None,
) -> dict:
    metadata_path = resolve_data_path(metadata_path)
    output_path = resolve_data_path(output_path)
    root = resolve_data_path(keyframes_root) if keyframes_root else None
    metadata = pd.read_csv(
        metadata_path,
        dtype={"dataset": str, "video_id": str, "keyframe_id": str, "source_name": str},
    )
    metadata = resolve_metadata_paths(metadata)
    grids = np.empty((len(metadata), GRID_SIZE * GRID_SIZE), dtype=np.uint8)
    identities = []
    failures = []
    records = metadata.to_dict(orient="records")
    identities = [frame_identity(row) for row in records]

    def process(item):
        index, row = item
        try:
            with Image.open(resolve_frame_path(row, metadata_path, root)) as image:
                return index, extract_grid(image), None
        except Exception as exc:
            return index, np.full(GRID_SIZE * GRID_SIZE, 255, dtype=np.uint8), str(exc)

    worker_count = max(1, int(workers or min(8, os.cpu_count() or 1)))
    # Keep original metadata positions even when video rows are interleaved.
    videos = list(dict.fromkeys(str(row["video_id"]) for row in records))
    batch_size = max(1, int(video_batch_size or len(videos) or 1))
    by_video = {}
    for index, row in enumerate(records):
        by_video.setdefault(str(row["video_id"]), []).append((index, row))
    from tqdm.auto import tqdm

    with ThreadPoolExecutor(max_workers=worker_count) as pool, tqdm(
        total=len(records), desc="Color 5×5", unit="frame"
    ) as progress:
        for offset in range(0, len(videos), batch_size):
            batch = videos[offset : offset + batch_size]
            context = prepare_batch(batch) if prepare_batch else nullcontext()
            with context as batch_root:
                if batch_root is not None:
                    root = Path(batch_root)
                items = (item for video in batch for item in by_video[video])
                for index, grid, error in pool.map(process, items):
                    grids[index] = grid
                    if error:
                        failures.append(
                            {
                                "row": index,
                                "identity": identities[index],
                                "error": error,
                            }
                        )
                    progress.update()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp.npz")
    np.savez_compressed(
        temporary, colors=grids, identities=np.asarray(identities), grid_size=GRID_SIZE
    )
    temporary.replace(output_path)
    return {"frames": len(metadata), "failures": failures, "output": str(output_path)}
