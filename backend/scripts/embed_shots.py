"""One original scene -> eight ordered frames -> one normalized shot vector."""

import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import csv
import hashlib
import json
import logging
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np
from scripts import progress as progress_output
from scripts.progress import bar as tqdm, LogHandler
from src.embedding_extraction.models.backends.qwen_vllm import QwenVllmEncoder
from src.retrieval.segment_data import (
    FIELDS,
    build_maps,
    keyframe_map_folder,
    SHOT_PROFILE,
)

log = logging.getLogger("shots")
TIMELINE_TOLERANCE_SECONDS = 0.5


class TimelineMismatch(ValueError):
    def __init__(self, video_fps, map_fps, max_diff):
        self.details = (video_fps, map_fps, max_diff)
        super().__init__(
            f"Source video timeline differs from map_keyframe by {max_diff:.6f}s "
            f"(maximum allowed difference: {TIMELINE_TOLERANCE_SECONDS:.3f}s)"
        )


def validate_timeline(pts, map_path):
    values = np.asarray(pts, dtype=float)
    if not len(values) or not np.isfinite(values).all() or np.any(np.diff(values) <= 0):
        raise ValueError("Video must have a finite, strictly increasing frame timeline")
    tolerance = TIMELINE_TOLERANCE_SECONDS
    with Path(map_path).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("Keyframe map is empty")
    max_diff = 0.0
    for row in rows:
        frame, timestamp = int(row["frame_idx"]), float(row["timestamp_sec"])
        if not np.isfinite(timestamp) or not 0 <= frame < len(values):
            raise ValueError(f"Invalid frame_idx={frame}, timestamp={timestamp}, decoded_frames={len(values)} in {map_path}")
        max_diff = max(max_diff, abs(values[frame] - timestamp))
    if max_diff > tolerance:
        fps = (len(values) - 1) / (values[-1] - values[0]) if len(values) > 1 else ""
        raise TimelineMismatch(fps, rows[0].get("fps", ""), max_diff)


def shot_records(pts, scenes):
    """Preserve source scene ordinals and inclusive frame boundaries exactly."""
    records = []
    previous = -1
    for first, last in scenes:
        first, last = int(first), int(last)
        if not 0 <= first <= last < len(pts) or first <= previous:
            raise ValueError("Invalid, overlapping or unordered source scenes")
        previous = last
        end = (
            pts[last + 1]
            if last + 1 < len(pts)
            else pts[last] + (pts[last] - pts[last - 1] if last else 1 / 30)
        )
        # Short shots repeat existing frames to supply eight inputs; never cross a boundary.
        indices = np.linspace(first, last, 8).round().astype(int).tolist()
        records.append({"start": pts[first], "end": end, "indices": indices})
    if not records:
        raise ValueError("No source shots")
    return records


def valid_vector(path):
    value = np.load(path, allow_pickle=False)
    if (
        value.shape != (1024,)
        or not np.isfinite(value).all()
        or not np.isclose(np.linalg.norm(value), 1.0, atol=0.001)
    ):
        raise ValueError(f"Invalid existing vector: {path}")


def decode_selected(video, indices, folder):
    """Extract selected frames in one pass, without repeated per-shot seeks."""
    indices = sorted(set(indices))
    expression = (
        "select='"
        + "+".join(f"eq(n,{i})" for i in indices)
        + "',scale=448:448:force_original_aspect_ratio=decrease:force_divisible_by=2"
    )
    errors = folder / "ffmpeg.log"
    with (
        errors.open("w") as stderr,
        tqdm(
            total=len(indices),
            desc="Decode frames",
            unit="frame",
            leave=False,
            position=1,
        ) as bar,
    ):
        command = [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-threads",
            "2",
            "-filter_threads",
            "1",
            "-i",
            str(video),
            "-vf",
            expression,
            "-fps_mode",
            "passthrough",
            "-start_number",
            "0",
            "-progress",
            "pipe:1",
            str(folder / "%08d.jpg"),
        ]
        process = subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=stderr, text=True
        )
        try:
            for line in process.stdout:
                if line.startswith("frame="):
                    bar.update(
                        max(0, min(len(indices), int(line.split("=")[1])) - bar.n)
                    )
            if process.wait():
                raise RuntimeError(errors.read_text()[-4000:])
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            process.stdout.close()
    paths = [folder / f"{i:08d}.jpg" for i in range(len(indices))]
    if any(not p.is_file() or not p.stat().st_size for p in paths):
        raise RuntimeError("Decoded image count differs from selected source frames")
    return dict(zip(indices, paths))


def migrate_legacy(root, dataset, video, vectors, mapping):
    """Preserve old window artifacts; they cannot be resumed as original-shot vectors."""
    backup = root / "legacy_shot_windows" / dataset / video
    if backup.exists():
        raise ValueError(
            f"Legacy backup already exists: {backup}; inspect before retrying"
        )
    backup.parent.mkdir(parents=True, exist_ok=True)
    for path in (vectors, mapping, backup):
        if not path.resolve().is_relative_to(root.resolve()):
            raise ValueError("Artifact path escapes data root")
    vectors.rename(backup)
    if mapping.exists():
        mapping.rename(backup / "map_shot.csv")
    log.warning(
        "%s: preserved old window artifacts in %s; rebuilding original shots",
        video,
        backup,
    )


def process_video(root, dataset, video, encoder, workers):
    started = time.perf_counter()
    files = list((root / "videos" / dataset).glob(video + ".*"))
    if len(files) != 1:
        raise ValueError(f"Expected one source video for {video}")
    log.info(
        "%s PROBE | validating source timeline and original scene boundaries", video
    )
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "frame=best_effort_timestamp_time",
            "-of",
            "json",
            str(files[0]),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    pts = [
        float(f["best_effort_timestamp_time"])
        for f in json.loads(probe.stdout)["frames"]
    ]
    validate_timeline(pts, keyframe_map_folder(root, dataset) / f"{video}.csv")
    scene_file = root / "scenes" / dataset / f"{video}.scenes.txt"
    scenes = np.loadtxt(scene_file, dtype=int).reshape(-1, 2)
    records = shot_records(pts, scenes)
    probe_seconds = time.perf_counter() - started
    signature = {
        "scene_sha256": hashlib.sha256(scene_file.read_bytes()).hexdigest(),
        "video_size": files[0].stat().st_size,
        "profile": SHOT_PROFILE,
        "model": "Qwen/Qwen3-VL-Embedding-2B",
        "dimension": 1024,
    }
    vectors = (
        root / "embeddings/embeddings_qwen3_vl_embedding_2b_vllm/shot" / dataset / video
    )
    mapping = root / "map_data/map_shot" / dataset / f"{video}.csv"
    manifest = vectors / "extraction.meta"
    if manifest.exists():
        previous = json.loads(manifest.read_text())
        if previous.get("profile") == "six_ordered_frames_12_seconds":
            migrate_legacy(root, dataset, video, vectors, mapping)
        elif previous != signature:
            raise ValueError(f"{video}: source/profile changed; use a fresh data root")
    elif vectors.exists() and any(vectors.glob("*.npy")):
        raise ValueError(f"{video}: vectors without provenance; use a fresh data root")
    vectors.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(signature))
    pending = []
    for ordinal in range(len(records)):
        path = vectors / f"{ordinal:06d}.npy"
        if path.exists():
            valid_vector(path)
        else:
            pending.append(ordinal)
    log.info(
        "%s | %d original shots | eight frames/shot | cached=%d pending=%d | requests=%d",
        video,
        len(records),
        len(records) - len(pending),
        len(pending),
        workers,
    )
    with tempfile.TemporaryDirectory(prefix="shot-frames-") as temp:
        decode_start = time.perf_counter()
        images = (
            decode_selected(
                files[0],
                [i for n in pending for i in records[n]["indices"]],
                Path(temp),
            )
            if pending
            else {}
        )
        decode_seconds = time.perf_counter() - decode_start

        def embed(ordinal):
            value = encoder.encode_composed(
                "Frames of one video shot in chronological order.",
                [images[i] for i in records[ordinal]["indices"]],
            )[0]
            path = vectors / f"{ordinal:06d}.npy"
            partial = path.with_suffix(".partial")
            with partial.open("wb") as stream:
                np.save(stream, value)
            partial.replace(path)

        model_start = time.perf_counter()
        with (
            ThreadPoolExecutor(max_workers=workers) as pool,
            tqdm(
                total=len(records),
                initial=len(records) - len(pending),
                desc=f"{video} embedding",
                position=2,
                unit="shot",
            ) as bar,
        ):
            queue = iter(pending)
            active = set()

            def fill():
                while len(active) < workers:
                    ordinal = next(queue, None)
                    if ordinal is None:
                        break
                    active.add(pool.submit(embed, ordinal))

            fill()
            while active:
                done, active = wait(active, return_when=FIRST_COMPLETED)
                for future in done:
                    future.result()
                    bar.update(1)
                fill()
        model_seconds = time.perf_counter() - model_start
    mapping.parent.mkdir(parents=True, exist_ok=True)
    partial = mapping.with_suffix(".partial")
    with partial.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for n, record in enumerate(records):
            writer.writerow(
                {
                    "segment_id": f"{dataset.lower()}:{video}:shot:{n:06d}",
                    "start_time": record["start"],
                    "end_time": record["end"],
                    "keyframe_id": "",
                    "relation": "unmapped",
                }
            )
    partial.replace(mapping)
    build_maps(root, dataset.lower())
    log.info(
        "%s DONE | shots=%d probe=%.1fs decode=%.1fs model=%.1fs total=%.1fs",
        video,
        len(records),
        probe_seconds,
        decode_seconds,
        model_seconds,
        time.perf_counter() - started,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--dataset", choices=["V3C", "LHE"], required=True)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--end", type=int, required=True)
    parser.add_argument("--workers", type=int, default=2, choices=range(1, 5))
    parser.add_argument("--progress-json", action="store_true")
    parser.add_argument("--timeline-log", type=Path)
    args = parser.parse_args()
    progress_output.NOTEBOOK_EVENTS = args.progress_json
    if not 1 <= args.start <= args.end <= (28450 if args.dataset == "V3C" else 75):
        parser.error("Invalid inclusive range")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(name)s | %(message)s",
        handlers=[LogHandler()],
        force=True,
    )
    excluded = set()
    if args.timeline_log:
        from scripts.shot_notebook import record_failure

        with args.timeline_log.open(encoding="utf-8", newline="") as stream:
            excluded = {row["video_id"] for row in csv.DictReader(stream)}
    encoder = QwenVllmEncoder()
    try:
        for n in tqdm(range(args.start, args.end + 1), desc="Videos", unit="video"):
            video = f"{n:05d}" if args.dataset == "V3C" else f"LHE{n:02d}"
            if video in excluded:
                continue
            try:
                process_video(
                    args.data_root.resolve(), args.dataset, video, encoder, args.workers
                )
            except Exception as error:
                if args.timeline_log is None:
                    raise
                record_failure(args.timeline_log, video, "embedding", error)
    finally:
        encoder.close()


if __name__ == "__main__":
    main()
