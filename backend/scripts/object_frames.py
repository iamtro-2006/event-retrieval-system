"""Batch Detic inference with one bounded CPU mask/color/writer job per GPU worker."""

from concurrent.futures import ThreadPoolExecutor
import json
import logging
from pathlib import Path
import time

import numpy as np
from PIL import Image

from scripts.progress import bar, progress
from scripts.keyframe_artifacts import validate_frame_reference
from src.object_extraction.colors import extract_colors
from src.object_extraction.schema import compact, summarize, validate

log = logging.getLogger("objects")


def cached_frame(root, dataset, video, frame):
    key = int(frame["keyframe_id"])
    output = root / "objects" / dataset / video / f"{key:06d}.json"
    if not output.exists():
        return False
    previous = validate(json.loads(output.read_text(encoding="utf-8")))
    validate_frame_reference(previous, frame)
    if (previous["dataset"], previous["video_id"], previous["keyframe_id"]) != (
        dataset,
        video,
        key,
    ):
        raise ValueError(f"Object identity does not match output path: {output}")
    for obj in previous["objects"]:
        mask_path = (root / obj["mask"]).resolve()
        if not mask_path.is_relative_to(root / "masks") or not mask_path.is_file():
            raise ValueError(
                f"Existing object document has a missing/invalid mask: {output}"
            )
    compressed = compact(previous)
    if compressed != previous:
        temporary = output.with_suffix(".partial")
        temporary.write_text(
            json.dumps(compressed, ensure_ascii=False), encoding="utf-8"
        )
        temporary.replace(output)
    return True


def write_batch(root, dataset, video, jobs, instances, extractor, cfg, labels):
    detected = 0
    for (frame, image, started), prediction in zip(jobs, instances):
        key = int(frame["keyframe_id"])
        filtered_at = time.perf_counter()
        detections = list(extractor.filter_instances(prediction, image.size))
        filter_seconds = time.perf_counter() - filtered_at
        colors_started = time.perf_counter()
        rgb = np.asarray(image)
        objects = []
        for detection in progress(
            detections,
            desc=f"{video}/{key:06d} mask/colors/write",
            unit="object",
            position=2,
            leave=False,
        ):
            mask = detection["mask"]
            relative = (
                Path("masks") / dataset / video / f"{key:06d}" / f"{len(objects)}.png"
            )
            (root / relative).parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(mask.astype(np.uint8) * 255).save(root / relative)
            primary, colors = extract_colors(
                rgb, mask, cfg["color_clusters"], cfg["maximum_color_pixels"]
            )
            objects.append(
                dict(
                    detection,
                    id=len(objects),
                    mask=relative.as_posix(),
                    primary_color=primary,
                    colors=colors,
                )
            )
        document = compact(
            {
                "dataset": dataset,
                "video_id": video,
                "keyframe_id": key,
                "frame_idx": int(frame["frame_idx"]),
                "timestamp_sec": float(frame["timestamp_sec"]),
                "image_size": {"width": image.width, "height": image.height},
                "objects": objects,
                "counts": summarize(objects, labels),
            }
        )
        output = root / "objects" / dataset / video / f"{key:06d}.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix(".partial")
        temporary.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")
        temporary.replace(output)
        detected += len(objects)
        log.info(
            "%s/%06d SAVED | objects=%d filter=%.2fs colors+write=%.2fs total=%.2fs | %s",
            video,
            key,
            len(objects),
            filter_seconds,
            time.perf_counter() - colors_started,
            time.perf_counter() - started,
            output.name,
        )
    return len(jobs), detected


def process_video_frames(
    root,
    dataset,
    video,
    frames,
    cfg,
    labels,
    extractor,
    create_extractor,
    inference_batch_size,
):
    """At most one CPU batch running and one new inference batch in memory."""
    if inference_batch_size < 1:
        raise ValueError("inference_batch_size must be positive")
    remaining = []
    cached = created = detected = 0
    with bar(
        total=len(frames), desc=f"{video} saved keyframes", position=1, unit="image"
    ) as completed:
        for frame in frames:
            if cached_frame(root, dataset, video, frame):
                cached += 1
                completed.update(1)
            else:
                remaining.append(frame)
        if not remaining:
            return extractor, created, cached, detected
        if extractor is None:
            extractor = create_extractor()
        pending = None

        def finish():
            nonlocal pending, created, detected
            if pending is not None:
                count, objects = pending.result()
                created += count
                detected += objects
                completed.update(count)
                pending = None

        with ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="object-writer"
        ) as writer:
            for start in range(0, len(remaining), inference_batch_size):
                if pending is not None and pending.done():
                    finish()
                jobs = []
                for frame in remaining[start : start + inference_batch_size]:
                    started = time.perf_counter()
                    key = int(frame["keyframe_id"])
                    with Image.open(
                        root / "keyframes" / dataset / video / f"{key:06d}.jpg"
                    ) as source:
                        image = source.convert("RGB")
                    jobs.append((frame, image, started))
                log.info(
                    "%s BATCH START | %d frames, first=%06d",
                    video,
                    len(jobs),
                    int(jobs[0][0]["keyframe_id"]),
                )
                predictions = extractor.predict_batch([job[1] for job in jobs])
                if len(predictions) != len(jobs):
                    raise RuntimeError("Detic returned a different batch image count")
                # Do not enqueue another CPU job until the previous one has finished.
                # GPU work above overlaps that previous job; slow disk/colors apply backpressure.
                waiting = time.perf_counter()
                finish()
                wait_seconds = time.perf_counter() - waiting
                if wait_seconds >= 0.1:
                    log.info(
                        "%s CPU writer wait=%.2fs (queue remains bounded)",
                        video,
                        wait_seconds,
                    )
                pending = writer.submit(
                    write_batch,
                    root,
                    dataset,
                    video,
                    jobs,
                    predictions,
                    extractor,
                    cfg,
                    labels,
                )
                del jobs, predictions
            finish()
    return extractor, created, cached, detected
