"""Detect a complete video first, then postprocess lossless disk-spooled masks."""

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


def write_batch(root, dataset, video, jobs, instances, extractor, cfg, labels, packed=None):
    detected = 0
    for (frame, image, started), prediction in zip(jobs, instances):
        key = int(frame["keyframe_id"])
        filtered_at = time.perf_counter()
        detections = list(extractor.filter_arrays(**prediction, image_size=image.size))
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
            if packed is None:
                (root / relative).parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(mask.astype(np.uint8) * 255).save(root / relative)
            else:
                detection["mask_index"] = packed.append(key, len(objects), mask)
            primary, colors = extract_colors(
                rgb, mask, cfg["maximum_colors"], cfg["maximum_color_pixels"]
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
        if packed is not None:
            packed.add_frame(document)
            output = packed.output
        else:
            output = root / "objects" / dataset / video / f"{key:06d}.json"
            output.parent.mkdir(parents=True, exist_ok=True)
            temporary = output.with_suffix(".partial")
            temporary.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")
            temporary.replace(output)
        detected += len(objects)
        log.info(
            "%s/%06d SAVED | objects=%d filter=%.2fs colors+write=%.2fs cpu_total=%.2fs | %s",
            video,
            key,
            len(objects),
            filter_seconds,
            time.perf_counter() - colors_started,
            time.perf_counter() - started,
            output.name,
        )
    return len(jobs), detected


def spool_prediction(path, prediction):
    """Bit-pack boolean masks losslessly; do not filter, color or encode PNG here."""
    masks = prediction.pred_masks.numpy()
    if masks.dtype != np.bool_:
        raise ValueError("Expected boolean Detic masks for lossless bit packing")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".partial")
    with temporary.open("wb") as stream:
        np.savez(
            stream,
            boxes=prediction.pred_boxes.tensor.numpy(),
            scores=prediction.scores.numpy(),
            classes=prediction.pred_classes.numpy(),
            packed_masks=np.packbits(masks, axis=-1),
            mask_shape=np.asarray(masks.shape),
        )
    temporary.replace(path)


def load_prediction(path):
    with np.load(path, allow_pickle=False) as stored:
        shape = tuple(int(value) for value in stored["mask_shape"])
        masks = np.unpackbits(stored["packed_masks"], axis=-1, count=shape[-1]).view(
            np.bool_
        )
        if masks.shape != shape:
            raise ValueError(f"Invalid intermediate mask shape: {path}")
        return dict(
            boxes=stored["boxes"],
            scores=stored["scores"],
            classes=stored["classes"],
            masks=masks,
        )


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
    packed_masks=False,
):
    """No mask dedupe, color histogram or final writes until all video inference is done."""
    if inference_batch_size < 1:
        raise ValueError("inference_batch_size must be positive")
    from scripts.drive_artifacts import PackedMasks

    packed = PackedMasks(root, dataset, video) if packed_masks else None
    remaining = []
    cached = created = detected = 0
    spool = root / "object_spool" / dataset / video
    with bar(
        total=len(frames), desc=f"{video} saved keyframes", position=1, unit="image"
    ) as completed:
        for frame in frames:
            # A packed video must be regenerated as one unit to preserve row IDs.
            if packed is None and cached_frame(root, dataset, video, frame):
                (spool / f"{int(frame['keyframe_id']):06d}.npz").unlink(missing_ok=True)
                cached += 1
                completed.update(1)
            else:
                remaining.append(frame)
        if not remaining:
            if spool.exists() and not any(spool.iterdir()):
                spool.rmdir()
            return extractor, created, cached, detected
        if extractor is None:
            extractor = create_extractor()
        log.info(
            "%s DETECT VIDEO START | %d frames | batch=%d",
            video,
            len(remaining),
            inference_batch_size,
        )
        with bar(
            total=len(remaining), desc=f"{video} GPU detect", position=3, unit="image"
        ) as inferred:
            for start in range(0, len(remaining), inference_batch_size):
                batch = remaining[start : start + inference_batch_size]
                images = []
                for frame in batch:
                    key = int(frame["keyframe_id"])
                    with Image.open(
                        root / "keyframes" / dataset / video / f"{key:06d}.jpg"
                    ) as source:
                        images.append(source.convert("RGB"))
                predictions = extractor.predict_batch(images)
                if len(predictions) != len(batch):
                    raise RuntimeError("Detic returned a different batch image count")
                spool_started = time.perf_counter()
                for frame, prediction in zip(batch, predictions):
                    key = int(frame["keyframe_id"])
                    spool_prediction(spool / f"{key:06d}.npz", prediction)
                log.info(
                    "%s RAW SPOOL | frames=%d disk_write=%.2fs",
                    video,
                    len(batch),
                    time.perf_counter() - spool_started,
                )
                inferred.update(len(batch))
                del images, predictions, prediction
        log.info("%s DETECT VIDEO COMPLETE | starting CPU postprocess", video)
        for frame in remaining:
            started = time.perf_counter()
            key = int(frame["keyframe_id"])
            path = spool / f"{key:06d}.npz"
            prediction = load_prediction(path)
            with Image.open(
                root / "keyframes" / dataset / video / f"{key:06d}.jpg"
            ) as source:
                image = source.convert("RGB")
            count, objects = write_batch(
                root,
                dataset,
                video,
                [(frame, image, started)],
                [prediction],
                extractor,
                cfg,
                labels,
                packed=packed,
            )
            created += count
            detected += objects
            completed.update(count)
            # The packed video now owns the frame data.
            path.unlink()
            del prediction, image
        if spool.exists() and not any(spool.iterdir()):
            spool.rmdir()
        if packed is not None:
            packed.save()
        log.info("%s CPU POSTPROCESS COMPLETE", video)
    return extractor, created, cached, detected
