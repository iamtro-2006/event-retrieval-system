"""Run with python -m scripts.extract_objects; preserves existing valid outputs."""

import argparse
import yaml
import csv
import hashlib
import json
import logging
import os
import time
import tempfile
from pathlib import Path
import numpy as np
from PIL import Image
from scripts import progress as progress_output
from scripts.progress import progress
from src.object_extraction.detic import (
    DeticExtractor,
    ENGINE,
    file_sha256,
    ensure_checkpoint,
    backend_identity,
)
from src.object_extraction.colors import extract_colors
from src.object_extraction.schema import summarize, validate, compact

log = logging.getLogger("objects")


class ProgressLogHandler(logging.Handler):
    def emit(self, record):
        progress_output.log_message(self.format(record))


def main(argv=None, *, extractor=None):
    os.environ["MPLBACKEND"] = "Agg"
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--dataset", choices=["V3C", "LHE"], required=True)
    p.add_argument("--start", type=int, required=True)
    p.add_argument("--end", type=int, required=True)
    p.add_argument("--vocabulary", type=Path)
    p.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "configs/object_extraction.yaml",
    )
    p.add_argument("--checkpoint")
    p.add_argument("--detic-root", type=Path)
    p.add_argument(
        "--device", help="Override configured device; cpu is useful for setup checks"
    )
    p.add_argument("--prompt-cache", type=Path)
    p.add_argument(
        "--prepare-only",
        action="store_true",
        help="Download model and cache vocabulary without extracting images",
    )
    p.add_argument("--image-size", type=int)
    p.add_argument("--max-detections", type=int)
    p.add_argument("--confidence", type=float)
    p.add_argument("--progress-json", action="store_true")
    args = p.parse_args(argv)
    progress_output.NOTEBOOK_EVENTS = args.progress_json
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(message)s",
        handlers=[ProgressLogHandler()],
        force=True,
    )
    started = time.perf_counter()
    if not 1 <= args.start <= args.end <= (28450 if args.dataset == "V3C" else 75):
        p.error("Invalid inclusive video range")
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    for option, key in [
        ("image_size", "image_size"),
        ("max_detections", "max_detections"),
        ("confidence", "confidence_threshold"),
    ]:
        if getattr(args, option) is not None:
            cfg[key] = getattr(args, option)
    if args.vocabulary is None:
        args.vocabulary = Path(__file__).resolve().parents[1] / cfg["vocabulary"]
    labels = [
        s.strip()
        for s in args.vocabulary.read_text(encoding="utf-8").splitlines()
        if s.strip()
    ]
    if (
        not labels
        or not 0 <= cfg["confidence_threshold"] <= 1
        or not 0 < cfg["duplicate_mask_iou"] <= 1
    ):
        raise ValueError("Invalid extraction configuration")
    if cfg["image_size"] <= 0 or cfg["image_size"] % 32 or cfg["max_detections"] <= 0:
        raise ValueError(
            "image_size must be a positive multiple of 32; max_detections must be positive"
        )
    checkpoint = Path(args.checkpoint or cfg["model"]).resolve()
    detic_root = args.detic_root or os.environ.get("DETIC_ROOT")
    if not detic_root:
        raise ValueError(
            "Set --detic-root or DETIC_ROOT after running scripts.setup_detic"
        )
    detic_root = Path(detic_root).resolve()
    provenance = backend_identity(detic_root)
    checkpoint = ensure_checkpoint(checkpoint)

    def create_extractor():
        return DeticExtractor(
            labels,
            checkpoint,
            detic_root=detic_root,
            device=args.device or cfg["device"],
            threshold=cfg["confidence_threshold"],
            minimum_mask_pixels=cfg["minimum_mask_pixels"],
            duplicate_mask_iou=cfg["duplicate_mask_iou"],
            image_size=cfg["image_size"],
            max_detections=cfg["max_detections"],
            half=cfg["half"],
            prompt_cache=args.prompt_cache,
        )

    if args.prepare_only:
        extractor = create_extractor() if extractor is None else extractor
        log.info(
            "PREPARATION DONE | checkpoint and vocabulary ready; no images processed"
        )
        return extractor
    # Resolve/download missing weights before recording their immutable fingerprint.
    if extractor is None and not checkpoint.is_file():
        extractor = create_extractor()
    log.info(
        "START | dataset=%s range=%s-%s vocabulary=%d | output=%s",
        args.dataset,
        args.start,
        args.end,
        len(set(labels)),
        args.data_root / "objects" / args.dataset,
    )
    root = args.data_root.resolve()
    folder = root / "objects" / args.dataset
    folder.mkdir(parents=True, exist_ok=True)
    manifest = {
        "vocabulary_sha256": hashlib.sha256(args.vocabulary.read_bytes()).hexdigest(),
        "engine": ENGINE,
        "backend": provenance,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": file_sha256(checkpoint),
        "config": cfg,
    }
    target = folder / "manifest.json"
    if target.exists() and json.loads(target.read_text()) != manifest:
        raise ValueError(
            "Existing extraction uses another configuration; use a separate data root"
        )
    # GPU workers share the manifest but own disjoint video folders.
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=folder, suffix=".partial", delete=False
    ) as stream:
        temporary_manifest = Path(stream.name)
        json.dump(manifest, stream)
    try:
        temporary_manifest.replace(target)
    finally:
        temporary_manifest.unlink(missing_ok=True)
    total_created = total_cached = total_objects = 0
    for number in progress(
        range(args.start, args.end + 1), desc="Object videos", unit="video", position=0
    ):
        video_started = time.perf_counter()
        created = cached = detected = 0
        video = f"{number:05d}" if args.dataset == "V3C" else f"LHE{number:02d}"
        from src.retrieval.segment_data import keyframe_map_folder

        with (keyframe_map_folder(root, args.dataset) / f"{video}.csv").open(
            encoding="utf-8-sig"
        ) as stream:
            frames = list(csv.DictReader(stream))
        log.info("%s START | %d keyframes", video, len(frames))
        for frame in progress(
            frames, desc=f"{video} keyframes", unit="image", position=1, leave=False
        ):
            key = int(frame["keyframe_id"])
            frame_started = time.perf_counter()
            output = folder / video / f"{key:06d}.json"
            if output.exists():
                previous = validate(json.loads(output.read_text(encoding="utf-8")))
                from scripts.keyframe_artifacts import validate_frame_reference

                validate_frame_reference(previous, frame)
                if (
                    previous["dataset"],
                    previous["video_id"],
                    previous["keyframe_id"],
                ) != (args.dataset, video, key):
                    raise ValueError(
                        f"Object identity does not match output path: {output}"
                    )
                for obj in previous["objects"]:
                    mask_path = (root / obj["mask"]).resolve()
                    if (
                        not mask_path.is_relative_to(root / "masks")
                        or not mask_path.is_file()
                    ):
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
                cached += 1
                continue
            if extractor is None:
                extractor = create_extractor()
            log.info(
                "%s/%06d START | one Detic prediction for %d classes",
                video,
                key,
                len(set(labels)),
            )
            with Image.open(
                root / "keyframes" / args.dataset / video / f"{key:06d}.jpg"
            ) as source:
                image = source.convert("RGB")
            rgb = np.asarray(image)
            objects = []
            detections = list(extractor.extract(image))
            colors_started = time.perf_counter()
            for detection in progress(
                detections,
                desc="Mask colors + PNG",
                unit="object",
                position=2,
                leave=False,
            ):
                mask = detection["mask"]
                relative = (
                    Path("masks")
                    / args.dataset
                    / video
                    / f"{key:06d}"
                    / f"{len(objects)}.png"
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
                    "dataset": args.dataset,
                    "video_id": video,
                    "keyframe_id": key,
                    "frame_idx": int(frame["frame_idx"]),
                    "timestamp_sec": float(frame["timestamp_sec"]),
                    "image_size": {"width": image.width, "height": image.height},
                    "objects": objects,
                    "counts": summarize(objects, labels),
                }
            )
            output.parent.mkdir(parents=True, exist_ok=True)
            temporary = output.with_suffix(".partial")
            temporary.write_text(
                json.dumps(document, ensure_ascii=False), encoding="utf-8"
            )
            temporary.replace(output)
            created += 1
            detected += len(objects)
            log.info(
                "%s/%06d SAVED | objects=%d colors+write=%.1fs total=%.1fs | %s",
                video,
                key,
                len(objects),
                time.perf_counter() - colors_started,
                time.perf_counter() - frame_started,
                output.name,
            )
        total_created += created
        total_cached += cached
        total_objects += detected
        log.info(
            "%s DONE | created=%d cached=%d new_objects=%d | %.1fs",
            video,
            created,
            cached,
            detected,
            time.perf_counter() - video_started,
        )
    log.info(
        "DONE | created=%d cached=%d new_objects=%d | %.1fs",
        total_created,
        total_cached,
        total_objects,
        time.perf_counter() - started,
    )
    return extractor


if __name__ == "__main__":
    main()
