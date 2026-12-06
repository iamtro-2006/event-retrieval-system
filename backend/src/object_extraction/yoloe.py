"""Ultralytics YOLOE-26x: one shared vocabulary, one prediction per image."""

import hashlib
import json
import logging
from pathlib import Path
import time

import numpy as np
import torch

log = logging.getLogger("objects.yoloe")
MODEL = "yoloe-26x-seg.pt"
ULTRALYTICS_VERSION = "8.4.228"


def file_sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class YoloeExtractor:
    def __init__(
        self,
        labels,
        checkpoint=MODEL,
        device="cuda:0",
        threshold=0.35,
        minimum_mask_pixels=16,
        duplicate_mask_iou=0.9,
        image_size=640,
        max_detections=300,
        half=True,
        prompt_cache=None,
    ):
        from ultralytics import YOLOE, __version__

        if __version__ != ULTRALYTICS_VERSION:
            raise RuntimeError(
                f"Install requirements-objects.txt: expected ultralytics {ULTRALYTICS_VERSION}, got {__version__}"
            )
        self.labels = list(dict.fromkeys(labels))
        if not self.labels or any(not s.strip() for s in self.labels):
            raise ValueError("Object vocabulary must contain nonempty class names")
        self.device = device
        self.half = bool(half and str(device) != "cpu")
        self.threshold = threshold
        self.minimum_mask_pixels = minimum_mask_pixels
        self.duplicate_mask_iou = duplicate_mask_iou
        self.image_size = image_size
        self.max_detections = max_detections
        started = time.perf_counter()
        log.info(
            "MODEL | loading Ultralytics %s | %s | device=%s",
            __version__,
            checkpoint,
            device,
        )
        self.model = YOLOE(str(checkpoint)).to(device)
        if self.model.task != "segment":
            raise ValueError(
                "Object extraction requires a YOLOE segmentation checkpoint"
            )
        checkpoint_path = Path(self.model.ckpt_path)
        identity = {
            "labels": self.labels,
            "checkpoint_sha256": file_sha256(checkpoint_path),
            "ultralytics": __version__,
        }
        self.checkpoint_sha256 = identity["checkpoint_sha256"]
        log.info("MODEL ready | %.1fs", time.perf_counter() - started)
        cache = Path(prompt_cache) if prompt_cache else None
        embeddings = None
        if cache and cache.is_file():
            with np.load(cache, allow_pickle=False) as stored:
                if json.loads(str(stored["identity"].item())) == identity:
                    values = stored["embeddings"]
                    if (
                        values.ndim != 3
                        or values.shape[:2] != (1, len(self.labels))
                        or not np.isfinite(values).all()
                    ):
                        raise ValueError(f"Invalid prompt embedding cache: {cache}")
                    embeddings = torch.from_numpy(values.copy()).to(device)
                    log.info(
                        "VOCABULARY | reused cached embeddings for %d classes",
                        len(self.labels),
                    )
        if embeddings is None:
            log.info(
                "VOCABULARY | encoding %d classes once; first run may download MobileCLIP text encoder",
                len(self.labels),
            )
            started = time.perf_counter()
            with torch.inference_mode():
                embeddings = self.model.get_text_pe(self.labels)
            if cache:
                cache.parent.mkdir(parents=True, exist_ok=True)
                temporary = cache.with_suffix(".npz.partial")
                with temporary.open("wb") as stream:
                    np.savez(
                        stream,
                        embeddings=embeddings.detach().float().cpu().numpy(),
                        identity=json.dumps(identity),
                    )
                temporary.replace(cache)
            log.info(
                "VOCABULARY ready | %d classes | %.1fs",
                len(self.labels),
                time.perf_counter() - started,
            )
        self.model.set_classes(self.labels, embeddings)
        self.last_speed = {}

    def extract(self, image):
        """All configured classes share this single Ultralytics predict call."""
        started = time.perf_counter()
        results = self.model.predict(
            source=image,
            device=self.device,
            quantize=16 if self.half else 32,
            imgsz=self.image_size,
            conf=self.threshold,
            max_det=self.max_detections,
            retina_masks=True,
            verbose=False,
            save=False,
        )
        if len(results) != 1:
            raise RuntimeError("Expected one YOLOE result per keyframe")
        result = results[0]
        self.last_speed = result.speed
        count = len(result.boxes) if result.boxes is not None else 0
        log.info(
            "PREDICT | %d detections | %.2fs | timings(ms)=%s",
            count,
            time.perf_counter() - started,
            result.speed,
        )
        if count == 0:
            return
        if count >= self.max_detections:
            log.warning(
                "Detection limit %d reached; counts may be truncated. Increase max_detections if needed.",
                self.max_detections,
            )
        if result.masks is None:
            raise RuntimeError("YOLOE returned boxes without instance masks")
        masks = result.masks.data.detach().cpu().numpy() > 0.5
        boxes = result.boxes.xyxy.detach().cpu().numpy()
        scores = result.boxes.conf.detach().cpu().numpy()
        classes = result.boxes.cls.detach().cpu().numpy()
        if len(masks) != count or masks.shape[1:] != (image.height, image.width):
            raise RuntimeError(
                "YOLOE masks must align with original keyframe dimensions"
            )
        kept = {}
        for box, score, cls, mask in zip(boxes, scores, classes, masks):
            index = int(cls)
            if cls != index or not 0 <= index < len(self.labels):
                raise ValueError(f"Invalid YOLOE class ID: {cls}")
            label = self.labels[index]
            if result.names[index] != label:
                raise ValueError(
                    "YOLOE class mapping differs from configured vocabulary"
                )
            if mask.sum() < self.minimum_mask_pixels:
                continue
            same_class = kept.setdefault(index, [])
            if any(
                (mask & prior).sum() / max(1, (mask | prior).sum())
                >= self.duplicate_mask_iou
                for prior in same_class
            ):
                continue
            same_class.append(mask)
            yield {
                "label": label,
                "score": float(score),
                "bbox": box.astype(float).tolist(),
                "mask": mask,
            }
