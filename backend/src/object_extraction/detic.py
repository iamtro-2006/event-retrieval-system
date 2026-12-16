"""Detic SwinB LVIS+COCO+ImageNet-21K adapter for the existing object schema."""

from contextlib import contextmanager
import hashlib
import importlib.metadata
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

import numpy as np

log = logging.getLogger("objects.detic")
ENGINE = "detic-swinb-lvis-coco-in21k"
CONFIG_NAME = "Detic_LCOCOI21k_CLIP_SwinB_896b32_4x_ft4x_max-size.yaml"
MODEL = CONFIG_NAME.removesuffix(".yaml") + ".pth"
MODEL_URL = "https://dl.fbaipublicfiles.com/detic/" + MODEL
DETIC_COMMIT = "436cda2a2347df60a7c66daca0e8c59f93dc5e79"
DETECTRON_COMMIT = "120de07ce38535a4ad7de8b0d88112a6d4f693c5"


def file_sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def ensure_checkpoint(path):
    path = Path(path).resolve()
    if path.is_file() and path.stat().st_size:
        return path
    from scripts.progress import bar

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".download.partial")
    log.info("MODEL | downloading official Detic checkpoint to %s", path)
    with urllib.request.urlopen(MODEL_URL, timeout=120) as response:
        size = int(response.headers.get("Content-Length") or 0)
        with temporary.open("wb") as output, bar(
            total=size, desc="Download Detic", unit="B", unit_scale=True
        ) as progress:
            for chunk in iter(lambda: response.read(4 * 1024 * 1024), b""):
                output.write(chunk)
                progress.update(len(chunk))
        if not temporary.stat().st_size or (size and temporary.stat().st_size != size):
            raise RuntimeError("Incomplete Detic checkpoint download")
    temporary.replace(path)
    return path


def backend_identity(detic_root):
    root = Path(detic_root).resolve()
    config = root / "configs" / CONFIG_NAME
    if not config.is_file() or not (root / "third_party/CenterNet2/centernet").is_dir():
        raise FileNotFoundError("Run python -m scripts.setup_detic and set DETIC_ROOT")

    def revision(folder):
        return subprocess.check_output(
            ["git", "-C", str(folder), "rev-parse", "HEAD"], text=True
        ).strip()

    return dict(
        detic=revision(root),
        centernet2=revision(root / "third_party/CenterNet2"),
        detectron2=importlib.metadata.version("detectron2"),
        clip=importlib.metadata.version("clip"),
        config_sha256=file_sha256(config),
    )


@contextmanager
def in_directory(folder):
    previous = Path.cwd()
    os.chdir(folder)
    try:
        yield
    finally:
        os.chdir(previous)


class DeticExtractor:
    def __init__(
        self,
        labels,
        checkpoint=None,
        *,
        detic_root=None,
        device="cuda:0",
        threshold=0.355,
        minimum_mask_pixels=16,
        duplicate_mask_iou=0.9,
        image_size=640,
        max_detections=300,
        half=False,
        prompt_cache=None,
    ):
        self.labels = list(dict.fromkeys(labels))
        if not self.labels or any(not str(label).strip() for label in self.labels):
            raise ValueError("Object vocabulary must contain nonempty class names")
        if not 0 <= threshold <= 1 or not 0 < duplicate_mask_iou <= 1:
            raise ValueError("Invalid confidence or duplicate-mask threshold")
        self.prompts = [
            "drinking straw" if label == "straw" else label for label in self.labels
        ]
        self.device = device
        self.threshold = threshold
        self.minimum_mask_pixels = minimum_mask_pixels
        self.duplicate_mask_iou = duplicate_mask_iou
        self.image_size = image_size
        self.max_detections = max_detections
        self.half = bool(half and str(device) != "cpu")
        self.root = Path(
            detic_root or os.getenv("DETIC_ROOT", "third_party/Detic")
        ).resolve()
        self.provenance = backend_identity(self.root)
        self.checkpoint = ensure_checkpoint(
            checkpoint or Path(__file__).resolve().parents[2] / "weights" / MODEL
        )
        self.checkpoint_sha256 = file_sha256(self.checkpoint)
        self.cache_identity = dict(
            labels=self.labels,
            prompts=self.prompts,
            checkpoint_sha256=self.checkpoint_sha256,
            backend=self.provenance,
        )
        started = time.perf_counter()
        self._load_model(prompt_cache)
        self.last_speed = {}
        log.info(
            "MODEL ready | %s | %s | %.1fs",
            ENGINE,
            device,
            time.perf_counter() - started,
        )

    def _class_embeddings(self, encode, cache=None):
        cache = Path(cache) if cache else None
        if cache and cache.is_file():
            with np.load(cache, allow_pickle=False) as stored:
                if json.loads(str(stored["identity"].item())) == self.cache_identity:
                    embeddings = stored["embeddings"].copy()
                    if (
                        embeddings.shape != (512, len(self.labels))
                        or not np.isfinite(embeddings).all()
                    ):
                        raise ValueError("Invalid cached Detic class embeddings")
                    log.info(
                        "VOCABULARY | reused CLIP embeddings for %d classes",
                        len(self.labels),
                    )
                    return embeddings
        log.info("VOCABULARY | encoding %d CLIP class prompts once", len(self.labels))
        embeddings = np.asarray(encode(self.prompts), dtype=np.float32)
        if (
            embeddings.shape != (512, len(self.labels))
            or not np.isfinite(embeddings).all()
        ):
            raise ValueError("Invalid Detic class embeddings")
        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            temporary = cache.with_suffix(".npz.partial")
            with temporary.open("wb") as stream:
                np.savez(
                    stream,
                    embeddings=embeddings,
                    identity=json.dumps(self.cache_identity),
                )
            temporary.replace(cache)
        return embeddings

    def _load_model(self, prompt_cache):
        import torch

        sys.path.insert(0, str(self.root))
        sys.path.insert(0, str(self.root / "third_party/CenterNet2"))
        with in_directory(self.root):
            from detectron2.config import get_cfg
            from detectron2.engine import DefaultPredictor
            from centernet.config import add_centernet_config
            from detic.config import add_detic_config
            from detic.modeling.utils import reset_cls_test
            from detic.predictor import get_clip_embeddings

            cfg = get_cfg()
            add_centernet_config(cfg)
            add_detic_config(cfg)
            cfg.merge_from_file(str(self.root / "configs" / CONFIG_NAME))
            cfg.MODEL.WEIGHTS = str(self.checkpoint)
            cfg.MODEL.DEVICE = self.device
            cfg.MODEL.DYNAMIC_CLASSIFIER = False
            cfg.MODEL.ROI_BOX_HEAD.ZEROSHOT_WEIGHT_PATH = "rand"
            cfg.MODEL.ROI_BOX_HEAD.USE_FED_LOSS = False
            cfg.MODEL.ROI_BOX_HEAD.IGNORE_ZERO_CATS = False
            cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = self.threshold
            cfg.MODEL.ROI_HEADS.ONE_CLASS_PER_PROPOSAL = True
            cfg.MODEL.MASK_ON = True
            cfg.FP16 = False
            cfg.INPUT.MIN_SIZE_TEST = self.image_size
            cfg.INPUT.MAX_SIZE_TEST = self.image_size
            cfg.TEST.DETECTIONS_PER_IMAGE = self.max_detections
            cfg.freeze()
            # Upstream official checkpoints use legacy pickle state. Limit this
            # compatibility setting to loading this explicitly selected checkpoint.
            previous = os.environ.get("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD")
            os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
            try:
                self.model = DefaultPredictor(cfg)
            finally:
                if previous is None:
                    os.environ.pop("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", None)
                else:
                    os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = previous

            def encode(prompts):
                with torch.inference_mode():
                    return get_clip_embeddings(prompts).cpu().numpy()

            embeddings = self._class_embeddings(encode, prompt_cache)
            reset_cls_test(
                self.model.model, torch.from_numpy(embeddings), len(self.labels)
            )

    def _predict(self, bgr):
        import torch

        with torch.inference_mode(), torch.autocast(
            device_type="cuda" if str(self.device).startswith("cuda") else "cpu",
            dtype=torch.float16,
            enabled=self.half,
        ):
            return self.model(bgr)["instances"].to("cpu")

    def extract(self, image):
        started = time.perf_counter()
        # DefaultPredictor expects BGR and applies cfg.INPUT.FORMAT internally.
        instances = self._predict(np.asarray(image.convert("RGB"))[:, :, ::-1].copy())
        self.last_speed = {"inference": 1000 * (time.perf_counter() - started)}
        log.info(
            "PREDICT | %d detections | %.2fs",
            len(instances.scores.numpy()),
            self.last_speed["inference"] / 1000,
        )
        yield from self.filter_instances(instances, image.size)

    def predict_batch(self, images):
        """One GPU forward; return CPU Instances for bounded background postprocessing."""
        import torch

        if not images:
            return []
        started = time.perf_counter()
        inputs = []
        for image in images:
            bgr = np.asarray(image.convert("RGB"))[:, :, ::-1]
            if self.model.input_format == "RGB":
                bgr = bgr[:, :, ::-1]
            height, width = bgr.shape[:2]
            resized = self.model.aug.get_transform(bgr).apply_image(bgr)
            tensor = torch.as_tensor(resized.astype("float32").transpose(2, 0, 1))
            inputs.append({"image": tensor, "height": height, "width": width})
        prepare_seconds = time.perf_counter() - started
        forward_started = time.perf_counter()
        try:
            with torch.inference_mode(), torch.autocast(
                device_type="cuda" if str(self.device).startswith("cuda") else "cpu",
                dtype=torch.float16,
                enabled=self.half,
            ):
                outputs = self.model.model(inputs)
                if len(outputs) != len(images):
                    raise RuntimeError("Detic returned a different batch image count")
                results = [output["instances"].to("cpu") for output in outputs]
        except torch.cuda.OutOfMemoryError as exc:
            raise RuntimeError(
                f"Detic CUDA OOM with {len(images)} frames. Lower INFERENCE_BATCH_SIZE "
                "(for example to 2); batch data is retained. No automatic retry or mask removal."
            ) from exc
        log.info(
            "PREDICT BATCH | frames=%d device=%s prepare=%.2fs inference+transfer=%.2fs",
            len(images),
            self.device,
            prepare_seconds,
            time.perf_counter() - forward_started,
        )
        return results

    def filter_instances(self, instances, image_size):
        """CPU mask validation/deduplication; does not invoke or mutate the model."""
        yield from self.filter_arrays(
            instances.pred_boxes.tensor.numpy(),
            instances.scores.numpy(),
            instances.pred_classes.numpy(),
            instances.pred_masks.numpy(),
            image_size,
        )

    def filter_arrays(self, boxes, scores, classes, masks, image_size):
        """Filter losslessly spooled CPU arrays with the same instance rules."""
        masks = masks.astype(bool, copy=False)
        if len({len(boxes), len(scores), len(classes), len(masks)}) != 1:
            raise RuntimeError("Detic returned inconsistent instance arrays")
        width, height = image_size
        if len(masks) and masks.shape[1:] != (height, width):
            raise RuntimeError(
                "Detic masks must align with original keyframe dimensions"
            )
        if len(scores) >= self.max_detections:
            log.warning(
                "Detection limit %d reached; counts may be truncated",
                self.max_detections,
            )
        kept = {}
        for box, score, index, mask in zip(boxes, scores, classes, masks):
            class_id = int(index)
            if class_id != index or not 0 <= class_id < len(self.labels):
                raise ValueError(f"Invalid Detic class ID: {index}")
            if not np.isfinite(score) or not np.isfinite(box).all():
                raise ValueError("Nonfinite Detic prediction")
            if score < self.threshold:
                continue
            area = np.count_nonzero(mask)
            if area < self.minimum_mask_pixels:
                continue
            same_class = kept.setdefault(class_id, [])
            for prior, prior_area in same_class:
                # Even complete containment cannot exceed the smaller/larger ratio.
                if min(area, prior_area) / max(1, area, prior_area) < self.duplicate_mask_iou:
                    continue
                intersection = np.count_nonzero(mask & prior)
                union = area + prior_area - intersection
                if intersection / max(1, union) >= self.duplicate_mask_iou:
                    break
            else:
                same_class.append((mask, area))
                yield dict(
                    label=self.labels[class_id],
                    score=float(score),
                    bbox=box.astype(float).tolist(),
                    mask=mask,
                )
