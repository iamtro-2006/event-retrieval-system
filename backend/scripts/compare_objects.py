"""Standalone YOLOE/Detic inference and visual comparison for a small image set."""

import argparse
from collections import Counter
import csv
import gc
import hashlib
import html
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps


def read_labels(path):
    labels = [
        line.strip()
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not labels or len(labels) != len(set(labels)):
        raise ValueError("Vocabulary must contain unique, nonempty labels")
    return labels


def image_paths(folder):
    paths = sorted(
        p
        for p in Path(folder).iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )
    if not paths:
        raise FileNotFoundError(f"No images in {folder}")
    if len({p.stem for p in paths}) != len(paths):
        raise ValueError("Image stems must be unique")
    return paths


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def color_for(label):
    digest = hashlib.sha256(label.encode()).digest()
    return tuple(65 + value % 170 for value in digest[:3])


def font(size):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def draw_predictions(image, records, base, threshold, labels=None):
    """Overlay original-resolution masks and boxes with stable class colors."""
    canvas = np.asarray(image.convert("RGB")).copy()
    selected = [
        r
        for r in records
        if r["score"] >= threshold and (labels is None or r["label"] in labels)
    ]
    for record in selected:
        with Image.open(base / record["mask"]) as mask_image:
            mask = np.asarray(mask_image) > 0
        if mask.shape != canvas.shape[:2]:
            raise ValueError("Mask dimensions differ from the source image")
        color = np.array(color_for(record["label"]))
        canvas[mask] = (0.65 * canvas[mask] + 0.35 * color).astype(np.uint8)
    output = Image.fromarray(canvas)
    draw = ImageDraw.Draw(output)
    text_font = font(max(12, image.width // 65))
    for record in selected:
        color = color_for(record["label"])
        box = record["bbox"]
        draw.rectangle(box, outline=color, width=max(2, image.width // 500))
        text = f"{record['label']} {record['score']:.2f}"
        left, top = box[:2]
        bounds = draw.textbbox((left, top), text, font=text_font)
        draw.rectangle(bounds, fill=color)
        draw.text((left, top), text, fill="black", font=text_font)
    return output


def persist_predictions(
    output, model, image, labels, boxes, scores, classes, masks, seconds
):
    if len({len(boxes), len(scores), len(classes), len(masks)}) != 1:
        raise ValueError("Detection arrays have inconsistent lengths")
    folder = output / model / image.stem
    folder.mkdir(parents=True, exist_ok=True)
    records = []
    with Image.open(image) as source:
        width, height = source.size
    for index, (box, score, class_id, mask) in enumerate(
        zip(boxes, scores, classes, masks)
    ):
        class_id = int(class_id)
        if not 0 <= class_id < len(labels):
            raise ValueError(f"Unknown class index: {class_id}")
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != (height, width):
            raise ValueError(
                f"{model}: mask not aligned to original image {image.name}"
            )
        if not mask.any():
            continue
        mask_path = folder / f"mask_{index:03d}.png"
        Image.fromarray(mask.astype(np.uint8) * 255).save(mask_path)
        records.append(
            dict(
                label=labels[class_id],
                score=float(score),
                bbox=[float(v) for v in box],
                mask=str(mask_path.relative_to(output).as_posix()),
            )
        )
    document = dict(
        image=image.name,
        model=model,
        seconds=seconds,
        width=width,
        height=height,
        objects=records,
    )
    write_json(folder / "predictions.json", document)
    return document


def run_model(args):
    import torch
    from tqdm.auto import tqdm

    if not torch.cuda.is_available():
        raise RuntimeError("Select a Kaggle GPU accelerator before running inference")
    torch.manual_seed(0)
    labels = read_labels(args.vocabulary)
    aliases = {"straw": "drinking straw", "glass": "drinking glass"}
    prompts = [aliases.get(label, label) for label in labels]
    paths = image_paths(args.images)
    config = dict(
        model=args.model,
        labels=labels,
        prompts=prompts,
        device=torch.cuda.get_device_name(0),
        torch=torch.__version__,
        threshold=args.threshold,
        size=args.size,
        max_detections=args.max_detections,
        precision="float32",
        timing="warm inference + preprocessing + device-to-host masks; excludes disk writes and rendering",
    )

    if args.model == "yoloe":
        from ultralytics import YOLOE, __version__

        model = YOLOE(args.checkpoint).to("cuda:0")
        model.set_classes(prompts)
        config.update(checkpoint=args.checkpoint, ultralytics=__version__)

        def predict(path):
            result = model.predict(
                str(path),
                imgsz=args.size,
                conf=args.threshold,
                max_det=args.max_detections,
                retina_masks=True,
                quantize=32,
                verbose=False,
                device=0,
            )[0]
            if result.boxes is None or not len(result.boxes):
                return [], [], [], []
            if result.masks is None:
                raise RuntimeError(
                    "YOLOE returned detections without segmentation masks"
                )
            return (
                result.boxes.xyxy.cpu().numpy(),
                result.boxes.conf.cpu().numpy(),
                result.boxes.cls.cpu().numpy(),
                result.masks.data.cpu().numpy() > 0.5,
            )

    else:
        import cv2

        detic = args.detic.resolve()
        sys.path.insert(0, str(detic))
        sys.path.insert(0, str(detic / "third_party/CenterNet2"))
        # Relative metadata paths in the upstream configs refer to the Detic checkout.
        os.chdir(detic)
        from detectron2.config import get_cfg
        from detectron2.engine import DefaultPredictor
        from centernet.config import add_centernet_config
        from detic.config import add_detic_config
        from detic.modeling.utils import reset_cls_test
        from detic.predictor import get_clip_embeddings

        cfg = get_cfg()
        add_centernet_config(cfg)
        add_detic_config(cfg)
        cfg.merge_from_file(
            str(
                detic
                / "configs/Detic_LCOCOI21k_CLIP_CXT21k_640b32_4x_ft4x_max-size.yaml"
            )
        )
        cfg.MODEL.WEIGHTS = args.checkpoint
        cfg.MODEL.DEVICE = "cuda:0"
        cfg.MODEL.DYNAMIC_CLASSIFIER = False
        cfg.MODEL.ROI_BOX_HEAD.ZEROSHOT_WEIGHT_PATH = "rand"
        cfg.MODEL.ROI_BOX_HEAD.USE_FED_LOSS = False
        cfg.MODEL.ROI_BOX_HEAD.IGNORE_ZERO_CATS = False
        cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = args.threshold
        cfg.MODEL.ROI_HEADS.ONE_CLASS_PER_PROPOSAL = True
        cfg.MODEL.MASK_ON = True
        cfg.FP16 = False
        # The complete Detic checkpoint supplies the backbone weights too.
        cfg.MODEL.TIMM.PRETRAINED = False
        cfg.TEST.DETECTIONS_PER_IMAGE = args.max_detections
        # Same longest-edge budget as YOLOE; aspect ratio is preserved.
        cfg.INPUT.MIN_SIZE_TEST = args.size
        cfg.INPUT.MAX_SIZE_TEST = args.size
        cfg.freeze()
        model = DefaultPredictor(cfg)
        with torch.inference_mode():
            classifier = get_clip_embeddings(prompts)
        reset_cls_test(model.model, classifier, len(prompts))
        del classifier
        config.update(
            checkpoint=args.checkpoint,
            detic_commit=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
        )

        def predict(path):
            bgr = cv2.imread(str(path))
            if bgr is None:
                raise ValueError(f"Cannot read {path}")
            result = model(bgr)["instances"].to("cpu")
            return (
                result.pred_boxes.tensor.numpy(),
                result.scores.numpy(),
                result.pred_classes.numpy(),
                result.pred_masks.numpy(),
            )

    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / args.model / "run.json", config)
    print(f"{args.model}: warm-up on {paths[0].name}", flush=True)
    with torch.inference_mode():
        predict(paths[0])
        torch.cuda.synchronize()
        for path in tqdm(paths, desc=f"{args.model}: inference", unit="image"):
            torch.cuda.synchronize()
            started = time.perf_counter()
            boxes, scores, classes, masks = predict(path)
            torch.cuda.synchronize()
            seconds = time.perf_counter() - started
            persist_predictions(
                args.output,
                args.model,
                path,
                labels,
                boxes,
                scores,
                classes,
                masks,
                seconds,
            )
            print(f"{path.name}: {len(scores)} detections | {seconds:.3f}s", flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()


def make_report(images, output, yolo_threshold=0.25, detic_threshold=0.25, focus=None):
    images, output = Path(images), Path(output)
    focus = focus or [
        "person",
        "straw",
        "drinking glass",
        "cup",
        "paraglider",
        "parachute",
    ]
    report = output / "comparison"
    report.mkdir(parents=True, exist_ok=True)
    rows, target_rows, panels = [], [], []
    for path in image_paths(images):
        with Image.open(path) as source:
            original = source.convert("RGB")
        images_row = []
        for model, threshold in (("yoloe", yolo_threshold), ("detic", detic_threshold)):
            data = json.loads(
                (output / model / path.stem / "predictions.json").read_text()
            )
            records = [r for r in data["objects"] if r["score"] >= threshold]
            counts = Counter(r["label"] for r in records)
            rows.append(
                dict(
                    image=path.name,
                    model=model,
                    seconds=round(data["seconds"], 4),
                    threshold=threshold,
                    instances=len(records),
                    counts=json.dumps(dict(counts)),
                )
            )
            for label in focus:
                matches = [r for r in records if r["label"] == label]
                target_rows.append(
                    dict(
                        image=path.name,
                        model=model,
                        label=label,
                        predicted_count=len(matches),
                        max_score=max((r["score"] for r in matches), default=0),
                        manual_correct="",
                        manual_missed="",
                    )
                )
            all_view = draw_predictions(original, data["objects"], output, threshold)
            focus_view = draw_predictions(
                original, data["objects"], output, threshold, set(focus)
            )
            column = Image.new(
                "RGB", (original.width, original.height * 2 + 90), "white"
            )
            draw = ImageDraw.Draw(column)
            draw.text(
                (10, 8),
                f"{model.upper()} | {data['seconds']:.3f}s | conf >= {threshold}",
                fill="black",
                font=font(22),
            )
            column.paste(all_view, (0, 45))
            draw.text(
                (10, original.height + 50),
                "Focus: " + ", ".join(focus),
                fill="black",
                font=font(16),
            )
            column.paste(focus_view, (0, original.height + 90))
            images_row.append(column)
        combined = Image.new(
            "RGB", (original.width * 2, original.height * 2 + 90), "white"
        )
        combined.paste(images_row[0], (0, 0))
        combined.paste(images_row[1], (original.width, 0))
        filename = path.stem + ".jpg"
        combined.save(report / filename, quality=92)
        panels.append(
            f'<h2>{html.escape(path.name)}</h2><a href="{filename}"><img src="{filename}" style="width:100%"></a>'
        )
    for filename, values in (("summary.csv", rows), ("targets.csv", target_rows)):
        with (report / filename).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(values[0]))
            writer.writeheader()
            writer.writerows(values)
    (report / "index.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>YOLOE vs Detic</title>'
        '<body style="font-family:system-ui;max-width:1800px;margin:auto">'
        "<h1>YOLOE vs Detic: visual review</h1><p>Top: all classes. Bottom: focus classes. "
        "Same source images, class prompts, FP32 and longest-edge budget. Architectures use different preprocessing. "
        "Scores are not calibrated across models. Five selected images are a qualitative probe, not an AP benchmark.</p>"
        + "".join(panels)
        + "</body>",
        encoding="utf-8",
    )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["yoloe", "detic"], required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--vocabulary", type=Path, required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--detic", type=Path)
    parser.add_argument("--size", type=int, default=960)
    parser.add_argument("--threshold", type=float, default=0.05)
    parser.add_argument("--max-detections", type=int, default=300)
    args = parser.parse_args()
    for key in ("images", "output", "vocabulary"):
        setattr(args, key, getattr(args, key).resolve())
    if args.model == "detic" and args.detic is None:
        parser.error("--detic is required for Detic")
    if args.size < 32 or not 0 <= args.threshold <= 1 or args.max_detections < 1:
        parser.error("Invalid image size, score threshold or detection limit")
    run_model(args)


if __name__ == "__main__":
    main()
