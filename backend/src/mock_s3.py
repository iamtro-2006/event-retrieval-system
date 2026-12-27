"""Mock ranking over checkpoint metadata and real, private S3 media."""
import base64
import csv
import hashlib
import io
import json
import os
import re
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi import HTTPException

from src.api.s3_media import Media
from src.s3_storage import storage_session
from src.mock_tools import MockCatalog


class BucketCatalog(MockCatalog):
    s3 = True

    def __init__(self, root, video_ids):
        raw_checkpoints = [
            item.strip()
            for item in os.environ["MOCK_S3_CHECKPOINT"].split(",")
            if item.strip()
        ]
        if not raw_checkpoints:
            raise ValueError("Invalid S3 checkpoint")
        self.checkpoints = []
        seen_datasets = set()
        for checkpoint in raw_checkpoints:
            match = re.fullmatch(r"backend/(V3C|LHE|MVK)/([^/]+\.zip)", checkpoint)
            if not match:
                raise ValueError(f"Invalid S3 checkpoint: {checkpoint}")
            upper = match[1]
            dataset = upper.lower()
            if dataset in seen_datasets:
                continue
            seen_datasets.add(dataset)
            self.checkpoints.append((dataset, upper, checkpoint))
        self.checkpoint = ",".join(cp for _, _, cp in self.checkpoints)
        self.dataset, self.upper, _ = self.checkpoints[0]
        datasets = [d for d, _, _ in self.checkpoints]
        super().__init__(root, datasets, video_ids if len(datasets) == 1 else [])
        self.max_videos_per_dataset = max(
            0, int(os.getenv("MOCK_MAX_VIDEOS_PER_DATASET", "0") or 0)
        )
        bucket = os.environ["S3_BUCKET"].strip()
        self.media = Media(bucket, storage_session(os.getenv("AWS_REGION", "ap-south-1")))
        self.visual_only_map = {}
        self.documents = {}
        self.lookup = {}

    def archive(self, checkpoint, upper):
        from botocore.exceptions import ClientError
        client = self.media.client
        self.root.mkdir(parents=True, exist_ok=True)
        try:
            info = client.head_object(Bucket=self.media.bucket, Key=checkpoint)
        except ClientError as exc:
            if exc.response.get("Error", {}).get("Code") in ("404", "NoSuchKey", "NotFound"):
                suffix = f"/keyframe/{upper}_vllm/metadata.csv"
                for cached in sorted(self.root.glob("*.zip")):
                    try:
                        with zipfile.ZipFile(cached) as zf:
                            if any(p.endswith(suffix) for p in zf.namelist()):
                                return cached
                    except zipfile.BadZipFile:
                        continue
            raise
        name = hashlib.sha256(f"{self.media.bucket}/{checkpoint}/{info['ETag']}".encode()).hexdigest()
        target = self.root / f"{name}.zip"
        if not target.exists() or target.stat().st_size != info["ContentLength"]:
            client.download_file(self.media.bucket, checkpoint, str(target))
        return target

    def load(self):
        for dataset, upper, checkpoint in self.checkpoints:
            with zipfile.ZipFile(self.archive(checkpoint, upper)) as archive:
                manifest = json.loads(archive.read("data/backend_bundle.json")) if "data/backend_bundle.json" in archive.NameToInfo else {}
                self.visual_only_map[dataset] = dataset in manifest.get("visual_only", [])
                metadata, = (p for p in archive.namelist() if p.endswith(f"/keyframe/{upper}_vllm/metadata.csv"))
                chosen_videos = set()
                loaded_videos = []
                with archive.open(metadata) as stream:
                    for record in csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig")):
                        video = record["video_id"]
                        if len(self.checkpoints) == 1 and self.video_ids_filter and video not in self.video_ids_filter:
                            continue
                        if self.max_videos_per_dataset and video not in chosen_videos:
                            if len(chosen_videos) >= self.max_videos_per_dataset:
                                continue
                            chosen_videos.add(video)
                        if not re.fullmatch(r"[a-zA-Z0-9_-]+", video):
                            raise ValueError("Invalid video ID")
                        frame = int(record["keyframe_id"])
                        name = f"{frame:06d}.webp"
                        image = f"{upper}/{video}/{name}"
                        stamp = float(record["timestamp_sec"])
                        raw = dict(media_source="s3", dataset=dataset, collection=dataset, frame_idx=int(record["frame_idx"]),
                                   fps=float(record["fps"]))
                        row = dict(**raw, raw=raw, id=f"{dataset}:{video}/{name}", video_id=video,
                                   frame_id=frame, keyframe_id=str(frame), frame_name=name,
                                   timestamp=stamp, timestamp_sec=stamp, image_rel_path=image,
                                   image_url="/api/media/keyframes/" + image, video_url=f"/api/media/videos/{upper}/{video}.mp4",
                                   video_rel_path=f"{upper}/{video}.mp4", map_url="", mock=True,
                                   synthetic_timing=False, caption="S3 · mock ranking")
                        self.frames[dataset].append(row)
                        self.by_id[row["id"]] = row
                        self.lookup[dataset, video, frame] = row
                        key = (dataset, video)
                        if key not in self.by_video:
                            loaded_videos.append(video)
                        self.by_video.setdefault(key, []).append(row)
                if not loaded_videos or (len(self.checkpoints) == 1 and self.video_ids_filter.difference(self.video_ids(dataset))):
                    raise ValueError(f"Selected videos missing from S3 checkpoint: {checkpoint}")
                labels = set()
                ds_doc_keys = []
                for video in loaded_videos:
                    rows = self.by_video[dataset, video]
                    rows.sort(key=lambda row: row["frame_id"])
                    path = f"data/objects/{upper}/{video}.json"
                    if path not in archive.NameToInfo:
                        continue
                    docs = json.loads(archive.read(path))
                    for row in rows:
                        frame = row["frame_id"]
                        doc = docs[f"{frame:06d}"]
                        self.documents[dataset, video, frame] = doc
                        ds_doc_keys.append((dataset, video, frame))
                        for obj in doc["objects"]:
                            labels.add(obj["label"])
                sorted_labels = sorted(labels)
                for key in ds_doc_keys:
                    self.documents[key].setdefault("processed_labels", sorted_labels)

    def capabilities(self):
        result = super().capabilities()
        for spec in result["datasets"]:
            spec["visual_only"] = self.visual_only_map.get(spec["key"], False)
        return {**result, "media_source": "s3", "checkpoint": self.checkpoint}

    def search(self, dataset, query, *args, **kwargs):
        label = query.removeprefix("mock:masks:").strip() if query.startswith("mock:masks:") else ""
        result = super().search(dataset, query, *args, **kwargs)
        for row in result["results"]:
            self.annotate(row, label)
            for child in row.get("matched_sequence", []):
                self.annotate(child, label)
        return result

    def annotate(self, row, label=""):
        dataset = row.get("dataset", self.dataset)
        doc = self.documents.get((dataset, row["video_id"], row["frame_id"]))
        if not doc:
            return
        objects = [obj for obj in doc["objects"] if obj.get("bbox") and (not label or obj["label"] == label)]
        if objects:
            row["mask_annotations"] = dict(image_size=doc["image_size"], objects=objects, mock=True)

    def reference(self, row):
        try:
            dataset = row.get("dataset", self.dataset)
            return self.lookup[dataset, str(row["video_id"]), int(row["frame_id"])]
        except (KeyError, ValueError, TypeError):
            pass
        raise HTTPException(422, "Unknown S3 candidate")

    def image(self, row):
        return self.media.download("keyframes/" + self.reference(row)["image_rel_path"])

    def image_content(self, row):
        encoded = base64.b64encode(self.image(row)).decode()
        return {"type": "inputImage", "imageUrl": "data:image/webp;base64," + encoded}

    def rerank(self, query, rows):
        def score(row):
            digest = hashlib.sha256(query.encode() + self.image(row)).digest()
            return dict(row, rerank_score=int.from_bytes(digest[:4], "big") / 2**32,
                        rerank_status="completed")
        with ThreadPoolExecutor(max_workers=16) as pool:
            ordered = sorted(pool.map(score, rows), key=lambda row: -row["rerank_score"])
        return [dict(row, rank=i) for i, row in enumerate(ordered, 1)]
