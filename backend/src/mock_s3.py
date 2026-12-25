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
        self.checkpoint = os.environ["MOCK_S3_CHECKPOINT"]
        match = re.fullmatch(r"backend/(V3C|LHE|MVK)/([^/]+\.zip)", self.checkpoint)
        if not match:
            raise ValueError("Invalid S3 checkpoint")
        self.upper = match[1]
        self.dataset = self.upper.lower()
        super().__init__(root, [self.dataset], video_ids)
        bucket = os.environ["S3_BUCKET"].strip()
        self.media = Media(bucket, storage_session(os.getenv("AWS_REGION", "ap-south-1")))
        self.documents = {}
        self.lookup = {}

    def archive(self):
        client = self.media.client
        info = client.head_object(Bucket=self.media.bucket, Key=self.checkpoint)
        self.root.mkdir(parents=True, exist_ok=True)
        name = hashlib.sha256(f"{self.media.bucket}/{self.checkpoint}/{info['ETag']}".encode()).hexdigest()
        target = self.root / f"{name}.zip"
        if not target.exists() or target.stat().st_size != info["ContentLength"]:
            client.download_file(self.media.bucket, self.checkpoint, str(target))
        return target

    def load(self):
        with zipfile.ZipFile(self.archive()) as archive:
            manifest = json.loads(archive.read("data/backend_bundle.json")) if "data/backend_bundle.json" in archive.NameToInfo else {}
            self.visual_only = self.dataset in manifest.get("visual_only", [])
            metadata, = (p for p in archive.namelist() if p.endswith(f"/keyframe/{self.upper}_vllm/metadata.csv"))
            with archive.open(metadata) as stream:
                for record in csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig")):
                    video = record["video_id"]
                    if self.video_ids_filter and video not in self.video_ids_filter:
                        continue
                    if not re.fullmatch(r"[a-zA-Z0-9_-]+", video):
                        raise ValueError("Invalid video ID")
                    frame = int(record["keyframe_id"])
                    name = f"{frame:06d}.webp"
                    image = f"{self.upper}/{video}/{name}"
                    stamp = float(record["timestamp_sec"])
                    raw = dict(media_source="s3", dataset=self.dataset, collection=self.dataset, frame_idx=int(record["frame_idx"]),
                               fps=float(record["fps"]))
                    row = dict(**raw, raw=raw, id=f"{self.dataset}:{video}/{name}", video_id=video,
                               frame_id=frame, keyframe_id=str(frame), frame_name=name,
                               timestamp=stamp, timestamp_sec=stamp, image_rel_path=image,
                               image_url="/api/media/keyframes/" + image, video_url=f"/api/media/videos/{self.upper}/{video}.mp4",
                               video_rel_path=f"{self.upper}/{video}.mp4", map_url="", mock=True,
                               synthetic_timing=False, caption="S3 · mock ranking")
                    self.frames[self.dataset].append(row)
                    self.by_id[row["id"]] = row
                    self.lookup[video, frame] = row
                    self.by_video.setdefault((self.dataset, video), []).append(row)
            if not self.lookup or self.video_ids_filter.difference(self.video_ids(self.dataset)):
                raise ValueError("Selected videos missing from S3 checkpoint")
            for (_, video), rows in self.by_video.items():
                rows.sort(key=lambda row: row["frame_id"])
                path = f"data/objects/{self.upper}/{video}.json"
                if path not in archive.NameToInfo:
                    continue
                docs = json.loads(archive.read(path))
                for row in rows:
                    frame = row["frame_id"]
                    doc = docs[f"{frame:06d}"]
                    self.documents[video, frame] = doc
        labels = sorted({obj["label"] for doc in self.documents.values() for obj in doc["objects"]})
        for doc in self.documents.values():
            doc.setdefault("processed_labels", labels)

    def capabilities(self):
        result = super().capabilities()
        for spec in result["datasets"]:
            spec["visual_only"] = self.visual_only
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
        doc = self.documents.get((row["video_id"], row["frame_id"]))
        if not doc:
            return
        objects = [obj for obj in doc["objects"] if obj.get("bbox") and (not label or obj["label"] == label)]
        if objects:
            row["mask_annotations"] = dict(image_size=doc["image_size"], objects=objects, mock=True)

    def reference(self, row):
        try:
            if row.get("dataset", self.dataset) == self.dataset:
                return self.lookup[str(row["video_id"]), int(row["frame_id"])]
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
