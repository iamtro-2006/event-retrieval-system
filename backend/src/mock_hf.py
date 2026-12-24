"""HF-only media adapter for the standalone mock. No local dataset fallback."""
import asyncio
import base64
from collections import OrderedDict
import csv
import hashlib
import io
import json
import os
import re
import time
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
from fastapi import Body, HTTPException, Request, Response
from fastapi.responses import StreamingResponse
from PIL import Image

from src.mock_tools import MockCatalog
from src.retrieval.objects import configure_mask_bucket, packed_png


class BucketCatalog(MockCatalog):
    hf = True

    def __init__(self, root, video_ids):
        super().__init__(root, ["v3c"], video_ids)
        self.bucket = os.environ["HF_BUCKET"].strip()
        self.checkpoint = os.environ["MOCK_HF_CHECKPOINT"]
        if not re.fullmatch(r"[\w.-]+/[\w.-]+", self.bucket) or not re.fullmatch(
            r"backend/V3C/\d+-\d+\.zip", self.checkpoint
        ):
            raise ValueError("Invalid bucket or V3C checkpoint")
        token_path = Path(os.getenv("HF_TOKEN_PATH", Path.home() / ".cache/huggingface/token"))
        token = os.getenv("HF_TOKEN", "").strip() or token_path.read_text().strip()
        if not token:
            raise ValueError("Set HF_TOKEN in backend/.env")
        self.client = httpx.Client(
            base_url=f"https://huggingface.co/buckets/{self.bucket}/resolve/",
            headers={"Authorization": f"Bearer {token}"}, timeout=60, follow_redirects=True,
        )
        self.resolver = httpx.AsyncClient(
            base_url=self.client.base_url, http2=True, timeout=30,
            headers={"Authorization": f"Bearer {token}"},
            limits=httpx.Limits(max_connections=128, max_keepalive_connections=128, keepalive_expiry=60),
        )
        self.resolve_slots = asyncio.Semaphore(128)
        self.signed_urls = OrderedDict()
        self.resolving = {}
        self.warmup = None
        self.next_warmup = 0
        self.cdn_origin = None
        configure_mask_bucket(self.bucket, token)
        self.remote_only = root / uuid.uuid4().hex
        self.documents = {}
        self.lookup = {}

    async def signed_image(self, path):
        cached = self.signed_urls.get(path)
        if cached and cached[0] > time.time():
            self.signed_urls.move_to_end(path)
            return cached[1]
        task = self.resolving.get(path)
        if task is None:
            task = asyncio.create_task(self._resolve_image(path))
            self.resolving[path] = task
            task.add_done_callback(lambda _: self.resolving.pop(path, None))
        return await asyncio.shield(task)

    async def _resolve_image(self, path):
        async with self.resolve_slots:
            try:
                async with self.resolver.stream("GET", path, follow_redirects=False) as response:
                    if response.is_redirect:
                        url = response.next_request.url
                        if url.scheme == "https" and url.host.endswith(".hf.co"):
                            self.cdn_origin = f"https://{url.host}"
                            expiry = url.params.get("Expires", "")
                            if expiry.isdecimal():
                                # Keep private URLs in server RAM only, well within signature validity.
                                until = min(time.time() + 900, int(expiry) - 60)
                                self.signed_urls[path] = (until, str(url))
                                self.signed_urls.move_to_end(path)
                                if len(self.signed_urls) > 2048:
                                    self.signed_urls.popitem(last=False)
                            return str(url)
            except httpx.HTTPError:
                pass
        return None

    async def warm_urls(self):
        # Leave half the resolver capacity free for interactive requests.
        paths = [row["image_url"].lstrip("/") for row in self.lookup.values()]
        for offset in range(0, len(paths), 64):
            await asyncio.gather(*(self.signed_image(p) for p in paths[offset:offset + 64]))

    async def prepare_cdn(self):
        # Warming an entire collection only makes sense for the small mock sample.
        if 0 < len(self.lookup) <= 512 and time.monotonic() >= self.next_warmup:
            if self.warmup is None or self.warmup.done():
                self.next_warmup = time.monotonic() + 600
                self.warmup = asyncio.create_task(self.warm_urls())
        if not self.cdn_origin and self.lookup:
            first = next(iter(self.lookup.values()))
            await self.signed_image(first["image_url"].lstrip("/"))
        return {"origin": self.cdn_origin}

    async def close(self):
        tasks = list(self.resolving.values())
        if self.warmup:
            tasks.append(self.warmup)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await self.resolver.aclose()
        self.client.close()

    def archive(self):
        self.root.mkdir(parents=True, exist_ok=True)
        with self.client.stream("GET", self.checkpoint, follow_redirects=False) as info:
            if not info.is_redirect:
                raise RuntimeError(f"HF checkpoint unavailable ({info.status_code})")
            digest = info.headers["x-xet-hash"]
            size = int(info.headers["x-linked-size"])
        if not re.fullmatch("[a-f0-9]{64}", digest):
            raise ValueError("Invalid HF checkpoint hash")
        path = self.root / f"{digest}.zip"
        if not path.exists() or path.stat().st_size != size:
            temp = path.with_suffix(f".{uuid.uuid4().hex}.part")
            try:
                with self.client.stream("GET", self.checkpoint) as response:
                    if response.status_code != 200:
                        raise RuntimeError(f"HF checkpoint HTTP {response.status_code}")
                    with temp.open("wb") as output:
                        for chunk in response.iter_bytes():
                            output.write(chunk)
                if temp.stat().st_size != size or not zipfile.is_zipfile(temp):
                    raise ValueError("Incomplete HF checkpoint")
                temp.replace(path)
            finally:
                temp.unlink(missing_ok=True)
        return path

    def load(self):
        with zipfile.ZipFile(self.archive()) as archive:
            metadata, = (p for p in archive.namelist() if p.endswith("/keyframe/V3C_vllm/metadata.csv"))
            with archive.open(metadata) as stream:
                for record in csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig")):
                    video = record["video_id"]
                    if self.video_ids_filter and video not in self.video_ids_filter:
                        continue
                    if not video.isdigit():
                        raise ValueError("Invalid V3C video ID")
                    frame = int(record["keyframe_id"])
                    name = f"{frame:06d}.webp"
                    image = f"V3C/{video}/{name}"
                    stamp = float(record["timestamp_sec"])
                    raw = dict(media_source="hf", dataset="v3c", collection="v3c", frame_idx=int(record["frame_idx"]),
                               fps=float(record["fps"]))
                    row = dict(**raw, raw=raw, id=f"v3c:{video}/{name}", video_id=video,
                               frame_id=frame, keyframe_id=str(frame), frame_name=name,
                               timestamp=stamp, timestamp_sec=stamp, image_rel_path=image,
                               image_url="/keyframes/" + image, video_url=f"/videos/V3C/{video}.mp4",
                               video_rel_path=f"V3C/{video}.mp4", map_url="", mock=True,
                               synthetic_timing=False, caption="HF · mock ranking")
                    self.frames["v3c"].append(row)
                    self.by_id[row["id"]] = row
                    self.lookup[video, frame] = row
                    self.by_video.setdefault(("v3c", video), []).append(row)
            if not self.lookup or self.video_ids_filter.difference(self.video_ids("v3c")):
                raise ValueError("Selected videos missing from HF checkpoint")
            for (_, video), rows in self.by_video.items():
                rows.sort(key=lambda row: row["frame_id"])
                docs = json.loads(archive.read(f"data/objects/V3C/{video}.json"))
                for row in rows:
                    frame = row["frame_id"]
                    doc = docs[f"{frame:06d}"]
                    for obj in doc["objects"]:
                        if obj.get("mask_index") is not None:
                            obj["mask_url"] = f"/masks/V3C/{video}/{frame:06d}/{obj['id']}.png"
                    self.documents[video, frame] = doc
        labels = sorted({obj["label"] for doc in self.documents.values() for obj in doc["objects"]})
        for doc in self.documents.values():
            doc.setdefault("processed_labels", labels)

    def capabilities(self):
        return {**super().capabilities(), "media_source": "hf", "checkpoint": self.checkpoint}

    def search(self, dataset, query, *args, **kwargs):
        label = query.removeprefix("mock:masks:").strip() if query.startswith("mock:masks:") else ""
        result = super().search(dataset, query, *args, **kwargs)
        for row in result["results"]:
            self.annotate(row, label)
            for child in row.get("matched_sequence", []):
                self.annotate(child, label)
        return result

    def annotate(self, row, label=""):
        doc = self.documents[row["video_id"], row["frame_id"]]
        objects = [obj for obj in doc["objects"] if obj.get("mask_url") and (not label or obj["label"] == label)]
        if objects:
            row["mask_annotations"] = dict(image_size=doc["image_size"], objects=objects, mock=True)

    def reference(self, row):
        try:
            if row.get("dataset", "v3c") == "v3c":
                return self.lookup[str(row["video_id"]), int(row["frame_id"])]
        except (KeyError, ValueError, TypeError):
            pass
        raise HTTPException(422, "Unknown HF candidate")

    def image(self, row):
        path = self.reference(row)["image_rel_path"]
        response = self.client.get("keyframes/" + path)
        if response.status_code != 200:
            raise HTTPException(502, f"HF image {path} HTTP {response.status_code}")
        with Image.open(io.BytesIO(response.content)) as image:
            image.load()
        return response.content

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


def register_media(app):
    @app.post("/api/mock/keyframes/warm")
    async def warm_keyframes(request: Request):
        return await request.app.state.catalog.prepare_cdn()

    @app.post("/api/mock/keyframes")
    async def resolve_frames(request: Request, paths: list[str] = Body(min_length=1, max_length=128)):
        catalog = request.app.state.catalog
        for path in paths:
            match = re.fullmatch(r"keyframes/V3C/([0-9]{5})/([0-9]{6})[.]webp", path)
            if not match or (match[1], int(match[2])) not in catalog.lookup:
                raise HTTPException(404, "Unknown HF frame")
        if "application/x-ndjson" in request.headers.get("accept", ""):
            async def resolve_one(index, path):
                return index, await catalog.signed_image(path)

            async def stream():
                tasks = [asyncio.create_task(resolve_one(i, path)) for i, path in enumerate(paths)]
                try:
                    for item in asyncio.as_completed(tasks):
                        yield json.dumps(await item) + "\n"
                finally:
                    for task in tasks:
                        task.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)

            return StreamingResponse(stream(), media_type="application/x-ndjson",
                                     headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})
        urls = await asyncio.gather(*(catalog.signed_image(path) for path in paths))
        return Response(json.dumps(urls), media_type="application/json", headers={"Cache-Control": "no-store"})

    @app.get("/keyframes/V3C/{video}/{frame}.webp")
    @app.get("/keyframes/V3C/{video}/{frame}.jpg", include_in_schema=False)
    def keyframe(request: Request, video: str, frame: int):
        catalog = request.app.state.catalog
        row = catalog.lookup.get((video, frame))
        if not row:
            raise HTTPException(404, "Unknown HF frame")
        return Response(catalog.image(row), media_type="image/webp",
                        headers={"Cache-Control": "private, max-age=600"})

    @app.get("/videos/V3C/{video}.mp4")
    def play(request: Request, video: str):
        catalog = request.app.state.catalog
        if ("v3c", video) not in catalog.by_video:
            raise HTTPException(404, "Unknown HF video")
        headers = {"Range": request.headers["range"]} if "range" in request.headers else {}
        client = catalog.client
        response = client.send(client.build_request("GET", f"videos/V3C/{video}.mp4", headers=headers), stream=True)
        forwarded = {k: response.headers[k] for k in ("content-range", "content-length", "accept-ranges")
                     if k in response.headers}
        if response.status_code not in (200, 206):
            response.close()
            raise HTTPException(416 if response.status_code == 416 else 502, "HF video unavailable")
        from starlette.background import BackgroundTask
        return StreamingResponse(response.iter_bytes(), status_code=response.status_code, headers=forwarded,
                                 media_type="video/mp4", background=BackgroundTask(response.close))

    @app.get("/masks/V3C/{video}/{frame}/{instance}.png")
    def mask(request: Request, video: str, frame: int, instance: int):
        catalog = request.app.state.catalog
        doc = catalog.documents.get((video, frame), {})
        obj = next((o for o in doc.get("objects", []) if o["id"] == instance and o.get("mask_url")), None)
        if not obj:
            raise HTTPException(404, "Unknown mask")
        try:
            png = packed_png(catalog.remote_only, "V3C", video, frame, instance,
                             obj["mask_index"], doc["image_size"])
        except (ValueError, RuntimeError, OSError, httpx.HTTPError) as exc:
            raise HTTPException(502, "HF mask unavailable or inconsistent") from exc
        return Response(png, media_type="image/png", headers={"Cache-Control": "private, max-age=600"})
