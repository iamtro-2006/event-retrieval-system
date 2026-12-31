"""Private S3 media. Resolve only indexed identities, never arbitrary object keys."""
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import re
import shutil
import subprocess
from threading import Lock
import time
from zlib import crc32

from botocore.exceptions import BotoCoreError, ClientError
from fastapi import APIRouter, Body, HTTPException, Request
from fastapi.responses import RedirectResponse, Response, StreamingResponse

from src.s3_storage import storage_client

router = APIRouter()
_media = None


def configure_media(bucket, session, workers=48, chunk=32):
    global _media
    if _media:
        _media.close()
    _media = Media(bucket, session, workers, chunk)


class Media:
    def __init__(self, bucket, session, workers=48, chunk=32):
        if not 1 <= workers <= 128 or not 1 <= chunk <= 128:
            raise ValueError("Invalid S3 concurrency or scoring chunk")
        self.bucket = bucket
        self.chunk = chunk
        self.pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="s3")
        self.clients = [storage_client(session, style, dual)
                        for style in ("virtual", "path") for dual in (False, True)]
        self.client = self.clients[0]
        self.lock = Lock()
        self.urls = OrderedDict()
        self.cache = OrderedDict()
        self.size = 0

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)
        for client in self.clients:
            client.close()

    def sign(self, path):
        with self.lock:
            cached = self.urls.get(path)
            if cached and cached[0] > time.monotonic():
                self.urls.move_to_end(path)
                return cached[1]
        # Stable distribution across the four regional endpoints, including dualstack.
        client = self.clients[crc32(path.encode()) % len(self.clients)] if path.endswith(".webp") else self.client
        url = client.generate_presigned_url("get_object", Params={"Bucket": self.bucket, "Key": path}, ExpiresIn=3600)
        with self.lock:
            self.urls[path] = (time.monotonic() + 900, url)
            if len(self.urls) > 4096:
                self.urls.popitem(last=False)
        return url

    def download(self, path):
        with self.lock:
            if path in self.cache:
                self.cache.move_to_end(path)
                return self.cache[path]
        with self.client.get_object(Bucket=self.bucket, Key=path)["Body"] as stream:
            data = stream.read()
        if data[:4] != b"RIFF" or data[8:12] != b"WEBP":
            raise ValueError(f"Invalid WebP: {path}")
        with self.lock:
            if path not in self.cache:
                self.cache[path] = data
                self.size += len(data)
                while self.size > 128 * 1024**2:
                    self.size -= len(self.cache.popitem(last=False)[1])
        return data

    def batches(self, dataset, rows):
        jobs = {}
        try:
            for i, row in enumerate(rows):
                path = frame_path(dataset, str(row["video_id"]), int(row["keyframe_id"]))
                jobs[self.pool.submit(self.download, path)] = i
            indices, buffers = [], []
            for job in as_completed(jobs):
                indices.append(jobs[job])
                buffers.append(job.result())
                if len(indices) == self.chunk:
                    yield indices, buffers
                    indices, buffers = [], []
            if indices:
                yield indices, buffers
        finally:
            for job in jobs:
                job.cancel()

    def clip(self, dataset, video, start_sec, duration_sec, output_path, *, max_width=640, fps=2.0, timeout=45):
        if dataset not in ("v3c", "lhe", "mvk") or not re.fullmatch(r"[a-zA-Z0-9_-]+", str(video)):
            raise ValueError("Invalid video identity")
        key = f"videos/{dataset.upper()}/{video}.mp4"
        return extract_video_clip(
            self.sign(key), start_sec, duration_sec, output_path,
            max_width=max_width, fps=fps, timeout=timeout,
        )


def extract_video_clip(source_url, start_sec, duration_sec, output_path, *, max_width=640, fps=2.0, timeout=45):
    """Extract a small H.264 clip using HTTP Range seeking (-ss before -i)."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is not available on this host")
    start = max(0.0, float(start_sec))
    duration = float(duration_sec)
    if not 1.0 <= duration <= 60.0:
        raise ValueError("Clip duration must be between 1 and 60 seconds")
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel", "error",
        "-ss", f"{start:.2f}",
        "-i", str(source_url),
        "-t", f"{duration:.2f}",
        "-vf", f"scale='min({int(max_width)},iw)':-2",
        "-r", f"{float(fps):.2f}",
        "-c:v", "libx264",
        "-preset", "ultrafast",
        "-crf", "32",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        "-an",
        "-y",
        str(output_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    if proc.returncode != 0:
        detail = (proc.stderr or "").strip()[-400:]
        raise RuntimeError(f"ffmpeg failed ({proc.returncode}): {detail}")
    from pathlib import Path
    out = Path(output_path)
    if not out.is_file() or out.stat().st_size == 0:
        raise RuntimeError("ffmpeg produced an empty clip")
    return out


def frame_path(dataset, video, frame):
    if dataset not in ("v3c", "lhe", "mvk") or not re.fullmatch(r"[a-zA-Z0-9_-]+", video) or frame < 0:
        raise ValueError("Invalid frame identity")
    return f"keyframes/{dataset.upper()}/{video}/{frame:06d}.webp"


def bind_media(app, systems):
    if _media is None:
        raise RuntimeError("Configure S3 media before starting the host")
    app.state.s3_media = _media
    app.state.media_videos = {}
    for dataset, system in systems.items():
        if system is not None:
            app.state.media_videos[dataset] = set(system.orchestrator.index.metadata["video_id"].astype(str).unique())
        if system is not None and system.reranker is not None:
            system.reranker.media = _media
            system.reranker.dataset = dataset


def resolve(request, dataset, video, frame=None):
    media = getattr(request.app.state, "s3_media", None)
    system = getattr(request.app.state, "retrieval_systems", {}).get(dataset)
    if getattr(request.app.state, "mock", False) and media:
        catalog = request.app.state.catalog
        if (dataset, video) not in catalog.by_video or (
            frame is not None
            and (dataset, video, frame) not in catalog.lookup
            and (video, frame) not in catalog.lookup
        ):
            raise HTTPException(404, "Unknown media")
        return media, frame_path(dataset, video, frame) if frame is not None else f"videos/{dataset.upper()}/{video}.mp4"
    if not media or not system or not re.fullmatch(r"[a-zA-Z0-9_-]+", video):
        raise HTTPException(404, "Unknown dataset or video")
    index = system.orchestrator.index
    if frame is None:
        if video not in request.app.state.media_videos[dataset]:
            raise HTTPException(404, "Unknown video")
        return media, f"videos/{dataset.upper()}/{video}.mp4"
    if frame < 0 or index.metadata_row_for_ocr_hit(video, str(frame)) is None:
        raise HTTPException(404, "Unknown keyframe")
    return media, frame_path(dataset, video, frame)


@router.post("/api/media/keyframes")
async def signed_images(request: Request, paths: list[str] = Body(min_length=1, max_length=128)):
    jobs = []
    for path in paths:
        match = re.fullmatch(r"keyframes/(V3C|LHE|MVK)/([\w-]+)/([0-9]{1,9})\.webp", path)
        if not match:
            raise HTTPException(422, "Invalid keyframe")
        jobs.append(resolve(request, match[1].lower(), match[2], int(match[3])))

    def stream():
        # Preserve rank, yield the first URLs before signing the rest.
        for i, (media, key) in enumerate(jobs):
            yield json.dumps([i, media.sign(key)]) + "\n"

    return StreamingResponse(stream(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


@router.get("/api/media/keyframes/{dataset}/{video}/{frame}.webp")
@router.get("/api/media/videos/{dataset}/{video}.mp4")
@router.get("/api/media/videos/{dataset}/{video}.mov")
@router.get("/api/media/videos/{dataset}/{video}.mkv")
@router.get("/api/media/videos/{dataset}/{video}.avi")
@router.get("/api/media/videos/{dataset}/{video}.webm")
@router.get("/api/media/videos/{dataset}/{video}.m4v")
def redirect_media(request: Request, dataset: str, video: str, frame: int | None = None, signed: bool = False):
    media, path = resolve(request, dataset.lower(), video, frame)
    try:
        if signed:
            from fastapi.responses import JSONResponse
            return JSONResponse({"url": media.sign(path)}, headers={"Cache-Control": "no-store"})
        return RedirectResponse(media.sign(path), headers={"Cache-Control": "no-store"})
    except (BotoCoreError, ClientError):
        raise HTTPException(502, "Cannot resolve S3 media") from None


@router.get("/api/media/reference/{dataset}/{video}/{frame}.webp")
def reference(request: Request, dataset: str, video: str, frame: int):
    media, path = resolve(request, dataset.lower(), video, frame)
    try:
        return Response(media.download(path), media_type="image/webp", headers={"Cache-Control": "private, no-store"})
    except (BotoCoreError, ClientError, ValueError):
        raise HTTPException(502, "Cannot retrieve S3 keyframe") from None
