"""Private checkpoint media. Keys are derived from indexed IDs, never client URLs."""
import asyncio
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import logging
import random
import re
from threading import Lock, Thread
import time

import httpx
from fastapi import APIRouter, Body, HTTPException, Request
from fastapi.responses import RedirectResponse, StreamingResponse

router = APIRouter()
_media = None


def configure_media(bucket, token, workers=128, chunk=32):
    global _media
    if not token or not re.fullmatch(r"[\w.-]+/[\w.-]+", bucket):
        raise ValueError("Invalid private HF bucket or missing credentials")
    if not 1 <= workers <= 128 or not 1 <= chunk <= 128:
        raise ValueError("Invalid HF concurrency or scoring chunk")
    if _media:
        _media.close()
    _media = Media(bucket, token, workers, chunk)


class Media:
    def __init__(self, bucket, token, workers, chunk):
        self.chunk = chunk
        self.pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="hf")
        self.client = httpx.Client(
            base_url=f"https://huggingface.co/buckets/{bucket}/resolve/",
            headers={"Authorization": f"Bearer {token}"}, http2=True, timeout=30,
            limits=httpx.Limits(max_connections=workers, max_keepalive_connections=workers, keepalive_expiry=60),
        )
        # Keep a single curl connection pool across sync rerank requests.
        from curl_cffi.const import CurlHttpVersion
        from curl_cffi.requests import AsyncSession

        self.loop = asyncio.new_event_loop()
        self.cdn = AsyncSession(
            loop=self.loop, max_clients=workers, http_version=CurlHttpVersion.V2_0,
            timeout=30, allow_redirects=True,
        )
        self.slots = asyncio.Semaphore(workers)
        self.thread = Thread(target=self.loop.run_forever, name="hf-cdn", daemon=True)
        self.thread.start()
        self.lock = Lock()
        self.urls = OrderedDict()
        self.cache = OrderedDict()
        self.size = 0

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.client.close()
        try:
            asyncio.run_coroutine_threadsafe(self.cdn.close(), self.loop).result()
        finally:
            self.loop.call_soon_threadsafe(self.loop.stop)
            self.thread.join()
            self.loop.close()

    def sign(self, path):
        with self.lock:
            cached = self.urls.get(path)
            if cached and cached[0] > time.time():
                self.urls.move_to_end(path)
                return cached[1]
        try:
            with self.client.stream("GET", path, follow_redirects=False) as r:
                if not r.is_redirect:
                    raise RuntimeError(f"HF resolve returned HTTP {r.status_code}")
                url = r.next_request.url
                if url.scheme != "https" or not url.host.endswith(".hf.co"):
                    raise RuntimeError("Unexpected HF redirect")
                expires = url.params.get("Expires", "")
                if expires.isdecimal():
                    with self.lock:
                        self.urls[path] = (min(time.time() + 900, int(expires) - 60), str(url))
                        if len(self.urls) > 4096:
                            self.urls.popitem(last=False)
                return str(url)
        except httpx.HTTPError as exc:
            raise RuntimeError(f"HF resolve failed ({type(exc).__name__})") from None

    def batches(self, dataset, rows):
        jobs = {}
        try:
            for i, row in enumerate(rows):
                path = frame_path(dataset, str(row["video_id"]), int(row["keyframe_id"]))
                jobs[asyncio.run_coroutine_threadsafe(self.download(path), self.loop)] = i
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

    async def download(self, path):
        from curl_cffi.requests import RequestsError

        with self.lock:
            if path in self.cache:
                self.cache.move_to_end(path)
                return self.cache[path]
        for attempt in range(4):
            if attempt:
                await asyncio.sleep(random.uniform(.15, .35) * 2 ** (attempt - 1))
            try:
                # Only the trusted Hub URL gets credentials. libcurl strips Authorization
                # when following redirects to a different host (UNRESTRICTED_AUTH off).
                url = str(self.client.base_url) + path
                async with self.slots:
                    r = await self.cdn.get(
                        url, headers={"Authorization": self.client.headers["Authorization"]},
                        allow_redirects=True,
                    )
                if r.status_code == 200 and r.content[:4] == b"RIFF" and r.content[8:12] == b"WEBP":
                    with self.lock:
                        if path not in self.cache:
                            self.cache[path] = r.content
                            self.size += len(r.content)
                            while self.size > 128 * 1024**2:
                                self.size -= len(self.cache.popitem(last=False)[1])
                    return r.content
                reason = f"HF download HTTP {r.status_code}, {len(r.content)} bytes"
            except RequestsError as exc:
                reason = f"HF download {type(exc).__name__} (curl {exc.code})"
            if attempt == 0:
                logging.getLogger(__name__).warning("Retry HF keyframe %s | %s", path, reason)
        raise RuntimeError(f"Cannot retrieve HF keyframe {path} after 4 attempts | {reason}")


def frame_path(dataset, video, frame):
    if dataset not in ("v3c", "lhe", "mvk") or not re.fullmatch(r"[a-zA-Z0-9_-]+", video) or frame < 0:
        raise ValueError("Invalid frame identity")
    return f"keyframes/{dataset.upper()}/{video}/{frame:06d}.webp"


def bind_media(app, systems):
    if _media is None:
        raise RuntimeError("Configure HF media before starting the host")
    app.state.hf_media = _media
    app.state.hf_videos = {}
    for dataset, system in systems.items():
        if system is not None:
            app.state.hf_videos[dataset] = set(system.orchestrator.index.metadata["video_id"].astype(str).unique())
        if system is not None and system.reranker is not None:
            system.reranker.media = _media
            system.reranker.dataset = dataset


def resolve(request, dataset, video, frame=None):
    media = getattr(request.app.state, "hf_media", None)
    system = getattr(request.app.state, "retrieval_systems", {}).get(dataset)
    if not media or not system or not re.fullmatch(r"[a-zA-Z0-9_-]+", video):
        raise HTTPException(404, "Unknown dataset or video")
    index = system.orchestrator.index
    if frame is None:
        if video not in request.app.state.hf_videos[dataset]:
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

    async def sign(i, media, path):
        try:
            return i, await asyncio.wrap_future(media.pool.submit(media.sign, path))
        except RuntimeError:
            return i, None

    async def stream():
        tasks = [asyncio.create_task(sign(i, *job)) for i, job in enumerate(jobs)]
        try:
            for task in asyncio.as_completed(tasks):
                yield json.dumps(await task) + "\n"
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    return StreamingResponse(stream(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


@router.get("/api/media/keyframes/{dataset}/{video}/{frame}.webp")
@router.get("/api/media/videos/{dataset}/{video}.mp4")
def redirect_media(request: Request, dataset: str, video: str, frame: int | None = None, signed: bool = False):
    media, path = resolve(request, dataset.lower(), video, frame)
    try:
        if signed:
            from fastapi.responses import JSONResponse
            return JSONResponse({"url": media.sign(path)}, headers={"Cache-Control": "no-store"})
        return RedirectResponse(media.sign(path), headers={"Cache-Control": "no-store"})
    except RuntimeError:
        raise HTTPException(502, "Cannot resolve HF media") from None
