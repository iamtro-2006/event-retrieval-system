"""Standalone local mock backend + Codex tool playground.

Run from backend: python -m uvicorn mock_server:app --host 127.0.0.1 --port 8001
Install requirements-mock.txt. Set MOCK_DRES_LIVE=1 to use the real DRES
and God Mode routers while retrieval stays local to the mock catalog.
"""
from __future__ import annotations

import asyncio
import json
import os
import time
import uuid
from contextlib import aclosing, asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

from fastapi import APIRouter, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.antigravity_bridge import antigravity_status, ensure_agy_server, stream_antigravity
from src.mock_tools import DATASETS, MODEL, MODES, MockCatalog, MockTools
from src.mock_workers import stream_parallel
from src.api.legacy.dres_client import build_submission_payload, validate_submission_task
from src.api.legacy.video_keyframes import build_video_keyframes
from src.api.schemas.dres import (
    DresAnswerRequest,
    DresCurrentTaskRequest,
    DresEvaluationsRequest,
    DresLoginRequest,
    DresSubmitRequest,
)

ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = Path(os.environ.get("MOCK_DATA_ROOT", str(ROOT / "data"))).resolve()
S3_MODE = os.getenv("MOCK_MEDIA_SOURCE") == "s3"
if S3_MODE:
    DATA_ROOT = Path(os.getenv("LOCALAPPDATA", Path.home() / ".cache")) / "ers-s3-mock"
STATE_ROOT = DATA_ROOT / "mock-state"
os.environ.setdefault('SEARCH_STATE_ROOT', str(STATE_ROOT))
Dataset = Literal["v3c", "lhe", "mvk"]


@asynccontextmanager
async def lifespan(app):
    datasets = [value.strip().lower() for value in os.environ.get("MOCK_DATASETS", "").split(",") if value.strip()]
    video_ids = [value.strip() for value in os.environ.get("MOCK_VIDEO_IDS", "").split(",") if value.strip()]
    if S3_MODE:
        from src.mock_s3 import BucketCatalog
        app.state.catalog = BucketCatalog(DATA_ROOT, video_ids)
        app.state.s3_media = app.state.catalog.media
    else:
        app.state.catalog = MockCatalog(DATA_ROOT, datasets=datasets or None, video_ids=video_ids)
        app.state.review_media = app.state.catalog
    await asyncio.to_thread(app.state.catalog.load)
    from src.mock_plans import MockPlanSystem, execute_mock_plan
    from types import SimpleNamespace
    systems = await asyncio.to_thread(lambda: {
        dataset: MockPlanSystem(app.state.catalog, dataset)
        for dataset in app.state.catalog.datasets})
    def resources(dataset):
        if dataset not in systems:
            raise HTTPException(404, 'Dataset is not enabled in this mock')
        return systems[dataset], {'search': {'max_top_k': 500}}, SimpleNamespace(backend_dir=ROOT / 'backend')
    app.state.plan_resources = resources
    app.state.plan_executor = execute_mock_plan
    app.state.mock = True
    app.state.sessions = {}
    app.state.agent_slots = asyncio.Semaphore(2)
    app.state.worker_slots = asyncio.Semaphore(3)
    asyncio.create_task(ensure_agy_server(STATE_ROOT))
    try:
        yield
    finally:
        from src.antigravity_bridge import close_idle_sessions
        await close_idle_sessions()
        if S3_MODE:
            app.state.s3_media.close()


app = FastAPI(title="Dataset Mock + Antigravity Playground", lifespan=lifespan)
app.add_middleware(CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_origin_regex=r"http://(localhost|127\.0\.0\.1)(:\d+)?",
    allow_methods=["GET", "POST", "DELETE"], allow_headers=["content-type", "ngrok-skip-browser-warning"])
for directory, mount in (("keyframes", "/keyframes"), ("videos", "/videos"), ("map_keyframes", "/mapkeyframes"), ("masks", "/masks")):
    folder = DATA_ROOT / directory
    if not S3_MODE and folder.exists():
        app.mount(mount, StaticFiles(directory=folder), name=directory)


if S3_MODE:
    from src.api.s3_media import router as media_router
    app.include_router(media_router)


def catalog(request):
    return request.app.state.catalog


def public_data(data, request):
    """Make image/video URLs portable across FE origins and remove local paths."""
    if isinstance(data, list):
        return [public_data(value, request) for value in data]
    if not isinstance(data, dict):
        return data
    output = {}
    for key, value in data.items():
        if key == "keyframe_path":
            continue
        if key in {"image_url", "video_url", "map_url", "mask_url"} and isinstance(value, str) and value.startswith("/"):
            output[key] = str(request.base_url).rstrip("/") + value
        else:
            output[key] = public_data(value, request)
    return output


def bad_request(exc):
    raise HTTPException(422 if isinstance(exc, ValidationError) else 404, detail=str(exc)) from exc


@app.get("/health")
@app.get("/api/health")
def health(request: Request):
    return {"status": "ok", **catalog(request).capabilities(), "available_models": [MODEL],
            "ocr": {"available": True, "mock": True}, "asr": {"available": True, "mock": True}}


@app.get("/api/config")
def config(request: Request):
    return {"mock": True, "media_source": "s3" if S3_MODE else "local", "agent": {"available": True, "providers": ["demo", "antigravity"]},
            "datasets": {"default": catalog(request).datasets[0], "available": catalog(request).capabilities()["datasets"]},
            "search": {"default_top_k": 30, "max_top_k": 500, "candidate_multiplier": 4,
                       "available_modes": list(MODES), "default_model_key": MODEL},
            "model": {"key": MODEL, "name": "Mock Qwen retrieval", "device": "mock"},
            "available_models": [MODEL], "semantic_model_roles": {"local": MODEL, "global": MODEL},
            "translate": {"enabled_default": False},
            "ui": {"surrounding_radius": 5, "max_surrounding_radius": 10},
            "ocr": {"available": True}, "asr": {"available": True}}


@app.get("/api/search/models")
def models(dataset: Dataset):
    return {"models": [MODEL], "mock": True, "dataset": dataset}


@app.get("/api/video-ids")
def video_ids(request: Request, dataset: Dataset):
    return {"video_ids": catalog(request).video_ids(dataset), "mock": True}


@app.get("/api/color/palette")
def palette():
    return {"mock": True, "palette": {"red": "#ef4444", "orange": "#f97316", "yellow": "#eab308",
            "green": "#22c55e", "blue": "#3b82f6", "purple": "#a855f7", "white": "#ffffff", "black": "#000000"}}


class SearchPayload(BaseModel):
    # Legacy frontend sends extra tuning fields, intentionally ignored in mock.
    dataset: Dataset
    query: str = Field(default="Mock sample", max_length=4000)
    top_k: int = Field(default=30, ge=1, le=500)
    search_mode: Literal["semantic", "temporal", "ocr", "asr", "shot", "caption", "hierarchical", "auto", "fusion", "color", "similarity"] = "semantic"
    model_key: str | None = Field(default=None, max_length=200)
    video_ids: list[str] = Field(default_factory=list, max_length=10000)
    video_id: str | None = None
    frame_id: int = Field(default=0, ge=0)


def search_response(payload, request, mode=None):
    started = time.monotonic()
    delay_ms = max(0.0, float(os.getenv("MOCK_BACKEND_DELAY_MS", "0") or 0))
    if delay_ms > 0:
        time.sleep(delay_ms / 1000.0)
    result = catalog(request).search(payload.dataset, payload.query, mode or payload.search_mode,
                                      payload.top_k, payload.model_key or MODEL, payload.video_ids)
    result["latency_ms"] = round((time.monotonic() - started) * 1000)
    result["query_plan"] = {"mode": mode or payload.search_mode, "use_split": False, "events": [[payload.query]]}
    return public_data(result, request)


@app.post("/api/search")
def search(payload: SearchPayload, request: Request):
    return search_response(payload, request)


@app.post("/api/search/multimodal")
async def multimodal(request: Request):
    form = await request.form(max_files=20, max_fields=20, max_part_size=5 * 1024 * 1024)
    try:
        payload = SearchPayload.model_validate(json.loads(str(form.get("request_json", "{}"))))
    except (ValueError, ValidationError) as exc:
        raise HTTPException(422, detail="Invalid request_json") from exc
    result = search_response(payload, request)
    if S3_MODE:
        from PIL import Image
        def inspect_image(upload):
            with Image.open(upload.file) as image:
                image.load()
                return list(image.size)
        try:
            result["reference_sizes"] = [
                await asyncio.to_thread(inspect_image, upload) for upload in form.getlist("images")
            ]
        except (OSError, AttributeError, ValueError) as exc:
            raise HTTPException(422, "Invalid reference image") from exc
        finally:
            await form.close()
    return result


@app.post("/api/search/{mode}")
def search_mode(mode: str, payload: SearchPayload, request: Request):
    if mode not in MODES and mode != "advanced":
        raise HTTPException(404, detail="Unknown mock search mode")
    return search_response(payload, request, "fusion" if mode == "advanced" else mode)


@app.post("/api/similarity-search")
def similarity(payload: SearchPayload, request: Request):
    if not payload.video_id:
        raise HTTPException(422, detail="video_id is required")
    try:
        source = catalog(request).find(payload.dataset, payload.video_id, payload.frame_id)
    except ValueError as exc:
        bad_request(exc)
    return {**search_response(payload, request, "similarity"), "source": public_data(source, request)}


@app.get("/api/frame-info")
def frame_info(request: Request, dataset: Dataset, video_id: str, keyframe_id: int = Query(ge=0)):
    try:
        return public_data(catalog(request).find(dataset, video_id, keyframe_id), request)
    except ValueError as exc:
        bad_request(exc)


@app.get("/api/surrounding-frames")
def surrounding(request: Request, dataset: Dataset, video_id: str,
                keyframe_id: int = Query(ge=0), radius: int = Query(default=5, ge=1, le=10),
                all_frames: bool = False):
    try:
        center = catalog(request).find(dataset, video_id, keyframe_id)
        rows = (catalog(request).by_video[(dataset, video_id)] if all_frames else
                catalog(request).surrounding(dataset, video_id, keyframe_id, radius))
        return {"frames": public_data(rows, request), "mock": True, "all_frames": all_frames,
                "count": len(rows), "center_frame_id": center["frame_id"]}
    except ValueError as exc:
        bad_request(exc)


@app.get("/api/video-preview")
def video_preview(request: Request, dataset: Dataset, video_id: str,
                  frame_id: int = Query(default=0, ge=0), timestamp_ms: int | None = Query(default=None, ge=0)):
    rows = catalog(request).by_video.get((dataset, video_id))
    if not rows:
        raise HTTPException(404, detail="Video not found in selected dataset")
    if timestamp_ms is not None:
        row = min(rows, key=lambda item: abs(item["timestamp"] * 1000 - timestamp_ms))
        frame_idx = round(timestamp_ms / 1000 * row["fps"]) if row.get("fps") else row["frame_idx"]
        result = {**row, "timestamp": timestamp_ms / 1000, "frame_idx": frame_idx, "is_preview_timestamp": True}
    else:
        row = min(rows, key=lambda item: abs(item["frame_idx"] - frame_id))
        timestamp = frame_id / row["fps"] if row.get("fps") else row["timestamp"]
        result = {**row, "timestamp": timestamp, "frame_idx": frame_id, "is_preview_frame": True}
    result["raw"] = {**row["raw"], "frame_idx": result["frame_idx"]}
    return public_data(result, request)


@app.get("/api/video-keyframes")
def video_keyframes(request: Request, dataset: Dataset, video_id: str):
    rows = catalog(request).by_video.get((dataset, video_id))
    if not rows:
        raise HTTPException(404, detail="Video not found in selected dataset")
    return public_data({"mock": True, "video_id": video_id,
                        "keyframes": build_video_keyframes(rows, lambda row: row)}, request)


class RerankPayload(BaseModel):
    query: str = "Mock rerank"
    results: list[dict] = Field(max_length=500)
    top_k: int = Field(default=30, ge=1, le=500)


@app.post("/api/rerank")
def rerank(payload: RerankPayload, request: Request):
    if S3_MODE:
        start = time.perf_counter()
        source = catalog(request)
        candidates = [{**row, **source.reference(row)} for row in payload.results]
        ranked = source.rerank(payload.query, candidates)
        for row in ranked:
            source.annotate(row)
        return public_data(dict(mock=True, query=payload.query, results=ranked, count=len(ranked),
                                rerank_status="completed", media_source="s3",
                                latency_ms=round((time.perf_counter() - start) * 1000)), request)
    # Simulate the explicit button without ever discarding input candidates.
    rows = [dict(row, rank=index, rerank_score=1 / index, rerank_status='completed')
            for index, row in enumerate(payload.results, 1)]
    return public_data({"mock": True, "query": payload.query, "results": rows,
                        "count": len(rows), "rerank_status": 'completed', "latency_ms": 1}, request)


@app.post("/api/speech/transcribe")
def speech():
    return {"text": "[MOCK] Tìm một cảnh trong video", "language": "vi", "mock": True}


@app.post("/api/translate")
async def translate(request: Request):
    body = await request.json()
    return {"text": body.get("text", ""), "translated_text": body.get("text", ""), "provider": "mock", "mock": True}


# Explicit mock-only task names; not claims about real VBS task metadata.
MOCK_TASKS = {
    f"mock-{mode}-{dataset}": {
        "name": f"{mode}-{dataset}-mock", "taskGroup": dataset,
        "taskType": f"VBS27_{mode.replace('-', '').upper()}_TYPE",
        "duration": 420, "mode": mode, "dataset": dataset,
    }
    for mode, dataset in (("kis-t", "v3c"), ("kis-c", "v3c"),
                          ("avs", "v3c"), ("qa", "v3c"),
                          ("kis-t", "mvk"), ("kis-t", "lhe"))
}
MOCK_EVALUATIONS = [
    {"id": key, "name": task["name"], "status": "ACTIVE"}
    for key, task in MOCK_TASKS.items()
] + [{"id": "mock-archive", "name": "Archive", "status": "TERMINATED"}]


mock_dres = APIRouter()


@mock_dres.post("/api/dres/login")
def dres_login(payload: DresLoginRequest):
    return {"session_id": "mock-session", "mock": True,
            "evaluation_id": None, "user": {"username": "mock-user"},
            "evaluations": MOCK_EVALUATIONS, "status": "ok"}


@mock_dres.post("/api/dres/evaluations")
def dres_evaluations(payload: DresEvaluationsRequest):
    return {"status": "ok", "evaluation_id": None,
            "evaluations": MOCK_EVALUATIONS, "mock": True}


@mock_dres.post("/api/dres/current-task")
def dres_current_task(payload: DresCurrentTaskRequest):
    task = MOCK_TASKS.get(payload.evaluation_id)
    if not task:
        raise HTTPException(404, "Choose an active mock evaluation")
    return {"evaluation_id": payload.evaluation_id, "task": task, "mock": True}


@mock_dres.post("/api/dres/preview")
def dres_preview(payload: DresAnswerRequest):
    return build_submission_payload(payload)


@mock_dres.post("/api/dres/submit")
def dres_submit(payload: DresSubmitRequest):
    task = dres_current_task(payload)["task"]
    build_submission_payload(payload)
    validate_submission_task(payload, task)
    return {"status": "correct", "message": "MOCK ONLY: no answer sent to DRES.", "task": task, "mock": True}


if os.getenv("MOCK_DRES_LIVE") == "1":
    from src.api.routers import dres, godmode

    app.include_router(dres.router)
    app.include_router(godmode.router)
else:
    app.include_router(mock_dres)


@app.get("/api/demo/agent/tools")
def agent_tools():
    return {"tools": MockTools.specs(), "mock": True}


@app.get("/api/demo/agent/status")
async def agent_status(request: Request):
    status = await antigravity_status(STATE_ROOT)
    return {"mock": True, "demo_available": True, "antigravity": status, "codex": status,
            "capabilities": catalog(request).capabilities()}


class ColorCell(BaseModel):
    model_config = ConfigDict(extra="forbid")
    row: int = Field(ge=0, le=4)
    col: int = Field(ge=0, le=4)
    color: Literal["black", "blue", "brown", "grey", "green", "orange", "pink", "purple", "red", "white", "yellow"]


class ChatPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    message: str = Field(min_length=1, max_length=4000)
    dataset: Dataset
    provider: Literal["demo", "antigravity", "codex"] = "demo"
    model: str | None = Field(default=None, max_length=120, pattern=r"^[a-zA-Z0-9._:/-]+$")
    reasoning_effort: Literal["none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra"] | None = None
    session_id: str | None = Field(default=None, max_length=100)
    parent_pool_id: str | None = Field(default=None, max_length=100)
    top_k: int = Field(default=30, ge=1, le=500)
    top_k_limit: int = Field(default=200, ge=1, le=500)
    video_ids: list[str] = Field(default_factory=list, max_length=10000)
    max_workers: int = Field(default=3, ge=1, le=3)
    search_mode: Literal["semantic", "temporal", "ocr", "asr", "caption", "hierarchical", "auto", "fusion", "color", "similarity"] = "semantic"
    context_frame_ids: list[str] = Field(default_factory=list, max_length=100)
    color_cells: list[ColorCell] = Field(default_factory=list, max_length=25)
    images: list[Annotated[str, Field(max_length=3_000_000,
        pattern=r"^data:image/(png|jpeg|jpg|webp|gif);base64,[A-Za-z0-9+/=\r\n]+$")]] = Field(default_factory=list, max_length=6)


async def demo_stream(tools, payload):
    yield {"type": "status", "message": "Demo scripted · exercising the same tool registry"}
    for name, args in [("list_capabilities", {}), ("search", {"query": payload.message, "top_k": min(payload.top_k, 100)})]:
        yield {"type": "tool_start", "name": name, "arguments": args}
        data, _ = await asyncio.to_thread(tools.execute, name, args)
        yield {"type": "tool_end", "name": name, "count": data.get("count"), "success": True}
        if name == "search":
            rows = data["results"]
            yield {"type": "results", "results": rows, "query": payload.message, "tool": name}
        await asyncio.sleep(.08)
    if len(rows) > 6 and payload.max_workers > 1:
        arguments = {"frame_ids": [row["id"] for row in rows[:48]], "instruction": payload.message}
        yield {"type": "tool_start", "name": "parallel_inspect", "arguments": arguments}
        async with aclosing(stream_parallel(STATE_ROOT, tools, "parallel_inspect", arguments, demo=True)) as source:
            async for event in source:
                if event["type"] != "parallel_result":
                    yield event
        yield {"type": "tool_end", "name": "parallel_inspect", "success": True, "count": min(len(rows), 48)}
    elif rows:
        ids = [row["id"] for row in rows[:3]]
        yield {"type": "tool_start", "name": "inspect_frames", "arguments": {"frame_ids": ids}}
        await asyncio.to_thread(tools.execute, "inspect_frames", {"frame_ids": ids})
        yield {"type": "tool_end", "name": "inspect_frames", "success": True, "count": len(ids)}
    inspection_tool = "parallel_inspect" if len(rows) > 6 and payload.max_workers > 1 else "inspect_frames"
    text = (f"Đã lấy {len(rows)} ảnh ngẫu nhiên từ {payload.dataset.upper()} và chạy thử tool {inspection_tool}. "
            "Đây là demo theo kịch bản, không có model đánh giá ảnh. Chọn Antigravity để chat và gọi tool bằng AI thật. "
            "Thứ hạng và thời điểm đều là dữ liệu mô phỏng.")
    if not rows:
        text = f"Chưa có ảnh phù hợp bộ lọc trong {payload.dataset.upper()}. Kiểm tra thư mục dataset hoặc bỏ bộ lọc video."
    for start in range(0, len(text), 18):
        yield {"type": "delta", "text": text[start:start + 18]}
        await asyncio.sleep(.015)


@app.post("/api/demo/agent/chat")
async def chat(payload: ChatPayload, request: Request):
    if payload.parent_pool_id is not None:
        raise HTTPException(422, detail="This mock uses frame references; scoped plan pools require the real backend.")
    try:
        context_rows = catalog(request).selected(payload.dataset, payload.context_frame_ids)
        if payload.video_ids and any(row["video_id"] not in payload.video_ids for row in context_rows):
            raise ValueError("Frame context excluded by current video filter")
    except ValueError as exc:
        raise HTTPException(422, detail=str(exc)) from exc
    sessions = request.app.state.sessions
    now = time.monotonic()
    for identifier in list(sessions):
        if not sessions[identifier]["busy"] and now - sessions[identifier]["updated"] > 3600:
            sessions.pop(identifier)
    if payload.session_id:
        session = sessions.get(payload.session_id)
        if session is None:
            raise HTTPException(409, detail="Chat session expired. Start a new chat.")
        if session["dataset"] != payload.dataset or session["provider"] != payload.provider or session["model"] != payload.model:
            raise HTTPException(409, detail="Dataset/provider/model changed. Start a new chat.")
        identifier = payload.session_id
    else:
        if len(sessions) >= 100:
            raise HTTPException(429, detail="Too many sessions. Restart mock server or wait for expiry.")
        identifier = str(uuid.uuid4())
        session = {"dataset": payload.dataset, "provider": payload.provider, "model": payload.model,
                   "history": [], "known": [], "results": [], "busy": False, "updated": now}
        sessions[identifier] = session
    if session["busy"]:
        raise HTTPException(409, detail="This chat already has a running turn.")
    use_antigravity = payload.provider in ("antigravity", "codex")
    if use_antigravity and request.app.state.agent_slots.locked():
        raise HTTPException(429, detail="Two Antigravity turns are already running. Retry after one finishes.")
    session["busy"] = True

    async def events():
        tools = MockTools(catalog(request), payload.dataset, session["known"], payload.video_ids,
                          context_rows or session["results"], payload.max_workers,
                          getattr(request.app.state, "worker_slots", None))
        tools.known_ids.update(payload.context_frame_ids)
        tools.input_images = payload.images
        tools.reasoning_effort = payload.reasoning_effort
        tools.preferred_search_mode = payload.search_mode
        tools.color_cells = [cell.model_dump() for cell in payload.color_cells]
        answer = ""
        try:
            yield {"type": "session", "session_id": identifier, "provider": payload.provider, "dataset": payload.dataset}
            if use_antigravity:
                async with request.app.state.agent_slots:
                    async with aclosing(stream_antigravity(STATE_ROOT, tools, payload.message, session["history"], payload.model)) as source:
                        async for event in source:
                            if event["type"] == "delta":
                                answer += event["text"]
                            if event["type"] == "results":
                                session["results"] = event["results"]
                            yield event
            else:
                async for event in demo_stream(tools, payload):
                    if event["type"] == "delta":
                        answer += event["text"]
                    if event["type"] == "results":
                        session["results"] = event["results"]
                    yield event
            session["history"] = (session["history"] + [{"role": "user", "text": payload.message},
                                                       {"role": "assistant", "text": answer}])[-16:]
            yield {"type": "done", "session_id": identifier, "tool_calls": tools.calls}
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            yield {"type": "error", "message": str(exc) or "Agent timed out. Retry with a narrower request."}
        finally:
            session["known"] = list(tools.known_ids)[-1000:]
            session["busy"] = False
            session["updated"] = time.monotonic()

    async def encoded():
        async with aclosing(events()) as source:
            async for event in source:
                yield json.dumps(public_data(event, request), ensure_ascii=False) + "\n"

    return StreamingResponse(encoded(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# The current UI uses the production planner/session contract. Legacy scripted
# demos above remain explicitly namespaced and are never selected by the UI.
from src.api.routers.plans import router as plan_router, RealTools
app.include_router(plan_router)
# Concrete plan endpoints must win over the legacy /api/search/{mode} adapter.
app.router.routes.sort(key=lambda route: getattr(route, 'path', '') == '/api/search/{mode}')


@app.get('/api/agent/tools')
def plan_tools():
    return {'tools': RealTools.specs(), 'mock': True}
