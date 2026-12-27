"""FastAPI app entrypoint.

Đây là chỗ DUY NHẤT gọi `src.retrieval.system.build_system(...)` — đúng theo
docstring của `build_system()`: "dựng 1 lần trong `api/main.py` lifespan, lưu
vào `app.state`". MỌI router (cả nhánh search MỚI lẫn nhánh legacy) chỉ đọc
lại `app.state.retrieval_system` (xem `src/api/legacy/deps.py` +
`routers/search.py::get_retrieval_system`), không tự build.

Chạy dev server (2 cách tương đương, xem `main.py` ở backend root):
    uvicorn src.api.main:app --reload --port 8000

Config load từ `CONFIG_PATH` env var (mặc định `configs/app.yaml`) — xem
`configs/app.yaml` cho shape `semantic.models` (nhiều model). `ocr`/`asr` là
optional (xem `system.py::_build_ocr_pipeline_or_none/_build_asr_pipeline_or_none`).

Router được chia thành 2 nhánh, CÙNG tồn tại song song (không nhánh nào thay
thế nhánh nào — xem `src/api/legacy/__init__.py`):
  - `routers/search.py`      : nhánh search MỚI, `/api/search/{semantic,
    temporal,ocr,asr,auto,advanced}` + `/api/search/models` — mỗi mode 1
    endpoint riêng, response strict-typed qua `schemas/search.py`.
  - `routers/legacy_search.py`, `routers/health.py`, `routers/dres.py`,
    `routers/speech.py` : API GỐC (`main.py` file lẻ cũ) — `POST /api/search`
    (1 endpoint hợp nhất, chọn mode qua `search_mode`), `/api/health`,
    `/api/config`, `/api/frame-info`, `/api/surrounding-frames`,
    `/api/similarity-search`, `/api/dres/login`, `/api/dres/submit`,
    `/api/speech/transcribe` — giữ NGUYÊN contract cũ cho frontend cũ.
"""

from __future__ import annotations

import asyncio
import cProfile
import io
import logging
import os
import pstats
import time
import traceback
from contextlib import asynccontextmanager
from copy import deepcopy
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.exception_handlers import http_exception_handler
from starlette.exceptions import HTTPException as StarletteHTTPException

from src.api.legacy.paths import LegacyPaths, load_yaml
from src.api.routers.dres import router as dres_router
from src.api.routers.health import router as legacy_health_router
from src.api.routers.legacy_search import router as legacy_search_router
from src.api.routers.search import router as search_router
from src.api.routers.speech import router as speech_router
from src.api.routers.translate import router as translate_router
from src.retrieval.system import RetrievalSystem, build_system

REPO_ROOT = Path(__file__).resolve().parents[2]


def load_config(config_path: str | Path) -> dict[str, Any]:
    path = Path(config_path)
    if not path.is_absolute():
        path = REPO_ROOT / path
    return load_yaml(path)


def _dataset_runtime_config(base: dict[str, Any], dataset_key: str, spec: dict[str, Any]) -> dict[str, Any]:
    """Create one isolated runtime config for the selected dataset."""
    cfg = deepcopy(base)
    overrides = spec.get("semantic_models", {})
    models = []
    for model in cfg.get("semantic", {}).get("models", []):
        model_key = str(model.get("model_key", ""))
        if model_key not in overrides:
            continue
        merged = {**model, **overrides[model_key]}
        if not merged.get("enabled", True):
            continue
        # Each dataset declares the final keyframe index directory explicitly.
        index_dir = merged.pop("index_dir", None)
        if merged.get("backend") == "qwen3_vl_embedding":
            from src.embedding_extraction.models.backends.qwen_vllm import resolve_engine

            extra = dict(merged.get("model_extra") or {})
            extra["engine"] = resolve_engine(extra.get("engine"), extra.get("vllm_url"))
            merged["model_extra"] = extra
        if index_dir:
            index_dir = str(index_dir).rstrip("/\\")
            merged["index_path"] = f"{index_dir}/keyframe.faiss"
            merged["metadata_path"] = f"{index_dir}/metadata.csv"
            merged["vector_cache_path"] = f"{index_dir}/vectors_fp32.npy"
        models.append(merged)
    cfg["semantic"] = {
        **cfg.get("semantic", {}),
        "default_model_key": cfg.get("semantic", {}).get("default_model_key", "pe-core"),
        "models": models,
    }
    cfg["paths"] = {
        "keyframes_root": spec["keyframes_root"],
        "videos_root": spec["videos_root"],
        "map_keyframe_path": spec["map_keyframes_root"],
    }
    cfg["color"] = {"index_path": spec["color_index_path"]}

    cfg["coverage"] = spec.get("coverage")
    for feature in ("ocr",):
        feature_cfg = base.get(feature) or {}
        config_path = feature_cfg.get("config_path") if isinstance(feature_cfg, dict) else feature_cfg
        if not config_path or spec.get("visual_only") or (cfg["coverage"] and not cfg["coverage"]["ocr"]):
            cfg[feature] = None
            continue
        loaded = load_config(config_path)
        loaded["elasticsearch"]["index"] = spec[f"{feature}_index"]
        loaded.setdefault("dataset", {})["root"] = str(Path(spec["root"]) / feature / dataset_key.upper())
        cfg[feature] = {"cfg": loaded}

    cfg["asr"] = None
    cfg["dataset_key"] = dataset_key
    cfg.pop("datasets", None)
    return cfg


@asynccontextmanager
async def lifespan(app: FastAPI):
    config_path_str = os.environ.get("CONFIG_PATH", "configs/app.yaml")
    config_path = Path(config_path_str)
    if not config_path.is_absolute():
        config_path = REPO_ROOT / config_path

    config = load_config(config_path)
    app.state.cfg = config
    app.state.should_profile = bool(config.get("debug", {}).get("profile", False))

    # OCR/ASR/model load lỗi hạ tầng (thiếu index/checkpoint, ES down...) đã
    # được `build_system()`/`IndexManager` tự nuốt + skip từng phần optional
    # (in cảnh báo, không raise) — chỉ khi KHÔNG model semantic nào load được
    # thì `build_system()` mới thật sự raise. Giữ pattern degraded-start của
    # nhánh mới: app vẫn lên được, mọi endpoint cần retrieval_system trả 503
    # (xem `get_retrieval_system`/`get_legacy_system`) thay vì app crash.
    systems: dict[str, RetrievalSystem | None] = {}
    runtime_configs: dict[str, dict[str, Any]] = {}
    runtime_paths: dict[str, LegacyPaths] = {}
    errors: dict[str, str | None] = {}
    dataset_cfg = config.get("datasets", {})
    for dataset_key, spec in dataset_cfg.get("available", {}).items():
        runtime_cfg = _dataset_runtime_config(config, dataset_key, spec)
        runtime_configs[dataset_key] = runtime_cfg
        runtime_paths[dataset_key] = LegacyPaths(REPO_ROOT, config_path, runtime_cfg)
        try:
            system = build_system(runtime_cfg)
            manager = system.orchestrator.index_manager
            indexes = [index for _, index in manager.items()] if manager else [system.orchestrator.index]
            for index in indexes:
                if "dataset" not in index.metadata:
                    raise ValueError(f"Index {dataset_key} thiếu cột dataset trong metadata")
                groups = set(index.metadata["dataset"].dropna().astype(str).str.casefold())
                if groups != {dataset_key.casefold()}:
                    raise ValueError(f"Index {dataset_key} chứa source groups {sorted(groups)}; cần build lại index riêng")
            systems[dataset_key] = system
            errors[dataset_key] = None
        except Exception as exc:  # pragma: no cover - missing index/model infrastructure
            print(f"[api.main] build_system({dataset_key}) failed: {type(exc).__name__}: {exc}")
            traceback.print_exc()
            systems[dataset_key] = None
            errors[dataset_key] = str(exc)

    default_dataset = str(dataset_cfg.get("default", "aic")).lower()
    app.state.retrieval_systems = systems
    app.state.dataset_configs = runtime_configs
    app.state.dataset_paths = runtime_paths
    app.state.dataset_errors = errors
    app.state.retrieval_system = systems.get(default_dataset)
    app.state.retrieval_system_error = errors.get(default_dataset)
    app.state.legacy_paths = runtime_paths[default_dataset]

    for dataset_key, paths in runtime_paths.items():
        if paths.keyframes_root.exists():
            app.mount(f"/static/{dataset_key}/keyframes", StaticFiles(directory=str(paths.keyframes_root)), name=f"{dataset_key}_keyframes")
        if paths.videos_root.exists():
            app.mount(f"/static/{dataset_key}/videos", StaticFiles(directory=str(paths.videos_root)), name=f"{dataset_key}_videos")
        if paths.map_keyframe_root.exists():
            app.mount(f"/static/{dataset_key}/map-keyframes", StaticFiles(directory=str(paths.map_keyframe_root)), name=f"{dataset_key}_map_keyframes")

    # Type-first URLs expose data/<kind>/<DATASET>/... from the local API.
    # Each kind can later move to a separate host without changing API results.
    for kind, attr in (("keyframes", "keyframes_root"), ("videos", "videos_root"), ("mapkeyframes", "map_keyframe_root")):
        parents = {getattr(paths, attr).resolve() for paths in runtime_paths.values()}
        if len(parents) == 1:
            parent = parents.pop()
            if parent.exists():
                app.mount(f"/{kind}", StaticFiles(directory=str(parent)), name=f"media_{kind}")

    if config.get("media_source") == "s3":
        from src.api.s3_media import bind_media
        bind_media(app, systems)
    from src.antigravity_bridge import ensure_agy_server
    asyncio.create_task(ensure_agy_server(Path(os.environ.get("SEARCH_STATE_ROOT", REPO_ROOT / "data" / "mock-state"))))
    yield

    from src.antigravity_bridge import close_idle_sessions
    await close_idle_sessions()
    app.state.retrieval_system = None
    app.state.retrieval_systems = {}


app = FastAPI(
    title="event-retrieval-system API",
    description="Video retrieval backend: semantic / temporal / ocr / asr search + advanced_search (RRF fusion), "
    "cùng API gốc (`/api/search`, `/api/health`, `/api/config`, `/api/dres/*`, `/api/speech/transcribe`, ...) "
    "giữ nguyên cho frontend cũ.",
    lifespan=lifespan,
)


@app.exception_handler(StarletteHTTPException)
async def log_http_failure(request: Request, exc: StarletteHTTPException):
    if exc.status_code >= 400:
        logging.getLogger('ers.api').warning('%s %s status=%s detail=%s',
            request.method, request.url.path, exc.status_code, exc.detail)
    return await http_exception_handler(request, exc)


class JsonCompression:
    """Compress fixed-length JSON only. Streaming routes transmit every chunk immediately."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        from starlette.datastructures import Headers, MutableHeaders
        import gzip

        if scope["type"] != "http" or scope["method"] == "HEAD":
            return await self.app(scope, receive, send)

        accepts = Headers(scope=scope).get("accept-encoding", "")
        supported = False
        for entry in accepts.lower().split(","):
            coding, _, params = entry.strip().partition(";")
            if coding.strip() == "gzip":
                try:
                    supported = not params or float(params.partition("=")[2]) > 0
                except ValueError:
                    supported = False
                break

        start = None

        async def respond(message):
            nonlocal start
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                if (headers.get("content-type", "").split(";")[0] == "application/json"
                        and "content-encoding" not in headers
                        and int(headers.get("content-length", "0")) >= 1024
                        and "no-transform" not in headers.get("cache-control", "")):
                    headers.add_vary_header("Accept-Encoding")
                    if supported:
                        start = message
                        return
            elif start is not None:
                if message["type"] == "http.response.body" and not message.get("more_body"):
                    body = await asyncio.to_thread(gzip.compress, message["body"], compresslevel=3)
                    headers = MutableHeaders(scope=start)
                    headers["content-encoding"] = "gzip"
                    headers["content-length"] = str(len(body))
                    message = dict(message, body=body)
                await send(start)
                start = None
            await send(message)

        await self.app(scope, receive, respond)


app.add_middleware(JsonCompression)


# Middleware profile + log bottleneck report cho mọi request /api/* — port
# nguyên từ `main.py` cũ, chỉ khác chỗ đọc cờ bật/tắt từ `request.app.state`
# (set 1 lần trong lifespan) thay vì biến module-level `SHOULD_PROFILE`.
@app.middleware("http")
async def profile_and_bottleneck_tracker(request: Request, call_next):
    """Middleware to profile API endpoints and log bottleneck reports."""
    if not getattr(request.app.state, "should_profile", False) or not request.url.path.startswith("/api/"):
        return await call_next(request)

    pr = cProfile.Profile()
    pr.enable()
    start_time = time.perf_counter()

    response = await call_next(request)
    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
    pr.disable()

    s = io.StringIO()
    ps = pstats.Stats(pr, stream=s).sort_stats("cumulative")
    ps.print_stats(30)

    report_text = (
        f"\n{'='*40} BOTTLENECK PROFILE REPORT {'='*40}\n"
        f"[REQ] {request.method} {request.url.path} | Total Latency: {latency_ms}ms\n"
        f"{'-'*107}\n{s.getvalue()}{'='*107}\n"
    )
    print(report_text)

    # Offload disk I/O to a background thread to prevent event loop blocking
    def _write_log(report: str) -> None:
        log_file = request.app.state.legacy_paths.backend_dir / "search_profile_log.txt"
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(report)

    asyncio.create_task(asyncio.to_thread(_write_log, report_text))
    return response


# Permissive CORS cho dev (frontend chạy port khác) — SIẾT LẠI origin cụ thể
# trước khi deploy production, đừng giữ "*" nếu API có auth/cookie.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Nhánh search MỚI (`/api/search/semantic`, `/temporal`, `/ocr`, `/asr`,
# `/auto`, `/advanced`, `/models`).
from src.api.routers.plans import router as plans_router
from src.api.s3_media import router as media_router
app.include_router(media_router)
app.include_router(plans_router)
from src.api.routers.objects import router as objects_router
app.include_router(objects_router)
app.include_router(search_router)

# API GỐC — giữ nguyên path cũ (`/api/search`, `/api/health`, `/api/config`,
# `/api/frame-info`, `/api/surrounding-frames`, `/api/similarity-search`,
# `/api/dres/login`, `/api/dres/submit`, `/api/speech/transcribe`).
app.include_router(legacy_search_router)
app.include_router(legacy_health_router)
app.include_router(dres_router)
from src.api.routers.godmode import router as godmode_router
app.include_router(godmode_router)
app.include_router(speech_router)
app.include_router(translate_router)


@app.get("/")
def root_health() -> dict[str, Any]:
    """Health check tối giản cho load balancer / uptime check (nhánh mới).
    Xem `GET /api/health` cho health check ĐẦY ĐỦ (API gốc, dùng bởi FE cũ)."""
    system: RetrievalSystem | None = getattr(app.state, "retrieval_system", None)
    return {
        "status": "ok" if system is not None else "degraded",
        "retrieval_system_ready": system is not None,
        "error": getattr(app.state, "retrieval_system_error", None),
    }
