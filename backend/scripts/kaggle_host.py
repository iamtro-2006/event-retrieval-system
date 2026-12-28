"""Load-only hierarchical host: restore prebuilt ES indexes, load FAISS and serve."""

from __future__ import annotations

import asyncio
import logging
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading

log = logging.getLogger("ers.host")


def validate_search_contract(backend):
    """Fail before GPU services start when the checkout has an outdated API/skill."""
    from src.api.routers.plans import RealTools

    modes = {
        branch['properties']['mode']['const']
        for branch in RealTools.specs()[1]['inputSchema']['$defs']['SearchPlan']['oneOf']
    }
    required = {'semantic', 'temporal', 'asr', 'pipeline'}
    if required - modes:
        raise RuntimeError('Host checkout lacks the current plan API; update REPO_REF and restart the kernel')
    skill = Path(backend).resolve().parent / '.agents/skills/video-agentic-search/SKILL.md'
    if not skill.is_file() or not skill.read_text(encoding='utf-8').strip():
        raise RuntimeError(f'Missing runtime planner skill: {skill}')
    return {'modes': sorted(modes), 'skill': str(skill)}


async def serve(config):
    if any(
        config.get(key)
        for key in ("build_segment_indexes", "build_object_indexes", "seed_ocr")
    ):
        raise ValueError(
            "Host is load-only. Build and package all indexes in notebook 08 first."
        )
    import httpx
    import uvicorn

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        force=True,
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    children = []
    backend = Path(config["backend"]).resolve()
    os.chdir(backend)
    if str(backend) not in sys.path:
        sys.path.insert(0, str(backend))
    os.environ.update(
        ES_HOST="127.0.0.1",
        ES_PORT="9200",
        ES_SCHEME="http",
        CONFIG_PATH=str(config["app_config"]),
        PYTHONUNBUFFERED="1",
    )
    log.info('Search contract: %s', validate_search_contract(backend))
    from scripts.backend_bundle import verify_bundle

    verify_hashes = bool(config.get("verify_hashes", False))
    log.info(
        "Verifying bundle (%s)...",
        "full sha256" if verify_hashes else "fast size + index check",
    )
    manifest = verify_bundle(config["data_root"], verify_hashes=verify_hashes)
    if set(config["datasets"]) != set(manifest["ranges"]):
        raise ValueError("Host datasets differ from prebuilt bundle")
    os.environ["QWEN_EMBEDDING_ENGINE"] = "vllm"

    def launch(label, command, env=None):
        process = subprocess.Popen(
            command,
            cwd=backend,
            env=env or os.environ.copy(),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            start_new_session=True,
        )
        children.append((label, process))

        def forward():
            for line in process.stdout:
                message = line.rstrip()
                if message:
                    log.info("[%s] %s", label, message)

        threading.Thread(target=forward, daemon=True).start()
        return process

    async def ready(url, process, timeout=240):
        async with httpx.AsyncClient() as client:
            for _ in range(timeout):
                if process.poll() is not None:
                    raise RuntimeError(
                        f"Service exited before readiness: {url}, code={process.returncode}"
                    )
                try:
                    response = await client.get(url, timeout=2)
                    if response.is_success:
                        log.info("%s is ready", url)
                        return
                except httpx.HTTPError:
                    pass
                await asyncio.sleep(1)
        raise TimeoutError(f"Service not ready: {url}")

    tunnel = None
    try:
        if manifest["elasticsearch"]["indices"]:
            es_home = Path(config["es_home"])
            from scripts.elasticsearch_runtime import es_command, restore_snapshot

            log.info("Preparing Elasticsearch runtime and snapshot permissions...")
            command, environment = es_command(
                es_home, Path(config["data_root"]) / "elasticsearch_snapshot"
            )
            log.info("Starting Elasticsearch...")
            es = launch("elasticsearch", command, environment)
            await ready("http://127.0.0.1:9200", es)
            await asyncio.to_thread(
                restore_snapshot, config["data_root"], es_home, manifest
            )
            log.info(
                "Loaded prebuilt Elasticsearch indexes; no source JSON indexing performed"
            )
        if config.get("vllm_command"):
            model = launch(
                "visual-encoder",
                config["vllm_command"],
                {**os.environ, "CUDA_VISIBLE_DEVICES": str(config.get("embedding_gpu", 0))},
            )
            await ready(
                config.get("vllm_ready_url", "http://127.0.0.1:8002/v1/models"),
                model,
                600,
            )
        if config.get("reranker_command"):
            reranker = launch(
                "reranker",
                config["reranker_command"],
                {**os.environ, "CUDA_VISIBLE_DEVICES": str(config.get("rerank_gpu", 1))},
            )
            await ready("http://127.0.0.1:8003/v1/models", reranker, 600)
        if config.get("ngrok_token"):
            from pyngrok import conf, ngrok

            tunnel = ngrok.connect(config.get("port", 8000), "http",
                                   pyngrok_config=conf.PyngrokConfig(auth_token=config["ngrok_token"]))
            log.info(
                "API URL: %s (do not share beyond your trusted client)",
                tunnel.public_url,
            )
        server = uvicorn.Server(
            uvicorn.Config(
                "src.api.main:app",
                host="0.0.0.0",
                port=config.get("port", 8000),
                log_level="info",
                access_log=True,
            )
        )
        task = asyncio.create_task(server.serve())
        checked = False
        while not task.done():
            for label, process in children:
                if process.poll() is not None:
                    server.should_exit = True
                    await task
                    raise RuntimeError(
                        f"{label} exited unexpectedly, code={process.returncode}; see logs above"
                    )
            if server.started and not checked:
                checked = True
                async with httpx.AsyncClient() as client:
                    for dataset in config["datasets"]:
                        response = await client.get(
                            f"http://127.0.0.1:{config.get('port', 8000)}/api/search/models",
                            params={"dataset": dataset},
                            timeout=30,
                        )
                        if not response.is_success:
                            log.error(
                                "Dataset %s NOT READY: %s", dataset, response.text
                            )
                        else:
                            log.info("Dataset %s models: %s", dataset, response.text)
            await asyncio.sleep(1)
        await task
    finally:
        if "server" in locals():
            server.should_exit = True
        if "task" in locals() and not task.done():
            try:
                await asyncio.wait_for(task, 20)
            except (asyncio.TimeoutError, asyncio.CancelledError):
                task.cancel()
        if tunnel:
            from pyngrok import ngrok

            ngrok.disconnect(tunnel.public_url)
        for label, process in reversed(children):
            if process.poll() is None:
                log.info("Stopping %s", label)
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    await asyncio.to_thread(process.wait, 15)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
