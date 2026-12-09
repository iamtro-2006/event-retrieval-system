"""Batch transport and model lifecycle for the Kaggle shot notebook."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import csv
import json
from pathlib import Path
from queue import Queue
import shutil
import subprocess
import time
import zipfile

from scripts.notebook_progress import output_for, run_logged

MODEL_ID = "Qwen/Qwen3-VL-Embedding-2B"
VECTOR_ROOT = "embeddings/embeddings_qwen3_vl_embedding_2b_vllm/shot"


def stop_process(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


@contextmanager
def model_server(runtime, executable, workers, timeout=1800):
    """Keep one model on GPU 0 and show its startup log while waiting."""
    import httpx
    from tqdm.notebook import tqdm

    url = runtime.env["QWEN_VLLM_URL"]
    try:
        response = httpx.get(f"{url}/models", timeout=2)
    except httpx.HTTPError:
        pass
    else:
        raise RuntimeError(
            f"Server port is already in use: {url}. Stop it before rerunning."
        )

    log_path = runtime.work / "vllm-shots.log"
    panel = output_for(log_path)
    command = [
        executable,
        "serve",
        MODEL_ID,
        "--runner",
        "pooling",
        "--dtype",
        "half",
        "--tensor-parallel-size",
        "1",
        "--limit-mm-per-prompt",
        '{"image":8}',
        "--max-num-seqs",
        str(workers),
        "--max-model-len",
        "8192",
        "--port",
        "8002",
        "--host",
        "127.0.0.1",
    ]
    print(f"Starting model on GPU 0 | full log: {log_path}", flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            [str(value) for value in command],
            cwd=runtime.backend,
            env={**runtime.env, "CUDA_VISIBLE_DEVICES": "0"},
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            started = time.monotonic()
            with (
                log_path.open(encoding="utf-8", errors="replace") as reader,
                tqdm(total=None, desc="Loading model", unit="s") as bar,
            ):
                while True:
                    for line in reader:
                        panel.show(line)
                    if process.poll() is not None:
                        raise RuntimeError(f"Model server exited; see {log_path}")
                    elapsed = time.monotonic() - started
                    bar.update(max(0, int(elapsed) - bar.n))
                    if elapsed >= timeout:
                        raise TimeoutError(f"Model startup timed out; see {log_path}")
                    try:
                        response = httpx.get(f"{url}/models", timeout=3)
                        response.raise_for_status()
                    except httpx.HTTPError:
                        time.sleep(1)
                        continue
                    models = {item["id"] for item in response.json()["data"]}
                    if MODEL_ID not in models:
                        raise RuntimeError(
                            f"Unexpected model served at {url}: {models}"
                        )
                    bar.set_description("Model ready")
                    break
            yield process
        finally:
            stop_process(process)


def input_files(data, dataset, job, roots):
    video = job["video_id"]
    return [
        (
            roots["videos"],
            job["remote_path"],
            data / "videos" / dataset / (video + Path(job["remote_path"]).suffix),
        ),
        (
            roots["map_keyframes"],
            f"{video}.csv",
            data / "map_data/map_keyframe" / dataset / f"{video}.csv",
        ),
        (
            roots["scenes"],
            f"{video}.scenes.txt",
            data / "scenes" / dataset / f"{video}.scenes.txt",
        ),
    ]


def download_file(runtime, folder, remote_path, target, bar):
    """Render rclone byte statistics in one reusable notebook bar."""
    target.parent.mkdir(parents=True, exist_ok=True)
    bar.total = None
    bar.reset(total=None)
    bar.set_description(f"Download {target.name}")
    command = [
        *runtime.remote_args(folder),
        "copyto",
        runtime.remote + remote_path,
        str(target),
        "--retries",
        "3",
        "--use-json-log",
        "--stats",
        "1s",
        "--stats-log-level",
        "NOTICE",
        "--log-level",
        "NOTICE",
    ]
    log_path = runtime.logs / f"download-{target.name}.log"
    with log_path.open("a", encoding="utf-8") as log:
        process = subprocess.Popen(
            command,
            env=runtime.env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        try:
            for line in process.stdout:
                log.write(line)
                log.flush()
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                stats = event.get("stats")
                if isinstance(stats, dict):
                    count = int(stats.get("bytes") or 0)
                    total = int(stats.get("totalBytes") or 0)
                    if total:
                        bar.total = max(total, count)
                    bar.update(max(0, count - bar.n))
            if process.wait() or not target.is_file() or not target.stat().st_size:
                raise RuntimeError(f"Download failed: {target.name}; see {log_path}")
            # Existing files may be skipped by rclone without transferring bytes.
            bar.total = target.stat().st_size
            bar.n = bar.total
            bar.refresh()
        finally:
            stop_process(process)
            process.stdout.close()


def download_batch(runtime, data, dataset, jobs, roots, workers):
    from tqdm.notebook import tqdm

    slots = Queue()
    bars = [
        tqdm(
            total=None,
            desc="Waiting for download",
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            leave=False,
        )
        for _ in range(min(workers, len(jobs)))
    ]
    for bar in bars:
        slots.put(bar)
    try:
        with tqdm(total=3 * len(jobs), desc="Download batch", unit="file") as total:

            def prepare(job):
                bar = slots.get()
                try:
                    for folder, name, target in input_files(data, dataset, job, roots):
                        download_file(runtime, folder, name, target, bar)
                        total.update(1)
                finally:
                    slots.put(bar)

            with ThreadPoolExecutor(max_workers=workers) as pool:
                for _ in pool.map(prepare, jobs):
                    pass
    finally:
        for bar in bars:
            bar.close()


def package_video(data, dataset, video, output):
    """Reject incomplete or incompatible outputs before any upload starts."""
    import numpy as np
    from src.retrieval.segment_data import SHOT_PROFILE

    folder = data / VECTOR_ROOT / dataset / video
    mapping = data / "map_data/map_shot" / dataset / f"{video}.csv"
    manifest = folder / "extraction.meta"
    if (
        not manifest.is_file()
        or json.loads(manifest.read_text())["profile"] != SHOT_PROFILE
    ):
        raise RuntimeError(f"{video}: finish original-shot embedding first")
    with mapping.open(encoding="utf-8-sig", newline="") as stream:
        segment_ids = {row["segment_id"] for row in csv.DictReader(stream)}
    expected = {f"{int(s.rsplit(':', 1)[-1]):06d}.npy" for s in segment_ids}
    if not expected or expected != {path.name for path in folder.glob("*.npy")}:
        raise ValueError(f"{video}: incomplete or mismatched vectors/map_shot")
    for name in sorted(expected):
        value = np.load(folder / name, allow_pickle=False)
        if (
            value.shape != (1024,)
            or not np.isfinite(value).all()
            or not np.isclose(np.linalg.norm(value), 1.0, atol=0.001)
        ):
            raise ValueError(f"Invalid shot vector: {folder / name}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".zip.partial")
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_STORED) as bundle:
        for name in sorted(expected | {"extraction.meta"}):
            bundle.write(folder / name, f"{video}/{name}")
    temporary.replace(output)
    return output, mapping


def cleanup_batch(runtime, data, dataset, jobs, roots, artifacts):
    """Delete only this batch's cache after every ZIP and CSV was verified."""
    targets = []
    for job in jobs:
        targets.extend(
            (path, data) for _, _, path in input_files(data, dataset, job, roots)
        )
        targets.append((data / VECTOR_ROOT / dataset / job["video_id"], data))
    for archive, mapping in artifacts:
        targets.extend([(archive, runtime.artifacts), (mapping, data)])
    # Validate the complete set before deleting anything, including symlink escapes.
    for path, root in targets:
        resolved = path.resolve()
        if not resolved.is_relative_to(root.resolve()) or resolved == root.resolve():
            raise ValueError(f"Cleanup path escapes batch cache: {path}")
    for path, _ in targets:
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink(missing_ok=True)


def run_batches(
    runtime,
    python,
    data,
    dataset,
    jobs,
    roots,
    *,
    batch_size=10,
    download_workers=3,
    embed_workers=2,
    cleanup=True,
):
    """Download -> embed -> verify ZIPs -> verify maps -> clean, batch by batch."""
    from tqdm.notebook import tqdm

    if batch_size < 1 or download_workers < 1 or not 1 <= embed_workers <= 4:
        raise ValueError(
            "Batch/download workers must be positive; embed workers must be 1–4"
        )
    jobs = sorted(jobs, key=lambda job: job["video_id"])
    numbers = [int(job["video_id"].removeprefix("LHE")) for job in jobs]
    if not jobs or numbers != list(range(numbers[0], numbers[-1] + 1)):
        raise ValueError("Expected one source video for every ID in the selected range")
    with tqdm(total=len(jobs), desc="Uploaded + verified", unit="video") as progress:
        for offset in range(0, len(jobs), batch_size):
            batch = jobs[offset : offset + batch_size]
            first, last = (
                numbers[offset],
                numbers[min(offset + batch_size, len(jobs)) - 1],
            )
            print(
                f"Batch {offset // batch_size + 1}: {batch[0]['video_id']}–"
                f"{batch[-1]['video_id']} ({len(batch)} videos)",
                flush=True,
            )
            runtime.stage = "download"
            download_batch(runtime, data, dataset, batch, roots, download_workers)
            runtime.stage = "embedding"
            run_logged(
                [
                    python,
                    "-u",
                    "-m",
                    "scripts.embed_shots",
                    "--data-root",
                    data,
                    "--dataset",
                    dataset,
                    "--start",
                    first,
                    "--end",
                    last,
                    "--workers",
                    embed_workers,
                    "--progress-json",
                ],
                cwd=runtime.backend,
                env=runtime.env,
                log_path=runtime.logs / "shots.log",
            )
            artifacts = [
                package_video(
                    data,
                    dataset,
                    job["video_id"],
                    runtime.artifacts / "shot" / f"{job['video_id']}.zip",
                )
                for job in batch
            ]
            runtime.stage = "upload"
            for archive, _ in tqdm(
                artifacts, desc="Upload + verify ZIP", unit="video", leave=False
            ):
                runtime.upload(roots["shot"], archive)
            for _, mapping in tqdm(
                artifacts, desc="Upload + verify CSV", unit="video", leave=False
            ):
                runtime.upload(roots["map_shot"], mapping)
            if cleanup:
                cleanup_batch(runtime, data, dataset, batch, roots, artifacts)
            progress.update(len(batch))
            print(
                f"Batch verified; local cache {'cleaned' if cleanup else 'retained'}.",
                flush=True,
            )
