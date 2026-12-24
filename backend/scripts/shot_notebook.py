"""Shared shot batches for the Kaggle notebook and a single Slurm job."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
import csv
import json
import os
from pathlib import Path
from queue import Queue
import shutil
import subprocess
import time
from urllib.parse import urlparse
import zipfile

from scripts.notebook_progress import output_for, run_logged

MODEL_ID = "Qwen/Qwen3-VL-Embedding-2B"
VECTOR_ROOT = "embeddings/embeddings_qwen3_vl_embedding_2b_vllm/shot"


def progress_for(runtime):
    if getattr(runtime, "terminal", False):
        from tqdm import tqdm
    else:
        from tqdm.notebook import tqdm
    return tqdm


def transfer_settings(work, batch_size, upload_workers):
    """Allow a pending Slurm job to read updated transfer settings at startup."""
    settings = {"batch_size": batch_size, "upload_workers": upload_workers}
    path = Path(work) / "run-config.json"
    if path.is_file():
        overrides = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(overrides, dict) or set(overrides) - set(settings):
            raise ValueError(
                "run-config.json accepts only batch_size and upload_workers"
            )
        settings.update(overrides)
    if type(settings["batch_size"]) is not int or settings["batch_size"] < 1:
        raise ValueError("batch_size must be a positive integer")
    if (
        type(settings["upload_workers"]) is not int
        or not 1 <= settings["upload_workers"] <= 8
    ):
        raise ValueError("upload_workers must be an integer from 1 to 8")
    return settings


def failure_report(runtime):
    job = os.environ.get("SLURM_JOB_ID", "local")
    path = runtime.logs / f"failed_videos_{job}_{time.time_ns()}.csv"
    with path.open("x", encoding="utf-8", newline="") as stream:
        csv.writer(stream).writerow(
            ["video_id", "reason", "video_fps", "map_fps", "max_diff_sec", "stage", "message"]
        )
    print(f"Failed videos: {path}", flush=True)
    return path


def record_failure(report, video, stage, error):
    import errno
    import httpx

    if report is None or isinstance(error, (
        MemoryError, PermissionError, ImportError, ConnectionError, httpx.TransportError
    )):
        raise error
    if isinstance(error, OSError) and error.errno in {
        errno.ENOSPC, errno.EDQUOT, errno.EMFILE, errno.ENFILE, errno.ENOMEM, errno.EROFS
    }:
        raise error
    if isinstance(error, httpx.HTTPStatusError) and error.response.status_code not in (400, 413, 422):
        raise error
    if isinstance(error, subprocess.CalledProcessError):
        message = error.stderr or f"exit status {error.returncode}"
    else:
        message = str(error)
    message = " ".join(str(message).split())[-400:]
    details = getattr(error, "details", None)
    reason = "timeline_mismatch" if details else type(error).__name__
    with report.open("a", encoding="utf-8", newline="") as stream:
        csv.writer(stream).writerow(
            (video, reason, *(details or ("", "", "")), stage, message)
        )
    print(f"{video} SKIP | {stage} | {reason}: {message}", flush=True)


def upload_group(runtime, folder, paths, workers, description, report=None):
    failed = set()
    tqdm = progress_for(runtime)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(runtime.upload, folder, path): path for path in paths}
        for future in tqdm(as_completed(futures), total=len(futures), desc=description, unit="video", leave=False):
            try:
                future.result()
            except Exception as error:
                video = futures[future].stem
                record_failure(report, video, description, error)
                failed.add(video)
    return failed


def stop_process(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


@contextmanager
def model_server(runtime, executable, workers, timeout=1800, *, keyframes=False):
    """Keep one model resident; terminal jobs preserve Slurm's GPU assignment."""
    import httpx

    tqdm = progress_for(runtime)

    url = runtime.env["QWEN_VLLM_URL"]
    try:
        response = httpx.get(f"{url}/models", timeout=2)
    except httpx.HTTPError:
        pass
    else:
        raise RuntimeError(
            f"Server port is already in use: {url}. Stop it before rerunning."
        )

    log_path = runtime.work / ("vllm-keyframes.log" if keyframes else "vllm-shots.log")
    terminal = getattr(runtime, "terminal", False)
    panel = None if terminal else output_for(log_path)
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
        '{"image":1,"video":0}' if keyframes else '{"image":8}',
        "--max-num-seqs",
        str(workers),
        "--max-model-len",
        "8192",
        "--port",
        str(urlparse(url).port or 8002),
        "--host",
        "127.0.0.1",
    ]
    gpu_env = runtime.env if terminal else {**runtime.env, "CUDA_VISIBLE_DEVICES": "0"}
    print(
        f"Starting model | allocated GPU={gpu_env.get('CUDA_VISIBLE_DEVICES', 'default')} | full log: {log_path}",
        flush=True,
    )
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            [str(value) for value in command],
            cwd=runtime.backend,
            env=gpu_env,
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
                        if terminal:
                            print(line, end="", flush=True)
                        else:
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


def download_batch(runtime, data, dataset, jobs, roots, workers, report=None):
    tqdm = progress_for(runtime)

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
                futures = {pool.submit(prepare, job): job["video_id"] for job in jobs}
                for future in as_completed(futures):
                    try:
                        future.result()
                    except Exception as error:
                        record_failure(report, futures[future], "download", error)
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
    upload_workers=1,
    cleanup=True,
):
    """Download -> embed -> upload both artifacts -> clean, batch by batch."""
    tqdm = progress_for(runtime)

    if (
        batch_size < 1
        or download_workers < 1
        or not 1 <= embed_workers <= 4
        or not 1 <= upload_workers <= 8
    ):
        raise ValueError(
            "Batch/download workers must be positive; embed workers 1–4; upload workers 1–8"
        )
    jobs = sorted(jobs, key=lambda job: job["video_id"])
    numbers = [int(job["video_id"].removeprefix("LHE")) for job in jobs]
    if not jobs or numbers != list(range(numbers[0], numbers[-1] + 1)):
        raise ValueError("Expected one source video for every ID in the selected range")
    terminal = getattr(runtime, "terminal", False)
    skipped = set()
    report = failure_report(runtime) if terminal else None
    with tqdm(
        total=len(jobs),
        desc="Processed" if terminal else "Uploaded + verified",
        unit="video",
    ) as progress:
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
            download_batch(runtime, data, dataset, batch, roots, download_workers, report)
            runtime.stage = "embedding"
            command = [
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
            ]
            if terminal:
                runtime.run([*command, "--timeline-log", report])
                with report.open(encoding="utf-8", newline="") as stream:
                    skipped = {row["video_id"] for row in csv.DictReader(stream)}
            else:
                run_logged(
                    [*command, "--progress-json"],
                    cwd=runtime.backend,
                    env=runtime.env,
                    log_path=runtime.logs / "shots.log",
                )
            ready = {}
            for job in batch:
                video = job["video_id"]
                if video in skipped:
                    continue
                try:
                    ready[video] = package_video(
                        data, dataset, video, runtime.artifacts / "shot" / f"{video}.zip"
                    )
                except Exception as error:
                    record_failure(report, video, "package", error)
                    skipped.add(video)

            runtime.stage = "upload"
            for index, (key, kind) in enumerate((("shot", "ZIP"), ("map_shot", "CSV"))):
                paths = [pair[index] for video, pair in ready.items() if video not in skipped]
                if paths:
                    skipped.update(upload_group(
                        runtime, roots[key], paths, upload_workers,
                        f"Upload {kind}" if terminal else f"Upload + verify {kind}", report,
                    ))
            completed = [job for job in batch if job["video_id"] not in skipped]
            artifacts = [ready[job["video_id"]] for job in completed]
            if cleanup:
                cleanup_batch(runtime, data, dataset, completed, roots, artifacts)
            if terminal:
                progress.set_description(f"Processed (skipped: {len(skipped)})")
                print(
                    f"Batch uploaded: {len(completed)}/{len(batch)} | "
                    f"Skipped: {len(batch) - len(completed)}",
                    flush=True,
                )
            progress.update(len(batch))
            if not terminal:
                print(f"Batch verified; local cache {'cleaned' if cleanup else 'retained'}.", flush=True)
    if terminal:
        print(f"Uploaded: {len(jobs) - len(skipped)} | Skipped: {len(skipped)} | {report}", flush=True)


def main():
    """Run the existing batches inside one Slurm allocation, without widgets."""
    import argparse
    import signal
    import socket
    import sys
    from scripts.drive_artifacts import video_ids
    from scripts.notebook_runtime import NotebookRuntime
    from src.keyframe_extraction.remote_jobs import (
        select_gdrive_jobs,
        select_remote_jobs,
        v3c_range_selection,
    )

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--remote", default="iamtro")
    parser.add_argument("--dataset", choices=("V3C", "LHE"), default="V3C")
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--end", type=int, required=True)
    parser.add_argument("--embed-workers", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--upload-workers", type=int, choices=range(1, 9), default=4)
    parser.add_argument("--download-workers", type=int, default=3)
    parser.add_argument("--keep-cache", action="store_true")
    args = parser.parse_args()
    try:
        settings = transfer_settings(args.work, args.batch_size, args.upload_workers)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    args.batch_size = settings["batch_size"]
    args.upload_workers = settings["upload_workers"]
    selected = video_ids(args.dataset, args.start, args.end)
    if args.batch_size < 1 or args.download_workers < 1:
        parser.error("Batch size and download workers must be positive")
    if not os.environ.get("SLURM_JOB_ID"):
        parser.error("Submit via sbatch; do not run GPU work on the login node")
    if not args.config.is_file():
        parser.error(f"Missing rclone config: {args.config}")
    for program in ("vllm", "ffmpeg", "ffprobe"):
        if not shutil.which(program):
            parser.error(f"Missing program: {program}")

    class TerminalRuntime(NotebookRuntime):
        terminal = True

        def run(self, command, *, cwd=None, env=None, check=True, text=True, **kwargs):
            command = [str(value) for value in command]
            child_env = {**self.env, **(env or {})}
            if kwargs or not check or not text:
                return subprocess.run(
                    command,
                    cwd=cwd or self.backend,
                    env=child_env,
                    check=check,
                    text=text,
                    **kwargs,
                )
            with (self.logs / f"{self.stage}.log").open("a", encoding="utf-8") as log:
                process = subprocess.Popen(
                    command,
                    cwd=cwd or self.backend,
                    env=child_env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                )
                try:
                    for line in process.stdout:
                        with self._log_lock:
                            print(line, end="", flush=True)
                            log.write(line)
                            log.flush()
                    result = subprocess.CompletedProcess(command, process.wait())
                    result.check_returncode()
                    return result
                finally:
                    stop_process(process)
                    process.stdout.close()

        def upload(self, folder_id, path, name=None):
            path = Path(path)
            self.run(
                [
                    *self.remote_args(folder_id),
                    "copyto",
                    path,
                    self.remote + (name or path.name),
                    "--retries",
                    "3",
                    "--stats",
                    "5s",
                    "--stats-one-line",
                    "--stats-log-level",
                    "NOTICE",
                ]
            )

    def terminate(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, terminate)
    runtime = TerminalRuntime(args.work, Path(__file__).resolve().parents[1])
    # Jobs on different GPUs can share a compute node; avoid a fixed server port.
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        model_port = listener.getsockname()[1]
    runtime.env.update(
        {
            "ERS_NOTEBOOK_PROGRESS": "0",
            "HF_HOME": os.environ.get(
                "HF_HOME", str(Path.home() / ".cache/huggingface")
            ),
            "QWEN_VLLM_URL": f"http://127.0.0.1:{model_port}/v1",
        }
    )
    # A shared work directory must never be processed by two jobs concurrently.
    import fcntl

    with (runtime.work / "run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("This work directory is already in use by another job")
        runtime.prepare_drive(args.config, remote=args.remote)
        roots = {
            "videos": runtime.root(args.dataset, "videos"),
            "scenes": runtime.root(args.dataset, "scenes"),
            "map_keyframes": runtime.root(args.dataset, "map_keyframes"),
            "shot": runtime.root(args.dataset, "shot_embeddings", create=True),
            "map_shot": runtime.root(args.dataset, "map_shot", create=True),
        }
        entries = runtime.listing(roots["videos"], recursive=True)
        if args.dataset == "V3C":
            groups, ranges = v3c_range_selection(args.start, args.end)
            jobs = select_gdrive_jobs(entries, groups, ranges)
        else:
            jobs = select_remote_jobs(entries, args.start, args.end)
        if sorted(job["video_id"] for job in jobs) != selected:
            raise ValueError("Expected exactly one source video per selected ID")
        print(
            f"Job={os.environ['SLURM_JOB_ID']} | {args.dataset} "
            f"{selected[0]}–{selected[-1]} | {len(jobs)} videos | "
            f"8 frames/shot | {args.embed_workers} concurrent shots",
            flush=True,
        )
        print(
            f"Transfer settings: {args.batch_size} videos/batch | "
            f"{args.download_workers} downloads | {args.upload_workers} uploads",
            flush=True,
        )
        print(
            f"Drive destinations: ZIP={roots['shot']} CSV={roots['map_shot']}",
            flush=True,
        )
        with model_server(runtime, shutil.which("vllm"), args.embed_workers):
            run_batches(
                runtime,
                sys.executable,
                runtime.work / "batch_data",
                args.dataset,
                jobs,
                roots,
                batch_size=args.batch_size,
                download_workers=args.download_workers,
                embed_workers=args.embed_workers,
                upload_workers=args.upload_workers,
                cleanup=not args.keep_cache,
            )
        print("DONE: shot batches processed.", flush=True)


if __name__ == "__main__":
    main()
