"""Bounded object batches and persistent, independent Detic GPU workers."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
from queue import Empty, Queue
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback

from scripts.notebook_progress import output_for
from scripts.progress import PREFIX

CONTROL = "ERS_OBJECT_WORKER "


def worker_main(arguments):
    from scripts.extract_objects import main as extract
    import torch

    torch.set_num_threads(2)
    extractor = extract([*arguments, "--prepare-only"])
    print(CONTROL + json.dumps({"event": "ready"}), flush=True)
    for line in sys.stdin:
        request = json.loads(line)
        if request is None:
            return
        video = request["video"]
        number = str(int(video.removeprefix("LHE")))
        try:
            extractor = extract(
                [*arguments, "--start", number, "--end", number], extractor=extractor
            )
        except Exception:
            traceback.print_exc()
            print(CONTROL + json.dumps({"event": "error", "video": video}), flush=True)
            raise
        print(CONTROL + json.dumps({"event": "done", "video": video}), flush=True)


class ObjectWorkers:
    """Keep one model per GPU and render all subprocess output on the main thread."""

    def __init__(self, runtime, executable, arguments, gpu_ids=None):
        self.runtime, self.executable = runtime, executable
        self.arguments = [str(arg) for arg in arguments]
        if gpu_ids is None:
            count = int(
                subprocess.check_output(
                    [
                        str(executable),
                        "-c",
                        "import torch; print(torch.cuda.device_count())",
                    ],
                    env=runtime.env,
                    text=True,
                ).strip()
            )
            gpu_ids = list(range(min(count, 2)))
        self.gpu_ids = list(gpu_ids)
        if (
            not self.gpu_ids
            or any(not isinstance(gpu, int) or gpu < 0 for gpu in self.gpu_ids)
            or len(set(self.gpu_ids)) != len(self.gpu_ids)
        ):
            raise ValueError("Enable Kaggle GPU; GPU_IDS must contain distinct devices")
        self.events = Queue()
        self.processes, self.outputs, self.readers = {}, {}, []

    def _read(self, gpu, process):
        try:
            for line in process.stdout:
                self.events.put((gpu, line))
        finally:
            self.events.put((gpu, None))

    def _next(self, timeout=1800):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                gpu, line = self.events.get(timeout=1)
            except Empty:
                continue
            if line is None:
                raise RuntimeError(f"GPU {gpu} worker exited; see object-gpu-{gpu}.log")
            if line.startswith(CONTROL):
                item = json.loads(line[len(CONTROL) :])
                if item["event"] == "error":
                    raise RuntimeError(
                        f"GPU {gpu} failed on {item['video']}; local batch retained"
                    )
                return gpu, item
            if line.startswith(PREFIX):
                item = json.loads(line[len(PREFIX) :])
                if item.get("event") == "progress":
                    item["desc"] = f"GPU {gpu} | {item['desc']}"
                elif "message" in item:
                    item["message"] = f"[GPU {gpu}] {item['message']}"
                line = PREFIX + json.dumps(item, ensure_ascii=False) + "\n"
            else:
                line = f"[GPU {gpu}] {line}"
            self.outputs[gpu].feed(line)
        raise TimeoutError(
            "Detic worker did not finish within 30 minutes; local batch retained"
        )

    def __enter__(self):
        try:
            for gpu in self.gpu_ids:
                self.outputs[gpu] = output_for(
                    self.runtime.logs / f"object-gpu-{gpu}.log", plain_logs=True
                )
                print(f"Loading Detic on GPU {gpu}", flush=True)
                # Preserve an existing CUDA visibility mapping, including GPU UUIDs.
                visible = self.runtime.env.get("CUDA_VISIBLE_DEVICES")
                device = visible.split(",")[gpu] if visible else str(gpu)
                process = subprocess.Popen(
                    [
                        str(self.executable),
                        "-u",
                        "-m",
                        "scripts.object_notebook",
                        "--worker-arguments",
                        json.dumps(self.arguments),
                    ],
                    cwd=self.runtime.backend,
                    env={
                        **self.runtime.env,
                        "CUDA_VISIBLE_DEVICES": device,
                        "MPLBACKEND": "Agg",
                        "OMP_NUM_THREADS": "1",
                        "OPENBLAS_NUM_THREADS": "1",
                        "MKL_NUM_THREADS": "1",
                    },
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                )
                self.processes[gpu] = process
                reader = threading.Thread(
                    target=self._read, args=(gpu, process), daemon=True
                )
                reader.start()
                self.readers.append(reader)
                ready_gpu, event = self._next()
                if ready_gpu != gpu or event["event"] != "ready":
                    raise RuntimeError("Unexpected Detic worker startup event")
                print(f"GPU {gpu} ready; model stays loaded across batches", flush=True)
            return self
        except BaseException:
            self.close()
            raise

    def run(self, videos):
        from tqdm.notebook import tqdm

        pending = iter(videos)
        busy = {}

        def dispatch(gpu):
            video = next(pending, None)
            if video is None:
                return
            process = self.processes[gpu]
            process.stdin.write(json.dumps({"video": video}) + "\n")
            process.stdin.flush()
            busy[gpu] = video
            print(f"[GPU {gpu}] START video {video}", flush=True)

        for gpu in self.processes:
            dispatch(gpu)
        with tqdm(total=len(videos), desc="Extracted videos", unit="video") as bar:
            while busy:
                gpu, event = self._next()
                if event != {"event": "done", "video": busy.get(gpu)}:
                    raise RuntimeError("Unexpected Detic worker completion event")
                del busy[gpu]
                bar.update(1)
                dispatch(gpu)

    def close(self):
        for process in self.processes.values():
            if process.poll() is None:
                try:
                    process.stdin.write("null\n")
                    process.stdin.flush()
                except (BrokenPipeError, OSError):
                    pass
        for process in self.processes.values():
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
        for reader in self.readers:
            reader.join(timeout=2)
        for process in self.processes.values():
            try:
                process.stdin.close()
            except OSError:
                pass
            process.stdout.close()

    def __exit__(self, *exc):
        self.close()


def clean_video(data, dataset, video):
    """Only remove the verified video's cache below the dedicated batch root."""
    if dataset not in {"V3C", "LHE"} or not re.fullmatch(r"\d{5}|LHE\d{2}", video):
        raise ValueError("Invalid video identity for cleanup")
    root = Path(data).resolve()
    paths = [
        root / kind / dataset / video
        for kind in ("keyframes", "objects", "masks", "object_spool")
    ]
    paths.append(root / "map_data/map_keyframe" / dataset / f"{video}.csv")
    paths.append(root / "masks" / dataset / f"{video}.npz")
    resolved = [path.resolve() for path in paths]
    if any(path == root or not path.is_relative_to(root) for path in resolved):
        raise ValueError("Cache cleanup cannot escape the batch root")
    for path in resolved:
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink(missing_ok=True)


def run_batches(
    runtime,
    workers,
    videos,
    *,
    data,
    dataset,
    keyframe_root,
    map_root,
    object_root,
    mask_root=None,
    batch_size=10,
    download_workers=3,
    upload_workers=5,
    cleanup=True,
):
    from tqdm.notebook import tqdm
    from scripts.drive_artifacts import package_objects
    from scripts.keyframe_artifacts import validate_keyframe_artifacts
    from scripts.notebook_runtime import unpack_keyframes

    if min(batch_size, download_workers, upload_workers) < 1:
        raise ValueError("Batch size and worker counts must be positive")
    data = Path(data)
    if mask_root and mask_root == object_root:
        raise ValueError("Choose separate object and mask folders")

    def keyframes(video):
        archive = runtime.downloads / f"{video}.zip"
        runtime.download(keyframe_root, archive.name, archive)
        unpack_keyframes(archive, data / "keyframes" / dataset / video)
        archive.unlink()

    def maps(video):
        runtime.download(
            map_root,
            f"{video}.csv",
            data / "map_data/map_keyframe" / dataset / f"{video}.csv",
        )
        validate_keyframe_artifacts(data, dataset, video)

    def upload(video):
        output = runtime.artifacts / f"{video}.zip"
        if mask_root:
            masks = data / "masks" / dataset / f"{video}.npz"
            if not masks.is_file():
                raise FileNotFoundError(masks)
            output = data / "objects" / dataset / f"{video}.json"
            if not output.is_file():
                raise FileNotFoundError(output)
            runtime.upload(mask_root, masks, verify=False)
        else:
            package_objects(data, dataset, video, output)
        runtime.upload(object_root, output, verify=False)
        if cleanup:
            clean_video(data, dataset, video)
            output.unlink()

    def parallel(task, batch, description, *, limit=download_workers, progress=None):
        with ThreadPoolExecutor(max_workers=limit) as executor:
            futures = [executor.submit(task, video) for video in batch]
            for future in tqdm(
                as_completed(futures),
                total=len(futures),
                desc=description,
                unit="video",
            ):
                future.result()
                if progress is not None:
                    progress.update(1)

    with tqdm(total=len(videos), desc="Uploaded", unit="video") as total:
        for start in range(0, len(videos), batch_size):
            batch = videos[start : start + batch_size]
            print(
                f"Batch {start // batch_size + 1}: {batch[0]}–{batch[-1]} ({len(batch)} videos)",
                flush=True,
            )
            runtime.stage = "download-keyframes"
            parallel(keyframes, batch, "Download + unpack keyframes")
            runtime.stage = "download-maps"
            parallel(maps, batch, "Download maps + validate")
            workers.run(batch)
            runtime.stage = "upload"
            parallel(upload, batch, "Upload NPZ + JSON" if mask_root else "Package + upload", limit=upload_workers, progress=total)
            print(
                (
                    "Batch complete; local cache cleaned."
                    if cleanup
                    else "Batch complete; local cache retained."
                ),
                flush=True,
            )


def convert_batches(runtime, videos, source, destinations, convert, *,
                    batch_size=50, downloads=8, workers=2, uploads=5, skip_existing=True):
    """Transfer only one batch at a time. Publish mask before its JSON references."""
    from tempfile import TemporaryDirectory
    from tqdm.auto import tqdm

    if min(batch_size, downloads, workers, uploads) < 1:
        raise ValueError("Batch size and worker counts must be positive")
    if not source or not destinations or len(set([source, *destinations])) != len(destinations) + 1:
        raise ValueError("Source and destination Drive folders must be distinct")
    pending = list(videos)
    if skip_existing:
        for dest, suffix in zip(destinations, [".json", ".npz"] if len(destinations) == 2 else [".zip"], strict=True):
            names = {e["Name"] for e in runtime.listing(dest) if e["Size"] > 0}
            if dest == destinations[0]:
                complete = set(videos)
            complete &= {v for v in videos if v + suffix in names}
        pending = [v for v in pending if v not in complete]
    print(f"Selected {len(videos)} | skipped {len(videos) - len(pending)} | pending {len(pending)}")
    failed = []
    log = runtime.logs / "conversion-errors.jsonl"

    def run(stage, items, fn, limit):
        runtime.stage = stage
        ok = {}
        with ThreadPoolExecutor(max_workers=limit) as pool:
            jobs = {pool.submit(fn, v): v for v in items}
            for job in tqdm(as_completed(jobs), total=len(jobs), desc=stage, unit="video"):
                video = jobs[job]
                try:
                    ok[video] = job.result()
                except Exception as exc:
                    failed.append(video)
                    with log.open("a", encoding="utf-8") as stream:
                        print(json.dumps(dict(video=video, stage=stage, error=str(exc))), file=stream)
                    tqdm.write(f"{video} | {stage} failed | see {log}")
        return ok

    with tqdm(total=len(pending), desc="Processed", unit="video") as progress:
        for start in range(0, len(pending), batch_size):
            batch = pending[start:start + batch_size]
            print(f"Batch {start // batch_size + 1} | {batch[0]}–{batch[-1]}", flush=True)
            with TemporaryDirectory(dir=runtime.work, prefix="convert-") as temp:
                output = Path(temp)
                def download(v):
                    return runtime.download(source, v + ".zip", output / "input" / (v + ".zip"))

                def process(v):
                    files = convert(inputs[v], output, v)
                    if len(files) != len(destinations):
                        raise ValueError("Incorrect number of output files")
                    inputs[v].unlink()
                    return files

                def upload(v):
                    for dest, path in reversed(list(zip(destinations, results[v]))):
                        runtime.upload(dest, path, verify=False)

                inputs = run("Download ZIP", batch, download, downloads)
                results = run("Convert", inputs, process, workers)
                run("Upload", results, upload, uploads)
            progress.update(len(batch))
            progress.set_postfix(failed=len(failed))
    print(f"Uploaded {len(pending) - len(failed)} | failed {len(failed)}")
    if failed:
        print(f"Retry by rerunning this cell. Log: {log}")
    return failed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-arguments", required=True)
    worker_main(json.loads(parser.parse_args().worker_arguments))
