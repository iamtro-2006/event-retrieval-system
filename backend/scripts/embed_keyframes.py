"""Run notebook 02's image encoder in one Slurm allocation, directly from Drive ZIPs."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import stat
import subprocess
import zipfile

import numpy as np
from tqdm import tqdm

from scripts.notebook_runtime import NotebookRuntime
from scripts.shot_notebook import failure_report, model_server, record_failure


def embed_archive(source, output, encoder, requests):
    """Read at most one request group at a time and atomically publish the result."""
    video = source.stem
    partial = output.with_suffix(".zip.partial")
    with zipfile.ZipFile(source) as images:
        names = sorted(info.filename for info in images.infolist() if not info.is_dir())
        if not names or len(set(names)) != len(names):
            raise ValueError(f"{source}: empty or duplicate frame names")
        for name in names:
            if not re.fullmatch(r"[0-9]{6}\.jpg", name) or stat.S_ISLNK(images.getinfo(name).external_attr >> 16):
                raise ValueError(f"{source}: unexpected keyframe {name}")
        with zipfile.ZipFile(partial, "w", compression=zipfile.ZIP_STORED) as result:
            for offset in range(0, len(names), requests):
                group = names[offset:offset + requests]
                paths = [zipfile.Path(images, name) for name in group]
                vectors = encoder.encode_image_paths(paths)
                if (vectors.shape != (len(group), 1024) or vectors.dtype != np.float32
                        or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-3, rtol=0)):
                    raise ValueError(f"{video}: invalid vectors at frame {group[0]}")
                for name, vector in zip(group, vectors, strict=True):
                    with result.open(f"{video}/{Path(name).stem}.npy", "w") as stream:
                        np.save(stream, vector, allow_pickle=False)
    partial.replace(output)
    return len(names)


def transfer(runtime, folder, path, upload):
    remote = runtime.remote + path.name
    endpoints = [path, remote] if upload else [remote, path]
    subprocess.run(
        [*runtime.remote_args(folder), "copyto", *endpoints, "--retries", "3",
         "--stats", "15s", "--stats-one-line", "--stats-log-level", "NOTICE"],
        env=runtime.env, check=True,
    )


def batches(runtime, encoder, args):
    source = runtime.root("V3C", "keyframes")
    destination = runtime.root("V3C", "keyframe_embeddings")
    if not source or not destination or source == destination:
        raise ValueError("Expected separate input and output Drive folders")
    report = failure_report(runtime)
    receipt = runtime.work / "uploaded.txt"
    done = set(receipt.read_text().splitlines()) if receipt.exists() else set()
    videos = [f"{n:05d}" for n in range(args.start, args.end + 1)]
    print(f"Keyframes {videos[0]}–{videos[-1]} | batch={args.batch_size} | "
          f"requests={args.requests} | transfers={args.transfers} | ZIP destination={destination}")
    with ThreadPoolExecutor(max_workers=args.transfers) as pool, tqdm(
        total=len(videos), initial=sum(v in done for v in videos), desc="Uploaded", unit="video"
    ) as total:
        for offset in range(0, len(videos), args.batch_size):
            batch = [v for v in videos[offset:offset + args.batch_size] if v not in done]
            if not batch:
                continue
            print(f"Batch {offset // args.batch_size + 1}: {batch[0]}–{batch[-1]} ({len(batch)} videos)")
            inputs = {v: runtime.downloads / f"{v}.zip" for v in batch}
            outputs = {v: runtime.artifacts / f"{v}.zip" for v in batch}
            failed = set()
            downloads = {
                pool.submit(transfer, runtime, source, inputs[v], False): v
                for v in batch if not outputs[v].exists()
            }
            for future in tqdm(as_completed(downloads), total=len(downloads), desc="Download", unit="zip"):
                try:
                    future.result()
                except Exception as error:
                    video = downloads[future]
                    record_failure(report, video, "download", error)
                    failed.add(video)
            for video in tqdm(batch, desc="Embedding", unit="video"):
                if video in failed or outputs[video].exists():
                    continue
                try:
                    count = embed_archive(inputs[video], outputs[video], encoder, args.requests)
                    print(f"{video} DONE | frames={count}")
                except Exception as error:
                    record_failure(report, video, "embedding", error)
                    failed.add(video)
                    outputs[video].with_suffix(".zip.partial").unlink(missing_ok=True)
            uploads = {
                pool.submit(transfer, runtime, destination, outputs[v], True): v
                for v in batch if v not in failed
            }
            with receipt.open("a", encoding="ascii") as log:
                for future in tqdm(as_completed(uploads), total=len(uploads), desc="Upload", unit="zip"):
                    video = uploads[future]
                    try:
                        future.result()
                    except Exception as error:
                        record_failure(report, video, "upload", error)
                        failed.add(video)
                        continue
                    print(video, file=log, flush=True)
                    inputs[video].unlink(missing_ok=True)
                    outputs[video].unlink()
                    total.update()
            print(f"Batch complete | uploaded={total.n}/{len(videos)} | skipped in batch={len(failed)}")


def main():
    import fcntl
    import torch
    from src.embedding_extraction.models.backends.qwen_vllm import QwenVllmEncoder

    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("work", "config"):
        parser.add_argument("--" + field, required=True, type=Path)
    for field in ("start", "end", "batch-size", "requests", "transfers"):
        parser.add_argument("--" + field, required=True, type=int)
    args = parser.parse_args()
    if not 1 <= args.start <= args.end <= 28450 or min(args.batch_size, args.requests, args.transfers) < 1:
        parser.error("Invalid range or concurrency")
    if not os.environ.get("SLURM_JOB_ID") or not torch.cuda.is_available():
        parser.error("Requires a Slurm GPU job")
    print("Allocated device:", torch.cuda.get_device_name(0))
    runtime = NotebookRuntime(args.work, Path(__file__).resolve().parents[1])
    runtime.terminal = True

    def terminate(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, terminate)
    with (runtime.work / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            url = f"http://127.0.0.1:{sock.getsockname()[1]}/v1"
        runtime.env.update(HF_HOME=os.environ["HF_HOME"], QWEN_VLLM_URL=url, ERS_NOTEBOOK_PROGRESS="0")
        runtime.prepare_drive(args.config, remote="iamtro")
        with model_server(runtime, shutil.which("vllm"), args.requests, keyframes=True):
            with closing(QwenVllmEncoder(url=url)) as encoder:
                batches(runtime, encoder, args)


if __name__ == "__main__":
    main()
