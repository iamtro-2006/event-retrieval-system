"""Install pinned Detic/Detectron2 sources using the active object Python runtime."""

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys

from src.object_extraction.detic import DETIC_COMMIT, DETECTRON_COMMIT


def run(command, **kwargs):
    # Notebook inline backends are unavailable in the isolated object runtime.
    env = {**os.environ, **kwargs.pop("env", {}), "MPLBACKEND": "Agg"}
    subprocess.run([str(value) for value in command], check=True, env=env, **kwargs)


def checkout(url, folder, revision):
    if not folder.exists():
        run(["git", "clone", "--filter=blob:none", url, folder])
    if subprocess.check_output(
        ["git", "-C", str(folder), "status", "--porcelain"], text=True
    ).strip():
        raise RuntimeError(f"Source checkout has local changes: {folder}")
    run(["git", "-C", folder, "checkout", "--detach", revision])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    args = parser.parse_args()
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    detic, detectron = work / "Detic", work / "detectron2"
    checkout("https://github.com/facebookresearch/Detic.git", detic, DETIC_COMMIT)
    checkout(
        "https://github.com/facebookresearch/detectron2.git",
        detectron,
        DETECTRON_COMMIT,
    )
    run(
        [
            "git",
            "-C",
            detic,
            "submodule",
            "update",
            "--init",
            "--recursive",
            "third_party/CenterNet2",
        ]
    )
    signature = dict(
        detic=DETIC_COMMIT,
        detectron2=DETECTRON_COMMIT,
        python=sys.version,
        torch=importlib.metadata.version("torch"),
        torchvision=importlib.metadata.version("torchvision"),
        executable=sys.executable,
    )
    stamp = work / "detic-runtime.json"
    if not stamp.is_file() or json.loads(stamp.read_text()) != signature:
        print("Build Detectron2 against the active PyTorch/CUDA runtime", flush=True)
        run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--no-build-isolation",
                "--no-deps",
                "-e",
                detectron,
            ],
            env={**os.environ, "MAX_JOBS": "2"},
        )
    probe = (
        "import torch; from detectron2 import _C; "
        "from centernet.config import add_centernet_config; "
        "from detic.config import add_detic_config; "
        "assert torch.cuda.is_available(), 'Enable Kaggle GPU'; "
        "print('Detic GPU ready:', torch.cuda.get_device_name(0))"
    )
    run(
        [sys.executable, "-c", probe],
        cwd=detic,
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join(
                [str(detic), str(detic / "third_party/CenterNet2")]
            ),
        },
    )
    temporary = stamp.with_suffix(".partial")
    temporary.write_text(json.dumps(signature, indent=2), encoding="utf-8")
    temporary.replace(stamp)
    print(f"DETIC_ROOT={detic}", flush=True)


if __name__ == "__main__":
    main()
