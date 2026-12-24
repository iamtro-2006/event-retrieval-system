#!/usr/bin/env bash
#SBATCH --job-name=shot-810-7475
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=3-00:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

# Submit with --gres set to a GPU type confirmed by sinfo on this cluster.
# No nested sbatch/srun: this process keeps the same allocation for all batches.
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    # Slurm copies this script to its spool; BASH_SOURCE is not the repo path there.
    PROJECT_ROOT="${SLURM_SUBMIT_DIR:?Submit from the repository root}"
else
    PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
fi
[[ -f "$PROJECT_ROOT/backend/requirements-vllm.txt" ]] || { echo "Run/submit from the repository root." >&2; exit 1; }
VENV="${SHOT_VENV:-/datastore/$USER/venvs/shot-embedding}"
export HF_HOME="${HF_HOME:-/datastore/$USER/models/huggingface}"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_XET_CACHE="$HF_HOME/xet"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false

START_VIDEO_ID=810
END_VIDEO_ID=7475
EMBED_WORKERS=4
BATCH_SIZE=20
DOWNLOAD_WORKERS=3
UPLOAD_WORKERS=4
WORK="${SHOT_WORK:-/datastore/$USER/jobs/shot-embedding/v3c-250-7475}"
CONFIG="${RCLONE_CONFIG:-/datastore/$USER/jobs/shot-embedding/rclone.conf}"

if [[ "${1:-}" == setup ]]; then
    command -v python3.12 >/dev/null || { echo "Python 3.12 is required; load the cluster's Python module first." >&2; exit 1; }
    [[ -x "$VENV/bin/python" ]] || python3.12 -m venv "$VENV"
    export PATH="$VENV/bin:$PATH"
    if ! command -v ffmpeg >/dev/null || ! command -v ffprobe >/dev/null; then
        # BtbN builds are linked from ffmpeg.org/download.html. Install only in this venv.
        "$VENV/bin/python" - "$VENV" <<'PY'
from pathlib import Path
import shutil
import sys
import tarfile
import urllib.request

venv = Path(sys.argv[1])
archive = venv / "ffmpeg-tools.tar.xz"
url = "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-linux64-gpl.tar.xz"
print("Downloading FFmpeg/FFprobe for the shot environment", flush=True)
urllib.request.urlretrieve(url, archive)
with tarfile.open(archive) as bundle:
    for name in ("ffmpeg", "ffprobe"):
        members = [m for m in bundle.getmembers() if m.isfile() and Path(m.name).name == name]
        if len(members) != 1:
            raise RuntimeError(f"Expected one {name} binary")
        target = venv / "bin" / name
        with bundle.extractfile(members[0]) as source, target.open("wb") as output:
            shutil.copyfileobj(source, output)
        target.chmod(0o755)
archive.unlink()
PY
    fi
    ffmpeg -version
    ffprobe -version
    "$VENV/bin/python" -m pip install --no-cache-dir --upgrade pip
    "$VENV/bin/python" -m pip install --no-cache-dir -r "$PROJECT_ROOT/backend/requirements-vllm.txt" httpx numpy pandas Pillow tqdm
    "$VENV/bin/python" -m pip check
    mkdir -p "$HF_HUB_CACHE" "$HF_XET_CACHE"
    "$VENV/bin/python" -c 'from huggingface_hub import snapshot_download; print(snapshot_download("Qwen/Qwen3-VL-Embedding-2B"))'
    echo "Environment ready: $VENV"
    exit 0
fi

[[ -n "${SLURM_JOB_ID:-}" ]] || { echo "Use sbatch --gres=<confirmed GPU resource> backend/scripts/run_shots.slurm" >&2; exit 1; }
[[ -x "$VENV/bin/python" ]] || { echo "Run bash backend/scripts/run_shots.slurm setup first." >&2; exit 1; }
[[ -f "$CONFIG" ]] || { echo "Missing rclone config: $CONFIG" >&2; exit 1; }
source "$VENV/bin/activate"
mkdir -p "$WORK" "$HF_HUB_CACHE" "$HF_XET_CACHE"
export TMPDIR="$WORK/tmp"
mkdir -p "$TMPDIR"
cd "$PROJECT_ROOT/backend"

echo "Job=$SLURM_JOB_ID Host=$(hostname) GPU=${CUDA_VISIBLE_DEVICES:-unset}"
# This check runs only on the compute node inside the allocated job.
python - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit("No CUDA GPU allocated; submit with the correct --gres option")
name = torch.cuda.get_device_name(0)
print("Allocated device:", name, flush=True)
if "H200" not in name.upper():
    raise SystemExit("Expected an H200 allocation; check the cluster GPU resource type")
PY

exec python -u -m scripts.shot_notebook \
    --work "$WORK" --config "$CONFIG" --remote iamtro \
    --dataset V3C --start "$START_VIDEO_ID" --end "$END_VIDEO_ID" \
    --embed-workers "$EMBED_WORKERS" \
    --batch-size "$BATCH_SIZE" --download-workers "$DOWNLOAD_WORKERS" \
    --upload-workers "$UPLOAD_WORKERS"
