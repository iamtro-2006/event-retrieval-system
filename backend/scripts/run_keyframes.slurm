#!/usr/bin/env bash
#SBATCH --job-name=keyframe-8001-28450
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --qos=mig2-35
#SBATCH --gres=gpu:2g.35gb:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?Submit from the project root}/backend"
BASE="/datastore/$USER"
WORK="$BASE/jobs/keyframe-embedding/v3c-8001-28450"
source "$BASE/venvs/shot-embedding/bin/activate"
export HF_HOME="$BASE/models/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_XET_CACHE="$HF_HOME/xet"
export TMPDIR="$WORK/tmp"
export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
mkdir -p "$TMPDIR"
echo "Job=$SLURM_JOB_ID Host=$(hostname) GPU=${CUDA_VISIBLE_DEVICES:-unset} Work=$WORK"
exec python -u -m scripts.embed_keyframes \
    --work "$WORK" --config "$BASE/jobs/shot-embedding/rclone.conf" \
    --start 8001 --end 28450 --batch-size 50 --requests 16 --transfers 4
