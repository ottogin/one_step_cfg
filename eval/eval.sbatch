#!/bin/bash
# Slurm array evaluation wrapper (FID, FD_DINOv2, DINOv2 precision/recall).
# Usage:
#   REAL_FEATS=/path/to/real_feats.npz sbatch --array=0-7 eval/eval.sbatch ENTRIES OUTDIR
#SBATCH --job-name=eval-cfg
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
set -uo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY=${PYTHON:-python}
REAL=${REAL_FEATS:?Set REAL_FEATS=/path/to/real_feats.npz}
export EDM2_CODE="$ROOT/edm2"
export MASTER_ADDR=127.0.0.1 MASTER_PORT=$((29500 + SLURM_ARRAY_TASK_ID + RANDOM % 500))
export RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 OMP_NUM_THREADS=4 NCCL_NVLS_ENABLE=0

$PY "$ROOT/eval/sweep.py" --entries "$1" --out "$2" \
    --task "$SLURM_ARRAY_TASK_ID" --ntasks "${SLURM_ARRAY_TASK_COUNT:-8}" \
    --real "$REAL" --num "${NUM:-10000}" --batch 512
