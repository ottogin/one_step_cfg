#!/bin/bash
# Slurm 8-GPU training wrapper for EDM2 with CleanLagrangeLoss.
# Usage:
#   DATA=/path/to/img64.zip OUTROOT=/path/to/runs sbatch scripts/train.sbatch RUN DURATION [train_edm2.py args...]
#SBATCH --job-name=one-step-cfg
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=64
#SBATCH --mem=256G
#SBATCH --time=08:00:00
set -uo pipefail

RUN=$1; DUR=$2; shift 2
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY=${PYTHON:-python}
DATA=${DATA:?Set DATA=/path/to/img64.zip}
OUT=${OUTROOT:-$ROOT/runs}/$RUN
export OMP_NUM_THREADS=4 NCCL_NVLS_ENABLE=0
mkdir -p "$OUT"

cd "$ROOT/edm2"
$PY -m torch.distributed.run --standalone --nproc_per_node=8 train_edm2.py \
    --outdir="$OUT" --data="$DATA" --preset=edm2-img64-xs --cond=True \
    --duration="$DUR" --batch-gpu=256 --status=128Ki --seed=0 "$@"
