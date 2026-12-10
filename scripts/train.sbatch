#!/usr/bin/env bash
#SBATCH --job-name=brave-train
#SBATCH --output=logs/train-%j.log
#SBATCH --error=logs/train-%j.log
#SBATCH --account=hai-res
#SBATCH --partition=hai-res-l40s
#SBATCH --qos=hai-res-main
#SBATCH --time=23:59:59
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --export=ALL

set -euo pipefail

echo "========== BRAVE train.sbatch (job ${SLURM_JOB_ID:-local}) =========="

: "${RUN_NAME:?Set RUN_NAME to wandb/run folder name}"

BRAVE_ROOT="${BRAVE_ROOT:-/data/hai-res/p1long/BRAVE}"

# shellcheck disable=SC1091
source "${BRAVE_ROOT}/scripts/load_env.sh"

CONFIG="${CONFIG:-configs/brave.gin}"
OUT_PATH="${OUT_PATH:-${BRAVE_RUNS:-${BRAVE_ROOT}/runs}}"
BATCH="${BATCH:-32}"
WORKERS="${WORKERS:-8}"
CHANNELS="${CHANNELS:-1}"
MAX_STEPS="${MAX_STEPS:-1500000}"
SAVE_EVERY="${SAVE_EVERY:-500000}"
WANDB_PROJECT="${WANDB_PROJECT:-brave}"
WANDB_RUN_ID="${WANDB_RUN_ID:-}"
CKPT="${CKPT:-}"
# Single-domain: DB_PATH (or DB_PATH_X).
# Joint stratified: DB_PATH_X + DB_PATH_Y (DB_PATH aliases DB_PATH_X).
DB_PATH_X="${DB_PATH_X:-${DB_PATH:-}}"
DB_PATH_Y="${DB_PATH_Y:-}"
DOMAIN_X_FRACTION="${DOMAIN_X_FRACTION:-0.5}"
: "${DB_PATH_X:?Set DB_PATH or DB_PATH_X to preprocessed LMDB directory}"

# Multi-GPU: request more GPUs when submitting, e.g.
#   sbatch --gres=gpu:2 --cpus-per-task=16 --mem=64G scripts/train.sbatch
# Optional explicit ids: GPUS=0,1  (default: 0..N-1 from SLURM allocation)
# Per-GPU batch size is BATCH; global batch ≈ BATCH × num_gpus.
# To ~halve wall-clock to the same max_steps, keep global batch fixed
# (e.g. 1×GPU BATCH=32 → 2×GPU BATCH=16).
# Launch: plain python + Lightning subprocess DDP (same as prior working
# joint/fader multi-GPU jobs). Do not use torchrun here.

mkdir -p logs "${OUT_PATH}"

source "${BRAVE_ROOT}/scripts/slurm_env.sh"

GPU_TRAIN_ARGS=()
slurm_build_gpu_train_args GPU_TRAIN_ARGS

# Multi-GPU NCCL: disable P2P (helps some L40S nodes where peer access
# flaky under SLURM cgroup). Working joint jobs often ran without this;
# set NCCL_P2P_DISABLE=0 to override.
if [[ "${#GPU_TRAIN_ARGS[@]}" -gt 1 ]]; then
  export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
  export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
  echo "Multi-GPU NCCL: NCCL_P2P_DISABLE=${NCCL_P2P_DISABLE} NCCL_IB_DISABLE=${NCCL_IB_DISABLE}"
fi

cd "${BRAVE_ROOT}"

# On --requeue / walltime resume: if CKPT points at a run dir file, prefer the
# newest Lightning resume ckpt in that directory (epoch-epoch=*.ckpt / last.ckpt).
if [[ -n "${CKPT}" ]]; then
  _ckpt_dir="$(dirname "${CKPT}")"
  if [[ -d "${_ckpt_dir}" ]]; then
    _latest="$(
      ls -t \
        "${_ckpt_dir}"/epoch-epoch=*.ckpt \
        "${_ckpt_dir}"/last.ckpt \
        2>/dev/null | head -n 1 || true
    )"
    if [[ -n "${_latest}" && "${_latest}" != "${CKPT}" ]]; then
      echo "CKPT auto-refresh: ${CKPT} -> ${_latest}"
      CKPT="${_latest}"
    fi
  fi
  unset _ckpt_dir _latest
fi

echo "DB_PATH_X=${DB_PATH_X}"
if [[ -n "${DB_PATH_Y}" ]]; then
  echo "DB_PATH_Y=${DB_PATH_Y}"
  echo "DOMAIN_X_FRACTION=${DOMAIN_X_FRACTION}"
fi
echo "RUN_NAME=${RUN_NAME}"
echo "CONFIG=${CONFIG}"
echo "OUT_PATH=${OUT_PATH}"
echo "SAVE_EVERY=${SAVE_EVERY}"
echo "GPUs: ${GPU_TRAIN_ARGS[*]}"
if [[ -n "${CKPT}" ]]; then
  echo "WARNING: CKPT=${CKPT} (resuming — unset CKPT for a fresh run)"
fi
if [[ -n "${WANDB_RUN_ID}" ]]; then
  echo "WANDB_RUN_ID=${WANDB_RUN_ID}"
fi
python scripts/lmdb_duration.py "${DB_PATH_X}"
if [[ -n "${DB_PATH_Y}" ]]; then
  python scripts/lmdb_duration.py "${DB_PATH_Y}"
fi

TRAIN_ARGS=(
  --config="${CONFIG}"
  --name="${RUN_NAME}"
  --db_path_x="${DB_PATH_X}"
  --out_path="${OUT_PATH}"
  --batch="${BATCH}"
  --workers="${WORKERS}"
  --channels="${CHANNELS}"
  --max_steps="${MAX_STEPS}"
  --save_every="${SAVE_EVERY}"
  --wandb_project="${WANDB_PROJECT}"
  "${GPU_TRAIN_ARGS[@]}"
)
if [[ -n "${DB_PATH_Y}" ]]; then
  TRAIN_ARGS+=(--db_path_y="${DB_PATH_Y}" --domain_x_fraction="${DOMAIN_X_FRACTION}")
fi
if [[ -n "${WANDB_RUN_ID}" ]]; then
  TRAIN_ARGS+=(--wandb_run_id="${WANDB_RUN_ID}")
fi
if [[ -n "${CKPT}" ]]; then
  TRAIN_ARGS+=(--ckpt="${CKPT}")
fi
if [[ -n "${LOG_AUDIO_EVERY:-}" ]]; then
  TRAIN_ARGS+=(--log_audio_every_n_steps="${LOG_AUDIO_EVERY}")
fi

python RAVE/scripts/train.py "${TRAIN_ARGS[@]}"
