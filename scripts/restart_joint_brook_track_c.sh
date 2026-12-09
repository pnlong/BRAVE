#!/usr/bin/env bash
# Restart joint-embedding Track C (babbling_brook) from the ~76k last.ckpt.
# Run on a SLURM login node (sbatch required):
#   bash scripts/restart_joint_brook_track_c.sh
#
# Resumes:
#   .../joint_tap_babbling_brook_cyc_joint_hyblat_b7981e88b7/last.ckpt
# into whatever gin-hash dir the current configs produce (rename changed the hash).
# Cancels a stuck prior job if STUCK_JOB is set (default 3364246).

set -euo pipefail

BRAVE_ROOT="${BRAVE_ROOT:-/data/hai-res/p1long/BRAVE}"
BRAVE_STORAGE="${BRAVE_STORAGE:-/data/hai-res/p1long/BRAVE-data}"
cd "${BRAVE_ROOT}"

# shellcheck disable=SC1091
source "${BRAVE_ROOT}/scripts/load_env.sh"
# shellcheck disable=SC1091
source "${BRAVE_ROOT}/scripts/env.sh"

STUCK_JOB="${STUCK_JOB:-3364246}"
RESUME_CKPT="${RESUME_CKPT:-${BRAVE_STORAGE}/joint_tap_babbling_brook/runs/joint_tap_babbling_brook_cyc_joint_hyblat_b7981e88b7/last.ckpt}"
WANDB_RUN_ID="${WANDB_RUN_ID:-76vpyfwa}"

ACCOUNT="${ACCOUNT:-csail}"
PARTITION="${PARTITION:-csail-shared-l40s,csail-shared-a100,csail-shared-h100,csail-shared-h200}"
QOS="${QOS:-shared-if-available}"
TIME="${TIME:-1-00:00:00}"
GPUS="${GPUS:-1}"
CPUS="${CPUS:-8}"
MEM="${MEM:-48G}"

if ! command -v sbatch >/dev/null 2>&1; then
  echo "ERROR: sbatch not found. Run on slurm-login-0 (or another login node)." >&2
  exit 1
fi
if [[ ! -f "${RESUME_CKPT}" ]]; then
  echo "ERROR: resume ckpt missing: ${RESUME_CKPT}" >&2
  exit 1
fi

if [[ -n "${STUCK_JOB}" ]] && squeue -j "${STUCK_JOB}" -h >/dev/null 2>&1; then
  echo "Cancelling stuck job ${STUCK_JOB}..."
  scancel "${STUCK_JOB}" || true
  sleep 2
fi

mkdir -p logs

export CKPT_X="${BRAVE_STORAGE}/joint_tap_babbling_brook/runs/joint_tap_babbling_brook_uncond_42be05bb98/epoch_1500000.ckpt"
export CKPT_Y="${CKPT_X}"
export DB_PATH_X="${BRAVE_STORAGE}/tap_samples/preprocessed_shotgun_contact"
export DB_PATH_Y="${BRAVE_STORAGE}/yt_playlists/babbling_brook/preprocessed"
export BACKBONE_X_CONFIG=configs/brave.gin
export BACKBONE_Y_CONFIG=configs/brave.gin
export CYCLEGAN_CONFIG=configs/brave_cyclegan_joint.gin
export CANONICALIZER_TYPE=latent
export CYCLE_DOMAIN=joint
export LAMBDA_LATENT_GAN=1.0
export RUN_NAME=joint_tap_babbling_brook_cyc_joint_hyblat
export OUT_PATH="${BRAVE_STORAGE}/joint_tap_babbling_brook/runs"
export RESUME="${RESUME_CKPT}"
export WANDB_RUN_ID
unset FRESH

echo "Submitting joint-embedding Track C resume"
echo "  RESUME=${RESUME}"
echo "  WANDB_RUN_ID=${WANDB_RUN_ID}"
echo "  account=${ACCOUNT} partition=${PARTITION} qos=${QOS}"

job_id="$(
  sbatch --parsable \
    --chdir="${BRAVE_ROOT}" \
    --account="${ACCOUNT}" \
    --partition="${PARTITION}" \
    --qos="${QOS}" \
    --gres="gpu:${GPUS}" \
    --cpus-per-task="${CPUS}" \
    --mem="${MEM}" \
    --time="${TIME}" \
    --requeue \
    --job-name="cyc-brook" \
    --output="${BRAVE_ROOT}/logs/train-cyclegan-%j.log" \
    --error="${BRAVE_ROOT}/logs/train-cyclegan-%j.log" \
    scripts/train_cyclegan.sbatch
)"

echo "Submitted job ${job_id}"
echo "  log: ${BRAVE_ROOT}/logs/train-cyclegan-${job_id}.log"
echo "  watch: squeue -u \$USER"
echo "  tail:  tail -f ${BRAVE_ROOT}/logs/train-cyclegan-${job_id}.log"
