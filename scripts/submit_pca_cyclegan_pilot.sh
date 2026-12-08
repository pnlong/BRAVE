#!/usr/bin/env bash
# PCA CycleGAN (f=0.95 → k=8 sandwich) for one or many playlist domains.
#
# Recipe: configs/brave_cyclegan_pca.gin
# Run name: tap_fx_sc_<playlist>_pca8_wf_cyc_mlp2
#
# Defaults to shared/preemptible GPU partitions (not hai-res-main / huang nodes):
#   --account=hai-res
#   --partition=vision-shared-l40s,vision-shared-a100,vision-shared-h100,vision-shared-h200
#   --qos=shared-if-available
#   --requeue   (owner reclaim → requeue; resume from last.ckpt — do NOT set FRESH=1)
#
# Usage (login node, from repo root):
#   bash scripts/submit_pca_cyclegan_pilot.sh
#   PLAYLISTS="rain_sounds babbling_brook waves_crashing" bash scripts/submit_pca_cyclegan_pilot.sh
#
# Own nodes instead:
#   PARTITION=hai-res-l40s QOS=hai-res-main bash scripts/submit_pca_cyclegan_pilot.sh
#
# csail shared:
#   ACCOUNT=csail PARTITION=csail-shared-l40s,csail-shared-h200 bash scripts/submit_pca_cyclegan_pilot.sh

set -euo pipefail

BRAVE_ROOT="${BRAVE_ROOT:-/data/hai-res/p1long/BRAVE}"
cd "${BRAVE_ROOT}"

# shellcheck disable=SC1091
source "${BRAVE_ROOT}/scripts/load_env.sh"
# shellcheck disable=SC1091
source "${BRAVE_ROOT}/scripts/env.sh"

CKPT_X="${CKPT_X:-${BRAVE_STORAGE}/tap_samples/runs/tap_foundation_x_shotgun_contact_70d386ede1/epoch_1500000.ckpt}"
DB_PATH_X="${DB_PATH_X:-${BRAVE_STORAGE}/tap_samples/preprocessed_shotgun_contact}"
PLAYLISTS_ROOT="${PLAYLISTS_ROOT:-${BRAVE_STORAGE}/yt_playlists}"

# Shared overflow pool (CLI overrides #SBATCH in train_cyclegan.sbatch).
ACCOUNT="${ACCOUNT:-hai-res}"
PARTITION="${PARTITION:-vision-shared-l40s,vision-shared-a100,vision-shared-h100,vision-shared-h200}"
QOS="${QOS:-shared-if-available}"
TIME="${TIME:-1-00:00:00}"
GPUS="${GPUS:-1}"
CPUS="${CPUS:-8}"
MEM="${MEM:-48G}"
# Preemptible: never default FRESH — requeue must resume last.ckpt.
FRESH="${FRESH:-0}"

DEFAULT_PLAYLISTS=(
  babbling_brook birds_chirping fire_crackling night_ambience
  rain_sounds waves_crashing
  handpan_taps sand_shifting grass_swaying gravel_crunching mouth_sounds
)
if [[ -n "${PLAYLISTS:-}" ]]; then
  # shellcheck disable=SC2206
  SELECTED=(${PLAYLISTS})
elif [[ -n "${PLAYLIST:-}" ]]; then
  SELECTED=("${PLAYLIST}")
else
  SELECTED=("${DEFAULT_PLAYLISTS[@]}")
fi

resolve_ckpt_y() {
  local playlist="$1"
  local root="${PLAYLISTS_ROOT}/${playlist}/runs"
  local cand
  for cand in \
    "${root}/${playlist}_foundation_y_70d386ede1/epoch_1500000.ckpt" \
    "${root}/${playlist}_foundation_y_42be05bb98/epoch_1500000.ckpt"
  do
    if [[ -f "${cand}" ]]; then
      echo "${cand}"
      return 0
    fi
  done
  return 1
}

if ! command -v sbatch >/dev/null 2>&1; then
  echo "ERROR: sbatch not found. Run on the cluster login node." >&2
  exit 1
fi

if [[ ! -f "${CKPT_X}" ]]; then
  echo "ERROR: Foundation X ckpt missing: ${CKPT_X}" >&2
  exit 1
fi
if [[ ! -d "${DB_PATH_X}" ]]; then
  echo "ERROR: Foundation X LMDB missing: ${DB_PATH_X}" >&2
  exit 1
fi

mkdir -p logs

echo "PCA CycleGAN (brave_cyclegan_pca.gin, f=0.95 → k=8)"
echo "  CKPT_X=${CKPT_X}"
echo "  DB_PATH_X=${DB_PATH_X}"
echo "  account=${ACCOUNT}  partition=${PARTITION}"
echo "  qos=${QOS}  gres=gpu:${GPUS}  cpus=${CPUS}  mem=${MEM}  time=${TIME}"
echo "  FRESH=${FRESH}  (keep 0 on shared/preempt so requeue resumes last.ckpt)"
echo ""

for playlist in "${SELECTED[@]}"; do
  if ! ckpt_y="$(resolve_ckpt_y "${playlist}")"; then
    echo "SKIP ${playlist}: no foundation_y epoch_1500000.ckpt" >&2
    continue
  fi
  db_y="${PLAYLISTS_ROOT}/${playlist}/preprocessed"
  if [[ ! -d "${db_y}" ]]; then
    echo "SKIP ${playlist}: missing ${db_y}" >&2
    continue
  fi

  run_name="tap_fx_sc_${playlist}_pca8_wf_cyc_mlp2"
  out_path="${PLAYLISTS_ROOT}/${playlist}/runs"
  job_id="$(
    # Clear train.sbatch leftovers, but keep submit resource vars (GPUS/CPUS/…).
    unset CKPT WANDB_RUN_ID MAX_STEPS GPU RESUME OVERRIDE CYCLE_DOMAIN LATENT_CYCLE_MODE LAMBDA_LATENT_GAN AUDIO_POLISH_START
    export CKPT_X \
      CKPT_Y="${ckpt_y}" \
      DB_PATH_X \
      DB_PATH_Y="${db_y}" \
      BACKBONE_X_CONFIG=configs/brave.gin \
      BACKBONE_Y_CONFIG=configs/brave.gin \
      CYCLEGAN_CONFIG=configs/brave_cyclegan_pca.gin \
      CANONICALIZER_TYPE=latent \
      RUN_NAME="${run_name}" \
      OUT_PATH="${out_path}"
    if [[ "${FRESH}" == "1" ]]; then
      export FRESH=1
    else
      unset FRESH
    fi
    # CLI flags override #SBATCH in train_cyclegan.sbatch (hai-res-main).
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
      --job-name="cyc-pca8-${playlist}" \
      --output="${BRAVE_ROOT}/logs/train-cyclegan-%j.log" \
      --error="${BRAVE_ROOT}/logs/train-cyclegan-%j.log" \
      "$@" \
      scripts/train_cyclegan.sbatch
  )" || {
    echo "ERROR: sbatch failed for ${playlist}" >&2
    exit 1
  }
  echo "  ${playlist}: job ${job_id}  RUN_NAME=${run_name}"
  echo "    Y=${ckpt_y}"
  echo "    log: ${BRAVE_ROOT}/logs/train-cyclegan-${job_id}.log"
done

echo ""
echo "Done. Watch: squeue -u \$USER"
echo "Free GPUs: sinfo -p vision-shared-l40s -O NodeList:30,Gres:30,GresUsed:40"
echo "Log line to confirm: PCA warp sandwich: rank=8, fidelity=0.95"
