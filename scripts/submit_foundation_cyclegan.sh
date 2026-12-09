#!/usr/bin/env bash
# CycleGAN: Foundation X (shotgun+contact) ↔ finished Foundation Y playlists.
#
# Recipe: configs/brave_cyclegan_best.gin
#   Approach 2 separate AEs, latent 2-layer MLP warps, waveform cycle + audio D,
#   400k steps (same as tap_*_wf_cyc_mlp2).
#
# Usage (login node, from repo root):
#   bash scripts/submit_foundation_cyclegan.sh
#   PLAYLISTS="babbling_brook waves_crashing" bash scripts/submit_foundation_cyclegan.sh
#   PLAYLISTS=babbling_brook LAMBDA_LATENT_GAN=1.0 bash scripts/submit_foundation_cyclegan.sh
#     → audio cycle + dual-headed D (audio + latent); run name uses wf_hyblat_mlp2
#   PLAYLISTS=babbling_brook LAMBDA_LATENT_GAN=1.0 CYCLE_DOMAIN=joint \
#     bash scripts/submit_foundation_cyclegan.sh
#     → joint cycles (audio + roundtrip latent) + both D heads; …_joint_hyblat_mlp2
#
# Defaults to CSAIL shared/preemptible GPUs:
#   --account=csail
#   --partition=csail-shared-l40s,csail-shared-a100,csail-shared-h100,csail-shared-h200
#   --qos=shared-if-available --requeue
# Own nodes: ACCOUNT=hai-res PARTITION=hai-res-l40s QOS=hai-res-main bash scripts/submit_foundation_cyclegan.sh
#
# Training only — LMDBs and epoch_1500000.ckpt must already exist.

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
# vision-shared-* was renamed/merged into csail-shared-* (see sinfo -s).
ACCOUNT="${ACCOUNT:-csail}"
PARTITION="${PARTITION:-csail-shared-l40s,csail-shared-a100,csail-shared-h100,csail-shared-h200}"
QOS="${QOS:-shared-if-available}"
TIME="${TIME:-1-00:00:00}"
GPUS="${GPUS:-1}"
CPUS="${CPUS:-8}"
MEM="${MEM:-48G}"
# Preemptible: default FRESH=0 so --requeue resumes last.ckpt.
# Set FRESH=1 only for a clean restart of the same hashed run dir.
FRESH="${FRESH:-0}"

DEFAULT_PLAYLISTS=(babbling_brook waves_crashing night_ambience)
if [[ -n "${PLAYLISTS:-}" ]]; then
  # shellcheck disable=SC2206
  SELECTED=(${PLAYLISTS})
else
  SELECTED=("${DEFAULT_PLAYLISTS[@]}")
fi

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

echo "Foundation CycleGAN (brave_cyclegan_best.gin)"
echo "  CKPT_X=${CKPT_X}"
echo "  DB_PATH_X=${DB_PATH_X}"
echo "  account=${ACCOUNT}  partition=${PARTITION}"
echo "  qos=${QOS}  gres=gpu:${GPUS}  cpus=${CPUS}  mem=${MEM}  time=${TIME}"
echo "  FRESH=${FRESH}  (keep 0 on shared/preempt so requeue resumes last.ckpt)"
if [[ -n "${LAMBDA_LATENT_GAN:-}" ]]; then
  echo "  LAMBDA_LATENT_GAN=${LAMBDA_LATENT_GAN} (latent D head on)"
fi
if [[ -n "${CYCLE_DOMAIN:-}" ]]; then
  echo "  CYCLE_DOMAIN=${CYCLE_DOMAIN}"
fi
echo ""

for playlist in "${SELECTED[@]}"; do
  ckpt_y="${PLAYLISTS_ROOT}/${playlist}/runs/${playlist}_foundation_y_70d386ede1/epoch_1500000.ckpt"
  db_y="${PLAYLISTS_ROOT}/${playlist}/preprocessed"
  if [[ ! -f "${ckpt_y}" ]]; then
    echo "SKIP ${playlist}: missing ${ckpt_y}" >&2
    continue
  fi
  if [[ ! -d "${db_y}" ]]; then
    echo "SKIP ${playlist}: missing ${db_y}" >&2
    continue
  fi

  _cycle_domain="${CYCLE_DOMAIN:-}"
  if [[ "${_cycle_domain}" == "joint" ]]; then
    run_name="tap_fx_sc_${playlist}_joint_hyblat_mlp2"
  elif [[ -n "${LAMBDA_LATENT_GAN:-}" ]]; then
    run_name="tap_fx_sc_${playlist}_wf_hyblat_mlp2"
  else
    run_name="tap_fx_sc_${playlist}_wf_cyc_mlp2"
  fi
  job_id="$(
    # Clear unrelated train leftovers; re-apply domain / λ after unset.
    _lambda_latent_gan="${LAMBDA_LATENT_GAN:-}"
    unset CKPT WANDB_RUN_ID MAX_STEPS GPU RESUME OVERRIDE CYCLE_DOMAIN LATENT_CYCLE_MODE LAMBDA_LATENT_GAN AUDIO_CYCLE_START
    export CKPT_X \
      CKPT_Y="${ckpt_y}" \
      DB_PATH_X \
      DB_PATH_Y="${db_y}" \
      BACKBONE_X_CONFIG=configs/brave.gin \
      BACKBONE_Y_CONFIG=configs/brave.gin \
      CYCLEGAN_CONFIG=configs/brave_cyclegan_best.gin \
      CANONICALIZER_TYPE=latent \
      RUN_NAME="${run_name}" \
      OUT_PATH="${PLAYLISTS_ROOT}/${playlist}/runs"
    if [[ "${FRESH}" == "1" ]]; then
      export FRESH=1
    else
      unset FRESH
    fi
    if [[ -n "${_lambda_latent_gan}" ]]; then
      export LAMBDA_LATENT_GAN="${_lambda_latent_gan}"
    fi
    if [[ -n "${_cycle_domain}" ]]; then
      export CYCLE_DOMAIN="${_cycle_domain}"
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
      --job-name="cyc-${playlist}" \
      --output="${BRAVE_ROOT}/logs/train-cyclegan-%j.log" \
      --error="${BRAVE_ROOT}/logs/train-cyclegan-%j.log" \
      "$@" \
      scripts/train_cyclegan.sbatch
  )" || {
    echo "ERROR: sbatch failed for ${playlist}" >&2
    exit 1
  }
  echo "  ${playlist}: job ${job_id}  RUN_NAME=${run_name}"
  echo "    log: ${BRAVE_ROOT}/logs/train-cyclegan-${job_id}.log"
done

echo ""
echo "Done. Watch: squeue -u \$USER"
echo "Free GPUs: sinfo -p csail-shared-l40s -O NodeList:30,Gres:30,GresUsed:40"
