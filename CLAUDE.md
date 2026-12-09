# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

BRAVE is a PyTorch implementation of a low-latency audio variational autoencoder for instrumental performance. It extends the [RAVE](https://github.com/acids-ircam/RAVE) framework with causal convolutions and a smaller, faster architecture optimized for real-time inference (< 10 ms latency). The model is configured entirely via Gin config files.

Vendored RAVE lives in `RAVE/`. Run its scripts with `PYTHONPATH` set to that directory (scripts also insert the RAVE root on `sys.path`). Training logs to Weights & Biases.

**Project page (GitHub Pages):** static site in [`docs/`](docs/) — enable Pages from branch `/docs`. Listening demos + narrative seed: [`docs/index.html`](docs/index.html), [`docs/narrative.md`](docs/narrative.md).

## Setup

```bash
conda env create -f environment.yaml
conda activate brave
# Install PyTorch/torchaudio for your CUDA stack first if needed
wandb login
```

For evaluation only:
```bash
pip install frechet_audio_distance
pip install git+https://github.com/jorshi/neural-latency-eval
```

## Key Commands

From the BRAVE repo root:

```bash
export PYTHONPATH="${PWD}/RAVE:${PYTHONPATH}"
```

**Preprocess audio dataset:**
```bash
python RAVE/scripts/preprocess.py --input_path=/audio/folder --output_path=/path/to/dataset/ --channels=1
```

**Train a model** (specify a `.gin` config from `configs/`):
```bash
python RAVE/scripts/train.py --config=configs/brave.gin --name=my_run --db_path=/path/to/dataset/
```
Training runs for 1.5M steps; the checkpoint used for evaluation is `epoch_1500000.ckpt`.

**Export for realtime (Max nn~ bundle — recommended):**
```bash
python scripts/export_model.py \
  --model runs/my_run --db_path /path/to/lmdb \
  --output_dir exports/my_run
```
Writes `model.ts`, sidecars, and pre-wired `play.maxpat`. See [`RAVE/rave/fader/export/README.md`](RAVE/rave/fader/export/README.md#max-9--nn-bundles).

**Export for Minifusion plugin** (requires `.ckpt`, not `.ts`):
```bash
python scripts/export_model.py --model path/to/model.ckpt --host h5 --output_dir exports/my_run
# or: python ./scripts/export_brave_plugin.py --model path/to/model.ckpt --output_path ./exported_model.h5
```

**Export BraveRT bundle** (open C++/JUCE host — see [`brave_rt/README.md`](brave_rt/README.md)):
```bash
# Vanilla BRAVE AE
python scripts/export_model.py --model path/to/vanilla_run --host brave_rt \
  --output_dir brave_rt/testdata/bundles/my_run

# FaderRAVE (knobs + optional extract; needs attribute_stats.yaml)
python scripts/export_model.py --model path/to/fader_run --host brave_rt \
  --stats_path /path/to/attribute_stats.yaml \
  --output_dir brave_rt/testdata/bundles/my_fader

# Unconditional CycleGAN (Enc_X → W_xy → Dec_Y + sidechain metadata)
python scripts/export_model.py --model path/to/cyclegan_run_or_ckpt --host brave_rt \
  --output_dir brave_rt/testdata/bundles/my_cyclegan

# Optional Y→X (same exporter):
PYTHONPATH="${PWD}/RAVE:${PWD}/brave_rt/python:${PYTHONPATH}" \
  python brave_rt/python/export_brave_rt.py --model path/to/cyclegan_latent.ckpt \
  --output_dir brave_rt/testdata/bundles/my_cyclegan_yx --direction yx
```
Engine smoke (Linux): `bash brave_rt/ci/run_engine_smoke.sh`

## Fader Networks training

Fader training uses standalone `configs/brave_fader.gin` (includes base `brave.gin`). Providers live in `RAVE/rave/fader/providers/`. See [`scratchpaper/fader_future_work.md`](scratchpaper/fader_future_work.md) and [`docs/fader_host_controls.md`](docs/fader_host_controls.md).

**Precompute attribute stats (train split only by default):**
```bash
python RAVE/scripts/precompute_descriptors.py \
  --db_path /path/to/lmdb --n_signal 131072 --train_only
```

**Train FaderRAVE:**
```bash
python RAVE/scripts/train.py --name brave_fader_run \
 --config configs/brave_fader_texture.gin \
 --db_path /path/to/lmdb --batch 8 --gpu -1
```

Writes `attribute_stats.yaml` beside the LMDB. Swap continuous/discrete attributes via gin lists + `attribute_sidecar.yaml` without editing dataset code.

**Joint conditional Fader** (schema \(x\cup y\), availability masks; then conditional joint CycleGAN):
```bash
# Precompute on each LMDB, then stratified dual-LMDB train:
python RAVE/scripts/train.py --config configs/brave_fader_joint_tap_water.gin \
  --db_path_x /path/tap_lmdb --db_path_y /path/water_lmdb \
  --name joint_fader_tap_water --batch 8
# or: bash scripts/submit_joint_fader_train.sh

python RAVE/scripts/train_cyclegan.py \
  --config configs/brave_cyclegan_conditional_joint.gin \
  --backbone_x_config configs/brave_fader_joint_tap_water.gin \
  --ckpt_x /path/joint_fader.ckpt \
  --db_path_x /path/tap_lmdb --db_path_y /path/water_lmdb \
  --native_attrs_x "" --native_attrs_y water_scene \
  --canonicalizer_type latent --name tap_water_cond_joint
```
See [`docs/cyclegan/conditional.md`](docs/cyclegan/conditional.md) §10.

**Fader inference (latent exploration):**
```bash
python latent_exploration/mask_reconstruct.py \
  --model runs/brave_fader_run --input clip.wav \
  --db-path /path/to/lmdb --attr-mode extract
```

**Eval attribute swap:**
```bash
python RAVE/scripts/eval_fader_attributes.py \
  --model runs/brave_fader_run --db_path /path/to/lmdb
```

**Prior on 128-D content z (after Fader training):**
```bash
python RAVE/scripts/train_prior.py --model runs/brave_fader_run --fader \
  --db_path /path/to/lmdb --name fader_prior
```

**Dataset exploration:** `dataset_exploration/fsd50k/`, `dataset_exploration/tabla_ismir21/` (see each README).

**FSD50k water + `water_scene` sidecar:**
```bash
python RAVE/scripts/build_lmdb_index_manifest.py --input_path .../audio_subset --db_path .../preprocessed
python RAVE/scripts/build_attribute_sidecar.py --db_path .../preprocessed --scheme water_scene
```
Use `configs/brave_fader_fsd50k_water.gin.example` (copy to `.gin`; includes `brave_fader.gin`).

**Export Fader for Max/nn~ (attribute knobs + play.maxpat):**
```bash
python scripts/export_model.py \
  --model runs/brave_fader_run --db_path /path/to/lmdb \
  --output_dir exports/brave_fader_run
```
Lower-level: `RAVE/scripts/export_fader_nn.py`.

## Domain adaptation arc

Zero-shot Y BRAVE → manual EQ/reverb → separate CycleGAN → joint embedding CycleGAN: [`docs/domain_adaptation_arc.md`](docs/domain_adaptation_arc.md).

## CycleGAN (Tap ↔ Water)

Bidirectional CycleGAN. Two geometries:

- **Separate** ([`configs/brave_cyclegan_separate.gin`](configs/brave_cyclegan_separate.gin); [`brave_cyclegan.gin`](configs/brave_cyclegan.gin) aliases it): two frozen AEs, cross-space warps, random init.
- **Joint** ([`configs/brave_cyclegan_joint.gin`](configs/brave_cyclegan_joint.gin)): one frozen AE trained on \(X\cup Y\), within-space warps, identity init. Docs: [`docs/cyclegan/README.md`](docs/cyclegan/README.md).

```bash
# Separate (Approach 2)
python RAVE/scripts/train_cyclegan.py \
  --config configs/brave_cyclegan_separate.gin \
  --backbone_x_config configs/brave.gin \
  --ckpt_x /path/to/tap_run.ckpt --db_path_x /path/to/tap_lmdb \
  --backbone_y_config configs/brave.gin \
  --ckpt_y /path/to/water_run.ckpt --db_path_y /path/to/water_lmdb \
  --canonicalizer_type latent \
  --name tap_water_wf_cycle

# Joint (Approach 3) — after stratified dual-LMDB BRAVE on both domains:
#   bash scripts/submit_joint_train.sh
python RAVE/scripts/train_cyclegan.py \
  --config configs/brave_cyclegan_joint.gin \
  --backbone_x_config configs/brave.gin \
  --ckpt_x /path/to/joint_run.ckpt \
  --db_path_x /path/to/tap_lmdb --db_path_y /path/to/water_lmdb \
  --canonicalizer_type latent \
  --name tap_water_joint_wf
```

`cycle_domain` selects **cycle losses**: `"audio"` (default, STFT+RMS; alias `"waveform"`), `"latent"` (z L1), or `"joint"` (both). \(D_X\)/\(D_Y\) are dual-headed (audio MSD + latent D); `λ_latent_gan` / `λ_audio_gan` turn heads on/off. Latent cycle modes: `roundtrip` (Dec+re-Enc, 50k warmup; alias `ae_aware`) or `direct` (compose-L1, no warmup / no decode in train).

**Track B** (audio cycle + dual-headed D): `CycleGANTrainer.lambda_latent_gan=1.0` — both heads share `gan_factor`.  
**Track C** (joint cycles + both D heads): `cycle_domain="joint"`.  
**Track A** (latent + delayed `L_audio_cycle`): `cycle_domain="latent"` and `audio_cycle_start_step=100000` — same STFT+RMS term, ramped later; latent D stays on.

```bash
OVERRIDE='CycleGANTrainer.cycle_domain="latent"'
OVERRIDE='CycleGANTrainer.cycle_domain="latent" CycleGANTrainer.latent_cycle_mode="direct"'
OVERRIDE='CycleGANTrainer.lambda_latent_gan=1.0'
OVERRIDE='CycleGANTrainer.cycle_domain="joint"'
OVERRIDE='CycleGANTrainer.cycle_domain="latent" CycleGANTrainer.audio_cycle_start_step=100000'
```

Writes `cyclegan_latent.ckpt` with a dual-backbone manifest (`cycle_domain`, `init_mode`, …). See gin `CYCLE_WARMUP_DURATION` / `CYCLE_MAX_STEPS`. Docs: [`docs/cyclegan/README.md`](docs/cyclegan/README.md) §A (Track C Path A).

SLURM — own nodes (export vars, then sbatch; avoid multiline `--export`):
```bash
sbatch scripts/train_cyclegan.sbatch   # CANONICALIZER_TYPE=latent by default
```
Optional: `CYCLE_DOMAIN=latent LATENT_CYCLE_MODE=direct`. 2-layer warp: `OVERRIDE='LatentCanonicalizer.n_layers=2'`.

Shared/preemptible (CSAIL) — [`scripts/submit_foundation_cyclegan.sh`](scripts/submit_foundation_cyclegan.sh) defaults to `--account=csail`, `csail-shared-l40s,a100,h100,h200`, `qos=shared-if-available`, `--requeue`, `FRESH=0`:
```bash
PLAYLISTS=babbling_brook LAMBDA_LATENT_GAN=1.0 CYCLE_DOMAIN=joint \
  bash scripts/submit_foundation_cyclegan.sh
```

**Export CycleGAN for Max/nn~** (Enc_X → W_xy → Dec_Y):
```bash
python scripts/export_model.py \
  --model runs/tap_rain_sounds_wf_cyc_mlp2_<hash> \
  --output_dir exports/tap_rain_sounds_cyc
```
See [`docs/cyclegan/README.md`](docs/cyclegan/README.md#export-for-max--nn).

**Export Fader plain TorchScript (128+D concat, Python demos):**
```bash
python scripts/export_model.py --model runs/brave_fader_run --host ts \
  --db_path /path/to/lmdb --output_dir exports/brave_fader_run
```
Also writes `model_host_controls.json`. See [`docs/fader_host_controls.md`](docs/fader_host_controls.md).

**Subjective swap listening assets:**
```bash
python RAVE/scripts/generate_attribute_swap_pairs.py \
  --model runs/brave_fader_run --db_path /path/to/lmdb --output_dir listening/swap_pairs
```
See [`docs/fader_listening_protocol.md`](docs/fader_listening_protocol.md).

**Export to TorchScript** (for nn~, SuperCollider, RAVE VST):
```bash
python RAVE/scripts/export.py --run=path/to/model.ckpt
```

**Run resynthesis / timbre transfer:**
```bash
python RAVE/scripts/generate.py --model=path/to/model.ckpt --input=./experiments/test_audios/drumset
```

## Evaluation

All evaluation scripts live in `evaluation/scripts/` and assume you `cd evaluation` first.

**Fréchet Audio Distance:**
```bash
python ./scripts/fad.py ./experiments/fad/drumset.json
```
Edit the JSON to set `background_path` (train set) and `resynth_paths` (resynthesized output dirs).

**Latency measurement** (requires GPU):
```bash
python ./scripts/latency.py --model /path/to/checkpoint.ckpt --gpu 0 --name EXPERIMENT_ID
```

**Timbre transfer evaluation** (MMD via `nas_eval`):
```bash
nas-eval timbre ./experiments/test_audios/ ./reconstructions/ --matrix beatbox-drumset
```

**Fetch datasets** (run from `evaluation/`):
```bash
source scripts/generate_drumset.sh   # or generate_beatbox_test_files.sh, etc.
```

## Architecture

Model code is in the vendored `RAVE/rave/` package (`rave`, `cached_conv`). BRAVE configures models via `.gin` files in `configs/`.

All configs share the same structure:
- **PQMF filterbank** (`CachedPQMF`): splits audio into `N_BAND=16` subbands; `attenuation` controls filter steepness (40 dB for BRAVE, 100 dB for heavier models)
- **Variational Encoder** (`VariationalEncoder` wrapping `Encoder`): encodes subbands to a 128-dim latent
- **Generator** (`blocks.Generator`): decodes latent back to subbands via transposed convolutions with `ResidualStack` dilations
- **MultiScaleDiscriminator**: GAN training component, not exported to the plugin
- `cc.get_padding.mode = 'causal'` is set globally, making all convolutions causal (zero look-ahead)

**BRAVE vs other configs:** BRAVE uses `CAPACITY=32` (4.9M params) vs `CAPACITY=64` (15–18M params) for all other models. The ratios `[2,2,2,1]` give a receptive field of ~517 ms at 44.1 kHz. Lower PQMF attenuation (40 dB) reduces filter memory, further cutting latency.

**Export for Minifusion plugin** (`export_brave_plugin.py`): strips discriminator, audio distance, and padding/cache buffers from the state dict, then saves weights as HDF5. TorchScript exports are not supported for this plugin path.

## Important Notes

- Models must be trained and run at the **same sample rate as the training data** (default 44.1 kHz) for best results.
- The Filosax dataset requires manual download permission from Zenodo before evaluation scripts will work.
- `generate.py` writes output to `--out_path` (default `generations`).
