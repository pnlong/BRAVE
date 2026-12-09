# CycleGAN: Tap ↔ Water / Birdsong

Bidirectional CycleGAN for unpaired domain transfer (X = tap, Y = water or birdsong).

**Cycle losses / critics** (`cycle_domain=audio|latent|joint`, dual-headed \(D\)): §[A](#a-cycle-losses-vs-dual-headed-d)–[C](#c-latent-cycle-roundtrip-vs-direct). Track C (`cycle_domain="joint"`) = audio cycle + roundtrip latent cycle + both D heads in **one** trainer — not two CycleGANs. Do not confuse with Approach 3 **geometry** `joint` (shared AE).

**Conditional CycleGAN** (Fader `c` at decode, AC-GAN class heads, frozen `C_D` / `L_inv`): Method math in [`conditional.md`](conditional.md) (§10 full separate/joint matrix); design plan in [`conditional_cyclegan_plan.md`](conditional_cyclegan_plan.md).

**Separate conditional** (two frozen codecs):

```bash
export PYTHONPATH="${PWD}/RAVE:${PYTHONPATH}"
python RAVE/scripts/train_cyclegan.py \
  --config configs/brave_cyclegan_conditional.gin \
  --backbone_x_config configs/brave.gin --ckpt_x /path/tap.ckpt \
  --db_path_x /path/tap_lmdb \
  --backbone_y_config configs/brave_fader_texture.gin --ckpt_y /path/water_fader.ckpt \
  --db_path_y /path/water_lmdb \
  --canonicalizer_type latent --name tap_water_cond
```

Y must be a Fader **training** ckpt (with `latent_discriminator`) plus `attribute_stats.yaml` beside the LMDB. Plain X / plain Y still works (empty attribute lists ⇒ unconditional).

**Joint conditional** (one joint Fader on \(X\cup Y\), then within-space warps). Train the foundation first ([`brave_fader_joint_tap_water.gin`](../../configs/brave_fader_joint_tap_water.gin) / [`submit_joint_fader_train.sh`](../../scripts/submit_joint_fader_train.sh)), then:

```bash
python RAVE/scripts/train_cyclegan.py \
  --config configs/brave_cyclegan_conditional_joint.gin \
  --backbone_x_config configs/brave_fader_joint_tap_water.gin \
  --ckpt_x /path/joint_fader.ckpt \
  --db_path_x /path/tap_lmdb --db_path_y /path/water_lmdb \
  --native_attrs_x "" --native_attrs_y water_scene \
  --canonicalizer_type latent --name tap_water_cond_joint
```

`--native_attrs_*` are the Case A/B/C / \(L_\mathrm{inv}\) lists; decode width stays the backbone schema (\(x\cup y\)).

Implementation: [`RAVE/rave/canonicalizer/cycle_trainer.py`](../../RAVE/rave/canonicalizer/cycle_trainer.py).  
Configs:
- Approach 2 (separate codecs): [`configs/brave_cyclegan_separate.gin`](../../configs/brave_cyclegan_separate.gin) — [`brave_cyclegan.gin`](../../configs/brave_cyclegan.gin) is a back-compat include
- Approach 3 (joint embedding): [`configs/brave_cyclegan_joint.gin`](../../configs/brave_cyclegan_joint.gin)
- Conditional separate: [`configs/brave_cyclegan_conditional.gin`](../../configs/brave_cyclegan_conditional.gin)
- Conditional joint: [`configs/brave_cyclegan_conditional_joint.gin`](../../configs/brave_cyclegan_conditional_joint.gin)

Warp module: [`LatentCanonicalizer`](../canonicalizer/latent.md) (shared warp class; Stage-1 one-way training is shelved).  
Design notes: [`scratchpaper/joint_embedding_cyclegan.md`](../../scratchpaper/joint_embedding_cyclegan.md).  
Project arc (zero-shot → manual → separate CycleGAN → joint): [`docs/domain_adaptation_arc.md`](../domain_adaptation_arc.md).

## Geometry (Approach 2 — separate)

Warps are **cross-space**. Inference (and the main train path) encode a clip with **its** domain encoder; warp only when transferring:

| Intent | Path |
|--------|------|
| Stay tap | `Enc_X → Dec_X` (no warp) |
| Stay birdsong | `Enc_Y → Dec_Y` (no warp) |
| Tap → birdsong | `Enc_X(x) → W_xy → Dec_Y` |
| Birdsong → tap | `Enc_Y(y) → W_yx → Dec_X` |

## Geometry (Approach 3 — joint)

Train **one** plain BRAVE on both domains (stratified dual-LMDB: `--db_path_x` + `--db_path_y`), freeze it, then CycleGAN with **within-space** warps (`CycleGANTrainer.shared_backbone=True`):

| Intent | Path |
|--------|------|
| Stay X / stay Y | `Enc → Dec` (no warp) |
| X → Y | `Enc(x) → W_xy → Dec` |
| Y → X | `Enc(y) → W_yx → Dec` |

Still uses **two** unpaired LMDBs for cycle batches. Warp init is **identity** residual (within-space prior); identity loss λ is on by default in the joint gin. Roundtrip latent cycle still runs Enc∘Dec, but that is the shared AE manifold (not a foreign codec) — domain signal comes mainly from dual-headed \(D\) / identity. You can combine this geometry with `cycle_domain="joint"` (Track C): both cycle losses on the shared codec.

```bash
python RAVE/scripts/train_cyclegan.py \
  --config configs/brave_cyclegan_joint.gin \
  --backbone_x_config configs/brave.gin \
  --ckpt_x /path/to/joint_run.ckpt \
  --db_path_x /path/to/tap_lmdb \
  --db_path_y /path/to/water_lmdb \
  --canonicalizer_type latent \
  --name tap_water_joint_wf
```

`--ckpt_y` / `--backbone_y_config` are optional under joint (default to X).

Waveform **warps** (EQ/reverb before a single backbone) are **shelved**. Always pass `--canonicalizer_type latent`.

Do not confuse **warp type** with **cycle losses** (`cycle_domain` below), or with **geometry** (Approach 2 separate vs Approach 3 joint embedding — see above). In particular, `cycle_domain="joint"` means **both cycle losses in one trainer**; it is independent of `geometry="joint"` (shared AE).

---

## A. Cycle losses vs dual-headed \(D\)

`CycleGANTrainer.cycle_domain` selects **cycle losses**. \(D_X\) / \(D_Y\) are **dual-headed** (audio MSD + latent D); enable either head with `λ_audio_gan` / `λ_latent_gan` (0 = off). Same latent warps in all modes. Alias: `"waveform"` → `"audio"`.

| `cycle_domain` | Cycle losses | Default D heads | Decode in train? | Warmup |
|----------------|--------------|-----------------|------------------|--------|
| `"audio"` (default) | `L_audio_cycle` (STFT+RMS) | audio on; latent if `λ_latent_gan>0` | yes | 50k |
| `"latent"` | `L_latent_cycle` | latent on; audio if `λ_audio_gan>0` | roundtrip: yes; direct: **no** | roundtrip: 50k; direct: **0** |
| `"joint"` | **both** cycles | **both heads on** | yes | 50k |

**Manifold note.** Audio cycle + audio D can sound strong while `z_xy = W_xy(Enc_X(x))` sits **off** the support of `Enc_Y(y)`. The **latent D head** matches warp codes to the Enc cloud; **roundtrip** `L_latent_cycle` adds soft codec-manifold pressure. **Spread** (`λ_spread`, gin default **0.0**) only matches per-channel variance — **not** manifold membership.

**Recipes:**

| Track | Goal | Schedule |
|-------|------|----------|
| **A — latent + delayed `L_audio_cycle`** | Fix ringing while keeping PCA overlap | Phase 1: latent cycle + latent D. Phase 2: ramp the **same** STFT+RMS `L_audio_cycle` (`audio_cycle_start_step`) |
| **B — audio cycle + dual-headed D** | Pull audio runs onto Enc manifolds | After warmup, `gan_factor` ramps **audio and latent D heads** (`λ_latent_gan > 0`) |
| **C — joint cycles + both D heads** | Audio fidelity + roundtrip manifold + Enc match | `cycle_domain="joint"` (defaults both D heads); keep `λ_spread=0` |

```bash
# audio cycle + audio D (default)
# (no override)

# Track B — audio cycle + latent D head
OVERRIDE='CycleGANTrainer.lambda_latent_gan=1.0'

# Track C — joint cycles + both D heads
OVERRIDE='CycleGANTrainer.cycle_domain="joint"'

# Track A — latent cycle + latent D, then delayed L_audio_cycle
OVERRIDE='CycleGANTrainer.cycle_domain="latent" CycleGANTrainer.audio_cycle_start_step=100000'
```

SLURM env: `CYCLE_DOMAIN=audio|latent|joint`, `LATENT_CYCLE_MODE=roundtrip|direct`, `LAMBDA_LATENT_GAN=1.0`, `AUDIO_CYCLE_START=100000`.

### Track C — Path A (from unpaired \(x\); real \(y\) for \(D_Y\))

One CycleGAN, **two** cycle terms + dual-headed \(D_Y\) (same warps):

```text
x ─Enc_X─► z_x ─W_xy─► z_xy ─Dec_Y─► y_fake
                 │                │
                 │                ├─ Enc_Y ─► … ─W_yx─► z_x,cycle   ← L_latent_cycle (roundtrip)
                 │                └─ Dec_X(…) ─► x_cycle           ← L_audio_cycle
                 │
            real y ──► Enc_Y(y)   (critics only; unpaired)
                 │
                 ├─ D_Y.audio:  y vs y_fake
                 └─ D_Y.latent: Enc_Y(y) vs z_xy
```

| Loss | Compares | Role |
|------|----------|------|
| `L_audio_cycle` | \(x\) vs \(x_{\mathrm{cycle}}\) | Round-trip **content** (STFT+RMS) |
| `L_latent_cycle` | \(z_x\) vs \(z_{x,\mathrm{cycle}}\) | Round-trip through Enc∘Dec → soft **Y-manifold** pressure |
| \(D_Y\) audio | \(y\) vs \(y_{\mathrm{fake}}\) | Transfer should **sound** like Y |
| \(D_Y\) latent | \(\mathrm{Enc}_Y(y)\) vs \(z_{xy}\) | Warp codes should **match Enc_Y cloud** |

Symmetric Path B starts from unpaired \(y\). The prior is on the **translated** object (not raw \(x\) looking like \(y\)): \(\mathrm{Dec}_Y(W_{xy}(\mathrm{Enc}_X(x))) \sim y\) and \(W_{xy}(\mathrm{Enc}_X(x)) \sim \mathrm{Enc}_Y(y)\), while cycles keep content recoverable.

---

## B. Loss components

Total warp/G step (terms that are off for a given mode are zero):

```
L = λ_audio_cycle · audio_cycle_factor · L_audio_cycle
  + λ_latent_cycle · L_latent_cycle
  + gan_factor · (λ_audio_gan · L_audio_gan + λ_audio_fm · L_audio_fm)
  + gan_factor · (λ_latent_gan · L_latent_gan + λ_latent_fm · L_latent_fm)
  + λ_identity · L_id
  + spread_factor · λ_spread · L_spread
```

`audio_cycle_factor` is 1 for `audio`/`joint` from step 0. Track A (`latent` + `audio_cycle_start_step`) ramps it from 0→1 (same STFT+RMS term).

`L_audio_gan` / `L_latent_gan` are the adversarial fool-the-D terms for the audio and latent heads of \(D_X\)/\(D_Y\) (same hinge/LS; different input domain).

Each raw term is divided by an empirical scale (startup calibration) before λ. Defaults from [`brave_cyclegan.gin`](../../configs/brave_cyclegan.gin):

| Term | Gin | Default λ | When it is on | What it measures |
|------|-----|-----------|---------------|------------------|
| Audio cycle `L_audio_cycle` | `lambda_audio_cycle` (alias `lambda_cycle`) | 10 | `audio`\|`joint`, or Track A after `audio_cycle_start_step` | `x ≈ G_yx(G_xy(x))` via STFT + RMS |
| Latent cycle `L_latent_cycle` | `lambda_latent_cycle` | 10 | `latent`\|`joint` | L1 on `z` — roundtrip or direct (section C) |
| Audio D head `L_audio_gan` | `lambda_audio_gan` (alias `lambda_gan`) | 1 | after warmup, head on | fool audio MSD: real `y` vs `Dec_Y(z_xy)` |
| Latent D head `L_latent_gan` | `lambda_latent_gan` | **0** (off; **1** on `joint` by default) | `λ>0` / joint | fool latent D: real `Enc_Y(y)` vs `W_xy(Enc_X(x))` |
| Audio FM `L_audio_fm` | `lambda_audio_fm` (alias `lambda_feature_matching`) | 0.5 | with audio D | Match audio-D intermediate features |
| Latent FM `L_latent_fm` | `lambda_latent_fm` (alias `lambda_latent_feature_matching`) | 0.5 | with latent D | Match latent-D intermediate features |
| Identity `L_id` | `lambda_identity` | **0** separate / **0.5** joint gin | only if λ>0 | See below |
| Spread `L_spread` | `lambda_spread` (alias `lambda_latent_spread`) | **0.0** (gin) | latent warps, after GAN ramp | Per-channel variance only — **not** manifold membership |

D step (separate optimizer, every `update_discriminator_every=2` batches once GAN is active): hinge on real vs fake for each enabled head.

**Identity (optional).** Classic CycleGAN: don’t rewrite samples already in the target domain.
- **Separate (Approach 2):** path uses the *wrong* encoder (`Enc_X(y)` → `W_xy` ≈ `Enc_Y(y)`). Not used at inference; **default λ=0** — safe to ignore/remove for separate runs.
- **Joint (Approach 3):** same Enc in shared \(Z\), so `W_xy(Enc(y)) ≈ Enc(y)` is a real within-space prior (joint gin sets **0.5**). Drop it only if dual-headed \(D\) + cycles already keep warps near id on in-domain \(y\).

---

## C. Latent cycle: roundtrip vs direct

When `cycle_domain` is `"latent"` or `"joint"`. Switch: `CycleGANTrainer.latent_cycle_mode` / SLURM `LATENT_CYCLE_MODE`. Alias: `"ae_aware"` → `"roundtrip"`.

### Roundtrip (`"roundtrip"`, default)

\[
z_x \approx W_{yx}\big(\mathrm{Enc}_Y(\mathrm{Dec}_Y(W_{xy}(z_x)))\big)
\]

\(P_Y = \mathrm{Enc}_Y \circ \mathrm{Dec}_Y\) sits in the middle. \(P_Y\) is ~identity only on **valid Y codes**. Off-manifold it is a lossy projection, so the round-trip only closes if \(W_{xy}(z_x)\) lands on the Y decoder manifold **and** still carries tap content. Decode every train step. Warmup 50k. Under `"joint"`, this runs **alongside** `L_audio_cycle`.

### Direct (`"direct"`)

\[
z_x \approx W_{yx}(W_{xy}(z_x))
\]

Warps must be inverses. No Dec/Enc in the cycle — **no decode in `training_step`** (val still decodes for audio). Warmup forced to **0**. Relies on the **latent D head** to put \(W_{xy}(z_x)\) on the `Enc_Y(y)` cloud. Faster; weaker if latent D only matches prior-like \(\mathcal{N}(0,I)\) blobs.

| | Roundtrip | Direct |
|--|----------|--------|
| Constraint | invertible *through Y’s codec* | warps invertible |
| Train decode | yes | no |
| Warmup | 50k | 0 |
| Speed | slower | faster |
| Defines “valid Y \(z\)” | frozen Enc∘Dec | learned latent D |

Both directions: same formulas with \(X\leftrightarrow Y\).

```bash
OVERRIDE='CycleGANTrainer.cycle_domain="latent"'
OVERRIDE='CycleGANTrainer.cycle_domain="latent" CycleGANTrainer.latent_cycle_mode="direct"'
```

---

## D. Warp initialization: identity vs random

Same module (`LatentCanonicalizer`); `init_mode` changes **init and forward**.

| `init_mode` | Who uses it | Forward | Init |
|-------------|-------------|---------|------|
| `"identity"` | **Approach 3 joint** CycleGAN | residual \(L(z)=z+\sigma(\alpha)(f(z)-z)\) | \(L(z)=z\) exactly (1×1 = I, or last conv zero) |
| `"random"` | **Approach 2 separate** CycleGAN latent warps | \(L(z)=f(z)\) (no residual gate) | Orthogonal 1×1 or Kaiming MLP; output \(z\) ~unit variance |

Identity is the right prior for **within-space** maps (joint CycleGAN). Cross-space separate CycleGAN (\(Z_X \not\approx Z_Y\) as coordinates) uses random; `train_cyclegan.py` forces `init_mode="random"` when `shared_backbone=False`, and honors gin `LatentCanonicalizer.init_mode` (default `"identity"`) when joint.

Manifest field `init_mode` is required at load so inference uses the same forward (residual vs not). Manifest also stores `geometry` (`separate`|`joint`) and `shared_backbone`.

---

## Recipes

From BRAVE repo root:

```bash
export PYTHONPATH="${PWD}/RAVE:${PYTHONPATH}"

# A — audio cycle + audio D (Approach 2 separate)
python RAVE/scripts/train_cyclegan.py \
  --config configs/brave_cyclegan_separate.gin \
  --backbone_x_config configs/brave.gin \
  --ckpt_x /path/to/tap_run.ckpt --db_path_x /path/to/tap_lmdb \
  --backbone_y_config configs/brave.gin \
  --ckpt_y /path/to/water_run.ckpt --db_path_y /path/to/water_lmdb \
  --canonicalizer_type latent \
  --name tap_water_wf_cycle

# A2 — audio cycle + dual-headed D (Track B)
python RAVE/scripts/train_cyclegan.py ... --canonicalizer_type latent \
  --override 'CycleGANTrainer.lambda_latent_gan=1.0' \
  --name tap_water_wf_hybrid

# A3 — joint cycles + both D heads (Track C)
python RAVE/scripts/train_cyclegan.py ... --canonicalizer_type latent \
  --override 'CycleGANTrainer.cycle_domain="joint"' \
  --name tap_water_cyc_joint

# B — latent D + roundtrip z cycle
python RAVE/scripts/train_cyclegan.py ... --canonicalizer_type latent \
  --override 'CycleGANTrainer.cycle_domain="latent"' \
  --name tap_water_lat_rt

# B2 — latent roundtrip + delayed L_audio_cycle (Track A)
python RAVE/scripts/train_cyclegan.py ... --canonicalizer_type latent \
  --override 'CycleGANTrainer.cycle_domain="latent" CycleGANTrainer.audio_cycle_start_step=100000' \
  --name tap_water_lat_audio_delay

# C — latent D + direct compose-L1
python RAVE/scripts/train_cyclegan.py ... --canonicalizer_type latent \
  --override 'CycleGANTrainer.cycle_domain="latent" CycleGANTrainer.latent_cycle_mode="direct"' \
  --name tap_water_lat_direct
```

### SLURM / shared GPUs

`scripts/train_cyclegan.sbatch` defaults to own nodes (`hai-res-l40s` / `hai-res-main`). For **overflow on CSAIL shared / preemptible** GPUs, prefer [`scripts/submit_foundation_cyclegan.sh`](../../scripts/submit_foundation_cyclegan.sh) (Approach 2) — defaults:

- `--account=csail`
- `--partition=csail-shared-l40s,csail-shared-a100,csail-shared-h100,csail-shared-h200`
- `--qos=shared-if-available --requeue`
- `FRESH=0` so preemption resumes `last.ckpt`

```bash
# Track C separate (Approach 2), babbling_brook
PLAYLISTS=babbling_brook LAMBDA_LATENT_GAN=1.0 CYCLE_DOMAIN=joint \
  bash scripts/submit_foundation_cyclegan.sh
# → RUN_NAME=tap_fx_sc_babbling_brook_joint_hyblat_mlp2

# Own nodes instead:
ACCOUNT=hai-res PARTITION=hai-res-l40s QOS=hai-res-main \
  PLAYLISTS=babbling_brook CYCLE_DOMAIN=joint LAMBDA_LATENT_GAN=1.0 \
  bash scripts/submit_foundation_cyclegan.sh
```

Approach 3 (joint embedding) + Track C — inline env + shared partitions:

```bash
cd /data/hai-res/p1long/BRAVE && \
BRAVE_ROOT=/data/hai-res/p1long/BRAVE \
CKPT_X=/data/hai-res/p1long/BRAVE-data/joint_tap_babbling_brook/runs/joint_tap_babbling_brook_uncond_42be05bb98/epoch_1500000.ckpt \
CKPT_Y=/data/hai-res/p1long/BRAVE-data/joint_tap_babbling_brook/runs/joint_tap_babbling_brook_uncond_42be05bb98/epoch_1500000.ckpt \
DB_PATH_X=/data/hai-res/p1long/BRAVE-data/tap_samples/preprocessed_shotgun_contact \
DB_PATH_Y=/data/hai-res/p1long/BRAVE-data/yt_playlists/babbling_brook/preprocessed \
BACKBONE_X_CONFIG=configs/brave.gin BACKBONE_Y_CONFIG=configs/brave.gin \
CYCLEGAN_CONFIG=configs/brave_cyclegan_joint.gin \
CANONICALIZER_TYPE=latent CYCLE_DOMAIN=joint LAMBDA_LATENT_GAN=1.0 \
RUN_NAME=joint_tap_babbling_brook_cyc_joint_hyblat \
OUT_PATH=/data/hai-res/p1long/BRAVE-data/joint_tap_babbling_brook/runs \
sbatch --chdir=/data/hai-res/p1long/BRAVE \
  --account=csail \
  --partition=csail-shared-l40s,csail-shared-a100,csail-shared-h100,csail-shared-h200 \
  --qos=shared-if-available \
  --gres=gpu:1 --cpus-per-task=8 --mem=48G --time=1-00:00:00 --requeue \
  --job-name=cyc-brook-joint \
  --output=/data/hai-res/p1long/BRAVE/logs/train-cyclegan-%j.log \
  --error=/data/hai-res/p1long/BRAVE/logs/train-cyclegan-%j.log \
  scripts/train_cyclegan.sbatch
```

(`vision-shared-*` was renamed/merged into `csail-shared-*`. Check `sinfo -s | grep csail-shared`.)

## Training schedule

1. **Cycle warmup** (`cycle_warmup_duration`, default 50k; **0** for direct): cycle only, no D
2. **GAN ramp** (`gan_ramp_duration`, default 5k): `gan_factor` 0→1 (spread + D heads ramp with GAN)
3. **Full**: cycle + hinge GAN + FM (+ spread / dual D heads)
4. **Track A only — delayed `L_audio_cycle`** (after `audio_cycle_start_step`): ramp the same STFT+RMS weight while latent cycle + latent D stay active

## Outputs

`runs/<name>_<hash>/`:

```
cyclegan_latent.ckpt
cyclegan_latent.manifest.json   # cycle_domain, latent_cycle_mode, init_mode, …
config.gin
loss_scales.json
viz/x_val_step*.wav             # input | G_xy(x) | x_cycle
viz/y_val_step*.wav
viz/x_to_y_val_step*.wav        # transfer only
viz/y_to_x_val_step*.wav
```

## Inference

```python
from rave.canonicalizer.cycle_inference import (
    load_cyclegan_warps_from_checkpoint,
    transfer_x_to_y,
    transfer_y_to_x,
)

warp_xy, warp_yx, manifest = load_cyclegan_warps_from_checkpoint(
    "runs/tap_water_lat_cyclegan_abc/cyclegan_latent.ckpt",
    backbone_x=backbone_x,
    backbone_y=backbone_y,
)
y = transfer_x_to_y(x_tap, backbone_x, backbone_y, warp_xy, mode="latent")
```

Always `Enc_src → warp → Dec_tgt`.

## Silence / ringing diagnosis

Older runs rejected train crops quieter than **−40 dBFS**, so warps never saw `Enc(silence)`. Live tap is sparse. Current `brave.gin` **keeps** quiet crops by default (`maybe_reject_silent.enabled = False`); re-enable with `--reject_silent`. Offline (Python, not Max) you can test whether `Enc_X(0) → W_xy → Dec_Y` rings:

```bash
export PYTHONPATH="${PWD}/RAVE:${PWD}/latent_exploration:${PYTHONPATH}"
python scripts/diagnose_cyclegan_silence.py \
  --tap-backbone /path/to/tap/epoch_1500000.ckpt \
  --y-backbone /path/to/y/epoch_1500000.ckpt \
  --cyclegan runs/tap_<domain>_.../cyclegan_latent.ckpt \
  --output-dir /tmp/cyclegan_silence_diag \
  --input /path/to/tap.wav \
  --y-db-path /path/to/y/preprocessed
```

Do **not** peak-normalize this path. Each probe writes `probe_in.wav`, `transfer.wav`, `control_y_ae.wav`, `gated_mute.wav`, `gated_zy0.wav`, `gated_sidechain.wav`, `rms.png`. `metrics.json` includes `verdict`:

| Flag | Meaning |
|------|---------|
| `hypothesis_supported` | Silent tap codes leak energy; Y-AE / `Dec_Y(0)` are quieter; a loudness gate kills **late** gaps without flattening onsets |
| `likely_pad_cache_not_silent_latent` | Full-context zeros stay quiet but 512-block transfer is louder → Max/`cached_conv` pads, not silent latents |
| `loud_regions_also_ring` | Gap energy is almost as loud as onsets → off-manifold / Track A ringing, not silence-only |

Gated stems are a **test intervention**, not a production gate. `gated_sidechain` scales decode by a smoothed input RMS envelope (`rms / (rms + knee)` at −40 dBFS) instead of hard mute.

### Phase1 vs phase3 latent ringing (babbling brook)

To ask **where/why** reconstruction rings — zero-shot `Enc_Y(tap)` vs CycleGAN `W_xy(Enc_X(tap))` vs in-domain `Enc_Y(y)` — use the latent diagnostic (no peak-norm). Models are gain/room-sensitive; the script keeps **per-room** stats, dumps sidechain off/on WAVs, runs a light gain (−12 dB) / low-cut (−6 dB on ~80/191 Hz) confirmation, and optional top-K channel ablations:

```bash
export PYTHONPATH="${PWD}/RAVE:${PWD}/latent_exploration:${PWD}/scripts:${PYTHONPATH}"
python scripts/diagnose_ringing_latents.py \
  --output-dir /data/hai-res/p1long/BRAVE-data/ringing_latent_diag/babbling_brook \
  --gpu
```

Defaults point at the brook pilot backbones / `tap_babbling_brook_wf_cyc_mlp2_48072c314a` and taps `sm57-0`, `Shotgun-heavy_3`, `Contact_Mic_L-moanin`. Writes per-room `channel_stats.csv`, `channel_bars.png`, condition WAVs, `summary.json`, and `findings.md`.

## Export for Max / nn~

X→Y timbre transfer only (`Enc_X → W_xy → Dec_Y`, or shared Enc/Dec when joint). Uses `cyclegan_latent.ckpt`, **not** Lightning `last.ckpt`.

```bash
export PYTHONPATH="${PWD}/RAVE:${PYTHONPATH}"
python scripts/export_model.py \
  --model runs/tap_rain_sounds_wf_cyc_mlp2_<hash> \
  --output_dir exports/tap_rain_sounds_cyc

# Joint (Approach 3) — same command; manifest geometry=joint loads the AE once
python scripts/export_model.py \
  --model runs/tap_water_joint_wf_<hash> \
  --output_dir exports/tap_water_joint_wf
```

Writes:

```
exports/tap_rain_sounds_cyc/
  model.ts
  cyclegan_latent.manifest.json
  play.maxpat
```

Copy the folder to `~/Documents/Max 9/Packages/nn_tilde/models/`, open `play.maxpat`, set Max audio to **44100 Hz**. Same nn~ setup as [Fader Max bundles](../../RAVE/rave/fader/export/README.md#max-9--nn-bundles).

`forward` is live tap (or file) in → Y-domain audio out. **Loudness sidechain is on by default** (`set sidechain 1`): hop RMS of the input ducks the output with `g = rms / (rms + knee)` at −40 dBFS, causal across 512-sample nn~ blocks. Toggle in `play.maxpat`, or `set sidechain 0` on the nn~ inlet. Re-export after pulling this so the `.ts` includes the attribute.

Offline listen: `scripts/diagnose_cyclegan_silence.py` still writes `gated_sidechain.wav` for qualitative A/B.

Do not pass `--canonicalizer` on CycleGAN export; that flag is for the shelved one-way attach path.

Export zeros causal `cached_conv` pad/cache buffers after the warmup pass before writing `model.ts`. If those rings are left dirty, Max buzzes on load and on silence even when offline block recon of real audio sounds fine. Re-export after pulling that fix.

## W&B metrics

| Key | Meaning |
|-----|---------|
| `cycle/gan_factor` | 0 during warmup, ramps to 1 |
| `cycle/audio_cycle_factor` | 1 for audio/joint; Track A: 0 until `audio_cycle_start_step`, then ramps to 1 |
| `cycle/cycle_x_norm`, `cycle/cycle_y_norm`, `cycle/audio_cycle_norm` | Normalized audio cycle (audio/joint, or Track A after delay) |
| `cycle/latent_cycle_norm` | Normalized `L_latent_cycle` (roundtrip or direct) |
| `cycle/adv_norm`, `cycle/fm_norm` | Normalized audio D head / FM |
| `cycle/latent_adv_norm`, `cycle/latent_fm_norm` | Latent D head / FM (Track B/C) |
| `cycle/spread_norm` | Normalized spread (usually off; gin `λ=0`) |
| `val/cycle_x`, `val/cycle_y` | Val audio cycle |
| `val/latent_cycle_x`, `val/latent_cycle_y` | Val latent cycle |
| `val/disc_x_fake`, `val/disc_y_fake` | Audio D head fake logits |
| `val/disc_latent_x_fake`, `val/disc_latent_y_fake` | Latent D head fake logits |
| `val/audio_x`, `val/audio_y` | `input \| transfer \| cycle` |
| `val/audio_x_to_y`, `val/audio_y_to_x` | Transfer only (full-clip) |
| `val/audio_x_to_y_nn512` | X→Y transfer in 512-sample blocks (Max/nn~-like); only this direction |
| `val/latent_x_pca` | `Enc_X(x)` vs `z_yx` |
| `val/latent_y_pca` | `Enc_Y(y)` vs `z_xy` |

## Other gin overrides

```bash
OVERRIDE='LatentCanonicalizer.n_layers=2'
OVERRIDE='CycleGANTrainer.cycle_warmup_duration=0'
OVERRIDE='CycleGANTrainer.lambda_latent_gan=1.0'
OVERRIDE='CycleGANTrainer.cycle_domain="joint"'
OVERRIDE='CycleGANTrainer.cycle_domain="latent" CycleGANTrainer.audio_cycle_start_step=100000'
OVERRIDE='CycleGANTrainer.unfreeze_decoders=True CycleGANTrainer.backbone_lr=1e-5 CycleGANTrainer.lambda_identity=1.0'
```

Legacy `use_waveform_cycle` / `use_latent_cycle` still apply if `cycle_domain` is unset (audio D head by default). Prefer `cycle_domain=audio|latent|joint` and dual-headed `λ_*_gan`. Aliases: `"waveform"`→`"audio"`, `"ae_aware"`→`"roundtrip"`.
