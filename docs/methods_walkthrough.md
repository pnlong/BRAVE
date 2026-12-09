# From BRAVE to conditional CycleGAN

A short methods walkthrough. The running example is body tap
as domain \(X\) and water as domain \(Y\). We want to keep the performance
(timing and gesture) while transferring into a water-like timbre, and once
Fader is involved we also want to choose controls such as `water_scene`.

This note covers the ideas. Train flags and loss schedules are in the linked
docs at the end.

Slimmer Case A-only version (separate codecs, shared continuous attrs such as
`rms` / `centroid`, no identity loss): [`methods_walkthrough_simple.md`](methods_walkthrough_simple.md).

---

## 1. Unconditional BRAVE

BRAVE is a causal audio autoencoder in the RAVE family, tuned for low latency:

\[
x \xrightarrow{\mathrm{Enc}} z \xrightarrow{\mathrm{Dec}} \hat{x}
\]

\(z\) is 128-D per latent frame. Content, texture, scene-like cues, and
loudness all live in \(z\), since the model has no other place to put them.

In-domain resynthesis works. Using a water-only model as a domain adapter does
not: feeding tap through \(\mathrm{Enc}_Y \to \mathrm{Dec}_Y\) puts tap out of
distribution for \(\mathrm{Enc}_Y\). Latents leave the water manifold, and the
audio comes back with the wrong timbre, ringing, or little energy. That
zero-shot failure is the reason for the rest of this stack.

Config: [`configs/brave.gin`](../configs/brave.gin).

---

## 2. Conditional BRAVE (Fader Networks)

Knobs are useful when you want the same event under a different scene, or the
same rhythm with different brightness. FaderRAVE keeps the BRAVE
encoder/decoder and widens the decoder input from \(128\) to \(128+D\) by
concatenating a normalized attribute vector \(c\) (code: `attr_norm`):

\[
\mathrm{Dec}([z;\, c]),\qquad c\in[-1,1]^{D\times T}.
\]

Attributes come from providers and sidecars. Continuous ones such as `rms` or
`centroid` are min/max-normalized into \([-1,1]\). Discrete ones such as
`water_scene` map a class index to a float in that range for concatenation.

### Why true \(c\) at train time

The decoder has to reconstruct using the correct attributes during training so
it learns to rely on those channels for attribute-dependent quality. If
training always fed wrong or zero \(c\) while asking for the original audio,
Dec would either fail reconstruction or ignore \(c\) and pull everything from
\(z\).

### Adversarial disentanglement

Widening Dec alone still allows the encoder to put attribute information in
\(z\), in which case the knobs have no effect. A latent classifier \(C(z)\)
tries to predict attributes from content alone:

- **\(C\) step:** maximize CE and guess the attribute from \(z\).
- **Encoder step:** minimize that CE so \(z\) is uninformative about those attrs.
- **Decoder:** reconstruct with true \(c\) concatenated.

In words, \(z\) holds what is outside the attribute list (gesture, timing,
residual identity), and \(c\) holds the controlled axes (scene, loudness
descriptors, and similar). Calling \(z\) "timbre" is misleading, because
scene and texture knobs are often the timbral part of the sound.

### Joint Fader (preview)

One Fader on tap ∪ water uses a union attribute schema. Tap samples have no
`water_scene` label, so that channel is filled with a neutral value and CE on
that head is masked off. Without the mask, the model can learn maps such as
"tap implies mid water_scene."

Host and export knobs: [`fader_host_controls.md`](fader_host_controls.md).

---

## 3. CycleGAN (unconditional)

Tap and water are unpaired; there are no aligned \((x,y)\) pairs. CycleGAN
learns small latent warps between frozen BRAVE codecs so tap performance can
land in water's latent space (and the reverse).

### Two geometries

**Separate (Approach 2).** Train two plain BRAVEs, freeze both, and learn
cross-space warps with random init:

| Intent | Path |
|--------|------|
| Tap → water | \(\mathrm{Enc}_X(x) \to W_{xy} \to \mathrm{Dec}_Y\) |
| Water → tap | \(\mathrm{Enc}_Y(y) \to W_{yx} \to \mathrm{Dec}_X\) |
| Stay in domain | encode → decode, no warp |

**Joint (Approach 3).** Train one BRAVE on both domains so they share a latent
\(Z\). Warps are within-space remaps with identity residual init, so training
starts on-manifold and only needs a small domain shift.

Either way the backbones stay frozen. Enc and Dec define a stable map into and
out of \(z\). If they moved, the warp would chase a moving target and could
damage codecs that already reconstruct each domain.

### What the losses are doing

- **Cycle consistency.** Content must survive a round trip:
  \(x \approx G_{yx}(G_{xy}(x))\) (and the symmetric form in \(y\)). In this
  repo the cycle can live on audio (STFT+RMS), on \(z\), or **both**
  (`cycle_domain=audio|latent|joint`); details are in the CycleGAN README.
- **Discriminator.** Dual-headed \(D_Y\): audio MSD on waveforms and/or latent D
  on \(W_{xy}(z_x)\) vs \(\mathrm{Enc}_Y(y)\) (`λ_audio_gan` / `λ_latent_gan`).

Cycle alone is incomplete. On a joint codec, identity warps already satisfy
cycle, so without a discriminator the easy solution is to leave the codes
unchanged. More generally, cycle only asks for invertibility and round-trip
content, and many maps satisfy that without sounding like \(Y\). A useful
summary is that cycle preserves the performance while the discriminator
supplies the domain.

Product inference is usually one direction:
\(\mathrm{Enc}_X \to W_{xy} \to \mathrm{Dec}_Y\).

Ops and modes: [`cyclegan/README.md`](cyclegan/README.md).

---

## 4. Conditional CycleGAN

Conditional CycleGAN combines Fader and CycleGAN so transfer is steerable.
Domains \(X,Y\) have unpaired data \(x\sim p_X\), \(y\sim p_Y\). Three axes
are active at this stage:

| Axis | Objects | Trainable at CycleGAN stage |
|------|---------|-----------------------------|
| BRAVE codecs | \(\mathrm{Enc}_D,\mathrm{Dec}_D\) (optional Fader-widened decoder) | Frozen |
| CycleGAN | Warps \(W_{xy},W_{yx}\); audio discriminators \(D_X,D_Y\) | Hot |
| Fader | Explicit controls \(c_D\); classifier \(C_D\) on content \(z\) | \(C_D\) frozen (probe) |

An empty attribute list on a domain means that side is plain BRAVE
(unconditional decode, no \(c\), no \(C_D\), no class heads). A non-empty list
means that backbone must be a FaderRAVE training checkpoint with a widened
\(\mathrm{Dec}\) and a `latent_discriminator`.

### Generators

\[
G_{xy}(x,c_Y)=\mathrm{Dec}_Y\big(W_{xy}(\mathrm{Enc}_X(x)),\,c_Y\big),\qquad
G_{yx}(y,c_X)=\mathrm{Dec}_X\big(W_{yx}(\mathrm{Enc}_Y(y)),\,c_X\big).
\]

Fader decode is channel-concat: \(\mathrm{Dec}_D(z,c)=\mathrm{Gen}_D([z;c])\)
with \(c\in[-1,1]^{K_D\times T}\). If \(c_Y=\emptyset\), omit the concat.

Warps stay content-only in v1: \(W(z)\) has no \(c\) input and is not FiLM'd.
\(W\) is still co-trained with the \(c\)-family because gradients depend on the
\(c\) used at decode, but at inference \(W(z)\) does not take \(c\).
Controllability comes from \(c_Y\) at decode, which matches the Fader split
where attributes are meant to live outside the warped code.

### Fader pretraining (recall)

Phase 1 trains \(C_D(z)\) with \(+\mathrm{CE}\) against true labels and the
encoder with \(-\mathrm{CE}\), while \(\mathrm{Dec}_D(z,c)\) reconstructs with
explicit \(c\). Attribute information is driven out of content \(z\) into \(c\).
At CycleGAN time \(C_D\) is frozen and reused as an invariance probe.

### Cases A / B / C

Cases are resolved per attribute from the two domains' name lists:

| Case | Config | Forward \(c_Y[a]\) (X→Y) | Return \(c_X^{\mathrm{return}}[a]\) |
|------|--------|---------------------------|-------------------------------------|
| A shared | in both | Pass-through \(c_{\mathrm{true},X}\); optional swap | Same value used forward |
| B target-only | only in Y | Sample \(\mathrm{prior}_Y[a]\) | N/A on \(c_X\); Y→X→Y uses \(c_{\mathrm{true},Y}\) on return |
| C source-local | only in X | Absent from \(c_Y\) | Reuse \(c_{\mathrm{true},X}\) including \(a\) |

Case C means the attribute is absent from the target list. It is still part of
the round-trip via bookkeeping. Default cycle reuses full source-true \(c\) on
return so \(\mathrm{Dec}\) sees the controls it was trained with. Passing a
local attribute on return still leaves content survival as a constraint on
\(z\).

### Cycle consistency with bookkept \(c\)

Return-leg conditioning is never re-inferred from the intermediate fake:

\[
\begin{aligned}
c_Y &\leftarrow \text{assemble (A/B)},\\
y_{\mathrm{fake}} &= G_{xy}(x,c_Y),\\
c_X^{\mathrm{return}} &\leftarrow c_{\mathrm{true},X}(x)\quad\text{(incl. Case C)},\\
\hat x &= G_{yx}(y_{\mathrm{fake}},\,c_X^{\mathrm{return}}),\\
\mathcal{L}_{\mathrm{cyc}}^x &= \mathcal{L}_{\mathrm{recon}}(x,\hat x).
\end{aligned}
\]

The same form holds for \(Y\to X\to Y\). v1 recon is waveform STFT+RMS
(`cycle_domain="audio"`, alias `"waveform"`). Re-extracting \(c\) from a fake would mix
attribute error into the cycle signal. Case C attributes are absent from \(Y\),
so they cannot be recovered from \(y_{\mathrm{fake}}\).

### Warp invariance

\[
\mathcal{L}_{\mathrm{inv}}^{xy}
=\sum_{k\in\mathrm{attrs}(Y)}
\mathrm{CE}\big(C_Y(W_{xy}(\mathrm{Enc}_X(x)))_k,\;\mathrm{Uniform}(K_k)\big).
\]

Gradients go into the warp only; \(C_Y\) is frozen. An empty target attribute
list means this term is off. The intent is that warped \(z\) stays class-free
while attributes are supplied by \(c_Y\) at decode.

### Audio discriminator with AC-GAN heads

\[
D_Y(\cdot)\to\big(\text{realness},\;\{\text{class logits}_k\}\big).
\]

D-step on reals: hinge plus
\(\mathcal{L}_{D,\mathrm{cls}}=\sum_k\mathrm{CE}(D_Y^{\mathrm{cls},k}(y),c_{\mathrm{true}}(y)_k)\).

G-step: hinge plus
\(\mathcal{L}_{\mathrm{adv\_cls}}=\sum_k\mathrm{CE}(D_Y^{\mathrm{cls},k}(G_{xy}(x,c_Y)),c_Y[k])\).

v1 uses an audio multi-scale discriminator (rather than a latent D) so class
evidence lives on the waveform, while \(\mathcal{L}_{\mathrm{inv}}\) keeps \(z\)
class-free.

### Full objective and schedule

\[
\begin{aligned}
\mathcal{L}_G
&= \lambda_{\mathrm{cyc}}\mathcal{L}_{\mathrm{cyc}}
+ \gamma_{\mathrm{gan}}\big(
\lambda_{\mathrm{GAN}}\mathcal{L}_{\mathrm{GAN}}
+\lambda_{\mathrm{FM}}\mathcal{L}_{\mathrm{FM}}
+\lambda_{\mathrm{adv\_cls}}\mathcal{L}_{\mathrm{adv\_cls}}
\big) \\
&\quad+ \gamma_{\mathrm{inv}}\lambda_{\mathrm{inv}}\mathcal{L}_{\mathrm{inv}}
+ \lambda_{\mathrm{id}}\mathcal{L}_{\mathrm{id}}
+ \gamma_{\mathrm{spread}}\lambda_{\mathrm{spread}}\mathcal{L}_{\mathrm{spread}}.
\end{aligned}
\]

- Assemble \(c\) from step 0, including during warmup.
- \(\gamma_{\mathrm{gan}}\): cycle warmup, then GAN ramp; gates GAN, FM, and
  \(\mathcal{L}_{\mathrm{adv\_cls}}\).
- \(\gamma_{\mathrm{inv}}\): starts only after \(\gamma_{\mathrm{gan}}=1\), then
  its own delay/ramp (independent of spread).
- Classic \(\lambda_{\mathrm{id}}=0\) for separate Approach 2, matching current
  unconditional separate runs.

Special cases: both attribute lists empty recovers unconditional CycleGAN. The
first tap↔water recipe uses \(X=\emptyset\), \(Y=\{\texttt{water\_scene}\}\),
so Case B on X→Y and empty \(c_X\) on Y→X.

### Separate vs joint conditional

The CycleGAN objective does not change across foundations. What changes is
codec count, warp init, and how \(c\) is sized for decode:

| Foundation | What it is | CycleGAN |
|------------|------------|----------|
| Separate conditional | Fader on \(X\) and/or \(Y\) alone (\(c\in x\), \(c\in y\)); plain BRAVE means empty \(c\) | Approach 2 |
| Joint conditional | One Fader on \(X\cup Y\) with schema \(c\in x\cup y\) and per-sample availability masks | Approach 3 (`shared_backbone=True`) |

For the joint Fader foundation, schema \(= x\cup y\): one widened \(\mathrm{Dec}\)
(\(128+|x\cup y|\)) and one \(C\) with a head per union attribute. Availability
is handled per sample. Domain-local labels missing on the other domain use a
neutral \(\mathrm{attr\_norm}\) (0 in \([-1,1]\)) with CE masked off on that
head. Shared continuous descriptors are always available from audio.

At CycleGAN time the frozen joint backbone exposes the full schema for decode
width. Cases A/B/C and \(\mathcal{L}_{\mathrm{inv}}\) use native lists per domain
(`native_x` / `native_y`). Assemble fills non-native schema slots with neutral
so \(\mathrm{Dec}\) always sees \(|x\cup y|\) channels.
\(\mathcal{L}_{\mathrm{inv}}\) runs CE-to-uniform only on target-native heads of
the shared \(C\).

Summary for a collaborator: train Fader so each domain's decoder is
controllable and \(z\) is attribute-free; freeze those codecs and their
attribute classifiers; learn CycleGAN warps for unpaired tap↔water. At
transfer time, pick target controls \(c_Y\), warp content only, and decode with
\(c_Y\). Cycle reuses the source's true \(c\) on the return leg. Invariance and
AC-GAN keep attributes out of the warp and visible in the waveform.

Canonical method page (same math, plus ops): [`cyclegan/conditional.md`](cyclegan/conditional.md).

---

## 5. Examples

Notation for every walkthrough:

- \(z_x = \mathrm{Enc}_X(x)\)
- \(z_{xy} = W_{xy}(z_x)\)
- \(y_{\mathrm{fake}} = \mathrm{Dec}_Y(z_{xy},\, c_Y)\)
- \(\hat{x} = \mathrm{Dec}_X\big(W_{yx}(\mathrm{Enc}_Y(y_{\mathrm{fake}})),\, c_X^{\mathrm{return}}\big)\)
- Cycle compares \(\hat{x}\) to \(x\)

### Example 1: pure Case B (shipped first recipe)

**Setup:** plain BRAVE tap (attrs \(=\emptyset\)) paired with Fader water and
`water_scene` ∈ `{other, storm, coastal}`.

| Attr | Case |
|------|------|
| `water_scene` | **B** |

1. Sample or choose \(c_Y = \{\texttt{water\_scene}=\texttt{coastal}\}\).
2. \(z_x = \mathrm{Enc}_X(x)\) (content only).
3. \(z_{xy} = W_{xy}(z_x)\) (still no \(c\)).
4. \(y_{\mathrm{fake}} = \mathrm{Dec}_Y(z_{xy},\, c_Y)\) (water-like, coastal).
5. \(c_X^{\mathrm{return}} = \emptyset\) because tap Dec is unconditional.
6. \(\hat{x} = \mathrm{Dec}_X(W_{yx}(\mathrm{Enc}_Y(y_{\mathrm{fake}})))\).
7. \(\mathcal{L}_{\mathrm{cyc}}\): \(\hat{x}\approx x\).

The scene is chosen on the way to water. There is nothing to bookkeep on
return.

### Example 2: pure Case A (shared continuous)

**Setup (pedagogical):** both domains are Faders with attrs
\(=\{\texttt{rms}, \texttt{centroid}\}\) only.

| Attr | Case |
|------|------|
| `rms`, `centroid` | **A** |

Suppose this tap crop has normalized
\(c_{\mathrm{true},X} = \{\texttt{rms}=+0.4,\, \texttt{centroid}=-0.2\}\).

1. Assemble \(c_Y\) by pass-through using the same \(\{+0.4, -0.2\}\).
   Training may optionally swap with another clip's attrs.
2. Encode, warp, then \(\mathrm{Dec}_Y(\cdot, c_Y)\).
3. Return with \(c_X^{\mathrm{return}}\) equal to the same values used forward.
4. \(\hat{x} = \mathrm{Dec}_X(z_{yx},\, c_X^{\mathrm{return}})\).

Shared knobs travel with the clip. Return reuses the forward choice so the
cycle objective stays focused on content.

### Example 3: pure Case C (`tap_hardness`)

**Setup (pedagogical):** tap Fader attrs \(=\{\texttt{tap\_hardness}\}\);
water is plain BRAVE (attrs \(=\emptyset\)).

| Attr | Case |
|------|------|
| `tap_hardness` | **C** |

\(c_{\mathrm{true},X} = \{\texttt{tap\_hardness}=+0.7\}\).

1. Assemble \(c_Y\) as empty; hardness is absent from \(c_Y\).
2. \(z_x = \mathrm{Enc}_X(x)\). Under Fader training, hardness should live in
   \(c\) rather than in \(z\).
3. \(z_{xy} = W_{xy}(z_x)\); \(y_{\mathrm{fake}} = \mathrm{Dec}_Y(z_{xy})\)
   (unconditional water decode).
4. Return with bookkept
   \(c_X^{\mathrm{return}} = \{\texttt{tap\_hardness}=+0.7\}\).
5. \(\hat{x} = \mathrm{Dec}_X(z_{yx},\, c_X^{\mathrm{return}})\).

Case C never appears in the Y decode. It is still passed back so
\(\mathrm{Dec}_X\) receives the controls it was trained with. Restoring
hardness on return leaves content survival as a constraint on \(z\).

### Example 4: mixed A + B + C

**Setup:**

| Domain | Attributes |
|--------|------------|
| X (tap Fader) | `rms`, `centroid`, `tap_hardness` |
| Y (water Fader) | `rms`, `centroid`, `water_scene` |

| Attr | Case |
|------|------|
| `rms`, `centroid` | **A** |
| `water_scene` | **B** |
| `tap_hardness` | **C** |

Concrete values for one crop \(x\):

\[
c_{\mathrm{true},X}(x)=
\{\texttt{rms}=+0.4,\;
\texttt{centroid}=-0.2,\;
\texttt{tap\_hardness}=+0.7\}
\]

Sample Case B: `water_scene = storm`.

**Step 0: assemble \(c_Y\)**

| Channel | Source | Value |
|---------|--------|-------|
| `rms` | A pass-through | `+0.4` |
| `centroid` | A pass-through | `-0.2` |
| `water_scene` | B sample | `storm` |
| `tap_hardness` | (omitted) | not present |

**Steps 1–3: forward transfer**

1. \(z_x = \mathrm{Enc}_X(x)\)
2. \(z_{xy} = W_{xy}(z_x)\). \(\mathcal{L}_{\mathrm{inv}}\) pushes class
   predictions on \(z_{xy}\) toward uniform.
3. \(y_{\mathrm{fake}} = \mathrm{Dec}_Y([z_{xy};\, c_Y])\), which should sound
   water-like and storm-like, with rms/centroid near the tap crop's values.

**Step 4: bookkeep return \(c_X\)** (taken from \(c_{\mathrm{true},X}\), never
from \(y_{\mathrm{fake}}\))

\[
c_X^{\mathrm{return}} = c_{\mathrm{true},X}(x)
=\{\texttt{rms}=+0.4,\;
\texttt{centroid}=-0.2,\;
\texttt{tap\_hardness}=+0.7\}
\]

A attrs match the forward values. The C attr is restored even though Y never
saw it. The B attr is absent from \(c_X\).

**Steps 5–7: return and cycle**

5. \(z_y^{\mathrm{fake}} = \mathrm{Enc}_Y(y_{\mathrm{fake}})\);
   \(z_{yx} = W_{yx}(z_y^{\mathrm{fake}})\)
6. \(\hat{x} = \mathrm{Dec}_X([z_{yx};\, c_X^{\mathrm{return}}])\)
7. \(\mathcal{L}_{\mathrm{cyc}}^x = \mathrm{STFT+RMS}(x, \hat{x})\)

```text
x (tap)
 │
 │  c_true,X = {rms:+0.4, centroid:-0.2, hardness:+0.7}
 ▼
Enc_X --> z_x --> W_xy --> z_xy --> Dec_Y(., c_Y) --> y_fake
                              |
                    c_Y assembled:
                    A: rms+0.4, centroid-0.2
                    B: water_scene=storm
                    C: (hardness omitted)
                              |
                              v
                         Enc_Y(y_fake) --> W_yx --> z_yx
                                                  |
                         c_X^return = c_true,X     |
                         (A+C bookkept; no B)      |
                                                  v
                                          Dec_X(., c_X^return) --> x_hat
                                                                      |
                                                               L_cyc(x, x_hat)
```

**Shipped joint tap↔water.**
[`configs/brave_fader_joint_tap_water.gin`](../configs/brave_fader_joint_tap_water.gin)
uses schema
`{centroid, rms, bandwidth, sharpness, booming, water_scene}`. The five
continuous descriptors are Case A and `water_scene` is Case B. That gin has no
Case C attribute. Examples 3 and 4 include `tap_hardness` so the method table
is complete; it is not a current training attribute.

### If return \(c\) were re-inferred from \(y_{\mathrm{fake}}\)

Cycle should measure content survival. Attribute error on the fake would leak
into \(\mathcal{L}_{\mathrm{cyc}}\). Shared A attrs might be roughly guessable
from water audio. Case C attrs such as `tap_hardness` cannot be recovered from
\(y_{\mathrm{fake}}\). Bookkeeping avoids both problems.

---

## Further reading

- Arc and reading order: [`domain_adaptation_arc.md`](domain_adaptation_arc.md)
- Unconditional CycleGAN ops: [`cyclegan/README.md`](cyclegan/README.md)
- Conditional CycleGAN math: [`cyclegan/conditional.md`](cyclegan/conditional.md)
- Fader knobs and export: [`fader_host_controls.md`](fader_host_controls.md)
