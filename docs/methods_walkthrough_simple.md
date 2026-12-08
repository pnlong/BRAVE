# Conditional CycleGAN, simplest case (Case A only)

A slim walkthrough. Scope is intentionally narrow so we can iterate later.

**Fixed in this note**

- Domains: tap \(X\), water \(Y\)
- Geometry: **separate** codecs (one Fader on tap, one Fader on water)
- Attributes: **Case A only**, shared continuous controls such as `rms` and `centroid`
- Identity loss: **off** (\(\lambda_{\mathrm{id}}=0\))
- Domain critic: **waveform** real vs fake (the setting that sounded better in practice)

**Left out for now** (see [`methods_walkthrough.md`](methods_walkthrough.md))

- Case B (`water_scene`) and Case C (source-local attrs)
- Joint embedding / shared backbone
- Latent-domain discriminators as the primary critic
- Full schedule details

---

## 1. Unconditional BRAVE (one domain)

```mermaid
flowchart LR
  x[audio_x] --> Enc[Enc]
  Enc --> z[z_128]
  z --> Dec[Dec]
  Dec --> xhat[audio_hat]
```

\[
x \xrightarrow{\mathrm{Enc}} z \xrightarrow{\mathrm{Dec}} \hat{x}
\]

Everything about the sound lives in \(z\). That is fine for in-domain
resynthesis. Feeding tap into a water-only model usually fails because tap is
out of distribution for \(\mathrm{Enc}_Y\).

---

## 2. Fader on each domain (shared continuous knobs)

Train **two** FaderRAVEs separately: one on tap, one on water. Both use the
**same** continuous attribute names, e.g. `{rms, centroid}`.

The decoder is widened by concatenating normalized attributes
\(c\in[-1,1]^{D\times T}\):

\[
\mathrm{Dec}([z;\, c]).
\]

```mermaid
flowchart LR
  x[audio] --> Enc[Enc]
  Enc --> z[z_content]
  x --> Ext[extract_rms_centroid]
  Ext --> c[c_norm]
  z --> Cat[concat]
  c --> Cat
  Cat --> Dec[Dec]
  Dec --> xhat[audio_hat]
```

During Fader training:

- Dec reconstructs with the **true** \(c\) for that clip.
- A latent classifier tries to read attributes from \(z\); the encoder is trained
  against that, so attribute information is pushed into \(c\) rather than into
  \(z\).

Continuous values are min/max-normalized into \([-1,1]\) for the concat
channels. The latent classifier typically sees bucketized versions of those
values during the adversarial term.

After this stage you can keep \(z\) fixed and change `rms` / `centroid` at
decode time on a single domain.

---

## 3. Separate CycleGAN without attributes (reminder)

Freeze both codecs. Learn warps \(W_{xy}\) and \(W_{yx}\) between their latent
spaces.

```mermaid
flowchart LR
  x[tap_x] --> EncX[Enc_X]
  EncX --> zx[z_x]
  zx --> Wxy[W_xy]
  Wxy --> zxy[z_xy]
  zxy --> DecY[Dec_Y]
  DecY --> yfake[y_fake]
```

```mermaid
flowchart LR
  y[water_y] --> EncY[Enc_Y]
  EncY --> zy[z_y]
  zy --> Wyx[W_yx]
  Wyx --> zyx[z_yx]
  zyx --> DecX[Dec_X]
  DecX --> xfake[x_fake]
```

Two pressures:

- **Cycle:** \(x \approx G_{yx}(G_{xy}(x))\) and the symmetric form in \(y\)
  (here: waveform STFT+RMS).
- **Waveform \(D\):** \(y_{\mathrm{fake}}\) should look like real water audio
  (and symmetrically for \(x_{\mathrm{fake}}\)).

Product path for tap→water: \(\mathrm{Enc}_X \to W_{xy} \to \mathrm{Dec}_Y\).

---

## 4. Case A conditional CycleGAN

Same separate frozen Faders and warps, but each decode also gets the shared
continuous \(c\).

Because the attributes exist on **both** domains, Case A means:

| Direction | How \(c\) is chosen |
|-----------|---------------------|
| Forward X→Y | **Pass through** \(c_{\mathrm{true},X}(x)\) (optional swap in training) |
| Return Y→X | Reuse the **same** values that were used forward |

There is no sampling of a water-only label, and no tap-only attribute to
bookkeep beyond that shared pass-through.

### Generator

\[
G_{xy}(x,c_Y)=\mathrm{Dec}_Y\big(W_{xy}(\mathrm{Enc}_X(x)),\,c_Y\big)
\]

with \(c_Y \leftarrow c_{\mathrm{true},X}(x)\) under Case A pass-through
(e.g. the tap crop's normalized `rms` and `centroid`).

```mermaid
flowchart TB
  subgraph forward [X_to_Y_forward]
    x[tap_x] --> EncX[Enc_X]
    x --> Cx[c_true_X]
    EncX --> zx[z_x]
    zx --> Wxy[W_xy]
    Wxy --> zxy[z_xy]
    Cx --> cY[c_Y_passthrough]
    zxy --> DecY[Dec_Y]
    cY --> DecY
    DecY --> yfake[y_fake]
  end
```

Warps stay content-only: \(W(z)\) does not take \(c\). The continuous knobs
enter only at decode.

### Round trip with bookkept \(c\)

\[
\begin{aligned}
c_Y &\leftarrow c_{\mathrm{true},X}(x),\\
y_{\mathrm{fake}} &= G_{xy}(x,c_Y),\\
c_X^{\mathrm{return}} &\leftarrow c_Y,\\
\hat{x} &= G_{yx}(y_{\mathrm{fake}},\,c_X^{\mathrm{return}}),\\
\mathcal{L}_{\mathrm{cyc}}^x &= \mathcal{L}_{\mathrm{recon}}(x,\hat{x}).
\end{aligned}
\]

```mermaid
flowchart TB
  x[tap_x] --> EncX[Enc_X]
  x --> cTrue[c_true_X]
  EncX --> zx[z_x]
  zx --> Wxy[W_xy]
  Wxy --> zxy[z_xy]
  cTrue --> cY[c_Y]
  zxy --> DecY[Dec_Y]
  cY --> DecY
  DecY --> yfake[y_fake]
  yfake --> EncY[Enc_Y]
  EncY --> zyfake[z_y_fake]
  zyfake --> Wyx[W_yx]
  Wyx --> zyx[z_yx]
  cY --> cRet[c_X_return]
  zyx --> DecX[Dec_X]
  cRet --> DecX
  DecX --> xhat[x_hat]
  x -.-> Lcyc[L_cyc_vs_x]
  xhat -.-> Lcyc
```

Return \(c\) is bookkept from the source (the values used forward). It is not
re-inferred from \(y_{\mathrm{fake}}\). Cycle should measure whether **content**
survived in \(z\); the continuous knobs are carried explicitly.

### What the waveform discriminator does here

\(D_Y\) sees full audio and answers real water vs fake transferred water
(hinge GAN, plus feature matching as usual). In this Case A continuous setup,
the distinctive conditioning story is the shared `rms` / `centroid` channels at
decode. Discrete AC-GAN class heads matter once you add labels such as
`water_scene` (Case B); they are not the focus of this note.

Optional invariance pressure from Fader's frozen latent classifier can still
discourage continuous-attribute leakage in warped \(z\). The practical split we
want is:

1. From warped \(z\): hard to recover the conditioning.
2. From \(G_{xy}(x,c_Y)\): the decode used the requested continuous \(c_Y\).

### Losses we keep in this sketch

\[
\mathcal{L}_G
=
\lambda_{\mathrm{cyc}}\mathcal{L}_{\mathrm{cyc}}
+ \gamma_{\mathrm{gan}}\big(
\lambda_{\mathrm{GAN}}\mathcal{L}_{\mathrm{GAN}}
+\lambda_{\mathrm{FM}}\mathcal{L}_{\mathrm{FM}}
\big)
+ \cdots
\]

with \(\lambda_{\mathrm{id}}=0\). The \(\cdots\) can include spread / invariance
terms from the full trainer; they are not required to understand Case A
pass-through.

---

## 5. Worked numbers

Tap crop \(x\) with normalized

\[
c_{\mathrm{true},X}=\{\texttt{rms}=+0.4,\;\texttt{centroid}=-0.2\}.
\]

1. \(c_Y=\{\texttt{rms}=+0.4,\;\texttt{centroid}=-0.2\}\) (pass-through).
2. \(z_x=\mathrm{Enc}_X(x)\), \(z_{xy}=W_{xy}(z_x)\).
3. \(y_{\mathrm{fake}}=\mathrm{Dec}_Y([z_{xy};\,c_Y])\): water-like audio steered
   by those continuous values.
4. \(c_X^{\mathrm{return}}=c_Y\).
5. \(\hat{x}=\mathrm{Dec}_X([W_{yx}(\mathrm{Enc}_Y(y_{\mathrm{fake}}));\,c_X^{\mathrm{return}}])\).
6. \(\mathcal{L}_{\mathrm{cyc}}\) compares \(\hat{x}\) to \(x\).

At inference for tap→water you often keep the same idea: encode tap, warp,
decode with either extracted or manually set `rms` / `centroid`.

---

## 6. Mental model

```mermaid
flowchart LR
  subgraph content [content_path]
    EncX[Enc_X] --> W[W_xy] --> zY[z_in_Y_space]
  end
  subgraph cond [conditioning_path]
    cIn[c_rms_centroid] --> DecY[Dec_Y]
  end
  zY --> DecY
  DecY --> out[water_like_audio]
```

- **Content path:** \(\mathrm{Enc}_X \to W_{xy}\) (no \(c\)).
- **Conditioning path:** shared continuous \(c\) into \(\mathrm{Dec}_Y\).
- **Domain path:** waveform \(D_Y\) pushes the output to sound like water.
- **Cycle path:** round trip with the same \(c\) bookkept on return.

---

## Next iterations

Natural extensions when you want them:

1. Add Case B (`water_scene`): sample / choose a Y-only discrete label; AC-GAN
   class heads on \(D_Y\); \(\mathcal{L}_{\mathrm{inv}}\) on warped \(z\).
2. Add Case C (tap-only attr): omit from \(c_Y\), bookkeep on return.
3. Joint foundation: one Fader on \(X\cup Y\), within-space warps.

Full write-up: [`methods_walkthrough.md`](methods_walkthrough.md).  
Method math: [`cyclegan/conditional.md`](cyclegan/conditional.md).
