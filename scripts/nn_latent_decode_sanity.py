#!/usr/bin/env python3
"""Sanity check: is W_xy near real Enc_Y codes that decode well?

For tap crops:
  1. z_xy = W_xy(Enc_X(x))
  2. For each latent frame, find nearest Enc_Y(y) frame (L2)
  3. Decode both z_xy and the NN codes with Dec_Y

If Dec(NN) sounds good but Dec(z_xy) does not → hollow/adversarial codes
(on the Y cloud in aggregate, but not decoder-valid). If both sound bad →
PCA "overlap" is misleading (wrong region / geometry).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors

_BRAVE = Path(__file__).resolve().parents[1]
for p in (_BRAVE / "latent_exploration", _BRAVE / "RAVE", _BRAVE / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from load_model import load_audio, load_model, save_audio  # noqa: E402
from rave.canonicalizer.cycle_inference import (  # noqa: E402
    load_cyclegan_warps_from_checkpoint,
)
from rave.canonicalizer.viz import latent_frames_to_points  # noqa: E402

import demo_assets as da  # noqa: E402

BRAVE_STORAGE = Path(
    os.environ.get(
        "BRAVE_STORAGE", f"/data/hai-res/{os.environ.get('USER', 'p1long')}/BRAVE-data"
    )
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--cycle-ckpt",
        type=Path,
        required=True,
        help="cyclegan_latent.ckpt (reads backbone/db paths from manifest)",
    )
    p.add_argument(
        "--tap",
        type=Path,
        default=BRAVE_STORAGE / "tap_samples/audio_subset/sm57-0.wav",
    )
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--n-crops-y", type=int, default=128)
    p.add_argument("--max-points-y", type=int, default=4096)
    p.add_argument("--n-signal", type=int, default=65536)
    p.add_argument("--segment-sec", type=float, default=3.0)
    p.add_argument("--max-sec", type=float, default=9.0)
    p.add_argument("--gpu", action="store_true")
    p.add_argument("--label", default="")
    return p.parse_args()


@torch.no_grad()
def decode_latent(backbone, z: torch.Tensor, target_len: int) -> torch.Tensor:
    y = backbone.decode(z)
    if y.shape[-1] > target_len:
        y = y[..., :target_len]
    elif y.shape[-1] < target_len:
        y = torch.nn.functional.pad(y, (0, target_len - y.shape[-1]))
    return y


@torch.no_grad()
def latent_to_frame_matrix(z: torch.Tensor) -> np.ndarray:
    """(B, C, T) → (T, C) for B=1."""
    assert z.shape[0] == 1
    return z[0].detach().permute(1, 0).cpu().numpy()


@torch.no_grad()
def frames_to_latent(frames: np.ndarray, device: torch.device) -> torch.Tensor:
    """(T, C) → (1, C, T)."""
    return torch.from_numpy(frames.T).float().unsqueeze(0).to(device)


def run(args: argparse.Namespace) -> dict:
    device = torch.device("cuda" if args.gpu else "cpu")
    if args.gpu and not torch.cuda.is_available():
        raise RuntimeError("--gpu requested but CUDA unavailable")

    man = json.loads(
        (args.cycle_ckpt.parent / "cyclegan_latent.manifest.json").read_text()
    )
    label = args.label or args.cycle_ckpt.parent.name
    print(f"\n===== {label} =====")
    print(f"  cycle: {args.cycle_ckpt}")
    print(f"  geometry: {man.get('geometry')} shared={man.get('shared_backbone')}")

    bx = Path(man["backbone_x_ckpt"])
    by = Path(man["backbone_y_ckpt"])
    db_y = Path(man["db_path_y"])

    backbone_x = load_model(str(bx), use_gpu=args.gpu)
    backbone_y = (
        backbone_x
        if bx.resolve() == by.resolve()
        else load_model(str(by), use_gpu=args.gpu)
    )
    warp_xy, _, _ = load_cyclegan_warps_from_checkpoint(
        str(args.cycle_ckpt), backbone_x=backbone_x, backbone_y=backbone_y
    )
    warp_xy = warp_xy.to(device).eval()
    sr = int(backbone_y.sr)

    print(f"  building Enc_Y bank from {db_y}…")
    enc_y = da.collect_in_domain_points(
        backbone_y,
        db_y,
        n_signal=args.n_signal,
        n_crops=args.n_crops_y,
        max_points=args.max_points_y,
        device=device,
    )
    print(f"  Enc_Y bank: {enc_y.shape}")
    nn = NearestNeighbors(n_neighbors=1, algorithm="auto").fit(enc_y)

    x = load_audio(args.tap, backbone_y, device=device)
    x = da.peak_normalize(da.truncate(x, sr, args.max_sec))
    segs = da.split_segments(x, sr, args.segment_sec)
    print(f"  tap={args.tap.name}: {len(segs)} × {args.segment_sec}s")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    dists_all: List[float] = []
    tap_parts: List[torch.Tensor] = []
    wxy_parts: List[torch.Tensor] = []
    nn_parts: List[torch.Tensor] = []

    for i, seg in enumerate(segs):
        z_x = da.encode_mean(backbone_x, seg.unsqueeze(0))
        z_xy = warp_xy(z_x)
        frames = latent_to_frame_matrix(z_xy)
        d, idx = nn.kneighbors(frames)
        dists_all.extend(d[:, 0].tolist())
        nn_frames = enc_y[idx[:, 0]]
        z_nn = frames_to_latent(nn_frames, device)

        y_wxy = da.peak_normalize(
            decode_latent(backbone_y, z_xy, seg.shape[-1])[0]
        )
        y_nn = da.peak_normalize(
            decode_latent(backbone_y, z_nn, seg.shape[-1])[0]
        )
        tap_parts.append(seg.cpu())
        wxy_parts.append(y_wxy.cpu())
        nn_parts.append(y_nn.cpu())

        stem = out / f"seg{i:02d}"
        stem.mkdir(parents=True, exist_ok=True)
        save_audio(stem / "00_tap.wav", seg.cpu(), sr)
        save_audio(stem / "01_dec_wxy.wav", y_wxy.cpu(), sr)
        save_audio(stem / "02_dec_nn_ency.wav", y_nn.cpu(), sr)
        print(
            f"  seg{i}: mean NN L2={float(d.mean()):.3f}  "
            f"p50={float(np.median(d)):.3f}  max={float(d.max()):.3f}"
        )

    # interleaved: tap | Dec(W_xy) | Dec(NN) per segment
    demo_parts: List[torch.Tensor] = []
    for t, w, n in zip(tap_parts, wxy_parts, nn_parts):
        demo_parts.extend([t, w, n])
    demo = da.concat_with_silence(demo_parts, silence_sec=0.25, sr=sr)
    save_audio(out / "demo_tap_wxy_nn.wav", demo, sr)

    # also a bank decode of a few random Enc_Y frames as Y-recon reference
    rng = np.random.default_rng(0)
    pick = enc_y[rng.choice(len(enc_y), size=min(256, len(enc_y)), replace=False)]
    # reshape to a short latent clip
    z_ref = frames_to_latent(pick, device)
    # pad/truncate time to ~segment
    target_t = int(round(args.segment_sec * sr))
    y_ref = da.peak_normalize(decode_latent(backbone_y, z_ref, target_t)[0])
    save_audio(out / "ref_dec_random_ency_frames.wav", y_ref.cpu(), sr)

    summary = {
        "label": label,
        "cycle_ckpt": str(args.cycle_ckpt),
        "geometry": man.get("geometry"),
        "tap": str(args.tap),
        "n_enc_y_bank": int(enc_y.shape[0]),
        "n_query_frames": len(dists_all),
        "mean_nn_l2": float(np.mean(dists_all)),
        "median_nn_l2": float(np.median(dists_all)),
        "p90_nn_l2": float(np.percentile(dists_all, 90)),
        "max_nn_l2": float(np.max(dists_all)),
        "out_dir": str(out),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"  wrote {out}/demo_tap_wxy_nn.wav (tap | Dec(W_xy) | Dec(NN Enc_Y))")
    print(
        f"  NN L2 mean={summary['mean_nn_l2']:.3f}  "
        f"med={summary['median_nn_l2']:.3f}  p90={summary['p90_nn_l2']:.3f}"
    )
    return summary


def main() -> None:
    args = parse_args()
    run(args)


if __name__ == "__main__":
    main()
