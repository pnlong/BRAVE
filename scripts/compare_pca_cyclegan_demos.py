#!/usr/bin/env python3
"""Side-by-side listen: full-128 CycleGAN vs PCA-k=8 on shotgun tap clips.

Writes under BRAVE-data (default)::

  pca_vs_full128_listen/<domain>/<clip_stem>/
    00_input.wav
    01_full128.wav
    02_pca8.wav
    ab_full_then_pca.wav   # input | full | pca with short silences
  index.md
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

_BRAVE = Path(__file__).resolve().parents[1]
for p in (_BRAVE / "latent_exploration", _BRAVE / "RAVE", _BRAVE / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from load_model import load_audio, load_model  # noqa: E402
from rave.canonicalizer.config import load_cyclegan_checkpoint  # noqa: E402
from rave.canonicalizer.cycle_inference import (  # noqa: E402
    load_cyclegan_warps_from_checkpoint,
    transfer_x_to_y,
)
import demo_assets as da  # noqa: E402

BRAVE_STORAGE = Path(
    os.environ.get(
        "BRAVE_STORAGE",
        f"/data/hai-res/{os.environ.get('USER', 'p1long')}/BRAVE-data",
    )
)

DEFAULT_DOMAINS = (
    "rain_sounds",
    "birds_chirping",
    "fire_crackling",
    "waves_crashing",
    "babbling_brook",
    "night_ambience",
)


def _peak_norm_np(x: np.ndarray, peak: float = 0.95) -> np.ndarray:
    m = float(np.max(np.abs(x))) + 1e-8
    return (x * (peak / m)).astype(np.float32)


def _resolve_run(playlist: str, kind: str) -> Path | None:
    root = BRAVE_STORAGE / "yt_playlists" / playlist / "runs"
    if kind == "pca":
        pattern = f"tap_fx_sc_{playlist}_pca8_wf_cyc_mlp2_*"
    else:
        pattern = f"tap_fx_sc_{playlist}_wf_cyc_mlp2_*"
    for d in sorted(root.glob(pattern)):
        ck = d / "cyclegan_latent.ckpt"
        if ck.is_file():
            return ck
    return None


def _silence(sr: int, sec: float) -> np.ndarray:
    return np.zeros(max(int(sr * sec), 1), dtype=np.float32)


@torch.no_grad()
def _transfer(
    wav_ct: torch.Tensor,
    backbone_x,
    backbone_y,
    warp,
    mode: str,
) -> np.ndarray:
    """``wav_ct`` is ``(C, T)``; returns mono float32."""
    y = transfer_x_to_y(
        wav_ct.unsqueeze(0), backbone_x, backbone_y, warp, mode=mode
    )[0]
    return y.detach().float().cpu().numpy().reshape(-1)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--domains", nargs="+", default=list(DEFAULT_DOMAINS))
    p.add_argument(
        "--tap-dir",
        type=Path,
        default=BRAVE_STORAGE / "tap_samples/audio_subset_shotgun",
    )
    p.add_argument(
        "--taps",
        nargs="+",
        default=[
            "Shotgun-tapping_4.unnormalized.wav",
            "Shotgun-drumroll_1.unnormalized.wav",
            "Shotgun-softshoe_1.unnormalized.wav",
            "Shotgun-scraping_3.unnormalized.wav",
        ],
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=BRAVE_STORAGE / "pca_vs_full128_listen",
    )
    p.add_argument("--max-sec", type=float, default=8.0)
    p.add_argument("--gap-sec", type=float, default=0.4)
    p.add_argument("--gpu", action="store_true")
    args = p.parse_args()

    use_gpu = bool(args.gpu and torch.cuda.is_available())
    device = torch.device("cuda" if use_gpu else "cpu")
    print(f"device={device}")

    tap_paths = [args.tap_dir / n for n in args.taps if (args.tap_dir / n).is_file()]
    if not tap_paths:
        raise SystemExit(f"no tap wavs under {args.tap_dir}")

    out_root = args.out_dir
    out_root.mkdir(parents=True, exist_ok=True)
    index_lines = [
        "# PCA-8 vs full-128 CycleGAN (shotgun tap)",
        "",
        f"Tap dir: `{args.tap_dir}`",
        f"Max sec: {args.max_sec}",
        "",
        "Per clip: `00_input.wav`, `01_full128.wav`, `02_pca8.wav`, "
        "`ab_full_then_pca.wav` (input → full128 → pca8).",
        "",
    ]

    backbone_x = None
    backbone_x_path = None
    backbone_y = None
    backbone_y_path = None

    for domain in args.domains:
        full_ck = _resolve_run(domain, "full")
        pca_ck = _resolve_run(domain, "pca")
        if full_ck is None or pca_ck is None:
            print(f"SKIP {domain}: full={full_ck} pca={pca_ck}")
            index_lines.append(f"- **{domain}**: skipped (missing ckpt)")
            continue

        print(f"\n=== {domain}")
        print(f"  full={full_ck}")
        print(f"  pca ={pca_ck}")

        _, _, man_full = load_cyclegan_checkpoint(full_ck)
        x_path = man_full.backbone_x_ckpt
        y_path = man_full.backbone_y_ckpt

        if backbone_x is None or backbone_x_path != x_path:
            print(f"  loading X {x_path}")
            backbone_x = load_model(x_path, use_gpu=use_gpu)
            backbone_x.eval()
            backbone_x_path = x_path
        if backbone_y is None or backbone_y_path != y_path:
            print(f"  loading Y {y_path}")
            backbone_y = load_model(y_path, use_gpu=use_gpu)
            backbone_y.eval()
            backbone_y_path = y_path

        sr = int(backbone_x.sr)

        warp_full, _, man_f = load_cyclegan_warps_from_checkpoint(
            str(full_ck), backbone_x=backbone_x, backbone_y=backbone_y
        )
        warp_pca, _, man_p = load_cyclegan_warps_from_checkpoint(
            str(pca_ck), backbone_x=backbone_x, backbone_y=backbone_y
        )
        warp_full.eval()
        warp_pca.eval()
        print(
            f"  full pca_rank={getattr(man_f, 'pca_rank', None)}  "
            f"pca pca_rank={getattr(man_p, 'pca_rank', None)}"
        )

        domain_dir = out_root / domain
        domain_dir.mkdir(parents=True, exist_ok=True)
        index_lines += [
            f"## {domain}",
            "",
            f"- full128: `{full_ck}`",
            f"- pca8: `{pca_ck}`",
            "",
        ]

        for tap_path in tap_paths:
            x = load_audio(tap_path, backbone_x, device=device)
            x = da.truncate(x, sr, args.max_sec)
            x = da.peak_normalize(x)

            y_full = _transfer(
                x, backbone_x, backbone_y, warp_full, man_f.canonicalizer_type
            )
            y_pca = _transfer(
                x, backbone_x, backbone_y, warp_pca, man_p.canonicalizer_type
            )
            x_np = _peak_norm_np(x.detach().cpu().numpy().reshape(-1))
            y_full = _peak_norm_np(y_full)
            y_pca = _peak_norm_np(y_pca)

            stem = da.clip_stem(tap_path)
            clip_dir = domain_dir / stem
            clip_dir.mkdir(parents=True, exist_ok=True)
            sf.write(str(clip_dir / "00_input.wav"), x_np, sr)
            sf.write(str(clip_dir / "01_full128.wav"), y_full, sr)
            sf.write(str(clip_dir / "02_pca8.wav"), y_pca, sr)

            gap = _silence(sr, args.gap_sec)
            ab = np.concatenate([x_np, gap, y_full, gap, y_pca])
            sf.write(str(clip_dir / "ab_full_then_pca.wav"), ab, sr)

            (clip_dir / "manifest.json").write_text(
                json.dumps(
                    {
                        "domain": domain,
                        "tap": str(tap_path),
                        "full128_ckpt": str(full_ck),
                        "pca8_ckpt": str(pca_ck),
                        "pca_rank": getattr(man_p, "pca_rank", None),
                        "max_sec": args.max_sec,
                        "sr": sr,
                    },
                    indent=2,
                )
                + "\n"
            )
            rel = clip_dir.relative_to(out_root)
            index_lines.append(f"- `{rel}/ab_full_then_pca.wav`")
            print(f"  wrote {clip_dir}")

        index_lines.append("")

    (out_root / "index.md").write_text("\n".join(index_lines) + "\n")
    print(f"\nDone → {out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
