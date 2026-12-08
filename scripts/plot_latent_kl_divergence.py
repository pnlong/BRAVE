#!/usr/bin/env python3
"""Per-latent KL vs prior (RAVE paper Fig. 7 / appendix D style).

For each variational BRAVE checkpoint, encode LMDB crops and plot the mean
per-dimension KL of ``q(z|x)=N(μ,σ²)`` vs ``N(0,I)``:

    kl_d = μ_d² + σ_d² − log(σ_d²) − 1

(same per-dim term as ``VariationalEncoder.reparametrize``, before β).

Also marks the RAVE fidelity rank at ``--fidelity`` (from checkpoint buffers)
so you can compare KL spikes with the PCA-informed warp width.

Example::

  python scripts/plot_latent_kl_divergence.py --gpu \\
    --out-dir \$BRAVE_STORAGE/latent_kl_divergence
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

_BRAVE = Path(__file__).resolve().parents[1]
for p in (_BRAVE / "latent_exploration", _BRAVE / "RAVE", _BRAVE / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from load_model import load_model  # noqa: E402
import demo_assets as da  # noqa: E402
from rave import blocks  # noqa: E402

BRAVE_STORAGE = Path(
    os.environ.get(
        "BRAVE_STORAGE",
        f"/data/hai-res/{os.environ.get('USER', 'p1long')}/BRAVE-data",
    )
)


def export_fidelity_rank(fidelity: torch.Tensor, f: float = 0.95) -> int:
    var = fidelity.detach().float().cpu().numpy()
    return max(int(np.argmax(var > float(f))), 1)


def power_of_two(n: int) -> int:
    return int(2 ** math.ceil(math.log2(max(int(n), 1))))


@torch.no_grad()
def mean_kl_per_dim(
    model,
    db_path: Path,
    *,
    n_signal: int = 131072,
    max_crops: int = 256,
    batch_size: int = 4,
    device: torch.device,
) -> np.ndarray:
    """Return shape ``(latent_size,)`` mean KL terms over crops × time."""
    if not isinstance(model.encoder, blocks.VariationalEncoder):
        raise TypeError("model must use VariationalEncoder")

    ds = da.build_lmdb_crop_dataset(db_path, n_signal, model.n_channels)
    n = min(len(ds), max_crops)
    loader = DataLoader(
        torch.utils.data.Subset(ds, range(n)),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    latent_size = int(model.latent_size)
    sum_kl = torch.zeros(latent_size, device=device)
    n_frames = 0

    model.eval()
    for batch in loader:
        if isinstance(batch, (tuple, list)):
            x = batch[0]
        else:
            x = batch
        x = x.to(device)
        if x.dim() == 2:
            x = x.unsqueeze(1)
        z_raw = model.encode(x)
        if isinstance(z_raw, tuple):
            z_raw = z_raw[0]
        mean, scale = z_raw.chunk(2, dim=1)
        std = torch.nn.functional.softplus(scale) + 1e-4
        var = std * std
        logvar = torch.log(var)
        # (B, D, T) → sum over B,T then accumulate
        kl = mean * mean + var - logvar - 1.0
        sum_kl += kl.sum(dim=(0, 2))
        n_frames += kl.shape[0] * kl.shape[-1]

    return (sum_kl / max(n_frames, 1)).detach().cpu().numpy()


def plot_kl_bars(
    kl: np.ndarray,
    *,
    title: str,
    out_path: Path,
    fidelity_rank: Optional[int] = None,
    fidelity: float = 0.95,
) -> None:
    """RAVE appendix-style bar plot: latent index vs KL, log y."""
    d = len(kl)
    xs = np.arange(d)
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    ax.set_facecolor("#d9d9d9")
    fig.patch.set_facecolor("white")
    ax.yaxis.grid(True, which="both", color="white", linewidth=1.0, zorder=0)
    ax.xaxis.grid(False)
    ax.set_axisbelow(True)

    ax.bar(xs, np.maximum(kl, 1e-12), width=1.0, color="#e07050", edgecolor="none", zorder=2)
    ax.set_yscale("log")
    ax.set_xlim(-1, d)
    ax.set_xlabel("latent component number")
    ax.set_ylabel("divergence from prior")
    ax.set_title(title)

    if fidelity_rank is not None:
        # Mark components sorted by KL: vertical line isn't in paper; annotate count.
        n_hot = int(np.sum(kl > 0.1))
        ax.text(
            0.99,
            0.97,
            f"f={fidelity:g} → r={fidelity_rank}  |  KL>0.1 → {n_hot} dims",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=9,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.85, edgecolor="none"),
        )

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def default_jobs() -> list[dict]:
    """Foundation AEs used by the PCA CycleGAN (tap_fx_sc) runs."""
    storage = BRAVE_STORAGE
    jobs = [
        {
            "name": "tap_x_shotgun_contact",
            "ckpt": storage
            / "tap_samples/runs/tap_foundation_x_shotgun_contact_70d386ede1/epoch_1500000.ckpt",
            "db_path": storage / "tap_samples/preprocessed_shotgun_contact",
        }
    ]
    for playlist in (
        "rain_sounds",
        "birds_chirping",
        "babbling_brook",
        "fire_crackling",
        "waves_crashing",
        "night_ambience",
    ):
        jobs.append(
            {
                "name": f"{playlist}_y",
                "ckpt": storage
                / f"yt_playlists/{playlist}/runs/{playlist}_foundation_y_70d386ede1/epoch_1500000.ckpt",
                "db_path": storage / f"yt_playlists/{playlist}/preprocessed",
            }
        )
    return jobs


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", type=Path, default=None, help="Single checkpoint (optional)")
    p.add_argument("--db-path", type=Path, default=None, help="LMDB for --ckpt")
    p.add_argument("--name", type=str, default=None, help="Label for single-ckpt mode")
    p.add_argument(
        "--out-dir",
        type=Path,
        default=BRAVE_STORAGE / "latent_kl_divergence",
    )
    p.add_argument("--n-signal", type=int, default=131072)
    p.add_argument("--max-crops", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--fidelity", type=float, default=0.95)
    p.add_argument("--gpu", action="store_true")
    args = p.parse_args()

    use_gpu = bool(args.gpu and torch.cuda.is_available())
    device = torch.device("cuda" if use_gpu else "cpu")
    print(f"device={device}")

    if args.ckpt is not None:
        if args.db_path is None:
            raise SystemExit("--db-path required with --ckpt")
        jobs = [
            {
                "name": args.name or args.ckpt.parent.name,
                "ckpt": args.ckpt,
                "db_path": args.db_path,
            }
        ]
    else:
        jobs = default_jobs()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = []

    for job in jobs:
        name = job["name"]
        ckpt = Path(job["ckpt"])
        db_path = Path(job["db_path"])
        if not ckpt.is_file():
            print(f"SKIP {name}: missing {ckpt}")
            continue
        if not db_path.is_dir():
            print(f"SKIP {name}: missing LMDB {db_path}")
            continue

        print(f"\n=== {name}")
        print(f"  ckpt={ckpt}")
        print(f"  db={db_path}")
        model = load_model(ckpt, use_gpu=use_gpu)
        model.eval()

        fid_rank = None
        pow2 = None
        if hasattr(model, "fidelity") and float(model.fidelity[-1]) > 0.01:
            fid_rank = export_fidelity_rank(model.fidelity, args.fidelity)
            pow2 = power_of_two(fid_rank)
            print(f"  fidelity@{args.fidelity:g}: export_rank={fid_rank} pow2={pow2}")

        kl = mean_kl_per_dim(
            model,
            db_path,
            n_signal=args.n_signal,
            max_crops=args.max_crops,
            batch_size=args.batch_size,
            device=device,
        )
        n_hot = int(np.sum(kl > 0.1))
        n_med = int(np.sum(kl > 0.01))
        print(f"  KL>0.1 → {n_hot} dims;  KL>0.01 → {n_med} dims;  max={kl.max():.3f}")

        np.save(out_dir / f"{name}_kl.npy", kl)
        plot_path = out_dir / f"{name}_kl.png"
        plot_kl_bars(
            kl,
            title=f"{name.replace('_', ' ')}",
            out_path=plot_path,
            fidelity_rank=fid_rank,
            fidelity=args.fidelity,
        )
        print(f"  wrote {plot_path}")

        row = {
            "name": name,
            "ckpt": str(ckpt),
            "db_path": str(db_path),
            "fidelity": args.fidelity,
            "fidelity_export_rank": fid_rank,
            "fidelity_pow2": pow2,
            "n_kl_gt_0.1": n_hot,
            "n_kl_gt_0.01": n_med,
            "kl_max": float(kl.max()),
            "kl_npy": str(out_dir / f"{name}_kl.npy"),
            "plot": str(plot_path),
        }
        summary.append(row)
        del model
        if use_gpu:
            torch.cuda.empty_cache()

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    # Markdown index
    lines = [
        "# Latent KL vs prior (RAVE Fig. 7 style)",
        "",
        f"Per-dimension mean of `μ² + σ² − log(σ²) − 1` over `{args.max_crops}` LMDB crops.",
        f"Fidelity marker uses checkpoint PCA buffer at f={args.fidelity:g}.",
        "",
        "| model | f-rank | pow2 | # KL>0.1 | # KL>0.01 | plot |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for row in summary:
        lines.append(
            f"| `{row['name']}` | {row['fidelity_export_rank']} | {row['fidelity_pow2']} | "
            f"{row['n_kl_gt_0.1']} | {row['n_kl_gt_0.01']} | "
            f"[png]({Path(row['plot']).name}) |"
        )
    (out_dir / "index.md").write_text("\n".join(lines) + "\n")
    print(f"\nDone → {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
