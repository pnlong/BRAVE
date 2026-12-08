#!/usr/bin/env python3
"""Diagnose babbling-brook ringing: phase1 vs phase3 pre-Dec_Y latents.

Compares zero-shot ``Enc_Y(tap)`` vs CycleGAN ``W_xy(Enc_X(tap))`` against
in-domain ``Enc_Y(y)``, with a light gain / low-cut confirmation and optional
channel ablations. Does **not** peak-normalize (dBFS must stay meaningful).

    export PYTHONPATH="${PWD}/RAVE:${PWD}/latent_exploration:${PYTHONPATH}"
    python scripts/diagnose_ringing_latents.py \\
      --output-dir /tmp/ringing_latent_diag/babbling_brook \\
      --gpu
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

_BRAVE = Path(__file__).resolve().parents[1]
_LATENT = _BRAVE / "latent_exploration"
_RAVE = _BRAVE / "RAVE"
_SCRIPTS = _BRAVE / "scripts"
for p in (_LATENT, _RAVE, _SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import demo_assets as da  # noqa: E402
from load_model import load_audio, load_model, save_audio  # noqa: E402
from rave.canonicalizer.cycle_inference import (  # noqa: E402
    _encode_mean,
    load_cyclegan_warps_from_checkpoint,
)
from rave.canonicalizer.losses import (  # noqa: E402
    latent_per_channel_std,
    latent_per_channel_variance,
)
from rave.canonicalizer.silence_gate import (  # noqa: E402
    as_btc,
    frame_rms_dbfs,
    global_rms_dbfs,
    latent_hop,
    sidechain_by_input_loudness,
)
from rave.dsp import BiquadBank  # noqa: E402

_DATA = Path("/data/hai-res/p1long/BRAVE-data")
DEFAULT_TAP_BACKBONE = (
    _DATA / "tap_samples/runs/tap_uncond_run_8e1e614287/epoch_1500000.ckpt"
)
DEFAULT_Y_BACKBONE = (
    _DATA
    / "yt_playlists/babbling_brook/runs/babbling_brook_run_8e1e614287/epoch_1500000.ckpt"
)
DEFAULT_CYCLEGAN = (
    _DATA
    / "yt_playlists/babbling_brook/runs/tap_babbling_brook_wf_cyc_mlp2_48072c314a"
    / "cyclegan_latent.ckpt"
)
DEFAULT_Y_DB = _DATA / "yt_playlists/babbling_brook/preprocessed"
DEFAULT_TAP_DIR = _DATA / "tap_samples/audio_subset"
DEFAULT_TAP_FILTERS = ("sm57-0", "Shotgun-heavy_3", "Contact_Mic_L-moanin")

SILENT_FRAME_DB = -40.0
EPS = 1e-8
TOP_K_DEFAULT = 8
MAX_SEC_DEFAULT = 12.0
N_Y_CROPS = 64
N_SIGNAL = 65536


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tap-backbone", type=Path, default=DEFAULT_TAP_BACKBONE)
    p.add_argument("--y-backbone", type=Path, default=DEFAULT_Y_BACKBONE)
    p.add_argument("--cyclegan", type=Path, default=DEFAULT_CYCLEGAN)
    p.add_argument("--y-db-path", type=Path, default=DEFAULT_Y_DB)
    p.add_argument("--tap-dir", type=Path, default=DEFAULT_TAP_DIR)
    p.add_argument(
        "--tap-filter",
        action="append",
        default=None,
        help="Substring filter for tap stems (repeatable). "
        f"Default: {', '.join(DEFAULT_TAP_FILTERS)}",
    )
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--gpu", action="store_true")
    p.add_argument("--max-sec", type=float, default=MAX_SEC_DEFAULT)
    p.add_argument("--threshold-db", type=float, default=SILENT_FRAME_DB)
    p.add_argument("--sidechain-smooth-frames", type=int, default=8)
    p.add_argument("--top-k", type=int, default=TOP_K_DEFAULT)
    p.add_argument("--n-y-crops", type=int, default=N_Y_CROPS)
    p.add_argument("--skip-ablations", action="store_true")
    p.add_argument("--skip-probes", action="store_true")
    p.add_argument(
        "--peak-norm",
        action="store_true",
        help="Peak-normalize tap (presentation-demo parity; not default)",
    )
    return p.parse_args()


def _json_ready(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _json_ready(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_ready(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    return obj


def discover_taps(tap_dir: Path, filters: Sequence[str]) -> List[Path]:
    keys = [k.lower() for k in filters]
    candidates: List[Path] = []
    for name in ("sm57-0.wav", "sm57-1.wav"):
        p = tap_dir / name
        if p.is_file():
            candidates.append(p)
    for p in sorted(tap_dir.glob("Contact Mic L-*.unnormalized.wav")):
        candidates.append(p)
    for p in sorted(tap_dir.glob("Contact_Mic_L-*.wav")):
        candidates.append(p)
    for p in sorted(tap_dir.glob("Shotgun-*.wav")):
        candidates.append(p)
    for p in sorted(tap_dir.glob("Shotgun-*.unnormalized.wav")):
        candidates.append(p)
    seen: set[str] = set()
    unique: List[Path] = []
    for p in candidates:
        key = str(p.resolve()) if p.exists() else str(p)
        if key in seen:
            continue
        seen.add(key)
        unique.append(p)
    files = [
        p
        for p in unique
        if any(k in p.name.lower() or k in da.clip_stem(p).lower() for k in keys)
    ]
    if not files:
        raise FileNotFoundError(
            f"no taps under {tap_dir} matching filters {list(filters)}"
        )
    return files


@torch.no_grad()
def decode_from_z(backbone, z: torch.Tensor, target_len: int) -> torch.Tensor:
    return backbone.decode(z)[..., :target_len]


@torch.no_grad()
def apply_eq_only(
    x: torch.Tensor,
    eq: BiquadBank,
    eq_gains_db: Sequence[float],
) -> torch.Tensor:
    xb = x.unsqueeze(0)
    gains = torch.tensor([list(eq_gains_db)], device=x.device, dtype=x.dtype)
    return eq(xb, gains_db=gains)[0]


def scale_db(x: torch.Tensor, gain_db: float) -> torch.Tensor:
    if abs(gain_db) < 1e-9:
        return x
    return x * (10.0 ** (gain_db / 20.0))


def spectral_flatness(x: torch.Tensor, n_fft: int = 2048) -> float:
    xb = as_btc(x).mean(dim=1)[0]
    if float(xb.abs().max()) < 1e-12:
        return float("nan")
    mag = torch.fft.rfft(xb, n=n_fft).abs().clamp_min(1e-12)
    log_mean = mag.log().mean().exp()
    arith = mag.mean()
    return float((log_mean / arith).item())


def hf_energy_ratio(x: torch.Tensor, sr: int, cut_hz: float = 2000.0, n_fft: int = 2048) -> float:
    xb = as_btc(x).mean(dim=1)[0]
    if float(xb.abs().max()) < 1e-12:
        return float("nan")
    mag = torch.fft.rfft(xb, n=n_fft).abs()
    freqs = torch.linspace(0, sr / 2, mag.numel(), device=mag.device)
    total = mag.pow(2).sum().clamp_min(1e-12)
    hf = mag[freqs >= cut_hz].pow(2).sum()
    return float((hf / total).item())


@torch.no_grad()
def collect_y_latent_ref(
    backbone_y,
    db_path: Path,
    *,
    device: torch.device,
    n_crops: int,
    n_signal: int = N_SIGNAL,
) -> Dict[str, torch.Tensor]:
    ds = da.build_lmdb_crop_dataset(db_path, n_signal, backbone_y.n_channels)
    rng = np.random.default_rng(0)
    n = min(n_crops, len(ds))
    idxs = rng.choice(len(ds), size=n, replace=False)
    zs: List[torch.Tensor] = []
    for i in idxs:
        crop = torch.from_numpy(np.asarray(ds[int(i)])).float().to(device)
        if crop.dim() == 1:
            crop = crop.unsqueeze(0)
        zs.append(_encode_mean(backbone_y, crop.unsqueeze(0)))
    # Align time by cropping to min T, then concat on batch.
    t_min = min(z.shape[-1] for z in zs)
    z_cat = torch.cat([z[..., :t_min] for z in zs], dim=0)
    mean_c = z_cat.mean(dim=(0, 2))
    std_c = latent_per_channel_std(z_cat)
    var_c = latent_per_channel_variance(z_cat)
    return {
        "z_cat": z_cat,
        "mean": mean_c,
        "std": std_c,
        "var": var_c,
    }


def active_gap_masks(
    x: torch.Tensor,
    hop: int,
    n_lat: int,
    threshold_db: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Boolean masks over latent frames: active / gap from input hop RMS."""
    rms = frame_rms_dbfs(x, hop)[0]
    n = min(int(rms.shape[-1]), n_lat)
    active = rms[:n] >= threshold_db
    gap = ~active
    if n < n_lat:
        pad = torch.zeros(n_lat - n, dtype=torch.bool, device=x.device)
        # Trailing latent frames without audio hop → treat as gap.
        active = torch.cat([active, pad])
        gap = torch.cat([gap, ~pad])
    return active, gap


def select_frames(z: torch.Tensor, mask: torch.Tensor) -> Optional[torch.Tensor]:
    """z: (B, C, T); mask: (T,) → (B, C, n_sel) or None if empty."""
    if not bool(mask.any()):
        return None
    return z[..., mask]


def channel_stats_block(
    z: Optional[torch.Tensor],
    ref_mean: torch.Tensor,
    ref_std: torch.Tensor,
) -> Dict[str, Any]:
    if z is None or z.shape[-1] < 1:
        return {
            "n_frames": 0,
            "mean": None,
            "std": None,
            "abs_mean_delta": None,
            "abs_mean_zscore": None,
            "mean_l2_to_ref": float("nan"),
            "mean_abs_delta": float("nan"),
            "mean_abs_z": float("nan"),
            "mean_std_ratio": float("nan"),
        }
    mean_c = z.mean(dim=(0, 2))
    std_c = latent_per_channel_std(z)
    delta = (mean_c - ref_mean).abs()
    # Enc_Y ref std is often ~0.01; floor so z-score ranking is not dominated by
    # near-collapsed dims. Prefer abs_mean_delta for "which channel shifted".
    zscore = delta / ref_std.clamp_min(0.05)
    # Per-frame L2 to ref mean vector (coarse; warp scale can dwarf Enc_Y).
    diff = z - ref_mean.view(1, -1, 1)
    l2 = diff.pow(2).sum(dim=1).sqrt().mean()
    std_ratio = (std_c / ref_std.clamp_min(EPS)).mean()
    return {
        "n_frames": int(z.shape[-1]),
        "mean": mean_c.detach().cpu().numpy(),
        "std": std_c.detach().cpu().numpy(),
        "abs_mean_delta": delta.detach().cpu().numpy(),
        "abs_mean_zscore": zscore.detach().cpu().numpy(),
        "mean_l2_to_ref": float(l2.item()),
        "mean_abs_delta": float(delta.mean().item()),
        "mean_abs_z": float(mean_c.abs().mean().item()),
        "mean_std_ratio": float(std_ratio.item()),
    }


def rank_outlier_channels(
    stats_active: Dict[str, Any],
    top_k: int,
) -> List[Dict[str, Any]]:
    delta = stats_active.get("abs_mean_delta")
    zs = stats_active.get("abs_mean_zscore")
    if delta is None:
        return []
    order = np.argsort(-delta)[:top_k]
    return [
        {
            "channel": int(i),
            "abs_mean_delta": float(delta[i]),
            "abs_mean_zscore": float(zs[i]) if zs is not None else float("nan"),
        }
        for i in order
    ]


def write_channel_csv(
    path: Path,
    *,
    ref_mean: np.ndarray,
    ref_std: np.ndarray,
    blocks: Dict[str, Dict[str, Any]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    c = len(ref_mean)
    fieldnames = ["channel", "ref_mean", "ref_std"]
    for name in blocks:
        fieldnames += [
            f"{name}_mean",
            f"{name}_std",
            f"{name}_abs_delta",
            f"{name}_abs_zscore",
            f"{name}_std_ratio",
        ]
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for i in range(c):
            row: Dict[str, Any] = {
                "channel": i,
                "ref_mean": float(ref_mean[i]),
                "ref_std": float(ref_std[i]),
            }
            for name, blk in blocks.items():
                mean = blk.get("mean")
                std = blk.get("std")
                delta = blk.get("abs_mean_delta")
                zs = blk.get("abs_mean_zscore")
                if mean is None:
                    row[f"{name}_mean"] = ""
                    row[f"{name}_std"] = ""
                    row[f"{name}_abs_delta"] = ""
                    row[f"{name}_abs_zscore"] = ""
                    row[f"{name}_std_ratio"] = ""
                else:
                    row[f"{name}_mean"] = float(mean[i])
                    row[f"{name}_std"] = float(std[i])
                    row[f"{name}_abs_delta"] = float(delta[i])
                    row[f"{name}_abs_zscore"] = float(zs[i])
                    row[f"{name}_std_ratio"] = float(std[i] / max(float(ref_std[i]), EPS))
            w.writerow(row)


def plot_channel_bars(
    path: Path,
    *,
    title: str,
    ref_std: np.ndarray,
    phase1_active: Dict[str, Any],
    phase3_active: Dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    c = len(ref_std)
    xs = np.arange(c)
    fig, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True)

    def _series(blk: Dict[str, Any], key: str) -> np.ndarray:
        v = blk.get(key)
        if v is None:
            return np.full(c, np.nan)
        return np.asarray(v)

    ax = axes[0]
    ax.plot(xs, _series(phase1_active, "abs_mean_delta"), label="phase1 |Δmean|", lw=1.0)
    ax.plot(xs, _series(phase3_active, "abs_mean_delta"), label="phase3 |Δmean|", lw=1.0)
    ax.set_ylabel("|mean − ref_mean|")
    ax.set_title(title)
    ax.legend(loc="best", fontsize=8)

    ax = axes[1]
    p1s = _series(phase1_active, "std")
    p3s = _series(phase3_active, "std")
    ax.plot(xs, p1s / np.maximum(ref_std, EPS), label="phase1 std/ref", lw=1.0)
    ax.plot(xs, p3s / np.maximum(ref_std, EPS), label="phase3 std/ref", lw=1.0)
    ax.axhline(1.0, color="#888888", ls="--", lw=0.8)
    ax.set_xlabel("latent channel")
    ax.set_ylabel("std / ref_std")
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def region_audio_metrics(
    x: torch.Tensor,
    y: torch.Tensor,
    hop: int,
    threshold_db: float,
    sr: int,
) -> Dict[str, Any]:
    t = min(x.shape[-1], y.shape[-1])
    x = x[..., :t]
    y = y[..., :t]
    xin = frame_rms_dbfs(x, hop)[0]
    n = int(xin.shape[-1])
    active = xin >= threshold_db
    gap = ~active
    chunks_a: List[torch.Tensor] = []
    chunks_g: List[torch.Tensor] = []
    for i in range(n):
        sl = y[..., i * hop : (i + 1) * hop]
        if bool(active[i]):
            chunks_a.append(sl)
        else:
            chunks_g.append(sl)
    ya = torch.cat(chunks_a, dim=-1) if chunks_a else None
    yg = torch.cat(chunks_g, dim=-1) if chunks_g else None
    return {
        "n_active_frames": int(active.sum().item()),
        "n_gap_frames": int(gap.sum().item()),
        "active_rms_dbfs": float(global_rms_dbfs(ya)) if ya is not None else float("nan"),
        "gap_rms_dbfs": float(global_rms_dbfs(yg)) if yg is not None else float("nan"),
        "active_spectral_flatness": spectral_flatness(ya) if ya is not None else float("nan"),
        "gap_spectral_flatness": spectral_flatness(yg) if yg is not None else float("nan"),
        "active_hf_ratio": hf_energy_ratio(ya, sr) if ya is not None else float("nan"),
        "gap_hf_ratio": hf_energy_ratio(yg, sr) if yg is not None else float("nan"),
        "global_rms_dbfs": float(global_rms_dbfs(y)),
    }


@torch.no_grad()
def analyze_condition(
    *,
    name: str,
    x: torch.Tensor,
    backbone_x,
    backbone_y,
    warp_xy,
    ref_mean: torch.Tensor,
    ref_std: torch.Tensor,
    threshold_db: float,
    sidechain_smooth: int,
    sr: int,
    out_dir: Path,
    top_k: int = TOP_K_DEFAULT,
    write_wavs: bool = True,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    x_b = as_btc(x)
    z1 = _encode_mean(backbone_y, x_b)
    z_x = _encode_mean(backbone_x, x_b)
    z3 = warp_xy(z_x)
    # Align time dims (Enc_X / Enc_Y should match hop; truncate to min).
    t_lat = min(z1.shape[-1], z3.shape[-1])
    z1 = z1[..., :t_lat]
    z3 = z3[..., :t_lat]
    hop = latent_hop(x.shape[-1], t_lat)
    active, gap = active_gap_masks(x, hop, t_lat, threshold_db)

    blocks: Dict[str, Dict[str, Any]] = {}
    for phase, z in (("phase1", z1), ("phase3", z3)):
        for region, mask in (("all", torch.ones_like(active)), ("active", active), ("gap", gap)):
            key = f"{phase}_{region}"
            blocks[key] = channel_stats_block(select_frames(z, mask), ref_mean, ref_std)

    y1 = decode_from_z(backbone_y, z1, x.shape[-1])[0]
    y3 = decode_from_z(backbone_y, z3, x.shape[-1])[0]
    y1_sc = sidechain_by_input_loudness(
        y1, x, hop, threshold_db=threshold_db, smooth_frames=sidechain_smooth
    )
    y3_sc = sidechain_by_input_loudness(
        y3, x, hop, threshold_db=threshold_db, smooth_frames=sidechain_smooth
    )

    if write_wavs:
        save_audio(out_dir / "tap.wav", x.cpu(), sr)
        save_audio(out_dir / "phase1.wav", y1.cpu(), sr)
        save_audio(out_dir / "phase3.wav", y3.cpu(), sr)
        save_audio(out_dir / "phase1_sc.wav", y1_sc.cpu(), sr)
        save_audio(out_dir / "phase3_sc.wav", y3_sc.cpu(), sr)

    write_channel_csv(
        out_dir / "channel_stats.csv",
        ref_mean=ref_mean.detach().cpu().numpy(),
        ref_std=ref_std.detach().cpu().numpy(),
        blocks=blocks,
    )
    plot_channel_bars(
        out_dir / "channel_bars.png",
        title=f"{name}: active-region |z-score| and std ratio",
        ref_std=ref_std.detach().cpu().numpy(),
        phase1_active=blocks["phase1_active"],
        phase3_active=blocks["phase3_active"],
    )

    audio_metrics = {
        "phase1": region_audio_metrics(x, y1, hop, threshold_db, sr),
        "phase3": region_audio_metrics(x, y3, hop, threshold_db, sr),
        "phase1_sc": region_audio_metrics(x, y1_sc, hop, threshold_db, sr),
        "phase3_sc": region_audio_metrics(x, y3_sc, hop, threshold_db, sr),
    }

    scalar = {
        k: {
            "n_frames": v["n_frames"],
            "mean_l2_to_ref": v["mean_l2_to_ref"],
            "mean_abs_delta": v["mean_abs_delta"],
            "mean_abs_z": v["mean_abs_z"],
            "mean_std_ratio": v["mean_std_ratio"],
        }
        for k, v in blocks.items()
    }
    outliers_p1 = rank_outlier_channels(blocks["phase1_active"], top_k)
    outliers_p3 = rank_outlier_channels(blocks["phase3_active"], top_k)

    return {
        "name": name,
        "hop": hop,
        "input_rms_dbfs": float(global_rms_dbfs(x)),
        "n_active_frames": int(active.sum().item()),
        "n_gap_frames": int(gap.sum().item()),
        "latent_scalars": scalar,
        "outliers_phase1_active": outliers_p1,
        "outliers_phase3_active": outliers_p3,
        "audio_metrics": audio_metrics,
        "z1": z1,
        "z3": z3,
        "active_mask": active,
        "y1": y1,
        "y3": y3,
    }


@torch.no_grad()
def run_ablations(
    *,
    z3: torch.Tensor,
    z1: torch.Tensor,
    channels: Sequence[int],
    ref_mean: torch.Tensor,
    backbone_y,
    x: torch.Tensor,
    hop: int,
    threshold_db: float,
    sidechain_smooth: int,
    sr: int,
    out_dir: Path,
) -> List[Dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []
    target_len = x.shape[-1]
    for ch in channels:
        variants = {
            "zero": z3.clone(),
            "replace_ref_mean": z3.clone(),
            "lerp_to_phase1": z3.clone(),
        }
        variants["zero"][:, ch, :] = 0.0
        variants["replace_ref_mean"][:, ch, :] = ref_mean[ch]
        t = min(z1.shape[-1], z3.shape[-1])
        variants["lerp_to_phase1"][:, ch, :t] = 0.5 * (z3[:, ch, :t] + z1[:, ch, :t])

        for vname, zv in variants.items():
            y = decode_from_z(backbone_y, zv, target_len)[0]
            y_sc = sidechain_by_input_loudness(
                y, x, hop, threshold_db=threshold_db, smooth_frames=sidechain_smooth
            )
            stem = f"ch{ch:03d}_{vname}"
            save_audio(out_dir / f"{stem}.wav", y.cpu(), sr)
            save_audio(out_dir / f"{stem}_sc.wav", y_sc.cpu(), sr)
            m = region_audio_metrics(x, y, hop, threshold_db, sr)
            rows.append({"channel": int(ch), "variant": vname, **m})
    return rows


def _fmt(v: Any, nd: int = 3) -> str:
    if v is None:
        return "?"
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return str(v)
    if math.isnan(fv):
        return "nan"
    return f"{fv:.{nd}f}"


def write_findings(path: Path, summary: Dict[str, Any]) -> None:
    rooms = summary.get("rooms", [])
    lines: List[str] = [
        "# Babbling-brook ringing latent diagnosis",
        "",
        "Generated by `scripts/diagnose_ringing_latents.py`.",
        "",
        "## Setup",
        "",
        f"- Tap backbone: `{summary.get('tap_backbone')}`",
        f"- Y backbone: `{summary.get('y_backbone')}`",
        f"- CycleGAN: `{summary.get('cyclegan')}`",
        f"- Peak-norm: `{summary.get('peak_norm')}`",
        "",
        "## Metric caveats",
        "",
        "- `mean_l2_to_ref` is Euclidean distance to the **in-domain Enc_Y mean** "
        "(not PCA / manifold membership). Separate CycleGAN warps often live at a "
        "**different scale** than Enc_Y, so phase3 can sound better while L2-to-mean "
        "is *larger* than phase1.",
        "- Channel ranking uses `|Δmean|` (raw). Floored z-scores are also logged.",
        "- Listen to `phase1.wav` / `phase3.wav` (+ `_sc`) for ringing; latents alone "
        "do not prove causality.",
        "",
        "## Diagnostic answers (auto)",
        "",
    ]

    lines.append("### 1. Where do codes sit relative to Enc_Y(y)?")
    lines.append("")
    lines.append(
        "| room | p1 L2 | p3 L2 | p1 \\|Δmean\\| | p3 \\|Δmean\\| | p1 \\|z\\| | p3 \\|z\\| |"
    )
    lines.append("|------|-------|-------|-------------|-------------|--------|--------|")
    for r in rooms:
        base = r.get("conditions", {}).get("baseline", {})
        sc = base.get("latent_scalars", {})
        p1 = sc.get("phase1_active", {})
        p3 = sc.get("phase3_active", {})
        lines.append(
            "| {stem} | {a} | {b} | {c} | {d} | {e} | {f} |".format(
                stem=r["stem"],
                a=_fmt(p1.get("mean_l2_to_ref")),
                b=_fmt(p3.get("mean_l2_to_ref")),
                c=_fmt(p1.get("mean_abs_delta")),
                d=_fmt(p3.get("mean_abs_delta")),
                e=_fmt(p1.get("mean_abs_z")),
                f=_fmt(p3.get("mean_abs_z")),
            )
        )
    lines.append("")
    lines.append(
        "If phase3 `|z|` / L2 ≫ phase1, the warp rescales / biases the latent "
        "before Dec_Y (cross-space geometry). That is expected for Approach 2; "
        "audible ringing still tracks **decode of those codes**, not L2 alone."
    )
    lines.append("")

    lines.append("### 2. Per-channel mean/std striking?")
    lines.append("")
    lines.append(
        "See `channel_bars.png` / `channel_stats.csv`. "
        "Top active-region `|Δmean|` channels (baseline):"
    )
    lines.append("")
    for r in rooms:
        base = r.get("conditions", {}).get("baseline", {})
        top3 = base.get("outliers_phase3_active", [])[:5]
        top1 = base.get("outliers_phase1_active", [])[:5]
        s3 = ", ".join(
            f"ch{o['channel']}(Δ={o.get('abs_mean_delta', o.get('abs_mean_zscore')):.2f})"
            for o in top3
        ) or "(none)"
        s1 = ", ".join(
            f"ch{o['channel']}(Δ={o.get('abs_mean_delta', o.get('abs_mean_zscore')):.2f})"
            for o in top1
        ) or "(none)"
        lines.append(f"- **{r['stem']}** phase3: {s3}")
        lines.append(f"  - phase1: {s1}")
    lines.append("")

    lines.append("### 3. Rooms differ at same nominal gain?")
    lines.append("")
    lines.append(
        "| room | input dBFS | p3 active L2 | p3 active \\|Δmean\\| |"
    )
    lines.append("|------|------------|--------------|---------------------|")
    for r in rooms:
        base = r.get("conditions", {}).get("baseline", {})
        p3 = base.get("latent_scalars", {}).get("phase3_active", {})
        lines.append(
            f"| {r['stem']} | {_fmt(base.get('input_rms_dbfs'), 1)} | "
            f"{_fmt(p3.get('mean_l2_to_ref'))} | {_fmt(p3.get('mean_abs_delta'))} |"
        )
    lines.append("")
    lines.append(
        "Contact mic is much quieter than sm57/shotgun here — a concrete "
        "sweet-spot / gain-sensitivity clue across rooms."
    )
    lines.append("")

    lines.append("### 4. Wrong gain / low-cut confirmation")
    lines.append("")
    lines.append(
        "| room | cond | p3 L2 | p3 \\|Δmean\\| | p1 L2 | p3 act rms | p3 gap rms |"
    )
    lines.append("|------|------|-------|-------------|-------|------------|------------|")
    for r in rooms:
        for cname in ("baseline", "gain_m12", "lowcut_m6"):
            c = r.get("conditions", {}).get(cname)
            if not c:
                continue
            p3 = c.get("latent_scalars", {}).get("phase3_active", {})
            p1 = c.get("latent_scalars", {}).get("phase1_active", {})
            am = c.get("audio_metrics", {}).get("phase3", {})
            lines.append(
                f"| {r['stem']} | {cname} | {_fmt(p3.get('mean_l2_to_ref'))} | "
                f"{_fmt(p3.get('mean_abs_delta'))} | {_fmt(p1.get('mean_l2_to_ref'))} | "
                f"{_fmt(am.get('active_rms_dbfs'), 1)} | {_fmt(am.get('gap_rms_dbfs'), 1)} |"
            )
    lines.append("")
    lines.append(
        "Small L2 shifts under −12 dB / low-cut mean the **latent mean** is "
        "sticky; ringing changes may be more about decode / spectrum than a "
        "large move of the channel means. Prefer listening to the condition WAVs."
    )
    lines.append("")

    lines.append("### 5. Few channels causal?")
    lines.append("")
    lines.append(
        "See per-room `ablations/` WAVs (`chXXX_zero`, `replace_ref_mean`, "
        "`lerp_to_phase1`, with `_sc`). Shared top channels across rooms "
        "(often ch47/72/52/96/…) are the first listen candidates. "
        "If zeroing them does not kill ringing, the effect is diffuse."
    )
    lines.append("")
    lines.append("## Artifacts")
    lines.append("")
    lines.append(f"Output root: `{summary.get('output_dir')}`")
    lines.append("")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    args = parse_args()
    filters = args.tap_filter if args.tap_filter else list(DEFAULT_TAP_FILTERS)
    taps = discover_taps(args.tap_dir, filters)
    out_root = args.output_dir
    out_root.mkdir(parents=True, exist_ok=True)

    print(f"loading Y backbone {args.y_backbone}")
    backbone_y = load_model(args.y_backbone, use_gpu=args.gpu)
    print(f"loading X backbone {args.tap_backbone}")
    backbone_x = load_model(args.tap_backbone, use_gpu=args.gpu)
    device = next(backbone_x.parameters()).device
    print(f"device={device}")
    print(f"loading CycleGAN {args.cyclegan}")
    warp_xy, _warp_yx, manifest = load_cyclegan_warps_from_checkpoint(
        str(args.cyclegan), backbone_x=backbone_x, backbone_y=backbone_y
    )
    warp_xy.eval()
    mode = manifest.canonicalizer_type
    if mode != "latent":
        raise SystemExit(f"expected latent CycleGAN, got {mode}")

    print(f"collecting in-domain Y latent ref from {args.y_db_path}")
    ref = collect_y_latent_ref(
        backbone_y,
        args.y_db_path,
        device=device,
        n_crops=args.n_y_crops,
    )
    ref_mean = ref["mean"]
    ref_std = ref["std"]
    np.savez(
        out_root / "y_latent_ref.npz",
        mean=ref_mean.detach().cpu().numpy(),
        std=ref_std.detach().cpu().numpy(),
        var=ref["var"].detach().cpu().numpy(),
    )

    eq = BiquadBank(sample_rate=float(backbone_y.sr)).to(device)
    eq.eval()
    # Low-cut: -6 dB on lowest two bands (~80 Hz, ~191 Hz), rest flat.
    lowcut_gains = [-6.0, -6.0] + [0.0] * (eq.n_bands - 2)

    summary: Dict[str, Any] = {
        "tap_backbone": str(args.tap_backbone),
        "y_backbone": str(args.y_backbone),
        "cyclegan": str(args.cyclegan),
        "y_db_path": str(args.y_db_path),
        "peak_norm": bool(args.peak_norm),
        "threshold_db": args.threshold_db,
        "n_y_crops": args.n_y_crops,
        "output_dir": str(out_root),
        "canonicalizer_type": mode,
        "rooms": [],
    }

    for tap_path in taps:
        stem = da.clip_stem(tap_path)
        print(f"\n=== room {stem} ({tap_path.name}) ===")
        room_dir = out_root / stem
        room_dir.mkdir(parents=True, exist_ok=True)
        x = load_audio(tap_path, backbone_y, device=device)
        if x.dim() == 1:
            x = x.unsqueeze(0)
        x = da.truncate(x, int(backbone_y.sr), args.max_sec)
        if args.peak_norm:
            x = da.peak_normalize(x)

        room_summary: Dict[str, Any] = {
            "stem": stem,
            "path": str(tap_path),
            "conditions": {},
            "ablations": [],
        }

        # --- Stage A + B conditions ---
        conditions: List[Tuple[str, torch.Tensor]] = [("baseline", x)]
        if not args.skip_probes:
            conditions.append(("gain_m12", scale_db(x, -12.0)))
            conditions.append(("lowcut_m6", apply_eq_only(x, eq, lowcut_gains)))

        baseline_pack: Optional[Dict[str, Any]] = None
        for cname, xc in conditions:
            print(f"  condition {cname} …")
            cdir = room_dir / cname
            pack = analyze_condition(
                name=f"{stem}/{cname}",
                x=xc,
                backbone_x=backbone_x,
                backbone_y=backbone_y,
                warp_xy=warp_xy,
                ref_mean=ref_mean,
                ref_std=ref_std,
                threshold_db=args.threshold_db,
                sidechain_smooth=args.sidechain_smooth_frames,
                sr=backbone_y.sr,
                out_dir=cdir,
                top_k=args.top_k,
            )
            # Drop heavy tensors from JSON
            slim = {
                k: v
                for k, v in pack.items()
                if k not in ("z1", "z3", "active_mask", "y1", "y3")
            }
            room_summary["conditions"][cname] = slim
            if cname == "baseline":
                baseline_pack = pack

        # --- Stage C ablations ---
        if (
            not args.skip_ablations
            and baseline_pack is not None
            and baseline_pack["outliers_phase3_active"]
        ):
            chans = [o["channel"] for o in baseline_pack["outliers_phase3_active"][: args.top_k]]
            # Only ablate if there is structure: top |z-score| well above 1.
            top_delta = float(
                baseline_pack["outliers_phase3_active"][0].get(
                    "abs_mean_delta",
                    baseline_pack["outliers_phase3_active"][0].get(
                        "abs_mean_zscore", 0.0
                    ),
                )
            )
            # Ablate if any channel mean shifted by >= 0.5 (warp-scale typical).
            if top_delta >= 0.5:
                print(f"  ablations on channels {chans} …")
                abl = run_ablations(
                    z3=baseline_pack["z3"],
                    z1=baseline_pack["z1"],
                    channels=chans,
                    ref_mean=ref_mean,
                    backbone_y=backbone_y,
                    x=x,
                    hop=baseline_pack["hop"],
                    threshold_db=args.threshold_db,
                    sidechain_smooth=args.sidechain_smooth_frames,
                    sr=backbone_y.sr,
                    out_dir=room_dir / "ablations",
                )
                room_summary["ablations"] = abl
            else:
                print(
                    f"  skip ablations: top |Δmean|={top_delta:.2f} < 0.5 "
                    "(weak channel structure)"
                )
                room_summary["ablations_skipped"] = "weak_delta"

        summary["rooms"].append(room_summary)

    (out_root / "summary.json").write_text(
        json.dumps(_json_ready(summary), indent=2) + "\n"
    )
    write_findings(out_root / "findings.md", summary)
    print(f"\nWrote {out_root / 'summary.json'} and findings.md")


if __name__ == "__main__":
    main()
