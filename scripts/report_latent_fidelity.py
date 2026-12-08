#!/usr/bin/env python3
"""Report RAVE fidelity / PCA ranks from variational checkpoints.

Reads ``fidelity``, ``latent_mean``, and ``latent_pca`` buffers stored during
training (validation PCA on posterior means). Prints ranks at common fidelity
targets and the power-of-two warp width RAVE export would use.

Examples::

  python scripts/report_latent_fidelity.py path/to/epoch_1500000.ckpt

  python scripts/report_latent_fidelity.py \\
    --foundation-batch \\
    --playlists rain_sounds babbling_brook waves_crashing
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch

_RAVE_ROOT = Path(__file__).resolve().parents[1] / "RAVE"
if str(_RAVE_ROOT) not in sys.path:
    sys.path.insert(0, str(_RAVE_ROOT))


def _load_fidelity(ckpt_path: Path) -> Tuple[np.ndarray, bool]:
    try:
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(ckpt_path, map_location="cpu")
    state = payload.get("state_dict", payload)
    fidelity = None
    for key, value in state.items():
        if key == "fidelity" or key.endswith(".fidelity") or key.endswith("fidelity"):
            if key == "fidelity" or key.endswith(".fidelity"):
                fidelity = value
                break
            if fidelity is None and "fidelity" in key:
                fidelity = value
    if fidelity is None:
        raise KeyError(f"no fidelity buffer in {ckpt_path}")
    arr = fidelity.detach().cpu().numpy().astype(np.float64)
    has_pca = float(arr[-1]) > 0.01
    return arr, has_pca


def export_rank(fidelity: np.ndarray, f: float) -> int:
    """Same as ``VariationalScriptedRAVE``: ``argmax(fidelity > f)``."""
    return max(int(np.argmax(fidelity > f)), 1)


def display_rank(fidelity: np.ndarray, f: float) -> int:
    """``pca_display_dims`` convention (export rank + 1)."""
    return max(export_rank(fidelity, f) + 1, 1)


def power_of_two(n: int) -> int:
    return int(2 ** math.ceil(math.log2(max(n, 1))))


def recommended_k(fidelity: np.ndarray, f: float = 0.95) -> int:
    return power_of_two(export_rank(fidelity, f))


def resolve_ckpt(path: Path) -> Path:
    if path.is_file():
        return path
    for name in ("epoch_1500000.ckpt", "best.ckpt", "last.ckpt"):
        cand = path / name
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"no checkpoint under {path}")


def report_one(label: str, ckpt: Path) -> Optional[dict]:
    try:
        fidelity, has_pca = _load_fidelity(ckpt)
    except Exception as exc:  # noqa: BLE001
        print(f"{label}: ERROR {exc}")
        return None
    if not has_pca:
        print(f"{label}: no fitted PCA (fidelity[-1]={fidelity[-1]:.4g})")
        return None

    targets = (0.8, 0.9, 0.95, 0.99)
    rows = []
    for f in targets:
        er = export_rank(fidelity, f)
        dr = display_rank(fidelity, f)
        rows.append((f, er, dr, power_of_two(er)))

    k95 = recommended_k(fidelity, 0.95)
    fid_at = {
        n: float(fidelity[n - 1]) if n <= len(fidelity) else float("nan")
        for n in (4, 8, 16)
    }
    print(f"=== {label}")
    print(f"  ckpt: {ckpt}")
    print(f"  fidelity[-1]={fidelity[-1]:.6f}  dim={len(fidelity)}")
    print(f"  {'f':>6}  {'export':>7}  {'display':>7}  {'pow2':>5}")
    for f, er, dr, p2 in rows:
        print(f"  {f:6.2f}  {er:7d}  {dr:7d}  {p2:5d}")
    print(
        f"  cumvar @4={fid_at[4]:.4f}  @8={fid_at[8]:.4f}  @16={fid_at[16]:.4f}"
    )
    print(f"  recommended_k(f=0.95, pow2 export) = {k95}")
    return {
        "label": label,
        "ckpt": str(ckpt),
        "k95": k95,
        "export_95": export_rank(fidelity, 0.95),
        "fid_at_8": fid_at[8],
    }


def foundation_paths(
    storage: Path,
    playlists: Sequence[str],
    *,
    x_run: str = "tap_foundation_x_shotgun_contact_70d386ede1",
    y_suffix: str = "foundation_y_70d386ede1",
) -> List[Tuple[str, Path]]:
    out: List[Tuple[str, Path]] = []
    x_ckpt = storage / "tap_samples" / "runs" / x_run / "epoch_1500000.ckpt"
    out.append((f"X:{x_run}", x_ckpt))
    for playlist in playlists:
        y_ckpt = (
            storage
            / "yt_playlists"
            / playlist
            / "runs"
            / f"{playlist}_{y_suffix}"
            / "epoch_1500000.ckpt"
        )
        out.append((f"Y:{playlist}", y_ckpt))
    joint = (
        storage
        / "joint_tap_rain_sounds"
        / "runs"
        / "joint_tap_rain_sounds_uncond_42be05bb98"
        / "epoch_1500000.ckpt"
    )
    if joint.is_file():
        out.append(("joint:tap+rain", joint))
    return out


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "checkpoints",
        nargs="*",
        type=Path,
        help="Checkpoint files or run directories",
    )
    parser.add_argument(
        "--foundation-batch",
        action="store_true",
        help="Scan foundation X + playlist Y (+ joint rain if present)",
    )
    parser.add_argument(
        "--storage",
        type=Path,
        default=None,
        help="BRAVE_STORAGE root (default: env or ../BRAVE-data)",
    )
    parser.add_argument(
        "--playlists",
        nargs="+",
        default=[
            "rain_sounds",
            "babbling_brook",
            "waves_crashing",
            "birds_chirping",
            "fire_crackling",
            "night_ambience",
        ],
        help="Playlist names under yt_playlists/ for --foundation-batch",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    storage = args.storage
    if storage is None:
        import os

        env = os.environ.get("BRAVE_STORAGE")
        sibling = Path(__file__).resolve().parents[1].parent / "BRAVE-data"
        if env:
            storage = Path(env)
        elif sibling.is_dir():
            storage = sibling
        else:
            storage = Path("/data/hai-res/p1long/BRAVE-data")

    jobs: List[Tuple[str, Path]] = []
    for path in args.checkpoints:
        try:
            ckpt = resolve_ckpt(path)
        except FileNotFoundError as exc:
            print(f"{path}: ERROR {exc}")
            continue
        jobs.append((path.name, ckpt))
    if args.foundation_batch:
        jobs.extend(foundation_paths(storage, args.playlists))
    if not jobs:
        parser.error("pass checkpoints and/or --foundation-batch")

    results = []
    for label, ckpt in jobs:
        if not ckpt.is_file():
            print(f"{label}: SKIP missing {ckpt}")
            continue
        row = report_one(label, ckpt)
        if row is not None:
            results.append(row)

    if len(results) >= 2:
        ks = [r["k95"] for r in results]
        print("")
        print(
            f"shared warp width suggestion: max(k95) = {max(ks)}  "
            f"(per-run k95={ks})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
