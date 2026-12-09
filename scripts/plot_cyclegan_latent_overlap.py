#!/usr/bin/env python3
"""Batch PCA/t-SNE: Enc_Y(y) vs W_xy(Enc_X(tap)) for joint + separate CycleGANs.

Also writes summary.csv with Enc_X / W_xy / Enc_Y diversity scalars and
Y-space overlap metrics. Enc_X is metrics-only (not plotted).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

_BRAVE = Path(__file__).resolve().parents[1]
_LATENT = _BRAVE / "latent_exploration"
_RAVE = _BRAVE / "RAVE"
_SCRIPTS = _BRAVE / "scripts"
for p in (_LATENT, _RAVE, _SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from load_model import load_model  # noqa: E402
from rave.canonicalizer.cycle_inference import (  # noqa: E402
    load_cyclegan_warps_from_checkpoint,
)
from rave.canonicalizer.viz import plot_latent_domain_scatter, save_figure  # noqa: E402

import demo_assets as da  # noqa: E402

BRAVE_STORAGE = Path(
    os.environ.get(
        "BRAVE_STORAGE", f"/data/hai-res/{os.environ.get('USER', 'p1long')}/BRAVE-data"
    )
)

JOINT_HASH_PREF = "9f0eb34b0a"
SEPARATE_HASH_PREF = ("ee873ef0df", "53579718a4")

CSV_FIELDS = [
    "domain",
    "geometry",
    "cycle_ckpt",
    "backbone_x_ckpt",
    "backbone_y_ckpt",
    "db_path_x",
    "db_path_y",
    "n_enc_x",
    "n_wxy",
    "n_ency",
    "mean_var_enc_x",
    "mean_var_wxy",
    "mean_var_ency",
    "rms_radius_enc_x",
    "rms_radius_wxy",
    "rms_radius_ency",
    "var_ratio_wxy_ency",
    "mean_nn_wxy_to_ency",
    "pca2_centroid_dist",
    "pca2_frechet",
]


@dataclass
class RunSpec:
    domain: str
    geometry: str  # "joint" | "separate"
    cycle_ckpt: Path
    backbone_x_ckpt: Path
    backbone_y_ckpt: Path
    db_path_x: Path
    db_path_y: Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--storage", type=Path, default=BRAVE_STORAGE)
    p.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Default: <storage>/latent_overlap_viz",
    )
    p.add_argument(
        "--domains",
        nargs="+",
        default=None,
        help="Optional filter; default = matched joint+separate domains",
    )
    p.add_argument(
        "--geometries",
        default="joint,separate",
        help="Comma list: joint,separate",
    )
    p.add_argument(
        "--methods",
        default="pca,tsne",
        help="Comma list: pca,tsne",
    )
    p.add_argument("--n-crops", type=int, default=64)
    p.add_argument("--max-points", type=int, default=1024)
    p.add_argument("--n-signal", type=int, default=65536)
    p.add_argument("--gpu", action="store_true")
    p.add_argument(
        "--joint-hash",
        default=JOINT_HASH_PREF,
        help="Preferred joint_tap_<domain>_cyc_<hash>",
    )
    p.add_argument(
        "--separate-hashes",
        default=",".join(SEPARATE_HASH_PREF),
        help="Preferred tap_fx_sc hashes, comma-separated order",
    )
    return p.parse_args()


def _read_manifest(cycle_ckpt: Path) -> dict:
    side = cycle_ckpt.with_name("cyclegan_latent.manifest.json")
    if side.is_file():
        return json.loads(side.read_text())
    # fallback: embedded in ckpt
    payload = torch.load(str(cycle_ckpt), map_location="cpu")
    if isinstance(payload, dict) and "manifest" in payload:
        return payload["manifest"]
    raise FileNotFoundError(f"no manifest for {cycle_ckpt}")


def _spec_from_ckpt(domain: str, geometry: str, cycle_ckpt: Path) -> RunSpec:
    man = _read_manifest(cycle_ckpt)
    return RunSpec(
        domain=domain,
        geometry=geometry,
        cycle_ckpt=cycle_ckpt,
        backbone_x_ckpt=Path(man["backbone_x_ckpt"]),
        backbone_y_ckpt=Path(man["backbone_y_ckpt"]),
        db_path_x=Path(man["db_path_x"]),
        db_path_y=Path(man["db_path_y"]),
    )


def discover_joint_domains(storage: Path) -> Dict[str, List[Tuple[str, Path]]]:
    out: Dict[str, List[Tuple[str, Path]]] = {}
    for root in sorted(storage.glob("joint_tap_*")):
        if not root.is_dir():
            continue
        for run in sorted((root / "runs").glob("joint_tap_*_cyc_*")):
            if "cond" in run.name:
                continue
            ckpt = run / "cyclegan_latent.ckpt"
            if not ckpt.is_file():
                continue
            m = re.match(r"joint_tap_(.+)_cyc_(.+)", run.name)
            if not m:
                continue
            out.setdefault(m.group(1), []).append((m.group(2), ckpt))
    return out


def discover_separate_domains(storage: Path) -> Dict[str, List[Tuple[str, Path]]]:
    out: Dict[str, List[Tuple[str, Path]]] = {}
    playlists = storage / "yt_playlists"
    if not playlists.is_dir():
        return out
    for domain_dir in sorted(playlists.iterdir()):
        runs = domain_dir / "runs"
        if not runs.is_dir():
            continue
        for run in sorted(runs.glob("tap_fx_sc_*_wf_cyc_mlp2_*")):
            if "pca" in run.name:
                continue
            ckpt = run / "cyclegan_latent.ckpt"
            if not ckpt.is_file():
                continue
            m = re.match(r"tap_fx_sc_(.+)_wf_cyc_mlp2_(.+)", run.name)
            if not m:
                continue
            out.setdefault(m.group(1), []).append((m.group(2), ckpt))
    return out


def pick_ckpt(
    candidates: Sequence[Tuple[str, Path]],
    preferred_hashes: Sequence[str],
) -> Path:
    by_hash = {h: p for h, p in candidates}
    for h in preferred_hashes:
        if h in by_hash:
            return by_hash[h]
    # fall back to first sorted by hash
    return sorted(candidates, key=lambda t: t[0])[0][1]


def discover_runs(
    storage: Path,
    *,
    domains: Optional[Sequence[str]],
    geometries: Sequence[str],
    joint_hash: str,
    separate_hashes: Sequence[str],
) -> List[RunSpec]:
    joint = discover_joint_domains(storage)
    separate = discover_separate_domains(storage)
    matched = sorted(set(joint) & set(separate))
    if domains:
        wanted = list(domains)
        missing = [d for d in wanted if d not in matched]
        if missing:
            # allow domain that exists for requested geometries only
            for d in list(missing):
                ok = False
                if "joint" in geometries and d in joint:
                    ok = True
                if "separate" in geometries and d in separate:
                    ok = True
                if ok:
                    missing.remove(d)
            if missing:
                print(f"warning: unknown domains (skipped): {missing}")
        domain_list = [d for d in wanted if d in joint or d in separate]
    else:
        domain_list = matched
        print(f"auto-discovered matched domains ({len(domain_list)}): {domain_list}")

    specs: List[RunSpec] = []
    for domain in domain_list:
        if "joint" in geometries and domain in joint:
            ckpt = pick_ckpt(joint[domain], [joint_hash])
            specs.append(_spec_from_ckpt(domain, "joint", ckpt))
        if "separate" in geometries and domain in separate:
            ckpt = pick_ckpt(separate[domain], list(separate_hashes))
            specs.append(_spec_from_ckpt(domain, "separate", ckpt))
    return specs


def mean_channel_var(pts: np.ndarray) -> float:
    if pts.size == 0:
        return float("nan")
    return float(np.mean(np.var(pts, axis=0)))


def rms_radius(pts: np.ndarray) -> float:
    if pts.size == 0:
        return float("nan")
    c = pts.mean(axis=0, keepdims=True)
    return float(np.sqrt(np.mean(np.sum((pts - c) ** 2, axis=1))))


def mean_nn_distance(query: np.ndarray, ref: np.ndarray, *, k: int = 1) -> float:
    if query.size == 0 or ref.size == 0:
        return float("nan")
    nn = NearestNeighbors(n_neighbors=min(k, len(ref)), algorithm="auto")
    nn.fit(ref)
    dists, _ = nn.kneighbors(query)
    return float(np.mean(dists))


def pca2_overlap_metrics(
    in_domain: np.ndarray, ood: np.ndarray
) -> Tuple[float, float]:
    """Centroid L2 and 2D Fréchet distance after joint PCA."""
    if in_domain.size == 0 or ood.size == 0:
        return float("nan"), float("nan")
    n_in = len(in_domain)
    xy = PCA(n_components=2).fit_transform(np.concatenate([in_domain, ood], axis=0))
    a, b = xy[:n_in], xy[n_in:]
    mu_a, mu_b = a.mean(axis=0), b.mean(axis=0)
    centroid = float(np.linalg.norm(mu_a - mu_b))
    # diagonal cov Fréchet in 2D (stable / no scipy)
    var_a = np.var(a, axis=0) + 1e-8
    var_b = np.var(b, axis=0) + 1e-8
    frechet = float(
        np.sum((mu_a - mu_b) ** 2) + np.sum(var_a + var_b - 2.0 * np.sqrt(var_a * var_b))
    )
    return centroid, frechet


def compute_row(
    spec: RunSpec,
    enc_x: np.ndarray,
    wxy: np.ndarray,
    enc_y: np.ndarray,
) -> dict:
    var_x = mean_channel_var(enc_x)
    var_w = mean_channel_var(wxy)
    var_y = mean_channel_var(enc_y)
    centroid, frechet = pca2_overlap_metrics(enc_y, wxy)
    return {
        "domain": spec.domain,
        "geometry": spec.geometry,
        "cycle_ckpt": str(spec.cycle_ckpt),
        "backbone_x_ckpt": str(spec.backbone_x_ckpt),
        "backbone_y_ckpt": str(spec.backbone_y_ckpt),
        "db_path_x": str(spec.db_path_x),
        "db_path_y": str(spec.db_path_y),
        "n_enc_x": int(enc_x.shape[0]),
        "n_wxy": int(wxy.shape[0]),
        "n_ency": int(enc_y.shape[0]),
        "mean_var_enc_x": var_x,
        "mean_var_wxy": var_w,
        "mean_var_ency": var_y,
        "rms_radius_enc_x": rms_radius(enc_x),
        "rms_radius_wxy": rms_radius(wxy),
        "rms_radius_ency": rms_radius(enc_y),
        "var_ratio_wxy_ency": (
            float(var_w / var_y) if var_y and np.isfinite(var_y) else float("nan")
        ),
        "mean_nn_wxy_to_ency": mean_nn_distance(wxy, enc_y),
        "pca2_centroid_dist": centroid,
        "pca2_frechet": frechet,
    }


def write_plots(
    enc_y: np.ndarray,
    wxy: np.ndarray,
    *,
    out_dir: Path,
    title: str,
    methods: Sequence[str],
    max_points: int,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for method in methods:
        fig = plot_latent_domain_scatter(
            enc_y,
            wxy,
            method=method,  # type: ignore[arg-type]
            title=title,
            max_points_per_domain=max_points,
            label_a="Enc_Y(y)",
            label_b="W_xy(Enc_X(x))",
        )
        save_figure(fig, out_dir / f"{method}_y_vs_wxy.png")
        import matplotlib.pyplot as plt

        plt.close(fig)


def run_one(
    spec: RunSpec,
    *,
    out_root: Path,
    methods: Sequence[str],
    n_crops: int,
    max_points: int,
    n_signal: int,
    use_gpu: bool,
) -> dict:
    device = torch.device("cuda" if use_gpu else "cpu")
    print(f"\n===== {spec.domain} / {spec.geometry} =====")
    print(f"  cycle: {spec.cycle_ckpt}")
    print(f"  Enc_X: {spec.backbone_x_ckpt}")
    print(f"  Enc_Y: {spec.backbone_y_ckpt}")
    print(f"  db_x:  {spec.db_path_x}")
    print(f"  db_y:  {spec.db_path_y}")

    for path, label in (
        (spec.cycle_ckpt, "cycle_ckpt"),
        (spec.backbone_x_ckpt, "backbone_x"),
        (spec.backbone_y_ckpt, "backbone_y"),
        (spec.db_path_x, "db_x"),
        (spec.db_path_y, "db_y"),
    ):
        if not path.exists():
            raise FileNotFoundError(f"missing {label}: {path}")

    backbone_x = load_model(str(spec.backbone_x_ckpt), use_gpu=use_gpu)
    # joint: shared AE — load once if paths match
    if spec.backbone_x_ckpt.resolve() == spec.backbone_y_ckpt.resolve():
        backbone_y = backbone_x
    else:
        backbone_y = load_model(str(spec.backbone_y_ckpt), use_gpu=use_gpu)

    warp_xy, _warp_yx, _man = load_cyclegan_warps_from_checkpoint(
        str(spec.cycle_ckpt),
        backbone_x=backbone_x,
        backbone_y=backbone_y,
    )
    warp_xy = warp_xy.to(device).eval()

    print(f"  sampling Enc_Y from {spec.db_path_y}…")
    enc_y = da.collect_in_domain_points(
        backbone_y,
        spec.db_path_y,
        n_signal=n_signal,
        n_crops=n_crops,
        max_points=max_points,
        device=device,
    )
    print(f"  sampling Enc_X + W_xy from {spec.db_path_x}…")
    enc_x, wxy = da.collect_warped_points(
        backbone_x,
        warp_xy,
        spec.db_path_x,
        n_signal=n_signal,
        n_crops=n_crops,
        max_points=max_points,
        device=device,
    )
    print(
        f"  points Enc_X={enc_x.shape[0]} W_xy={wxy.shape[0]} Enc_Y={enc_y.shape[0]}"
    )

    out_dir = out_root / spec.domain / spec.geometry
    title = (
        f"{da.domain_display_name(spec.domain)} ({spec.geometry}): "
        f"Enc_Y(y) vs W_xy(Enc_X(x))"
    )
    write_plots(
        enc_y,
        wxy,
        out_dir=out_dir,
        title=title,
        methods=methods,
        max_points=max_points,
    )
    row = compute_row(spec, enc_x, wxy, enc_y)
    (out_dir / "metrics.json").write_text(json.dumps(row, indent=2) + "\n")
    print(f"  wrote {out_dir}/{{pca,tsne}}_y_vs_wxy.png")

    del backbone_x, backbone_y, warp_xy, _warp_yx
    if use_gpu and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return row


def write_summary(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in CSV_FIELDS})
    print(f"\nsummary → {path} ({len(rows)} rows)")


def main() -> None:
    args = parse_args()
    if args.gpu and not torch.cuda.is_available():
        raise RuntimeError("--gpu requested but CUDA unavailable")

    out_dir = args.out_dir or (args.storage / "latent_overlap_viz")
    geometries = [g.strip() for g in args.geometries.split(",") if g.strip()]
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    for m in methods:
        if m not in ("pca", "tsne"):
            raise ValueError(f"unknown method {m!r}; use pca,tsne")
    separate_hashes = [h.strip() for h in args.separate_hashes.split(",") if h.strip()]

    specs = discover_runs(
        args.storage,
        domains=args.domains,
        geometries=geometries,
        joint_hash=args.joint_hash,
        separate_hashes=separate_hashes,
    )
    if not specs:
        raise SystemExit("no runs discovered")

    rows: List[dict] = []
    for spec in specs:
        try:
            rows.append(
                run_one(
                    spec,
                    out_root=out_dir,
                    methods=methods,
                    n_crops=args.n_crops,
                    max_points=args.max_points,
                    n_signal=args.n_signal,
                    use_gpu=args.gpu,
                )
            )
            write_summary(out_dir / "summary.csv", rows)
        except Exception as e:
            print(f"ERROR {spec.domain}/{spec.geometry}: {e}")
            rows.append(
                {
                    "domain": spec.domain,
                    "geometry": spec.geometry,
                    "cycle_ckpt": str(spec.cycle_ckpt),
                    "backbone_x_ckpt": str(spec.backbone_x_ckpt),
                    "backbone_y_ckpt": str(spec.backbone_y_ckpt),
                    "db_path_x": str(spec.db_path_x),
                    "db_path_y": str(spec.db_path_y),
                    "n_enc_x": "",
                    "n_wxy": "",
                    "n_ency": "",
                    "mean_var_enc_x": f"ERROR: {e}",
                    "mean_var_wxy": "",
                    "mean_var_ency": "",
                    "rms_radius_enc_x": "",
                    "rms_radius_wxy": "",
                    "rms_radius_ency": "",
                    "var_ratio_wxy_ency": "",
                    "mean_nn_wxy_to_ency": "",
                    "pca2_centroid_dist": "",
                    "pca2_frechet": "",
                }
            )
            write_summary(out_dir / "summary.csv", rows)

    print("done.")


if __name__ == "__main__":
    main()
