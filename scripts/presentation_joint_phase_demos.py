#!/usr/bin/env python3
"""Phase-4 joint-embedding CycleGAN demos (Approach 3 / arc §4).

Loads shared joint BRAVE backbone + joint CycleGAN warps::

    joint_tap_<domain>/runs/joint_tap_<domain>_uncond_*/epoch_1500000.ckpt
    joint_tap_<domain>/runs/joint_tap_<domain>_cyc_*/cyclegan_latent.ckpt

Writes (same tap clips / sidechain convention as phase 3)::

    <out>/<domain>/<clip>/stems/05_joint_cyclegan.wav
    <out>/<domain>/<clip>/stems/05_joint_cyclegan_sc.wav   # if --sidechain
    <out>/<domain>/<clip>/phase4_demo.wav
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import List, Sequence

import torch

_BRAVE = Path(__file__).resolve().parents[1]
_LATENT = _BRAVE / "latent_exploration"
_RAVE = _BRAVE / "RAVE"
_SCRIPTS = _BRAVE / "scripts"
for p in (_LATENT, _RAVE, _SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from load_model import load_audio, load_model, save_audio  # noqa: E402
from rave.canonicalizer.cycle_inference import (  # noqa: E402
    load_cyclegan_warps_from_checkpoint,
    transfer_x_to_y,
)

import demo_assets as da  # noqa: E402
from presentation_phase_demos import (  # noqa: E402
    apply_loudness_sidechain,
    discover_tap_files,
    infer_encode_hop,
)

BRAVE_STORAGE = Path(
    os.environ.get(
        "BRAVE_STORAGE", f"/data/hai-res/{os.environ.get('USER', 'p1long')}/BRAVE-data"
    )
)

DEFAULT_DOMAINS = (
    "babbling_brook",
    "fire_crackling",
    "birds_chirping",
    "rain_sounds",
    "asmr",
    "mouth_sounds",
    "vctk",
    "tabla",
)

# Page domain id → joint_tap_* folder name when they differ.
JOINT_DIR_ALIASES = {
    "tabla": "joint_tap_tabla",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--domains", nargs="+", default=list(DEFAULT_DOMAINS))
    p.add_argument(
        "--storage",
        type=Path,
        default=BRAVE_STORAGE,
        help="BRAVE-data root containing joint_tap_<domain>/",
    )
    p.add_argument(
        "--tap-dir",
        type=Path,
        default=BRAVE_STORAGE / "tap_samples" / "audio_subset",
    )
    p.add_argument(
        "--tap-names",
        nargs="+",
        default=["sm57-0", "moanin", "Shotgun-heavy_3"],
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=BRAVE_STORAGE / "presentation_demos_joint",
    )
    p.add_argument(
        "--cyclegan-hash",
        default="9f0eb34b0a",
        help="Preferred joint_tap_<domain>_cyc_<hash> suffix",
    )
    p.add_argument("--gpu", action="store_true")
    p.add_argument("--segment-sec", type=float, default=3.0)
    p.add_argument("--max-sec", type=float, default=12.0)
    p.add_argument("--silence-sec", type=float, default=0.0)
    p.add_argument(
        "--sidechain",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    p.add_argument("--sidechain-hop", type=int, default=0)
    return p.parse_args()


def joint_domain_root(storage: Path, domain: str) -> Path:
    name = JOINT_DIR_ALIASES.get(domain, f"joint_tap_{domain}")
    return storage / name


def resolve_joint_paths(
    storage: Path, domain: str, preferred_hash: str
) -> tuple[Path, Path]:
    root = joint_domain_root(storage, domain)
    if not root.is_dir():
        raise FileNotFoundError(f"missing joint domain root: {root}")

    backbone = (
        root
        / "runs"
        / f"joint_tap_{domain}_uncond_42be05bb98"
        / "epoch_1500000.ckpt"
    )
    # tabla folder uses joint_tap_tabla_uncond even if domain id is tabla
    if not backbone.is_file():
        # fuzzy: any joint_tap_*_uncond_*/epoch_1500000.ckpt
        hits = sorted(root.glob("runs/joint_tap_*_uncond_*/epoch_1500000.ckpt"))
        if not hits:
            raise FileNotFoundError(f"no joint uncond backbone under {root}/runs")
        backbone = hits[0]

    cyc = (
        root
        / "runs"
        / f"joint_tap_{domain}_cyc_{preferred_hash}"
        / "cyclegan_latent.ckpt"
    )
    if not cyc.is_file():
        hits = sorted(root.glob("runs/joint_tap_*_cyc_*/cyclegan_latent.ckpt"))
        if not hits:
            raise FileNotFoundError(
                f"no joint CycleGAN cyclegan_latent.ckpt under {root}/runs"
            )
        cyc = hits[0]
    return backbone, cyc


@torch.no_grad()
def process_joint_clip(
    tap_segs: Sequence[torch.Tensor],
    *,
    backbone,
    warp_xy,
    mode: str,
    sidechain: bool,
    sidechain_hop: int,
    silence_sec: float,
    sr: int,
    device: torch.device,
):
    demo_parts: List[torch.Tensor] = []
    tap_stem: List[torch.Tensor] = []
    y_stem: List[torch.Tensor] = []
    y_sc_stem: List[torch.Tensor] = []
    hop: int | None = sidechain_hop if sidechain_hop > 0 else None

    for seg in tap_segs:
        x = da.peak_normalize(seg)
        y = da.peak_normalize(
            transfer_x_to_y(
                x.unsqueeze(0),
                backbone,
                backbone,
                warp_xy,
                mode=mode,  # type: ignore[arg-type]
            )[0]
        )
        if sidechain:
            if hop is None:
                hop = infer_encode_hop(backbone, x)
            y_sc = da.peak_normalize(
                apply_loudness_sidechain(x, y, hop=hop, device=device)
            )
        else:
            y_sc = y
        demo_parts.extend([x, y_sc if sidechain else y])
        tap_stem.append(x)
        y_stem.append(y)
        y_sc_stem.append(y_sc)

    return (
        da.concat_with_silence(demo_parts, silence_sec, sr),
        torch.cat(tap_stem, dim=-1),
        torch.cat(y_stem, dim=-1),
        torch.cat(y_sc_stem, dim=-1),
    )


def process_domain(
    domain: str,
    *,
    args: argparse.Namespace,
    tap_files: Sequence[Path],
    device: torch.device,
) -> bool:
    try:
        backbone_ckpt, cycle_ckpt = resolve_joint_paths(
            args.storage, domain, args.cyclegan_hash
        )
    except FileNotFoundError as e:
        print(f"\n===== {domain} SKIP =====\n  {e}")
        return False

    print(f"\n===== {domain} (joint) =====")
    print(f"  backbone: {backbone_ckpt}")
    print(f"  CycleGAN: {cycle_ckpt}")

    backbone = load_model(backbone_ckpt, use_gpu=args.gpu)
    warp_xy, _warp_yx, manifest = load_cyclegan_warps_from_checkpoint(
        str(cycle_ckpt),
        backbone_x=backbone,
        backbone_y=backbone,
    )
    warp_xy.eval()
    mode = manifest.canonicalizer_type
    shared = getattr(manifest, "shared_backbone", None)
    print(f"  geometry={getattr(manifest, 'geometry', None)} shared={shared} mode={mode}")

    out_domain = args.out_dir / domain
    out_domain.mkdir(parents=True, exist_ok=True)
    (out_domain / "joint_meta.json").write_text(
        json.dumps(
            {
                "domain": domain,
                "backbone_ckpt": str(backbone_ckpt),
                "cyclegan_ckpt": str(cycle_ckpt),
                "geometry": getattr(manifest, "geometry", None),
                "shared_backbone": shared,
                "canonicalizer_type": mode,
                "segment_sec": args.segment_sec,
                "max_sec": args.max_sec,
                "sidechain": bool(args.sidechain),
            },
            indent=2,
        )
        + "\n"
    )

    sr = int(backbone.sr)
    for tap_path in tap_files:
        stem = da.clip_stem(tap_path)
        print(f"  clip: {tap_path.name} → {stem}")
        x = load_audio(tap_path, backbone, device=device)
        x = da.truncate(x, sr, args.max_sec)
        x = da.peak_normalize(x)
        tap_segs = da.split_segments(x, sr, args.segment_sec)
        print(f"    {len(tap_segs)} × {args.segment_sec:.1f}s segments")

        demo, stem_tap, stem_y, stem_y_sc = process_joint_clip(
            tap_segs,
            backbone=backbone,
            warp_xy=warp_xy,
            mode=mode,
            sidechain=bool(args.sidechain),
            sidechain_hop=int(args.sidechain_hop),
            silence_sec=args.silence_sec,
            sr=sr,
            device=device,
        )

        clip_dir = out_domain / stem
        stems_dir = clip_dir / "stems"
        stems_dir.mkdir(parents=True, exist_ok=True)
        save_audio(stems_dir / "00_tap.wav", stem_tap, sr)
        save_audio(stems_dir / "05_joint_cyclegan.wav", stem_y, sr)
        if args.sidechain:
            save_audio(stems_dir / "05_joint_cyclegan_sc.wav", stem_y_sc, sr)
        save_audio(clip_dir / "phase4_demo.wav", demo, sr)

    del backbone, warp_xy, _warp_yx
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return True


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tap_files = discover_tap_files(args.tap_dir, name_filters=args.tap_names)
    print("Tap clips:")
    for t in tap_files:
        print(f"  {t}")

    device = torch.device("cuda" if args.gpu else "cpu")
    if args.gpu and not torch.cuda.is_available():
        raise RuntimeError("--gpu requested but CUDA is not available")

    done: List[str] = []
    skipped: List[str] = []
    for domain in args.domains:
        ok = process_domain(domain, args=args, tap_files=tap_files, device=device)
        (done if ok else skipped).append(domain)

    print(f"\nDone. Outputs under {args.out_dir}")
    print(f"  included: {done}")
    if skipped:
        print(f"  skipped:  {skipped}")


if __name__ == "__main__":
    main()
