#!/usr/bin/env python3
"""Package presentation demo stems into MP3s for the GitHub Pages project page.

Reads WAV stems from presentation_phase_demos output::

    <src>/<domain>/<clip>/stems/
      00_tap.wav
      02_phase1_recon.wav / 02_phase1_recon_sc.wav
      03_phase2_recon.wav / 03_phase2_recon_sc.wav
      04_cyclegan.wav / 04_cyclegan_sc.wav

Writes::

    <out>/<domain>/<clip>/{tap,phase1,phase2,phase3,phase4}.mp3
    <out>/<domain>/<clip>/{phase1,phase2,phase3,phase4}_sc.mp3
    <out>/<domain>/<clip>/{same keys}.jpg   # log-power spectrograms
    <out>/manifest.json
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf
from PIL import Image

STEM_MAP = {
    "tap": "00_tap.wav",
    "phase1": "02_phase1_recon.wav",
    "phase2": "03_phase2_recon.wav",
    "phase3": "04_cyclegan.wav",
}

# Optional loudness-sidechain variants (tap envelope ducks the reconstruction).
SC_STEM_MAP = {
    "phase1_sc": "02_phase1_recon_sc.wav",
    "phase2_sc": "03_phase2_recon_sc.wav",
    "phase3_sc": "04_cyclegan_sc.wav",
}

# Joint-embedding CycleGAN (Approach 3 / page phase 4).
JOINT_STEM_MAP = {
    "phase4": "05_joint_cyclegan.wav",
}
JOINT_SC_STEM_MAP = {
    "phase4_sc": "05_joint_cyclegan_sc.wav",
}

DOMAIN_LABELS = {
    "babbling_brook": "Babbling Brook",
    "fire_crackling": "Fire Crackling",
    "birds_chirping": "Birds Chirping",
    "rain_sounds": "Rain Sounds",
    "asmr": "ASMR",
    "mouth_sounds": "Mouth Sounds",
    "vctk": "VCTK (speech)",
    "tabla": "Tabla",
}

CLIP_LABELS = {
    "sm57-0": "SM57 (take 0)",
    "0": "SM57 (take 0)",
    "Contact_Mic_L-moanin": "Contact mic — Moanin'",
    "moanin-Contact_Mic_L": "Contact mic — Moanin'",
    "Shotgun-tapping_11": "Shotgun — tapping",
    "Shotgun-heavy_3": "Shotgun — heavy",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--src",
        type=Path,
        required=True,
        help="Root of presentation_phase_demos output",
    )
    p.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output directory (e.g. docs/assets/audio)",
    )
    p.add_argument(
        "--domains",
        nargs="+",
        default=None,
        help="Domains to include (default: all subdirs of --src)",
    )
    p.add_argument(
        "--clips",
        nargs="+",
        default=None,
        help="Clip stem names to include (default: all under each domain)",
    )
    p.add_argument(
        "--joint-src",
        type=Path,
        default=None,
        help=(
            "Optional presentation_joint_phase_demos root; overlays "
            "05_joint_cyclegan(_sc).wav as phase4 MP3s"
        ),
    )
    p.add_argument(
        "--joint-only",
        action="store_true",
        help=(
            "Only encode/update phase4 from --joint-src into --out; "
            "keep existing phase1–3 MP3s and merge into manifest.json"
        ),
    )
    p.add_argument("--bitrate", default="192k", help="ffmpeg MP3 bitrate")
    p.add_argument(
        "--peak-db",
        type=float,
        default=-1.0,
        help="Peak-normalize each stem to this dBFS before encode (0 = skip)",
    )
    p.add_argument(
        "--force-mp3",
        action="store_true",
        help="Re-encode MP3s even when the destination already exists",
    )
    p.add_argument(
        "--specs-only",
        action="store_true",
        help="Only (re)write spectrogram PNGs + manifest; leave MP3s as-is",
    )
    return p.parse_args()


# Paper-warm colormap stops (RGB 0..1): quiet cream → ink/amber energy.
_SPEC_STOPS = np.array(
    [
        [0.95, 0.93, 0.88],
        [0.90, 0.82, 0.68],
        [0.82, 0.58, 0.32],
        [0.55, 0.28, 0.16],
        [0.22, 0.14, 0.12],
    ],
    dtype=np.float64,
)


def peak_normalize(audio: np.ndarray, peak_db: float) -> np.ndarray:
    peak = float(np.max(np.abs(audio)))
    if peak < 1e-8:
        return audio
    target = 10.0 ** (peak_db / 20.0)
    return (audio * (target / peak)).astype(np.float32)


def load_stem_audio(wav_path: Path, peak_db: float) -> Tuple[np.ndarray, int]:
    audio, sr = sf.read(str(wav_path), always_2d=True)
    audio = audio.astype(np.float32)
    if peak_db != 0.0:
        audio = peak_normalize(audio, peak_db)
    return audio, int(sr)


def _apply_warm_colormap(norm: np.ndarray) -> np.ndarray:
    """Map [0,1] magnitudes to RGB uint8 with a muted warm LUT."""
    x = np.clip(norm, 0.0, 1.0)
    n = len(_SPEC_STOPS) - 1
    scaled = x * n
    i0 = np.floor(scaled).astype(np.int32)
    i1 = np.minimum(i0 + 1, n)
    t = (scaled - i0)[..., None]
    c0 = _SPEC_STOPS[i0]
    c1 = _SPEC_STOPS[i1]
    rgb = c0 * (1.0 - t) + c1 * t
    return (rgb * 255.0).astype(np.uint8)


def audio_to_spectrogram_png(
    audio: np.ndarray,
    sr: int,
    png_path: Path,
    *,
    height: int = 112,
    px_per_sec: float = 64.0,
    max_width: int = 780,
    n_fft: int = 1024,
    hop: int = 256,
) -> None:
    """Write a log-power spectrogram JPEG (mono, warm paper colormap).

    ``png_path`` may end in ``.png`` or ``.jpg``; JPEG is preferred for size.
    """
    out_path = png_path
    if out_path.suffix.lower() == ".png":
        out_path = out_path.with_suffix(".jpg")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if audio.ndim == 2:
        mono = audio.mean(axis=1).astype(np.float32)
    else:
        mono = audio.astype(np.float32)

    if mono.size < n_fft:
        mono = np.pad(mono, (0, n_fft - mono.size))

    window = np.hanning(n_fft).astype(np.float32)
    n_frames = 1 + (mono.size - n_fft) // hop
    if n_frames < 1:
        n_frames = 1
    # Keep only lower half of spectrum (exclude Nyquist bin for clean height map).
    n_bins = n_fft // 2
    spec = np.empty((n_bins, n_frames), dtype=np.float32)
    for i in range(n_frames):
        start = i * hop
        frame = mono[start : start + n_fft]
        if frame.size < n_fft:
            frame = np.pad(frame, (0, n_fft - frame.size))
        spectrum = np.fft.rfft(frame * window)
        power = (spectrum.real * spectrum.real + spectrum.imag * spectrum.imag)[
            :n_bins
        ]
        spec[:, i] = power

    log_spec = 10.0 * np.log10(spec + 1e-10)
    lo, hi = np.percentile(log_spec, [10.0, 99.5])
    if hi <= lo:
        hi = lo + 1.0
    norm = (log_spec - lo) / (hi - lo)
    norm = np.clip(norm, 0.0, 1.0)
    # Low frequencies at bottom (flip vertically for image coords).
    norm = np.flipud(norm)

    duration = mono.size / float(sr)
    width = int(round(duration * px_per_sec))
    width = max(64, min(max_width, width))

    # Nearest-neighbor resize in numpy (frames → width, bins → height).
    ys = (np.linspace(0, norm.shape[0] - 1, height)).astype(np.int32)
    xs = (np.linspace(0, norm.shape[1] - 1, width)).astype(np.int32)
    resized = norm[ys][:, xs]
    rgb = _apply_warm_colormap(resized)
    Image.fromarray(rgb, mode="RGB").save(
        out_path, format="JPEG", quality=82, optimize=True
    )


def write_mp3_from_audio(
    audio: np.ndarray,
    sr: int,
    mp3_path: Path,
    *,
    bitrate: str,
) -> None:
    mp3_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg not found on PATH")

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        sf.write(str(tmp_path), audio, sr)
        cmd = [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(tmp_path),
            "-codec:a",
            "libmp3lame",
            "-b:a",
            bitrate,
            str(mp3_path),
        ]
        subprocess.run(cmd, check=True)
    finally:
        tmp_path.unlink(missing_ok=True)


def wav_to_mp3(
    wav_path: Path,
    mp3_path: Path,
    *,
    bitrate: str,
    peak_db: float,
) -> None:
    audio, sr = load_stem_audio(wav_path, peak_db)
    write_mp3_from_audio(audio, sr, mp3_path, bitrate=bitrate)


def clip_label(stem: str) -> str:
    if stem in CLIP_LABELS:
        return CLIP_LABELS[stem]
    if "moanin" in stem.lower():
        return "Contact mic — Moanin'"
    lower = stem.lower()
    if lower.startswith("shotgun"):
        rest = stem.split("-", 1)[-1].replace("_", " ")
        return f"Shotgun — {rest}"
    if stem.startswith("sm57") or stem in {"0", "1"}:
        return f"SM57 ({stem})"
    return stem.replace("_", " ")


def domain_label(domain: str) -> str:
    return DOMAIN_LABELS.get(domain, domain.replace("_", " ").title())


def list_clip_dirs(
    domain_dir: Path, clip_filter: Optional[Sequence[str]]
) -> List[Path]:
    clips = [
        p for p in domain_dir.iterdir() if p.is_dir() and (p / "stems").is_dir()
    ]
    if clip_filter:
        keys = [c.lower() for c in clip_filter]
        clips = [
            p
            for p in clips
            if any(k == p.name.lower() or k in p.name.lower() for k in keys)
        ]

    def sort_key(p: Path) -> tuple:
        name = p.name.lower()
        # Shotgun first (page default), then SM57, then contact.
        if name.startswith("shotgun"):
            return (0, name)
        if name.startswith("sm57") or name in {"0", "1"}:
            return (1, name)
        return (2, name)

    return sorted(clips, key=sort_key)


def _encode_stem_map(
    stems_dir: Path,
    out_clip: Path,
    rel_prefix: str,
    stem_map: Dict[str, str],
    *,
    bitrate: str,
    peak_db: float,
    optional_keys: Optional[set] = None,
    force_mp3: bool = False,
    specs_only: bool = False,
) -> Tuple[Dict[str, str], Dict[str, str]]:
    optional_keys = optional_keys or set()
    rel_files: Dict[str, str] = {}
    rel_specs: Dict[str, str] = {}
    for key, wav_name in stem_map.items():
        src_wav = stems_dir / wav_name
        if not src_wav.is_file():
            if key in optional_keys:
                continue
            raise FileNotFoundError(f"missing stem {src_wav}")
        dest = out_clip / f"{key}.mp3"
        spec_path = out_clip / f"{key}.jpg"
        audio, sr = load_stem_audio(src_wav, peak_db)
        if not specs_only and (force_mp3 or not dest.is_file()):
            print(f"  encode {rel_prefix}/{key}.mp3")
            write_mp3_from_audio(audio, sr, dest, bitrate=bitrate)
        elif dest.is_file():
            print(f"  keep   {rel_prefix}/{key}.mp3")
        else:
            print(f"  encode {rel_prefix}/{key}.mp3")
            write_mp3_from_audio(audio, sr, dest, bitrate=bitrate)
        print(f"  spec   {rel_prefix}/{key}.jpg")
        audio_to_spectrogram_png(audio, sr, spec_path)
        # Drop any legacy PNG sibling so pages don't double-serve.
        legacy_png = out_clip / f"{key}.png"
        if legacy_png.is_file():
            legacy_png.unlink()
        if dest.is_file():
            rel_files[key] = f"{rel_prefix}/{key}.mp3"
        rel_specs[key] = f"{rel_prefix}/{key}.jpg"
    return rel_files, rel_specs


def _collect_existing_specs(
    out_clip: Path, rel_prefix: str, keys: Sequence[str]
) -> Dict[str, str]:
    specs: Dict[str, str] = {}
    for key in keys:
        jpg = out_clip / f"{key}.jpg"
        png = out_clip / f"{key}.png"
        if jpg.is_file():
            specs[key] = f"{rel_prefix}/{key}.jpg"
        elif png.is_file():
            specs[key] = f"{rel_prefix}/{key}.png"
    return specs


def package_domain(
    domain: str,
    domain_dir: Path,
    out_root: Path,
    *,
    clip_filter: Optional[Sequence[str]],
    bitrate: str,
    peak_db: float,
    joint_domain_dir: Optional[Path] = None,
    joint_only: bool = False,
    force_mp3: bool = False,
    specs_only: bool = False,
    src_domain_dir: Optional[Path] = None,
) -> Dict:
    clip_entries: List[Dict] = []
    if joint_only:
        if joint_domain_dir is None:
            return {"id": domain, "label": domain_label(domain), "clips": []}
        clip_dirs = list_clip_dirs(joint_domain_dir, clip_filter)
    else:
        clip_dirs = list_clip_dirs(domain_dir, clip_filter)

    for clip_dir in clip_dirs:
        clip_id = clip_dir.name
        stems_dir = (domain_dir / clip_id / "stems") if not joint_only else clip_dir / "stems"
        out_clip = out_root / domain / clip_id
        rel_prefix = f"{domain}/{clip_id}"
        rel_files: Dict[str, str] = {}
        rel_specs: Dict[str, str] = {}

        if joint_only:
            for key in list(STEM_MAP) + list(SC_STEM_MAP):
                mp3 = out_clip / f"{key}.mp3"
                if mp3.is_file():
                    rel_files[key] = f"{rel_prefix}/{key}.mp3"
            if "tap" not in rel_files:
                print(f"  skip {domain}/{clip_id}: no existing page MP3s")
                continue
            # Bake / refresh specs for phase1–3 from original WAV stems when available.
            bake_src = None
            if src_domain_dir is not None:
                candidate = src_domain_dir / clip_id / "stems"
                if candidate.is_dir():
                    bake_src = candidate
            if bake_src is not None:
                files_u, specs_u = _encode_stem_map(
                    bake_src,
                    out_clip,
                    rel_prefix,
                    {**STEM_MAP, **SC_STEM_MAP},
                    bitrate=bitrate,
                    peak_db=peak_db,
                    optional_keys=set(SC_STEM_MAP),
                    force_mp3=force_mp3,
                    specs_only=True,
                )
                rel_files.update({k: v for k, v in files_u.items() if k in rel_files})
                rel_specs.update(specs_u)
            else:
                rel_specs.update(
                    _collect_existing_specs(
                        out_clip, rel_prefix, list(STEM_MAP) + list(SC_STEM_MAP)
                    )
                )
        else:
            missing = [
                name
                for key, name in STEM_MAP.items()
                if not (stems_dir / name).is_file()
            ]
            if missing:
                print(f"  skip {domain}/{clip_id}: missing {missing}")
                continue
            files_u, specs_u = _encode_stem_map(
                stems_dir,
                out_clip,
                rel_prefix,
                {**STEM_MAP, **SC_STEM_MAP},
                bitrate=bitrate,
                peak_db=peak_db,
                optional_keys=set(SC_STEM_MAP),
                force_mp3=force_mp3,
                specs_only=specs_only,
            )
            rel_files.update(files_u)
            rel_specs.update(specs_u)

        if joint_domain_dir is not None:
            joint_stems = joint_domain_dir / clip_id / "stems"
            joint_wav = joint_stems / JOINT_STEM_MAP["phase4"]
            if joint_wav.is_file():
                files_u, specs_u = _encode_stem_map(
                    joint_stems,
                    out_clip,
                    rel_prefix,
                    {**JOINT_STEM_MAP, **JOINT_SC_STEM_MAP},
                    bitrate=bitrate,
                    peak_db=peak_db,
                    optional_keys=set(JOINT_SC_STEM_MAP),
                    force_mp3=force_mp3,
                    specs_only=specs_only,
                )
                rel_files.update(files_u)
                rel_specs.update(specs_u)
            else:
                print(f"  no joint stem for {domain}/{clip_id}")

        playable = [k for k in ("phase1", "phase2", "phase3", "phase4") if k in rel_files]
        has_sc = bool(playable) and all(f"{k}_sc" in rel_files for k in playable)

        entry = {
            "id": clip_id,
            "label": clip_label(clip_id),
            "files": rel_files,
            "has_sidechain": has_sc,
        }
        if rel_specs:
            entry["specs"] = rel_specs
        clip_entries.append(entry)

    return {
        "id": domain,
        "label": domain_label(domain),
        "clips": clip_entries,
    }


def main() -> None:
    args = parse_args()
    if not args.src.is_dir():
        raise FileNotFoundError(f"--src not found: {args.src}")

    domains = args.domains
    if domains is None:
        domains = sorted(
            p.name
            for p in args.src.iterdir()
            if p.is_dir() and not p.name.startswith(".")
        )

    if args.joint_only and args.joint_src is None:
        raise SystemExit("--joint-only requires --joint-src")

    args.out.mkdir(parents=True, exist_ok=True)
    manifest_domains: List[Dict] = []
    for domain in domains:
        domain_dir = args.src / domain
        if args.joint_only:
            # Clip list from existing out or joint src.
            domain_dir = args.out / domain
            if not domain_dir.is_dir() and args.joint_src is not None:
                domain_dir = args.joint_src / domain
        if not domain_dir.is_dir():
            print(f"skip missing domain dir: {domain_dir}")
            continue
        joint_domain = None
        if args.joint_src is not None:
            candidate = args.joint_src / domain
            joint_domain = candidate if candidate.is_dir() else None
        print(f"=== {domain} ===")
        base_dir = args.src / domain
        if args.joint_only:
            base_dir = args.out / domain
        entry = package_domain(
            domain,
            base_dir,
            args.out,
            clip_filter=args.clips,
            bitrate=args.bitrate,
            peak_db=args.peak_db,
            joint_domain_dir=joint_domain,
            joint_only=bool(args.joint_only),
            force_mp3=bool(args.force_mp3),
            specs_only=bool(args.specs_only),
            src_domain_dir=(args.src / domain) if args.src.is_dir() else None,
        )
        if entry["clips"]:
            manifest_domains.append(entry)

    any_sc = any(
        c.get("has_sidechain")
        for d in manifest_domains
        for c in d.get("clips", [])
    )
    any_phase4 = any(
        "phase4" in c.get("files", {})
        for d in manifest_domains
        for c in d.get("clips", [])
    )
    any_specs = any(
        c.get("specs") for d in manifest_domains for c in d.get("clips", [])
    )
    tracks = [
        {"id": "tap", "label": "Tap (input)", "sidechain": False},
        {"id": "phase1", "label": "Zero-shot", "sidechain": True},
        {"id": "phase2", "label": "EQ + reverb", "sidechain": True},
        {"id": "phase3", "label": "Separate CycleGAN", "sidechain": True},
    ]
    if any_phase4:
        tracks.append(
            {"id": "phase4", "label": "Joint CycleGAN", "sidechain": True}
        )
    manifest = {
        "version": 4 if any_specs else 3,
        "sidechain_default": True,
        "sidechain_available": any_sc,
        "spectrograms": any_specs,
        "tracks": tracks,
        "domains": manifest_domains,
    }
    out_manifest = args.out / "manifest.json"
    out_manifest.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"\nWrote {out_manifest} ({len(manifest_domains)} domains)")


if __name__ == "__main__":
    main()
