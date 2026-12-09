"""Manifest and training profile helpers for canonicalizer Stage-1."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import numpy as np

from ..fader.attributes import load_attribute_stats, resolve_stats_path

# Continuous attrs excluded from legacy descriptor loss (pitch / discrete).
TAP_SAFE_DESCRIPTOR_ATTRS = frozenset({
    "rms",
    "centroid",
    "warmth",
    "bandwidth",
    "sharpness",
    "booming",
    "flatness",
    "roughness",
    "brightness",
    "reverb",
    "hardness",
    "depth",
})


def descriptor_loss_attributes(continuous_attributes: Sequence[str]) -> List[str]:
    return [a for a in continuous_attributes if a in TAP_SAFE_DESCRIPTOR_ATTRS]


@dataclass
class TrainingProfile:
    """Lightweight metadata for canonicalizer runs (stats optional)."""

    config_path: Path
    db_path: Path
    stats_path: Optional[Path] = None
    ood_db_path: Optional[Path] = None
    is_fader: bool = False
    continuous_attributes: List[str] = field(default_factory=list)
    discrete_attributes: List[str] = field(default_factory=list)
    attribute_names: List[str] = field(default_factory=list)
    descriptor_loss_attrs: List[str] = field(default_factory=list)
    latent_stats_path: Optional[Path] = None
    descriptor_means: Dict[str, float] = field(default_factory=dict)

    @property
    def stats_hash(self) -> str:
        if self.stats_path is None or not self.stats_path.is_file():
            return ""
        return hashlib.sha256(self.stats_path.read_bytes()).hexdigest()[:16]

    def descriptor_mean_vector(self):
        import torch
        return torch.tensor(
            [self.descriptor_means[a] for a in self.descriptor_loss_attrs],
            dtype=torch.float32,
        )


# Backward-compatible alias
DomainProfile = TrainingProfile


def _is_fader_config(config_path: Path) -> bool:
    text = config_path.read_text()
    return "FaderRAVE" in text or "fader.model" in text


def build_training_profile(
    config_path: Union[str, Path],
    db_path: Union[str, Path],
    *,
    stats_path: Optional[Union[str, Path]] = None,
    ood_db_path: Optional[Union[str, Path]] = None,
    require_stats: bool = False,
) -> TrainingProfile:
    config_path = Path(config_path)
    db_path = Path(db_path)
    is_fader = _is_fader_config(config_path)

    stats_file = resolve_stats_path(str(db_path), str(stats_path) if stats_path else None)
    if require_stats and stats_file is None:
        raise FileNotFoundError(f"attribute_stats.yaml not found for db_path={db_path}")
    if is_fader and stats_file is None:
        raise FileNotFoundError(
            f"Fader backbone requires attribute_stats.yaml for db_path={db_path}")

    cont: List[str] = []
    disc: List[str] = []
    names: List[str] = []
    desc_attrs: List[str] = []
    descriptor_means: Dict[str, float] = {}
    if stats_file is not None:
        stats = load_attribute_stats(stats_file)
        cont = list(stats.get("continuous_attributes", []))
        disc = list(stats.get("discrete_attributes", []))
        names = list(stats.get("attribute_names", cont + disc))
        desc_attrs = descriptor_loss_attributes(cont)
        mm = stats.get("min_max_features", {})
        descriptor_means = {
            a: 0.5 * (mm[a][0] + mm[a][1])
            for a in desc_attrs
            if a in mm
        }

    latent_path = latent_stats_cache_path(db_path)
    if not latent_path.is_file():
        latent_path = None

    return TrainingProfile(
        config_path=config_path,
        db_path=db_path,
        stats_path=Path(stats_file) if stats_file else None,
        ood_db_path=Path(ood_db_path) if ood_db_path else None,
        is_fader=is_fader,
        continuous_attributes=cont,
        discrete_attributes=disc,
        attribute_names=names,
        descriptor_loss_attrs=desc_attrs,
        latent_stats_path=latent_path,
        descriptor_means=descriptor_means,
    )


def build_domain_profile(
    config_path: Union[str, Path],
    db_path: Union[str, Path],
    stats_path: Optional[Union[str, Path]] = None,
) -> TrainingProfile:
    """Backward-compatible alias."""
    return build_training_profile(config_path, db_path, stats_path=stats_path)


def latent_stats_cache_path(db_path: Union[str, Path]) -> Path:
    return Path(db_path) / "latent_stats_canonicalizer.npz"


def load_latent_stats(path: Union[str, Path]) -> Dict[str, np.ndarray]:
    data = np.load(str(path))
    return {"latent_mean": data["latent_mean"], "latent_std": data.get("latent_std")}


@dataclass
class CanonicalizerManifest:
    canonicalizer_type: str
    backbone_config: str
    backbone_ckpt: str
    db_path: str
    ood_db_path: str = ""
    use_reverb: bool = True
    stats_hash: str = ""
    backbone_kind: str = "RAVE"
    latent_n_layers: int = 1
    latent_hidden_size: Optional[int] = None

    def to_dict(self) -> dict:
        out = {
            "canonicalizer_type": self.canonicalizer_type,
            "backbone_config": self.backbone_config,
            "backbone_ckpt": self.backbone_ckpt,
            "db_path": self.db_path,
            "use_reverb": self.use_reverb,
            "stats_hash": self.stats_hash,
            "backbone_kind": self.backbone_kind,
        }
        if self.ood_db_path:
            out["ood_db_path"] = self.ood_db_path
        if self.canonicalizer_type == "latent":
            out["latent_n_layers"] = self.latent_n_layers
            if self.latent_hidden_size is not None:
                out["latent_hidden_size"] = self.latent_hidden_size
        return out

    @classmethod
    def from_dict(cls, data: dict) -> "CanonicalizerManifest":
        hidden = data.get("latent_hidden_size")
        return cls(
            canonicalizer_type=data["canonicalizer_type"],
            backbone_config=data["backbone_config"],
            backbone_ckpt=data["backbone_ckpt"],
            db_path=data["db_path"],
            ood_db_path=data.get("ood_db_path", ""),
            use_reverb=bool(data.get("use_reverb", True)),
            stats_hash=data.get("stats_hash", ""),
            backbone_kind=data.get("backbone_kind", "RAVE"),
            latent_n_layers=int(data.get("latent_n_layers", 1)),
            latent_hidden_size=int(hidden) if hidden is not None else None,
        )


def save_canonicalizer_checkpoint(
    path: Union[str, Path],
    state_dict: dict,
    manifest: CanonicalizerManifest,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sidecar = path.with_suffix(".manifest.json")
    sidecar.write_text(json.dumps(manifest.to_dict(), indent=2))
    torch_save = __import__("torch")
    torch_save.save({"state_dict": state_dict, "manifest": manifest.to_dict()}, path)


def load_canonicalizer_checkpoint(
    path: Union[str, Path],
) -> tuple[dict, CanonicalizerManifest]:
    import torch

    path = Path(path)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(payload, dict) and "manifest" in payload:
        manifest = CanonicalizerManifest.from_dict(payload["manifest"])
        return payload["state_dict"], manifest
    sidecar = path.with_suffix(".manifest.json")
    if sidecar.is_file():
        manifest = CanonicalizerManifest.from_dict(json.loads(sidecar.read_text()))
        if isinstance(payload, dict) and "state_dict" in payload:
            return payload["state_dict"], manifest
        return payload, manifest
    raise ValueError(f"No manifest found for canonicalizer checkpoint: {path}")


def attach_canonicalizer_to_model(
    model,
    state_dict: dict,
    canonicalizer_type: str,
) -> None:
    from .backbone import attach_canonicalizer_modules

    attach_canonicalizer_modules(model, state_dict, canonicalizer_type)


def load_canonicalizer_onto_model(
    model,
    ckpt_path: Union[str, Path],
) -> CanonicalizerManifest:
    state, manifest = load_canonicalizer_checkpoint(ckpt_path)
    attach_canonicalizer_to_model(model, state, manifest.canonicalizer_type)
    return manifest


@dataclass
class CycleGANManifest:
    canonicalizer_type: str
    backbone_x_config: str
    backbone_x_ckpt: str
    backbone_y_config: str
    backbone_y_ckpt: str
    db_path_x: str
    db_path_y: str
    use_reverb: bool = True
    backbone_kind: str = "RAVE"
    latent_n_layers: int = 1
    latent_hidden_size: Optional[int] = None
    cycle_domain: Optional[str] = None
    latent_cycle_mode: str = "roundtrip"
    init_mode: str = "identity"
    # "separate" = Approach 2 dual codecs; "joint" = Approach 3 shared AE
    geometry: str = "separate"
    shared_backbone: bool = False
    backbone_kind_x: str = "RAVE"
    backbone_kind_y: str = "RAVE"
    attribute_names_x: Optional[List[str]] = None
    attribute_names_y: Optional[List[str]] = None
    swap_prob: float = 0.0
    # Low-rank PCA sandwich (None / 0 ⇒ full-latent LatentCanonicalizer).
    pca_rank: Optional[int] = None
    pca_fidelity: Optional[float] = None
    pca_tail_mode: str = "noise"

    def to_dict(self) -> dict:
        out = {
            "canonicalizer_type": self.canonicalizer_type,
            "backbone_x_config": self.backbone_x_config,
            "backbone_x_ckpt": self.backbone_x_ckpt,
            "backbone_y_config": self.backbone_y_config,
            "backbone_y_ckpt": self.backbone_y_ckpt,
            "db_path_x": self.db_path_x,
            "db_path_y": self.db_path_y,
            "use_reverb": self.use_reverb,
            "backbone_kind": self.backbone_kind,
            "cycle_domain": self.cycle_domain,
            "latent_cycle_mode": self.latent_cycle_mode,
            "init_mode": self.init_mode,
            "geometry": self.geometry,
            "shared_backbone": self.shared_backbone,
            "backbone_kind_x": self.backbone_kind_x,
            "backbone_kind_y": self.backbone_kind_y,
            "attribute_names_x": list(self.attribute_names_x or []),
            "attribute_names_y": list(self.attribute_names_y or []),
            "swap_prob": float(self.swap_prob),
        }
        if self.canonicalizer_type == "latent":
            out["latent_n_layers"] = self.latent_n_layers
            if self.latent_hidden_size is not None:
                out["latent_hidden_size"] = self.latent_hidden_size
        if self.pca_rank:
            out["pca_rank"] = int(self.pca_rank)
            if self.pca_fidelity is not None:
                out["pca_fidelity"] = float(self.pca_fidelity)
            out["pca_tail_mode"] = str(self.pca_tail_mode or "noise")
        return out

    @classmethod
    def from_dict(cls, data: dict) -> "CycleGANManifest":
        hidden = data.get("latent_hidden_size")
        shared = bool(data.get("shared_backbone", False))
        geometry = str(data.get("geometry", "joint" if shared else "separate"))
        if geometry not in ("separate", "joint"):
            geometry = "joint" if shared else "separate"
        pca_rank = data.get("pca_rank")
        pca_fidelity = data.get("pca_fidelity")
        return cls(
            canonicalizer_type=data["canonicalizer_type"],
            backbone_x_config=data["backbone_x_config"],
            backbone_x_ckpt=data["backbone_x_ckpt"],
            backbone_y_config=data["backbone_y_config"],
            backbone_y_ckpt=data["backbone_y_ckpt"],
            db_path_x=data["db_path_x"],
            db_path_y=data["db_path_y"],
            use_reverb=bool(data.get("use_reverb", True)),
            backbone_kind=data.get("backbone_kind", "RAVE"),
            latent_n_layers=int(data.get("latent_n_layers", 1)),
            latent_hidden_size=int(hidden) if hidden is not None else None,
            cycle_domain=(
                None
                if data.get("cycle_domain") is None
                else (
                    "audio"
                    if str(data.get("cycle_domain")) == "waveform"
                    else str(data.get("cycle_domain"))
                )
            ),
            latent_cycle_mode=(
                "roundtrip"
                if str(data.get("latent_cycle_mode", "roundtrip")) in (
                    "ae_aware", "roundtrip", "",
                )
                else str(data.get("latent_cycle_mode", "roundtrip"))
            ),
            init_mode=str(data.get("init_mode", "identity")),
            geometry=geometry,
            shared_backbone=shared or geometry == "joint",
            backbone_kind_x=str(
                data.get("backbone_kind_x", data.get("backbone_kind", "RAVE"))),
            backbone_kind_y=str(
                data.get("backbone_kind_y", data.get("backbone_kind", "RAVE"))),
            attribute_names_x=list(data.get("attribute_names_x") or []),
            attribute_names_y=list(data.get("attribute_names_y") or []),
            swap_prob=float(data.get("swap_prob", 0.0)),
            pca_rank=int(pca_rank) if pca_rank else None,
            pca_fidelity=float(pca_fidelity) if pca_fidelity is not None else None,
            pca_tail_mode=str(data.get("pca_tail_mode", "noise")),
        )


def save_cyclegan_checkpoint(
    path: Union[str, Path],
    warp_xy_state: dict,
    warp_yx_state: dict,
    manifest: CycleGANManifest,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sidecar = path.with_suffix(".manifest.json")
    sidecar.write_text(json.dumps(manifest.to_dict(), indent=2))
    torch_save = __import__("torch")
    torch_save.save(
        {
            "warp_xy_state_dict": warp_xy_state,
            "warp_yx_state_dict": warp_yx_state,
            "manifest": manifest.to_dict(),
        },
        path,
    )


def load_cyclegan_checkpoint(
    path: Union[str, Path],
) -> tuple[dict, dict, CycleGANManifest]:
    import torch

    path = Path(path)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(payload, dict) and "manifest" in payload:
        manifest = CycleGANManifest.from_dict(payload["manifest"])
        return (
            payload["warp_xy_state_dict"],
            payload["warp_yx_state_dict"],
            manifest,
        )
    sidecar = path.with_suffix(".manifest.json")
    if sidecar.is_file():
        manifest = CycleGANManifest.from_dict(json.loads(sidecar.read_text()))
        return payload["warp_xy_state_dict"], payload["warp_yx_state_dict"], manifest
    raise ValueError(f"No manifest found for CycleGAN checkpoint: {path}")


def looks_like_lightning_ckpt(path: Union[str, Path]) -> bool:
    """True for PL ``last.ckpt`` (not inference ``cyclegan_*.ckpt`` dumps)."""
    name = Path(path).name
    if name in ("cyclegan_latent.ckpt", "cyclegan_waveform.ckpt"):
        return False
    return name.startswith("last")


def resolve_cyclegan_lightning_ckpt(
    *,
    out_dir: Union[str, Path],
    resume: Optional[Union[str, Path]] = None,
    fresh: bool = False,
) -> Optional[Path]:
    """Find a Lightning ``last.ckpt`` for resume, or ``None`` for a fresh run."""
    if fresh:
        return None
    search_dirs: List[Path] = []
    if resume:
        resume_path = Path(resume)
        if resume_path.is_file():
            if looks_like_lightning_ckpt(resume_path):
                return resume_path
            raise ValueError(
                f"{resume_path} is not a Lightning last.ckpt. "
                "Inference warp dumps cannot restore discriminator/optimizer state."
            )
        search_dirs.append(resume_path)
    search_dirs.append(Path(out_dir))
    seen = set()
    for folder in search_dirs:
        folder = folder.resolve() if folder.exists() else folder
        if folder in seen:
            continue
        seen.add(folder)
        if not folder.is_dir():
            continue
        last = folder / "last.ckpt"
        if last.is_file():
            return last
        versions = sorted(
            folder.glob("last*.ckpt"),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        for candidate in versions:
            if looks_like_lightning_ckpt(candidate):
                return candidate
    return None


def validate_manifest(
    manifest: CanonicalizerManifest,
    *,
    config_path: Union[str, Path],
    ckpt_path: Union[str, Path],
    db_path: Union[str, Path],
    strict: bool = True,
) -> None:
    errors = []
    if Path(config_path).resolve() != Path(manifest.backbone_config).resolve():
        if str(config_path) != manifest.backbone_config:
            errors.append(
                f"config mismatch: {config_path} vs {manifest.backbone_config}")
    if Path(ckpt_path).resolve() != Path(manifest.backbone_ckpt).resolve():
        if str(ckpt_path) != manifest.backbone_ckpt:
            errors.append(
                f"ckpt mismatch: {ckpt_path} vs {manifest.backbone_ckpt}")
    if Path(db_path).resolve() != Path(manifest.db_path).resolve():
        if str(db_path) != manifest.db_path:
            errors.append(f"db_path mismatch: {db_path} vs {manifest.db_path}")
    if errors:
        msg = "Canonicalizer manifest mismatch:\n" + "\n".join(errors)
        if strict:
            raise ValueError(msg)
        import warnings
        warnings.warn(msg)
