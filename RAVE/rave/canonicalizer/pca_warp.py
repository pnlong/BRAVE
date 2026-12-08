"""Low-rank PCA sandwich around a k-D ``LatentCanonicalizer``.

``Enc mean → project (PCA_src) → W_k → unproject (PCA_tgt + tail) → Dec``

Outer I/O stays ``(B, full_latent, T)`` so ``CycleGANTrainer`` / transfer /
nn~ encode paths need no shape changes. PCA bases are frozen buffers copied
from the variational backbone checkpoints.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .latent_canonicalizer import LatentCanonicalizer, infer_latent_warp_hparams


def export_fidelity_rank(fidelity: torch.Tensor, fidelity_target: float = 0.95) -> int:
    """RAVE export rank: ``max(argmax(fidelity > f), 1)``."""
    var = fidelity.detach().float().cpu().numpy()
    return max(int(np.argmax(var > float(fidelity_target))), 1)


def power_of_two_rank(rank: int) -> int:
    return int(2 ** math.ceil(math.log2(max(int(rank), 1))))


def recommended_pca_rank(
    fidelity: torch.Tensor,
    fidelity_target: float = 0.95,
    *,
    round_pow2: bool = True,
) -> int:
    rf = export_fidelity_rank(fidelity, fidelity_target)
    return power_of_two_rank(rf) if round_pow2 else rf


def backbone_has_pca(backbone: nn.Module) -> bool:
    fidelity = getattr(backbone, "fidelity", None)
    if fidelity is None:
        return False
    return float(fidelity[-1]) > 0.01


def extract_pca_buffers(
    backbone: nn.Module,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(latent_mean, latent_pca, fidelity)`` from a loaded RAVE."""
    if not backbone_has_pca(backbone):
        raise RuntimeError(
            "backbone has no fitted latent PCA "
            "(need variational validation fidelity buffer)"
        )
    mean = backbone.latent_mean.detach().float().cpu().clone()
    pca = backbone.latent_pca.detach().float().cpu().clone()
    fidelity = backbone.fidelity.detach().float().cpu().clone()
    return mean, pca, fidelity


def _warp_substate(state_dict: dict) -> dict:
    """Strip ``warp.`` prefix when loading a nested ``PcaLatentWarp`` state."""
    prefix = "warp."
    if any(key.startswith(prefix) for key in state_dict):
        return {
            key[len(prefix):]: value
            for key, value in state_dict.items()
            if key.startswith(prefix)
        }
    return state_dict


class PcaLatentWarp(nn.Module):
    """Frozen PCA project/unproject around a trainable ``LatentCanonicalizer``.

    ``forward(z)`` expects content latents ``(B, full_latent_size, T)`` and
    returns the same shape in the *target* AE's ambient basis.
    """

    def __init__(
        self,
        warp: LatentCanonicalizer,
        *,
        project_mean: torch.Tensor,
        project_pca: torch.Tensor,
        unproject_mean: torch.Tensor,
        unproject_pca: torch.Tensor,
        rank: int,
        full_latent_size: Optional[int] = None,
        tail_mode: str = "noise",
    ) -> None:
        super().__init__()
        if tail_mode not in ("noise", "zero", "passthrough"):
            raise ValueError(
                f"tail_mode must be noise|zero|passthrough, got {tail_mode!r}"
            )
        full = int(full_latent_size or project_mean.numel())
        rank = int(rank)
        if rank < 1 or rank > full:
            raise ValueError(f"rank must be in [1, {full}], got {rank}")
        if warp.latent_size != rank:
            raise ValueError(
                f"inner warp latent_size={warp.latent_size} != rank={rank}"
            )
        if project_mean.shape != (full,) or unproject_mean.shape != (full,):
            raise ValueError("PCA means must be shape (full_latent_size,)")
        if project_pca.shape != (full, full) or unproject_pca.shape != (full, full):
            raise ValueError("PCA matrices must be shape (full, full)")

        self.rank = rank
        self.full_latent_size = full
        self.tail_mode = tail_mode
        self.warp = warp
        self.register_buffer("project_mean", project_mean.float().view(full))
        self.register_buffer("project_pca", project_pca.float().view(full, full))
        self.register_buffer("unproject_mean", unproject_mean.float().view(full))
        self.register_buffer("unproject_pca", unproject_pca.float().view(full, full))

    @property
    def latent_size(self) -> int:
        """Ambient latent width (decoder-facing), not the inner warp rank."""
        return self.full_latent_size

    @property
    def n_layers(self) -> int:
        return self.warp.n_layers

    @property
    def hidden_size(self) -> int:
        return self.warp.hidden_size

    @property
    def init_mode(self) -> str:
        return self.warp.init_mode

    def project(self, z: torch.Tensor) -> torch.Tensor:
        """``(B, full, T) → (B, rank, T)`` in the source PCA basis."""
        z = z - self.project_mean.view(1, -1, 1)
        z_pca = F.conv1d(z, self.project_pca.unsqueeze(-1))
        return z_pca[:, : self.rank]

    def unproject(
        self,
        z_k: torch.Tensor,
        *,
        z_src_pca: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """``(B, rank, T) → (B, full, T)`` in the target ambient basis."""
        b, _, t = z_k.shape
        tail = self.full_latent_size - self.rank
        if tail == 0:
            z_pca = z_k
        elif self.tail_mode == "passthrough":
            if z_src_pca is None:
                raise ValueError("passthrough tail_mode requires z_src_pca")
            z_pca = torch.cat([z_k, z_src_pca[:, self.rank :]], dim=1)
        elif self.tail_mode == "zero":
            z_pca = torch.cat(
                [z_k, z_k.new_zeros(b, tail, t)],
                dim=1,
            )
        else:
            z_pca = torch.cat(
                [z_k, torch.randn(b, tail, t, device=z_k.device, dtype=z_k.dtype)],
                dim=1,
            )
        z = F.conv1d(z_pca, self.unproject_pca.T.unsqueeze(-1))
        return z + self.unproject_mean.view(1, -1, 1)

    def forward(
        self,
        z: torch.Tensor,
        attr_cls: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.tail_mode == "passthrough":
            z_c = z - self.project_mean.view(1, -1, 1)
            z_src_pca = F.conv1d(z_c, self.project_pca.unsqueeze(-1))
            z_k = z_src_pca[:, : self.rank]
            z_k = self.warp(z_k, attr_cls=attr_cls)
            return self.unproject(z_k, z_src_pca=z_src_pca)
        z_k = self.project(z)
        z_k = self.warp(z_k, attr_cls=attr_cls)
        return self.unproject(z_k)


def build_pca_latent_warp(
    *,
    project_backbone: nn.Module,
    unproject_backbone: nn.Module,
    rank: int,
    init_mode: str = "random",
    tail_mode: str = "noise",
    n_layers: Optional[int] = None,
    hidden_size: Optional[int] = None,
) -> PcaLatentWarp:
    """Construct a PCA sandwich with a fresh inner ``LatentCanonicalizer``."""
    p_mean, p_pca, _ = extract_pca_buffers(project_backbone)
    u_mean, u_pca, _ = extract_pca_buffers(unproject_backbone)
    full = int(project_backbone.latent_size)
    kwargs = {"latent_size": int(rank), "init_mode": init_mode}
    if n_layers is not None:
        kwargs["n_layers"] = int(n_layers)
    if hidden_size is not None:
        kwargs["hidden_size"] = int(hidden_size)
    inner = LatentCanonicalizer(**kwargs)
    # Shared AE + identity: keep non-warped PCA coeffs so W=id is exact.
    if (
        tail_mode == "noise"
        and project_backbone is unproject_backbone
        and init_mode == "identity"
    ):
        tail_mode = "passthrough"
    return PcaLatentWarp(
        inner,
        project_mean=p_mean,
        project_pca=p_pca,
        unproject_mean=u_mean,
        unproject_pca=u_pca,
        rank=int(rank),
        full_latent_size=full,
        tail_mode=tail_mode,
    )


def rebuild_pca_latent_warp_from_state(
    state_dict: dict,
    *,
    full_latent_size: int,
    rank: int,
    init_mode: str = "identity",
    tail_mode: str = "noise",
) -> PcaLatentWarp:
    """Rebuild ``PcaLatentWarp`` for checkpoint load / export."""
    sub = _warp_substate(state_dict)
    hparams = infer_latent_warp_hparams(sub)
    inner = LatentCanonicalizer(
        latent_size=int(rank),
        init_mode=init_mode,
        **hparams,
    )
    # Buffers come from state_dict; seed with identity-sized placeholders.
    eye = torch.eye(full_latent_size)
    zeros = torch.zeros(full_latent_size)
    module = PcaLatentWarp(
        inner,
        project_mean=zeros,
        project_pca=eye,
        unproject_mean=zeros.clone(),
        unproject_pca=eye.clone(),
        rank=int(rank),
        full_latent_size=int(full_latent_size),
        tail_mode=tail_mode,
    )
    module.load_state_dict(state_dict)
    return module
