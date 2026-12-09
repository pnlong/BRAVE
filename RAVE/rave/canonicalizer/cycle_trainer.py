"""Bidirectional CycleGAN trainer on dual frozen BRAVE backbones."""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Tuple

import gin
import pytorch_lightning as pl
import torch
import torch.nn as nn

from ..model import _pqmf_decode
from .cycle_attributes import (
    DomainAttrInfo,
    acgan_classification_loss,
    assemble_return_conditioning,
    assemble_target_conditioning,
    ce_to_uniform,
    ce_to_uniform_on_heads,
    native_head_indices,
)
from .dataset import DOMAIN_IN, DOMAIN_OOD
from .gan_utils import audio_gan_d, audio_gan_g, feature_matching_loss, mean_fake_logit
from .in_domain_discriminator import InDomainAudioDiscriminator
from .losses import (
    empirical_adversarial_loss_scale,
    empirical_loss_scale,
    latent_per_channel_variance,
    normalize_loss,
    resolve_gan_loss,
    resolve_latent_spread_loss,
    rms_recon_l1,
    weighted_recon_loss,
)


def normalize_cycle_domain(cycle_domain: Optional[str]) -> Optional[str]:
    """Map aliases to canonical ``audio`` | ``latent`` | ``joint``."""
    if cycle_domain is None:
        return None
    key = str(cycle_domain).strip().lower()
    if key == "waveform":
        return "audio"
    if key in ("audio", "latent", "joint"):
        return key
    raise ValueError(
        "cycle_domain must be audio|latent|joint (alias: waveform→audio), "
        f"got {cycle_domain!r}"
    )


def normalize_latent_cycle_mode(mode: str) -> str:
    """Map aliases to canonical ``roundtrip`` | ``direct``."""
    key = str(mode).strip().lower()
    if key in ("ae_aware", "roundtrip"):
        return "roundtrip"
    if key == "direct":
        return "direct"
    raise ValueError(
        "latent_cycle_mode must be roundtrip|direct (alias: ae_aware→roundtrip), "
        f"got {mode!r}"
    )


@gin.configurable
class CycleGANTrainer(pl.LightningModule):
    """
    Full CycleGAN between domain X (tap) and domain Y (water) on frozen BRAVE.

    Latent warps are cross-space when ``shared_backbone=False`` (Approach 2:
    Enc_src → W → Dec_tgt). With ``shared_backbone=True`` (Approach 3 joint
    embedding), both domains share one frozen AE and warps are within-space.
    Waveform warps are shelved for new runs.

    ``cycle_domain`` selects **cycle losses** (critics are separate dual heads):
    - ``"audio"`` (alias ``"waveform"``): STFT+RMS ``L_audio_cycle``
    - ``"latent"``: ``L_latent_cycle``; ``latent_cycle_mode`` is ``"roundtrip"``
      (alias ``"ae_aware"``: Dec+re-Enc) or ``"direct"`` (compose warps only,
      no decode in train, warmup forced to 0). Track A: delay the **same**
      ``L_audio_cycle`` with ``audio_cycle_start_step``.
    - ``"joint"``: both ``L_audio_cycle`` and roundtrip ``L_latent_cycle``

    ``D_X`` / ``D_Y`` are dual-headed (audio MSD + latent D). Enable either head
    with ``lambda_audio_gan`` / ``lambda_latent_gan`` (0 = off) or
    ``use_audio_disc`` / ``use_latent_disc``. Same ``gan_factor`` ramp.
    Feature-matching: ``lambda_audio_fm`` / ``lambda_latent_fm``.
    Latent spread: ``lambda_spread`` (alias ``lambda_latent_spread``).

    Legacy ``use_waveform_cycle`` / ``use_latent_cycle`` still apply when
    ``cycle_domain`` is unset (audio D head by default).
    """

    automatic_optimization = False

    def __init__(
        self,
        backbone_x: nn.Module,
        backbone_y: nn.Module,
        warp_xy: nn.Module,
        warp_yx: nn.Module,
        canonicalizer_type: str,
        disc_x: Optional[InDomainAudioDiscriminator] = None,
        disc_y: Optional[InDomainAudioDiscriminator] = None,
        disc_latent_x: Optional[nn.Module] = None,
        disc_latent_y: Optional[nn.Module] = None,
        lambda_cycle: float = 10.0,
        lambda_audio_cycle: Optional[float] = None,
        lambda_gan: float = 1.0,
        lambda_audio_gan: Optional[float] = None,
        lambda_feature_matching: float = 0.5,
        lambda_audio_fm: Optional[float] = None,
        lambda_latent_gan: float = 0.0,
        lambda_latent_feature_matching: float = 0.5,
        lambda_latent_fm: Optional[float] = None,
        lambda_identity: float = 0.0,
        cycle_stft_weight: float = 0.9,
        cycle_rms_weight: float = 0.1,
        stft_loss_scale: float = 45.0,
        rms_loss_scale: float = 0.3,
        gan_loss_scale: float = 0.5,
        fm_loss_scale: float = 0.25,
        latent_gan_loss_scale: float = 0.5,
        latent_fm_loss_scale: float = 0.25,
        calibrate_loss_scales: bool = True,
        calibration_batches: int = 16,
        loss_scale_min: float = 1e-3,
        cycle_mode: str = "both",
        cycle_domain: Optional[str] = None,
        latent_cycle_mode: str = "roundtrip",
        use_waveform_cycle: bool = True,
        use_latent_cycle: bool = False,
        use_audio_disc: Optional[bool] = None,
        use_latent_disc: Optional[bool] = None,
        lambda_latent_cycle: float = 10.0,
        latent_cycle_loss_scale: float = 1.0,
        gan_loss: str = "hinge",
        lr: float = 3e-4,
        disc_lr: float = 2e-5,
        cycle_warmup_duration: int = 50000,
        gan_ramp_duration: int = 5000,
        audio_cycle_start_step: Optional[int] = None,
        audio_cycle_ramp_duration: int = 5000,
        update_discriminator_every: int = 2,
        num_skipped_features: int = 1,
        encode_use_mean: bool = True,
        lambda_spread: Optional[float] = None,
        lambda_latent_spread: float = 0.25,  # alias → lambda_spread
        latent_spread_mode: str = "var_match",
        latent_spread_scale: float = 1.0,
        latent_spread_use_ema_ref: bool = True,
        latent_spread_ema_decay: float = 0.99,
        unfreeze_encoders: bool = False,
        unfreeze_decoders: bool = False,
        backbone_lr: float = 1e-5,
        shared_backbone: bool = False,
        attr_info_x: Optional[DomainAttrInfo] = None,
        attr_info_y: Optional[DomainAttrInfo] = None,
        lambda_inv: float = 0.0,
        lambda_adv_cls: float = 1.0,
        lambda_d_cls: float = 1.0,
        swap_prob: float = 0.0,
        inv_delay: int = 0,
        inv_ramp_duration: int = 5000,
    ) -> None:
        super().__init__()
        if canonicalizer_type not in ("waveform", "latent"):
            raise ValueError("canonicalizer_type must be waveform or latent")
        if cycle_mode not in ("stft", "rms", "both"):
            raise ValueError("cycle_mode must be stft, rms, or both")

        self.shared_backbone = bool(shared_backbone)
        latent_cycle_mode = normalize_latent_cycle_mode(latent_cycle_mode)
        cycle_domain = normalize_cycle_domain(cycle_domain)

        if lambda_audio_cycle is None:
            lambda_audio_cycle = float(lambda_cycle)
        else:
            lambda_audio_cycle = float(lambda_audio_cycle)

        if cycle_domain is not None:
            if cycle_domain in ("latent", "joint") and canonicalizer_type != "latent":
                raise ValueError(
                    f"cycle_domain={cycle_domain!r} requires canonicalizer_type='latent'"
                )
            self.cycle_domain = cycle_domain
            self.latent_cycle_mode = latent_cycle_mode
            self.use_audio_cycle = cycle_domain in ("audio", "joint")
            self.use_latent_cycle_roundtrip = (
                cycle_domain == "joint"
                or (cycle_domain == "latent" and latent_cycle_mode == "roundtrip")
            )
            self.use_latent_cycle_direct = (
                cycle_domain == "latent" and latent_cycle_mode == "direct"
            )
            if self.use_latent_cycle_direct:
                cycle_warmup_duration = 0
        else:
            self.cycle_domain = None
            self.latent_cycle_mode = latent_cycle_mode
            self.use_audio_cycle = bool(use_waveform_cycle)
            # Legacy unset path: direct latent cycle only (no roundtrip).
            self.use_latent_cycle_roundtrip = False
            self.use_latent_cycle_direct = bool(use_latent_cycle)
            if use_latent_cycle and canonicalizer_type != "latent":
                raise ValueError(
                    "use_latent_cycle=True requires canonicalizer_type='latent' "
                    "(warps must map Z_X ↔ Z_Y)"
                )
            if not use_waveform_cycle and not use_latent_cycle:
                raise ValueError(
                    "at least one of use_waveform_cycle / use_latent_cycle must "
                    "be True when cycle_domain is unset"
                )

        # Compat aliases (old names used throughout the file / tests / gin).
        self.use_waveform_cycle = self.use_audio_cycle
        self.use_ae_aware_cycle = self.use_latent_cycle_roundtrip
        self.use_latent_cycle = self.use_latent_cycle_direct

        # Dual-headed D defaults by cycle_domain.
        if lambda_audio_gan is None:
            if cycle_domain == "latent":
                lambda_audio_gan = 0.0
            else:
                lambda_audio_gan = float(lambda_gan)
        else:
            lambda_audio_gan = float(lambda_audio_gan)
        lambda_latent_gan = float(lambda_latent_gan)
        if cycle_domain == "latent" and lambda_latent_gan <= 0.0:
            # Historical: primary λ_gan weighted the (only) latent D.
            lambda_latent_gan = float(lambda_gan)
        if cycle_domain == "joint" and lambda_latent_gan <= 0.0:
            lambda_latent_gan = 1.0

        if use_audio_disc is None:
            if cycle_domain == "latent":
                use_audio_disc = lambda_audio_gan > 0.0
            elif cycle_domain == "joint":
                use_audio_disc = True
            else:
                # audio domain or legacy unset
                use_audio_disc = True
        if use_latent_disc is None:
            if cycle_domain == "latent":
                use_latent_disc = True
            elif cycle_domain == "joint":
                use_latent_disc = True
            else:
                use_latent_disc = lambda_latent_gan > 0.0 and canonicalizer_type == "latent"

        self.use_audio_disc = bool(use_audio_disc)
        self.use_latent_disc = bool(use_latent_disc)
        if self.use_latent_disc and canonicalizer_type != "latent":
            raise ValueError("use_latent_disc=True requires canonicalizer_type='latent'")
        if not self.use_audio_disc and not self.use_latent_disc:
            raise ValueError("at least one of use_audio_disc / use_latent_disc must be True")

        # Derived compat: "primary" domain for identity / val logging.
        self.gan_domain = "audio" if self.use_audio_disc else "latent"

        self.backbone_x = backbone_x
        self.backbone_y = backbone_y
        self.warp_xy = warp_xy
        self.warp_yx = warp_yx
        self.canonicalizer_type = canonicalizer_type
        self.attr_info_x = attr_info_x or DomainAttrInfo()
        self.attr_info_y = attr_info_y or DomainAttrInfo()
        self.lambda_inv = float(lambda_inv)
        self.lambda_adv_cls = float(lambda_adv_cls)
        self.lambda_d_cls = float(lambda_d_cls)
        self.swap_prob = float(swap_prob)
        self.inv_delay = int(inv_delay)
        self.inv_ramp_duration = int(inv_ramp_duration)
        self.inv_factor = 0.0
        # Ensure Fader attribute classifiers stay frozen probes.
        for bb in (backbone_x, backbone_y):
            lat_dis = getattr(bb, "latent_discriminator", None)
            if lat_dis is not None:
                lat_dis.eval()
                for p in lat_dis.parameters():
                    p.requires_grad = False

        # Audio heads of D_X / D_Y (always waveform MSD when instantiated from type).
        for disc, name in ((disc_x, "disc_x"), (disc_y, "disc_y")):
            if disc is not None and isinstance(disc, type):
                disc = disc(n_channels=backbone_x.n_channels)
            setattr(self, name, disc)

        for disc, name, size_bb in (
            (disc_latent_x, "disc_latent_x", backbone_x),
            (disc_latent_y, "disc_latent_y", backbone_y),
        ):
            if disc is not None and isinstance(disc, type):
                disc = disc(latent_size=size_bb.latent_size)
            setattr(self, name, disc)

        # Legacy latent-only: disc_x/y held latent D. Migrate into latent heads.
        if (
            self.use_latent_disc
            and not self.use_audio_disc
            and self.disc_latent_x is None
            and self.disc_x is not None
        ):
            self.disc_latent_x = self.disc_x
            self.disc_latent_y = self.disc_y
            self.disc_x = None
            self.disc_y = None

        self.lambda_audio_cycle = float(lambda_audio_cycle)
        self.lambda_cycle = self.lambda_audio_cycle  # gin / log alias
        self.lambda_gan = float(lambda_gan)
        self.lambda_audio_gan = float(lambda_audio_gan)
        if lambda_audio_fm is None:
            lambda_audio_fm = float(lambda_feature_matching)
        self.lambda_audio_fm = float(lambda_audio_fm)
        self.lambda_feature_matching = self.lambda_audio_fm  # alias
        self.lambda_latent_gan = float(lambda_latent_gan)
        if lambda_latent_fm is None:
            lambda_latent_fm = float(lambda_latent_feature_matching)
        self.lambda_latent_fm = float(lambda_latent_fm)
        self.lambda_latent_feature_matching = self.lambda_latent_fm  # alias
        self.lambda_identity = lambda_identity
        self.cycle_stft_weight = cycle_stft_weight
        self.cycle_rms_weight = cycle_rms_weight
        self.stft_loss_scale = stft_loss_scale
        self.rms_loss_scale = rms_loss_scale
        self.gan_loss_scale = gan_loss_scale
        self.fm_loss_scale = fm_loss_scale
        self.latent_gan_loss_scale = latent_gan_loss_scale
        self.latent_fm_loss_scale = latent_fm_loss_scale
        self.calibrate_loss_scales = calibrate_loss_scales
        self.calibration_batches = calibration_batches
        self.loss_scale_min = loss_scale_min
        self.loss_scales_calibrated = False
        self.cycle_mode = cycle_mode
        self.lambda_latent_cycle = lambda_latent_cycle
        self.latent_cycle_loss_scale = latent_cycle_loss_scale
        self.gan_loss_fn = resolve_gan_loss(gan_loss)
        self.lr = lr
        self.disc_lr = disc_lr
        self.backbone_lr = backbone_lr
        self.cycle_warmup_duration = cycle_warmup_duration
        self.gan_ramp_duration = gan_ramp_duration
        self.gan_factor = 0.0
        self.cycle_warmed_up = False
        # Track A: delay the same L_audio_cycle via audio_cycle_factor.
        if audio_cycle_start_step is not None and int(audio_cycle_start_step) < 0:
            audio_cycle_start_step = None
        self.audio_cycle_start_step = (
            None if audio_cycle_start_step is None else int(audio_cycle_start_step)
        )
        self.audio_cycle_ramp_duration = int(audio_cycle_ramp_duration)
        self.audio_cycle_factor = 1.0 if self.use_audio_cycle else 0.0
        self.update_discriminator_every = update_discriminator_every
        self.num_skipped_features = num_skipped_features
        self.encode_use_mean = encode_use_mean
        if lambda_spread is None:
            lambda_spread = float(lambda_latent_spread)
        self.lambda_spread = float(lambda_spread)
        self.lambda_latent_spread = self.lambda_spread  # alias
        if latent_spread_mode not in ("var_match", "var_floor"):
            raise ValueError("latent_spread_mode must be var_match or var_floor")
        self.latent_spread_fn = resolve_latent_spread_loss(latent_spread_mode)
        self.latent_spread_scale = latent_spread_scale
        self.latent_spread_use_ema_ref = latent_spread_use_ema_ref
        self.latent_spread_ema_decay = latent_spread_ema_decay
        self.spread_factor = 0.0
        self.latent_var_ref_x: Optional[torch.Tensor] = None
        self.latent_var_ref_y: Optional[torch.Tensor] = None
        self.spread_active = (
            canonicalizer_type == "latent" and self.lambda_spread > 0.0
        )
        # Both D heads on ⇒ former Track B "hybrid".
        self.hybrid_latent_gan = self.use_audio_disc and self.use_latent_disc
        if self.use_audio_disc and (self.disc_x is None or self.disc_y is None):
            raise ValueError(
                "use_audio_disc=True requires disc_x and disc_y (audio heads of D)"
            )
        if self.use_latent_disc and (
            self.disc_latent_x is None or self.disc_latent_y is None
        ):
            raise ValueError(
                "use_latent_disc=True requires disc_latent_x and disc_latent_y "
                "(latent heads of D)"
            )
        self.unfreeze_encoders = unfreeze_encoders
        self.unfreeze_decoders = unfreeze_decoders

        for backbone in self._iter_backbones():
            for p in backbone.parameters():
                p.requires_grad = False
            if self.unfreeze_encoders:
                for p in backbone.encoder.parameters():
                    p.requires_grad = True
            if self.unfreeze_decoders:
                for p in backbone.decoder.parameters():
                    p.requires_grad = True

    def _iter_backbones(self):
        """Unique frozen AEs (one entry when ``shared_backbone`` aliases X=Y)."""
        if self.backbone_x is self.backbone_y:
            return (self.backbone_x,)
        return (self.backbone_x, self.backbone_y)

    @property
    def audio_cycle_delayed(self) -> bool:
        """Track A: latent cycles first, then ramp the same L_audio_cycle."""
        return self.audio_cycle_start_step is not None

    @property
    def warmup(self) -> int:
        """Alias for cycle warmup (used by ramp callback)."""
        return self.cycle_warmup_duration

    def configure_optimizers(self):
        warp_groups = [
            {
                "params": list(self.warp_xy.parameters()) + list(self.warp_yx.parameters()),
                "lr": self.lr,
            }
        ]
        backbone_params = []
        for backbone in self._iter_backbones():
            if self.unfreeze_encoders:
                backbone_params.extend(
                    p for p in backbone.encoder.parameters() if p.requires_grad)
            if self.unfreeze_decoders:
                backbone_params.extend(
                    p for p in backbone.decoder.parameters() if p.requires_grad)
        if backbone_params:
            warp_groups.append({"params": backbone_params, "lr": self.backbone_lr})

        warp_opt = torch.optim.Adam(warp_groups, betas=(0.5, 0.9))
        disc_params = []
        for disc in (
            self.disc_x,
            self.disc_y,
            self.disc_latent_x,
            self.disc_latent_y,
        ):
            if disc is not None:
                disc_params.extend(disc.parameters())
        if not disc_params:
            return warp_opt
        disc_opt = torch.optim.Adam(disc_params, lr=self.disc_lr, betas=(0.5, 0.9))
        return [warp_opt, disc_opt]

    _EXTRA_FLOAT_KEYS = (
        "stft_loss_scale",
        "rms_loss_scale",
        "gan_loss_scale",
        "fm_loss_scale",
        "latent_gan_loss_scale",
        "latent_fm_loss_scale",
        "latent_spread_scale",
        "latent_cycle_loss_scale",
    )

    def on_save_checkpoint(self, checkpoint: Dict[str, Any]) -> None:
        """Drop frozen backbones; persist loss scales and spread EMA refs."""
        state = checkpoint.get("state_dict")
        if isinstance(state, dict) and not (self.unfreeze_encoders or self.unfreeze_decoders):
            for key in [k for k in state if k.startswith(("backbone_x.", "backbone_y."))]:
                del state[key]
        extra: Dict[str, Any] = {
            key: float(getattr(self, key)) for key in self._EXTRA_FLOAT_KEYS
        }
        extra["loss_scales_calibrated"] = bool(self.loss_scales_calibrated)
        for name in ("latent_var_ref_x", "latent_var_ref_y"):
            value = getattr(self, name)
            extra[name] = value.detach().cpu() if isinstance(value, torch.Tensor) else None
        checkpoint["cyclegan_extra"] = extra

    def on_load_checkpoint(self, checkpoint: Dict[str, Any]) -> None:
        extra = checkpoint.get("cyclegan_extra") or {}
        for key in self._EXTRA_FLOAT_KEYS:
            if key in extra:
                setattr(self, key, float(extra[key]))
        if extra.get("loss_scales_calibrated"):
            self.loss_scales_calibrated = True
            self.calibrate_loss_scales = False
        device = next(self.parameters()).device
        for name in ("latent_var_ref_x", "latent_var_ref_y"):
            value = extra.get(name)
            if value is not None:
                setattr(self, name, torch.as_tensor(value).to(device))
        state = checkpoint.setdefault("state_dict", {})
        if isinstance(state, dict):
            current = self.state_dict()
            for key, value in current.items():
                if key.startswith(("backbone_x.", "backbone_y.")):
                    state.setdefault(key, value)

    def _optimizers(self) -> Tuple[torch.optim.Optimizer, Optional[torch.optim.Optimizer]]:
        opts = self.optimizers()
        has_disc = any(
            d is not None
            for d in (self.disc_x, self.disc_y, self.disc_latent_x, self.disc_latent_y)
        )
        if not has_disc:
            return opts, None
        warp_opt, disc_opt = opts
        return warp_opt, disc_opt

    def _set_backbone_train_mode(self) -> None:
        for backbone in self._iter_backbones():
            backbone.eval()
            if self.unfreeze_encoders:
                backbone.encoder.train()
            if self.unfreeze_decoders:
                backbone.decoder.train()
        for disc in (
            self.disc_x,
            self.disc_y,
            self.disc_latent_x,
            self.disc_latent_y,
        ):
            if disc is not None:
                disc.train()

    def _encode_latent(
        self,
        backbone: nn.Module,
        x: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        z_raw, x_multiband = backbone.encode(x, return_mb=True)
        if self.encode_use_mean:
            from .. import blocks

            if isinstance(backbone.encoder, blocks.VariationalEncoder):
                z = z_raw.chunk(2, dim=1)[0]
            else:
                z, _ = backbone.encoder.reparametrize(z_raw)[:2]
        else:
            z, _ = backbone.encoder.reparametrize(z_raw)[:2]
        return z, x_multiband

    def _decode(
        self,
        backbone: nn.Module,
        z: torch.Tensor,
        attr_norm: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # _pqmf_decode expects an iterable of leading dims (e.g. (B,)), not an int.
        if attr_norm is not None:
            t = min(z.shape[-1], attr_norm.shape[-1])
            z = torch.cat([z[..., :t], attr_norm[..., :t]], dim=1)
        batch_size = z.shape[:-2]
        y_multiband = backbone.decoder(z)
        y_raw = y_multiband
        if backbone.output_mode == "pqmf":
            y_raw = _pqmf_decode(
                backbone.pqmf,
                y_multiband,
                batch_size=batch_size,
                n_channels=backbone.n_channels,
            )
        return y_raw, y_multiband

    def _apply_warp(self, warp: nn.Module, tensor: torch.Tensor) -> torch.Tensor:
        return warp(tensor)

    @property
    def conditional_active(self) -> bool:
        return (
            self.attr_info_x.num_attributes > 0
            or self.attr_info_y.num_attributes > 0
        )

    @property
    def _latent_cycle_active(self) -> bool:
        return self.use_ae_aware_cycle or self.use_latent_cycle

    def _needs_train_decode(self) -> bool:
        if self.canonicalizer_type == "waveform":
            return True
        if self.use_latent_cycle_roundtrip or self.use_audio_cycle:
            return True
        if self.use_audio_disc:
            return True
        # Track A delayed L_audio_cycle needs decoded cycles for STFT/RMS.
        if self.audio_cycle_factor > 0.0:
            return True
        return False

    def _needs_waveform_roundtrip(self) -> bool:
        """Full G_yx(G_xy(·)) path (vs latent-only compose) for cycle."""
        return (
            self.use_latent_cycle_roundtrip
            or self.use_audio_cycle
            or self.audio_cycle_factor > 0.0
        )

    def _forward_g_xy(
        self,
        x: torch.Tensor,
        attr_norm_y: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """G_{X→Y}(x, c_Y) → waveform, multiband, latent (post-warp)."""
        if self.canonicalizer_type == "waveform":
            x_warp = self._apply_warp(self.warp_xy, x)
            z, x_mb = self._encode_latent(self.backbone_y, x_warp)
        else:
            z_src, x_mb = self._encode_latent(self.backbone_x, x)
            z = self._apply_warp(self.warp_xy, z_src)
        if attr_norm_y is None:
            attr_norm_y = self._default_attr_norm(
                self.backbone_y, x.shape[0], z.shape[-1]
            )
        y_raw, y_mb = self._decode(self.backbone_y, z, attr_norm=attr_norm_y)
        return self._align_waveforms(x, y_raw), y_mb, z

    def _forward_g_yx(
        self,
        y: torch.Tensor,
        attr_norm_x: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """G_{Y→X}(y, c_X) → waveform, multiband, latent (post-warp)."""
        if self.canonicalizer_type == "waveform":
            y_warp = self._apply_warp(self.warp_yx, y)
            z, y_mb = self._encode_latent(self.backbone_x, y_warp)
        else:
            z_src, y_mb = self._encode_latent(self.backbone_y, y)
            z = self._apply_warp(self.warp_yx, z_src)
        if attr_norm_x is None:
            attr_norm_x = self._default_attr_norm(
                self.backbone_x, y.shape[0], z.shape[-1]
            )
        x_raw, x_mb = self._decode(self.backbone_x, z, attr_norm=attr_norm_x)
        return self._align_waveforms(y, x_raw), x_mb, z

    def _attr_slice_width(
        self, attr_info: DomainAttrInfo, backbone: nn.Module
    ) -> Optional[int]:
        """Crop collate padding only when native width == backbone schema (separate)."""
        from .backbone import backbone_num_attributes

        n_native = int(attr_info.num_attributes or 0)
        if n_native <= 0:
            return None
        n_schema = int(backbone_num_attributes(backbone) or 0)
        if n_schema == n_native:
            return n_native
        return None

    @staticmethod
    def _align_waveforms(ref: torch.Tensor, other: torch.Tensor) -> torch.Tensor:
        t = min(ref.shape[-1], other.shape[-1])
        return other[..., :t]

    def _stft_recon_loss(
        self,
        backbone: nn.Module,
        x_mb: torch.Tensor,
        y_mb: torch.Tensor,
        x_cmp: torch.Tensor,
        y_raw: torch.Tensor,
    ) -> torch.Tensor:
        t_mb = min(x_mb.shape[-1], y_mb.shape[-1])
        t_raw = min(x_cmp.shape[-1], y_raw.shape[-1])
        mb_dist = backbone.multiband_audio_distance(
            x_mb[..., :t_mb], y_mb[..., :t_mb])
        fb_dist = backbone.audio_distance(
            x_cmp[..., :t_raw], y_raw[..., :t_raw])
        return sum(mb_dist.values()) + sum(fb_dist.values())

    def _cycle_loss(
        self,
        backbone: nn.Module,
        target_raw: torch.Tensor,
        recon_raw: torch.Tensor,
        target_mb: torch.Tensor,
        recon_mb: torch.Tensor,
        n_frames: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        zero = torch.tensor(0.0, device=target_raw.device)
        loss_stft = zero
        loss_rms = zero
        if self.cycle_mode in ("stft", "both"):
            loss_stft = self._stft_recon_loss(
                backbone, target_mb, recon_mb, target_raw, recon_raw)
        if self.cycle_mode in ("rms", "both"):
            loss_rms = rms_recon_l1(recon_raw, target_raw, n_frames)
        return loss_stft, loss_rms

    def _weighted_cycle(
        self,
        stft: torch.Tensor,
        rms: torch.Tensor,
    ) -> torch.Tensor:
        return weighted_recon_loss(
            stft,
            rms,
            stft_weight=self.cycle_stft_weight,
            rms_weight=self.cycle_rms_weight,
            stft_scale=self.stft_loss_scale,
            rms_scale=self.rms_loss_scale,
        )

    def _disc_features(
        self,
        disc: InDomainAudioDiscriminator,
        real: torch.Tensor,
        fake: torch.Tensor,
        *,
        detach: bool,
    ) -> Tuple[List[List[torch.Tensor]], List[List[torch.Tensor]]]:
        if detach:
            real = real.detach()
            fake = fake.detach()
        return disc(real), disc(fake)

    def _parse_batch(self, batch):
        if len(batch) == 3:
            x_raw, attr_raw, domain = batch
        else:
            raise ValueError("batch must be (audio, attr|None, domain)")
        return x_raw, attr_raw, domain

    def _domain_masks(self, domain) -> Tuple[torch.Tensor, torch.Tensor]:
        is_y = [d == DOMAIN_IN for d in domain]
        y_mask = torch.tensor(is_y, device=self.device)
        return y_mask, ~y_mask

    def _slice_attrs(
        self,
        attr_raw: Optional[torch.Tensor],
        mask: torch.Tensor,
        *,
        width: Optional[int] = None,
    ) -> Optional[torch.Tensor]:
        if attr_raw is None or not mask.any():
            return None
        out = attr_raw[mask]
        if width is None or width <= 0:
            return out
        # Collate may have padded to max(K_x, K_y); crop back to native width.
        if out.shape[1] > width:
            return out[:, :width]
        if out.shape[1] < width:
            pad = out.new_zeros(out.shape[0], width - out.shape[1], out.shape[2])
            return torch.cat([out, pad], dim=1)
        return out

    def _default_attr_norm(
        self,
        backbone: nn.Module,
        batch: int,
        t_lat: int,
    ) -> Optional[torch.Tensor]:
        """Neutral schema-width attr_norm for Fader decode (demos / fallbacks).

        Zero in [-1, 1] matches missing-slot fill in assemble_*; used when
        callers omit conditioning (val nn~ blocks, identity without ret attrs).
        """
        from .backbone import backbone_num_attributes

        n = int(backbone_num_attributes(backbone) or 0)
        if n <= 0:
            return None
        return torch.zeros(batch, n, t_lat, device=self.device)

    def _assemble_xy_conds(
        self,
        attr_x: Optional[torch.Tensor],
        batch: int,
        t_lat: int,
    ):
        """Forward c_Y and return c_X for an X→Y→X path."""
        c_y = assemble_target_conditioning(
            target=self.attr_info_y,
            source=self.attr_info_x,
            source_attr_raw=attr_x,
            target_backbone=self.backbone_y,
            batch=batch,
            t_lat=t_lat,
            device=self.device,
            swap_prob=self.swap_prob,
        )
        if self.attr_info_x.num_attributes > 0:
            c_x_ret = assemble_return_conditioning(
                source=self.attr_info_x,
                source_attr_raw=attr_x,
                source_backbone=self.backbone_x,
                batch=batch,
                t_lat=t_lat,
                device=self.device,
            )
        else:
            c_x_ret = assemble_return_conditioning(
                source=self.attr_info_x,
                source_attr_raw=None,
                source_backbone=self.backbone_x,
                batch=batch,
                t_lat=t_lat,
                device=self.device,
            )
        return c_y, c_x_ret

    def _assemble_yx_conds(
        self,
        attr_y: Optional[torch.Tensor],
        batch: int,
        t_lat: int,
    ):
        """Forward c_X and return c_Y for a Y→X→Y path."""
        c_x = assemble_target_conditioning(
            target=self.attr_info_x,
            source=self.attr_info_y,
            source_attr_raw=attr_y,
            target_backbone=self.backbone_x,
            batch=batch,
            t_lat=t_lat,
            device=self.device,
            swap_prob=self.swap_prob,
        )
        if self.attr_info_y.num_attributes > 0:
            c_y_ret = assemble_return_conditioning(
                source=self.attr_info_y,
                source_attr_raw=attr_y,
                source_backbone=self.backbone_y,
                batch=batch,
                t_lat=t_lat,
                device=self.device,
            )
        else:
            c_y_ret = assemble_return_conditioning(
                source=self.attr_info_y,
                source_attr_raw=None,
                source_backbone=self.backbone_y,
                batch=batch,
                t_lat=t_lat,
                device=self.device,
            )
        return c_x, c_y_ret

    def _forward_batch(
        self,
        x_raw: torch.Tensor,
        x_mask: torch.Tensor,
        y_mask: torch.Tensor,
        *,
        decode: Optional[bool] = None,
        attr_raw: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        if decode is None:
            decode = True
        zero_idx = torch.zeros(0, dtype=torch.long, device=self.device)
        outputs: Dict[str, Any] = {
            "attr_cls_y_fwd": None,
            "attr_cls_y_true": None,
            "attr_cls_x_fwd": None,
            "attr_cls_x_true": None,
        }

        if x_mask.any():
            x_samples = x_raw[x_mask]
            attr_x = self._slice_attrs(
                attr_raw,
                x_mask,
                width=self._attr_slice_width(self.attr_info_x, self.backbone_x),
            )
            z_x, x_mb = self._encode_latent(self.backbone_x, x_samples)
            t_lat = z_x.shape[-1]
            c_y_fwd, c_x_ret = self._assemble_xy_conds(
                attr_x, x_samples.shape[0], t_lat)
            outputs["attr_cls_y_fwd"] = c_y_fwd.attr_cls
            outputs["attr_cls_x_true"] = c_x_ret.attr_cls
            outputs["attr_norm_y_fwd"] = c_y_fwd.attr_norm
            outputs["attr_norm_x_ret"] = c_x_ret.attr_norm
            if self.canonicalizer_type == "waveform":
                y_fake, y_fake_mb, z_xy = self._forward_g_xy(
                    x_samples, attr_norm_y=c_y_fwd.attr_norm)
                x_cycle, x_cycle_mb, z_x_cycle_ae = self._forward_g_yx(
                    y_fake, attr_norm_x=c_x_ret.attr_norm)
                z_x_cycle = (
                    self._apply_warp(
                        self.warp_yx, self._apply_warp(self.warp_xy, z_x))
                    if self.use_latent_cycle else z_x[:0]
                )
            elif not decode:
                z_xy = self._apply_warp(self.warp_xy, z_x)
                z_x_cycle = (
                    self._apply_warp(self.warp_yx, z_xy)
                    if self._latent_cycle_active else z_x[:0]
                )
                empty = x_samples[:0]
                y_fake, y_fake_mb = empty, empty
                x_cycle, x_cycle_mb = empty, empty
            else:
                y_fake, y_fake_mb, z_xy = self._forward_g_xy(
                    x_samples, attr_norm_y=c_y_fwd.attr_norm)
                if self._needs_waveform_roundtrip():
                    x_cycle, x_cycle_mb, z_x_cycle_ae = self._forward_g_yx(
                        y_fake, attr_norm_x=c_x_ret.attr_norm)
                else:
                    z_direct = self._apply_warp(self.warp_yx, z_xy)
                    x_cycle, x_cycle_mb = self._decode(
                        self.backbone_x, z_direct, attr_norm=c_x_ret.attr_norm)
                    x_cycle = self._align_waveforms(x_samples, x_cycle)
                    z_x_cycle_ae = z_direct
                if self.use_latent_cycle_roundtrip:
                    z_x_cycle = z_x_cycle_ae
                elif self.use_latent_cycle_direct:
                    z_x_cycle = self._apply_warp(self.warp_yx, z_xy)
                else:
                    z_x_cycle = z_x[:0]
            outputs.update({
                "x": x_samples,
                "x_mb": x_mb,
                "y_fake": y_fake,
                "y_fake_mb": y_fake_mb,
                "x_cycle": x_cycle,
                "x_cycle_mb": x_cycle_mb,
                "z_x": z_x,
                "z_xy": z_xy,
                "z_x_cycle": z_x_cycle,
                "x_idx": torch.where(x_mask)[0],
            })
        else:
            empty = x_raw[:0]
            outputs.update({
                "x": empty,
                "x_mb": empty,
                "y_fake": empty,
                "y_fake_mb": empty,
                "x_cycle": empty,
                "x_cycle_mb": empty,
                "z_x": empty,
                "z_xy": empty,
                "z_x_cycle": empty,
                "x_idx": zero_idx,
            })

        if y_mask.any():
            y_samples = x_raw[y_mask]
            attr_y = self._slice_attrs(
                attr_raw,
                y_mask,
                width=self._attr_slice_width(self.attr_info_y, self.backbone_y),
            )
            z_y, y_mb = self._encode_latent(self.backbone_y, y_samples)
            t_lat = z_y.shape[-1]
            c_x_fwd, c_y_ret = self._assemble_yx_conds(
                attr_y, y_samples.shape[0], t_lat)
            outputs["attr_cls_x_fwd"] = c_x_fwd.attr_cls
            outputs["attr_cls_y_true"] = c_y_ret.attr_cls
            outputs["attr_norm_x_fwd"] = c_x_fwd.attr_norm
            outputs["attr_norm_y_ret"] = c_y_ret.attr_norm
            if self.attr_info_x.num_attributes > 0 and attr_y is not None:
                # X-true unused for Y samples; keep for symmetry / logging
                pass
            if self.canonicalizer_type == "waveform":
                x_fake, x_fake_mb, z_yx = self._forward_g_yx(
                    y_samples, attr_norm_x=c_x_fwd.attr_norm)
                y_cycle, y_cycle_mb, z_y_cycle_ae = self._forward_g_xy(
                    x_fake, attr_norm_y=c_y_ret.attr_norm)
                z_y_cycle = (
                    self._apply_warp(
                        self.warp_xy, self._apply_warp(self.warp_yx, z_y))
                    if self.use_latent_cycle else z_y[:0]
                )
            elif not decode:
                z_yx = self._apply_warp(self.warp_yx, z_y)
                z_y_cycle = (
                    self._apply_warp(self.warp_xy, z_yx)
                    if self._latent_cycle_active else z_y[:0]
                )
                empty = y_samples[:0]
                x_fake, x_fake_mb = empty, empty
                y_cycle, y_cycle_mb = empty, empty
            else:
                x_fake, x_fake_mb, z_yx = self._forward_g_yx(
                    y_samples, attr_norm_x=c_x_fwd.attr_norm)
                if self._needs_waveform_roundtrip():
                    y_cycle, y_cycle_mb, z_y_cycle_ae = self._forward_g_xy(
                        x_fake, attr_norm_y=c_y_ret.attr_norm)
                else:
                    z_direct = self._apply_warp(self.warp_xy, z_yx)
                    y_cycle, y_cycle_mb = self._decode(
                        self.backbone_y, z_direct, attr_norm=c_y_ret.attr_norm)
                    y_cycle = self._align_waveforms(y_samples, y_cycle)
                    z_y_cycle_ae = z_direct
                if self.use_latent_cycle_roundtrip:
                    z_y_cycle = z_y_cycle_ae
                elif self.use_latent_cycle_direct:
                    z_y_cycle = self._apply_warp(self.warp_xy, z_yx)
                else:
                    z_y_cycle = z_y[:0]
            outputs.update({
                "y": y_samples,
                "y_mb": y_mb,
                "x_fake": x_fake,
                "x_fake_mb": x_fake_mb,
                "y_cycle": y_cycle,
                "y_cycle_mb": y_cycle_mb,
                "z_y": z_y,
                "z_yx": z_yx,
                "z_y_cycle": z_y_cycle,
                "y_idx": torch.where(y_mask)[0],
            })
        else:
            empty = x_raw[:0]
            outputs.update({
                "y": empty,
                "y_mb": empty,
                "x_fake": empty,
                "x_fake_mb": empty,
                "y_cycle": empty,
                "y_cycle_mb": empty,
                "z_y": empty,
                "z_yx": empty,
                "z_y_cycle": empty,
                "y_idx": zero_idx,
            })

        return outputs

    def _latent_cycle_loss(
        self,
        z: torch.Tensor,
        z_cycle: torch.Tensor,
    ) -> torch.Tensor:
        """L1 cycle in latent space: ``‖z − W_rev(W_fwd(z))‖₁`` (no re-encode)."""
        if z.numel() == 0 or z_cycle.numel() == 0:
            return torch.tensor(0.0, device=self.device)
        t = min(z.shape[-1], z_cycle.shape[-1])
        return torch.mean(torch.abs(z[..., :t] - z_cycle[..., :t]))

    def _waveform_cycle_bundle(
        self,
        backbone: nn.Module,
        target_raw: torch.Tensor,
        recon_raw: torch.Tensor,
        target_mb: torch.Tensor,
        recon_mb: torch.Tensor,
        n_frames: int,
        *,
        enabled: Optional[bool] = None,
    ) -> torch.Tensor:
        if enabled is None:
            enabled = self.use_audio_cycle or self.audio_cycle_factor > 0.0
        if not enabled:
            return torch.tensor(0.0, device=self.device)
        stft, rms = self._cycle_loss(
            backbone, target_raw, recon_raw, target_mb, recon_mb, n_frames)
        return self._weighted_cycle(stft, rms)

    def _waveform_cycle_weight(self) -> float:
        """Effective weight for the single STFT+RMS term ``L_audio_cycle``.

        Audio/joint: ``λ_audio_cycle`` from the start.
        Track A (latent + ``audio_cycle_start_step``): ``λ_audio_cycle × audio_cycle_factor``.
        """
        if self.use_audio_cycle:
            return self.lambda_audio_cycle
        return self.lambda_audio_cycle * float(self.audio_cycle_factor)

    def _identity_losses(
        self,
        fwd: Dict[str, torch.Tensor],
        x_mask: torch.Tensor,
        y_mask: torch.Tensor,
    ) -> torch.Tensor:
        zero = torch.tensor(0.0, device=self.device)
        if self.lambda_identity <= 0.0:
            return zero

        # Latent-only critics: identity in z-space. Otherwise audio identity.
        if (
            self.use_latent_disc
            and not self.use_audio_disc
            and self.canonicalizer_type == "latent"
        ):
            loss = zero
            if y_mask.any() and fwd["z_y"].numel():
                z_y_via_x, _ = self._encode_latent(self.backbone_x, fwd["y"])
                z_y_id = self._apply_warp(self.warp_xy, z_y_via_x)
                loss = loss + self._latent_cycle_loss(fwd["z_y"], z_y_id)
            if x_mask.any() and fwd["z_x"].numel():
                z_x_via_y, _ = self._encode_latent(self.backbone_y, fwd["x"])
                z_x_id = self._apply_warp(self.warp_yx, z_x_via_y)
                loss = loss + self._latent_cycle_loss(fwd["z_x"], z_x_id)
            return loss

        loss = zero
        if y_mask.any():
            y_id, y_id_mb, _ = self._forward_g_xy(
                fwd["y"],
                attr_norm_y=fwd.get("attr_norm_y_ret"),
            )
            stft, rms = self._cycle_loss(
                self.backbone_y,
                fwd["y"],
                y_id,
                fwd["y_mb"],
                y_id_mb,
                fwd["z_yx"].shape[-1] if fwd["z_yx"].numel() else 1,
            )
            loss = loss + self._weighted_cycle(stft, rms)
        if x_mask.any():
            x_id, x_id_mb, _ = self._forward_g_yx(
                fwd["x"],
                attr_norm_x=fwd.get("attr_norm_x_ret"),
            )
            stft, rms = self._cycle_loss(
                self.backbone_x,
                fwd["x"],
                x_id,
                fwd["x_mb"],
                x_id_mb,
                fwd["z_xy"].shape[-1] if fwd["z_xy"].numel() else 1,
            )
            loss = loss + self._weighted_cycle(stft, rms)
        return loss

    def _gan_pairs(
        self,
        fwd: Dict[str, torch.Tensor],
        *,
        detach: bool,
    ) -> Tuple[
        List[List[torch.Tensor]],
        List[List[torch.Tensor]],
        List[List[torch.Tensor]],
        List[List[torch.Tensor]],
    ]:
        """Audio heads of D_Y / D_X: real waveform vs fake transfer."""
        feat_real_y, feat_fake_y = self._disc_features(
            self.disc_y, fwd["y"], fwd["y_fake"], detach=detach)
        feat_real_x, feat_fake_x = self._disc_features(
            self.disc_x, fwd["x"], fwd["x_fake"], detach=detach)
        return feat_real_y, feat_fake_y, feat_real_x, feat_fake_x

    def _latent_gan_pairs(
        self,
        fwd: Dict[str, torch.Tensor],
        *,
        detach: bool,
    ) -> Tuple[
        List[List[torch.Tensor]],
        List[List[torch.Tensor]],
        List[List[torch.Tensor]],
        List[List[torch.Tensor]],
    ]:
        """Latent heads of D_Y / D_X: Enc(real) vs post-warp z."""
        feat_real_y, feat_fake_y = self._disc_features(
            self.disc_latent_y, fwd["z_y"], fwd["z_xy"], detach=detach)
        feat_real_x, feat_fake_x = self._disc_features(
            self.disc_latent_x, fwd["z_x"], fwd["z_yx"], detach=detach)
        return feat_real_y, feat_fake_y, feat_real_x, feat_fake_x

    def _update_latent_var_refs(
        self,
        x_raw: torch.Tensor,
        x_mask: torch.Tensor,
        y_mask: torch.Tensor,
    ) -> None:
        if not self.spread_active:
            return
        with torch.no_grad():
            if x_mask.any():
                z_x, _ = self._encode_latent(self.backbone_x, x_raw[x_mask])
                batch_var = latent_per_channel_variance(z_x)
                if self.latent_var_ref_x is None or not self.latent_spread_use_ema_ref:
                    self.latent_var_ref_x = batch_var.detach()
                else:
                    # Refs are saved on CPU; Lightning may load them before the
                    # module is moved to GPU, so align device on every update.
                    d = self.latent_spread_ema_decay
                    ref = self.latent_var_ref_x.to(device=batch_var.device, dtype=batch_var.dtype)
                    self.latent_var_ref_x = d * ref + (1 - d) * batch_var
            if y_mask.any():
                z_y, _ = self._encode_latent(self.backbone_y, x_raw[y_mask])
                batch_var = latent_per_channel_variance(z_y)
                if self.latent_var_ref_y is None or not self.latent_spread_use_ema_ref:
                    self.latent_var_ref_y = batch_var.detach()
                else:
                    d = self.latent_spread_ema_decay
                    ref = self.latent_var_ref_y.to(device=batch_var.device, dtype=batch_var.dtype)
                    self.latent_var_ref_y = d * ref + (1 - d) * batch_var

    def _latent_spread_loss(self, fwd: Dict[str, torch.Tensor]) -> torch.Tensor:
        zero = torch.tensor(0.0, device=self.device)
        if not self.spread_active or self.spread_factor <= 0.0:
            return zero
        loss = zero
        if fwd["z_xy"].numel() and self.latent_var_ref_y is not None:
            ref_y = self.latent_var_ref_y.to(
                device=fwd["z_xy"].device, dtype=fwd["z_xy"].dtype)
            loss = loss + self.latent_spread_fn(fwd["z_xy"], ref_y)
        if fwd["z_yx"].numel() and self.latent_var_ref_x is not None:
            ref_x = self.latent_var_ref_x.to(
                device=fwd["z_yx"].device, dtype=fwd["z_yx"].dtype)
            loss = loss + self.latent_spread_fn(fwd["z_yx"], ref_x)
        return loss

    def _inv_loss_for_domain(
        self,
        backbone: nn.Module,
        z_post_warp: torch.Tensor,
        attr_info: DomainAttrInfo,
    ) -> torch.Tensor:
        zero = torch.tensor(0.0, device=self.device)
        if attr_info.num_attributes == 0 or z_post_warp.numel() == 0:
            return zero
        lat_dis = getattr(backbone, "latent_discriminator", None)
        if lat_dis is None:
            raise RuntimeError(
                "Conditional domain requires frozen latent_discriminator (C_D) "
                "on the Fader backbone for L_inv"
            )
        preds = lat_dis(z_post_warp)
        # Joint Fader: C has |schema| heads; L_inv only on target-native attrs.
        heads = native_head_indices(backbone, attr_info)
        schema_n = len(getattr(backbone, "attribute_names", []) or [])
        if schema_n > 0 and heads != list(range(schema_n)):
            return ce_to_uniform_on_heads(preds, heads)
        return ce_to_uniform(preds)

    def _acgan_d_class_loss(
        self,
        disc: Optional[nn.Module],
        feat_real: List[List[torch.Tensor]],
        attr_cls_true: Optional[torch.Tensor],
    ) -> torch.Tensor:
        zero = torch.tensor(0.0, device=self.device)
        if disc is None or attr_cls_true is None:
            return zero
        logits = getattr(disc, "class_logits", lambda _f: None)(feat_real)
        if not logits:
            return zero
        return acgan_classification_loss(logits, attr_cls_true)

    def _acgan_g_class_loss(
        self,
        disc: Optional[nn.Module],
        feat_fake: List[List[torch.Tensor]],
        attr_cls_used: Optional[torch.Tensor],
    ) -> torch.Tensor:
        zero = torch.tensor(0.0, device=self.device)
        if disc is None or attr_cls_used is None:
            return zero
        logits = getattr(disc, "class_logits", lambda _f: None)(feat_fake)
        if not logits:
            return zero
        return acgan_classification_loss(logits, attr_cls_used)

    def _feature_matching_maybe_class(
        self,
        feat_real: List[List[torch.Tensor]],
        feat_fake: List[List[torch.Tensor]],
        cls_real: Optional[torch.Tensor],
        cls_fake: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """FM; if class labels present, match fakes to same-class reals when possible.

        Per shared first-attr class, compare each fake to the mean real of that
        class (broadcast-safe). Falls back to unconditional FM when labels are
        missing or no class overlaps — never pairs unequal batch dims.
        """
        def _fm(
            real: List[List[torch.Tensor]],
            fake: List[List[torch.Tensor]],
        ) -> torch.Tensor:
            """FM with unequal-B safety: match fakes to mean real when needed."""
            n_r = real[0][-1].shape[0]
            n_f = fake[0][-1].shape[0]
            if n_r != n_f:
                real = [
                    [layer.mean(dim=0, keepdim=True) for layer in scale]
                    for scale in real
                ]
            return feature_matching_loss(
                real,
                fake,
                num_skipped_features=self.num_skipped_features,
            )

        if (
            cls_real is None
            or cls_fake is None
            or cls_real.numel() == 0
            or cls_fake.numel() == 0
            or feat_real[0][-1].shape[0] != cls_real.shape[0]
            or feat_fake[0][-1].shape[0] != cls_fake.shape[0]
        ):
            return _fm(feat_real, feat_fake)

        real_ids = cls_real[:, 0, 0].long()
        fake_ids = cls_fake[:, 0, 0].long()
        losses: List[torch.Tensor] = []
        for c in fake_ids.unique().tolist():
            r_mask = real_ids == int(c)
            f_mask = fake_ids == int(c)
            if not bool(r_mask.any()) or not bool(f_mask.any()):
                continue
            # Mean real of class c → (1, …); broadcasts against all fakes of c.
            feat_r = [
                [layer[r_mask].mean(dim=0, keepdim=True) for layer in scale]
                for scale in feat_real
            ]
            feat_f = [[layer[f_mask] for layer in scale] for scale in feat_fake]
            losses.append(_fm(feat_r, feat_f))
        if not losses:
            return _fm(feat_real, feat_fake)
        return sum(losses) / len(losses)

    @torch.no_grad()
    def _batch_raw_losses(
        self,
        batch,
        *,
        include_adversarial: bool = False,
    ) -> Dict[str, Optional[float]]:
        x_raw, attr_raw, domain = self._parse_batch(batch)
        x_raw = x_raw.to(self.device)
        if attr_raw is not None:
            attr_raw = attr_raw.to(self.device)
        y_mask, x_mask = self._domain_masks(domain)
        fwd = self._forward_batch(
            x_raw,
            x_mask,
            y_mask,
            decode=self._needs_train_decode(),
            attr_raw=attr_raw,
        )

        out: Dict[str, Optional[float]] = {
            "cycle_x": None,
            "cycle_y": None,
            "latent_cycle_x": None,
            "latent_cycle_y": None,
            "gan_y": None,
            "gan_x": None,
            "fm_y": None,
            "fm_x": None,
            "latent_gan_y": None,
            "latent_gan_x": None,
            "latent_fm_y": None,
            "latent_fm_x": None,
            "spread": None,
        }

        wave_for_cal = self.use_audio_cycle or self.audio_cycle_delayed
        if x_mask.any():
            if wave_for_cal and fwd["x_cycle"].numel():
                stft, rms = self._cycle_loss(
                    self.backbone_x,
                    fwd["x"],
                    fwd["x_cycle"],
                    fwd["x_mb"],
                    fwd["x_cycle_mb"],
                    fwd["z_xy"].shape[-1],
                )
                out["cycle_x"] = float((stft + rms).detach().cpu())
            if self._latent_cycle_active and fwd["z_x_cycle"].numel():
                out["latent_cycle_x"] = float(
                    self._latent_cycle_loss(fwd["z_x"], fwd["z_x_cycle"]).detach().cpu())

        if y_mask.any():
            if wave_for_cal and fwd["y_cycle"].numel():
                stft, rms = self._cycle_loss(
                    self.backbone_y,
                    fwd["y"],
                    fwd["y_cycle"],
                    fwd["y_mb"],
                    fwd["y_cycle_mb"],
                    fwd["z_yx"].shape[-1],
                )
                out["cycle_y"] = float((stft + rms).detach().cpu())
            if self._latent_cycle_active and fwd["z_y_cycle"].numel():
                out["latent_cycle_y"] = float(
                    self._latent_cycle_loss(fwd["z_y"], fwd["z_y_cycle"]).detach().cpu())

        if (
            include_adversarial
            and self.use_audio_disc
            and self.disc_y is not None
            and x_mask.any()
            and y_mask.any()
        ):
            feat_real_y, feat_fake_y, feat_real_x, feat_fake_x = self._gan_pairs(
                fwd, detach=True)
            out["gan_y"] = float(audio_gan_g(feat_fake_y, self.gan_loss_fn).detach().cpu())
            out["gan_x"] = float(audio_gan_g(feat_fake_x, self.gan_loss_fn).detach().cpu())
            out["fm_y"] = float(feature_matching_loss(
                feat_real_y, feat_fake_y,
                num_skipped_features=self.num_skipped_features).detach().cpu())
            out["fm_x"] = float(feature_matching_loss(
                feat_real_x, feat_fake_x,
                num_skipped_features=self.num_skipped_features).detach().cpu())

        if (
            include_adversarial
            and self.use_latent_disc
            and x_mask.any()
            and y_mask.any()
        ):
            lr_y, lf_y, lr_x, lf_x = self._latent_gan_pairs(fwd, detach=True)
            out["latent_gan_y"] = float(
                audio_gan_g(lf_y, self.gan_loss_fn).detach().cpu())
            out["latent_gan_x"] = float(
                audio_gan_g(lf_x, self.gan_loss_fn).detach().cpu())
            out["latent_fm_y"] = float(feature_matching_loss(
                lr_y, lf_y,
                num_skipped_features=self.num_skipped_features).detach().cpu())
            out["latent_fm_x"] = float(feature_matching_loss(
                lr_x, lf_x,
                num_skipped_features=self.num_skipped_features).detach().cpu())

        if self.spread_active and fwd["z_xy"].numel() and self.latent_var_ref_y is not None:
            ref_y = self.latent_var_ref_y.to(
                device=fwd["z_xy"].device, dtype=fwd["z_xy"].dtype)
            out["spread"] = float(
                self.latent_spread_fn(fwd["z_xy"], ref_y).detach().cpu())

        return out

    @torch.no_grad()
    def calibrate_loss_scales_from_loader(
        self,
        dataloader: Iterable,
        max_batches: Optional[int] = None,
    ) -> Dict[str, float]:
        if max_batches is None:
            max_batches = self.calibration_batches
        max_batches = max(1, max_batches)

        buckets: Dict[str, List[float]] = {
            "cycle_x": [],
            "cycle_y": [],
            "latent_cycle_x": [],
            "latent_cycle_y": [],
            "gan_y": [],
            "gan_x": [],
            "fm_y": [],
            "fm_x": [],
            "latent_gan_y": [],
            "latent_gan_x": [],
            "latent_fm_y": [],
            "latent_fm_x": [],
            "spread": [],
        }
        for batch_idx, batch in enumerate(dataloader):
            if batch_idx >= max_batches:
                break
            raw = self._batch_raw_losses(batch, include_adversarial=True)
            for key, value in raw.items():
                if value is not None and key in buckets:
                    buckets[key].append(value)

        scales: Dict[str, float] = {
            "stft_loss_scale": self.stft_loss_scale,
            "rms_loss_scale": self.rms_loss_scale,
            "gan_loss_scale": self.gan_loss_scale,
            "fm_loss_scale": self.fm_loss_scale,
            "latent_gan_loss_scale": self.latent_gan_loss_scale,
            "latent_fm_loss_scale": self.latent_fm_loss_scale,
            "latent_spread_scale": self.latent_spread_scale,
            "latent_cycle_loss_scale": self.latent_cycle_loss_scale,
        }

        cycle_vals = buckets["cycle_x"] + buckets["cycle_y"]
        if cycle_vals:
            mean_cycle = sum(cycle_vals) / len(cycle_vals)
            scales["stft_loss_scale"] = empirical_loss_scale([mean_cycle], self.loss_scale_min)
            self.stft_loss_scale = scales["stft_loss_scale"]

        lat_cycle_vals = buckets["latent_cycle_x"] + buckets["latent_cycle_y"]
        if lat_cycle_vals:
            scales["latent_cycle_loss_scale"] = empirical_loss_scale(
                lat_cycle_vals, self.loss_scale_min)
            self.latent_cycle_loss_scale = scales["latent_cycle_loss_scale"]

        gan_vals = [v for v in buckets["gan_y"] + buckets["gan_x"] if v is not None]
        if gan_vals:
            scales["gan_loss_scale"] = empirical_adversarial_loss_scale(
                gan_vals, self.gan_loss_scale, self.loss_scale_min)
            self.gan_loss_scale = scales["gan_loss_scale"]

        fm_vals = buckets["fm_y"] + buckets["fm_x"]
        if fm_vals:
            scales["fm_loss_scale"] = empirical_adversarial_loss_scale(
                fm_vals, self.fm_loss_scale, self.loss_scale_min)
            self.fm_loss_scale = scales["fm_loss_scale"]

        lat_gan_vals = buckets["latent_gan_y"] + buckets["latent_gan_x"]
        if lat_gan_vals:
            scales["latent_gan_loss_scale"] = empirical_adversarial_loss_scale(
                lat_gan_vals, self.latent_gan_loss_scale, self.loss_scale_min)
            self.latent_gan_loss_scale = scales["latent_gan_loss_scale"]

        lat_fm_vals = buckets["latent_fm_y"] + buckets["latent_fm_x"]
        if lat_fm_vals:
            scales["latent_fm_loss_scale"] = empirical_adversarial_loss_scale(
                lat_fm_vals, self.latent_fm_loss_scale, self.loss_scale_min)
            self.latent_fm_loss_scale = scales["latent_fm_loss_scale"]

        if buckets["spread"]:
            scales["latent_spread_scale"] = empirical_loss_scale(
                buckets["spread"], self.loss_scale_min)
            self.latent_spread_scale = scales["latent_spread_scale"]

        self.loss_scales_calibrated = True
        return scales

    def _log_train_metrics(
        self,
        *,
        loss: torch.Tensor,
        loss_cycle: torch.Tensor,
        loss_cycle_x: torch.Tensor,
        loss_cycle_y: torch.Tensor,
        loss_latent_cycle: torch.Tensor,
        loss_adv: torch.Tensor,
        loss_fm: torch.Tensor,
        loss_latent_adv: torch.Tensor,
        loss_latent_fm: torch.Tensor,
        loss_d: torch.Tensor,
        loss_spread: torch.Tensor,
        batch_size: int,
        log_disc: bool = False,
    ) -> None:
        self.log("cycle/loss", loss, prog_bar=True, batch_size=batch_size)
        self.log("cycle/cycle_norm", loss_cycle, batch_size=batch_size)
        self.log("cycle/cycle_x_norm", loss_cycle_x, batch_size=batch_size)
        self.log("cycle/cycle_y_norm", loss_cycle_y, batch_size=batch_size)
        self.log("cycle/gan_factor", float(self.gan_factor), batch_size=batch_size)
        self.log(
            "cycle/audio_cycle_factor",
            float(self.audio_cycle_factor),
            batch_size=batch_size,
        )
        self.log("cycle/cycle_warmed_up", float(self.cycle_warmed_up), batch_size=batch_size)
        if self.use_audio_cycle or self.audio_cycle_factor > 0.0:
            self.log("cycle/audio_cycle_norm", loss_cycle, batch_size=batch_size)
        if self._latent_cycle_active:
            self.log("cycle/latent_cycle_norm", loss_latent_cycle, batch_size=batch_size)
        if self.gan_factor > 0.0:
            if self.use_audio_disc:
                self.log("cycle/adv_norm", loss_adv, batch_size=batch_size)
                self.log("cycle/audio_fm_norm", loss_fm, batch_size=batch_size)
                self.log("cycle/fm_norm", loss_fm, batch_size=batch_size)  # alias
            if self.use_latent_disc:
                self.log("cycle/latent_adv_norm", loss_latent_adv, batch_size=batch_size)
                self.log("cycle/latent_fm_norm", loss_latent_fm, batch_size=batch_size)
        if log_disc:
            self.log("cycle/disc_loss", loss_d, batch_size=batch_size)
        if self.spread_active and loss_spread.requires_grad:
            self.log("cycle/spread_norm", loss_spread, batch_size=batch_size)
        self.log("cycle/inv_factor", float(self.inv_factor), batch_size=batch_size)

    def training_step(self, batch, batch_idx):
        warp_opt, disc_opt = self._optimizers()
        self._set_backbone_train_mode()

        x_raw, attr_raw, domain = self._parse_batch(batch)
        x_raw = x_raw.to(self.device)
        if attr_raw is not None:
            attr_raw = attr_raw.to(self.device)
        batch_size = x_raw.size(0)
        y_mask, x_mask = self._domain_masks(domain)

        self._update_latent_var_refs(x_raw, x_mask, y_mask)
        fwd = self._forward_batch(
            x_raw,
            x_mask,
            y_mask,
            decode=self._needs_train_decode(),
            attr_raw=attr_raw,
        )

        zero = torch.tensor(0.0, device=self.device)
        loss_cycle_x = zero
        loss_cycle_y = zero
        loss_latent_cycle = zero
        wave_enabled = self._waveform_cycle_weight() > 0.0

        if x_mask.any():
            loss_cycle_x = self._waveform_cycle_bundle(
                self.backbone_x,
                fwd["x"],
                fwd["x_cycle"],
                fwd["x_mb"],
                fwd["x_cycle_mb"],
                fwd["z_xy"].shape[-1],
                enabled=wave_enabled,
            )
            if self._latent_cycle_active:
                loss_latent_cycle = loss_latent_cycle + normalize_loss(
                    self._latent_cycle_loss(fwd["z_x"], fwd["z_x_cycle"]),
                    self.latent_cycle_loss_scale,
                )
            # Stratified Case B diagnostic (first Y attr)
            cls_fwd = fwd.get("attr_cls_y_fwd")
            if cls_fwd is not None and self.attr_info_y.num_attributes > 0:
                class_id = int(cls_fwd[0, 0, 0].item())
                self.log(
                    f"cycle/cycle_x_class_{class_id}",
                    loss_cycle_x,
                    batch_size=batch_size,
                )

        if y_mask.any():
            loss_cycle_y = self._waveform_cycle_bundle(
                self.backbone_y,
                fwd["y"],
                fwd["y_cycle"],
                fwd["y_mb"],
                fwd["y_cycle_mb"],
                fwd["z_yx"].shape[-1],
                enabled=wave_enabled,
            )
            if self._latent_cycle_active:
                loss_latent_cycle = loss_latent_cycle + normalize_loss(
                    self._latent_cycle_loss(fwd["z_y"], fwd["z_y_cycle"]),
                    self.latent_cycle_loss_scale,
                )

        loss_cycle = loss_cycle_x + loss_cycle_y
        loss_adv = zero
        loss_fm = zero
        loss_latent_adv = zero
        loss_latent_fm = zero
        loss_d = zero
        loss_spread = zero
        loss_adv_cls = zero
        loss_inv = zero

        has_both = x_mask.any() and y_mask.any()
        gan_active = self.gan_factor > 0.0 and has_both
        audio_disc_active = gan_active and self.use_audio_disc
        latent_disc_active = gan_active and self.use_latent_disc
        is_disc_step = (
            gan_active
            and disc_opt is not None
            and not (batch_idx % self.update_discriminator_every)
        )

        if is_disc_step:
            if audio_disc_active:
                feat_real_y, feat_fake_y, feat_real_x, feat_fake_x = self._gan_pairs(
                    fwd, detach=True)
                loss_d = (
                    audio_gan_d(feat_real_y, feat_fake_y, self.gan_loss_fn)
                    + audio_gan_d(feat_real_x, feat_fake_x, self.gan_loss_fn)
                )
                loss_d = loss_d + self.lambda_d_cls * (
                    self._acgan_d_class_loss(
                        self.disc_y, feat_real_y, fwd.get("attr_cls_y_true"))
                    + self._acgan_d_class_loss(
                        self.disc_x, feat_real_x, fwd.get("attr_cls_x_true"))
                )
            if latent_disc_active:
                lr_y, lf_y, lr_x, lf_x = self._latent_gan_pairs(fwd, detach=True)
                loss_d = loss_d + (
                    audio_gan_d(lr_y, lf_y, self.gan_loss_fn)
                    + audio_gan_d(lr_x, lf_x, self.gan_loss_fn)
                )
            disc_opt.zero_grad()
            self.manual_backward(loss_d)
            disc_opt.step()
            self._log_train_metrics(
                loss=loss_d,
                loss_cycle=loss_cycle,
                loss_cycle_x=loss_cycle_x,
                loss_cycle_y=loss_cycle_y,
                loss_latent_cycle=loss_latent_cycle,
                loss_adv=loss_adv,
                loss_fm=loss_fm,
                loss_latent_adv=loss_latent_adv,
                loss_latent_fm=loss_latent_fm,
                loss_d=loss_d,
                loss_spread=loss_spread,
                batch_size=batch_size,
                log_disc=True,
            )
            return loss_d

        if audio_disc_active:
            feat_real_y, feat_fake_y, feat_real_x, feat_fake_x = self._gan_pairs(
                fwd, detach=False)
            loss_gan_y = audio_gan_g(feat_fake_y, self.gan_loss_fn)
            loss_gan_x = audio_gan_g(feat_fake_x, self.gan_loss_fn)
            loss_fm_y = self._feature_matching_maybe_class(
                feat_real_y,
                feat_fake_y,
                fwd.get("attr_cls_y_true"),
                fwd.get("attr_cls_y_fwd"),
            )
            loss_fm_x = self._feature_matching_maybe_class(
                feat_real_x,
                feat_fake_x,
                fwd.get("attr_cls_x_true"),
                fwd.get("attr_cls_x_fwd"),
            )
            loss_adv = normalize_loss(
                loss_gan_y + loss_gan_x, self.gan_loss_scale)
            loss_fm = normalize_loss(loss_fm_y + loss_fm_x, self.fm_loss_scale)
            loss_adv_cls = (
                self._acgan_g_class_loss(
                    self.disc_y, feat_fake_y, fwd.get("attr_cls_y_fwd"))
                + self._acgan_g_class_loss(
                    self.disc_x, feat_fake_x, fwd.get("attr_cls_x_fwd"))
            )

        if latent_disc_active:
            lr_y, lf_y, lr_x, lf_x = self._latent_gan_pairs(fwd, detach=False)
            loss_latent_adv = normalize_loss(
                audio_gan_g(lf_y, self.gan_loss_fn)
                + audio_gan_g(lf_x, self.gan_loss_fn),
                self.latent_gan_loss_scale,
            )
            loss_latent_fm = normalize_loss(
                feature_matching_loss(
                    lr_y, lf_y, num_skipped_features=self.num_skipped_features)
                + feature_matching_loss(
                    lr_x, lf_x, num_skipped_features=self.num_skipped_features),
                self.latent_fm_loss_scale,
            )

        if self.spread_active and self.spread_factor > 0.0:
            loss_spread_raw = self._latent_spread_loss(fwd)
            loss_spread = normalize_loss(loss_spread_raw, self.latent_spread_scale)

        if self.inv_factor > 0.0 and self.lambda_inv > 0.0:
            if fwd["z_xy"].numel():
                loss_inv = loss_inv + self._inv_loss_for_domain(
                    self.backbone_y, fwd["z_xy"], self.attr_info_y)
            if fwd["z_yx"].numel():
                loss_inv = loss_inv + self._inv_loss_for_domain(
                    self.backbone_x, fwd["z_yx"], self.attr_info_x)

        loss_identity = self._identity_losses(fwd, x_mask, y_mask)
        wave_lambda = self._waveform_cycle_weight()

        loss = (
            wave_lambda * loss_cycle
            + self.lambda_latent_cycle * loss_latent_cycle
            + self.gan_factor * self.lambda_audio_gan * loss_adv
            + self.gan_factor * self.lambda_audio_fm * loss_fm
            + self.gan_factor * self.lambda_adv_cls * loss_adv_cls
            + self.gan_factor * self.lambda_latent_gan * loss_latent_adv
            + self.gan_factor * self.lambda_latent_fm * loss_latent_fm
            + self.inv_factor * self.lambda_inv * loss_inv
            + self.lambda_identity * loss_identity
            + self.spread_factor * self.lambda_spread * loss_spread
        )
        if self.gan_factor > 0.0 and self.conditional_active:
            self.log("cycle/adv_cls", loss_adv_cls, batch_size=batch_size)
        if self.inv_factor > 0.0:
            self.log("cycle/inv", loss_inv, batch_size=batch_size)

        warp_opt.zero_grad()
        if loss.requires_grad:
            self.manual_backward(loss)
            warp_opt.step()

        self._log_train_metrics(
            loss=loss,
            loss_cycle=loss_cycle,
            loss_cycle_x=loss_cycle_x,
            loss_cycle_y=loss_cycle_y,
            loss_latent_cycle=loss_latent_cycle,
            loss_adv=loss_adv,
            loss_fm=loss_fm,
            loss_latent_adv=loss_latent_adv,
            loss_latent_fm=loss_latent_fm,
            loss_d=loss_d,
            loss_spread=loss_spread,
            batch_size=batch_size,
        )
        return loss

    def validation_step(self, batch, batch_idx):
        self.backbone_x.eval()
        self.backbone_y.eval()
        x_raw, attr_raw, domain = self._parse_batch(batch)
        x_raw = x_raw.to(self.device)
        if attr_raw is not None:
            attr_raw = attr_raw.to(self.device)
        batch_size = x_raw.size(0)
        y_mask, x_mask = self._domain_masks(domain)

        with torch.no_grad():
            fwd = self._forward_batch(
                x_raw, x_mask, y_mask, decode=True, attr_raw=attr_raw)

            if x_mask.any():
                if (self.use_audio_cycle or self.audio_cycle_delayed) and fwd[
                    "x_cycle"
                ].numel():
                    self.log(
                        "val/cycle_x",
                        self._waveform_cycle_bundle(
                            self.backbone_x,
                            fwd["x"],
                            fwd["x_cycle"],
                            fwd["x_mb"],
                            fwd["x_cycle_mb"],
                            fwd["z_xy"].shape[-1],
                            enabled=True,
                        ),
                        on_step=False,
                        on_epoch=True,
                        prog_bar=True,
                        sync_dist=True,
                        batch_size=batch_size,
                    )
                if self._latent_cycle_active and fwd["z_x_cycle"].numel():
                    self.log(
                        "val/latent_cycle_x",
                        normalize_loss(
                            self._latent_cycle_loss(fwd["z_x"], fwd["z_x_cycle"]),
                            self.latent_cycle_loss_scale,
                        ),
                        on_step=False,
                        on_epoch=True,
                        prog_bar=True,
                        sync_dist=True,
                        batch_size=batch_size,
                    )
                if (
                    self.use_audio_disc
                    and self.disc_y is not None
                    and fwd["y_fake"].shape[0] > 0
                ):
                    self.log(
                        "val/disc_y_fake",
                        mean_fake_logit(self.disc_y(fwd["y_fake"])),
                        on_step=False,
                        on_epoch=True,
                        sync_dist=True,
                        batch_size=batch_size,
                    )
                if (
                    self.use_latent_disc
                    and self.disc_latent_y is not None
                    and fwd["z_xy"].shape[0] > 0
                ):
                    self.log(
                        "val/disc_latent_y_fake",
                        mean_fake_logit(self.disc_latent_y(fwd["z_xy"])),
                        on_step=False,
                        on_epoch=True,
                        sync_dist=True,
                        batch_size=batch_size,
                    )

            if y_mask.any():
                if (self.use_audio_cycle or self.audio_cycle_delayed) and fwd[
                    "y_cycle"
                ].numel():
                    self.log(
                        "val/cycle_y",
                        self._waveform_cycle_bundle(
                            self.backbone_y,
                            fwd["y"],
                            fwd["y_cycle"],
                            fwd["y_mb"],
                            fwd["y_cycle_mb"],
                            fwd["z_yx"].shape[-1],
                            enabled=True,
                        ),
                        on_step=False,
                        on_epoch=True,
                        prog_bar=True,
                        sync_dist=True,
                        batch_size=batch_size,
                    )
                if self._latent_cycle_active and fwd["z_y_cycle"].numel():
                    self.log(
                        "val/latent_cycle_y",
                        normalize_loss(
                            self._latent_cycle_loss(fwd["z_y"], fwd["z_y_cycle"]),
                            self.latent_cycle_loss_scale,
                        ),
                        on_step=False,
                        on_epoch=True,
                        prog_bar=True,
                        sync_dist=True,
                        batch_size=batch_size,
                    )
                if (
                    self.use_audio_disc
                    and self.disc_x is not None
                    and fwd["x_fake"].shape[0] > 0
                ):
                    self.log(
                        "val/disc_x_fake",
                        mean_fake_logit(self.disc_x(fwd["x_fake"])),
                        on_step=False,
                        on_epoch=True,
                        sync_dist=True,
                        batch_size=batch_size,
                    )
                if (
                    self.use_latent_disc
                    and self.disc_latent_x is not None
                    and fwd["z_yx"].shape[0] > 0
                ):
                    self.log(
                        "val/disc_latent_x_fake",
                        mean_fake_logit(self.disc_latent_x(fwd["z_yx"])),
                        on_step=False,
                        on_epoch=True,
                        sync_dist=True,
                        batch_size=batch_size,
                    )

        domains = list(domain) if isinstance(domain, (list, tuple)) else [domain]
        return {
            "domains": domains,
            "x_raw": x_raw.detach(),
            "fwd": {k: v.detach() if isinstance(v, torch.Tensor) else v for k, v in fwd.items()},
        }
