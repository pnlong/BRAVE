"""Unit tests for CycleGAN cycle_domain / latent D / warp init."""

from types import SimpleNamespace

import gin
import torch
import torch.nn as nn

from rave.canonicalizer.cycle_trainer import CycleGANTrainer
from rave.canonicalizer.gan_utils import audio_gan_d, audio_gan_g, feature_matching_loss
from rave.canonicalizer.in_domain_discriminator import (
    InDomainLatentDiscriminator,
    build_latent_discriminator,
)
from rave.canonicalizer.latent_canonicalizer import LatentCanonicalizer
from rave.core import hinge_gan


class _DummyEncoder(nn.Module):
    def reparametrize(self, z_raw):
        return z_raw, z_raw, torch.zeros(1, device=z_raw.device)


class _FakeBackbone(nn.Module):
    def __init__(self, latent_size=8, n_channels=1):
        super().__init__()
        self.latent_size = latent_size
        self.n_channels = n_channels
        self.sr = 44100
        self.output_mode = "raw"
        self.encoder = _DummyEncoder()
        self.decoder = nn.Conv1d(latent_size, n_channels, 1)
        self._dummy = nn.Parameter(torch.zeros(1))

    def encode(self, x, return_mb=True):
        t_lat = max(1, x.shape[-1] // 8)
        z = torch.randn(x.shape[0], self.latent_size, t_lat, device=x.device)
        return z, x


def _tiny_trainer(**kwargs):
    bb_x = _FakeBackbone()
    bb_y = _FakeBackbone()
    defaults = dict(
        backbone_x=bb_x,
        backbone_y=bb_y,
        warp_xy=LatentCanonicalizer(latent_size=8, init_mode="random"),
        warp_yx=LatentCanonicalizer(latent_size=8, init_mode="random"),
        canonicalizer_type="latent",
        # Audio heads by default; latent-only tests pass disc_latent_* + use_audio_disc=False.
        disc_x=InDomainLatentDiscriminator(latent_size=8, hidden_size=16, n_layers=2),
        disc_y=InDomainLatentDiscriminator(latent_size=8, hidden_size=16, n_layers=2),
        calibrate_loss_scales=False,
        lambda_identity=0.0,
        lambda_latent_spread=0.0,
        cycle_warmup_duration=10,
        gan_ramp_duration=0,
    )
    defaults.update(kwargs)
    # Latent-only: if caller passed latent discs as disc_x/y and cycle_domain=latent,
    # trainer migrates them into disc_latent_*. Provide explicit latent heads when needed.
    return CycleGANTrainer(**defaults)


def _latent_only_discs():
    lat_x = InDomainLatentDiscriminator(latent_size=8, hidden_size=16, n_layers=2)
    lat_y = InDomainLatentDiscriminator(latent_size=8, hidden_size=16, n_layers=2)
    return dict(
        disc_x=None,
        disc_y=None,
        disc_latent_x=lat_x,
        disc_latent_y=lat_y,
    )


def test_build_latent_discriminator_honors_gin_architecture():
    gin.clear_config()
    gin.parse_config("""
        InDomainLatentDiscriminator.hidden_size = 64
        InDomainLatentDiscriminator.n_layers = 1
        InDomainLatentDiscriminator.kernel_size = 1
    """)
    try:
        disc = build_latent_discriminator(8)
        assert len(disc.blocks) == 1
        conv = disc.blocks[0][0]
        assert conv.in_channels == 8
        assert conv.out_channels == 64
        assert conv.kernel_size == (1,)
    finally:
        gin.clear_config()


def test_latent_discriminator_shapes_and_gan_utils():
    disc = InDomainLatentDiscriminator(latent_size=8, hidden_size=16, n_layers=2)
    z = torch.randn(3, 8, 12)
    feats = disc(z)
    assert len(feats) == 1
    assert feats[0][-1].shape[0] == 3
    fake = disc(torch.randn(3, 8, 12))
    loss_d = audio_gan_d(feats, fake, hinge_gan)
    loss_g = audio_gan_g(fake, hinge_gan)
    loss_fm = feature_matching_loss(feats, fake, num_skipped_features=0)
    assert loss_d.ndim == 0 and loss_g.ndim == 0 and loss_fm.ndim == 0


def test_cycle_domain_waveform_alias_keeps_warmup_and_audio_gan():
    t = _tiny_trainer(
        cycle_domain="waveform",
        disc_x=SimpleNamespace(),
        disc_y=SimpleNamespace(),
    )
    assert t.cycle_domain == "audio"
    assert t.gan_domain == "audio"
    assert t.use_audio_cycle is True
    assert t.use_waveform_cycle is True
    assert t.use_latent_cycle_roundtrip is False
    assert t.use_ae_aware_cycle is False
    assert t.use_audio_disc is True
    assert t.use_latent_disc is False
    assert t.cycle_warmup_duration == 10
    assert t._needs_train_decode() is True


def test_cycle_domain_audio_explicit():
    t = _tiny_trainer(
        cycle_domain="audio",
        disc_x=SimpleNamespace(),
        disc_y=SimpleNamespace(),
    )
    assert t.cycle_domain == "audio"
    assert t.use_audio_cycle is True
    assert t.lambda_audio_cycle == t.lambda_cycle


def test_decode_concats_attr_norm():
    """Conditional decode widens z before Generator."""
    t = _tiny_trainer(cycle_domain="waveform")
    # Widen decoder to accept 8+1 channels
    t.backbone_y.decoder = nn.Conv1d(9, 1, 1)
    z = torch.randn(2, 8, 6)
    attr = torch.randn(2, 1, 6)
    y, y_mb = t._decode(t.backbone_y, z, attr_norm=attr)
    assert y.shape[0] == 2
    assert y_mb.shape[1] == 1


def test_empty_attr_info_unconditional_forward():
    t = _tiny_trainer(cycle_domain="waveform")
    assert t.conditional_active is False
    x = torch.randn(4, 1, 64)
    x_mask = torch.tensor([True, True, False, False])
    y_mask = ~x_mask
    with torch.no_grad():
        fwd = t._forward_batch(x, x_mask, y_mask, decode=True, attr_raw=None)
    assert fwd["attr_cls_y_fwd"] is None
    assert fwd["y_fake"].shape[0] == 2


def test_cycle_domain_latent_roundtrip():
    t = _tiny_trainer(
        cycle_domain="latent",
        latent_cycle_mode="roundtrip",
        **_latent_only_discs(),
    )
    assert t.gan_domain == "latent"
    assert t.latent_cycle_mode == "roundtrip"
    assert t.use_latent_cycle_roundtrip is True
    assert t.use_ae_aware_cycle is True
    assert t.use_latent_cycle_direct is False
    assert t.use_audio_cycle is False
    assert t.use_audio_disc is False
    assert t.use_latent_disc is True
    assert t.cycle_warmup_duration == 10
    assert t._needs_train_decode() is True


def test_cycle_domain_latent_ae_aware_alias():
    t = _tiny_trainer(
        cycle_domain="latent",
        latent_cycle_mode="ae_aware",
        **_latent_only_discs(),
    )
    assert t.latent_cycle_mode == "roundtrip"
    assert t.use_latent_cycle_roundtrip is True


def test_cycle_domain_latent_direct_no_warmup_no_decode():
    t = _tiny_trainer(
        cycle_domain="latent",
        latent_cycle_mode="direct",
        **_latent_only_discs(),
    )
    assert t.gan_domain == "latent"
    assert t.use_latent_cycle_direct is True
    assert t.use_latent_cycle is True
    assert t.use_latent_cycle_roundtrip is False
    assert t.cycle_warmup_duration == 0
    assert t._needs_train_decode() is False


def test_direct_forward_skips_decoder():
    t = _tiny_trainer(
        cycle_domain="latent",
        latent_cycle_mode="direct",
        **_latent_only_discs(),
    )
    t.eval()
    x = torch.randn(4, 1, 64)
    x_mask = torch.tensor([True, True, False, False])
    y_mask = ~x_mask
    with torch.no_grad():
        fwd = t._forward_batch(x, x_mask, y_mask, decode=False)
    assert fwd["z_x"].shape[0] == 2
    assert fwd["z_xy"].shape[0] == 2
    assert fwd["z_x_cycle"].shape == fwd["z_x"].shape
    assert fwd["y_fake"].shape[0] == 0
    assert fwd["x_fake"].shape[0] == 0
    assert fwd["z_y"].shape[0] == 2
    assert fwd["z_yx"].shape[0] == 2


def test_roundtrip_cycle_nonzero_at_random_init():
    t = _tiny_trainer(
        cycle_domain="latent",
        latent_cycle_mode="roundtrip",
        **_latent_only_discs(),
    )
    t.eval()
    x = torch.randn(4, 1, 64)
    x_mask = torch.tensor([True, True, False, False])
    y_mask = ~x_mask
    with torch.no_grad():
        fwd = t._forward_batch(x, x_mask, y_mask, decode=True)
        loss = t._latent_cycle_loss(fwd["z_x"], fwd["z_x_cycle"])
    assert fwd["y_fake"].shape[0] == 2
    assert loss.item() > 1e-4


def test_gan_pairs_use_latents_in_latent_domain():
    t = _tiny_trainer(
        cycle_domain="latent",
        latent_cycle_mode="direct",
        **_latent_only_discs(),
    )
    t.eval()
    x = torch.randn(4, 1, 64)
    x_mask = torch.tensor([True, True, False, False])
    y_mask = ~x_mask
    with torch.no_grad():
        fwd = t._forward_batch(x, x_mask, y_mask, decode=False)
        feat_real_y, feat_fake_y, feat_real_x, feat_fake_x = t._latent_gan_pairs(
            fwd, detach=True)
    assert feat_real_y[0][-1].shape[0] == 2
    assert feat_fake_y[0][-1].shape[0] == 2
    assert feat_real_x[0][-1].shape[0] == 2
    assert feat_fake_x[0][-1].shape[0] == 2


def test_cycle_domain_joint_both_cycles_and_both_d_heads():
    lat_x = InDomainLatentDiscriminator(latent_size=8, hidden_size=16, n_layers=2)
    lat_y = InDomainLatentDiscriminator(latent_size=8, hidden_size=16, n_layers=2)
    t = _tiny_trainer(
        cycle_domain="joint",
        disc_x=SimpleNamespace(),
        disc_y=SimpleNamespace(),
        disc_latent_x=lat_x,
        disc_latent_y=lat_y,
    )
    assert t.cycle_domain == "joint"
    assert t.use_audio_cycle is True
    assert t.use_latent_cycle_roundtrip is True
    assert t.use_latent_cycle_direct is False
    assert t.use_audio_disc is True
    assert t.use_latent_disc is True
    assert t.hybrid_latent_gan is True
    assert t.gan_domain == "audio"
    assert t.lambda_latent_gan == 1.0
    assert t.cycle_warmup_duration == 10
    assert t._needs_train_decode() is True


def test_joint_forward_audio_and_latent_cycle():
    lat_x = InDomainLatentDiscriminator(latent_size=8, hidden_size=16, n_layers=2)
    lat_y = InDomainLatentDiscriminator(latent_size=8, hidden_size=16, n_layers=2)
    t = _tiny_trainer(
        cycle_domain="joint",
        disc_x=SimpleNamespace(),
        disc_y=SimpleNamespace(),
        disc_latent_x=lat_x,
        disc_latent_y=lat_y,
    )
    t.eval()
    x = torch.randn(4, 1, 64)
    x_mask = torch.tensor([True, True, False, False])
    y_mask = ~x_mask
    with torch.no_grad():
        fwd = t._forward_batch(x, x_mask, y_mask, decode=True)
        lat_loss = t._latent_cycle_loss(fwd["z_x"], fwd["z_x_cycle"])
    assert fwd["y_fake"].shape[0] == 2
    assert fwd["x_cycle"].shape[0] == 2
    assert fwd["z_x_cycle"].shape[0] == fwd["z_x"].shape[0]
    assert fwd["z_x_cycle"].numel() > 0
    assert lat_loss.item() > 1e-4


def test_latent_disc_requires_latent_heads():
    try:
        _tiny_trainer(
            cycle_domain="audio",
            disc_x=SimpleNamespace(),
            disc_y=SimpleNamespace(),
            lambda_latent_gan=1.0,
            disc_latent_x=None,
            disc_latent_y=None,
        )
        assert False, "expected ValueError"
    except ValueError as exc:
        assert "disc_latent" in str(exc)


def test_dual_headed_d_active_on_audio():
    lat_x = InDomainLatentDiscriminator(latent_size=8, hidden_size=16, n_layers=2)
    lat_y = InDomainLatentDiscriminator(latent_size=8, hidden_size=16, n_layers=2)
    t = _tiny_trainer(
        cycle_domain="audio",
        disc_x=SimpleNamespace(),
        disc_y=SimpleNamespace(),
        disc_latent_x=lat_x,
        disc_latent_y=lat_y,
        lambda_latent_gan=1.0,
    )
    assert t.use_audio_disc is True
    assert t.use_latent_disc is True
    assert t.hybrid_latent_gan is True
    assert t.gan_domain == "audio"
    assert t._waveform_cycle_weight() == t.lambda_audio_cycle


def test_audio_cycle_weight_ramps_on_latent_track_a():
    """Track A: same L_audio_cycle (STFT+RMS), delayed via audio_cycle_factor."""
    t = _tiny_trainer(
        cycle_domain="latent",
        latent_cycle_mode="roundtrip",
        audio_cycle_start_step=100,
        audio_cycle_ramp_duration=10,
        lambda_audio_cycle=10.0,
        **_latent_only_discs(),
    )
    assert t.audio_cycle_delayed is True
    assert t.use_audio_cycle is False
    t.audio_cycle_factor = 0.0
    assert t._waveform_cycle_weight() == 0.0
    t.audio_cycle_factor = 0.5
    assert abs(t._waveform_cycle_weight() - 5.0) < 1e-6
    assert t._needs_train_decode() is True
    assert t._needs_waveform_roundtrip() is True


def test_lambda_spread_aliases_latent_spread():
    t = _tiny_trainer(
        cycle_domain="latent",
        lambda_latent_spread=0.3,
        **_latent_only_discs(),
    )
    assert abs(t.lambda_spread - 0.3) < 1e-6
    t2 = _tiny_trainer(
        cycle_domain="latent",
        lambda_spread=0.4,
        **_latent_only_discs(),
    )
    assert abs(t2.lambda_spread - 0.4) < 1e-6


def test_latent_gan_pairs_hybrid():
    lat_x = InDomainLatentDiscriminator(latent_size=8, hidden_size=16, n_layers=2)
    lat_y = InDomainLatentDiscriminator(latent_size=8, hidden_size=16, n_layers=2)
    t = _tiny_trainer(
        cycle_domain="waveform",
        disc_x=InDomainLatentDiscriminator(latent_size=8, hidden_size=16, n_layers=2),
        disc_y=InDomainLatentDiscriminator(latent_size=8, hidden_size=16, n_layers=2),
        disc_latent_x=lat_x,
        disc_latent_y=lat_y,
        lambda_latent_gan=1.0,
    )
    t.eval()
    x = torch.randn(4, 1, 64)
    x_mask = torch.tensor([True, True, False, False])
    y_mask = ~x_mask
    with torch.no_grad():
        fwd = t._forward_batch(x, x_mask, y_mask, decode=True)
        feat_real_y, feat_fake_y, feat_real_x, feat_fake_x = t._latent_gan_pairs(
            fwd, detach=True)
    assert feat_real_y[0][-1].shape[0] == 2
    assert feat_fake_y[0][-1].shape[0] == 2
    assert feat_real_x[0][-1].shape[0] == 2
    assert feat_fake_x[0][-1].shape[0] == 2


def test_cyclegan_checkpoint_strips_backbones_and_restores_scales():
    t = _tiny_trainer(cycle_domain="waveform")
    t.stft_loss_scale = 12.5
    t.loss_scales_calibrated = True
    t.latent_var_ref_x = torch.ones(8)
    checkpoint = {
        "state_dict": {
            "backbone_x._dummy": torch.tensor([1.0]),
            "warp_xy.conv.weight": torch.zeros(8, 8, 1),
        }
    }
    t.on_save_checkpoint(checkpoint)
    assert "backbone_x._dummy" not in checkpoint["state_dict"]
    assert "warp_xy.conv.weight" in checkpoint["state_dict"]
    assert checkpoint["cyclegan_extra"]["stft_loss_scale"] == 12.5
    assert checkpoint["cyclegan_extra"]["loss_scales_calibrated"] is True

    t2 = _tiny_trainer(cycle_domain="waveform")
    t2.on_load_checkpoint(checkpoint)
    assert t2.stft_loss_scale == 12.5
    assert t2.loss_scales_calibrated is True
    assert t2.calibrate_loss_scales is False
    assert torch.equal(t2.latent_var_ref_x.cpu(), torch.ones(8))
    assert any(k.startswith("backbone_x.") for k in checkpoint["state_dict"])


def test_shared_backbone_alias_and_identity_init():
    bb = _FakeBackbone()
    warp_xy = LatentCanonicalizer(latent_size=8, init_mode="identity")
    warp_yx = LatentCanonicalizer(latent_size=8, init_mode="identity")
    assert warp_xy.init_mode == "identity"
    assert warp_yx.init_mode == "identity"
    t = _tiny_trainer(
        backbone_x=bb,
        backbone_y=bb,
        warp_xy=warp_xy,
        warp_yx=warp_yx,
        shared_backbone=True,
        cycle_domain="waveform",
        disc_x=SimpleNamespace(),
        disc_y=SimpleNamespace(),
        lambda_identity=0.5,
    )
    assert t.shared_backbone is True
    assert t.backbone_x is t.backbone_y
    assert list(t._iter_backbones()) == [bb]
    # Identity residual at init: warp ≈ identity
    z = torch.randn(2, 8, 4)
    assert torch.allclose(warp_xy(z), z, atol=1e-5)


def test_joint_export_manifest_flags_shared_load(monkeypatch):
    """load_cyclegan_xy_for_export loads one backbone when geometry=joint."""
    from rave.canonicalizer.config import CycleGANManifest
    from rave.canonicalizer.export import cyclegan_nn as export_mod

    calls = []

    def fake_load_backbone(config_path, ckpt_path, n_channels):
        calls.append((config_path, ckpt_path, n_channels))
        return _FakeBackbone()

    monkeypatch.setattr(export_mod, "_load_backbone", fake_load_backbone)
    monkeypatch.setattr(
        export_mod,
        "load_cyclegan_checkpoint",
        lambda path: (
            {},
            {},
            CycleGANManifest(
                canonicalizer_type="latent",
                backbone_x_config="/j.gin",
                backbone_x_ckpt="/j.ckpt",
                backbone_y_config="/j.gin",
                backbone_y_ckpt="/j.ckpt",
                db_path_x="/x",
                db_path_y="/y",
                init_mode="identity",
                geometry="joint",
                shared_backbone=True,
            ),
        ),
    )

    def fake_warps(manifest, backbone_x, backbone_y, warp_xy_state, warp_yx_state):
        w = LatentCanonicalizer(latent_size=8, init_mode="identity")
        return w, w

    monkeypatch.setattr(export_mod, "build_cyclegan_warps", fake_warps)
    monkeypatch.setattr(export_mod.cc, "use_cached_conv", lambda *_a, **_k: None)
    monkeypatch.setattr(export_mod, "_remove_weight_norm", lambda *_a, **_k: None)

    bx, by, warp, manifest = export_mod.load_cyclegan_xy_for_export("/fake.ckpt")
    assert len(calls) == 1
    assert bx is by
    assert manifest.geometry == "joint"
    assert warp.init_mode == "identity"


def _backbone_with_pca(latent_size=8):
    """Fake AE with identity PCA; export f=0.95 rank is 3 → pow2 4."""
    bb = _FakeBackbone(latent_size=latent_size)
    bb.register_buffer("latent_mean", torch.zeros(latent_size))
    bb.register_buffer("latent_pca", torch.eye(latent_size))
    # Indices 0..2 stay ≤0.95; index 3 first exceeds → export_rank=3.
    fid = torch.tensor(
        [0.50, 0.80, 0.94, 0.96] + [1.0] * (latent_size - 4),
        dtype=torch.float32,
    )
    fid[-1] = 1.0
    bb.register_buffer("fidelity", fid)
    return bb


def test_pca_latent_warp_roundtrip_and_shapes():
    from rave.canonicalizer.pca_warp import (
        PcaLatentWarp,
        build_pca_latent_warp,
        recommended_pca_rank,
        rebuild_pca_latent_warp_from_state,
    )

    bb_x = _backbone_with_pca(8)
    bb_y = _backbone_with_pca(8)
    assert recommended_pca_rank(bb_x.fidelity, 0.95, round_pow2=True) == 4
    warp = build_pca_latent_warp(
        project_backbone=bb_x,
        unproject_backbone=bb_y,
        rank=4,
        init_mode="random",
        tail_mode="zero",
    )
    assert isinstance(warp, PcaLatentWarp)
    assert warp.rank == 4
    assert warp.n_layers in (1, 2)
    z = torch.randn(2, 8, 5)
    out = warp(z)
    assert out.shape == z.shape
    # State dict roundtrip via rebuild
    rebuilt = rebuild_pca_latent_warp_from_state(
        warp.state_dict(),
        full_latent_size=8,
        rank=4,
        init_mode="random",
        tail_mode="zero",
    )
    z2 = torch.randn(1, 8, 3)
    torch.manual_seed(0)
    a = warp(z2)
    torch.manual_seed(0)
    b = rebuilt(z2)
    # zero tail ⇒ deterministic
    assert torch.allclose(a, b, atol=1e-5)


def test_pca_warp_identity_passthrough_on_shared_backbone():
    from rave.canonicalizer.pca_warp import build_pca_latent_warp

    bb = _backbone_with_pca(8)
    warp = build_pca_latent_warp(
        project_backbone=bb,
        unproject_backbone=bb,
        rank=4,
        init_mode="identity",
        tail_mode="noise",  # auto-upgraded to passthrough for shared+identity
    )
    assert warp.tail_mode == "passthrough"
    z = torch.randn(2, 8, 4)
    assert torch.allclose(warp(z), z, atol=1e-5)


def test_tiny_trainer_accepts_pca_warp():
    from rave.canonicalizer.pca_warp import build_pca_latent_warp

    bb_x = _backbone_with_pca(8)
    bb_y = _backbone_with_pca(8)
    warp_xy = build_pca_latent_warp(
        project_backbone=bb_x,
        unproject_backbone=bb_y,
        rank=4,
        init_mode="random",
        tail_mode="zero",
    )
    warp_yx = build_pca_latent_warp(
        project_backbone=bb_y,
        unproject_backbone=bb_x,
        rank=4,
        init_mode="random",
        tail_mode="zero",
    )
    t = _tiny_trainer(
        backbone_x=bb_x,
        backbone_y=bb_y,
        warp_xy=warp_xy,
        warp_yx=warp_yx,
        cycle_domain="waveform",
        disc_x=SimpleNamespace(),
        disc_y=SimpleNamespace(),
    )
    x = torch.randn(2, 1, 64)
    y = torch.randn(2, 1, 64)
    y_hat, _, z = t._forward_g_xy(x)
    assert y_hat.shape[0] == 2
    assert z.shape[1] == 8
    x_hat, _, _ = t._forward_g_yx(y)
    assert x_hat.shape[0] == 2


def _fake_feat_pyramid(batch: int, channels: int = 4, t: int = 8):
    """Minimal multi-scale D feature lists for FM unit tests."""
    return [
        [
            torch.randn(batch, channels, t),
            torch.randn(batch, 1, t),
        ]
    ]


def test_feature_matching_maybe_class_unequal_class_counts():
    """Regression: class-aware FM must not crash when #reals[c] != #fakes[c]."""
    t = _tiny_trainer(
        disc_x=SimpleNamespace(),
        disc_y=SimpleNamespace(),
        num_skipped_features=0,
    )
    # 3 reals (classes 0,0,1) vs 4 fakes (0,0,0,1) — the crash shape at step 50k.
    feat_real = _fake_feat_pyramid(3)
    feat_fake = _fake_feat_pyramid(4)
    # cls shape (B, A, T); matcher reads [:, 0, 0].
    cls_real = torch.zeros(3, 1, 2, dtype=torch.long)
    cls_real[0, 0, :] = 0
    cls_real[1, 0, :] = 0
    cls_real[2, 0, :] = 1
    cls_fake = torch.zeros(4, 1, 2, dtype=torch.long)
    cls_fake[0, 0, :] = 0
    cls_fake[1, 0, :] = 0
    cls_fake[2, 0, :] = 0
    cls_fake[3, 0, :] = 1

    loss = t._feature_matching_maybe_class(feat_real, feat_fake, cls_real, cls_fake)
    assert loss.ndim == 0 and torch.isfinite(loss)


def test_feature_matching_maybe_class_no_overlap_falls_back():
    t = _tiny_trainer(
        disc_x=SimpleNamespace(),
        disc_y=SimpleNamespace(),
        num_skipped_features=0,
    )
    feat_real = _fake_feat_pyramid(2)
    feat_fake = _fake_feat_pyramid(4)
    cls_real = torch.zeros(2, 1, 1, dtype=torch.long)  # class 0
    cls_fake = torch.ones(4, 1, 1, dtype=torch.long)   # class 1 only
    loss = t._feature_matching_maybe_class(feat_real, feat_fake, cls_real, cls_fake)
    assert loss.ndim == 0 and torch.isfinite(loss)
