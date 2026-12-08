"""Stage-1 input canonicalizer: waveform / latent warps on frozen RAVE backbones."""

from .latent_canonicalizer import LatentCanonicalizer, infer_latent_warp_hparams
from .pca_warp import PcaLatentWarp, build_pca_latent_warp, recommended_pca_rank
from .waveform_canonicalizer import (
    WaveformCanonicalizer,
    WaveformKnobEncoder,
    WaveformKnobLayout,
    build_waveform_canonicalizer,
)
from .in_domain_discriminator import (
    InDomainAudioDiscriminator,
    InDomainLatentDiscriminator,
)
from .trainer import CanonicalizerTrainer
from .cycle_trainer import CycleGANTrainer

__all__ = [
    "LatentCanonicalizer",
    "infer_latent_warp_hparams",
    "PcaLatentWarp",
    "build_pca_latent_warp",
    "recommended_pca_rank",
    "WaveformCanonicalizer",
    "WaveformKnobEncoder",
    "WaveformKnobLayout",
    "build_waveform_canonicalizer",
    "InDomainAudioDiscriminator",
    "InDomainLatentDiscriminator",
    "CanonicalizerTrainer",
    "CycleGANTrainer",
]

# Export helpers: ``rave.canonicalizer.export``
