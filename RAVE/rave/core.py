import json
import os
import re
from pathlib import Path
from random import random
from typing import Callable, Optional, Sequence, Union

import GPUtil as gpu
import gin
import librosa as li
import lmdb
import numpy as np
import pytorch_lightning as pl
import torch
import torch.fft as fft
import torch.nn as nn
import torchaudio
from einops import rearrange
from scipy.signal import lfilter


def mod_sigmoid(x):
    return 2 * torch.sigmoid(x)**2.3 + 1e-7


def random_angle(min_f=20, max_f=8000, sr=24000):
    min_f = np.log(min_f)
    max_f = np.log(max_f)
    rand = np.exp(random() * (max_f - min_f) + min_f)
    rand = 2 * np.pi * rand / sr
    return rand


def get_augmented_latent_size(latent_size: int, noise_augmentation: int):
    return latent_size + noise_augmentation


def pole_to_z_filter(omega, amplitude=.9):
    z0 = amplitude * np.exp(1j * omega)
    a = [1, -2 * np.real(z0), abs(z0)**2]
    b = [abs(z0)**2, -2 * np.real(z0), 1]
    return b, a

def random_phase_mangle(x, min_f, max_f, amp, sr):
    angle = random_angle(min_f, max_f, sr)
    b, a = pole_to_z_filter(angle, amp)
    return lfilter(b, a, x)


def amp_to_impulse_response(amp, target_size):
    """
    transforms frequency amps to ir on the last dimension
    """
    amp = torch.stack([amp, torch.zeros_like(amp)], -1)
    amp = torch.view_as_complex(amp)
    amp = fft.irfft(amp)

    filter_size = amp.shape[-1]

    amp = torch.roll(amp, filter_size // 2, -1)
    win = torch.hann_window(filter_size, dtype=amp.dtype, device=amp.device)

    amp = amp * win

    amp = nn.functional.pad(
        amp,
        (0, int(target_size) - int(filter_size)),
    )
    amp = torch.roll(amp, -filter_size // 2, -1)

    return amp

def fft_convolve(signal, kernel):
    """
    convolves signal by kernel on the last dimension
    """
    signal = nn.functional.pad(signal, (0, signal.shape[-1]))
    kernel = nn.functional.pad(kernel, (kernel.shape[-1], 0))

    output = fft.irfft(fft.rfft(signal) * fft.rfft(kernel))
    output = output[..., output.shape[-1] // 2:]

    return output


def get_ckpts(folder, name=None):
    ckpts = map(str, Path(folder).rglob("*.ckpt"))
    if name: 
        ckpts = filter(lambda e: mode in os.path.basename(str(e)), ckpts)
    ckpts = sorted(ckpts, key=os.path.getmtime)
    return ckpts


def get_versions(folder):
    ckpts = map(str, Path(folder).rglob("version_*"))
    ckpts = filter(lambda x: os.path.isdir(x), ckpts)
    return sorted(Path(dirpath).iterdir(), key=os.path.getmtime)

def search_for_config(folder):
    if os.path.isfile(folder) or str(folder).endswith(".ckpt"):
        folder = os.path.dirname(folder)
    configs = list(map(str, Path(folder).rglob("config.gin")))
    if configs != []:
        return os.path.abspath(os.path.join(folder, "config.gin"))
    configs = list(map(str, Path(folder).rglob("../config.gin")))
    if configs != []:
        return os.path.abspath(os.path.join(folder, "../config.gin"))
    configs = list(map(str, Path(folder).rglob("../../config.gin")))
    if configs != []:
        return os.path.abspath(os.path.join(folder, "../../config.gin"))
    else:
        return None

    

def search_for_run(run_path, name=None):
    if run_path is None: return None
    if ".ckpt" in run_path: return run_path
    ckpts = get_ckpts(run_path)
    if len(ckpts) != 0:
        return ckpts[-1]
    else:
        print('No checkpoint found')
    return None


_WANDB_RUN_ID_FILE = "wandb_run_id.txt"
_WANDB_RUN_DIR_PATTERN = re.compile(r"^run-\d{8}_\d{6}-(.+)$")


def run_dir_from_checkpoint(ckpt_path: str) -> str:
    if os.path.isfile(ckpt_path):
        return os.path.abspath(os.path.dirname(ckpt_path))
    return os.path.abspath(ckpt_path)


def find_wandb_run_id(run_dir: str) -> Optional[str]:
    """Return W&B run id saved for a training run directory, if known."""
    run_dir = os.path.abspath(run_dir)
    id_file = os.path.join(run_dir, _WANDB_RUN_ID_FILE)
    if os.path.isfile(id_file):
        run_id = Path(id_file).read_text(encoding="utf-8").strip()
        if run_id:
            return run_id
    wandb_root = Path(run_dir) / "wandb"
    if not wandb_root.is_dir():
        return None
    matches = []
    for entry in wandb_root.iterdir():
        match = _WANDB_RUN_DIR_PATTERN.match(entry.name)
        if match:
            matches.append((entry.stat().st_mtime, match.group(1)))
    if not matches:
        return None
    matches.sort()
    return matches[-1][1]


def write_wandb_run_id(run_dir: str, run_id: str) -> None:
    run_id = str(run_id).strip()
    if not run_id:
        raise ValueError("wandb run id must be a non-empty string")
    path = os.path.join(run_dir, _WANDB_RUN_ID_FILE)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(run_id + "\n")


def _resolve_wandb_run_id(experiment) -> Optional[str]:
    """Return W&B run id string from a logger experiment/run object."""
    run_id = getattr(experiment, "id", None)
    if run_id is None:
        return None
    if callable(run_id):
        run_id = run_id()
    run_id = str(run_id).strip()
    return run_id or None


class SaveWandbRunIdCallback(pl.Callback):
    """Persist W&B run id beside checkpoints for SLURM resume."""

    def __init__(self, run_dir: str) -> None:
        super().__init__()
        self._run_dir = run_dir

    def on_fit_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        if getattr(trainer, "global_rank", 0) != 0:
            return
        logger = trainer.logger
        if logger is None or not hasattr(logger, "experiment"):
            return
        run_id = _resolve_wandb_run_id(logger.experiment)
        if not run_id:
            return
        id_file = os.path.join(self._run_dir, _WANDB_RUN_ID_FILE)
        if os.path.isfile(id_file):
            return
        write_wandb_run_id(self._run_dir, run_id)
        print(f"W&B: saved run id to {id_file}")


def setup_gpu():
    return gpu.getAvailable(maxMemory=.05)


def ddp_strategy(*, find_unused_parameters: bool = True):
    """Lightning DDP for single-task multi-GPU (``python … --gpu 0 --gpu 1``).

    This is the path that has worked on hai-res / CSAIL SLURM (Lightning
    subprocess launcher). Do not force ``LightningEnvironment`` or ``torchrun``
    here — both have hung NCCL on this cluster; plain ``DDPStrategy`` matches
    prior successful joint/fader multi-GPU jobs.
    """
    from pytorch_lightning.strategies import DDPStrategy

    return DDPStrategy(find_unused_parameters=bool(find_unused_parameters))


def get_beta_kl(step, warmup, min_beta, max_beta):
    if step > warmup: return max_beta
    t = step / warmup
    min_beta_log = np.log(min_beta)
    max_beta_log = np.log(max_beta)
    beta_log = t * (max_beta_log - min_beta_log) + min_beta_log
    return np.exp(beta_log)


def get_beta_kl_cyclic(step, cycle_size, min_beta, max_beta):
    return get_beta_kl(step % cycle_size, cycle_size // 2, min_beta, max_beta)


def get_beta_kl_cyclic_annealed(step, cycle_size, warmup, min_beta, max_beta):
    min_beta = get_beta_kl(step, warmup, min_beta, max_beta)
    return get_beta_kl_cyclic(step, cycle_size, min_beta, max_beta)


def n_fft_to_num_bands(n_fft: int) -> int:
    return n_fft // 2 + 1


def hinge_gan(score_real, score_fake):
    loss_dis = torch.relu(1 - score_real) + torch.relu(1 + score_fake)
    loss_dis = loss_dis.mean()
    loss_gen = -score_fake.mean()
    return loss_dis, loss_gen


def ls_gan(score_real, score_fake):
    loss_dis = (score_real - 1).pow(2) + score_fake.pow(2)
    loss_dis = loss_dis.mean()
    loss_gen = (score_fake - 1).pow(2).mean()
    return loss_dis, loss_gen


def nonsaturating_gan(score_real, score_fake):
    score_real = torch.clamp(torch.sigmoid(score_real), 1e-7, 1 - 1e-7)
    score_fake = torch.clamp(torch.sigmoid(score_fake), 1e-7, 1 - 1e-7)
    loss_dis = -(torch.log(score_real) + torch.log(1 - score_fake)).mean()
    loss_gen = -torch.log(score_fake).mean()
    return loss_dis, loss_gen

def get_minimum_size(model):
    N = 2**15
    device = next(iter(model.parameters())).device
    x = torch.randn(1, model.n_channels, N, requires_grad=True, device=device)
    z = model.encode(x)
    return int(x.shape[-1] / z.shape[-1])


@torch.enable_grad()
def get_rave_receptive_field(model, n_channels=1):
    N = 2**15
    model.eval()
    device = next(iter(model.parameters())).device

    for module in model.modules():
        if hasattr(module, 'gru_state') or hasattr(module, 'temporal'):
            module.disable()

    while True:
        x = torch.randn(1, model.n_channels, N, requires_grad=True, device=device)

        z = model.encode(x)
        z = model.encoder.reparametrize(z)[0]
        decode_neutral = getattr(model, "decode_neutral", None)
        if callable(decode_neutral) and getattr(model, "num_attributes", 0) > 0:
            y = decode_neutral(z)
        else:
            y = model.decode(z)

        y[0, 0, N // 2].backward()
        assert x.grad is not None, "input has no grad"

        grad = x.grad.data.reshape(-1)
        left_grad, right_grad = grad.chunk(2, 0)
        large_enough = (left_grad[0] == 0) and right_grad[-1] == 0
        if large_enough:
            break
        else:
            N *= 2
    left_receptive_field = len(left_grad[left_grad != 0])
    right_receptive_field = len(right_grad[right_grad != 0])
    model.zero_grad()

    for module in model.modules():
        if hasattr(module, 'gru_state') or hasattr(module, 'temporal'):
            module.enable()
    ratio = x.shape[-1] // z.shape[-1]
    rate = model.sr / ratio
    print(f"Compression ratio: {ratio}x (~{rate:.1f}Hz @ {model.sr}Hz)")
    return left_receptive_field, right_receptive_field


def valid_signal_crop(x, left_rf, right_rf):
    dim = x.shape[1]
    x = x[..., left_rf.item() // dim:]
    if right_rf.item():
        x = x[..., :-right_rf.item() // dim]
    return x


def relative_distance(
    x: torch.Tensor,
    y: torch.Tensor,
    norm: Callable[[torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    return norm(x - y) / norm(x)


def mean_difference(target: torch.Tensor,
                    value: torch.Tensor,
                    norm: str = 'L1',
                    relative: bool = False):
    diff = target - value
    if norm == 'L1':
        diff = diff.abs().mean()
        if relative:
            diff = diff / target.abs().mean().clamp_min(1e-7)
        return diff
    elif norm == 'L2':
        diff = (diff * diff).mean()
        if relative:
            diff = diff / (target * target).mean().clamp_min(1e-14)
        return diff
    else:
        raise Exception(f'Norm must be either L1 or L2, got {norm}')


class MelScale(nn.Module):

    def __init__(self, sample_rate: int, n_fft: int, n_mels: int) -> None:
        super().__init__()
        mel = li.filters.mel(sr=sample_rate, n_fft=n_fft, n_mels=n_mels)
        mel = torch.from_numpy(mel).float()
        self.register_buffer('mel', mel)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mel = self.mel.type_as(x)
        y = torch.einsum('bft,mf->bmt', x, mel)
        return y


class MultiScaleSTFT(nn.Module):

    def __init__(self,
                 scales: Sequence[int],
                 sample_rate: int,
                 magnitude: bool = True,
                 normalized: bool = False,
                 num_mels: Optional[int] = None) -> None:
        super().__init__()
        self.scales = scales
        self.magnitude = magnitude
        self.num_mels = num_mels

        self.stfts = []
        self.mel_scales = []
        for scale in scales:
            self.stfts.append(
                torchaudio.transforms.Spectrogram(
                    n_fft=scale,
                    win_length=scale,
                    hop_length=scale // 4,
                    normalized=normalized,
                    power=None,
                ))
            if num_mels is not None:
                self.mel_scales.append(
                    MelScale(
                        sample_rate=sample_rate,
                        n_fft=scale,
                        n_mels=num_mels,
                    ))
            else:
                self.mel_scales.append(None)

        self.stfts = nn.ModuleList(self.stfts)
        self.mel_scales = nn.ModuleList(self.mel_scales)

    def forward(self, x: torch.Tensor) -> Sequence[torch.Tensor]:
        x = rearrange(x, "b c t -> (b c) t")
        stfts = []
        for stft, mel in zip(self.stfts, self.mel_scales):
            y = stft(x)
            if mel is not None:
                y = mel(y)
            if self.magnitude:
                y = y.abs()
            else:
                y = torch.stack([y.real, y.imag], -1)
            stfts.append(y)

        return stfts


class AudioDistanceV1(nn.Module):

    def __init__(self, multiscale_stft: Callable[[], nn.Module],
                 log_epsilon: float) -> None:
        super().__init__()
        self.multiscale_stft = multiscale_stft()
        self.log_epsilon = log_epsilon

    def forward(self, x: torch.Tensor, y: torch.Tensor):
        stfts_x = self.multiscale_stft(x)
        stfts_y = self.multiscale_stft(y)
        distance = 0.

        for x, y in zip(stfts_x, stfts_y):
            logx = torch.log(x + self.log_epsilon)
            logy = torch.log(y + self.log_epsilon)

            lin_distance = mean_difference(x, y, norm='L2', relative=True)
            log_distance = mean_difference(logx, logy, norm='L1')

            distance = distance + lin_distance + log_distance

        return {'spectral_distance': distance}


class WeightedInstantaneousSpectralDistance(nn.Module):

    def __init__(self,
                 multiscale_stft: Callable[[], MultiScaleSTFT],
                 weighted: bool = False) -> None:
        super().__init__()
        self.multiscale_stft = multiscale_stft()
        self.weighted = weighted

    def phase_to_instantaneous_frequency(self,
                                         x: torch.Tensor) -> torch.Tensor:
        x = self.unwrap(x)
        x = self.derivative(x)
        return x

    def derivative(self, x: torch.Tensor) -> torch.Tensor:
        return x[..., 1:] - x[..., :-1]

    def unwrap(self, x: torch.Tensor) -> torch.Tensor:
        x = self.derivative(x)
        x = (x + np.pi) % (2 * np.pi)
        return (x - np.pi).cumsum(-1)

    def forward(self, target: torch.Tensor, pred: torch.Tensor):
        stfts_x = self.multiscale_stft(target)
        stfts_y = self.multiscale_stft(pred)
        spectral_distance = 0.
        phase_distance = 0.

        for x, y in zip(stfts_x, stfts_y):
            assert x.shape[-1] == 2

            x = torch.view_as_complex(x)
            y = torch.view_as_complex(y)

            # AMPLITUDE DISTANCE
            x_abs = x.abs()
            y_abs = y.abs()

            logx = torch.log1p(x_abs)
            logy = torch.log1p(y_abs)

            lin_distance = mean_difference(x_abs,
                                           y_abs,
                                           norm='L2',
                                           relative=True)
            log_distance = mean_difference(logx, logy, norm='L1')

            spectral_distance = spectral_distance + lin_distance + log_distance

            # PHASE DISTANCE
            x_if = self.phase_to_instantaneous_frequency(x.angle())
            y_if = self.phase_to_instantaneous_frequency(y.angle())

            if self.weighted:
                mask = torch.clip(torch.log1p(x_abs[..., 2:]), 0, 1)
                x_if = x_if * mask
                y_if = y_if * mask

            phase_distance = phase_distance + mean_difference(
                x_if, y_if, norm='L2')

        return {
            'spectral_distance': spectral_distance,
            'phase_distance': phase_distance
        }


class EncodecAudioDistance(nn.Module):

    def __init__(self, scales: int,
                 spectral_distance: Callable[[int], nn.Module]) -> None:
        super().__init__()
        self.waveform_distance = WaveformDistance(norm='L1')
        self.spectral_distances = nn.ModuleList(
            [spectral_distance(scale) for scale in scales])

    def forward(self, x, y):
        waveform_distance = self.waveform_distance(x, y)
        spectral_distance = 0
        for dist in self.spectral_distances:
            spectral_distance = spectral_distance + dist(x, y)

        return {
            'waveform_distance': waveform_distance,
            'spectral_distance': spectral_distance
        }


class WaveformDistance(nn.Module):

    def __init__(self, norm: str) -> None:
        super().__init__()
        self.norm = norm

    def forward(self, x, y):
        return mean_difference(y, x, self.norm)


class SpectralDistance(nn.Module):

    def __init__(
        self,
        n_fft: int,
        sampling_rate: int,
        norm: Union[str, Sequence[str]],
        power: Union[int, None],
        normalized: bool,
        mel: Optional[int] = None,
    ) -> None:
        super().__init__()
        if mel:
            self.spec = torchaudio.transforms.MelSpectrogram(
                sampling_rate,
                n_fft,
                hop_length=n_fft // 4,
                n_mels=mel,
                power=power,
                normalized=normalized,
                center=False,
                pad_mode=None,
            )
        else:
            self.spec = torchaudio.transforms.Spectrogram(
                n_fft,
                hop_length=n_fft // 4,
                power=power,
                normalized=normalized,
                center=False,
                pad_mode=None,
            )

        if isinstance(norm, str):
            norm = (norm, )
        self.norm = norm

    def forward(self, x, y):
        x = self.spec(x)
        y = self.spec(y)

        distance = 0
        for norm in self.norm:
            distance = distance + mean_difference(y, x, norm)
        return distance


class ProgressLogger(object):

    def __init__(self, name: str) -> None:
        self.env = lmdb.open("status")
        self.name = name

    def update(self, **new_state):
        current_state = self.__call__()
        with self.env.begin(write=True) as txn:
            current_state.update(new_state)
            current_state = json.dumps(current_state)
            txn.put(self.name.encode(), current_state.encode())

    def __call__(self):
        with self.env.begin(write=True) as txn:
            current_state = txn.get(self.name.encode())
        if current_state is not None:
            current_state = json.loads(current_state.decode())
        else:
            current_state = {}
        return current_state


class LoggerCallback(pl.Callback):

    def __init__(self, logger: ProgressLogger) -> None:
        super().__init__()
        self.state = {'step': 0, 'warmed': False}
        self.logger = logger

    def on_train_batch_end(self, trainer, pl_module, outputs, batch,
                           batch_idx) -> None:
        self.state['step'] += 1
        self.state['warmed'] = pl_module.warmed_up

        if not self.state['step'] % 100:
            self.logger.update(**self.state)

    def state_dict(self):
        return self.state.copy()

    def load_state_dict(self, state_dict):
        self.state.update(state_dict)


class ModelCheckpoint(pl.callbacks.ModelCheckpoint):
    """Step dumps named ``epoch_{global_step}.ckpt`` (e.g. ``epoch_1500000.ckpt``).

    Uses Lightning ``trainer.global_step`` so SLURM resumes still hit 500k / 1M /
    1.5M. A local batch counter reset to 0 on every job and never wrote the
    eval checkpoint after resume. Also dumps the final step on ``on_train_end``
    when ``max_steps`` is not a multiple of ``step_period``.
    """

    def __init__(self, step_period: int = None, **kwargs):
        super().__init__(**kwargs)
        self.step_period = step_period
        self._last_step_dump = 0

    def _dump_step_checkpoint(self, trainer, *, force: bool = False) -> None:
        if not self.step_period:
            return
        if getattr(trainer, "sanity_checking", False):
            return
        step = int(getattr(trainer, "global_step", 0) or 0)
        if step <= 0 or step == self._last_step_dump:
            return
        if not force and step % int(self.step_period) != 0:
            return
        filename = os.path.join(
            self.dirpath, f"epoch_{step}{self.FILE_EXTENSION}")
        if os.path.isfile(filename):
            self._last_step_dump = step
            return
        self._save_checkpoint(trainer, filename)
        self._last_step_dump = step

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        super().on_train_batch_end(trainer, pl_module, outputs, batch, batch_idx)
        self._dump_step_checkpoint(trainer)

    def on_train_end(self, trainer, pl_module):
        self._dump_step_checkpoint(trainer, force=True)
        if hasattr(super(), "on_train_end"):
            super().on_train_end(trainer, pl_module)


def get_valid_extensions():
    import torchaudio
    backend = torchaudio.get_audio_backend()
    if backend in ["sox_io", "sox"]:
        return ['.'+f for f in torchaudio.utils.sox_utils.list_read_formats()]
    elif backend == "ffmpeg":
        return ['.'+f for f in torchaudio.utils.ffmpeg_utils.get_audio_decoders()]
    elif backend == "soundfile":
        return ['.wav', '.flac', '.ogg', '.aiff', '.aif', '.aifc']


DEFAULT_LOG_AUDIO_EVERY_N_STEPS = 25000
DEFAULT_LOG_AUDIO_FORMAT = "mp3"
_AUDIO_LOG_LAST_STEP = "_brave_audio_log_step"


def should_log_audio(
    pl_module,
    key: str,
    step: Optional[int],
    every_n_steps: int,
) -> bool:
    """Whether to emit this audio key at ``step``.

    Logs the first real validation for each key, then at most once per
    ``every_n_steps`` training steps. ``every_n_steps <= 0`` logs every call
    (legacy / smoke-test). Sanity-check validations are skipped.
    """
    if pl_module is not None:
        trainer = getattr(pl_module, "trainer", None)
        if trainer is not None:
            stage = getattr(getattr(trainer, "state", None), "stage", None)
            if stage is not None and "SANITY" in str(stage).upper():
                return False
    if every_n_steps <= 0:
        return True
    if step is None:
        return True
    if pl_module is None:
        step_i = int(step)
        return step_i == 0 or step_i % int(every_n_steps) == 0
    cache = getattr(pl_module, _AUDIO_LOG_LAST_STEP, None)
    if cache is None:
        cache = {}
        setattr(pl_module, _AUDIO_LOG_LAST_STEP, cache)
    last = cache.get(key)
    step_i = int(step)
    if last is not None and step_i - int(last) < int(every_n_steps):
        return False
    cache[key] = step_i
    return True


def bind_log_audio_every_n_steps(every_n_steps: Optional[int]) -> None:
    """Apply a CLI override after gin parse. ``None`` leaves gin/default as-is."""
    if every_n_steps is None:
        return
    with gin.unlock_config():
        gin.bind_parameter("core.log_audio.every_n_steps", int(every_n_steps))


def wandb_system_settings(sample_interval: float = 10.0):
    """W&B settings that keep GPU/CPU system metrics enabled for training probes."""
    import wandb

    return wandb.Settings(
        x_stats_sampling_interval=float(sample_interval),
        x_disable_stats=False,
    )


def _waveform_to_wandb_audio(waveform, sample_rate: int, audio_format: str):
    """Build a ``wandb.Audio`` object, preferring compressed formats when requested."""
    import tempfile

    import wandb

    fmt = (audio_format or "wav").lower().lstrip(".")
    arr = np.asarray(waveform)
    if fmt in ("", "wav", "wave"):
        return wandb.Audio(arr, sample_rate=sample_rate)

    # Compressed path: write a temp file (W&B uploads by path during log).
    if arr.ndim == 1:
        tensor = torch.as_tensor(arr, dtype=torch.float32).unsqueeze(0)
    else:
        tensor = torch.as_tensor(arr, dtype=torch.float32)
        if tensor.shape[0] > tensor.shape[-1]:
            # Likely [T, C] -> [C, T]
            tensor = tensor.T.contiguous()
    tmp_dir = tempfile.mkdtemp(prefix="brave_wandb_audio_")
    path = os.path.join(tmp_dir, f"clip.{fmt}")
    try:
        torchaudio.save(path, tensor.cpu(), sample_rate, format=fmt)
        return wandb.Audio(path, sample_rate=sample_rate, format=fmt)
    except Exception:
        # Fall back to in-memory wav if the backend cannot encode fmt.
        return wandb.Audio(arr, sample_rate=sample_rate)


@gin.configurable(module="core")
def log_audio(
    logger,
    key: str,
    waveform,
    sample_rate: int,
    step: Optional[int] = None,
    *,
    pl_module=None,
    every_n_steps: int = DEFAULT_LOG_AUDIO_EVERY_N_STEPS,
    audio_format: str = DEFAULT_LOG_AUDIO_FORMAT,
) -> bool:
    """Log waveform to W&B. Returns whether this call was allowed to log."""
    if step is None and pl_module is not None:
        trainer = getattr(pl_module, "trainer", None)
        if trainer is not None:
            step = trainer.global_step
    if not should_log_audio(pl_module, key, step, every_n_steps):
        return False
    import wandb
    if logger is not None and wandb.run is not None:
        audio = _waveform_to_wandb_audio(waveform, sample_rate, audio_format)
        wandb.log({key: audio}, step=step)
    return True


def log_text(logger, key: str, text: str):
    import wandb
    if logger is None or wandb.run is None:
        return
    wandb.run.summary[key] = text

