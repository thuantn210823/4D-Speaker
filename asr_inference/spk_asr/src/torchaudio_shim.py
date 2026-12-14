"""Fallback for environments where torchaudio is installed but its C++ library cannot load
(e.g. NVIDIA NGC containers with a custom torch build: `OSError: Could not load ... libtorchaudio.so`).

Granite Speech's feature extractor only needs `torchaudio.transforms.MelSpectrogram`; this module
re-implements it with plain torch ops (same defaults as torchaudio: hann window, center + reflect pad,
power 2, HTK mel scale, no filter-bank norm). `install_if_needed()` registers it as `torchaudio`
in sys.modules only when the real one fails to import.
"""
import logging
import math
import sys
import types

import torch

log = logging.getLogger(__name__)


def _hz_to_mel(f):
    return 2595.0 * math.log10(1.0 + f / 700.0)


def melscale_fbanks(n_freqs, f_min, f_max, n_mels, sample_rate):
    all_freqs = torch.linspace(0, sample_rate // 2, n_freqs)
    m_pts = torch.linspace(_hz_to_mel(f_min), _hz_to_mel(f_max), n_mels + 2)
    f_pts = 700.0 * (10 ** (m_pts / 2595.0) - 1.0)
    f_diff = f_pts[1:] - f_pts[:-1]
    slopes = f_pts.unsqueeze(0) - all_freqs.unsqueeze(1)
    down = -slopes[:, :-2] / f_diff[:-1]
    up = slopes[:, 2:] / f_diff[1:]
    return torch.clamp(torch.min(down, up), min=0.0)  # (n_freqs, n_mels)


class MelSpectrogram(torch.nn.Module):
    def __init__(self, sample_rate=16000, n_fft=400, win_length=None, hop_length=None, f_min=0.0, f_max=None,
                 n_mels=128, power=2.0, center=True, pad_mode="reflect", **_):
        super().__init__()
        self.n_fft, self.power, self.center, self.pad_mode = n_fft, power, center, pad_mode
        self.win_length = win_length or n_fft
        self.hop_length = hop_length or self.win_length // 2
        self.register_buffer("window", torch.hann_window(self.win_length))
        self.register_buffer("fb", melscale_fbanks(n_fft // 2 + 1, f_min, f_max or sample_rate / 2, n_mels, sample_rate))

    def forward(self, wav):
        # always CPU: GPU FFT can be unavailable (stub cuFFT in some containers); cost is negligible
        dev = wav.device
        wav = wav.cpu()
        shape = wav.shape
        x = wav.reshape(-1, shape[-1])
        spec = torch.stft(x, self.n_fft, self.hop_length, self.win_length, self.window.cpu(), center=self.center,
                          pad_mode=self.pad_mode, normalized=False, onesided=True, return_complex=True)
        spec = spec.abs().pow(self.power)                                  # (B, freq, time)
        mel = torch.matmul(spec.transpose(-1, -2), self.fb.cpu()).transpose(-1, -2)  # (B, n_mels, time)
        return mel.reshape(shape[:-1] + mel.shape[-2:]).to(dev)


def install_if_needed():
    try:
        import torchaudio  # noqa: F401
        torchaudio.transforms.MelSpectrogram  # noqa: B018
        return False
    except (OSError, ImportError, AttributeError) as e:
        for k in [k for k in sys.modules if k == "torchaudio" or k.startswith("torchaudio.")]:
            del sys.modules[k]
        import importlib.machinery
        mod = types.ModuleType("torchaudio")
        mod.__spec__ = importlib.machinery.ModuleSpec("torchaudio", None)
        mod.__version__ = "0.0.0-shim"
        mod.transforms = types.SimpleNamespace(MelSpectrogram=MelSpectrogram)
        mod.functional = types.SimpleNamespace(melscale_fbanks=melscale_fbanks)
        sys.modules["torchaudio"] = mod
        log.warning("torchaudio unusable (%s) -> using built-in MelSpectrogram shim", str(e).splitlines()[0][:120])
        return True
