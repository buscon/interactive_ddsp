"""Levels in the four conditioning bands.

The band filters are 6th-order Butterworth pairs, applied as FIR filters: the
first 8192 samples of their impulse response, computed in float64. A float32
recursive filter at 40 Hz and 48 kHz is inaccurate; a convolution is not. It
runs in float64, because float32 FFT rounding would show in a band that is 80 dB
below another. The filters are minimum phase, so they add almost no delay, and their power
responses add up to that of a 40 Hz high-pass.

Everything here works under ``torch.jit.script``. ``band_levels`` treats the
audio as preceded by silence; ``BandLevels`` carries its state between calls.
"""
import math
from typing import Tuple

import torch
import torch.nn as nn

from seawaves.common.config import BAND_EDGES_HZ, HOP, SR


def band_response(freq_hz: torch.Tensor) -> torch.Tensor:
    """(F,) Hz -> (4, F) complex128 frequency responses of the band filters."""
    f = freq_hz.double()
    warped = torch.tan(math.pi * f / 48000.0)
    edges = [40.0, 200.0, 1000.0, 4000.0]
    lows, highs = [], []
    for fc in edges:
        t = warped / math.tan(math.pi * fc / 48000.0)
        lo = torch.ones_like(t).to(torch.complex128)
        hi = torch.ones_like(t).to(torch.complex128)
        for k in range(3):
            damping = 2.0 * math.sin((2 * k + 1) * math.pi / 12.0)
            den = torch.complex(1.0 - t * t, damping * t)
            lo = lo / den
            hi = hi * torch.complex(-t * t, torch.zeros_like(t)) / den
        lows.append(lo)
        highs.append(hi)
    # the last band ends at Nyquist and needs no low-pass
    return torch.stack([highs[0] * lows[1], highs[1] * lows[2],
                        highs[2] * lows[3], highs[3]])


def band_kernels(device: torch.device) -> torch.Tensor:
    """(4, 8192) float64 impulse responses of the band filters."""
    n = 65536
    f = torch.arange(n // 2 + 1, device=device, dtype=torch.float64) * (48000.0 / n)
    return torch.fft.irfft(band_response(f), n=n)[:, :8192]


def one_pole(x: torch.Tensor, y0: torch.Tensor, a: float) -> torch.Tensor:
    """``y[k] = a*y[k-1] + (1-a)*x[k]`` along dim 1 of (B, T, C) with
    ``y[-1] = y0`` (B, C). Exact and without a Python loop over frames; float64
    inside, in pieces short enough that ``a**-T`` cannot overflow."""
    outs = []
    y = y0.double()
    for start in range(0, x.shape[1], 2048):
        part = x[:, start:start + 2048].double()
        k = torch.arange(part.shape[1], device=x.device, dtype=torch.float64)
        decay = torch.exp(math.log(a) * k).view(1, -1, 1)
        acc = torch.cumsum(part / decay, dim=1) * (1.0 - a) + a * y.unsqueeze(1)
        out = acc * decay
        y = out[:, -1]
        outs.append(out)
    if len(outs) == 0:
        return x
    return torch.cat(outs, dim=1).to(x.dtype)


def next_pow2(n: int) -> int:
    size = 1
    while size < n:
        size *= 2
    return size


def band_levels_stream(audio: torch.Tensor, state: torch.Tensor,
                       kernels: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """One step of :class:`BandLevels` with the kernels passed in."""
    B = audio.shape[0]
    T = audio.shape[1] // 192
    past = kernels.shape[1] - 1
    tail, power = state[:, :past], state[:, past:]
    outs = []
    for start in range(0, T, 2048):
        frames = min(2048, T - start)
        n = frames * 192
        x = torch.cat([tail, audio[:, start * 192:start * 192 + n].float()], dim=1)
        size = next_pow2(past + n)
        spec = torch.fft.rfft(x.double(), n=size).unsqueeze(1) * torch.fft.rfft(kernels, n=size)
        y = torch.fft.irfft(spec, n=size)[:, :, past:past + n]
        ms = y.reshape(B, 4, frames, 192).pow(2).mean(dim=-1).transpose(1, 2)
        smooth = one_pole(ms.float(), power, math.exp(-192.0 / (0.080 * 48000.0)))
        outs.append(10.0 * torch.log10(smooth.clamp(min=1e-12)))
        tail, power = x[:, -past:], smooth[:, -1]
    if len(outs) == 0:
        return torch.zeros(B, 0, 4, device=audio.device), state
    return torch.cat(outs, dim=1), torch.cat([tail, power], dim=1)


def band_levels(audio: torch.Tensor) -> torch.Tensor:
    """(B, n) audio -> (B, n // HOP, 4) dB of mean-square power per band,
    smoothed with a causal 80 ms one-pole, not below -120 dB. Frame k uses only samples before
    ``(k+1)*HOP``. Starts from silence, so the first 0.3 s read low."""
    state = torch.zeros(audio.shape[0], 8192 - 1 + 4, device=audio.device)
    return band_levels_stream(audio, state, band_kernels(audio.device))[0]


class BandLevels(nn.Module):
    """Streaming ``band_levels`` for pieces that are whole frames."""

    def __init__(self):
        super().__init__()
        self.register_buffer("kernels", band_kernels(torch.device("cpu")))

    @torch.jit.export
    def initial_state(self, batch: int) -> torch.Tensor:
        """(B, 8195): the last 8191 samples and the smoothed power per band."""
        return torch.zeros(batch, self.kernels.shape[1] + 3, device=self.kernels.device)

    def forward(self, audio: torch.Tensor, state: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        return band_levels_stream(audio, state, self.kernels)


# TorchScript functions cannot read module globals, hence the literals above
assert (SR, HOP) == (48000, 192)
assert BAND_EDGES_HZ == (40.0, 200.0, 1000.0, 4000.0, 24000.0)
