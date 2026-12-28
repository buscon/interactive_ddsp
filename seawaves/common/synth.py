"""Filtered-noise synth with 96 log-spaced bands, and its calibration.

Synth: each 192-sample frame of the given noise is filtered with its own
minimum-phase FIR filter (3841 taps from a 4096-point FFT, 11.7 Hz bins) and
the results are overlap-added. Minimum phase gives the resolution of a long
filter without its delay: a linear-phase filter within the 12 ms limit could
only have 1152 taps.

Calibration: uniform noise in [-1, 1] has variance 1/3, so the expected output
power in conditioning band b is a quadratic form ``mags @ Q[b] @ mags`` that
follows from the band filters' power responses. ``mags_from_levels`` and
``analyse`` solve for the four band gains that meet the wanted levels, including
the leakage between bands.

Everything here works under ``torch.jit.script``. The functions rebuild their
constant matrices on every call (3 to 9 ms); in a real-time path use the
modules ``LevelsToMags`` and ``SeaAnalyser``, which keep them.
"""
import math
from typing import NamedTuple, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from seawaves.common.bands import (
    band_kernels, band_levels_stream, band_response, one_pole)
from seawaves.common.config import BAND_EDGES_HZ, HOP, N_CTRL, SR

FFT = 4096
OUT_LEN = 21 * HOP                  # filtered frame: 4032 samples
TAPS = OUT_LEN - HOP + 1            # 3841
TAIL = OUT_LEN - HOP                # 3840
FADE = 768                          # taper at the end of the filter


def centres_hz(device: torch.device) -> torch.Tensor:
    """(96,) centres of the control bands, 40 to 24000 Hz, float64."""
    k = torch.arange(96, device=device, dtype=torch.float64) / 95.0
    return 40.0 * torch.exp(math.log(600.0) * k)


class Geometry(NamedTuple):
    """Constant matrices that link control bands, FFT bins and band filters."""
    bins: torch.Tensor      # (2049, 96) float32: control mags -> filter magnitude
    power: torch.Tensor     # (4, 96, 96) float64: expected band power (Q)
    member: torch.Tensor    # (4, 96) float64: band membership, sums to 1


def geometry(device: torch.device) -> Geometry:
    sub = 16                                    # fine-grid points per FFT bin
    n_bins = 2049
    f = torch.arange((n_bins - 1) * sub + 1, device=device,
                     dtype=torch.float64) * (48000.0 / 4096.0 / sub)
    pos = (torch.log(f.clamp(min=1.0) / 40.0) / math.log(600.0) * 95.0).clamp(0.0, 95.0)
    low = pos.floor().clamp(max=94.0)
    frac = pos - low
    index = low.long()
    # below the lowest centre the response falls like the 4th-order high-pass
    skirt = (f / 40.0).clamp(max=1.0).pow(4)
    band_power = band_response(f).abs().pow(2).transpose(0, 1)      # (fine, 4)

    # every FFT bin averages the fine grid over +-1 bin (triangular), so that
    # no control band falls between two bins
    bins = torch.zeros(n_bins, 96, dtype=torch.float64, device=device)
    band_w = torch.zeros(n_bins, 4, dtype=torch.float64, device=device)
    centre = torch.arange(n_bins, device=device) * sub
    last = f.shape[0] - 1
    for s in range(-sub + 1, sub):
        weight = (1.0 - abs(s) / float(sub)) / float(sub)
        j = (centre + s).abs()
        j = last - (last - j).abs()             # mirror at 0 Hz and at Nyquist
        i = index[j].unsqueeze(1)
        w = (weight * skirt[j]).unsqueeze(1)
        fr = frac[j].unsqueeze(1)
        bins.scatter_add_(1, i, w * (1.0 - fr))
        bins.scatter_add_(1, i + 1, w * fr)
        band_w += weight * band_power[j]

    sides = torch.full((n_bins,), 2.0, dtype=torch.float64, device=device)
    sides[0] = 1.0
    sides[-1] = 1.0
    scale = (sides / 4096.0 / 3.0).unsqueeze(1) * band_w            # noise variance 1/3
    power = torch.stack([bins.t().matmul(scale[:, b:b + 1] * bins) for b in range(4)])

    # gains change over half an octave around each band edge, not in a step
    centres = centres_hz(device)
    above = [torch.ones(96, dtype=torch.float64, device=device)]
    for edge in [200.0, 1000.0, 4000.0]:
        x = (torch.log2(centres / edge) / 0.5 + 0.5).clamp(0.0, 1.0)
        above.append(0.5 - 0.5 * torch.cos(math.pi * x))
    above.append(torch.zeros(96, dtype=torch.float64, device=device))
    member = torch.stack([above[b] - above[b + 1] for b in range(4)])
    return Geometry(bins.float(), power, member)


def band_forms(shape: torch.Tensor, geo: Geometry) -> torch.Tensor:
    """(..., 96) shape -> (..., 4, 4, 4): ``form[b, i, j]`` is the power in
    band b from the product of the parts of ``shape`` in bands i and j."""
    parts = shape.double().unsqueeze(-2) * geo.member               # (..., 4, 96)
    left = torch.matmul(parts.unsqueeze(-3), geo.power)             # (..., 4, 4, 96)
    return torch.matmul(left, parts.unsqueeze(-3).transpose(-1, -2))


def fit_levels(shape: torch.Tensor, form: torch.Tensor, geo: Geometry,
               levels_db: torch.Tensor) -> torch.Tensor:
    """Scale the four bands of ``shape`` so that the expected band levels are
    ``levels_db`` (B, T, 4). A level below what leaks in from the neighbouring
    bands cannot be reached; that band then stays at the leakage."""
    want = torch.pow(10.0, levels_db.double() / 10.0)
    own = torch.stack([form[..., b, b, b] for b in range(4)], dim=-1)
    gain = torch.sqrt(want / own.clamp(min=1e-30))
    for _ in range(12):
        got = torch.matmul(torch.matmul(gain.unsqueeze(-2).unsqueeze(-2), form),
                           gain.unsqueeze(-2).unsqueeze(-1)).squeeze(-1).squeeze(-1)
        gain = gain * torch.sqrt(want / got.clamp(min=1e-30)).clamp(0.1, 10.0)
    return (shape.double() * torch.matmul(gain, geo.member)).float()


def mags_from_levels(levels_db: torch.Tensor, template: torch.Tensor) -> torch.Tensor:
    """(B, T, 4) dB and a (96,) relative amplitude shape -> (B, T, 96) mags
    with which the synth output has those ``band_levels``. The scale of
    ``template`` does not matter."""
    geo = geometry(levels_db.device)
    shape = template.to(levels_db.device)
    return fit_levels(shape, band_forms(shape, geo), geo, levels_db)


class LevelsToMags(nn.Module):
    """``mags_from_levels`` with a fixed template and precomputed matrices."""

    def __init__(self, template: torch.Tensor):
        super().__init__()
        geo = geometry(torch.device("cpu"))
        shape = torch.as_tensor(template).detach().cpu().float()
        self.register_buffer("template", shape.clone())
        self.register_buffer("form", band_forms(shape, geo))
        self.register_buffer("bins", geo.bins)
        self.register_buffer("power", geo.power)
        self.register_buffer("member", geo.member)

    def forward(self, levels_db: torch.Tensor) -> torch.Tensor:
        geo = Geometry(self.bins, self.power, self.member)
        return fit_levels(self.template, self.form, geo, levels_db)


class SeaNoiseSynth(nn.Module):
    """Filters the given noise with 96 log-spaced band magnitudes per frame."""

    def __init__(self):
        super().__init__()
        self.register_buffer("bins", geometry(torch.device("cpu")).bins)
        taper = torch.ones(TAPS)
        ramp = (torch.arange(FADE) + 1.0) / (FADE + 1.0)
        taper[-FADE:] = torch.cos(0.5 * math.pi * ramp) ** 2
        self.register_buffer("taper", taper)
        fold = torch.zeros(FFT)                 # cepstrum -> minimum phase
        fold[0] = 1.0
        fold[1:FFT // 2] = 2.0
        fold[FFT // 2] = 1.0
        self.register_buffer("fold", fold)
        self.hop: int = HOP
        self.fft: int = FFT
        self.taps: int = TAPS
        self.out_len: int = OUT_LEN
        self.tail_len: int = TAIL

    @torch.jit.export
    def initial_tail(self, batch: int) -> torch.Tensor:
        """(B, 3840) zeros: the ringing of earlier frames still to be played."""
        return torch.zeros(batch, self.tail_len, device=self.taper.device)

    @torch.jit.export
    def impulse_responses(self, mags: torch.Tensor) -> torch.Tensor:
        """(..., 96) -> (..., 3841) minimum-phase filters."""
        h = torch.matmul(mags.float().clamp(min=0.0), self.bins.t())
        # floor for the logarithm: 100 dB below the frame's strongest bin
        h = h + 1e-5 * h.amax(dim=-1, keepdim=True) + 1e-8
        cepstrum = torch.fft.irfft(torch.log(h), n=self.fft) * self.fold
        spec = torch.fft.rfft(cepstrum)
        spec = torch.polar(torch.exp(spec.real), spec.imag)
        return torch.fft.irfft(spec, n=self.fft)[..., :self.taps] * self.taper

    def forward(self, mags: torch.Tensor, noise: torch.Tensor, tail: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        """mags (B, T, 96) >= 0, noise (B, T*192) in [-1, 1], tail from
        :meth:`initial_tail` or the previous call -> audio (B, T*192), tail."""
        B, T = mags.shape[0], mags.shape[1]
        n = T * self.hop
        if noise.shape[1] != n:
            raise ValueError("noise must have 192 samples per frame of mags")
        if T == 0:
            return noise, tail
        frames = noise.float().reshape(B, T, self.hop)
        ir = self.impulse_responses(mags)
        out = torch.fft.irfft(torch.fft.rfft(frames, n=self.fft)
                              * torch.fft.rfft(ir, n=self.fft), n=self.fft)
        ola = F.fold(out[:, :, :self.out_len].transpose(1, 2),
                     output_size=(1, n + self.tail_len),
                     kernel_size=(1, self.out_len), stride=(1, self.hop)
                     ).reshape(B, n + self.tail_len)
        ola = torch.cat([ola[:, :self.tail_len] + tail, ola[:, self.tail_len:]], dim=1)
        return ola[:, :n], ola[:, n:]


def analysis_weights(size: int, device: torch.device) -> torch.Tensor:
    """(size//2+1, 96): averages the bins of a ``size``-point spectrum around
    each control band centre."""
    f = torch.arange(size // 2 + 1, device=device,
                     dtype=torch.float64).unsqueeze(1) * (48000.0 / size)
    c = centres_hz(device).unsqueeze(0)
    width = (c * (math.exp(math.log(600.0) / 95.0) - 1.0)).clamp(min=48000.0 / size)
    w = (1.0 - (f - c).abs() / width).clamp(min=0.0)
    return (w / w.sum(dim=0, keepdim=True)).float()


class AnalysisTables(NamedTuple):
    kernels: torch.Tensor       # band filters
    long_weights: torch.Tensor  # (2049, 96) for the 4096-sample window
    short_weights: torch.Tensor  # (513, 96) for the 1024-sample window
    use_short: torch.Tensor     # (96,) 1 for centres above 1 kHz


def analysis_tables(device: torch.device) -> AnalysisTables:
    return AnalysisTables(
        band_kernels(device), analysis_weights(4096, device),
        analysis_weights(1024, device), (centres_hz(device) > 1000.0).float())


def window_power(ext: torch.Tensor, size: int, weights: torch.Tensor) -> torch.Tensor:
    """Variance density per control band in windows of ``size`` samples ending
    at every frame end. ``ext`` starts 8191 samples before the first frame."""
    window = torch.hann_window(size, device=ext.device)
    frames = ext[:, 8191 + 192 - size:].unfold(1, size, 192) * window
    spec = torch.fft.rfft(frames)
    power = (spec.real.pow(2) + spec.imag.pow(2)) / window.pow(2).sum()
    return torch.matmul(power, weights)


def analyse_stream(audio: torch.Tensor, state: torch.Tensor, tab: AnalysisTables,
                   geo: Geometry) -> Tuple[torch.Tensor, torch.Tensor]:
    """One step of :class:`SeaAnalyser` with its tables passed in."""
    outs = []
    band_state, smooth = state[:, :8195], state[:, 8195:]
    T = audio.shape[1] // 192
    for start in range(0, T, 512):
        x = audio[:, start * 192:min(start + 512, T) * 192].float()
        ext = torch.cat([band_state[:, :8191], x], dim=1)
        density = (window_power(ext, 4096, tab.long_weights) * (1.0 - tab.use_short)
                   + window_power(ext, 1024, tab.short_weights) * tab.use_short)
        density = one_pole(density, smooth, math.exp(-192.0 / (0.080 * 48000.0)))
        smooth = density[:, -1]
        levels, band_state = band_levels_stream(x, band_state, tab.kernels)
        shape = torch.sqrt(3.0 * density.clamp(min=1e-16))
        outs.append(fit_levels(shape, band_forms(shape, geo), geo, levels))
    if len(outs) == 0:
        return torch.zeros(audio.shape[0], 0, 96, device=audio.device), state
    return torch.cat(outs, dim=1), torch.cat([band_state, smooth], dim=1)


def analyse(audio: torch.Tensor) -> torch.Tensor:
    """(B, n) audio -> (B, n // HOP, 96) mags that make the synth follow the
    audio's spectrum, smoothed with the same 80 ms one-pole as the band levels,
    and with the audio's ``band_levels``. Causal; starts from silence."""
    state = torch.zeros(audio.shape[0], 8195 + 96, device=audio.device)
    return analyse_stream(audio, state, analysis_tables(audio.device),
                          geometry(audio.device))[0]


class SeaAnalyser(nn.Module):
    """Streaming ``analyse`` for pieces that are whole frames."""

    def __init__(self):
        super().__init__()
        cpu = torch.device("cpu")
        for tables in (analysis_tables(cpu), geometry(cpu)):
            for name, value in zip(tables._fields, tables):
                self.register_buffer(name, value)

    @torch.jit.export
    def initial_state(self, batch: int) -> torch.Tensor:
        return torch.zeros(batch, 8195 + 96, device=self.bins.device)

    def forward(self, audio: torch.Tensor, state: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        tab = AnalysisTables(self.kernels, self.long_weights, self.short_weights,
                             self.use_short)
        return analyse_stream(audio, state, tab,
                              Geometry(self.bins, self.power, self.member))


# TorchScript functions cannot read module globals, hence the literals above
assert (SR, HOP, N_CTRL) == (48000, 192, 96)
assert BAND_EDGES_HZ == (40.0, 200.0, 1000.0, 4000.0, 24000.0)
