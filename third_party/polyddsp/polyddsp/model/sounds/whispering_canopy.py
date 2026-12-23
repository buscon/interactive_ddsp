"""whisperingCanopy (``01_canopy.scd``; voice_formulas.md section 5).

Voices 0..2 wind, 3..4 the sum and difference tones of the ring modulator
(continuous); 5..6 water drops and 7 the touch ring modulator (harmonics 1, 2).

Free-running LFOs (internal phase accumulators):
  0  vibrato     lfoDepth * sin(lfoRate)            + Hz on voices 0..2
  1  hl          0.3 lfoDepth * sin(0.9 lfoRate)    + Hz on voices 3, 4
  2  pitchLfo    1 + lin(t,0,40,.005,.1) sin(0.1)   x pitch of voices 3, 4
  3  filterLfo   1 + 0.5 sin(0.03)                  x cutoff of the output RLPF

The RLPF of the continuous layer enters the nominal levels as its gain at the
current frequency of every continuous voice (``filter_gain``): near proximity 0
the LFO moves the level by about 9 dB at the root. The touch filter is static.

Levels are those of the mono mix 0.5 (L + R): ``Pan2`` gives -3 dB per side, and
in the touch layer the ring modulator and the noise are in both of the two
channels that the NodeProxy folds together, so they count twice.

LFO and oscillator phases are free-running and not recorded. ``start_phases``
turns the entry of a phase table (``phases.json``, see README_MULTIVOICE.md) into
the phases at a given sample. Without one, everything starts at phase 0, as the
patch itself does when it is started. Not modelled: the swells of the water
noise (``Impulse.kr``, 0.1 to 3 Hz).

The touch envelopes (the noise one too) are ``EnvGen.kr``.

The two lag states hold the two ``.lag(0.5)`` terms of ``ampScale``.

The patch outputs 0 Hz until the first touch (``canopy:92``); the model treats
``root <= 0`` as silent.
"""
import math
from typing import Tuple

import torch

from polyddsp.model.sounds.base import SoundSpec, lin, linexp

# nominal values of the two WhiteNoise pitch shifts (canopy:63,68)
TOUCH_SHIFT = 1.01
HARMONIC_SHIFT = 1.015
PAN = math.sqrt(0.5)             # Pan2, centre
PITCH_LFO_HZ, FILTER_LFO_HZ = 0.1, 0.03


class WhisperingCanopy(SoundSpec):
    def __init__(self):
        super().__init__(
            name="whisperingCanopy", patch_stem="01_canopy",
            partials=[(1.0,)] * 7 + [(1.0, 2.0)],
            n_continuous=5, n_harmonics=4,
            touch_envs=[(0.01, 0.3), (0.01, 0.3), (0.01, 0.5)],
            noise_env=(0.01, 0.1),
            lag_s=(0.5, 0.5), lag_init=(0.2, 0.3), velocity_from_lag=False,
            lfo_add=[(0, 1, 2), (3, 4), (), ()], lfo_mul=[(), (), (3, 4), ()],
            delays=(1920, 0), env_rate="kr",
            filter_lfo=3)
        self.touch_shift = TOUCH_SHIFT
        self.harmonic_shift = HARMONIC_SHIFT
        self.pan = PAN

    @torch.jit.export
    def lag_inputs(self, p: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # the lag is applied to each clipped linlin term, not to p (canopy:20)
        return lin(p, 0.01, 0.2, 0.2, 0.3), lin(p, 0.2, 0.95, 0.3, 1.0)

    @torch.jit.export
    def filter_gain(self, p: torch.Tensor, voice_hz: torch.Tensor,
                    lfo: torch.Tensor) -> torch.Tensor:
        """Magnitude of SC's ``RLPF`` (FilterUGens.cpp) at ``voice_hz``, written
        without differences of nearly equal numbers; 1 for the touch voices."""
        w0 = (linexp(p, 0.2, 0.95, 200.0, 2000.0) * (1.0 + lfo)
              * (2.0 * math.pi / 48000.0)).unsqueeze(1)
        damp = torch.tan(0.5 * w0 * lin(p, 0.2, 0.95, 0.3, 0.9).unsqueeze(1))
        w = voice_hz * (2.0 * math.pi / 48000.0)
        real = -2.0 * torch.sin(0.5 * (w + w0)) * torch.sin(0.5 * (w - w0))
        gain = (2.0 * torch.sin(0.5 * w0).square() * torch.cos(0.5 * w).square()
                / torch.sqrt(real.square() + (damp * torch.sin(w)).square()))
        return torch.cat([gain[:, :self.n_continuous],
                          torch.ones_like(gain[:, self.n_continuous:])], dim=1)

    @torch.jit.unused
    def start_phases(self, entry: dict, root_hz, timer, sr: int = 48000):
        """(LFO phases, partial phases) in radians after the samples
        ``root_hz``, ``timer`` that follow the moment ``entry`` describes."""
        seconds = len(root_hz) / sr
        turns = float((1.0 + (0.3 * timer.astype("float64")).clip(1.0, 30.0)).sum()) / sr
        origin = entry["origin_s"] + seconds
        beat = entry["theta"] + 2 * math.pi * 0.01 * float(root_hz.astype("float64").sum()) / sr
        lfos = [entry["vibrato"] + 2 * math.pi * turns,
                entry["harmonic"] + 2 * math.pi * 0.9 * turns,
                2 * math.pi * PITCH_LFO_HZ * origin, 2 * math.pi * FILTER_LFO_HZ * origin]
        partials = [0.0, beat, -beat] + [0.0] * 6
        return ([v % (2 * math.pi) for v in lfos], [v % (2 * math.pi) for v in partials])

    def forward(self, p: torch.Tensor, timer: torch.Tensor, detune: torch.Tensor,
                lag0: torch.Tensor, lag1: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        one = torch.ones_like(p)
        amp_scale = lag0 + lag1
        lfo_rate = 1.0 + (0.3 * timer).clamp(1.0, 30.0)
        lfo_depth = (0.5 * timer).clamp(0.0, 20.0)
        shift = lin(p, 0.2, 0.95, 1.0, 1.1) * linexp(timer, 1.0, 40.0, 1.0, 1.5)
        mult = torch.stack([
            one, 1.01 * one, 0.99 * one, 2.5 * shift, 1.5 * shift,
            self.touch_shift * one, 1.02 * self.touch_shift * one,
            self.harmonic_shift * one], dim=1)
        layer = self.pan * amp_scale * 0.2 * p
        nominal = torch.stack([
            0.3 * layer, 0.3 * layer, 0.3 * layer, 0.2 * layer, 0.2 * layer,
            self.pan * 0.5 * one, self.pan * 0.5 * one, self.pan * 0.1 * one], dim=1)
        depth = torch.stack([
            lfo_depth, 0.3 * lfo_depth, lin(timer, 0.0, 40.0, 0.005, 0.1),
            0.5 * one], dim=-1)
        rate = torch.stack([lfo_rate, 0.9 * lfo_rate, 0.1 * one, 0.03 * one], dim=-1)
        return mult, nominal, depth, rate
