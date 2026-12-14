"""whisperingCanopy (``01_canopy.scd``; voice_formulas.md section 5).

Voices 0..2 wind, 3..4 the sum and difference tones of the ring modulator
(continuous); 5..6 water drops and 7 the touch ring modulator (harmonics 1, 2).

Free-running LFOs (internal phase accumulators):
  0  vibrato     lfoDepth * sin(lfoRate)            + Hz on voices 0..2
  1  hl          0.3 lfoDepth * sin(0.9 lfoRate)    + Hz on voices 3, 4
  2  pitchLfo    1 + lin(t,0,40,.005,.1) sin(0.1)   x pitch of voices 3, 4

The touch envelopes (the noise one too) are ``EnvGen.kr``.

The two lag states hold the two ``.lag(0.5)`` terms of ``ampScale``.

The patch outputs 0 Hz until the first touch (``canopy:92``); the model treats
``root <= 0`` as silent.
"""
from typing import Tuple

import torch

from polyddsp.model.sounds.base import SoundSpec, lin, linexp

# nominal values of the two WhiteNoise pitch shifts (canopy:63,68)
TOUCH_SHIFT = 1.01
HARMONIC_SHIFT = 1.015


class WhisperingCanopy(SoundSpec):
    def __init__(self):
        super().__init__(
            name="whisperingCanopy", patch_stem="01_canopy",
            partials=[(1.0,)] * 7 + [(1.0, 2.0)],
            n_continuous=5, n_harmonics=4,
            touch_envs=[(0.01, 0.3), (0.01, 0.3), (0.01, 0.5)],
            noise_env=(0.01, 0.1),
            lag_s=(0.5, 0.5), lag_init=(0.2, 0.3), velocity_from_lag=False,
            lfo_add=[(0, 1, 2), (3, 4), ()], lfo_mul=[(), (), (3, 4)],
            delays=(1920, 0), env_rate="kr")
        self.touch_shift = TOUCH_SHIFT
        self.harmonic_shift = HARMONIC_SHIFT

    @torch.jit.export
    def lag_inputs(self, p: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # the lag is applied to each clipped linlin term, not to p (canopy:20)
        return lin(p, 0.01, 0.2, 0.2, 0.3), lin(p, 0.2, 0.95, 0.3, 1.0)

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
        layer = amp_scale * 0.2 * p
        nominal = torch.stack([
            0.3 * layer, 0.3 * layer, 0.3 * layer, 0.2 * layer, 0.2 * layer,
            0.5 * one, 0.5 * one, 0.05 * one], dim=1)
        depth = torch.stack([
            lfo_depth, 0.3 * lfo_depth, lin(timer, 0.0, 40.0, 0.005, 0.1)], dim=-1)
        rate = torch.stack([lfo_rate, 0.9 * lfo_rate, 0.1 * one], dim=-1)
        return mult, nominal, depth, rate
