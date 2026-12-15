"""mossAndMist (``05_moss_and_mist.scd``; voice_formulas.md section 6).

Voices 0..3 are hum harmonics 1..4 (their LFNoise1 drift can be supplied as
``movement``); voice 4, the "upper hum", has pitch ``f`` and partials 5..12
with oracle weights proportional to ``1 / k`` (it does not follow the
per-harmonic drift). Voice 5 is the touch strike at pitch ``2 f`` with partials
``[1, 2.02, 3.5]``. The oracle plays only the sine at ratio 1: the three
``Ringz`` modes are noise excited and have no closed-form level.

Harmonics 13..36 of the patch are not modelled. To check once a v7 dataset is
recorded: the residual energy above ``12.5 f`` of the continuous stem must be
at least 40 dB below the hum. Offline renders give 45 to 56 dB with the breeze
muted, but only 26 to 50 dB with it (the breeze is noise reaching above
``12.5 f``, which the noise synth covers), so measure on the harmonic part.
"""
from typing import Tuple

import torch

from polyddsp.model.sounds.base import SoundSpec, lin

UPPER = tuple(range(5, 13))                      # harmonics of the upper hum
UPPER_SUM = sum(1.0 / k for k in UPPER)


class MossAndMist(SoundSpec):
    def __init__(self, pitch_drift: bool = False, noise_flutter: bool = False,
                 slow_breathing: bool = False):
        active = pitch_drift or noise_flutter or slow_breathing
        super().__init__(
            name="mossAndMist", patch_stem="05_moss_and_mist",
            partials=[(1.0,)] * 4 + [UPPER, (1.0, 2.02, 3.5)],
            oracle=([(1.0,)] * 4 + [tuple((1.0 / k) / UPPER_SUM for k in UPPER),
                                    (1.0, 0.0, 0.0)]),
            n_continuous=5, n_harmonics=8,
            touch_envs=[(0.05, 0.8)], movement_voices=(0, 1, 2, 3),
            delays=(0, 0),
            lfo_mul=([(0,), (1,), (2,), (3,), (4,), (), (), (), ()]
                     if active and pitch_drift else
                     [(), (), (), (), (), (), (), (), ()] if active else ()))
        self.ablation_active = active
        self.pitch_drift = pitch_drift
        self.noise_flutter = noise_flutter
        self.slow_breathing = slow_breathing
        self.register_buffer("ablation_rates", torch.tensor(
            [0.11, 0.17, 0.23, 0.31, 0.41, 2.3, 3.7, 5.9, 0.2]),
            persistent=False)
        self.register_buffer("harmonic", torch.tensor([1.0, 2.0, 3.0, 4.0]),
                             persistent=False)
        self.upper_sum = UPPER_SUM

    @torch.jit.export
    def lag_inputs(self, p: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return p, p                      # proxAudio.lag(0.2); the second is unused

    def forward(self, p: torch.Tensor, timer: torch.Tensor, detune: torch.Tensor,
                lag0: torch.Tensor, lag1: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T = p.shape
        k = self.harmonic.view(1, 4, 1)
        one = torch.ones(B, 1, T, device=p.device, dtype=p.dtype)
        mult = torch.cat([k.expand(B, 4, T), one, 2.0 * one], dim=1)
        hum = (lin(p, 0.0, 1.0, 0.2, 1.2) * 0.18 * (1.0 - 0.25 * p) * lag0 * 0.8)
        upper = hum.unsqueeze(1) * self.upper_sum
        nominal = torch.cat([hum.unsqueeze(1) / k, upper, 0.3 * 0.6 * one], dim=1)
        if self.ablation_active:
            drift = p * (0.01 + 0.006 * timer).clamp(0.0, 0.15)
            drift = drift if self.pitch_drift else torch.zeros_like(p)
            flutter = 0.18 * p if self.noise_flutter else torch.zeros_like(p)
            breath = 0.175 * p if self.slow_breathing else torch.zeros_like(p)
            depth = torch.cat([drift.unsqueeze(-1).expand(B, T, 5),
                               flutter.unsqueeze(-1).expand(B, T, 3),
                               breath.unsqueeze(-1)], dim=-1)
            rate = self.ablation_rates.view(1, 1, 9).expand(B, T, 9)
            return mult, nominal, depth, rate
        none = p.new_zeros(B, T, 0)
        return mult, nominal, none, none
