"""harmonicSwarm, current patch (``03_harmonicSwarm.scd``; voice_formulas.md
section 7). Not valid for the v6 recordings, which used an older patch.

Voices 0..14 are the note voices (partials ``[1, 1.5, 2.7, 3.3]``), 15..17 the
touch sines. LFO 0 is the free-running ``SinOsc(0.1 + 0.03 t)`` shared by all
note voices. The touch source's ``SinOsc(0.2)`` of +-0.3 % is not modelled.
The patch has no noise layer. The touch envelopes are ``EnvGen.kr``.
"""
from typing import Tuple

import torch

from polyddsp.model.sounds.base import SoundSpec, lin

DEGREES = (0, 3, 5, 7, 10)               # minor pentatonic
NOTE_RATIOS = tuple(g * 2.0 ** (d / 12.0) for g in (1.5, 1.0, 2.0) for d in DEGREES)
PARTIALS = (1.0, 1.5, 2.7, 3.3)
PARTIAL_LEVELS = (1.0, 0.3, 0.15, 0.07)
TOUCH_RATIOS = (1.5 * 1.25, 1.5 * 1.35, 1.5 * 1.65)
TOUCH_LEVELS = (0.3, 0.15, 0.07)


class HarmonicSwarm(SoundSpec):
    def __init__(self):
        super().__init__(
            name="harmonicSwarm", patch_stem="03_harmonicSwarm",
            partials=[PARTIALS] * 15 + [(1.0,)] * 3,
            oracle=[PARTIAL_LEVELS] * 15 + [(1.0,)] * 3,
            n_continuous=15, n_harmonics=4,
            touch_envs=[(0.001, 0.5), (0.001, 0.7), (0.001, 0.9)],
            velocity_from_lag=False, lfo_mul=[tuple(range(15))],
            delays=(1920, 1920), env_rate="kr")
        self.register_buffer("ratios", torch.tensor(NOTE_RATIOS + TOUCH_RATIOS),
                             persistent=False)
        self.register_buffer("threshold", torch.arange(15) / 15.0, persistent=False)
        self.register_buffer("touch_levels", torch.tensor(TOUCH_LEVELS), persistent=False)

    @torch.jit.export
    def lag_inputs(self, p: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return p, p                      # the patch has no lag

    def forward(self, p: torch.Tensor, timer: torch.Tensor, detune: torch.Tensor,
                lag0: torch.Tensor, lag1: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T = p.shape
        mult = self.ratios.view(1, 18, 1).expand(B, 18, T)
        lo = self.threshold.view(1, 15, 1)
        # voice i is silent until p > i / 15
        ramp = ((p.unsqueeze(1) - lo) / (1.0 - lo)).clamp(0.0, 1.0)
        notes = 0.4 * ramp * 0.1
        touch = self.touch_levels.view(1, 3, 1).expand(B, 3, T)
        nominal = torch.cat([notes, touch], dim=1)
        depth = (0.003 + 0.008 * timer).unsqueeze(-1)
        rate = (0.1 + 0.03 * timer).unsqueeze(-1)
        return mult, nominal, depth, rate
