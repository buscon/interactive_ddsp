"""forestPad (voice_formulas.md section 4). Voices 0..7 are continuous, 8..13
touch. Pitch multiplier = base * (1 + sign * detune)."""
import math
from typing import Tuple

import torch

from polyddsp.model.sounds.base import SoundSpec

N_CONTINUOUS_FOREST = 8
N_VOICES_FOREST = 14
N_HARMONICS_FOREST = 8
PITCH_BASE = (1.0, 0.5, 1.5, 2.01, 3.02, 4.03, 4.01, 5.03,
              0.6, 1.2, 1.608, 2.416, 3.224, 1.0)
PITCH_DETUNE_SIGN = (0.0, 1.0, -1.0, -1.0, -1.0, -1.0, 0.0, 0.0,
                     0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
# drone voices 0..5: lin(p,0,1,lo,hi) * 0.25 * lag0.2(p) * 0.5
DRONE_LEVEL_LO = (0.10, 0.05, 0.03, 0.02, 0.01, 0.005)
DRONE_LEVEL_HI = (0.30, 0.20, 0.15, 0.20, 0.15, 0.10)
TRIANGLE_VOICES = (2, 9)
MOVEMENT_VOICES = (0, 13)                # f * LFNoise2 voices
TOUCH_LEVEL = 0.05


class ForestPad(SoundSpec):
    def __init__(self):
        partials = [(1.0, 3.0, 5.0, 7.0) if v in TRIANGLE_VOICES else (1.0,)
                    for v in range(N_VOICES_FOREST)]
        super().__init__(
            name="forestPad", patch_stem="02_forestPad", partials=partials,
            n_continuous=N_CONTINUOUS_FOREST, n_harmonics=N_HARMONICS_FOREST,
            touch_envs=[(0.01, 3.5)] * (N_VOICES_FOREST - N_CONTINUOUS_FOREST),
            movement_voices=MOVEMENT_VOICES, lag_s=(0.2, 3.0), delays=(960, 0))
        self.register_buffer("base", torch.tensor(PITCH_BASE), persistent=False)
        self.register_buffer("sign", torch.tensor(PITCH_DETUNE_SIGN), persistent=False)
        self.register_buffer("lo", torch.tensor(DRONE_LEVEL_LO), persistent=False)
        self.register_buffer("hi", torch.tensor(DRONE_LEVEL_HI), persistent=False)

    def tables(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ratios, mask, _ = super().tables()
        # oracle partial amplitudes: sine 1, triangle 8 / (pi^2 k^2)
        oracle = mask.float()
        for v in TRIANGLE_VOICES:
            used_h = mask[v]
            oracle[v, used_h] = 8.0 / (math.pi ** 2 * ratios[v, used_h] ** 2)
        return ratios, mask, oracle

    @torch.jit.export
    def lag_inputs(self, p: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return p, p                      # proximity.lag(0.2), Lag(proximity, 3)

    @torch.jit.export
    def pitch_multipliers(self, detune: torch.Tensor) -> torch.Tensor:
        """(B, T) detune -> (B, V, T) voice pitch / root."""
        return (self.base.view(1, -1, 1)
                * (1.0 + self.sign.view(1, -1, 1) * detune.unsqueeze(1)))

    @torch.jit.export
    def nominal_levels(self, p: torch.Tensor, p_out: torch.Tensor,
                       p_lag3: torch.Tensor) -> torch.Tensor:
        """(B, V, T) nominal levels without pan law. Touch voices get the
        constant part only; their envelope is applied at audio rate."""
        B, T = p.shape
        pc = p.clamp(0.0, 1.0).unsqueeze(1)
        lo = self.lo.view(1, -1, 1)
        hi = self.hi.view(1, -1, 1)
        drone = (lo + (hi - lo) * pc) * 0.25 * p_out.unsqueeze(1) * 0.5
        shimmer = (0.01 * p_lag3 * p_out * 0.5).unsqueeze(1).expand(B, 2, T)
        touch = torch.full((B, 6, T), 0.05, device=p.device, dtype=p.dtype)
        return torch.cat([drone, shimmer, touch], dim=1)

    def forward(self, p: torch.Tensor, timer: torch.Tensor, detune: torch.Tensor,
                lag0: torch.Tensor, lag1: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """(B, T) controls -> pitch multipliers (B, V, T), nominal levels
        (B, V, T), LFO depth and rate (B, T, 0)."""
        none = p.new_zeros(p.shape[0], p.shape[1], 0)
        return (self.pitch_multipliers(detune),
                self.nominal_levels(p, lag0, lag1), none, none)
