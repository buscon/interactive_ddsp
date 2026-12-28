"""Revised interactive sea controls; the original mapper remains the reference.

Two additional float64 state columns hold integer and fractional background
source position separately, avoiding loss of fraction at long run times.
Touch timing and the noise clock still use the original output-frame position.
The shared vectorized smoother can produce chunk-dependent rounding at
adversarial float64 half-tick values; nn.ar controls are float32. Position
error in this case must be compared separately from abrupt bank content.
"""
from typing import List, Tuple

import torch
import torch.nn as nn

from seawaves.common.controls import SeaControlMapper, one_pole_1d, put


class SeaControlMapperV2(nn.Module):
    def __init__(self, bank: dict):
        super().__init__()
        self.mapper = SeaControlMapper(bank)
        # Candidate: +10 dB against the same near-field background, versus +8 dB.
        self.mapper.wave_gain.add_(2.0)

    @torch.jit.export
    def initial_state(self, batch: int, seed: int) -> torch.Tensor:
        original = self.mapper.initial_state(batch, seed)
        return torch.cat((original, torch.zeros(batch, 2, dtype=torch.float64,
                                                device=original.device)), dim=1)

    def forward(self, sensor: torch.Tensor, gate: torch.Tensor, state: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, frames = gate.shape[0], gate.shape[1]
        if state.shape[1] != 9 + 3 * self.mapper.slots:
            raise ValueError("invalid V2 mapper state width; initialize fresh state")
        state = state.double().clone()
        if frames == 0:
            empty = torch.zeros(batch, 0, 4, device=gate.device)
            return empty, empty, state
        sensor = torch.nan_to_num(sensor.double(), nan=0.0, posinf=0.0, neginf=0.0).clamp(0, 1)
        gate = torch.nan_to_num(gate.double(), nan=0.0, posinf=0.0, neginf=0.0)
        # A sampled gate is max-pooled by to_frames: even a one-sample tap
        # overrides the frame's proximity. SC also maintains this invariant.
        sensor = torch.maximum(sensor, (gate > 0.5).double())
        backgrounds = torch.jit.annotate(List[torch.Tensor], [])
        waves = torch.jit.annotate(List[torch.Tensor], [])
        for b in range(batch):
            st = state[b]
            pos = int(st[1])
            y0 = sensor[b, 0:1] if pos == 0 else st[2:3]
            k = one_pole_1d(sensor[b], y0, self.mapper.smooth_coef)
            speed = 0.5 + 0.5 * k
            # Fixed-point increments ensure a position sum is independent of
            # callback partitioning. 2**32 ticks/frame keeps quantisation below
            # 1.2e-10 frames per output frame and remains exact in float64 state.
            scale = 4294967296
            increments = torch.round(speed * float(scale)).long()
            accumulated = torch.cumsum(increments, 0)
            local = torch.round(st[-1] * float(scale)).long() + accumulated - increments
            local_lo = torch.div(local, scale, rounding_mode="floor")
            lo = local_lo + int(st[-2])
            first = int(lo[0])
            last = int(lo[-1])
            power = self.mapper.background_power(int(st[0]), first, last - first + 2)
            frac = ((local - local_lo * scale).double() / float(scale)).unsqueeze(1)
            bg = power[lo - first] * (1.0 - frac) + power[lo - first + 1] * frac
            backgrounds.append(10.0 * torch.log10(bg.clamp(min=1e-12))
                               + self.mapper.proximity_db(k))
            wave = self.mapper.wave_power(st, gate[b], pos)
            waves.append(10.0 * torch.log10(wave.clamp(min=1e-12)))
            put(st, 1, pos + frames)
            st[2].copy_(k[-1])
            st[3].copy_(gate[b, -1])
            end = torch.round(st[-1] * float(scale)).long() + accumulated[-1]
            whole = torch.div(end, scale, rounding_mode="floor")
            st[-2].add_(whole.double())
            st[-1].copy_((end - whole * scale).double() / float(scale))
        return torch.stack(backgrounds).float(), torch.stack(waves).float(), state
