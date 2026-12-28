"""Finite, streaming-safe fade for the complete sea mix."""
from typing import List, Tuple

import torch
import torch.nn as nn


class SeaSilenceEnvelope(nn.Module):
    """Fade between zero and one in 50 frames (200 ms at 250 Hz).

    Controls are raw frame-level proximity and separately pooled touch.
    State comprises gain, initialization flag, release-start gain and age.
    Apply the returned sample-rate gain *after* summing every audio stem.
    """

    @torch.jit.export
    def initial_state(self, batch: int) -> torch.Tensor:
        return torch.zeros(batch, 4, dtype=torch.float64)

    def forward(self, control: torch.Tensor, touch: torch.Tensor, state: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        state = state.double().clone()
        control = torch.nan_to_num(control.double(), nan=0.0, posinf=0.0, neginf=0.0)
        touch = torch.nan_to_num(touch.double(), nan=0.0, posinf=0.0, neginf=0.0)
        gain, initialized = state[:, 0], state[:, 1]
        release_start, age = state[:, 2], state[:, 3]
        ramp = torch.arange(1, 193, device=control.device, dtype=torch.float64) / 192.0
        out = torch.jit.annotate(List[torch.Tensor], [])
        for i in range(control.shape[1]):
            touching = touch[:, i] > 0.5
            active = (control[:, i] > 0) | touching
            start = torch.where(initialized > 0, gain, active.double())
            release_start = torch.where(~active & (age == 0), start, release_start)
            age = torch.where(active, torch.zeros_like(age), (age + 1).clamp(max=50))
            opening = torch.where(touching, torch.ones_like(start), (start + .02).clamp(max=1))
            end = torch.where(active, opening, release_start * (1 - age / 50))
            end = torch.where(end > 1 - 1e-12, torch.ones_like(end), end)
            out.append((start[:, None] + (end - start)[:, None] * ramp).float())
            gain = end
            initialized = torch.ones_like(initialized)
        if control.shape[1] == 0:
            return torch.zeros(control.shape[0], 0, device=control.device), state
        return torch.cat(out, dim=1), torch.stack((gain, initialized, release_start, age), dim=1)
