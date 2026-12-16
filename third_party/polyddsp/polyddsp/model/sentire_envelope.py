# Adapted, with credit, from ~/Documents/interactive_ddsp-wt/2-voice-formulas/engine_ddsp/sentire_envelope.py
"""PyTorch port of Sentire's proximity mapping (``SentireEnvelope``) as the
*server* evaluates it.

Source: ``~/sentire/Extensions/classes/SentireEnvelope.sc`` (ranges: lines
35-41, ``prGetSpec``: 101-104, appended end point: line 183) and
``Extensions/forks/SegWarp.sc`` ``makeEnv`` (lines 67-70). ``prGetSpec`` hands
``[level, position, curve]`` triples to ``makeEnv``, which builds
``Env(levels, diff(positions), curves)``; so curve ``i`` belongs to the segment
from level ``i`` to level ``i+1``. The server evaluates that ``Env`` with
``IEnvGen.ar`` (SentireEnvelope.sc:86).

The mapping is a three-segment curve:

* input breakpoints ``[0, middle_range[0], middle_range[1], 1]``
* output levels ``values`` (the first constructor argument)
* one curvature number per segment, **truncated toward zero to an integer**

Truncation: SuperCollider's ``IEnvGen`` reads the curvature as
``int curve = (int)unit->m_envvals[...]`` (server/plugins/LFUGens.cpp,
3.13.0, in ``IEnvGen_Ctor`` and ``IEnvGen_next_a/_k``). So 0.5 and 0.3 become 0
(linear) and 1.0 stays 1. ``sclang``'s ``Env.at`` / ``warp.map`` does not
truncate, which is why the two differ by up to 0.025. Verified by an NRT render
and against the recorded ch11 of the v7 train takes (error about 1e-7).
``EnvGen`` (used for the touch envelope) does not truncate.

Only the first three curves and the first two ``middle_range`` entries are ever
read (SentireEnvelope.sc:36-40).

``scale``: with ``flex=True`` (the default, used by all four sounds) every range
is flexible, so ``prScaleRanges`` leaves all of them unchanged
(SentireEnvelope.sc:138-142). ``scale`` therefore has no effect. Non-flexible
ranges are not ported.
"""

from typing import Dict, List, Sequence, Tuple

import torch
from torch import nn

# name -> (values, curves, middle_range), copied verbatim from the patches.
# The curves are what the patch passes; SentireEnvelope truncates them the way
# the server does (see the module docstring).
SOUND_ENVELOPES: Dict[str, Tuple[List[float], List[float], List[float]]] = {
    # 02_forestPad.scd:153-157 -> effective curves [0, 0, 1]
    "forestPad": ([0.0, 0.4, 0.8, 1.0], [0.0, 0.5, 1.0], [0.2, 0.85]),
    # 01_canopy.scd:84. Four curves and three middle_range values are passed, so
    # the 4th curve and the 3rd value are silently ignored and the effective
    # breakpoints are (0.3, 0.5). Effective curves [0, 0, 0]: all linear.
    "whisperingCanopy": (
        [0.0, 0.2, 0.6, 0.95],
        [0.0, 0.3, 0.7, 1.0],
        [0.3, 0.5, 0.9],
    ),
    # 03_harmonicSwarm.scd:114 -> effective curves [0, 0, 1]
    "harmonicSwarm": ([0.0, 0.4, 0.8, 1.0], [0.0, 0.5, 1.0], [0.2, 0.85]),
    # 05_moss_and_mist.scd:80 -> effective curves [0, 0, 1]
    "mossAndMist": ([0.0, 0.4, 0.8, 1.0], [0.0, 0.5, 1.0], [0.2, 0.85]),
}


class SentireEnvelope(nn.Module):
    """Maps the raw proximity sensor value (0..1) to mapped proximity.

    Args:
        values: four output levels at the four input breakpoints.
        curves: at least three SC curvature numbers (0 is linear); truncated
            to integers as IEnvGen does.
        middle_range: at least two input breakpoints inside (0, 1).
        scale: Sentire ``rangeScale``. A no-op because all ranges are flexible.
    """

    def __init__(
        self,
        values: Sequence[float],
        curves: Sequence[float],
        middle_range: Sequence[float],
        scale: float = 1.0,
    ) -> None:
        super().__init__()
        if len(values) != 4:
            raise ValueError("values must have 4 entries")
        if len(curves) < 3 or len(middle_range) < 2:
            raise ValueError("need at least 3 curves and 2 middle_range values")
        low, high = float(middle_range[0]), float(middle_range[1])
        if not 0.0 < low < high < 1.0:
            raise ValueError("middle_range must satisfy 0 < low < high < 1")

        self.scale = float(scale)
        # float64 so that double inputs are mapped at full precision.
        self.register_buffer(
            "positions", torch.tensor([0.0, low, high, 1.0], dtype=torch.float64)
        )
        self.register_buffer(
            "levels", torch.tensor([float(v) for v in values], dtype=torch.float64)
        )
        self.register_buffer(
            "curves",
            # int() truncates toward zero, like the C++ cast in IEnvGen
            torch.tensor([float(int(c)) for c in curves[:3]], dtype=torch.float64),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map ``x`` (any shape, floating point); input is clamped to [0, 1]."""
        positions = self.positions.to(dtype=x.dtype, device=x.device)
        levels = self.levels.to(dtype=x.dtype, device=x.device)
        curves = self.curves.to(dtype=x.dtype, device=x.device)

        x = x.clamp(0.0, 1.0)
        segment = (x >= positions[1]).long() + (x >= positions[2]).long()
        x0 = positions[segment]
        x1 = positions[segment + 1]
        a = levels[segment]
        b = levels[segment + 1]
        c = curves[segment]

        t = (x - x0) / (x1 - x0)
        # Same threshold as SuperCollider: tiny curvature is linear.
        linear = c.abs() < 0.001
        safe_c = torch.where(linear, torch.ones_like(c), c)
        # (1 - e^(ct)) / (1 - e^c), written with expm1 for float32 accuracy.
        shaped = torch.expm1(safe_c * t) / torch.expm1(safe_c)
        shape = torch.where(linear, t, shaped)
        return a + (b - a) * shape


def sentire_envelope(sound: str, scale: float = 1.0) -> SentireEnvelope:
    """Return the proximity mapping of one of the four sounds."""
    if sound not in SOUND_ENVELOPES:
        raise KeyError(f"unknown sound {sound!r}; one of {sorted(SOUND_ENVELOPES)}")
    values, curves, middle_range = SOUND_ENVELOPES[sound]
    return SentireEnvelope(values, curves, middle_range, scale=scale)
