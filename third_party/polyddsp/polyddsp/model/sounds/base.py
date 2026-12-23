"""Per-sound description of a Sentire patch.

A sound is a small ``nn.Module`` without parameters or persistent buffers (so it
adds nothing to the model's ``state_dict``). It holds the static voice table and
computes the frame-rate controls: pitch multipliers, nominal levels and the
depth / rate of the free-running LFOs the model runs internally.

Voices are ordered continuous first, then touch.
"""
import struct
from typing import List, Sequence, Tuple

import torch
import torch.nn as nn

PERC_CURVE = -4.0       # SC Env.perc default
SC_BLOCK = 64           # server block = control period (samples)
SC_SR = 48000


def kr_steps(seconds: float) -> int:
    """Length of an ``EnvGen.kr`` segment in control periods: scsynth truncates
    ``float32(seconds) * control rate`` (so 0.7 s is 524 periods, not 525)."""
    single = struct.unpack("f", struct.pack("f", seconds))[0]
    return max(1, int(single * SC_SR / SC_BLOCK))


def lin(v: torch.Tensor, a: float, b: float, c: float, d: float) -> torch.Tensor:
    """SC ``linlin`` (clipped)."""
    return c + (d - c) * ((v - a) / (b - a)).clamp(0.0, 1.0)


def linexp(v: torch.Tensor, a: float, b: float, c: float, d: float) -> torch.Tensor:
    """SC ``linexp`` (clipped)."""
    return c * torch.pow(torch.full_like(v, d / c), ((v - a) / (b - a)).clamp(0.0, 1.0))


class SoundSpec(nn.Module):
    movement_voices: List[int]
    env_attack: List[float]
    env_release: List[float]
    env_attack_steps: List[int]
    env_release_steps: List[int]
    voice_env: List[int]
    noise_env: List[int]
    lag_init: List[float]

    def __init__(
        self,
        *,
        name: str,
        patch_stem: str,
        partials: Sequence[Sequence[float]],
        n_continuous: int,
        n_harmonics: int,
        touch_envs: Sequence[Tuple[float, float]],
        noise_env: Tuple[float, float] = (0.0, 0.0),
        oracle: Sequence[Sequence[float]] = (),
        movement_voices: Sequence[int] = (),
        lag_s: Tuple[float, float] = (0.2, 0.2),
        lag_init: Tuple[float, float] = (0.0, 0.0),
        velocity_from_lag: bool = True,
        lfo_mul: Sequence[Sequence[int]] = (),
        lfo_add: Sequence[Sequence[int]] = (),
        delays: Tuple[int, int] = (0, 0),
        env_rate: str = "ar",
        filter_lfo: int = -1,
    ) -> None:
        """``partials``: ratios of every voice. ``touch_envs``: (attack s,
        release s) of every touch voice. ``noise_env``: envelope of the touch
        noise if it differs from the voice's own ((0, 0) = the voice's own).
        ``oracle``: partial amplitudes relative to the nominal level (default:
        1 for every partial). ``lfo_mul`` / ``lfo_add``: for each internal LFO
        the voices it modulates multiplicatively / by adding Hz.
        ``delays``: (continuous, touch) latency of the patch's limiters in
        samples, removed from the training targets by ``data_v7``.
        ``env_rate``: "ar" or "kr", the rate of the patch's touch ``EnvGen``s
        (see ``multivoice.touch_envelope_kr``). ``filter_lfo``: index of the
        internal LFO that moves an output filter, see :meth:`filter_gain`
        (-1: the sound has none)."""
        super().__init__()
        n_voices = len(partials)
        if len(touch_envs) != n_voices - n_continuous:
            raise ValueError("one touch envelope per touch voice")
        self.name = name
        self.patch_stem = patch_stem
        self.n_voices = n_voices
        self.n_continuous = n_continuous
        self.n_harmonics = n_harmonics
        self.partials = [[float(r) for r in p] for p in partials]
        self.oracle = ([[float(a) for a in w] for w in oracle] if oracle
                       else [[1.0] * len(p) for p in partials])
        self.movement_voices = [int(v) for v in movement_voices]
        self.lag_s0 = float(lag_s[0])
        self.lag_s1 = float(lag_s[1])
        self.lag_init = [float(lag_init[0]), float(lag_init[1])]
        self.velocity_from_lag = velocity_from_lag
        self.filter_lfo = int(filter_lfo)
        self.delays = (int(delays[0]), int(delays[1]))

        # unique envelopes; index 0 is the first touch voice's
        envs: List[Tuple[float, float]] = []

        def index(e):
            if e not in envs:
                envs.append(e)
            return envs.index(e)

        self.voice_env = [index(tuple(e)) for e in touch_envs]
        self.noise_env = (list(self.voice_env) if noise_env == (0.0, 0.0)
                          else [index(tuple(noise_env))] * len(touch_envs))
        self.env_attack = [float(a) for a, _ in envs]
        self.env_release = [float(r) for _, r in envs]
        if env_rate not in ("ar", "kr"):
            raise ValueError("env_rate must be 'ar' or 'kr'")
        self.env_rate = env_rate
        self.env_kr = env_rate == "kr"
        self.env_attack_steps = [kr_steps(a) for a in self.env_attack]
        self.env_release_steps = [kr_steps(r) for r in self.env_release]

        self.n_lfo = max(len(lfo_mul), len(lfo_add))
        mul = torch.zeros(n_voices, self.n_lfo)
        add = torch.zeros(n_voices, self.n_lfo)
        for table, spec in ((mul, lfo_mul), (add, lfo_add)):
            for m, voices in enumerate(spec):
                for v in voices:
                    table[v, m] = 1.0
        self.register_buffer("lfo_mul", mul, persistent=False)
        self.register_buffer("lfo_add", add, persistent=False)

    @torch.jit.export
    def filter_gain(self, p: torch.Tensor, voice_hz: torch.Tensor,
                    lfo: torch.Tensor) -> torch.Tensor:
        """(B, V, T) level factor of a moving output filter. ``p``, ``lfo``:
        (B, T); ``voice_hz``: (B, V, T). Only used if ``filter_lfo >= 0``."""
        return torch.ones_like(voice_hz)

    def tables(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(V, H) ratio table, mask and oracle weights."""
        ratios = torch.zeros(self.n_voices, self.n_harmonics)
        mask = torch.zeros(self.n_voices, self.n_harmonics, dtype=torch.bool)
        weights = torch.zeros(self.n_voices, self.n_harmonics)
        for v, (r, w) in enumerate(zip(self.partials, self.oracle)):
            for h, (rv, wv) in enumerate(zip(r, w)):
                ratios[v, h] = rv
                mask[v, h] = True
                weights[v, h] = wv
        return ratios, mask, weights
