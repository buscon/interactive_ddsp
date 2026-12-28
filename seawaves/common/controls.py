"""From the hand (proximity, touch) to band levels of the sea.

``SeaControlMapper`` has no trained parts. It reads level trajectories measured
from real recordings (the bank) and shapes them with ``design.json``.
"""
import math
from typing import Tuple

import torch
import torch.nn as nn

from seawaves.common.bands import one_pole
from seawaves.common.config import FPS, N_COND, data_root, load_design

SEGMENT_S = 24.0            # length of one background segment, fades included


def total_db(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Power sum of two level tensors in dB, per band."""
    return 10.0 * torch.log10(torch.pow(10.0, a / 10.0) + torch.pow(10.0, b / 10.0))


def to_frames(sensor: torch.Tensor, gate: torch.Tensor
              ) -> Tuple[torch.Tensor, torch.Tensor]:
    """48 kHz controls (B, n) -> 250 Hz controls (B, n // 192). Frame k uses
    only its own samples: the last sensor value, and the highest gate value so
    that a very short tap is not missed."""
    B, T = gate.shape[0], gate.shape[1] // 192
    s = sensor[:, :T * 192].reshape(B, T, 192)[:, :, 191]
    safe_gate = torch.nan_to_num(gate[:, :T * 192], nan=0.0, posinf=0.0, neginf=0.0)
    return s, safe_gate.reshape(B, T, 192).amax(dim=2)


def random_index(seed: int, stream: int, count: int, n: int) -> int:
    """Repeatable random number in 0..n-1 from (seed, stream, count). All
    products stay below 2**63, so Python and TorchScript agree."""
    m = 2147483647
    x = (seed * 48271 + stream * 69621 + 12345) % m
    x = ((x ^ (x >> 15)) * 48271 + count % m) % m
    for _ in range(3):
        x = ((x ^ (x >> 13)) * 69621 + 11) % m
    return x % n


def put(st: torch.Tensor, i: int, value: int) -> None:
    """``st[i] = value``, exact. In TorchScript that assignment goes through
    float32, which loses frame numbers above 2**24 (18.6 hours)."""
    st[i].fill_(value)


class SeaControlMapper(nn.Module):
    """Sensor and gate at 250 frames/s -> background and wave levels in dB.

    State: (B, 7 + 3 * slots) float64, one row per batch item:

    ====  =============================================================
    0     seed
    1     frames processed so far
    2     smoothed sensor
    3     last gate value
    4     frame of the last wave start (-1: none yet)
    5     number of waves started
    6     bank index of the last wave (-1: none yet)
    7...  per voice slot: start frame (-1: empty), wave index, and the
          frame at which a later touch began to fade it out (-1: not)
    ====  =============================================================
    """

    def __init__(self, bank: dict):
        super().__init__()
        design = load_design()
        background = torch.as_tensor(bank["background"]).float()
        waves = torch.as_tensor(bank["waves"]).float()
        wave_len = torch.as_tensor(bank["wave_len"]).long().clamp(max=waves.shape[1])
        if background.dim() != 2 or background.shape[1] != N_COND or not len(background):
            raise ValueError("background must be (N, 4) with N >= 1")
        if waves.dim() != 3 or waves.shape[2] != N_COND or not len(waves):
            raise ValueError("waves must be (W, L, 4) with W >= 1")
        if wave_len.shape != (len(waves),) or int(wave_len.min()) < 1:
            raise ValueError("wave_len must be (W,) with values >= 1")
        self.register_buffer("background", background)
        self.register_buffer("waves", waves)
        self.register_buffer("wave_len", wave_len)

        def frames(seconds):
            return int(round(seconds * FPS))

        # background: segments that overlap by the crossfade
        n = len(background)
        self.segment: int = min(frames(SEGMENT_S), n)
        self.cross: int = min(frames(design["background_crossfade_s"]), self.segment // 2)
        self.period: int = self.segment - self.cross

        # proximity
        points = design["proximity_gain_db"]
        x = torch.tensor([p[0] for p in points], dtype=torch.float64)
        y = torch.tensor([p[1] for p in points], dtype=torch.float64)
        self.register_buffer("knee_x", x)
        self.register_buffer("knee_y", y)
        self.register_buffer("far_db", torch.tensor(
            design["far_extra_attenuation_db"], dtype=torch.float64))
        self.smooth_coef: float = math.exp(
            -1.0 / (design["sensor_smoothing_ms"] / 1000.0 * FPS))

        # touch
        self.max_voices: int = int(design["wave_max_voices"])
        self.refractory: int = max(1, frames(design["wave_refractory_s"]))
        self.fade_in: int = max(1, frames(design["wave_fade_in_s"]))
        self.fade_out: int = max(1, frames(design["wave_fade_out_s"]))
        # room for the playing voices and for those still fading out
        self.slots: int = (self.max_voices + 1
                           + math.ceil(self.fade_out / self.refractory))

        near_db = float(self.proximity_db(torch.ones(1, dtype=torch.float64))[0, 0])
        median = float((10 * torch.log10((10 ** (background.double() / 10)).sum(1))
                        ).median()) + near_db
        gains = []
        for w in range(len(waves)):
            length = int(wave_len[w])
            age = torch.arange(length)
            level = waves[w, :length].double() + self.envelope_db(age, length).unsqueeze(1)
            peak = 10 * torch.log10((10 ** (level / 10)).sum(1)).max()
            gains.append(median + design["wave_peak_over_near_bg_db"] - float(peak))
        self.register_buffer("wave_gain", torch.tensor(gains, dtype=torch.float64))

    # -- shapes ---------------------------------------------------------------
    def proximity_db(self, sensor: torch.Tensor) -> torch.Tensor:
        """(T,) smoothed sensor -> (T, 4) gain in dB."""
        x, y = self.knee_x, self.knee_y
        gain = torch.full_like(sensor, float(y[0]))
        for i in range(x.shape[0] - 1):
            width = float(x[i + 1] - x[i])
            part = ((sensor - float(x[i])) / width).clamp(0.0, 1.0)
            gain = gain + part * float(y[i + 1] - y[i])
        return gain.unsqueeze(1) + (1.0 - sensor).unsqueeze(1) * self.far_db

    def envelope_db(self, age: torch.Tensor, length: int) -> torch.Tensor:
        """Fade-in and fade-out (sine-squared amplitude) of a wave, in dB."""
        fade_in = min(self.fade_in, max(1, length // 2))
        fade_out = min(self.fade_out, max(1, length // 2))
        up = ((age.double() + 1.0) / (fade_in + 1.0)).clamp(0.0, 1.0)
        down = ((length - age).double() / (fade_out + 1.0)).clamp(0.0, 1.0)
        amp = torch.sin(0.5 * math.pi * up).pow(2) * torch.sin(0.5 * math.pi * down).pow(2)
        return 20.0 * torch.log10(amp.clamp(min=1e-9))

    # -- background -------------------------------------------------------------
    def background_power(self, seed: int, pos: int, T: int) -> torch.Tensor:
        """(T, 4) power of the looped background from frame ``pos`` on."""
        n = self.background.shape[0]
        p = torch.arange(T, device=self.background.device) + pos
        seg = torch.div(p, self.period, rounding_mode="floor")
        offset = p - seg * self.period
        first = pos // self.period
        last = (pos + T - 1) // self.period
        starts = [random_index(seed, 1, max(i, 0), n - self.segment + 1)
                  for i in range(first - 1, last + 1)]
        table = torch.tensor(starts, dtype=torch.long, device=p.device)
        new = torch.pow(10.0, self.background[table[seg - first + 1] + offset].double() / 10.0)
        # inside the crossfade the previous segment is still playing
        fading = (offset < self.cross) & (seg > 0)
        before = (table[seg - first] + offset + self.period).clamp(max=n - 1)
        old = torch.pow(10.0, self.background[before].double() / 10.0)
        w = torch.sin(0.5 * math.pi * (offset.double() + 0.5) / max(self.cross, 1)).pow(2)
        w = torch.where(fading, w, torch.ones_like(w)).unsqueeze(1)
        return w * new + (1.0 - w) * old

    # -- touch ------------------------------------------------------------------
    def voice_power(self, start: int, wave: int, stolen: int, t0: int, t1: int
                    ) -> torch.Tensor:
        """(t1 - t0, 4) power of one voice over absolute frames t0..t1-1."""
        length = int(self.wave_len[wave])
        t = torch.arange(t0, t1, device=self.waves.device)
        age = t - start
        db = (self.waves[wave, age.clamp(max=length - 1)].double()
              + self.envelope_db(age, length).unsqueeze(1) + self.wave_gain[wave])
        power = torch.pow(10.0, db / 10.0)
        if stolen >= 0:
            x = 1.0 - (t - stolen).double() / float(self.fade_out)
            power = power * torch.sin(0.5 * math.pi * x.clamp(0.0, 1.0)).pow(4).unsqueeze(1)
        return power * (age < length).unsqueeze(1)

    def voice_done(self, start: int, wave: int, stolen: int, now: int) -> bool:
        if start < 0:
            return True
        if stolen >= 0 and now - stolen >= self.fade_out:
            return True
        return now - start >= int(self.wave_len[wave])

    def start_wave(self, st: torch.Tensor, now: int) -> None:
        """Start a wave at frame ``now``, in the state row ``st`` (in place)."""
        count, last = int(st[5]), int(st[6])
        n = self.waves.shape[0]
        if last < 0 or n == 1:
            wave = random_index(int(st[0]), 2, count, n)
        else:                                   # never the same wave twice in a row
            wave = (last + 1 + random_index(int(st[0]), 2, count, n - 1)) % n

        playing, oldest, free, fading = 0, -1, -1, -1
        for v in range(self.slots):
            i = 7 + 3 * v
            start, stolen = int(st[i]), int(st[i + 2])
            if self.voice_done(start, int(st[i + 1]), stolen, now):
                free = i
            elif stolen >= 0:
                if fading < 0 or stolen < int(st[fading + 2]):
                    fading = i
            else:
                playing += 1
                if oldest < 0 or start < int(st[oldest]):
                    oldest = i
        if playing >= self.max_voices and oldest >= 0:
            put(st, oldest + 2, now)
        slot = free if free >= 0 else fading    # there is always a free one
        put(st, slot, now)
        put(st, slot + 1, wave)
        put(st, slot + 2, -1)
        put(st, 4, now)
        put(st, 5, count + 1)
        put(st, 6, wave)

    def wave_power(self, st: torch.Tensor, gate: torch.Tensor, pos: int) -> torch.Tensor:
        """(T, 4) power of all waves; updates the voices in ``st``."""
        T = gate.shape[0]
        out = torch.zeros(T, 4, dtype=torch.float64, device=gate.device)
        high = gate > 0.5
        before = torch.cat([st[3:4] > 0.5, high[:-1]])
        edges = torch.nonzero(high & ~before).flatten()
        cuts = [0]                              # wave starts split the chunk
        last = int(st[4])
        for e in range(edges.shape[0]):
            t = int(edges[e])
            if last < 0 or pos + t - last >= self.refractory:
                cuts.append(t)
                last = pos + t
        cuts.append(T)
        for c in range(len(cuts) - 1):
            t0, t1 = cuts[c], cuts[c + 1]
            if c > 0:
                self.start_wave(st, pos + t0)
            if t1 == t0:
                continue
            for v in range(self.slots):
                i = 7 + 3 * v
                start, wave, stolen = int(st[i]), int(st[i + 1]), int(st[i + 2])
                if not self.voice_done(start, wave, stolen, pos + t0):
                    out[t0:t1] += self.voice_power(start, wave, stolen, pos + t0, pos + t1)
        return out

    # -- interface ----------------------------------------------------------------
    @torch.jit.export
    def initial_state(self, batch: int, seed: int) -> torch.Tensor:
        """State before the first frame. Batch item b uses its own random
        sequence; item 0 is the one that batch size 1 gives."""
        state = torch.full((batch, 7 + 3 * self.slots), -1.0, dtype=torch.float64,
                           device=self.background.device)
        for b in range(batch):
            # below 2**24, so that even a float32 copy of the state is exact
            state[b, 0] = float((seed + b * 1000003) % 16777213)
        state[:, 1:4] = 0.0
        state[:, 5] = 0.0
        return state

    def forward(self, sensor: torch.Tensor, gate: torch.Tensor, state: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """sensor and gate (B, T) at 250 frames/s -> background_db (B, T, 4),
        wave_db (B, T, 4) and the new state. The input state is not changed."""
        B, T = gate.shape[0], gate.shape[1]
        state = state.double().clone()
        if T == 0:
            empty = torch.zeros(B, 0, 4, device=gate.device)
            return empty, empty, state
        # a NaN must not stay in the smoothed sensor for ever
        sensor = torch.nan_to_num(sensor.double(), nan=0.0).clamp(0.0, 1.0)
        gate = torch.nan_to_num(gate.double(), nan=0.0)
        backgrounds, waves = [], []
        for b in range(B):
            st = state[b]
            pos = int(st[1])
            # the first frame starts settled instead of fading in from "far"
            y0 = sensor[b, 0:1] if pos == 0 else st[2:3]
            k = one_pole_1d(sensor[b], y0, self.smooth_coef)
            bg = self.background_power(int(st[0]), pos, T)
            backgrounds.append(10.0 * torch.log10(bg.clamp(min=1e-12))
                               + self.proximity_db(k))
            wave = self.wave_power(st, gate[b], pos)
            waves.append(10.0 * torch.log10(wave.clamp(min=1e-12)))
            put(st, 1, pos + T)
            st[2] = k[-1]
            st[3] = gate[b, -1]
        return torch.stack(backgrounds).float(), torch.stack(waves).float(), state


def one_pole_1d(x: torch.Tensor, y0: torch.Tensor, a: float) -> torch.Tensor:
    return one_pole(x.view(1, -1, 1), y0.view(1, 1), a).view(-1)


def load_bank(path=None) -> dict:
    """The bank written by ``seawaves.common.build_bank``."""
    path = data_root() / "bank.pt" if path is None else path
    return torch.load(str(path), map_location="cpu", weights_only=True)
