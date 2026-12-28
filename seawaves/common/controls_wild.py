"""Integer frame scheduler for the reviewed wild-wave derivative."""
import math
from typing import List, Tuple

import torch
import torch.nn as nn

from seawaves.common.config import FPS, load_design
from seawaves.common.controls import put, random_index


class WildScheduler(nn.Module):
    """State: hold age, phase, previous gate, frames since accepted onset."""

    @torch.jit.export
    def initial_state(self) -> torch.Tensor:
        return torch.tensor([0, 0, 0, 125], dtype=torch.int64)

    @torch.jit.export
    def step(self, high: bool, state: torch.Tensor) -> Tuple[bool, torch.Tensor]:
        state = state.clone()
        age, phase, previous, since = (int(state[0]), int(state[1]),
                                       int(state[2]), int(state[3]))
        since = min(since + 1, 125)
        start = False
        if not high:
            age, phase = 0, 0
        elif previous == 0:
            age, phase = 0, 0
            start = since >= 125
        else:
            age = min(age + 1, 7500)
            phase += 30000 + 12 * age
            if phase >= 18750000:
                phase -= 18750000
                start = True
        if start:
            since = 0
        state[0] = age
        state[1] = phase
        state[2] = int(high)
        state[3] = since
        return start, state


class WildBackground(nn.Module):
    """V2 background operations initialized from the supplied design."""

    def __init__(self, bank: dict, design: dict):
        super().__init__()
        background = torch.as_tensor(bank["background"]).float()
        waves = torch.as_tensor(bank["waves"]).float()
        lengths = torch.as_tensor(bank["wave_len"]).long()
        if background.ndim != 2 or background.shape[1] != 4 or background.shape[0] == 0:
            raise ValueError("invalid background")
        if waves.ndim != 3 or waves.shape[2] != 4 or waves.shape[0] == 0 or waves.shape[1] == 0:
            raise ValueError("invalid waves")
        if lengths.shape != (waves.shape[0],) or int(lengths.min()) < 1 or int(lengths.max()) > waves.shape[1]:
            raise ValueError("invalid wave lengths")
        self.register_buffer("background", background)
        self.register_buffer("waves", waves)
        self.register_buffer("wave_len", lengths)
        self.segment: int = min(int(round(24. * FPS)), len(background))
        self.cross: int = min(int(round(design["background_crossfade_s"] * FPS)), self.segment // 2)
        self.period: int = self.segment - self.cross
        self.register_buffer("knee_x", torch.tensor([p[0] for p in design["proximity_gain_db"]], dtype=torch.float64))
        self.register_buffer("knee_y", torch.tensor([p[1] for p in design["proximity_gain_db"]], dtype=torch.float64))
        self.register_buffer("far_db", torch.tensor(design["far_extra_attenuation_db"], dtype=torch.float64))
        self.smooth_coef: float = math.exp(-1. / (design["sensor_smoothing_ms"] / 1000. * FPS))

    def proximity_db(self, sensor: torch.Tensor) -> torch.Tensor:
        gain = torch.full_like(sensor, float(self.knee_y[0]))
        for i in range(self.knee_x.shape[0] - 1):
            part = ((sensor - float(self.knee_x[i])) / float(self.knee_x[i + 1] - self.knee_x[i])).clamp(0., 1.)
            gain = gain + part * float(self.knee_y[i + 1] - self.knee_y[i])
        return gain.unsqueeze(1) + (1. - sensor).unsqueeze(1) * self.far_db

    def background_power(self, seed: int, pos: int, T: int) -> torch.Tensor:
        n = self.background.shape[0]
        p = torch.arange(T, device=self.background.device) + pos
        seg = torch.div(p, self.period, rounding_mode="floor")
        offset = p - seg * self.period
        first = pos // self.period
        last = (pos + T - 1) // self.period
        starts = [random_index(seed, 1, max(i, 0), n - self.segment + 1)
                  for i in range(first - 1, last + 1)]
        table = torch.tensor(starts, dtype=torch.long, device=p.device)
        new = torch.pow(10., self.background[table[seg - first + 1] + offset].double() / 10.)
        fading = (offset < self.cross) & (seg > 0)
        before = (table[seg - first] + offset + self.period).clamp(max=n - 1)
        old = torch.pow(10., self.background[before].double() / 10.)
        w = torch.sin(.5 * math.pi * (offset.double() + .5) / max(self.cross, 1)).pow(2)
        w = torch.where(fading, w, torch.ones_like(w)).unsqueeze(1)
        return w * new + (1. - w) * old


class WildMapper(nn.Module):
    """Control-rate mapper with split fixed-point source position.

    Float64 state columns: seed, position, smoothing, previous gate, last onset,
    count, previous bank index, then two (start, bank index, intensity) slots,
    source whole/fractional position, scheduler age/phase/previous/since.
    """

    def __init__(self, bank: dict, design=None):
        super().__init__()
        self.base = WildBackground(bank, load_design() if design is None else design)
        self.scheduler = WildScheduler()
        background = self.base.background.double()
        near = self.base.proximity_db(torch.ones(1, dtype=torch.float64))[0]
        self.near_power = float((torch.pow(10., (background + near) / 10.)
                                 .sum(1)).median())
        shapes = []
        for w in range(self.base.waves.shape[0]):
            length = int(self.base.wave_len[w])
            power = torch.pow(10., self.base.waves[w, :length].double() / 10.)
            total = power.sum(1)
            # The centered even window uses [i-10, i+10); truncate at endpoints.
            averages = []
            for i in range(length):
                averages.append(total[max(0, i - 10):min(length, i + 10)].mean())
            crest = int(torch.stack(averages).argmax())
            positions = torch.linspace(float(crest), float(length - 1), 250)
            left = positions.floor().long()
            right = (left + 1).clamp(max=length - 1)
            frac = (positions - left).unsqueeze(1)
            proportion = power / power.sum(1, keepdim=True).clamp(min=1e-30)
            shapes.append(proportion[left] * (1 - frac) + proportion[right] * frac)
        self.register_buffer("shapes", torch.stack(shapes))

    @torch.jit.export
    def initial_state(self, batch: int, seed: int) -> torch.Tensor:
        state = torch.zeros(batch, 19, dtype=torch.float64)
        for b in range(batch):
            put(state[b], 0, (seed + b * 1000003) % 16777213)
        state[:, 4] = -1
        state[:, 6] = -1
        state[:, 7] = -1
        state[:, 10] = -1
        state[:, 18] = 125
        return state

    @torch.jit.export
    def tilt_background(self, power: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        t = ((k - .1) / .4).clamp(0, 1).unsqueeze(1)
        u = ((k - .5) / .5).clamp(0, 1).unsqueeze(1)
        a = torch.tensor([0., 0., -3., -6.], dtype=torch.float64, device=power.device)
        b = torch.tensor([-1.5, 0., 4., 5.], dtype=torch.float64, device=power.device)
        db = (a + t * (b - a)) * (1. - u)
        result = power * torch.pow(10., db / 10.)
        return result * (power.sum(1, keepdim=True) / result.sum(1, keepdim=True).clamp(min=1e-30))

    def forward(self, sensor: torch.Tensor, gate: torch.Tensor, state: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        state = state.clone()
        backgrounds = torch.jit.annotate(List[torch.Tensor], [])
        waves = torch.jit.annotate(List[torch.Tensor], [])
        for b in range(sensor.shape[0]):
            st = state[b]
            bgframes = torch.jit.annotate(List[torch.Tensor], [])
            waveframes = torch.jit.annotate(List[torch.Tensor], [])
            sched = st[15:19].long()
            for i in range(sensor.shape[1]):
                pos = int(st[1])
                high = bool(torch.nan_to_num(gate[b, i], nan=0., posinf=0., neginf=0.) > .5)
                s = torch.nan_to_num(sensor[b, i].double(), nan=0., posinf=0., neginf=0.).clamp(0., 1.)
                if high:
                    s = torch.maximum(s, torch.ones_like(s))
                k = s if pos == 0 else self.base.smooth_coef * st[2] + (1. - self.base.smooth_coef) * s
                whole, frac = int(st[13]), st[14]
                p = self.base.background_power(int(st[0]), whole, 2)
                power = p[0] * (1. - frac) + p[1] * frac
                power = power * torch.pow(10., self.base.proximity_db(k.reshape(1))[0] / 10.)
                power = self.tilt_background(power.reshape(1, 4), k.reshape(1))[0]
                bgframes.append(10. * torch.log10(power.clamp(min=1e-12)) + (-4.0))
                started, sched = self.scheduler.step(high, sched)
                if started:
                    count, last = int(st[5]), int(st[6])
                    n = self.shapes.shape[0]
                    wave = random_index(int(st[0]), 2, count, n) if last < 0 or n == 1 else (
                        last + 1 + random_index(int(st[0]), 2, count, n - 1)) % n
                    slot = 7 if int(st[7]) < 0 or pos - int(st[7]) >= 250 else 10
                    if int(st[slot]) >= 0 and pos - int(st[slot]) < 250:
                        raise RuntimeError("wild voice cap exceeded")
                    put(st, slot, pos)
                    put(st, slot + 1, wave)
                    st[slot + 2].fill_(float(int(sched[0])) / 7500.)
                    put(st, 4, pos)
                    put(st, 5, count + 1)
                    put(st, 6, wave)
                wp = torch.zeros(4, dtype=torch.float64, device=sensor.device)
                for slot in (7, 10):
                    age = pos - int(st[slot])
                    if int(st[slot]) >= 0 and age < 250:
                        h = st[slot + 2]
                        envelope = math.cos(math.pi * age / 500.) ** 2
                        modulation = .6 * math.cos(2. * math.pi * 31. * age / 250.) + .4 * math.cos(2. * math.pi * 47. * age / 250.)
                        amplitude = envelope * (1. - .15 * h * (1. - modulation) * min(age / 25., 1.))
                        tilt = torch.tensor([0., 0., 3., 6.], dtype=torch.float64, device=sensor.device)
                        shape = self.shapes[int(st[slot + 1]), age] * torch.pow(10., tilt * h / 10.)
                        shape = shape / shape.sum().clamp(min=1e-30)
                        wp = wp + shape * self.near_power * torch.pow(10., (11. + 3. * h) / 10.) * amplitude ** 2
                waveframes.append(10. * torch.log10(wp.clamp(min=1e-12)) + (-4.0))
                ticks = int(torch.round((.5 + .5 * k) * 4294967296.))
                total = int(torch.round(frac * 4294967296.)) + ticks
                put(st, 13, whole + total // 4294967296)
                st[14].fill_(float(total % 4294967296) / 4294967296.)
                put(st, 1, pos + 1)
                st[2] = k
                st[3] = float(high)
            st[15:19] = sched.double()
            backgrounds.append(torch.stack(bgframes).float())
            waves.append(torch.stack(waveframes).float())
        return torch.stack(backgrounds), torch.stack(waves), state
