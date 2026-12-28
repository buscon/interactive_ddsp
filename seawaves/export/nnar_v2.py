"""Experimental V2 nn.ar streaming wrapper (filtered noise, no network).

``forward(x)`` takes ``(1, 3, T)`` = ``[seed, sensor 0..1, touch gate]`` at
48 kHz and returns mono ``(1, 1, T)``, for any ``T >= 1``. This is separate
from the sensor-tested baseline exporter. It adds V2 controls, a master fade,
and chronological retirement of voices and filter tails. The FIFO and nn~ ABI
retain the 192-sample transport latency.

nn.ar calls ``forward`` in inference mode but the attribute setters outside it.
Tensors made in inference mode may not be changed in place outside it, so state
is always replaced, never written into.
"""
from typing import List

import torch
import torch.nn as nn

from seawaves.baseline_b.render import SILENT_DB
from seawaves.common.config import HOP, SR
from seawaves.common.controls import to_frames
from seawaves.common.controls_v2 import SeaControlMapperV2
from seawaves.common.silence_v2 import SeaSilenceEnvelope
from seawaves.common.synth import TAIL, LevelsToMags, SeaNoiseSynth
from seawaves.export.noise import BACKGROUND, WAVES, hash_noise

N_INPUTS = 3
DRY_RUNS = 3                # see ``dry_run``
NEVER = 1 << 30             # "no wave has played yet", in frames


class SeaWavesNNARV2(nn.Module):
    """The module that gets scripted and saved as ``.ts``."""

    def __init__(self, bank: dict, template, gain_db: float):
        super().__init__()
        self.mapper = SeaControlMapperV2(bank)
        self.envelope = SeaSilenceEnvelope()
        self.to_mags = LevelsToMags(torch.as_tensor(template, dtype=torch.float32))
        self.synth = SeaNoiseSynth()
        self.sr: int = SR
        self.hop: int = HOP
        self.latency_samples: int = HOP
        self.gain: float = 10.0 ** (gain_db / 20.0)
        self.silent_db: float = SILENT_DB
        self.ringing: int = -(-TAIL // HOP)     # frames a wave rings after its end
        self.dry_runs: int = DRY_RUNS
        self.never: int = NEVER
        self.streams: List[int] = [BACKGROUND, WAVES]

        # nn~ ABI: [in channels, in ratio, out channels, out ratio]
        self.register_buffer("forward_params", torch.tensor([N_INPUTS, 1, 1, 1]))
        self.register_buffer("reset_params", torch.tensor([2]))  # nn~ type id: float
        self._methods = ["forward"]
        self._attributes = ["reset"]
        self.reset_value = 0.0

        self.register_buffer("playing", torch.tensor(0))        # 0: waiting for a seed
        self.register_buffer("resets", torch.tensor(0))
        self.register_buffer("dry_left", torch.tensor(DRY_RUNS))
        self.register_buffer("map_state", self.mapper.initial_state(1, 0))
        self.register_buffer("envelope_state", self.envelope.initial_state(1))
        self.register_buffer("tails", self.synth.initial_tail(2))   # background, waves
        self.register_buffer("quiet", torch.tensor(NEVER))      # frames since a wave played
        self.register_buffer("in_fifo", torch.zeros(N_INPUTS, 0))
        self.register_buffer("out_fifo", torch.zeros(HOP))

    # -- state ----------------------------------------------------------------
    def clear(self) -> None:
        """Fade pending enveloped output without exposing raw filter tails.

        Hold its last sample to complete a hop. This bounded 4 ms continuation
        avoids an abrupt cut for short FIFOs but may create a brief low-frequency
        transient; reset listening tests remain necessary.
        """
        pending = self.out_fifo[:self.hop]
        missing = self.hop - pending.shape[0]
        if pending.shape[0] > 0:
            extension = pending[-1:].expand(missing)
        else:
            extension = torch.zeros(missing, device=pending.device, dtype=pending.dtype)
        due = torch.cat([pending, extension])
        k = torch.arange(self.hop, device=due.device, dtype=due.dtype)
        weight = torch.cos(k * (1.5707963267948966 / (self.hop - 1))).pow(2)
        weight = torch.where(k == self.hop - 1, torch.zeros_like(weight), weight)
        self.out_fifo = (due * weight).clamp(-1.0, 1.0)
        self.in_fifo = torch.zeros(self.in_fifo.shape[0], 0, device=due.device)
        self.tails = self.synth.initial_tail(2)
        self.quiet = torch.full_like(self.quiet, self.never)
        self.envelope_state = self.envelope.initial_state(1)
        self.playing = torch.zeros_like(self.playing)
        self.resets = self.resets + 1

    def start(self, seed: int) -> None:
        """A sea from ``seed``. After a reset the same seed gives another one."""
        self.map_state = self.mapper.initial_state(
            1, (seed + int(self.resets) * 7368787) % 16777213)
        self.envelope_state = self.envelope.initial_state(1)
        self.playing = torch.ones_like(self.playing)

    # -- sound ------------------------------------------------------------------
    def waves_audible(self, wave_db: torch.Tensor) -> torch.Tensor:
        """(T,) 1 while a wave plays or its filter ringing lasts, else 0: the
        streaming form of ``baseline_b.render.silent_samples``."""
        T = wave_db.shape[0]
        k = torch.arange(T, device=wave_db.device)
        on = (wave_db > self.silent_db).any(dim=1)
        before = (-1 - self.quiet).view(1)
        last = torch.cummax(torch.cat([before, torch.where(on, k, before)]), 0)[0][1:]
        self.quiet = (T - 1 - last[-1]).clamp(max=self.never)
        return (k - last <= self.ringing).float()

    def play(self, sensor: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        """(1, n) controls, whole frames -> (n,) audio; advances the state."""
        s, g = to_frames(sensor, gate)
        old_gain = self.envelope_state[0, 0].float().reshape(1)
        gain, self.envelope_state = self.envelope(s, g, self.envelope_state)
        ends = gain[0, self.hop - 1::self.hop]
        previous = torch.cat([old_gain, ends[:-1]])
        rendered = (previous > 0) | (ends > 0)
        completed = (previous > 0) & (ends == 0)
        out = torch.jit.annotate(List[torch.Tensor], [])
        i = 0
        count = s.shape[1]
        while i < count:
            j = i + 1
            active = bool(rendered[i])
            while j < count and bool(rendered[j]) == active and not bool(completed[j - 1]):
                j += 1
            seed = int(self.map_state[0, 0])
            start = int(self.map_state[0, 1]) * self.hop
            background_db, wave_db, self.map_state = self.mapper(
                s[:, i:j], g[:, i:j], self.map_state)
            n = (j - i) * self.hop
            if active:
                noise = torch.stack([hash_noise(seed, k, start, n, gate.device)
                                     for k in self.streams])
                audio, self.tails = self.synth(
                    self.to_mags(torch.cat([background_db, wave_db])), noise, self.tails)
                audible = self.waves_audible(wave_db[0])
                waves = (audio[1].view(-1, self.hop) * audible.unsqueeze(1)).view(-1)
                out.append(((audio[0] + waves) * self.gain * gain[0, i*self.hop:j*self.hop]
                            ).clamp(-1.0, 1.0))
            else:
                out.append(torch.zeros(n, device=gate.device))
            if bool(completed[j - 1]):
                state = self.map_state.clone()
                state[:, 3] = 0
                state[:, 4] = -1
                state[:, 7:7 + 3 * self.mapper.mapper.slots] = -1
                self.map_state = state
                self.tails = self.synth.initial_tail(2)
                self.quiet = torch.full_like(self.quiet, self.never)
            i = j
        return torch.cat(out)

    def dry_run(self, n: int) -> None:
        """TorchScript optimises code during its first runs, which are slow. Do
        them while waiting for the seed (nn.ar: ``warmup: 3``, before it starts
        to play), with a touch so that the wave code runs too. No effect on the
        sound: the state is put back."""
        kept = (self.map_state, self.tails, self.quiet, self.envelope_state)
        gate = torch.ones(1, n, device=self.out_fifo.device)
        gate[:, :n // 2] = 0.0
        self.map_state = self.mapper.initial_state(1, 1)
        self.envelope_state = self.envelope.initial_state(1)
        self.play(gate, gate)
        self.map_state, self.tails, self.quiet, self.envelope_state = kept
        self.dry_left = self.dry_left - 1

    def frames(self, x: torch.Tensor) -> torch.Tensor:
        """(3, n) finite inputs, whole frames -> (n,) audio."""
        n = x.shape[1]
        lead = 0
        if int(self.playing) == 0:
            seeds = x[0].view(-1, self.hop)[:, -1]
            found = torch.nonzero(seeds >= 0.5).flatten()
            if found.shape[0] == 0:
                if int(self.dry_left) > 0:
                    self.dry_run(n)
                return torch.zeros(n, device=x.device)
            first = int(found[0])
            self.start(int(torch.round(seeds[first].double()).clamp(1.0, 16777215.0)))
            lead = first * self.hop
        y = self.play(x[1:2, lead:], x[2:3, lead:])
        return torch.cat([torch.zeros(lead, device=x.device), y])

    # -- nn~ ABI ----------------------------------------------------------------
    @torch.jit.export
    def get_methods(self) -> List[str]:
        return self._methods

    @torch.jit.export
    def get_attributes(self) -> List[str]:
        return self._attributes

    @torch.jit.export
    def set_reset(self, value: float) -> int:
        self.reset_value = value
        if value > 0.5:
            self.clear()
        return 0

    @torch.jit.export
    def get_reset(self) -> float:
        return self.reset_value

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            n = x.shape[2]
            new_in = torch.nan_to_num(x[0].float(), nan=0.0, posinf=0.0, neginf=0.0)
            pending = torch.cat([self.in_fifo, new_in], dim=1)
            out = self.out_fifo
            ready = (pending.shape[1] // self.hop) * self.hop
            if ready > 0:
                out = torch.cat([out, self.frames(pending[:, :ready])])
                pending = pending[:, ready:]
            self.in_fifo = pending.clone()
            self.out_fifo = out[n:].clone()
            return out[:n].clone().view(1, 1, n)
