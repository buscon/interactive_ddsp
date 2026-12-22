"""Contact D participant voice: causal, streaming-exact stereo DDSP model
(INTERFACE_VOICES.md section 5).

Grey box. Fixed, taken from the installation's synth (`dance_voices.scd`, uwb
commit 811bca4) and listed in `config`: the root per voice, the scale degree
selected by `x`, its 0.12 s glide, the partial ratios of the four instruments,
the LFO rates (two follow `speed` through a 0.3 s lag) and the x/y defaults
before the first motion message. Learned: partial balance and phase, levels,
envelopes, filters, tremolo depths, stereo image, reverb response and amount.

    controls -> fixed leaky integrators -> MLP -> levels, filters, depths, pan, wet
    x -> degree -> glide -> phase -> partials -> pan -> + reverb FIR -> fade -> out

Streaming is exact by construction: there is no learned recurrence. State is
integrated phase, fixed stable leaky integrators, the last frame's gains and
past audio for the FIR. Everything at control rate, including the MLP, and the
FIR run in float64; only the partial sum and the gain ramps are float32.

Notes for callers:
- `state=None` means "start of a take"; a segment from the middle of a take
  needs the state left by the frames before it.
- `noise` is checked but unused: the synth voice has no noise source.
- Do not call `.float()` on the model: it would lose the float64 control path.
- Memory grows with T**2 at control rate and about 0.3 MB per frame for the
  partials: trivial for 2000 frames, but render long recordings in chunks.
"""
import math
from typing import Dict, List, Optional, Tuple

import torch
from torch import Tensor, nn

SAMPLE_RATE = 48000
BLOCK = 480
N_CONTROLS = 8  # reed pad pulse glass active x y speed
INSTRUMENTS = 4
ACTIVE, X, SPEED = 4, 5, 7  # columns
ROOT_HZ = (130.81, 261.63)

DEFAULTS = dict(
    hidden=128,
    harmonics=80,                              # multiples of half the pitch
    semitones=[0, 2, 4, 5, 7, 9, 11, 12],
    glide_s=0.12,                              # -60 dB times, as Lag.kr
    pace_s=0.3,
    rest_xy=[0.5, 0.5],                        # before the first motion message
    saw_ratios=[1.0, 1.5, 2.0],                # reed
    pad_ratios=[1.0, 1.189207, 1.5, 2.244924],
    pulse_ratios=[0.5, 1.0, 1.5],
    glass_ratios=[1.5, 2.0, 2.378414, 3.0],
    lfo_hz=[0.21, 0.24, 0.33, 1.4, 2.0],       # pad, glass, glass, pulse, all
    lfo_pace_hz=[0.0, 0.0, 0.0, 3.0, 3.0],
    taus_s=[0.02, 0.03, 0.045, 0.1, 0.5, 2.5],  # control memory, ascending
    filter_hz=[60.0, 20000.0],
    filter_bands=16,
    reverb_samples=96000,
    reverb_rt60_s=1.5,                         # initial value
)


def leaky(x: Tensor, decay: Tensor, initial: Tensor) -> Tensor:
    """y[k] = decay * y[k-1] + x[k] for `x [B, T, D]`, `decay [D]`, without a loop.

    `decay=1` is a running sum. A matrix product is used instead of `cumsum`,
    which has no deterministic CUDA implementation.
    """
    steps = torch.arange(x.shape[1], device=x.device)
    lag = steps[:, None] - steps[None]
    kernel = decay ** lag.clamp(min=0)[:, :, None] * (lag >= 0)[:, :, None]
    return (torch.einsum("kjd,bjd->bkd", kernel, x)
            + decay ** (steps[:, None] + 1) * initial[:, None])


def with_previous(x: Tensor, previous: Tensor) -> Tensor:
    return torch.cat((previous[:, None], x[:, :-1]), dim=1)


def fft_size(n: int) -> int:
    """Smallest m * 2**k >= n with m in 4, 5, 6: fast, and close to n."""
    size = 4
    while size < n:
        size *= 2
    for m in (5, 6):
        if size // 8 * m >= n:
            return size // 8 * m
    return size


class VoiceModel(nn.Module):
    # TorchScript reads constants from the module, not from globals.
    __constants__ = ["SAMPLE_RATE", "BLOCK", "N_CONTROLS", "INSTRUMENTS", "ACTIVE", "X", "SPEED"]
    SAMPLE_RATE, BLOCK, N_CONTROLS, INSTRUMENTS = SAMPLE_RATE, BLOCK, N_CONTROLS, INSTRUMENTS
    ACTIVE, X, SPEED = ACTIVE, X, SPEED

    def __init__(self, voice, **config):
        super().__init__()
        if voice not in (0, 1):
            raise ValueError("voice must be 0 or 1")
        unknown = set(config) - set(DEFAULTS) - {"root_hz"}
        if unknown:
            raise TypeError(f"unknown config: {sorted(unknown)}")
        c = {"root_hz": ROOT_HZ[voice], **DEFAULTS, **config}
        c = {k: list(v) if isinstance(v, (list, tuple)) else v for k, v in c.items()}
        self.config = dict(voice=voice, **c)

        # Partials that are multiples of half the pitch share one harmonic
        # series, so that instruments interfere as they do in the synth.
        n_harmonics = c["harmonics"]
        lists = [c["saw_ratios"], c["pad_ratios"], c["pulse_ratios"], c["glass_ratios"]]
        inharmonic = sorted({r for ratios in lists for r in ratios if (2 * r) % 1})
        ratios = [(n + 1) / 2 for n in range(n_harmonics)] + inharmonic
        used = torch.zeros(INSTRUMENTS, len(ratios), dtype=torch.float64)
        for i, (bases, overtones) in enumerate(zip(lists, (True, False, True, False))):
            for base in bases:
                if overtones and base in inharmonic:
                    raise ValueError("saw and pulse ratios must be multiples of 0.5")
                for m in range(1, 2 * n_harmonics + 1 if overtones else 2):
                    if base * m in ratios:
                        # Generic start: 1/m**2 for the saw, 1/m for the pulse.
                        used[i, ratios.index(base * m)] += 0.3 / m ** (2 if i == 0 else 1)
        if c["root_hz"] * 2 ** (max(c["semitones"]) / 12) * max(ratios) >= SAMPLE_RATE / 2:
            raise ValueError("partial above Nyquist")
        # Phase is kept for half the pitch and for each inharmonic partial.
        self.n_harmonics = n_harmonics
        self.n_partials = len(ratios)
        self.n_taus = len(c["taus_s"])
        self.n_bands = c["filter_bands"]
        self.n_lfo = len(c["lfo_hz"])
        self.taps = c["reverb_samples"]
        self.root = float(c["root_hz"])

        def constant(name, value):
            self.register_buffer(name, torch.as_tensor(value, dtype=torch.float64), persistent=False)

        def lag_decay(seconds):  # -60 dB time to per-frame factor
            return [0.001 ** (BLOCK / SAMPLE_RATE / seconds)]

        n = torch.arange(BLOCK, dtype=torch.float64)
        constant("ratios", ratios)
        constant("phase_ratios", [0.5] + inharmonic)
        constant("harmonic", torch.arange(1, n_harmonics + 1))
        constant("semitones", c["semitones"])
        constant("rest_xy", c["rest_xy"])
        constant("glide", lag_decay(c["glide_s"]))
        constant("glide_curve", self.glide ** (n / BLOCK))
        constant("before", torch.ones(BLOCK, BLOCK).tril(-1))
        constant("one", [1.0])
        constant("pace_decay", lag_decay(c["pace_s"]))
        constant("lfo_hz", c["lfo_hz"])
        constant("lfo_pace_hz", c["lfo_pace_hz"])
        constant("tau_decay", [math.exp(-BLOCK / SAMPLE_RATE / t) for t in c["taus_s"]])
        low, high = (math.log2(f) for f in c["filter_hz"])
        self.filter_low, self.filter_step = low, (high - low) / (self.n_bands - 1)
        constant("band", torch.arange(self.n_bands))
        constant("reverb_time", torch.arange(self.taps) / SAMPLE_RATE)
        constant("used", (used > 0).double())
        self.register_buffer("ramp", torch.stack((1 - n / BLOCK, n / BLOCK), -1).float(),
                             persistent=False)

        features = 2 * N_CONTROLS + N_CONTROLS * self.n_taus + self.n_taus + 1
        # Levels, filter curves, tremolo depths, then left, right, wet, fade.
        self.sizes = [INSTRUMENTS, INSTRUMENTS * self.n_bands, self.n_lfo, 4]
        self.net = nn.Sequential(
            nn.Linear(features, c["hidden"]), nn.SiLU(),
            nn.Linear(c["hidden"], c["hidden"]), nn.SiLU(),
            nn.Linear(c["hidden"], sum(self.sizes))).double()
        with torch.no_grad():
            self.net[-1].weight.mul_(0.3)
            bias = [-2.0] * self.sizes[0] + [1.0] * self.sizes[1] + [-1.0] * self.n_lfo
            self.net[-1].bias.copy_(torch.tensor(bias + [0.0, 0.0, -1.0, 2.0]))
        self.partials = nn.Parameter(torch.stack((used, torch.zeros_like(used)), -1))  # sin, cos
        self.lfo_offset = nn.Parameter(torch.zeros(self.n_lfo, dtype=torch.float64))
        self.reverb = nn.Parameter(torch.randn(2, self.taps))
        self.log_rt60 = nn.Parameter(torch.full((2,), math.log(c["reverb_rt60_s"]),
                                                dtype=torch.float64))

    def initial_state(self, batch: int, device: torch.device) -> Dict[str, Tensor]:
        degree = (self.rest_xy[:1].clamp(0, 0.999) * len(self.semitones)).long()
        return {
            "xy": self.rest_xy.repeat(batch, 1),
            "semitone": self.semitones[degree].repeat(batch, 1),
            "phase": torch.zeros(batch, len(self.phase_ratios), dtype=torch.float64, device=device),
            "pace": torch.zeros(batch, 1, dtype=torch.float64, device=device),
            "lfo": torch.zeros(batch, self.n_lfo, dtype=torch.float64, device=device),
            "memory": torch.zeros(batch, self.N_CONTROLS * self.n_taus, dtype=torch.float64, device=device),
            "amplitude": torch.zeros(batch, 2 * self.n_partials, device=device),
            "mix": torch.zeros(batch, 4, device=device),
            "tail": torch.zeros(batch, self.taps - 1, device=device),
        }

    def hold_motion(self, controls: Tensor, last: Tensor) -> Tensor:
        """x, y with the last known value where no motion was recorded (all three 0)."""
        known = (controls[:, :, self.X:] != 0).any(-1)
        index = torch.arange(1, controls.shape[1] + 1, device=controls.device) * known
        index = index.cummax(1)[0][:, :, None].expand(-1, -1, 2)
        return torch.cat((last[:, None], controls[:, :, self.X:self.SPEED]), 1).gather(1, index)

    def pitch(self, x: Tensor, semitone: Tensor, phase: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        """Glided pitch in semitones at frame ends `[B, T, 1]`, sample phases in
        cycles `[B, T, 480, P]` and the phase after the last frame."""
        degree = (x.clamp(0, 0.999) * len(self.semitones)).long()
        target = self.semitones[degree][:, :, None]
        end = leaky(target * (1 - self.glide), self.glide, semitone)
        start = with_previous(end, semitone)
        glide = target + (start - target) * self.glide_curve
        cycles = self.root * 2 ** (glide / 12) / self.SAMPLE_RATE  # per sample
        within = torch.matmul(cycles, self.before.t())
        total = cycles.sum(-1, keepdim=True) * self.phase_ratios
        ends = leaky(total, self.one, phase)
        starts = with_previous(ends, phase)
        phases = (starts[:, :, None] + within[:, :, :, None] * self.phase_ratios).remainder(1)
        return end, phases, ends[:, -1].remainder(1)

    def oscillators(self, amplitude: Tensor, previous: Tensor, phases: Tensor) -> Tensor:
        """Partials with linearly ramped sine and cosine amplitudes, `[B, T, 480]`."""
        batch, frames = amplitude.shape[0], amplitude.shape[1]
        # Wrapped in float64, a few partials at a time to bound the memory.
        angles: List[Tensor] = []
        for some in self.harmonic.split(16):
            angles.append((phases[..., :1] * some).remainder(1).float())
        angles.append(phases[..., 1:].float())
        angle = torch.cat(angles, -1).flatten(0, 1) * (2 * math.pi)
        basis = torch.cat((angle.sin(), angle.cos()), -1)
        gains = torch.stack((previous, amplitude), -1).flatten(0, 1)
        return (torch.bmm(basis, gains) * self.ramp).sum(-1).view(batch, frames, self.BLOCK)

    def impulse_response(self) -> Tensor:
        envelope = torch.exp(-math.log(1000.0) * self.reverb_time / self.log_rt60.exp()[:, None])
        return self.reverb * envelope / envelope.square().sum(-1, keepdim=True).sqrt()

    def reverberate(self, dry: Tensor, tail: Tensor) -> Tuple[Tensor, Tensor]:
        """Learned stereo FIR on a mono send: `[B, S]` to `[B, 2, S]`."""
        stream = torch.cat((tail, dry), 1)
        size = fft_size(stream.shape[1])  # wrap-around only reaches the discarded history
        spectrum = torch.fft.rfft(stream.double(), n=size)[:, None]
        wet = torch.fft.irfft(spectrum * torch.fft.rfft(self.impulse_response(), n=size), n=size)
        history = self.taps - 1
        return (wet[:, :, history:stream.shape[1]].float(),
                stream[:, stream.shape[1] - history:].clone())

    def forward(self, controls: Tensor, noise: Tensor, state: Optional[Dict[str, Tensor]] = None
                ) -> Tuple[Tensor, Dict[str, Tensor]]:
        if controls.dim() != 3 or controls.shape[-1] != self.N_CONTROLS:
            raise ValueError("controls must be [B, T, 8]")
        batch, frames = controls.shape[0], controls.shape[1]
        if frames == 0 or noise.dim() != 2 or noise.shape[0] != batch or noise.shape[1] != frames * self.BLOCK:
            raise ValueError("noise must be [B, T*480] with T > 0")
        if state is None:
            state = self.initial_state(batch, controls.device)
        controls = controls.double()
        xy = self.hold_motion(controls, state["xy"])
        inputs = torch.cat((controls[:, :, :self.X], xy, controls[:, :, self.SPEED:]), -1)
        semitone, phases, phase = self.pitch(xy[:, :, 0], state["semitone"], state["phase"])

        pace = leaky(inputs[:, :, self.SPEED:] * (1 - self.pace_decay), self.pace_decay, state["pace"])
        mean_pace = (pace + with_previous(pace, state["pace"])) / 2
        lfo = leaky((self.lfo_hz + self.lfo_pace_hz * mean_pace) * (self.BLOCK / self.SAMPLE_RATE),
                    self.one, state["lfo"])

        # Memory of every control at every time constant, `[B, T, 8 * taus]`.
        decay = self.tau_decay.repeat(self.N_CONTROLS)
        memory = leaky(inputs.repeat_interleave(self.n_taus, -1) * (1 - decay), decay, state["memory"])
        active = memory[:, :, self.ACTIVE * self.n_taus:(self.ACTIVE + 1) * self.n_taus]
        # In the log domain an exponential release is a straight line for the MLP.
        log_active = 1 + (active + 1e-4).log() / math.log(1e4)
        features = torch.cat((controls, inputs, memory, log_active, semitone / 12), -1)
        levels, curves, depths, mix = self.net(features).split(self.sizes, -1)

        # Tremolo: LFO 0 on the pad, 1 and 2 on the glass, 3 on the pulse, 4 on all.
        tremolo = 1 - depths.sigmoid() * (0.5 - 0.5 * torch.sin(2 * math.pi * (lfo + self.lfo_offset)))
        none = torch.ones_like(tremolo[:, :, 0])
        tremolo = tremolo[:, :, 4:] * torch.stack(
            (none, tremolo[:, :, 0], tremolo[:, :, 3], tremolo[:, :, 1] * tremolo[:, :, 2]), -1)
        # Filter curves are functions of frequency, read at each partial.
        position = (torch.log2(self.root * self.ratios) + semitone / 12 - self.filter_low) / self.filter_step
        hat = (1 - (position[..., None] - self.band).abs()).clamp(min=0)
        curves = curves.view(batch, frames, self.INSTRUMENTS, self.n_bands)
        response = torch.matmul(curves, hat.transpose(-1, -2)).sigmoid()  # [B, T, 4, partials]
        gain = (levels.sigmoid() * tremolo)[..., None] * response
        weights = self.partials * self.used[..., None]
        amplitude = torch.cat(((gain * weights[..., 0]).sum(2), (gain * weights[..., 1]).sum(2)), -1).float()

        # Exactly silent until the voice has been active once.
        begun = 1 - torch.exp(-1000 * active[:, :, -1:])
        mix = mix.sigmoid()
        mix = torch.cat((mix[:, :, :3], mix[:, :, 3:] * begun), -1).float()

        dry = self.oscillators(amplitude, with_previous(amplitude, state["amplitude"]), phases)
        ramped = torch.matmul(torch.stack((with_previous(mix, state["mix"]), mix), -1), self.ramp.t())
        ramped = ramped.transpose(1, 2).flatten(2)  # [B, 4, S]
        dry = dry.flatten(1)[:, None] * ramped[:, :2]
        wet, tail = self.reverberate(dry.sum(1), state["tail"])
        audio = (dry + wet * ramped[:, 2:3]) * ramped[:, 3:]
        return audio, {
            "xy": xy[:, -1].clone(), "semitone": semitone[:, -1].clone(), "phase": phase,
            "pace": pace[:, -1].clone(), "lfo": lfo[:, -1].remainder(1),
            "memory": memory[:, -1].clone(), "amplitude": amplitude[:, -1].clone(),
            "mix": mix[:, -1].clone(), "tail": tail,
        }
