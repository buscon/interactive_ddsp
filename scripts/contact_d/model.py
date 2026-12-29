"""Contact D: small causal, streaming-exact DDSP model (INTERFACE.md section 5).

Structure is a grey box. The pitches, the distance -> bell pulse rate curve and
the tracking hold/median are constants taken from the installation's synth
source (`dance_contact.scd`, `sounds/eclipse.scd`); they are config values, not
fitted. Everything about level is learned: the amplitude of every oscillator,
the bell pulse widths and the noise colour, all as a function of the controls.

    controls -> encoder -> GRU --+-> decoder -> oscillator / pulse / noise levels
    gong impulse -> decays ------+
    proximity -> pulse phase ----------------> bell pulse train

Without a gong channel the network emits its own excitation for the decays.

Notes for callers:
- `state=None` means "start of a take": pulse phase 0, silence. A training
  segment from the middle of a take needs the state left by the frames before
  it (run them under `no_grad`), otherwise its bell pulses are out of phase.
- Call `.train()` before a backward pass on CUDA (a cuDNN GRU requirement).
- The encoder and GRU are evaluated in float64 (weights stay float32) and
  `state["hidden"]` is float64: a trained GRU can amplify float32 rounding, which
  differs between chunk lengths, far above the streaming tolerance.
- Memory grows with T**2 at control rate: trivial for 2000 frames, but render
  recordings of many minutes in chunks.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

SAMPLE_RATE = 48000
BLOCK = 480
MEDIAN_HOP = 5  # frames per 20 Hz tracking observation

DEFAULTS = dict(
    hidden=96,
    noise_bands=65,
    bell_note=64,
    bell_partials=4,
    bell_widths=[0.36, 0.21, 0.12, 0.082],     # initial pulse decay, in cycles
    pulse_hz=[1.15, 50.0],                     # far, contact
    pulse_range_m=1.65,
    pulse_curve=1.45,
    distance_lag_s=0.12,                       # -60 dB time
    rest_proximity=0.36,                       # held value before any observation
    zones=[0.0, 0.36, 0.7, 0.835, 0.984],      # proximity where behaviour changes
    notes=[37, 40, 44, 47, 49, 52, 59],
    note_partials=6,
    note_phases=[],                            # start phase per note fundamental, in cycles; None or [] = default
    gong_note=37,
    gong_ratios=[0.5, 6.82, 8.06, 9.57, 11.92, 13.87, 15.77, 17.14, 18.96, 21.64,
                 23.98, 26.31, 29.52, 31.81, 35.28, 39.46, 42.57, 45.46, 48.83, 53.79],
    decays_s=[0.05, 0.3, 1.0, 2.5],
)


def midi_hz(note):
    return 440.0 * 2.0 ** ((note - 69) / 12)


def ease(x):
    x = x.clamp(0, 1)
    return x * x * (3 - 2 * x)


def leaky(x, decay, initial):
    """y[k] = decay * y[k-1] + x[k] for `x [B, T, D]`, without a frame loop.

    `decay=1` is a running sum. A matrix product is used instead of `cumsum`,
    which has no deterministic CUDA implementation.
    """
    steps = torch.arange(x.shape[1], device=x.device)
    lag = steps[:, None] - steps
    kernel = decay ** lag.clamp(min=0)[..., None] * (lag >= 0)[..., None]
    return (torch.einsum("kjd,bjd->bkd", kernel, x)
            + decay ** (steps[:, None] + 1) * initial[:, None])


def with_previous(x, previous):
    return torch.cat((previous[:, None], x[:, :-1]), dim=1)


class ContactModel(nn.Module):
    def __init__(self, n_controls, **config):
        super().__init__()
        if n_controls not in (2, 3):
            raise ValueError("n_controls must be 2 or 3")
        unknown = set(config) - set(DEFAULTS)
        if unknown:
            raise TypeError(f"unknown config: {sorted(unknown)}")
        c = {**DEFAULTS, **config}
        c = {k: list(v) if isinstance(v, (list, tuple)) else v for k, v in c.items()}
        if len(c["bell_widths"]) != c["bell_partials"]:
            raise ValueError("one bell width per bell partial")
        self.config = dict(n_controls=n_controls, **c)

        # Oscillator bank; the bell partials come first.
        hz = [midi_hz(c["bell_note"]) * (i + 1) for i in range(c["bell_partials"])]
        hz += [midi_hz(n) * (i + 1) for n in c["notes"] for i in range(c["note_partials"])]
        hz += [midi_hz(c["gong_note"]) * r for r in c["gong_ratios"]]
        hz = list({round(f, 3): f for f in hz}.values())
        if max(hz) >= SAMPLE_RATE / 2:
            raise ValueError("oscillator above Nyquist")
        hz = torch.tensor(hz, dtype=torch.float64)
        self.n_osc, self.n_bell = len(hz), c["bell_partials"]
        start = torch.arange(self.n_osc, dtype=torch.float64) * 0.618034 % 1
        if c["note_phases"]:
            if len(c["note_phases"]) != len(c["notes"]):
                raise ValueError("one start phase (or None) per note")
            for note, cycles in zip(c["notes"], c["note_phases"]):
                if cycles is not None:
                    start[(hz - midi_hz(note)).abs().argmin()] = cycles
        n = torch.arange(BLOCK, dtype=torch.float64)
        fade = n / BLOCK
        angle = math.tau * hz[:, None] * n / SAMPLE_RATE
        # sin(phase + angle) split by the addition theorem, times the level ramp.
        basis = torch.cat((angle.cos() * (1 - fade), angle.sin() * (1 - fade),
                           angle.cos() * fade, angle.sin() * fade))

        def constant(name, value):
            self.register_buffer(name, value, persistent=False)

        constant("block_cycles", hz * BLOCK / SAMPLE_RATE)
        constant("start_cycles", start)
        constant("basis", basis.float())
        constant("bell_cos", angle[:self.n_bell].cos().float())
        constant("bell_sin", angle[:self.n_bell].sin().float())
        constant("fade", fade.float())
        constant("zone_edges", torch.tensor(c["zones"], dtype=torch.float32))
        constant("decays", torch.exp(-BLOCK / SAMPLE_RATE / torch.tensor(c["decays_s"])).float())
        constant("distance_decay", torch.tensor(
            [0.001 ** (BLOCK / SAMPLE_RATE / c["distance_lag_s"])], dtype=torch.float64))
        self.taps = 2 * (c["noise_bands"] - 1)
        constant("window", torch.hann_window(self.taps))

        hidden, n_decays = c["hidden"], len(c["decays_s"])
        self.encoder = nn.Sequential(
            nn.Linear(n_controls + len(c["zones"]), hidden), nn.SiLU())
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.norm = nn.LayerNorm(hidden)
        if n_controls == 2:
            self.strike = nn.Linear(hidden, 1)
            nn.init.constant_(self.strike.bias, -7.0)
        self.decoder = nn.Sequential(
            nn.Linear(hidden + 2 * n_decays, hidden), nn.SiLU(),
            nn.Linear(hidden, self.n_osc + self.n_bell + c["noise_bands"]))
        self.log_width = nn.Parameter(torch.tensor(c["bell_widths"]).log())
        self.pulse_offset = nn.Parameter(torch.zeros(()))

    def initial_state(self, batch, device):
        c = self.config

        def full(*shape, value=0.0, dtype=torch.float32):
            return torch.full((batch, *shape), value, device=device, dtype=dtype)

        return dict(
            frame=full(value=0, dtype=torch.int64),
            recent=full(2 * MEDIAN_HOP, 2),
            held=full(value=c["rest_proximity"]),
            smooth=full(1, value=c["rest_proximity"], dtype=torch.float64),
            pulse=full(1, dtype=torch.float64),
            hidden=full(c["hidden"], dtype=torch.float64),
            decay=full(len(c["decays_s"])),
            levels=full(self.n_osc + self.n_bell + c["noise_bands"]),
            noise=full(self.taps - 1),
        )

    @torch.no_grad()
    def track(self, controls, state):
        """Hold proximity through dropouts, smooth it, and integrate pulse phase."""
        c, hop, frames = self.config, MEDIAN_HOP, controls.shape[1]
        recent = torch.cat((state["recent"], controls[..., :2]), dim=1)
        x, valid = recent[..., 0], recent[..., 1] > 0.5
        now, ok = x[:, 2 * hop:], valid[:, 2 * hop:]
        # Median of the last three observations; it restarts after a dropout.
        one, ok_one = x[:, hop:-hop], valid[:, hop:-hop]
        two, ok_two = x[:, :-2 * hop], valid[:, :-2 * hop]
        one = torch.where(ok_one, one, now)
        two = torch.where(ok_one & ok_two, two, one)
        median = torch.maximum(torch.minimum(now, one),
                               torch.minimum(torch.maximum(now, one), two))
        # Forward fill: index of the latest valid frame, 0 = value from the state.
        index = torch.arange(1, frames + 1, device=x.device) * ok
        held = torch.cat((state["held"][:, None], median), 1).gather(1, index.cummax(1).values)
        # float64: rounding here would accumulate in the pulse phase.
        a = self.distance_decay
        smooth = leaky(held[..., None].double() * (1 - a), a, state["smooth"])
        far, contact = c["pulse_hz"]
        closeness = 1 - (10 * (1 - smooth) / c["pulse_range_m"]).clamp(0, 1)
        rate = far * (contact / far) ** closeness ** c["pulse_curve"]
        cycles = rate * BLOCK / SAMPLE_RATE
        one = torch.ones(1, dtype=torch.float64, device=x.device)
        end = leaky(cycles, one, state["pulse"])
        start = with_previous(end, state["pulse"])
        return held, start.remainder(1).float(), cycles.float(), dict(
            recent=recent[:, frames:].clone(), held=held[:, -1].clone(),
            smooth=smooth[:, -1].clone(), pulse=end[:, -1].remainder(1))

    def recurrent(self, x, hidden):
        """Encoder and GRU in float64; returns float32 features and the float64 state.

        Both run in float64 because their rounding depends on the chunk length
        and the recurrence can amplify it. float64 also rules out cuDNN's TF32.
        """
        linear, gru = self.encoder[0], self.gru
        encoded = F.silu(F.linear(x.double(), linear.weight.double(), linear.bias.double()))
        out, hidden = torch.gru(
            encoded, hidden[None].double().contiguous(),
            [gru.weight_ih_l0.double(), gru.weight_hh_l0.double(),
             gru.bias_ih_l0.double(), gru.bias_hh_l0.double()],
            True, 1, 0.0, self.training, False, True)  # biases, layers, dropout, ..., batch first
        return encoded.float(), out.float(), hidden[0]

    def oscillators(self, levels, previous, phase):
        sin, cos = phase.sin(), phase.cos()
        return torch.cat((previous * sin, previous * cos, levels * sin, levels * cos),
                         dim=-1) @ self.basis

    def bell_pulses(self, levels, previous, phase, start, cycles):
        """Audio-rate pulse train on the bell partials, `[B, T, BLOCK]`."""
        p = (start + self.pulse_offset + cycles * self.fade).remainder(1)[:, :, None]
        shape = (ease(p / 0.035) * ease((1 - p) / 0.07)
                 * torch.exp(-p / self.log_width.exp()[:, None]))
        phase = phase[..., :self.n_bell, None]
        carrier = phase.sin() * self.bell_cos + phase.cos() * self.bell_sin
        level = torch.lerp(previous[..., None], levels[..., None], self.fade)
        return (carrier * shape * level).sum(2)

    def filtered_noise(self, bands, previous, noise, tail):
        """Causal FIR noise, crossfaded from the previous frame's filter."""
        history = self.taps - 1
        stream = torch.cat((tail, noise), dim=1)
        size = 2 ** math.ceil(math.log2(history + BLOCK))
        spectrum = torch.fft.rfft(stream.unfold(1, history + BLOCK, BLOCK), n=size)

        def apply(magnitudes):
            taps = torch.fft.irfft(magnitudes, n=self.taps).roll(self.taps // 2, -1)
            out = torch.fft.irfft(spectrum * torch.fft.rfft(taps * self.window, n=size), n=size)
            return out[..., history:history + BLOCK]

        return torch.lerp(apply(previous), apply(bands), self.fade), stream[:, -history:].clone()

    def forward(self, controls, noise, state=None):
        if controls.ndim != 3 or controls.shape[-1] != self.config["n_controls"]:
            raise ValueError("controls must be [B, T, n_controls]")
        batch, frames, _ = controls.shape
        if frames == 0 or noise.shape != (batch, frames * BLOCK):
            raise ValueError("noise must be [B, T*480] with T > 0")
        if state is None:
            state = self.initial_state(batch, controls.device)
        held, pulse, cycles, new = self.track(controls, state)

        zones = ((held[..., None] - self.zone_edges) / (1 - self.zone_edges)).clamp(0, 1)
        encoded, recurrent, hidden = self.recurrent(
            torch.cat((controls, zones), dim=-1), state["hidden"])
        features = self.norm(recurrent + encoded)

        strike = (controls[..., 2:] if self.config["n_controls"] == 3
                  else self.strike(features).sigmoid())
        decay = leaky(strike.expand(-1, -1, len(self.decays)), self.decays, state["decay"])
        # In the log domain an exponential tail is a straight line for the decoder.
        log_decay = 1 + (decay + 1e-4).log() / math.log(1e4)
        levels = (self.decoder(torch.cat((features, decay, log_decay), -1)) - 5).sigmoid()

        sizes = [self.n_osc, self.n_bell, self.config["noise_bands"]]
        tones, pulses, bands = levels.split(sizes, -1)
        tones0, pulses0, bands0 = with_previous(levels, state["levels"]).split(sizes, -1)
        # Phase is a function of the frame number, so chunking cannot change it.
        frame = state["frame"][:, None] + torch.arange(frames, device=controls.device)
        phase = (self.start_cycles + frame[..., None] * self.block_cycles).remainder(1)
        phase = (phase * math.tau).float()
        hiss, tail = self.filtered_noise(bands, bands0, noise, state["noise"])
        audio = (self.oscillators(tones, tones0, phase)
                 + self.bell_pulses(pulses, pulses0, phase, pulse, cycles) + hiss)
        new.update(frame=state["frame"] + frames, hidden=hidden, decay=decay[:, -1],
                   levels=levels[:, -1], noise=tail)
        return audio.flatten(1), new
