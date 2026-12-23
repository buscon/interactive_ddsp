"""Multi-voice Sentire DDSP model.

One model per sound; the sound (``envelope_name``) selects a spec from
``polyddsp.model.sounds``: voice and partial tables, pitch and level formulas,
parameter lags, per-voice touch envelopes and internal free-running LFOs. The
timing notes below were measured on forestPad; the 64-sample control delay and
256-sample sensor delay come from the Sentire framework and apply to all sounds.

Input: audio-rate ``[root Hz, raw sensor 0..1, gate]``, each ``(B, n)``.
Output: ``(mix, continuous, touch)``, each ``(B, n)`` with ``n`` truncated to a
whole number of 192-sample frames.

Structure:

* ``VoiceIDDecoder`` -- ``MonoDecoder`` (GRU 256) whose z stream also sees a
  learned 8-dim voice-ID embedding.
* Oscillator bank over the *used* entries of the ``(V, H)`` partial-ratio table
  (forestPad: 12 sines with ratio [1], 2 triangles with [1, 3, 5, 7]). Masked
  entries are not synthesised and do not take part in the normalisation.
* ``CausalFilteredNoise`` (129 bands) per voice.
* Multi-scale spectral loss (linear + log) on mix, continuous and touch stems.

Causality: output sample ``i`` depends only on input samples ``<= i``.
Frame-rate controls computed from frame ``k-1`` (and ``k-2``) are linearly
interpolated across output frame ``k`` (4-8 ms control latency, no 250 Hz
steps). The oscillator root, the ``root <= 0`` mute and the touch envelope are
applied at audio rate.

Patch timing (measured on the v7 recordings): the trigger reaches the touch
synth one SC block (64 samples) after the recorded gate edge, as do the timer
and the new root (ch10 already includes it). So the touch envelope, trigger
decays and timer use the gate delayed by 64 samples, and the mapped proximity
uses the sensor delayed by 256 samples (ch11). The delays of the patches'
limiters (forestPad: 960 samples on the continuous layer) are removed from the
targets in ``data_v7``.

Sounds whose patch uses ``EnvGen.kr`` for the touch envelopes (canopy,
harmonicSwarm) get them through :func:`touch_envelope_kr`. It needs the 64-sample
block phase: the first sample of a stream is taken to be on a server block
boundary, and since every call is a whole number of 192-sample frames
(3 blocks), the index within a call has the same phase. No state is needed.

Touch envelope: the patch has 5 touch slots allocated least-recently-used
(SentireSoundEnvironment.sc ``prCreateTouchProxySource``), all reading the same
``\\freq``. So the 5 most recent edges each ring for ``Env.perc(0.01, 3.5,
curve -4)`` and their envelopes add on one shared oscillator bank.

``forward`` renders from a ``FrontendState`` history (``None`` means "silence
before the first sample"). ``stream`` also takes and returns a ``StreamState``,
so consecutive calls on whole frames reproduce one long call.

The model path is TorchScript compatible. Left for the streaming export:
keeping ``StreamState`` in buffers, and re-buffering to the 192-sample hop
(it does not divide power-of-two host blocks).
"""

import math
from typing import List, NamedTuple, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from polyddsp.losses import MultiScaleSpectral
from polyddsp.model.decoder import MonoDecoder, _MLP
from polyddsp.model.noise import FilteredNoise
from polyddsp.model.sentire_envelope import SentireEnvelope, SOUND_ENVELOPES
from polyddsp.model.sounds import make_sound
from polyddsp.model.sounds.moss_and_mist import MossAndMist
from polyddsp.model.sounds.forest_pad import (
    DRONE_LEVEL_HI, DRONE_LEVEL_LO, MOVEMENT_VOICES, N_CONTINUOUS_FOREST,
    N_HARMONICS_FOREST, N_VOICES_FOREST, PITCH_BASE, PITCH_DETUNE_SIGN,
    TRIANGLE_VOICES)

SR = 48_000
FRAME_HOP = 192
FPS = SR / FRAME_HOP                     # 250 fps
EDGE_TAUS_MS = (10.0, 40.0, 160.0, 640.0, 2560.0)
N_RECENT_EDGES = 2                       # edges that feed the decoder features
N_TOUCH_SLOTS = 5                        # touch synth slots in the patch
NO_EDGE = -(1 << 40)                     # "no such edge" sample position
CONTROL_DELAY = 64                       # trigger/timer lag the gate by one block
GATE_HIST = CONTROL_DELAY + 1
SENSOR_DELAY = 256                       # ch11 lags the sensor channel
AMP_MAX = 8.0                            # patch RLPFs boost up to about 2.9x
ATTACK_INIT_S = 0.002
PERC_ATTACK_S = 0.01
PERC_RELEASE_S = 3.5
PERC_CURVE = -4.0
VOICE_EMB_DIM = 8
LAG_OUT_S = 0.2                          # proximity.lag(0.2), forest:101
LAG_SHIMMER_S = 3.0                      # Lag.ar(proximity, 3), forest:78

def forest_ratio_table(n_voices: int = N_VOICES_FOREST,
                       n_harmonics: int = N_HARMONICS_FOREST):
    """(V, H) ratio table + mask for forestPad: sines [1], triangles (voices
    2 and 9) [1, 3, 5, 7]; unused entries masked."""
    ratios = torch.zeros(n_voices, n_harmonics)
    mask = torch.zeros(n_voices, n_harmonics, dtype=torch.bool)
    for v in range(n_voices):
        r = (1.0, 3.0, 5.0, 7.0) if v in TRIANGLE_VOICES else (1.0,)
        for h, rv in enumerate(r[:n_harmonics]):
            ratios[v, h] = rv
            mask[v, h] = True
    return ratios, mask


# ---------------------------------------------------------------------------
# Causal frontend (per batch item, no data-dependent shapes)
# ---------------------------------------------------------------------------

class FrontendState(NamedTuple):
    """Everything the frontend needs to know about the past. Positions are in
    samples relative to the first input sample (so they are negative, or up to
    63 samples in the past of the delayed gate)."""
    edge_pos: torch.Tensor     # (B, 5) int64 edges of the delayed gate, newest first
    gate_hist: torch.Tensor    # (B, 65) the gate samples before sample 0
    sensor_hist: torch.Tensor  # (B, 256) the sensor samples before sample 0
    lag: torch.Tensor          # (B, 2) the sound's two lagged controls before
    #                            frame 0 (forestPad: p.lag(0.2) and Lag(p, 3))


class StreamState(NamedTuple):
    """``FrontendState`` plus the synthesis state."""
    frontend: FrontendState
    gru: torch.Tensor          # (1, B*V, gru_hidden)
    phase: torch.Tensor        # (B, partials) float64 oscillator phase
    mult: torch.Tensor         # (B, 2, V) last two frames of pitch multipliers
    amp: torch.Tensor          # (B, 2, partials) last two frames of amplitudes
    noise_logits: torch.Tensor  # (B, V, bands) last frame
    noise_tail: torch.Tensor   # (B*V, 320) FIR overlap
    started: torch.Tensor      # (B, 1) 0 before the first call, then 1
    aux: torch.Tensor          # (B, K) float64 sound-specific state. With M
    #                            internal LFOs K = 5 M: phases (M), depth of the
    #                            last two frames (2 M), rate of the last two (2 M)


def initial_state(batch: int, device: torch.device,
                  n_slots: int = N_TOUCH_SLOTS, hist: int = GATE_HIST,
                  sensor_hist: int = SENSOR_DELAY,
                  no_edge: int = NO_EDGE) -> FrontendState:
    """State for "gate low, sensor at zero" before the first sample."""
    return FrontendState(
        torch.full((batch, n_slots), no_edge, dtype=torch.long, device=device),
        torch.zeros(batch, hist, device=device),
        torch.zeros(batch, sensor_hist, device=device),
        torch.zeros(batch, 2, device=device))


def rising_edge_mask(gate: torch.Tensor, prev: torch.Tensor) -> torch.Tensor:
    """(B, n) bool: gate crosses 0.5 upwards at sample i. ``prev`` (B,) is the
    gate sample before sample 0."""
    high = gate > 0.5
    before = torch.cat([(prev > 0.5).unsqueeze(1), high[:, :-1]], dim=1)
    return high & ~before


def recent_edges(gate: torch.Tensor, past: torch.Tensor, prev: torch.Tensor,
                 no_edge: int = NO_EDGE) -> torch.Tensor:
    """(B, n, K) int64: positions of the K most recent rising edges at or
    before each sample, newest first. ``past`` (B, K) are the edges before
    sample 0, newest first."""
    B, n = gate.shape
    K = past.shape[1]
    edge = rising_edge_mask(gate, prev)
    idx = torch.arange(n, device=gate.device).unsqueeze(0).expand(B, n)
    none = torch.full((B, K + n), no_edge, dtype=torch.long, device=gate.device)
    # prepend the past edges (oldest first) as pseudo samples
    val = torch.cat([past.flip(1), torch.where(edge, idx, none[:, K:])], dim=1)
    event = torch.cat([torch.ones_like(past, dtype=torch.bool), edge], dim=1)
    last = torch.cummax(torch.where(event, val, none), dim=1)[0]
    out = [last]
    for _ in range(1, K):
        # at each edge, the k-th most recent is the (k-1)-th from just before
        shifted = torch.cat([none[:, :1], last[:, :-1]], dim=1)
        last = torch.cummax(torch.where(event, shifted, none), dim=1)[0]
        out.append(last)
    return torch.stack(out, dim=2)[:, K:]


def timer_from_edges(delayed_gate: torch.Tensor, last_edge: torch.Tensor,
                     sr: int = SR, no_edge: int = NO_EDGE) -> torch.Tensor:
    """(B, n) ``Sweep(gate) * gate`` in seconds from the delayed gate and the
    position (B, n) of its most recent rising edge."""
    idx = torch.arange(delayed_gate.shape[1], device=delayed_gate.device).unsqueeze(0)
    since = (idx - last_edge).float() / float(sr)
    return torch.where((delayed_gate > 0.5) & (last_edge > no_edge), since,
                       torch.zeros_like(since))


def sc_curve(u: torch.Tensor, curve: float) -> torch.Tensor:
    """SC EnvGen curve shape on u in 0..1 (curve != 0)."""
    return torch.expm1(curve * u) / math.expm1(curve)


def touch_envelope(edges: torch.Tensor, ramp_s: torch.Tensor, sr: int = SR,
                   attack_s: float = PERC_ATTACK_S,
                   release_s: float = PERC_RELEASE_S,
                   curve: float = PERC_CURVE,
                   no_edge: int = NO_EDGE) -> torch.Tensor:
    """(B, n) sum over the most recent edges of ``perc(dt) * ramp(dt)``.

    ``edges`` is (B, n, K) from :func:`recent_edges`; ``ramp_s`` the learned
    attack-shaper length. Zero before the first edge. Each event has its own
    shaper, so a new touch does not mute the tails still ringing.
    """
    B, n, K = edges.shape
    idx = torch.arange(n, device=edges.device).view(1, n)
    total = torch.zeros(B, n, device=edges.device)
    for k in range(K):
        pos = edges[:, :, k]
        dt = (idx - pos).float() / float(sr)
        att = sc_curve((dt / attack_s).clamp(0.0, 1.0), curve)
        u = ((dt - attack_s) / release_s).clamp(0.0, 1.0)
        rel = 1.0 - sc_curve(u, curve)
        env = torch.where(dt < attack_s, att, rel)
        ramp = (dt / ramp_s).clamp(0.0, 1.0)
        total = total + torch.where(pos > no_edge, env * ramp,
                                    torch.zeros_like(env))
    return total


def kr_perc(j: torch.Tensor, attack_steps: int, release_steps: int,
            curve: float) -> torch.Tensor:
    """``Env.perc`` as ``EnvGen.kr`` outputs it ``j`` control periods after
    the trigger."""
    att = sc_curve((j.float() / float(attack_steps)).clamp(0.0, 1.0), curve)
    u = ((j - attack_steps).float() / float(release_steps)).clamp(0.0, 1.0)
    return torch.where(j < attack_steps, att, 1.0 - sc_curve(u, curve))


def touch_envelope_kr(edges: torch.Tensor, ramp_s: torch.Tensor,
                      attack_steps: int, release_steps: int, sr: int = SR,
                      curve: float = PERC_CURVE, block: int = 64,
                      no_edge: int = NO_EDGE) -> torch.Tensor:
    """:func:`touch_envelope` for a control-rate ``EnvGen``.

    Sample 0 must be on a block boundary. The ``EnvGen`` sees a trigger at ``B``,
    the first block boundary at or after the (delayed-gate) edge, and computes
    one value per block, ``v(0) = 0`` at ``B``. Audio rate consumers ramp from
    ``v(k-1)`` to ``v(k)`` over block ``k``, so the first non-zero sample is
    ``B + 65``. Of several edges before the same boundary only the newest is
    seen (the trigger moves on to its slot).
    """
    B, n, K = edges.shape
    idx = torch.arange(n, device=edges.device).view(1, n)
    total = torch.zeros(B, n, device=edges.device)
    newer = torch.full((B, n), 1 << 62, dtype=torch.long, device=edges.device)
    for k in range(K):
        pos = edges[:, :, k]
        start = torch.div(pos + (block - 1), block, rounding_mode="floor") * block
        m = idx - (start + block)             # samples since the ramp begins
        t = m.clamp(min=0)
        j = torch.div(t, block, rounding_mode="floor")
        frac = (t - j * block).float() / float(block)
        a = kr_perc(j, attack_steps, release_steps, curve)
        b = kr_perc(j + 1, attack_steps, release_steps, curve)
        env = a + (b - a) * frac
        ramp = (m.float() / float(sr) / ramp_s).clamp(0.0, 1.0)
        heard = (pos > no_edge) & (m >= 0) & (start != newer)
        total = total + torch.where(heard, env * ramp, torch.zeros_like(env))
        newer = start
    return total


def one_pole_lag(x: torch.Tensor, y0: torch.Tensor, lag_s: float,
                 fps: float = FPS) -> torch.Tensor:
    """SC ``Lag`` on a frame-rate signal (B, T). ``lag_s`` is SC's 60 dB time:
    ``a = 0.001 ** (1 / (lag_s * fps))``. ``y0`` (B,) is the previous output."""
    T = x.shape[1]
    a = 0.001 ** (1.0 / (lag_s * fps))
    t = torch.arange(T, device=x.device, dtype=x.dtype)
    kernel = (1.0 - a) * torch.pow(a, (T - 1) - t)
    y = F.conv1d(F.pad(x.unsqueeze(1), (T - 1, 0)), kernel.view(1, 1, T)).squeeze(1)
    return y + y0.unsqueeze(1) * torch.pow(a, t + 1.0).unsqueeze(0)


def upsample_controls(x: torch.Tensor, prev: torch.Tensor,
                      hop: int = FRAME_HOP) -> torch.Tensor:
    """(B, T, C) frame-rate -> (B, T*hop, C) audio-rate, causally: output frame
    k ramps linearly from frame value k-2 to frame value k-1. ``prev`` (B, 2, C)
    are the two frames before frame 0."""
    B, T, C = x.shape
    ext = torch.cat([prev, x], dim=1)
    a = ext[:, :T].unsqueeze(2)
    b = ext[:, 1:T + 1].unsqueeze(2)
    w = (torch.arange(hop, device=x.device, dtype=x.dtype) + 1.0) / float(hop)
    return (a + (b - a) * w.view(1, 1, hop, 1)).reshape(B, T * hop, C)


def phase_accumulate(omega: torch.Tensor, initial: torch.Tensor,
                     hop: int = FRAME_HOP) -> Tuple[torch.Tensor, torch.Tensor]:
    """TorchScript version of ``additive.angular_cumsum`` for (B, n, C) with n
    a multiple of ``hop``: per-chunk cumsum, fp64 carry, wrapped to 2 pi.
    ``initial`` (B, C) float64; returns (phase, final phase float64)."""
    B, n, C = omega.shape
    phase = torch.cumsum(omega.reshape(B, n // hop, hop, C), dim=2)
    two_pi = 2.0 * math.pi
    ends = torch.remainder(phase[:, :, -1].double(), two_pi)
    incl = torch.cumsum(ends, dim=1) + initial.unsqueeze(1)
    excl = torch.cat([initial.unsqueeze(1), incl[:, :-1]], dim=1)
    excl = torch.remainder(excl, two_pi)
    phase = phase + excl.unsqueeze(2).to(phase.dtype)
    return (torch.remainder(phase, two_pi).reshape(B, n, C),
            torch.remainder(incl[:, -1], two_pi))


class FrameFeatures(NamedTuple):
    """All (B, T) unless noted. Frame k depends only on samples < (k+1)*hop."""
    root: torch.Tensor        # root Hz at the frame end
    sensor: torch.Tensor      # frame mean
    gate: torch.Tensor        # frame mean
    timer: torch.Tensor       # seconds, at the frame end
    decays: torch.Tensor      # (B, T, 10) 2 recent edges x 5 taus
    prox: torch.Tensor        # mapped proximity p
    p_out: torch.Tensor       # first lagged control (forestPad: p.lag(0.2))
    p_lag3: torch.Tensor      # second lagged control (forestPad: Lag(p, 3))
    detune: torch.Tensor      # forestPad detune
    touch_env: torch.Tensor   # first touch envelope at the frame end
    edges: torch.Tensor       # (B, n, 5) most recent delayed-gate edges


# ---------------------------------------------------------------------------
# Network parts
# ---------------------------------------------------------------------------

class VoiceIDDecoder(MonoDecoder):
    """MonoDecoder whose z MLP additionally sees a learned per-voice
    embedding."""

    def __init__(self, *, n_voices: int, voice_embedding_dim: int = VOICE_EMB_DIM,
                 z_dim: int = 16, mlp_hidden: int = 256, mlp_layers: int = 3,
                 **kw):
        super().__init__(z_dim=z_dim, mlp_hidden=mlp_hidden,
                         mlp_layers=mlp_layers, use_z=True, use_velocity=True, **kw)
        self.n_voices = n_voices
        self.voice_embed = nn.Embedding(n_voices, voice_embedding_dim)
        self.z_mlp = _MLP(z_dim + voice_embedding_dim, mlp_hidden, mlp_layers)

    def forward(self, pitch: torch.Tensor, velocity: torch.Tensor,
                loudness: torch.Tensor, z: torch.Tensor, hidden: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """pitch, velocity (B, V, T); loudness (B, T); z (B, T, z_dim); GRU
        state (1, B*V, gru_hidden). Returns harm logits (B, V, T, H), amp
        (B, V, T), noise logits and the new GRU state."""
        B, V, T = pitch.shape
        emb = self.voice_embed.weight
        E = emb.shape[1]
        emb_f = emb.view(1, V, 1, E).expand(B, V, T, E)
        z_f = z.unsqueeze(1).expand(B, V, T, z.shape[2])
        z_cat = torch.cat([z_f, emb_f], dim=-1).reshape(B * V, T, z.shape[2] + E)
        loud = loudness.unsqueeze(1).expand(B, V, T)
        cat = torch.cat([
            self.f0_mlp(pitch.reshape(B * V, T, 1)),
            self.vel_mlp(velocity.reshape(B * V, T, 1)),
            self.loud_mlp(loud.reshape(B * V, T, 1)),
            self.z_mlp(z_cat)], dim=-1)
        gru_out, hidden = self.gru(cat, hidden)
        head = self.head(self.post_mlp(torch.cat([cat, gru_out], dim=-1)))
        H = self.n_harmonics
        amp = 8.0 * torch.sigmoid(head[..., 0]).pow(2.302585092994046) + 1e-7  # AMP_MAX
        harm = head[..., 1:1 + H].reshape(B, V, T, H)
        noise = head[..., 1 + H:].reshape(B, V, T, self.n_bands)
        return harm, amp.reshape(B, V, T), noise, hidden


class CausalFilteredNoise(FilteredNoise):
    """``FilteredNoise`` without the delay compensation (which reads ahead
    about 127 samples) and written so that TorchScript accepts it."""

    def forward(self, noise_mags: torch.Tensor, tail: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        """(B, T, n_bands) logits and the previous call's FIR tail (B, 320)
        -> ((B, T*hop) noise, new tail)."""
        B, T, n_bands = noise_mags.shape
        hop = self.frame_hop
        # exp_sigmoid with DDSP's -5 initial bias
        mags = 2.0 * torch.sigmoid(noise_mags.float() - 5.0).pow(2.302585092994046) + 1e-7
        ir = torch.fft.irfft(mags, dim=-1)
        L = ir.shape[-1]
        window = torch.roll(torch.hann_window(L, device=ir.device), L // 2, 0)
        ir = torch.roll(ir * window, L // 2, -1)
        fft_size = 1
        while fft_size < hop + L - 1:
            fft_size *= 2
        noise = torch.rand(B, T, hop, device=ir.device) * 2.0 - 1.0
        out = torch.fft.irfft(torch.fft.rfft(noise, n=fft_size)
                              * torch.fft.rfft(ir, n=fft_size), n=fft_size)
        # overlap-add with fold: conv_transpose1d with an identity kernel is
        # inaccurate (about 1e-4) with cuDNN at training batch sizes
        ola = F.fold(out.transpose(1, 2), (1, (T - 1) * hop + fft_size),
                     (1, fft_size), stride=(1, hop))[:, 0, 0]
        head = ola[:, :tail.shape[1]] + tail
        ola = torch.cat([head, ola[:, tail.shape[1]:]], dim=1)
        return ola[:, :T * hop], ola[:, T * hop:]


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class SentireMultiVoiceDDSP(nn.Module):
    def __init__(
        self,
        *,
        sr: int = SR,
        frame_hop: int = FRAME_HOP,
        n_voices: Optional[int] = None,
        n_harmonics: Optional[int] = None,
        n_continuous: Optional[int] = None,
        noise_bands: int = 129,
        envelope_name: str = "forestPad",
        z_dim: int = 16,
        gru_hidden: int = 256,
        mlp_hidden: int = 256,
        mlp_layers: int = 3,
        voice_embedding_dim: int = VOICE_EMB_DIM,
        use_noise: bool = True,
        pitch_drift: bool = False,
        noise_flutter: bool = False,
        slow_breathing: bool = False,
    ):
        """``envelope_name`` is the sound. ``n_voices``, ``n_continuous`` and
        ``n_harmonics`` default to the sound's own numbers; if given, the first
        two must match them. The three exploratory ablation flags are moss-only
        and fixed for the model's lifetime. Never reuse a stream state between
        configurations: create a fresh state with ``initial_stream_state``."""
        super().__init__()
        ablation = pitch_drift or noise_flutter or slow_breathing
        if ablation and envelope_name != "mossAndMist":
            raise ValueError("ablation flags are only supported for mossAndMist")
        sound = (MossAndMist(pitch_drift, noise_flutter, slow_breathing)
                 if ablation else make_sound(envelope_name))
        self.pitch_drift = pitch_drift
        self.noise_flutter = noise_flutter
        self.slow_breathing = slow_breathing
        self.register_buffer("ablation_phase", torch.tensor(
            [0.0, 0.7, 1.4, 2.1, 2.8, 0.0, 0.7, 1.4, 2.1]
            if ablation else [0.0] * sound.n_lfo), persistent=False)
        n_voices = sound.n_voices if n_voices is None else n_voices
        n_continuous = sound.n_continuous if n_continuous is None else n_continuous
        n_harmonics = sound.n_harmonics if n_harmonics is None else n_harmonics
        if (n_voices, n_continuous) != (sound.n_voices, sound.n_continuous):
            raise ValueError(
                f"{envelope_name} has {sound.n_voices} voices, "
                f"{sound.n_continuous} of them continuous")
        if n_harmonics < max(len(p) for p in sound.partials):
            raise ValueError(f"n_harmonics {n_harmonics} is too small for {envelope_name}")
        sound.n_harmonics = n_harmonics
        if sound.env_kr and frame_hop % 64:
            raise ValueError("control-rate envelopes need frame_hop to be a "
                             "multiple of the 64-sample block")
        self.sound_name = envelope_name
        self.sr = sr
        self.frame_hop = frame_hop
        self.fps = sr / frame_hop
        self.n_voices = n_voices
        self.n_harmonics = n_harmonics
        self.n_continuous = n_continuous
        self.use_noise = use_noise
        self.n_lfo = sound.n_lfo
        self.single_touch_env = len(sound.env_attack) == 1

        ratio_table, ratio_mask, oracle = sound.tables()
        self.register_buffer("ratio_table", ratio_table)
        self.register_buffer("ratio_mask", ratio_mask)
        # used partials, ordered by voice (continuous first)
        used = [(v, h) for v in range(n_voices) for h in range(n_harmonics)
                if bool(ratio_mask[v, h])]
        self.register_buffer("partial_voice", torch.tensor([v for v, _ in used]))
        self.register_buffer("partial_flat",
                             torch.tensor([v * n_harmonics + h for v, h in used]))
        self.register_buffer("partial_ratio",
                             torch.tensor([float(ratio_table[v, h]) for v, h in used]))
        self.n_cont_partials = sum(1 for v, _ in used if v < n_continuous)

        if envelope_name == "forestPad":      # part of the forestPad checkpoints
            self.register_buffer("pitch_base", torch.tensor(PITCH_BASE))
            self.register_buffer("pitch_sign", torch.tensor(PITCH_DETUNE_SIGN))
            self.register_buffer("drone_lo", torch.tensor(DRONE_LEVEL_LO))
            self.register_buffer("drone_hi", torch.tensor(DRONE_LEVEL_HI))
        self.register_buffer("edge_taus_s", torch.tensor(EDGE_TAUS_MS) / 1000.0)
        self.register_buffer("oracle_weights", oracle)
        # envelope index of every touch partial (derived, not in checkpoints)
        self.register_buffer("touch_partial_env", torch.tensor(
            [sound.voice_env[v - n_continuous] for v, _ in used if v >= n_continuous]),
            persistent=False)
        self.register_buffer("touch_voice_env", torch.tensor(sound.voice_env),
                             persistent=False)
        self.register_buffer("touch_noise_env", torch.tensor(sound.noise_env),
                             persistent=False)
        self.gru_hidden = gru_hidden
        self.noise_bands = noise_bands
        self.noise_tail_len = 2 * (noise_bands - 1) * 2 - frame_hop   # fft 512 - hop
        self.n_partials = len(used)
        self.sound = sound

        values, curves, mid = SOUND_ENVELOPES[envelope_name]
        self.envelope = SentireEnvelope(values, curves, mid)
        self.log_attack = nn.Parameter(torch.tensor(math.log(ATTACK_INIT_S)))

        # z input: pitch, sensor, gate, timer + 2 edges x 5 decays
        self.z_feat_dim = 4 + N_RECENT_EDGES * len(EDGE_TAUS_MS)
        self.z_proj = nn.Sequential(
            nn.Linear(self.z_feat_dim, mlp_hidden), nn.ReLU(),
            nn.Linear(mlp_hidden, z_dim))
        self.decoder = VoiceIDDecoder(
            n_voices=n_voices, voice_embedding_dim=voice_embedding_dim,
            z_dim=z_dim, n_harmonics=n_harmonics, n_bands=noise_bands,
            gru_hidden=gru_hidden, mlp_hidden=mlp_hidden, mlp_layers=mlp_layers)
        self.noise_synth = CausalFilteredNoise(frame_hop=frame_hop, n_bands=noise_bands)

    # -- frontend -----------------------------------------------------------
    @torch.jit.export
    def attack_seconds(self) -> torch.Tensor:
        return self.log_attack.exp().clamp(1.0 / float(self.sr), 0.05)

    def group_envelope(self, edges: torch.Tensor, g: int) -> torch.Tensor:
        """(B, n) the sound's touch envelope number ``g``."""
        if self.sound.env_kr:
            return touch_envelope_kr(
                edges, self.attack_seconds(), self.sound.env_attack_steps[g],
                self.sound.env_release_steps[g], self.sr)
        return touch_envelope(edges, self.attack_seconds(), self.sr,
                              self.sound.env_attack[g], self.sound.env_release[g])

    def frontend(self, root_hz: torch.Tensor, sensor: torch.Tensor,
                 gate: torch.Tensor, state: FrontendState
                 ) -> Tuple[FrameFeatures, torch.Tensor, FrontendState]:
        """Returns frame features, the audio-rate touch envelope (B, n) and the
        state after the last sample. Inputs must be whole frames long."""
        B, n = gate.shape
        hop = self.frame_hop
        T = n // hop
        ends = torch.arange(T, device=gate.device) * hop + hop - 1

        gate_ext = torch.cat([state.gate_hist, gate], dim=1)     # 65 + n
        delayed = gate_ext[:, 1:n + 1]                           # gate[i - 64]
        edges = recent_edges(delayed, state.edge_pos, gate_ext[:, 0])
        env_a = self.group_envelope(edges, 0)
        timer = timer_from_edges(delayed, edges[:, :, 0], self.sr)[:, ends]

        recent = edges[:, ends, :2]                              # (B, T, 2)
        age = (ends.view(1, T, 1) - recent).float() / float(self.sr)
        decays = torch.exp(-age.unsqueeze(-1) / self.edge_taus_s)  # (B,T,2,5)
        decays = torch.where(recent.unsqueeze(-1) > -(1 << 39), decays,
                             torch.zeros_like(decays)).flatten(2)

        sensor_ext = torch.cat([state.sensor_hist, sensor], dim=1)
        n_s = state.sensor_hist.shape[1]
        sensor_f = sensor_ext[:, :n].reshape(B, T, hop).mean(dim=-1)  # sensor[i-256]
        p = self.envelope(sensor_f)
        x0, x1 = self.sound.lag_inputs(p)
        p_out = one_pole_lag(x0, state.lag[:, 0], self.sound.lag_s0, self.fps)
        p_lag3 = one_pole_lag(x1, state.lag[:, 1], self.sound.lag_s1, self.fps)
        detune = 0.001 + 0.009 * p.clamp(0.0, 1.0) + (0.01 * timer).clamp(max=0.8)
        feats = FrameFeatures(
            root_hz[:, ends], sensor_f, gate.reshape(B, T, hop).mean(dim=-1),
            timer, decays, p, p_out, p_lag3, detune, env_a[:, ends], edges)

        last = edges[:, -1]
        past = torch.where(last > -(1 << 39), last - n,
                           torch.full_like(last, -(1 << 40)))
        new_state = FrontendState(
            past, gate_ext[:, -state.gate_hist.shape[1]:],
            sensor_ext[:, -n_s:], torch.stack([p_out[:, -1], p_lag3[:, -1]], dim=1))
        return feats, env_a, new_state

    def pitch_multipliers(self, detune: torch.Tensor) -> torch.Tensor:
        """forestPad only: (B, T) detune -> (B, V, T) voice pitch / root."""
        return self.sound.pitch_multipliers(detune)

    def nominal_levels(self, p: torch.Tensor, p_out: torch.Tensor,
                       p_lag3: torch.Tensor) -> torch.Tensor:
        """forestPad only: (B, V, T) nominal levels."""
        return self.sound.nominal_levels(p, p_out, p_lag3)

    def run_lfos(self, depth: torch.Tensor, rate: torch.Tensor, aux: torch.Tensor
                 ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Free-running sine LFOs. ``depth``, ``rate`` (Hz): (B, T, M). Returns
        ``depth * sin(phase)`` at audio rate (B, n, M) and the new ``aux``."""
        B, T, M = depth.shape
        prev_d = aux[:, M:3 * M].reshape(B, 2, M).to(depth.dtype)
        prev_r = aux[:, 3 * M:5 * M].reshape(B, 2, M).to(rate.dtype)
        depth_a = upsample_controls(depth, prev_d, self.frame_hop)
        rate_a = upsample_controls(rate, prev_r, self.frame_hop)
        phase, final = phase_accumulate(
            rate_a * (2.0 * math.pi / self.sr), aux[:, :M], self.frame_hop)
        new_aux = torch.cat([
            final,
            torch.cat([prev_d, depth], dim=1)[:, -2:].reshape(B, 2 * M).double(),
            torch.cat([prev_r, rate], dim=1)[:, -2:].reshape(B, 2 * M).double()], dim=1)
        if self.pitch_drift or self.noise_flutter or self.slow_breathing:
            return depth_a * torch.sin(phase + self.ablation_phase), new_aux
        return depth_a * torch.sin(phase), new_aux

    def partial_weights(self, harm_logits: torch.Tensor,
                        voice_hz: torch.Tensor) -> torch.Tensor:
        """(B, V, T, H) logits -> (B, V, T, H) non-negative weights that sum to
        1 over the used, below-Nyquist partials of each voice."""
        V, H = self.n_voices, self.n_harmonics
        w = 2.0 * torch.sigmoid(harm_logits).pow(2.302585092994046) + 1e-7
        freq = voice_hz.unsqueeze(-1) * self.ratio_table.view(1, V, 1, H)
        keep = self.ratio_mask.view(1, V, 1, H) & (freq < self.sr / 2.0)
        w = torch.where(keep, w, torch.zeros_like(w))
        return w / w.sum(dim=-1, keepdim=True).clamp(min=1e-12)

    # -- forward ------------------------------------------------------------
    @torch.jit.export
    def initial_stream_state(self, batch: int, device: torch.device,
                             history: Optional[FrontendState] = None) -> StreamState:
        V, P = self.n_voices, self.n_partials
        if history is None:
            h = initial_state(batch, device)
            lag = torch.tensor(self.sound.lag_init, device=device)
            history = FrontendState(h.edge_pos, h.gate_hist, h.sensor_hist,
                                    lag.unsqueeze(0).repeat(batch, 1))
        return StreamState(
            history,
            torch.zeros(1, batch * V, self.gru_hidden, device=device),
            torch.zeros(batch, P, dtype=torch.float64, device=device),
            torch.zeros(batch, 2, V, device=device),
            torch.zeros(batch, 2, P, device=device),
            torch.zeros(batch, V, self.noise_bands, device=device),
            torch.zeros(batch * V, self.noise_tail_len, device=device),
            torch.zeros(batch, 1, device=device),
            torch.zeros(batch, 5 * self.n_lfo, dtype=torch.float64, device=device))

    @torch.jit.unused
    @torch.no_grad()
    def oscillator_tracks(self, root_hz: torch.Tensor, sensor: torch.Tensor,
                          gate: torch.Tensor, history: FrontendState,
                          lfo_phase: torch.Tensor, partial_phase: torch.Tensor
                          ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The parts ``(phase, mult, aux)`` of ``StreamState`` that do not depend
        on the network, before every frame of a take: shapes (T, partials),
        (T, 2, V), (T, 5 M). Inputs have batch size 1; ``lfo_phase`` (M,) and
        ``partial_phase`` (partials,) hold before the first sample, where all
        LFOs are taken to be running already."""
        hop = self.frame_hop
        T = gate.shape[1] // hop
        n = T * hop
        root_hz, sensor, gate = root_hz[:, :n], sensor[:, :n], gate[:, :n]
        f = self.frontend(root_hz, sensor, gate, history)[0]
        mult, _, depth, rate = self.sound(f.prox, f.timer, f.detune, f.p_out, f.p_lag3)
        mult = mult.transpose(1, 2)
        before = [torch.cat([x[:, :1], x[:, :1], x], dim=1) for x in (mult, depth, rate)]
        two = [torch.stack([x[0, :T], x[0, 1:T + 1]], dim=1) for x in before]  # (T, 2, .)
        start = torch.cat([lfo_phase.double(), two[1][0].flatten().double(),
                           two[2][0].flatten().double()]).unsqueeze(0)
        lfo_a, _ = self.run_lfos(depth, rate, start)

        def before_each_frame(omega: torch.Tensor, phase0: torch.Tensor) -> torch.Tensor:
            step = omega[0].double().view(T, hop, -1).sum(dim=1)
            total = torch.cat([phase0.double().unsqueeze(0), phase0.double()
                               + torch.cumsum(step, dim=0)])[:T]
            return torch.remainder(total, 2.0 * math.pi)

        lfo = before_each_frame(upsample_controls(rate, two[2][:1], hop)
                                * (2.0 * math.pi / self.sr), lfo_phase)
        mult_a = (upsample_controls(mult, two[0][:1], hop)
                  * (1.0 + torch.matmul(lfo_a, self.sound.lfo_mul.t())))
        freq = (root_hz.clamp(min=0.0).unsqueeze(-1) * mult_a[:, :, self.partial_voice]
                * self.partial_ratio
                + torch.matmul(lfo_a, self.sound.lfo_add.t())[:, :, self.partial_voice])
        phase = before_each_frame(freq * (2.0 * math.pi / self.sr), partial_phase)
        return phase, two[0], torch.cat([lfo, two[1].flatten(1).double(),
                                         two[2].flatten(1).double()], dim=1)

    @torch.jit.unused
    def aligned_state(self, history: FrontendState, phase: torch.Tensor,
                      mult: torch.Tensor, aux: torch.Tensor) -> StreamState:
        """A stream state that starts with running oscillators and LFOs: rows of
        :meth:`oscillator_tracks`, stacked along the batch."""
        state = self.initial_stream_state(history.lag.shape[0], history.lag.device, history)
        return state._replace(phase=phase, mult=mult, aux=aux)

    def forward(self, root_hz: torch.Tensor, sensor: torch.Tensor,
                gate: torch.Tensor, history: Optional[FrontendState] = None,
                movement: Optional[torch.Tensor] = None, oracle: bool = False
                ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """root_hz/sensor/gate: (B, n). Returns (mix, continuous, touch).

        ``movement``: optional (B, len(sound.movement_voices), n) pitch
        multipliers (default 1) for tracked random-drift labels; forestPad:
        voices 0 and 13, mossAndMist: 0..3, the other sounds: none.
        ``oracle``: no network; decoder amplitude 1, Fourier partial weights,
        no noise.
        """
        state = self.initial_stream_state(gate.shape[0], gate.device, history)
        mix, cont, touch, _ = self.stream(root_hz, sensor, gate, state, movement, oracle)
        return mix, cont, touch

    @torch.jit.export
    def stream(self, root_hz: torch.Tensor, sensor: torch.Tensor,
               gate: torch.Tensor, state: StreamState,
               movement: Optional[torch.Tensor] = None, oracle: bool = False
               ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, StreamState]:
        """Like ``forward`` but continues from ``state`` and returns the new
        one. Samples beyond the last whole frame are dropped."""
        B = gate.shape[0]
        if self.pitch_drift and movement is not None:
            raise ValueError("pitch drift cannot be combined with external movement")
        V = self.n_voices
        hop = self.frame_hop
        T = gate.shape[1] // hop
        n = T * hop
        root_hz, sensor, gate = root_hz[:, :n], sensor[:, :n], gate[:, :n]
        f, env_a, frontend_state = self.frontend(root_hz, sensor, gate, state.frontend)

        mult, nominal, lfo_depth, lfo_rate = self.sound(
            f.prox, f.timer, f.detune, f.p_out, f.p_lag3)      # (B, V, T)
        voice_hz = f.root.unsqueeze(1) * mult
        aux = state.aux
        lfo_a = torch.zeros(B, n, self.n_lfo, device=gate.device)
        if self.n_lfo > 0:
            lfo_a, aux = self.run_lfos(lfo_depth, lfo_rate, state.aux)
            ends = torch.arange(T, device=gate.device) * hop + hop - 1
            lfo_f = lfo_a[:, ends]                                # (B, T, M)
            factor_f = 1.0 + torch.matmul(lfo_f, self.sound.lfo_mul.t())
            offset_f = torch.matmul(lfo_f, self.sound.lfo_add.t())
            moved = voice_hz * factor_f.transpose(1, 2) + offset_f.transpose(1, 2)
            voice_hz = torch.where(f.root.unsqueeze(1) > 0, moved,
                                   torch.zeros_like(moved))
            if self.sound.filter_lfo >= 0:
                nominal = nominal * self.sound.filter_gain(
                    f.prox, voice_hz, lfo_f[:, :, self.sound.filter_lfo])
        nc = self.n_continuous
        # touch envelopes (B, G, n); G = 1 if all touch voices share one
        env_list = [env_a]
        for g in range(1, len(self.sound.env_attack)):
            env_list.append(self.group_envelope(f.edges, g))
        envs = torch.stack(env_list, dim=1)
        gru = state.gru
        noise_logits = torch.zeros(B, V, T, self.noise_bands, device=gate.device)
        if oracle:
            amp = nominal
            weights = self.oracle_weights.view(1, V, 1, self.n_harmonics).expand(
                B, V, T, self.n_harmonics)
        else:
            midi = (12.0 * torch.log2(voice_hz.clamp(min=1.0) / 440.0) + 69.0) / 127.0
            pitch_in = torch.where(voice_hz > 0, midi, torch.zeros_like(midi))
            root_in = (12.0 * torch.log2(f.root.clamp(min=1.0) / 440.0) + 69.0) / 127.0
            root_in = torch.where(f.root > 0, root_in, torch.zeros_like(root_in))
            z_in = torch.cat([torch.stack([
                root_in, f.sensor, f.gate,
                f.timer.clamp(max=40.0) / 40.0], dim=-1), f.decays], dim=-1)
            z = self.z_proj(z_in)
            level_in = f.p_out if self.sound.velocity_from_lag else f.prox
            frame_ends = torch.arange(T, device=gate.device) * hop + hop - 1
            velocity = torch.cat([
                level_in.unsqueeze(1).expand(B, nc, T),
                envs[:, self.touch_voice_env][:, :, frame_ends]], dim=1)
            harm_logits, amp_v, noise_logits, gru = self.decoder(
                pitch_in, velocity, f.prox, z, state.gru)
            amp = amp_v * nominal
            weights = self.partial_weights(harm_logits, voice_hz)
        partial_amp = (amp.unsqueeze(-1) * weights).permute(0, 2, 1, 3).reshape(
            B, T, V * self.n_harmonics)[:, :, self.partial_flat]

        # audio rate: root is applied without delay, multipliers interpolated
        sounding = (root_hz > 0).float()
        mult_t = mult.transpose(1, 2)                             # (B, T, V)
        mult_a = upsample_controls(mult_t, state.mult, hop)       # (B, n, V)
        if self.n_lfo > 0:
            mult_a = mult_a * (1.0 + torch.matmul(lfo_a, self.sound.lfo_mul.t()))
        if movement is not None:
            factor = torch.ones_like(mult_a)
            for j, v in enumerate(self.sound.movement_voices):
                factor[:, :, v] = movement[:, j, :n]
            mult_a = mult_a * factor
        freq_a = (root_hz.clamp(min=0.0).unsqueeze(-1)
                  * mult_a[:, :, self.partial_voice] * self.partial_ratio)
        if self.n_lfo > 0:                    # additive Hz (vibrato)
            offset_a = torch.matmul(lfo_a, self.sound.lfo_add.t())
            freq_a = freq_a + offset_a[:, :, self.partial_voice]
        amp_a = upsample_controls(partial_amp, state.amp, hop)
        amp_a = torch.where(freq_a < self.sr / 2.0, amp_a, torch.zeros_like(amp_a))
        phase, final_phase = phase_accumulate(
            freq_a * (2.0 * math.pi / self.sr), state.phase, hop)
        waves = torch.sin(phase) * amp_a
        ncp = self.n_cont_partials
        cont = waves[:, :, :ncp].sum(dim=-1)
        if self.single_touch_env:             # envelope applied once, below
            touch = waves[:, :, ncp:].sum(dim=-1)
        else:
            touch = torch.zeros_like(cont)
            touch_waves = waves[:, :, ncp:]
            for g in range(envs.shape[1]):
                pick = (self.touch_partial_env == g).to(waves.dtype)
                touch = touch + (touch_waves * pick).sum(dim=-1) * envs[:, g]

        noise_tail = state.noise_tail
        last_logits = state.noise_logits
        if self.use_noise and not oracle:
            bands = self.noise_bands
            # filters of output frame k come from control frame k-1; before the
            # very first frame there is none, so that frame is muted
            first = torch.where(state.started.view(B, 1, 1, 1) > 0,
                                state.noise_logits.unsqueeze(2),
                                noise_logits[:, :, :1])
            prev = torch.cat([first, noise_logits[:, :, :-1]], dim=2)
            nz, noise_tail = self.noise_synth(prev.reshape(B * V, T, bands),
                                              state.noise_tail)
            nz = nz.reshape(B, V, n)
            audible = ((torch.arange(n, device=gate.device) >= hop).unsqueeze(0)
                       | (state.started > 0)).float()
            if self.noise_flutter:
                flutter_gain = (1.0 + lfo_a[:, :, 5:8].sum(dim=-1)).clamp(0.35, 1.65)
                cont = cont + (nz[:, :nc] * flutter_gain.unsqueeze(1)).sum(dim=1) * audible
            else:
                cont = cont + nz[:, :nc].sum(dim=1) * audible
            if self.single_touch_env:
                touch = touch + nz[:, nc:].sum(dim=1) * audible
            else:
                touch_nz = nz[:, nc:]
                for g in range(envs.shape[1]):
                    pick = (self.touch_noise_env == g).to(nz.dtype).view(1, -1, 1)
                    touch = touch + (touch_nz * pick).sum(dim=1) * audible * envs[:, g]
            last_logits = noise_logits[:, :, -1]

        if self.slow_breathing:
            cont = cont * (1.0 + lfo_a[:, :, 8]).clamp(min=0.25)
        cont = cont * sounding
        if self.single_touch_env:
            touch = touch * env_a
        touch = touch * sounding
        new_state = StreamState(
            frontend_state, gru, final_phase,
            torch.cat([state.mult, mult_t], dim=1)[:, -2:],
            torch.cat([state.amp, partial_amp], dim=1)[:, -2:],
            last_logits, noise_tail, torch.ones_like(state.started), aux)
        return cont + touch, cont, touch, new_state


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------

class FlooredMultiScaleSpectral(MultiScaleSpectral):
    """``MultiScaleSpectral`` with ``log(max(S, eps))``. The base class floors
    only exact zeros, so a magnitude of 1e-20 (a decaying filter tail, or a
    near-silent prediction) would dominate the log term and its gradient."""

    def _safe_log(self, x: torch.Tensor) -> torch.Tensor:
        return torch.log(x.clamp(min=self.log_eps))


STEMS = ("mix", "continuous", "touch")


def stem_losses(pred, targets, *, fft_sizes, alpha: float = 1.0, skip: int = 0):
    """Spectral loss per stem. ``pred`` is the model output (mix, continuous,
    touch); ``targets`` a dict with those keys, each (B, n) or (B, 1, n). The
    first ``skip`` samples (pre-roll) are not scored."""
    mss = FlooredMultiScaleSpectral(fft_sizes=fft_sizes, alpha=alpha)
    out = {}
    for y, key in zip(pred, STEMS):
        tgt = targets[key]
        tgt = tgt[:, 0] if tgt.dim() == 3 else tgt
        out[key] = mss(y[:, skip:], tgt[:, skip:y.shape[-1]])
    return out


def three_stem_loss(pred, targets, *, fft_sizes, stem_weights,
                    alpha: float = 1.0, skip: int = 0):
    """Weighted sum of :func:`stem_losses`."""
    losses = stem_losses(pred, targets, fft_sizes=fft_sizes, alpha=alpha, skip=skip)
    return sum(stem_weights.get(k, 1.0) * v for k, v in losses.items())
