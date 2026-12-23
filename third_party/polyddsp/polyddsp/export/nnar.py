"""nn.ar / nn_tilde streaming wrapper for ``SentireMultiVoiceDDSP``.

``forward(x)`` takes ``(1, 3, T)`` = ``[root Hz, raw sensor 0..1, gate]`` at
48 kHz and returns mono ``(1, 1, T)``, for any ``T >= 1``.

The model only runs on whole 192-sample frames, so the wrapper keeps an input
FIFO (samples waiting for a full frame) and an output FIFO. The output FIFO
starts with 192 zeros, so the output is exactly the offline render delayed by
192 samples (4 ms). The smallest prefill that never runs dry is 191; 192 is
used because the latency must be a multiple of 64: some sounds rely on sample
index mod 64 matching SuperCollider's control-block phase. For the same reason
the sample count and the frame grid start at the first sample of the stream
(after construction or reset), and nothing else delays the output.

Attribute ``reset``: setting it to a value > 0.5 clears the synthesis state and
both FIFOs. Setting it to 0 does nothing (so a trigger pulse resets once).

All synthesis state lives in buffers, one per ``StreamState`` field
(``_state_buffers``); ``SentireNNAR.swap_state`` is the only place that converts
between the two. Nothing here depends on the number of voices or partials of a
sound.

The model is always built from the ``model`` section of the training config.
Settings such as ``use_noise`` are not stored in a checkpoint, and loading it
with ``strict=True`` does not notice if they are wrong.
"""
from pathlib import Path
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from polyddsp.model.multivoice import (
    SR, CausalFilteredNoise, FrontendState, SentireMultiVoiceDDSP, StreamState)
from polyddsp.train_multivoice import build_model

N_INPUTS = 3
SC_BLOCK = 64       # the wrapper latency must be a multiple of this


class PreallocatedNoise(nn.Module):
    """Same computation as ``CausalFilteredNoise.forward``, but the Hann window
    and the overlap-add identity are built once instead of on every call."""

    def __init__(self, frame_hop: int, n_bands: int):
        super().__init__()
        self.frame_hop = frame_hop
        ir_len = 2 * (n_bands - 1)
        fft_size = 1
        while fft_size < frame_hop + ir_len - 1:
            fft_size *= 2
        self.fft_size = fft_size
        self.ir_len = ir_len
        self.register_buffer(
            "window", torch.roll(torch.hann_window(ir_len), ir_len // 2, 0),
            persistent=True)
        self.register_buffer("eye", torch.eye(fft_size).unsqueeze(1), persistent=True)

    def forward(self, noise_mags: torch.Tensor, tail: torch.Tensor):
        B, T = noise_mags.shape[0], noise_mags.shape[1]
        hop = self.frame_hop
        mags = 2.0 * torch.sigmoid(noise_mags.float() - 5.0).pow(2.302585092994046) + 1e-7
        ir = torch.fft.irfft(mags, dim=-1)
        ir = torch.roll(ir * self.window, self.ir_len // 2, -1)
        noise = torch.rand(B, T, hop, device=ir.device) * 2.0 - 1.0
        out = torch.fft.irfft(torch.fft.rfft(noise, n=self.fft_size)
                              * torch.fft.rfft(ir, n=self.fft_size), n=self.fft_size)
        ola = F.conv_transpose1d(out.transpose(1, 2), self.eye, stride=hop).squeeze(1)
        head = ola[:, :tail.shape[1]] + tail
        ola = torch.cat([head, ola[:, tail.shape[1]:]], dim=1)
        return ola[:, :T * hop], ola[:, T * hop:]


def _state_buffers(state: StreamState):
    """[(buffer name, tensor)] for every tensor of a ``StreamState``."""
    out = [("s_" + k, v) for k, v in zip(state.frontend._fields, state.frontend)]
    out += [("s_" + k, v) for k, v in zip(state._fields, state) if k != "frontend"]
    return out


class SentireNNAR(nn.Module):
    """The module that gets scripted and saved as ``.ts``."""

    sr: int
    latency_samples: int
    sound: str
    use_noise: bool

    def __init__(self, model: SentireMultiVoiceDDSP):
        super().__init__()
        model = model.eval()
        model.requires_grad_(False)
        if type(model.noise_synth) is CausalFilteredNoise:
            model.noise_synth = PreallocatedNoise(model.frame_hop, model.noise_bands)
        self.model = model
        self.sr = SR
        self.hop = model.frame_hop
        self.latency_samples = model.frame_hop
        self.sound = model.sound_name       # for information only
        self.use_noise = model.use_noise
        if self.latency_samples % SC_BLOCK:
            raise ValueError(f"latency {self.latency_samples} is not a multiple of {SC_BLOCK}")

        # nn~ ABI: [in channels, in ratio, out channels, out ratio]
        self.register_buffer("forward_params", torch.tensor([N_INPUTS, 1, 1, 1]))
        self.register_buffer("reset_params", torch.tensor([2]))  # nn~ type id: float
        self._methods = ["forward"]
        self._attributes = ["reset"]
        self.reset_value = 0.0

        for name, value in _state_buffers(
                model.initial_stream_state(1, torch.device("cpu"))):
            self.register_buffer(name, value.clone())
        self.register_buffer("in_fifo", torch.zeros(N_INPUTS, 0))
        self.register_buffer("out_fifo", torch.zeros(self.latency_samples))

    # -- state ----------------------------------------------------------------
    # The single conversion between buffers and ``StreamState``: returns the
    # buffered state and, if ``new`` is given, stores it.
    def swap_state(self, new: Optional[StreamState]) -> StreamState:
        old = StreamState(
            FrontendState(self.s_edge_pos, self.s_gate_hist,
                          self.s_sensor_hist, self.s_lag),
            self.s_gru, self.s_phase, self.s_mult, self.s_amp,
            self.s_noise_logits, self.s_noise_tail, self.s_started, self.s_aux)
        if new is not None:
            fe = new.frontend
            self.s_edge_pos, self.s_gate_hist = fe.edge_pos.clone(), fe.gate_hist.clone()
            self.s_sensor_hist, self.s_lag = fe.sensor_hist.clone(), fe.lag.clone()
            self.s_gru, self.s_phase = new.gru.clone(), new.phase.clone()
            self.s_mult, self.s_amp = new.mult.clone(), new.amp.clone()
            self.s_noise_logits = new.noise_logits.clone()
            self.s_noise_tail, self.s_started = new.noise_tail.clone(), new.started.clone()
            self.s_aux = new.aux.clone()
        return old

    def clear(self) -> None:
        device = self.out_fifo.device
        self.swap_state(self.model.initial_stream_state(1, device))
        self.in_fifo = torch.zeros(self.in_fifo.shape[0], 0, device=device)
        self.out_fifo = torch.zeros(self.latency_samples, device=device)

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
            # a single NaN would otherwise stay in the recurrent state for ever
            new_in = torch.nan_to_num(x[0].float(), nan=0.0, posinf=0.0, neginf=0.0)
            pending = torch.cat([self.in_fifo, new_in], dim=1)
            out = self.out_fifo
            ready = (pending.shape[1] // self.hop) * self.hop
            if ready > 0:      # a zero-frame GRU call fails
                chunk = pending[:, :ready]
                mix, _, _, state = self.model.stream(
                    chunk[0:1], chunk[1:2], chunk[2:3], self.swap_state(None),
                    None, False)
                self.swap_state(state)
                out = torch.cat([out, mix[0]])
                pending = pending[:, ready:]
            self.in_fifo = pending.clone()
            self.out_fifo = out[n:].clone()
            return out[:n].clone().view(1, 1, n)


def load_model(checkpoint, model_cfg: dict,
               use_noise: Optional[bool] = None) -> SentireMultiVoiceDDSP:
    """The model described by ``model_cfg`` (the ``model`` section of the
    training config) with the weights of ``checkpoint``, a ``state_dict`` file.

    ``checkpoint=None`` keeps the random initial weights. ``use_noise``
    overrides the config; only for a noise-free copy to test with."""
    cfg = dict(model_cfg)
    if use_noise is not None:
        cfg["use_noise"] = use_noise
    model = build_model(cfg)
    if model.sr != SR:
        raise ValueError(f"the export only supports {SR} Hz, the config says {model.sr}")
    if checkpoint is not None:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
    return model.eval()


def nonoise_path(path) -> Path:
    """Where the noise-free copy of the export ``path`` goes."""
    path = Path(path)
    return path.with_name(path.stem + "_nonoise.ts")


def export(model: SentireMultiVoiceDDSP, path) -> None:
    """Script the wrapper around ``model`` and save it. ``model`` is modified
    (gradients off, noise module replaced)."""
    torch.jit.script(SentireNNAR(model).eval()).save(str(path))


def export_checkpoint(checkpoint, model_cfg: dict, path) -> List[Path]:
    """Write ``path`` exactly as configured and, if the sound has noise, also a
    noise-free copy for tests. Returns the files; never overwrites one."""
    path = Path(path)
    if path.suffix != ".ts":
        raise ValueError(f"the output name must end in .ts: {path}")
    jobs = [(path, None)]
    if load_model(None, model_cfg).use_noise:
        jobs.append((nonoise_path(path), False))
    for target, _ in jobs:
        if target.exists():
            raise FileExistsError(f"{target} already exists")
    path.parent.mkdir(parents=True, exist_ok=True)
    for target, use_noise in jobs:
        export(load_model(checkpoint, model_cfg, use_noise), target)
    return [target for target, _ in jobs]
