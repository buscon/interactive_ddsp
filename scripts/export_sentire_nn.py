#!/usr/bin/env python3
"""
Export SensorDDSP model as a SuperCollider nn.ar-compatible TorchScript (.ts) module.

Implements the nn_tilde / nn.ar TorchScript ABI (tested with nn.ar v0.0.8-alpha /
libtorch 2.3.0 and SuperCollider 3.13.x):
- Method `forward(x: Tensor) -> Tensor`:
    Input  x: [B, 4, T_frames] float32 with channels:
        0: sensor   (0..1 proximity value)
        1: sound_id (0..n_sounds-1, rounded to int)
        2: note_hz  (pitch override in Hz; <= 0 uses checkpoint f0_base)
        3: reset    (> 0.5 resets streaming state immediately)
    Output y: [B, 1, T_frames * in_ratio] float32 mono audio at 48 kHz
- Attributes:
    `reset` (bool): setting True via `NN(\\model, \\forward).ar(..., attributes: [reset: ...])`
                    resets all internal streaming state (GRU hidden, touch_time, phases,
                    noise history, output FIFO, and partitioned reverb).
- Internal block-size adapter:
    SensorDDSP synthesizes 480-sample (10 ms @ 48 kHz) blocks, while nn.ar rounds
    bufferSize to powers of 2 (e.g. 64, 512, 1024). By declaring `in_ratio = 64`
    (power of 2, matching SC default blockSize = 64) and `out_ratio = 1`, `forward()`
    maintains a zero-extra-latency internal FIFO so DDSP steps execute cleanly every
    480 samples. Verified working in scsynth with synchronous `bufferSize: 0`
    (at SC blockSize = 64) and async `bufferSize >= driverBlockSize` (e.g. `1024`
    when JACK driver block size is `1024`); async `bufferSize < driverBlockSize`
    (e.g. `512` with driver block `1024`) can underrun/output silence.
- Single-instance streaming state:
    `forward()` supports `B == 1` only and explicitly raises `RuntimeError` for
    `B != 1` rather than silently broadcasting batch 0. External control inputs
    (`sensor`, `sound_id`, `note_hz`, `reset`) are sanitized for NaN/Inf before
    state updates so transient bad control values cannot corrupt GRU/phase state.

Usage:
    python3 scripts/export_sentire_nn.py \
        --run /home/marcello/Documents/interactive_ddsp/runs/bakeoff_ddsp_poc/stageB_v8c_b \
        --ckpt state_final.pth \
        --output /tmp/opencode/sentire_nn.ts
"""
import argparse
import math
import os
import sys
from typing import List, Optional, Tuple

import yaml
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class SentireNN(nn.Module):
    """
    Standalone TorchScript-compatible SensorDDSP model implementing the nn.ar ABI.

    Supports:
    - nn.ar / nn_tilde metadata: `sr`, `forward_params`, `get_methods()`,
      `get_attributes()`, `get_reset()`, `set_reset(bool)`, `forward_input_labels`,
      `forward_output_labels`.
    - Exact streaming SensorDDSP synthesis (MLPs, stateful GRU, lagged fast_head,
      hybrid LFO with optional V9 quad5 swarm envelope, optional touch_amp_head,
      continuous-phase harmonic oscillator, causal FFT filtered noise, optional
      causal partitioned FFT reverb, and soft tanh limiter).
    - Direct Python single-block helper `step_block(sensor, sound_id, note_hz, reset)`
      returning `[block_size]` float32 for parity testing against StreamingSensorDDSP.
    """

    def __init__(
        self,
        n_sounds: int = 5,
        hidden_size: int = 512,
        n_harmonic: int = 100,
        n_bands: int = 65,
        sampling_rate: int = 48000,
        block_size: int = 480,
        in_ratio: int = 64,
        sound_emb_dim: int = 16,
        max_f0_octaves: float = 2.0,
        f0_base: Optional[torch.Tensor] = None,
        lfo_rate_base: Optional[torch.Tensor] = None,
        lfo_depth_mul_base: Optional[torch.Tensor] = None,
        lfo_depth_add_base: Optional[torch.Tensor] = None,
        attack_lag_s: Optional[torch.Tensor] = None,
        touch_threshold: float = 0.98,
        f0_uses_note: bool = True,
        touch_amp_head_enabled: bool = False,
        swarm_depth_buildup: float = 0.0,
        swarm_depth_power: float = 1.0,
        swarm_depth_min: float = 0.0,
        freeze_f0: bool = False,
        use_reverb: bool = True,
        reverb_ir: Optional[torch.Tensor] = None,
        touch_mode: int = 0,
        noise_history: bool = True,
        hold_controls: bool = False,
        noise_only: bool = False,
    ):
        super().__init__()

        if in_ratio <= 0 or (in_ratio & (in_ratio - 1)) != 0:
            raise ValueError(f"in_ratio must be a positive power of 2 for nn.ar, got {in_ratio}")
        if in_ratio > block_size:
            raise ValueError(f"in_ratio ({in_ratio}) must be <= block_size ({block_size})")

        self.n_sounds: int = int(n_sounds)
        self.hidden_size: int = int(hidden_size)
        self.n_harmonic: int = int(n_harmonic)
        self.n_bands: int = int(n_bands)
        self.sampling_rate: int = int(sampling_rate)
        self.block_size: int = int(block_size)
        self.in_ratio: int = int(in_ratio)
        self.sound_emb_dim: int = int(sound_emb_dim)
        self.max_f0_octaves: float = float(max_f0_octaves)
        self.touch_threshold: float = float(touch_threshold)
        self.f0_uses_note: bool = bool(f0_uses_note)
        self.touch_amp_head_enabled: bool = bool(touch_amp_head_enabled)
        self.freeze_f0: bool = bool(freeze_f0)
        self.use_reverb: bool = bool(use_reverb)
        # 0 = Sentire touch_time state machine (sensor >= touch_threshold), default.
        # 1 = sensor-proxy features (forest trainer): t = 30*sensor,
        #     [log1p(t), exp(-t/0.5), clip(t,0,40)], onset = 0 < t <= 0.015.
        if int(touch_mode) not in (0, 1):
            raise ValueError(f"touch_mode must be 0 or 1, got {touch_mode}")
        self.touch_mode: int = int(touch_mode)
        # True  = filtered noise carries the previous block's white noise through the FIR
        #         (realtime_ddsp.StreamingSensorDDSP behaviour, Sentire default).
        # False = frame-local filtering, identical to SensorDDSP.forward / synth.fft_convolve
        #         used in training and offline renders (forest export).
        self.noise_history: bool = bool(noise_history)
        # False = linear ramp of f0/amplitudes from the previous block (Sentire default).
        # True  = hold per-frame f0/amplitudes for the whole block, identical to
        #         synth.upsample (F.interpolate default mode='nearest') used in training.
        self.hold_controls: bool = bool(hold_controls)
        self.noise_only: bool = bool(noise_only)
        self.dt: float = float(block_size) / float(sampling_rate)

        # --- nn.ar / nn_tilde ABI metadata ---
        self.sr: int = int(sampling_rate)
        self._methods: List[str] = ["forward"]
        self._attributes: List[str] = ["reset"]
        self.forward_input_labels: List[str] = [
            "sensor (0..1)",
            "sound_id (0..n-1)",
            "note_hz (0=base)",
            "reset (>0.5)",
        ]
        self.forward_output_labels: List[str] = ["audio"]
        # [in_dim, in_ratio, out_dim, out_ratio]
        self.register_buffer(
            "forward_params",
            torch.tensor([4, self.in_ratio, 1, 1], dtype=torch.int64),
        )
        self.register_buffer("reset_params", torch.tensor([0.0], dtype=torch.float32))
        self.reset_flag: bool = False

        # --- Model config buffers ---
        if f0_base is None:
            f0_base = torch.tensor([100.0] * n_sounds, dtype=torch.float32)
        self.register_buffer("f0_base", f0_base.to(torch.float32).clone())

        if lfo_rate_base is None:
            default_rate = [1.0, 0.0, 0.1, 0.0, 0.0][:n_sounds]
            while len(default_rate) < n_sounds:
                default_rate.append(0.0)
            lfo_rate_base = torch.tensor(default_rate, dtype=torch.float32)
        self.register_buffer("lfo_rate_base", lfo_rate_base.to(torch.float32).clone())

        if lfo_depth_mul_base is None:
            default_mul = [0.0, 0.0, 0.3, 0.0, 0.0][:n_sounds]
            while len(default_mul) < n_sounds:
                default_mul.append(0.0)
            lfo_depth_mul_base = torch.tensor(default_mul, dtype=torch.float32)
        self.register_buffer("lfo_depth_mul_base", lfo_depth_mul_base.to(torch.float32).clone())

        if lfo_depth_add_base is None:
            default_add = [20.0, 0.0, 0.0, 0.0, 0.0][:n_sounds]
            while len(default_add) < n_sounds:
                default_add.append(0.0)
            lfo_depth_add_base = torch.tensor(default_add, dtype=torch.float32)
        self.register_buffer("lfo_depth_add_base", lfo_depth_add_base.to(torch.float32).clone())

        if attack_lag_s is None:
            attack_lag_s = torch.tensor([0.38] * n_sounds, dtype=torch.float32)
        self.register_buffer("attack_lag_s", attack_lag_s.to(torch.float32).clone())

        self.register_buffer(
            "swarm_depth_buildup", torch.tensor([float(swarm_depth_buildup)], dtype=torch.float32)
        )
        self.register_buffer(
            "swarm_depth_power", torch.tensor([float(swarm_depth_power)], dtype=torch.float32)
        )
        self.register_buffer(
            "swarm_depth_min", torch.tensor([float(swarm_depth_min)], dtype=torch.float32)
        )

        # --- Network layers ---
        self.mlp_sensor_0 = nn.Linear(1, hidden_size)
        self.mlp_sensor_1 = nn.LayerNorm(hidden_size)
        self.mlp_sensor_2 = nn.LeakyReLU()
        self.mlp_sensor_3 = nn.Linear(hidden_size, hidden_size)
        self.mlp_sensor_4 = nn.LayerNorm(hidden_size)
        self.mlp_sensor_5 = nn.LeakyReLU()

        self.mlp_touch_0 = nn.Linear(3, hidden_size)
        self.mlp_touch_1 = nn.LayerNorm(hidden_size)
        self.mlp_touch_2 = nn.LeakyReLU()
        self.mlp_touch_3 = nn.Linear(hidden_size, hidden_size)
        self.mlp_touch_4 = nn.LayerNorm(hidden_size)
        self.mlp_touch_5 = nn.LeakyReLU()

        self.sound_emb = nn.Embedding(n_sounds, sound_emb_dim)

        self.lfo_rate_emb = nn.Embedding(n_sounds, 1)
        self.lfo_depth_mul_emb = nn.Embedding(n_sounds, 1)
        self.lfo_depth_add_emb = nn.Embedding(n_sounds, 1)

        gru_input_dim = hidden_size + hidden_size + sound_emb_dim
        self.gru = nn.GRU(gru_input_dim, hidden_size, batch_first=True)

        out_mlp_input = hidden_size + 1 + 3 + sound_emb_dim + 1
        self.out_mlp_0 = nn.Linear(out_mlp_input, hidden_size)
        self.out_mlp_1 = nn.LayerNorm(hidden_size)
        self.out_mlp_2 = nn.LeakyReLU()
        self.out_mlp_3 = nn.Linear(hidden_size, hidden_size)
        self.out_mlp_4 = nn.LayerNorm(hidden_size)
        self.out_mlp_5 = nn.LeakyReLU()

        self.harmonic_head = nn.Linear(hidden_size, n_harmonic + 1)
        self.noise_head = nn.Linear(hidden_size, n_bands)
        f0_in_dim = hidden_size + 5 if f0_uses_note else hidden_size + 4
        self.f0_head = nn.Linear(f0_in_dim, 1)
        self.fast_head = nn.Linear(3, (n_harmonic + 1) + n_bands)

        # Always construct touch_amp_proj with fixed schema for TorchScript type stability;
        # only invoked when self.touch_amp_head_enabled is True.
        self.touch_amp_proj = nn.Linear(3 + sound_emb_dim, 1 + n_harmonic + n_bands)
        with torch.no_grad():
            self.f0_head.bias.zero_()
            self.fast_head.weight.zero_()
            self.fast_head.bias.zero_()
            self.touch_amp_proj.weight.zero_()
            self.touch_amp_proj.bias.fill_(-6.0)

        # --- Static synthesis buffers ---
        self.register_buffer(
            "harmonics",
            torch.arange(1, n_harmonic + 1, dtype=torch.float32).view(1, -1),
        )
        self.register_buffer(
            "ramp",
            torch.linspace(1.0 / block_size, 1.0, block_size, dtype=torch.float32).view(-1, 1),
        )
        # Filter length from irfft(n_bands) is 2 * (n_bands - 1)
        self.noise_filter_size: int = 2 * (n_bands - 1)
        self.register_buffer(
            "noise_hann",
            torch.hann_window(self.noise_filter_size, dtype=torch.float32),
        )

        # --- Partitioned causal FFT reverb buffers ---
        rev_fft_size = 1 << (2 * block_size - 1).bit_length()  # 1024 for block_size=480
        self.rev_fft_size: int = int(rev_fft_size)
        self.rev_n_bins: int = self.rev_fft_size // 2 + 1
        self.rev_overlap_len: int = self.rev_fft_size - self.block_size
        self.rev_tail_len: int = self.rev_overlap_len - self.block_size

        if reverb_ir is not None and reverb_ir.numel() > 0:
            ir_1d = reverb_ir.detach().to(torch.float32).reshape(-1)
            n_parts = max(1, int(math.ceil(ir_1d.numel() / float(block_size))))
            ir_padded = torch.zeros(n_parts * block_size, dtype=torch.float32)
            ir_padded[: ir_1d.numel()] = ir_1d
            ir_blocks = ir_padded.view(n_parts, block_size)
            H = torch.fft.rfft(ir_blocks, n=self.rev_fft_size, dim=-1)
            h_real = H.real.contiguous()
            h_imag = H.imag.contiguous()
        else:
            n_parts = 1
            impulse = torch.zeros(1, block_size, dtype=torch.float32)
            impulse[0, 0] = 1.0
            H = torch.fft.rfft(impulse, n=self.rev_fft_size, dim=-1)
            h_real = H.real.contiguous()
            h_imag = H.imag.contiguous()

        self.rev_n_parts: int = int(n_parts)
        self.register_buffer("rev_h_real", h_real)
        self.register_buffer("rev_h_imag", h_imag)
        self.register_buffer("rev_arange", torch.arange(self.rev_n_parts, dtype=torch.int64))

        # --- Streaming state buffers ---
        # Scalar phase/time accumulators use float64 to match Python float precision
        # in realtime_ddsp.StreamingSensorDDSP (avoids 1-block attack_lag_s boundary drift).
        self.register_buffer("h", torch.zeros(1, 1, hidden_size, dtype=torch.float32))
        self.register_buffer("touch_time_buf", torch.zeros(1, dtype=torch.float64))
        self.register_buffer("osc_phase_buf", torch.zeros(1, dtype=torch.float64))
        self.register_buffer("lfo_phase_buf", torch.zeros(1, dtype=torch.float64))
        self.register_buffer("prev_f0", torch.zeros(1, 1, dtype=torch.float32))
        self.register_buffer("prev_amps", torch.zeros(1, n_harmonic, dtype=torch.float32))
        self.register_buffer("has_prev_buf", torch.zeros(1, dtype=torch.int64))
        self.register_buffer("prev_white", torch.zeros(1, 1, block_size, dtype=torch.float32))

        # Partitioned reverb streaming state
        self.register_buffer(
            "rev_x_real", torch.zeros(self.rev_n_parts, self.rev_n_bins, dtype=torch.float32)
        )
        self.register_buffer(
            "rev_x_imag", torch.zeros(self.rev_n_parts, self.rev_n_bins, dtype=torch.float32)
        )
        self.register_buffer("rev_ptr_buf", torch.zeros(1, dtype=torch.int64))
        self.register_buffer(
            "rev_overlap", torch.zeros(self.rev_overlap_len, dtype=torch.float32)
        )

        # Output FIFO for block_size (480) <-> in_ratio (64) adaptation
        self.register_buffer("out_buf", torch.zeros(block_size + in_ratio, dtype=torch.float32))
        self.register_buffer("out_len_buf", torch.zeros(1, dtype=torch.int64))

    # --- nn.ar / nn_tilde ABI methods ---

    @torch.jit.export
    def get_methods(self) -> List[str]:
        return self._methods

    @torch.jit.export
    def get_attributes(self) -> List[str]:
        return self._attributes

    @torch.jit.export
    def get_reset(self) -> bool:
        return self.reset_flag

    @torch.jit.export
    def set_reset(self, val: bool) -> int:
        self.reset_flag = val
        if val:
            self.reset_state()
        return 0

    @torch.jit.export
    def reset_state(self) -> int:
        """Reset all internal streaming state."""
        self.h.zero_()
        self.touch_time_buf.zero_()
        self.osc_phase_buf.zero_()
        self.lfo_phase_buf.zero_()
        self.prev_f0.zero_()
        self.prev_amps.zero_()
        self.has_prev_buf.zero_()
        self.prev_white.zero_()
        self.rev_x_real.zero_()
        self.rev_x_imag.zero_()
        self.rev_ptr_buf.zero_()
        self.rev_overlap.zero_()
        self.out_buf.zero_()
        self.out_len_buf.zero_()
        return 0

    # --- DSP helpers (TorchScript-safe, matching engine_ddsp/synth.py) ---

    def _scale_function(self, x: torch.Tensor) -> torch.Tensor:
        return 2.0 * torch.pow(torch.sigmoid(x), math.log(10.0)) + 1e-7

    def _remove_above_nyquist(self, amplitudes: torch.Tensor, f0: torch.Tensor) -> torch.Tensor:
        freqs = f0 * self.harmonics.view(1, 1, -1)
        mask = (freqs < (float(self.sampling_rate) * 0.5)).float() + 1e-4
        return amplitudes * mask

    def _amp_to_impulse_response(self, amp: torch.Tensor) -> torch.Tensor:
        # amp: (1, 1, n_bands)
        amp_c = torch.complex(amp, torch.zeros_like(amp))
        ir = torch.fft.irfft(amp_c, dim=-1)
        half = self.noise_filter_size // 2
        ir = torch.roll(ir, shifts=half, dims=-1)
        ir = ir * self.noise_hann
        ir = F.pad(ir, (0, self.block_size - self.noise_filter_size))
        ir = torch.roll(ir, shifts=-half, dims=-1)
        return ir

    def _apply_reverb(self, sig: torch.Tensor) -> torch.Tensor:
        ptr = int(self.rev_ptr_buf[0].item())
        x_spec = torch.fft.rfft(sig, n=self.rev_fft_size)
        self.rev_x_real[ptr].copy_(x_spec.real)
        self.rev_x_imag[ptr].copy_(x_spec.imag)

        idx = torch.remainder(ptr - self.rev_arange, self.rev_n_parts)
        xr = self.rev_x_real.index_select(0, idx)
        xi = self.rev_x_imag.index_select(0, idx)
        yr = (xr * self.rev_h_real - xi * self.rev_h_imag).sum(dim=0)
        yi = (xr * self.rev_h_imag + xi * self.rev_h_real).sum(dim=0)
        y_full = torch.fft.irfft(torch.complex(yr, yi), n=self.rev_fft_size)

        out = y_full[: self.block_size] + self.rev_overlap[: self.block_size]
        new_ov = y_full[self.block_size :].clone()
        if self.rev_tail_len > 0:
            new_ov[: self.rev_tail_len] = (
                new_ov[: self.rev_tail_len] + self.rev_overlap[self.block_size :]
            )
        self.rev_overlap.copy_(new_ov)
        self.rev_ptr_buf.fill_((ptr + 1) % self.rev_n_parts)
        return out

    def _sanitize_sensor(self, val: float) -> float:
        if math.isnan(val) or math.isinf(val):
            return 0.0
        if val < 0.0:
            return 0.0
        if val > 1.0:
            return 1.0
        return val

    def _sanitize_sound_id(self, val: float) -> int:
        if math.isnan(val) or math.isinf(val):
            return 0
        max_id = float(self.n_sounds - 1)
        if val < 0.0:
            val = 0.0
        elif val > max_id:
            val = max_id
        sid = int(round(val))
        if sid < 0:
            sid = 0
        elif sid >= self.n_sounds:
            sid = self.n_sounds - 1
        return sid

    def _sanitize_note_hz(self, val: float) -> float:
        if math.isnan(val) or math.isinf(val) or val <= 0.0:
            return 0.0
        nyquist = float(self.sampling_rate) * 0.5
        if val > nyquist:
            return nyquist
        return val

    def _step_480(self, sensor_val: float, sound_id: int, note_hz_val: float) -> torch.Tensor:
        """Synthesize one 480-sample causal SensorDDSP block."""
        device = self.h.device

        # Sanitize external controls before any state update
        sensor_val = self._sanitize_sensor(sensor_val)
        if sound_id < 0:
            sound_id = 0
        elif sound_id >= self.n_sounds:
            sound_id = self.n_sounds - 1
        note_hz_val = self._sanitize_note_hz(note_hz_val)

        # 1. Touch features
        if self.touch_mode == 1:
            # Sensor-proxy features, identical to scripts/forest/train_forest_ddsp.py
            t_sec = sensor_val * 30.0
            touch_onset_val = 1.0 if (t_sec > 0.0 and t_sec <= 0.015) else 0.0
            t_feat0 = math.log1p(t_sec)
            t_feat1 = math.exp(-t_sec / 0.5)
            t_feat2 = t_sec if t_sec <= 40.0 else 40.0
            if t_feat2 < 0.0:
                t_feat2 = 0.0
        else:
            # Live touch_time state machine
            current_touch_time = float(self.touch_time_buf[0].item())
            if sensor_val >= self.touch_threshold:
                touch_onset_val = 1.0 if current_touch_time == 0.0 else 0.0
                t_sec = current_touch_time + self.dt
                self.touch_time_buf.fill_(t_sec)
            else:
                self.touch_time_buf.fill_(0.0)
                t_sec = 0.0
                touch_onset_val = 0.0

            t_feat0 = math.log1p(t_sec)
            t_feat1 = math.exp(-t_sec / 0.5) if t_sec > 0.0 else 0.0
            t_feat2 = t_sec if t_sec <= 40.0 else 40.0
            if t_feat2 < 0.0:
                t_feat2 = 0.0

        sensor_t = torch.tensor([[[sensor_val]]], dtype=torch.float32, device=device)
        touch_t = torch.tensor([[[t_feat0, t_feat1, t_feat2]]], dtype=torch.float32, device=device)
        onset_t = torch.tensor([[[touch_onset_val]]], dtype=torch.float32, device=device)
        sound_t = torch.tensor([sound_id], dtype=torch.int64, device=device)
        note_t = torch.tensor([[[note_hz_val]]], dtype=torch.float32, device=device)

        # 2. Encoder MLPs + stateful GRU + output MLP
        sensor_mlp = self.mlp_sensor_2(self.mlp_sensor_1(self.mlp_sensor_0(sensor_t)))
        sensor_mlp = self.mlp_sensor_5(self.mlp_sensor_4(self.mlp_sensor_3(sensor_mlp)))

        touch_mlp = self.mlp_touch_2(self.mlp_touch_1(self.mlp_touch_0(touch_t)))
        touch_mlp = self.mlp_touch_5(self.mlp_touch_4(self.mlp_touch_3(touch_mlp)))

        emb = self.sound_emb(sound_t).unsqueeze(1)

        gru_in = torch.cat([sensor_mlp, touch_mlp, emb], dim=-1)
        gru_out, h_new = self.gru(gru_in, self.h)
        self.h.copy_(h_new)

        mlp_in = torch.cat([gru_out, sensor_t, touch_t, emb, onset_t], dim=-1)
        mlp_out = self.out_mlp_2(self.out_mlp_1(self.out_mlp_0(mlp_in)))
        mlp_out = self.out_mlp_5(self.out_mlp_4(self.out_mlp_3(mlp_out)))

        # 3. Heads + lagged fast_head
        harmonic_param = self.harmonic_head(mlp_out)
        noise_param = self.noise_head(mlp_out)

        t_sec_raw = torch.expm1(touch_t[..., :1].clamp(min=0.0))
        in_t = (t_sec_raw > 0.0).float()
        lag = self.attack_lag_s[sound_t].view(-1, 1, 1)
        t_d = t_sec_raw - lag
        gate = in_t * (t_d >= 0.0).float()
        t_dc = t_d.clamp(min=0.0)
        fast = torch.cat(
            [
                gate * torch.exp(-t_dc / 0.03),
                gate * torch.exp(-t_dc / 0.1),
                gate * torch.exp(-t_dc / 0.3),
            ],
            dim=-1,
        )
        fh = self.fast_head(fast)
        n_harm_out = self.n_harmonic + 1
        harmonic_param = harmonic_param + fh[..., :n_harm_out]
        noise_param = noise_param + fh[..., n_harm_out:]

        # 4. f0 + stateful hybrid LFO
        f0 = torch.zeros_like(note_t)
        if not self.noise_only:
            f0_base = self.f0_base[sound_t].view(1, 1, 1)
            note_f0 = torch.where(note_t > 0.0, note_t, f0_base)

            if self.freeze_f0:
                f0_deviation = torch.zeros_like(note_t)
            else:
                if self.f0_uses_note:
                    f0_in = torch.cat([mlp_out, onset_t, touch_t, note_t], dim=-1)
                else:
                    f0_in = torch.cat([mlp_out, onset_t, touch_t], dim=-1)
                f0_deviation = torch.clamp(self.f0_head(f0_in), -3.0, 3.0)

            f0 = note_f0 * torch.pow(2.0, self.max_f0_octaves * torch.tanh(f0_deviation))

            in_touch = (touch_t[..., :1] > 0.0).float()
            rate_emb = self.lfo_rate_emb(sound_t).squeeze(-1)
            depth_mul = self.lfo_depth_mul_base[sound_t] + self.lfo_depth_mul_emb(sound_t).squeeze(-1)
            depth_add_emb = self.lfo_depth_add_emb(sound_t).squeeze(-1)

            buildup = float(self.swarm_depth_buildup[0].item())
            dpower = float(self.swarm_depth_power[0].item())
            dmin = float(self.swarm_depth_min[0].item())
            if buildup > 0.0 and sound_id == 2:
                t_contact = t_sec_raw * in_t
                u = (t_contact / buildup).clamp(0.0, 1.0)
                if dpower == 1.0 and dmin == 0.0:
                    depth_mul = depth_mul * u.view(-1)
                else:
                    d_max = float(self.lfo_depth_mul_base[sound_id].item())
                    u_val = float(u.item())
                    sw_depth = dmin + (d_max - dmin) * (u_val ** dpower)
                    depth_mul = torch.tensor([sw_depth], dtype=torch.float32, device=device)

            t_sc = (t_sec_raw - lag).clamp(min=0.0) * in_t
            depth_add_t = (
                (0.5 * t_sc).clamp(max=20.0) + 0.1 * depth_add_emb.view(-1, 1, 1)
            ) * (self.lfo_depth_add_base[sound_t] > 0.0).float().view(-1, 1, 1)
            rate_t = 1.0 + (0.3 * t_sc).clamp(1.0, 30.0) + 0.1 * rate_emb.view(-1, 1, 1)

            new_lfo_phase = (float(self.lfo_phase_buf[0].item()) + float(rate_t.item()) * self.dt) % 1.0
            self.lfo_phase_buf.fill_(new_lfo_phase)
            sin_phase = math.sin(2.0 * math.pi * new_lfo_phase)

            f0 = f0 * (1.0 + in_touch * depth_mul.view(1, 1, 1) * sin_phase)
            f0 = f0 + in_touch * depth_add_t * sin_phase
            f0 = torch.clamp(f0, 20.0, 2000.0)

        # 5. Harmonic & noise scaling
        amplitudes = torch.zeros_like(harmonic_param[..., 1:])
        if not self.noise_only:
            harmonic_param = self._scale_function(harmonic_param)
            total_amp = harmonic_param[..., :1]
            amplitudes = self._remove_above_nyquist(harmonic_param[..., 1:], f0)
            amplitudes = amplitudes / (amplitudes.sum(dim=-1, keepdim=True) + 1e-8)
            amplitudes = amplitudes * total_amp

        noise_scaled = self._scale_function(noise_param - 5.0)

        if self.touch_amp_head_enabled:
            raw = self.touch_amp_proj(torch.cat([fast, emb], dim=-1))
            if not self.noise_only:
                t_harm_amp = gate * F.softplus(raw[..., :1])
                t_harm_dist = F.softmax(raw[..., 1 : 1 + self.n_harmonic], dim=-1)
                t_harm = self._remove_above_nyquist(t_harm_dist * t_harm_amp, f0)
                amplitudes = amplitudes + t_harm
            t_noise = gate * F.softplus(raw[..., 1 + self.n_harmonic :])
            noise_scaled = noise_scaled + t_noise

        # 6. Smooth interpolation + continuous-phase additive synth
        harmonic = torch.zeros(self.block_size, dtype=torch.float32, device=device)
        if not self.noise_only:
            curr_f0 = f0.view(1, 1)
            curr_amps = amplitudes.view(1, -1)

            if int(self.has_prev_buf[0].item()) == 0:
                self.prev_f0.copy_(curr_f0)
                self.prev_amps.copy_(curr_amps)
                self.has_prev_buf.fill_(1)

            if self.hold_controls:
                f0_up = curr_f0 + self.ramp * 0.0
                amps_up = curr_amps + self.ramp * 0.0
            else:
                f0_up = self.prev_f0 + self.ramp * (curr_f0 - self.prev_f0)
                amps_up = self.prev_amps + self.ramp * (curr_amps - self.prev_amps)
            self.prev_f0.copy_(curr_f0)
            self.prev_amps.copy_(curr_amps)

            dphi = (2.0 * math.pi / float(self.sampling_rate)) * f0_up
            omega = float(self.osc_phase_buf[0].item()) + torch.cumsum(dphi, dim=0)
            new_phase = float(omega[-1, 0].item()) % (2.0 * math.pi)
            self.osc_phase_buf.fill_(new_phase)
            harmonic = (torch.sin(omega * self.harmonics) * amps_up).sum(dim=-1)

        # 7. Causal filtered noise
        white = torch.rand(1, 1, self.block_size, dtype=torch.float32, device=device) * 2.0 - 1.0
        impulse = self._amp_to_impulse_response(noise_scaled)

        if self.noise_history:
            x_cat = torch.cat([self.prev_white, white], dim=-1)
        else:
            x_cat = torch.cat([torch.zeros_like(white), white], dim=-1)
        k_pad = F.pad(impulse, (0, self.block_size))
        noise_out = torch.fft.irfft(
            torch.fft.rfft(x_cat) * torch.fft.rfft(k_pad), n=2 * self.block_size
        )[0, 0, self.block_size :]
        self.prev_white.copy_(white)

        sig = (noise_out if self.noise_only else harmonic + noise_out).view(-1)

        # 8. Optional causal partitioned FFT reverb
        if self.use_reverb:
            sig = self._apply_reverb(sig)

        # 9. Soft limiter
        sig = torch.tanh(sig)
        return sig

    @torch.jit.export
    def step_block(
        self, sensor: float, sound_id: int, note_hz: float, reset: bool
    ) -> torch.Tensor:
        """Synthesize one exact 480-sample block (for direct Python evaluation/parity)."""
        if reset:
            self.reset_state()
        return self._step_480(sensor, sound_id, note_hz)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        nn.ar streaming entry point.

        Args:
            x: [1, 4, T_frames] float32 control frames at sr / in_ratio Hz.
               Channels: [sensor, sound_id, note_hz, reset].

        Returns:
            audio: [1, 1, T_frames * in_ratio] float32 mono audio at sr Hz.
        """
        if x.dim() != 3 or x.shape[1] != 4:
            raise RuntimeError(
                "SentireNN expects input shape [1, 4, T_frames], got rank="
                + str(x.dim())
                + " channels="
                + str(x.shape[1] if x.dim() >= 2 else -1)
            )
        B = x.shape[0]
        if B != 1:
            raise RuntimeError(
                "SentireNN only supports batch size 1 (mono streaming state), got B=" + str(B)
            )
        T_frames = x.shape[2]
        n_out = T_frames * self.in_ratio
        out = torch.zeros(1, 1, n_out, dtype=torch.float32, device=x.device)

        for f in range(T_frames):
            rst_val = float(x[0, 3, f].item())
            if (not math.isnan(rst_val)) and (not math.isinf(rst_val)) and rst_val > 0.5:
                self.reset_state()

            cur_len = int(self.out_len_buf[0].item())
            if cur_len < self.in_ratio:
                sensor_f = self._sanitize_sensor(float(x[0, 0, f].item()))
                sound_f = self._sanitize_sound_id(float(x[0, 1, f].item()))
                note_f = self._sanitize_note_hz(float(x[0, 2, f].item()))
                blk = self._step_480(sensor_f, sound_f, note_f)
                self.out_buf[cur_len : cur_len + self.block_size].copy_(blk)
                cur_len = cur_len + self.block_size

            start = f * self.in_ratio
            out[0, 0, start : start + self.in_ratio].copy_(self.out_buf[: self.in_ratio])
            rem = cur_len - self.in_ratio
            if rem > 0:
                self.out_buf[:rem].copy_(self.out_buf[self.in_ratio : cur_len].clone())
            self.out_len_buf.fill_(rem)

        return out


def build_sentire_nn_from_checkpoint(
    run_dir: str,
    ckpt_name: str = "state_final.pth",
    touch_threshold: float = 0.98,
    in_ratio: int = 64,
    use_reverb: bool = True,
    freeze_f0: bool = False,
    touch_mode: int = 0,
    noise_history: bool = True,
    hold_controls: bool = False,
    noise_only: Optional[bool] = None,
) -> Tuple[SentireNN, dict]:
    """Load a SensorDDSP checkpoint into a standalone SentireNN instance."""
    config_path = os.path.join(run_dir, "config.yaml")
    ckpt_path = os.path.join(run_dir, ckpt_name)
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config not found: {config_path}")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    with open(config_path) as f:
        run_config = yaml.safe_load(f)

    # weights_only=False: local trusted trainer checkpoints may hold numpy scalars (val_loss)
    state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(state_dict, dict) and "model" in state_dict and "f0_base" not in state_dict:
        state_dict = state_dict["model"]  # trainer checkpoints: {'model', 'step', 'val_loss'}
    model_cfg = dict(run_config["model"])
    noise_only = bool(model_cfg.get("noise_only", False)) if noise_only is None else bool(noise_only)

    n_sounds = int(state_dict["f0_base"].shape[0])
    hidden_size = int(model_cfg.get("hidden_size", 512))
    n_harmonic = int(model_cfg.get("n_harmonic", 100))
    n_bands = int(model_cfg.get("n_bands", 65))
    sampling_rate = int(model_cfg.get("sampling_rate", 48000))
    block_size = int(model_cfg.get("block_size", 480))
    sound_emb_dim = int(model_cfg.get("sound_emb_dim", 16))
    max_f0_octaves = float(model_cfg.get("max_f0_octaves", 2.0))

    ckpt_f0_in = int(state_dict["f0_head.weight"].shape[1])
    f0_uses_note = ckpt_f0_in == (hidden_size + 5)
    touch_amp_head_enabled = "touch_amp_proj.weight" in state_dict

    swarm_depth_buildup = float(state_dict.get("swarm_depth_buildup", torch.tensor([0.0])).item())
    swarm_depth_power = float(state_dict.get("swarm_depth_power", torch.tensor([1.0])).item())
    swarm_depth_min = float(state_dict.get("swarm_depth_min", torch.tensor([0.0])).item())

    # Apply explicit config LFO overrides if present (mirrors realtime_ddsp.load_sensor_ddsp)
    lfo_rate_base = state_dict["lfo_rate_base"].clone()
    lfo_depth_mul_base = state_dict["lfo_depth_mul_base"].clone()
    lfo_depth_add_base = state_dict["lfo_depth_add_base"].clone()
    if model_cfg.get("lfo_rate_base") is not None and len(model_cfg["lfo_rate_base"]) == n_sounds:
        lfo_rate_base = torch.tensor(model_cfg["lfo_rate_base"], dtype=torch.float32)
    if (
        model_cfg.get("lfo_depth_mul_base") is not None
        and len(model_cfg["lfo_depth_mul_base"]) == n_sounds
    ):
        lfo_depth_mul_base = torch.tensor(model_cfg["lfo_depth_mul_base"], dtype=torch.float32)
    if (
        model_cfg.get("lfo_depth_add_base") is not None
        and len(model_cfg["lfo_depth_add_base"]) == n_sounds
    ):
        lfo_depth_add_base = torch.tensor(model_cfg["lfo_depth_add_base"], dtype=torch.float32)

    # Build frozen reverb impulse response matching engine_ddsp.synth.Reverb.build_impulse()
    reverb_ir = None
    if use_reverb and "reverb.noise" in state_dict and "reverb.decay" in state_dict:
        rev_noise = state_dict["reverb.noise"].to(torch.float32)
        rev_decay = state_dict["reverb.decay"].to(torch.float32)
        rev_wet = state_dict["reverb.wet"].to(torch.float32)
        if "reverb.t" in state_dict:
            rev_t = state_dict["reverb.t"].to(torch.float32)
        else:
            rev_t = (torch.arange(rev_noise.shape[0], dtype=torch.float32) / float(sampling_rate)).reshape(
                1, -1, 1
            )
        t_env = torch.exp(-F.softplus(-rev_decay) * rev_t * 500.0)
        impulse = (rev_noise * t_env) * torch.sigmoid(rev_wet)
        impulse[:, 0] = 1.0
        reverb_ir = impulse.squeeze(0).squeeze(-1)

    model = SentireNN(
        n_sounds=n_sounds,
        hidden_size=hidden_size,
        n_harmonic=n_harmonic,
        n_bands=n_bands,
        sampling_rate=sampling_rate,
        block_size=block_size,
        in_ratio=in_ratio,
        sound_emb_dim=sound_emb_dim,
        max_f0_octaves=max_f0_octaves,
        f0_base=state_dict["f0_base"],
        lfo_rate_base=lfo_rate_base,
        lfo_depth_mul_base=lfo_depth_mul_base,
        lfo_depth_add_base=lfo_depth_add_base,
        attack_lag_s=state_dict.get("attack_lag_s", None),
        touch_threshold=touch_threshold,
        f0_uses_note=f0_uses_note,
        touch_amp_head_enabled=touch_amp_head_enabled,
        swarm_depth_buildup=swarm_depth_buildup,
        swarm_depth_power=swarm_depth_power,
        swarm_depth_min=swarm_depth_min,
        freeze_f0=freeze_f0,
        use_reverb=use_reverb and (reverb_ir is not None),
        reverb_ir=reverb_ir,
        touch_mode=touch_mode,
        noise_history=noise_history,
        hold_controls=hold_controls,
        noise_only=noise_only,
    )

    # Map checkpoint weights into flattened SentireNN parameter names
    export_state_dict = {
        "mlp_sensor_0.weight": state_dict["mlp_sensor.0.weight"],
        "mlp_sensor_0.bias": state_dict["mlp_sensor.0.bias"],
        "mlp_sensor_1.weight": state_dict["mlp_sensor.1.weight"],
        "mlp_sensor_1.bias": state_dict["mlp_sensor.1.bias"],
        "mlp_sensor_3.weight": state_dict["mlp_sensor.3.weight"],
        "mlp_sensor_3.bias": state_dict["mlp_sensor.3.bias"],
        "mlp_sensor_4.weight": state_dict["mlp_sensor.4.weight"],
        "mlp_sensor_4.bias": state_dict["mlp_sensor.4.bias"],
        "mlp_touch_0.weight": state_dict["mlp_touch.0.weight"],
        "mlp_touch_0.bias": state_dict["mlp_touch.0.bias"],
        "mlp_touch_1.weight": state_dict["mlp_touch.1.weight"],
        "mlp_touch_1.bias": state_dict["mlp_touch.1.bias"],
        "mlp_touch_3.weight": state_dict["mlp_touch.3.weight"],
        "mlp_touch_3.bias": state_dict["mlp_touch.3.bias"],
        "mlp_touch_4.weight": state_dict["mlp_touch.4.weight"],
        "mlp_touch_4.bias": state_dict["mlp_touch.4.bias"],
        "sound_emb.weight": state_dict["sound_emb.weight"],
        "lfo_rate_emb.weight": state_dict["lfo_rate_emb.weight"],
        "lfo_depth_mul_emb.weight": state_dict["lfo_depth_mul_emb.weight"],
        "lfo_depth_add_emb.weight": state_dict["lfo_depth_add_emb.weight"],
        "gru.weight_ih_l0": state_dict["gru.weight_ih_l0"],
        "gru.weight_hh_l0": state_dict["gru.weight_hh_l0"],
        "gru.bias_ih_l0": state_dict["gru.bias_ih_l0"],
        "gru.bias_hh_l0": state_dict["gru.bias_hh_l0"],
        "out_mlp_0.weight": state_dict["out_mlp.0.weight"],
        "out_mlp_0.bias": state_dict["out_mlp.0.bias"],
        "out_mlp_1.weight": state_dict["out_mlp.1.weight"],
        "out_mlp_1.bias": state_dict["out_mlp.1.bias"],
        "out_mlp_3.weight": state_dict["out_mlp.3.weight"],
        "out_mlp_3.bias": state_dict["out_mlp.3.bias"],
        "out_mlp_4.weight": state_dict["out_mlp.4.weight"],
        "out_mlp_4.bias": state_dict["out_mlp.4.bias"],
        "harmonic_head.weight": state_dict["harmonic_head.weight"],
        "harmonic_head.bias": state_dict["harmonic_head.bias"],
        "noise_head.weight": state_dict["noise_head.weight"],
        "noise_head.bias": state_dict["noise_head.bias"],
        "f0_head.weight": state_dict["f0_head.weight"],
        "f0_head.bias": state_dict["f0_head.bias"],
    }

    if "fast_head.weight" in state_dict:
        export_state_dict["fast_head.weight"] = state_dict["fast_head.weight"]
        export_state_dict["fast_head.bias"] = state_dict["fast_head.bias"]
    else:
        export_state_dict["fast_head.weight"] = model.fast_head.weight.detach().clone()
        export_state_dict["fast_head.bias"] = model.fast_head.bias.detach().clone()

    if touch_amp_head_enabled:
        export_state_dict["touch_amp_proj.weight"] = state_dict["touch_amp_proj.weight"]
        export_state_dict["touch_amp_proj.bias"] = state_dict["touch_amp_proj.bias"]
    else:
        export_state_dict["touch_amp_proj.weight"] = model.touch_amp_proj.weight.detach().clone()
        export_state_dict["touch_amp_proj.bias"] = model.touch_amp_proj.bias.detach().clone()

    # Preserve all buffers already initialized on model
    full_sd = model.state_dict()
    for k, v in export_state_dict.items():
        if k not in full_sd:
            raise KeyError(f"Unexpected export key: {k}")
        if full_sd[k].shape != v.shape:
            raise ValueError(f"Shape mismatch for {k}: model {full_sd[k].shape} vs ckpt {v.shape}")
        full_sd[k] = v
    model.load_state_dict(full_sd, strict=True)
    model.eval()
    return model, run_config


def load_and_export(
    run_dir: str,
    ckpt_name: str,
    output_path: str,
    touch_threshold: float = 0.98,
    in_ratio: int = 64,
    use_reverb: bool = True,
    freeze_f0: bool = False,
    touch_mode: int = 0,
    noise_history: bool = True,
    hold_controls: bool = False,
    noise_only: Optional[bool] = None,
) -> str:
    """Load SensorDDSP checkpoint, script to TorchScript (nn.ar ABI), save, and verify."""
    model, _ = build_sentire_nn_from_checkpoint(
        run_dir=run_dir,
        ckpt_name=ckpt_name,
        touch_threshold=touch_threshold,
        in_ratio=in_ratio,
        use_reverb=use_reverb,
        freeze_f0=freeze_f0,
        touch_mode=touch_mode,
        noise_history=noise_history,
        hold_controls=hold_controls,
        noise_only=noise_only,
    )

    # Sanity-check eager forward pass
    model.reset_state()
    with torch.no_grad():
        x_test = torch.zeros(1, 4, 8, dtype=torch.float32)  # 8 * 64 = 512 samples
        x_test[0, 0, :] = 0.5
        out_eager = model(x_test)
        if out_eager.shape != (1, 1, 8 * in_ratio):
            raise RuntimeError(f"Unexpected eager output shape: {tuple(out_eager.shape)}")
        if torch.isnan(out_eager).any() or torch.isinf(out_eager).any():
            raise RuntimeError("NaN or Inf detected in eager forward pass")

    # Reset state before scripting so exported model starts clean
    model.reset_state()
    scripted = torch.jit.script(model)

    out_dir = os.path.dirname(os.path.abspath(output_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    scripted.save(output_path)

    # Verify round-trip reload and deterministic output
    loaded = torch.jit.load(output_path, map_location="cpu")
    loaded.eval()
    with torch.no_grad():
        torch.manual_seed(0)
        model.reset_state()
        y_eager = model(x_test)
        torch.manual_seed(0)
        loaded.reset_state()
        y_ts = loaded(x_test)
        max_diff = float((y_eager - y_ts).abs().max().item())
        if max_diff > 1e-5:
            raise RuntimeError(f"TorchScript mismatch vs eager: max_diff={max_diff}")

    print(f"Exported nn.ar TorchScript model to: {output_path}")
    print(f"  torch version : {torch.__version__}")
    print(f"  sr            : {loaded.sr} Hz")
    print(f"  methods       : {loaded.get_methods()}")
    print(f"  attributes    : {loaded.get_attributes()}")
    print(f"  forward_params: {loaded.forward_params.tolist()}")
    print(f"  use_reverb    : {use_reverb}")
    print(f"  eager vs TS   : max_diff={max_diff:.2e}")
    return output_path


def main():
    parser = argparse.ArgumentParser(
        description="Export SensorDDSP as an nn.ar-compatible TorchScript (.ts) model"
    )
    parser.add_argument("--run", required=True, help="Run directory with config.yaml")
    parser.add_argument("--ckpt", default="state_final.pth", help="Checkpoint filename")
    parser.add_argument("--output", required=True, help="Output path for TorchScript (.ts) model")
    parser.add_argument(
        "--touch-threshold",
        type=float,
        default=0.98,
        help="Touch threshold (default: 0.98)",
    )
    parser.add_argument(
        "--in-ratio",
        type=int,
        default=64,
        help="nn.ar input frame ratio in samples, power of 2 (default: 64)",
    )
    parser.add_argument(
        "--no-reverb",
        action="store_true",
        help="Disable causal partitioned FFT reverb (dry output)",
    )
    parser.add_argument(
        "--freeze-f0",
        action="store_true",
        help="Freeze f0_head deviation to 0 (use note_hz / f0_base directly)",
    )
    args = parser.parse_args()

    load_and_export(
        run_dir=args.run,
        ckpt_name=args.ckpt,
        output_path=args.output,
        touch_threshold=args.touch_threshold,
        in_ratio=args.in_ratio,
        use_reverb=not args.no_reverb,
        freeze_f0=args.freeze_f0,
    )


if __name__ == "__main__":
    main()
