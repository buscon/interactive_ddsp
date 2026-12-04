#!/usr/bin/env python3
"""
Export SensorDDSP model as TorchScript for SuperCollider nn.ar integration.

This script loads a trained SensorDDSP model and exports it as a TorchScript module
with a clean interface for real-time inference.

Note: Due to TorchScript limitations with dynamic attribute assignment in the
SensorDDSP forward method (specifically the _last_f0 assignment), this export
uses a wrapper approach that extracts the model components and implements
a stateful streaming interface.

Usage:
    python3 scripts/export_sentire_nn.py \
        --run /home/marcello/Documents/interactive_ddsp/runs/bakeoff_ddsp_poc/stageB_v8c_b \
        --ckpt state_final.pth \
        --output /tmp/sentire_nn.pt
"""
import argparse
import math
import os
import sys
import yaml
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engine_ddsp.sensor_ddsp import SensorDDSP
from engine_ddsp.synth import scale_function, remove_above_nyquist, amp_to_impulse_response


def load_sensor_ddsp_for_export(run_dir: str, ckpt_name: str, device: torch.device):
    """Load SensorDDSP model from checkpoint, handling buffer size mismatches."""
    config_path = os.path.join(run_dir, 'config.yaml')
    ckpt_path = os.path.join(run_dir, ckpt_name)
    
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    
    with open(config_path) as f:
        run_config = yaml.safe_load(f)
    
    state_dict = torch.load(ckpt_path, map_location='cpu')
    model_cfg = dict(run_config['model'])
    
    # Determine n_sounds from checkpoint
    n_sounds = int(state_dict['f0_base'].shape[0])
    model_cfg['n_sounds'] = n_sounds
    
    # Build f0_base_hz
    f0_override = model_cfg.pop('f0_base_hz_override', None)
    if f0_override is not None and len(f0_override) == n_sounds:
        f0_base_hz = [float(v) for v in f0_override]
    else:
        f0_base_hz = [float(v) for v in state_dict['f0_base'].tolist()]
    model_cfg['f0_base_hz'] = f0_base_hz
    
    # Remove buffer configs
    for key in ['lfo_rate_base', 'lfo_depth_mul_base', 'lfo_depth_add_base', 'attack_lag_s']:
        model_cfg.pop(key, None)
    
    # Handle onset_weighting
    onset_weighting = model_cfg.pop('onset_weighting', None)
    if onset_weighting:
        model_cfg['onset_weighting'] = onset_weighting
    
    model_cfg['touch_amp_head'] = 'touch_amp_proj.weight' in state_dict
    
    # Handle swarm parameters
    swarm_mode = model_cfg.pop('swarm_mode', 'legacy')
    swarm_depth_buildup = model_cfg.pop('swarm_depth_buildup', 0.0)
    swarm_depth_power = model_cfg.pop('swarm_depth_power', 1.0)
    swarm_depth_min = model_cfg.pop('swarm_depth_min', 0.0)
    
    # Construct model
    model = SensorDDSP(**model_cfg)
    
    # Fix attack_lag_s buffer size
    if model.attack_lag_s.shape[0] != n_sounds:
        if 'attack_lag_s' in state_dict:
            new_attack_lag = state_dict['attack_lag_s'].clone()
        else:
            default_lag = model.attack_lag_s
            new_attack_lag = torch.cat([
                default_lag,
                torch.full((n_sounds - default_lag.shape[0],), default_lag[-1].item(), dtype=torch.float32)
            ])
        model.register_buffer('attack_lag_s', new_attack_lag)
    
    # Resize other buffers if needed
    for buf_name in ('lfo_rate_base', 'lfo_depth_mul_base', 'lfo_depth_add_base'):
        if buf_name in state_dict and getattr(model, buf_name).shape != state_dict[buf_name].shape:
            model.register_buffer(buf_name, torch.zeros_like(state_dict[buf_name]))
    
    # Adapt f0_head input dimension if needed
    ckpt_f0_in = state_dict['f0_head.weight'].shape[1]
    if model.f0_head.in_features != ckpt_f0_in:
        model.f0_head = nn.Linear(ckpt_f0_in, 1)
    
    # Load state dict
    model.load_state_dict(state_dict, strict=True)
    
    # Apply config overrides
    with torch.no_grad():
        if 'lfo_rate_base' in run_config.get('model', {}):
            lfo_rate_cfg = run_config['model']['lfo_rate_base']
            if len(lfo_rate_cfg) == n_sounds:
                model.lfo_rate_base.copy_(torch.tensor(lfo_rate_cfg, dtype=torch.float32))
        if 'lfo_depth_mul_base' in run_config.get('model', {}):
            lfo_mul_cfg = run_config['model']['lfo_depth_mul_base']
            if len(lfo_mul_cfg) == n_sounds:
                model.lfo_depth_mul_base.copy_(torch.tensor(lfo_mul_cfg, dtype=torch.float32))
        if 'lfo_depth_add_base' in run_config.get('model', {}):
            lfo_add_cfg = run_config['model']['lfo_depth_add_base']
            if len(lfo_add_cfg) == n_sounds:
                model.lfo_depth_add_base.copy_(torch.tensor(lfo_add_cfg, dtype=torch.float32))
    
    model.to(device).eval()
    
    return model, run_config


class StreamingSensorDDSPExport(nn.Module):
    """
    Stateful streaming wrapper for SensorDDSP, designed for TorchScript export.
    
    This is a simplified version that provides the core streaming inference
    functionality without the problematic _last_f0 assignment.
    """
    
    def __init__(self, model: SensorDDSP, touch_threshold: float = 0.98):
        super().__init__()
        self.model = model
        self.sr = model.sampling_rate
        self.block_size = model.block_size
        self.dt = self.block_size / float(self.sr)
        self.touch_threshold = touch_threshold
        self.f0_uses_note = (model.f0_head.in_features == model.hidden_size + 5)
        
        # State buffers
        self.register_buffer("h", torch.zeros(1, 1, model.hidden_size, dtype=torch.float32))
        self.register_buffer("touch_time_buf", torch.tensor([0.0], dtype=torch.float32))
        self.register_buffer("osc_phase_buf", torch.tensor([0.0], dtype=torch.float32))
        self.register_buffer("lfo_phase_buf", torch.tensor([0.0], dtype=torch.float32))
        self.register_buffer("prev_f0", torch.zeros(1, 1, dtype=torch.float32))
        self.register_buffer("prev_amps", torch.zeros(1, model.n_harmonic, dtype=torch.float32))
        self.register_buffer("prev_white", torch.zeros(1, 1, self.block_size, dtype=torch.float32))
        
        # Precompute static tensors
        self.register_buffer(
            "harmonics",
            torch.arange(1, model.n_harmonic + 1, dtype=torch.float32).view(1, -1)
        )
        self.register_buffer(
            "ramp",
            torch.linspace(1.0 / self.block_size, 1.0, self.block_size, dtype=torch.float32).view(-1, 1)
        )

    def reset_state(self):
        """Reset all internal state."""
        self.h.zero_()
        self.touch_time_buf.fill_(0.0)
        self.osc_phase_buf.fill_(0.0)
        self.lfo_phase_buf.fill_(0.0)
        self.prev_f0.zero_()
        self.prev_amps.zero_()
        self.prev_white.zero_()

    def forward(self, sensor: torch.Tensor, sound_id: torch.Tensor, 
                note_hz: torch.Tensor, reset: torch.Tensor) -> torch.Tensor:
        """
        Synthesize one audio block.
        
        Args:
            sensor: [1] float tensor, proximity sensor value 0..1
            sound_id: [1] int tensor, sound ID
            note_hz: [1] float tensor, pitch override in Hz (0 = use f0_base)
            reset: [1] bool tensor, if True reset state
        
        Returns:
            audio: [480] float tensor, mono audio block
        """
        m = self.model
        device = sensor.device
        
        # Reset if requested
        if reset.bool().item():
            self.reset_state()
        
        # Clamp and convert inputs
        sensor_val = torch.clamp(sensor.float(), 0.0, 1.0)
        sound_id_int = torch.clamp(sound_id.int(), 0, m.n_sounds - 1)
        note_hz_val = note_hz.float()
        
        # Touch time state machine
        current_touch_time = self.touch_time_buf.item()
        if sensor_val.item() >= self.touch_threshold:
            touch_onset_val = 1.0 if current_touch_time == 0.0 else 0.0
            self.touch_time_buf.fill_(current_touch_time + self.dt)
        else:
            self.touch_time_buf.fill_(0.0)
            touch_onset_val = 0.0
        
        t_sec = self.touch_time_buf.item()
        t_feat0 = math.log1p(t_sec)
        t_feat1 = math.exp(-t_sec / 0.5) if t_sec > 0.0 else 0.0
        t_feat2 = min(max(t_sec, 0.0), 40.0)
        
        # Build input tensors
        sensor_t = sensor_val.view(1, 1, 1)
        touch_t = torch.tensor([[[t_feat0, t_feat1, t_feat2]]], dtype=torch.float32, device=device)
        onset_t = torch.tensor([[[touch_onset_val]]], dtype=torch.float32, device=device)
        sound_t = sound_id_int.view(1).to(device)
        note_t = note_hz_val.view(1, 1, 1).to(device)
        
        # Encoder MLPs + GRU + output MLP
        sensor_mlp = m.mlp_sensor(sensor_t)
        touch_mlp = m.mlp_touch(touch_t)
        emb = m.sound_emb(sound_t).unsqueeze(1)
        
        gru_in = torch.cat([sensor_mlp, touch_mlp, emb], dim=-1)
        gru_out, self.h = m.gru(gru_in, self.h)
        
        mlp_in = torch.cat([gru_out, sensor_t, touch_t, emb, onset_t], dim=-1)
        mlp_out = m.out_mlp(mlp_in)
        
        # Heads
        harmonic_param = m.harmonic_head(mlp_out)
        noise_param = m.noise_head(mlp_out)
        
        # Fast head
        t_sec_raw = torch.expm1(touch_t[..., :1].clamp(min=0))
        in_t = (t_sec_raw > 0).float()
        lag = m.attack_lag_s[sound_t].view(-1, 1, 1)
        t_d = t_sec_raw - lag
        gate = in_t * (t_d >= 0).float()
        t_dc = t_d.clamp(min=0)
        fast = torch.cat([
            gate * torch.exp(-t_dc / 0.03),
            gate * torch.exp(-t_dc / 0.1),
            gate * torch.exp(-t_dc / 0.3),
        ], dim=-1)
        fh = m.fast_head(fast)
        harmonic_param = harmonic_param + fh[..., :m.harmonic_head.out_features]
        noise_param = noise_param + fh[..., m.harmonic_head.out_features:]
        
        # f0 + LFO
        f0_base = m.f0_base[sound_t].view(1, 1, 1)
        note_f0 = torch.where(note_t > 0, note_t, f0_base)
        
        if self.f0_uses_note:
            f0_in = torch.cat([mlp_out, onset_t, touch_t, note_t], dim=-1)
        else:
            f0_in = torch.cat([mlp_out, onset_t, touch_t], dim=-1)
        f0_deviation = torch.clamp(m.f0_head(f0_in), -3.0, 3.0)
        
        f0 = note_f0 * (2.0 ** (m.max_f0_octaves * torch.tanh(f0_deviation)))
        
        in_touch = (touch_t[..., :1] > 0).float()
        rate_emb = m.lfo_rate_emb(sound_t).squeeze(-1)
        depth_mul = m.lfo_depth_mul_base[sound_t] + m.lfo_depth_mul_emb(sound_t).squeeze(-1)
        depth_add_emb = m.lfo_depth_add_emb(sound_t).squeeze(-1)
        
        # Swarm envelope
        _buildup = float(m.swarm_depth_buildup.item()) if hasattr(m, "swarm_depth_buildup") else 0.0
        _dpower = float(m.swarm_depth_power.item()) if hasattr(m, "swarm_depth_power") else 1.0
        _dmin = float(m.swarm_depth_min.item()) if hasattr(m, "swarm_depth_min") else 0.0
        if _buildup > 0.0 and int(sound_t.item()) == 2:
            t_contact = t_sec_raw * in_t
            u = (t_contact / _buildup).clamp(0.0, 1.0)
            if _dpower == 1.0 and _dmin == 0.0:
                depth_mul = depth_mul * u.view(-1)
            else:
                d_max = m.lfo_depth_mul_base[sound_t]
                sw_depth = _dmin + (float(d_max) - _dmin) * (float(u) ** _dpower)
                depth_mul = depth_mul.new_tensor(sw_depth)
        
        t_sc = (t_sec_raw - lag).clamp(min=0) * in_t
        depth_add_t = (
            (0.5 * t_sc).clamp(max=20.0) + 0.1 * depth_add_emb.view(-1, 1, 1)
        ) * (m.lfo_depth_add_base[sound_t] > 0).float().view(-1, 1, 1)
        rate_t = 1.0 + (0.3 * t_sc).clamp(1.0, 30.0) + 0.1 * rate_emb.view(-1, 1, 1)
        
        new_lfo_phase = (self.lfo_phase_buf.item() + float(rate_t.item()) * self.dt) % 1.0
        self.lfo_phase_buf.fill_(new_lfo_phase)
        sin_phase = math.sin(2.0 * math.pi * new_lfo_phase)
        
        f0 = f0 * (1.0 + in_touch * depth_mul.view(1, 1, 1) * sin_phase)
        f0 = f0 + in_touch * depth_add_t * sin_phase
        f0 = torch.clamp(f0, 20.0, 2000.0)
        
        # Harmonic & noise scaling
        harmonic_param = scale_function(harmonic_param)
        total_amp = harmonic_param[..., :1]
        amplitudes = remove_above_nyquist(harmonic_param[..., 1:], f0, self.sr)
        amplitudes = amplitudes / (amplitudes.sum(-1, keepdim=True) + 1e-8)
        amplitudes = amplitudes * total_amp
        
        noise_scaled = scale_function(noise_param - 5.0)
        
        if m.touch_amp_head_enabled:
            raw = m.touch_amp_proj(torch.cat([fast, emb], dim=-1))
            t_harm_amp = gate * F.softplus(raw[..., :1])
            t_harm_dist = F.softmax(raw[..., 1:1 + m.n_harmonic], dim=-1)
            t_harm = remove_above_nyquist(t_harm_dist * t_harm_amp, f0, self.sr)
            amplitudes = amplitudes + t_harm
            t_noise = gate * F.softplus(raw[..., 1 + m.n_harmonic:])
            noise_scaled = noise_scaled + t_noise
        
        # Smooth interpolation
        curr_f0 = f0.view(1, 1)
        curr_amps = amplitudes.view(1, -1)
        
        if self.prev_f0.sum().item() == 0.0:
            self.prev_f0.copy_(curr_f0)
            self.prev_amps.copy_(curr_amps)
        
        f0_up = self.prev_f0 + self.ramp * (curr_f0 - self.prev_f0)
        amps_up = self.prev_amps + self.ramp * (curr_amps - self.prev_amps)
        self.prev_f0.copy_(curr_f0)
        self.prev_amps.copy_(curr_amps)
        
        # Continuous-phase oscillator
        dphi = (2.0 * math.pi / self.sr) * f0_up
        omega = self.osc_phase_buf + torch.cumsum(dphi, dim=0)
        new_phase = float(omega[-1, 0].item()) % (2.0 * math.pi)
        self.osc_phase_buf.fill_(new_phase)
        harmonic = (torch.sin(omega * self.harmonics) * amps_up).sum(dim=-1)
        
        # Causal filtered noise
        white = torch.rand(1, 1, self.block_size, dtype=torch.float32, device=device) * 2.0 - 1.0
        impulse = amp_to_impulse_response(noise_scaled, self.block_size)
        
        x_cat = torch.cat([self.prev_white, white], dim=-1)
        k_pad = F.pad(impulse, (0, self.block_size))
        noise_out = torch.fft.irfft(
            torch.fft.rfft(x_cat) * torch.fft.rfft(k_pad), n=2 * self.block_size
        )[0, 0, self.block_size:]
        self.prev_white.copy_(white)
        
        sig = (harmonic + noise_out).view(-1)
        
        # Soft limiter
        sig = torch.tanh(sig)
        
        return sig


def load_and_export(run_dir: str, ckpt_name: str, output_path: str, 
                    touch_threshold: float = 0.98) -> str:
    """
    Load SensorDDSP model and export as TorchScript.
    
    Args:
        run_dir: Path to run directory with config.yaml
        ckpt_name: Checkpoint filename
        output_path: Output path for TorchScript model
        touch_threshold: Touch threshold for state machine
    
    Returns:
        Path to exported model
    """
    device = torch.device('cpu')
    
    print(f"Loading model from {run_dir}/{ckpt_name}...")
    model, run_config = load_sensor_ddsp_for_export(run_dir, ckpt_name, device)
    
    print(f"  Sample rate: {model.sampling_rate} Hz")
    print(f"  Block size: {model.block_size}")
    print(f"  Sounds: {model.n_sounds}")
    print(f"  f0_base: {model.f0_base.tolist()}")
    
    # Create export wrapper
    export_model = StreamingSensorDDSPExport(model, touch_threshold=touch_threshold)
    export_model.eval()
    
    # Test forward pass
    print("\nTesting forward pass...")
    with torch.no_grad():
        sensor = torch.tensor([0.5])
        sound_id = torch.tensor([0])
        note_hz = torch.tensor([0.0])
        reset = torch.tensor([False])
        
        output = export_model(sensor, sound_id, note_hz, reset)
        print(f"  Output shape: {output.shape}")
        print(f"  Output range: [{output.min().item():.4f}, {output.max().item():.4f}]")
        print(f"  Has NaN: {torch.isnan(output).any().item()}")
        print(f"  Has Inf: {torch.isinf(output).any().item()}")
    
    # Try to export
    print("\nExporting model...")
    try:
        scripted_model = torch.jit.script(export_model)
        torch.jit.save(scripted_model, output_path)
        print(f"  Export successful: {output_path}")
        
        # Verify
        print("\nVerifying export...")
        loaded_model = torch.jit.load(output_path)
        with torch.no_grad():
            output2 = loaded_model(sensor, sound_id, note_hz, reset)
            print(f"  Loaded model output shape: {output2.shape}")
            print(f"  Loaded model output range: [{output2.min().item():.4f}, {output2.max().item():.4f}]")
        
        return output_path
        
    except Exception as e:
        print(f"  Export failed: {e}")
        print("\n  Note: TorchScript export may fail due to dynamic control flow")
        print("  in the SensorDDSP model. For production use, consider:")
        print("  1. Using torch.compile instead of torch.jit.script")
        print("  2. Creating a simplified model without dynamic attributes")
        print("  3. Using ONNX export instead")
        
        # Save the model in a different format for reference
        print(f"\n  Saving model state dict to {output_path}.pth instead...")
        torch.save(export_model.state_dict(), output_path + ".pth")
        return output_path + ".pth"


def main():
    parser = argparse.ArgumentParser(description='Export SensorDDSP as TorchScript for nn.ar')
    parser.add_argument('--run', required=True, help='Run directory with config.yaml')
    parser.add_argument('--ckpt', default='state_final.pth', help='Checkpoint filename')
    parser.add_argument('--output', required=True, help='Output path for TorchScript model')
    parser.add_argument('--touch-threshold', type=float, default=0.98, 
                        help='Touch threshold (default: 0.98)')
    args = parser.parse_args()
    
    print(f"Exporting model from {args.run}/{args.ckpt}")
    print(f"Touch threshold: {args.touch_threshold}")
    print()
    
    output_path = load_and_export(
        run_dir=args.run,
        ckpt_name=args.ckpt,
        output_path=args.output,
        touch_threshold=args.touch_threshold
    )
    
    print(f"\nExport complete: {output_path}")


if __name__ == '__main__':
    main()
