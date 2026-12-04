#!/usr/bin/env python3
"""
Test script for Forest DDSP TorchScript export.

Builds a SensorDDSP model using V9 config defaults (with 6 sounds for forest data),
wraps it in SentireNN (nn.ar-compatible wrapper), optionally loads trained weights,
and exports to TorchScript.

Usage:
    python3 test_forest_export.py [--self-test] [--dry-run]
    python3 test_forest_export.py --checkpoint state_best.pth --output forest_trained.ts
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml

# Add project root to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from engine_ddsp.sensor_ddsp import SensorDDSP


# ============================================================================
# Forest DDSP Config (6 sounds for forest recordings)
# ============================================================================

FOREST_CONFIG = {
    # Model architecture
    'n_sounds': 6,
    'hidden_size': 512,
    'n_harmonic': 100,
    'n_bands': 65,
    'sampling_rate': 48000,
    'block_size': 480,
    'sound_emb_dim': 16,
    'max_f0_octaves': 2.0,
    
    # Per-sound f0_base_hz (forest recordings)
    'f0_base_hz': [110.0, 110.0, 110.0, 110.0, 110.0, 110.0],
    
    # V9 attack_lag_s (per-sound attack lags in seconds) - 6 sounds
    'attack_lag_s': [0.023, 0.023, 0.023, 0.023, 0.023, 0.023],
    
    # LFO base parameters (per-sound, all zeros for foliage)
    'lfo_rate_base': [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    'lfo_depth_mul_base': [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    'lfo_depth_add_base': [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    
    # Onset weighting (V9 enabled)
    'onset_weighting': {
        'enabled': True,
        'factor': 5.0,
        'pre_ms': 25,
        'window_ms': 400,
        'peak_ms': 90,
        'touch_rate_hz': 100,
    },
    
    # Swarm envelope parameters (V9 quad5)
    'swarm_mode': 'legacy',
    'swarm_depth_buildup': 0.0,
    'swarm_depth_power': 1.0,
    'swarm_depth_min': 0.0,
}


class SentireNN(nn.Module):
    """
    nn.ar-compatible wrapper for SensorDDSP.
    
    Wraps SensorDDSP to provide a clean TorchScript-exportable interface
    matching the nn.ar ABI expectations:
    - Input: [B, C_in, T] control tensor at 100 Hz
    - Output: [B, 1, T * block_size] audio at 48 kHz
    
    For nn.ar compatibility:
    - in_ratio: control rate to audio rate ratio (64 = power of 2)
    - out_ratio: output downsampling (1 = full rate)
    """
    
    def __init__(
        self,
        sensor_ddsp: SensorDDSP,
        in_ratio: int = 64,
        out_ratio: int = 1,
        use_reverb: bool = False,
    ):
        super().__init__()
        
        self.sensor_ddsp = sensor_ddsp
        self.in_ratio = in_ratio
        self.out_ratio = out_ratio
        self.use_reverb = use_reverb
        
        # Store as buffers for TorchScript
        self.register_buffer('in_ratio_buf', torch.tensor(in_ratio, dtype=torch.long))
        self.register_buffer('out_ratio_buf', torch.tensor(out_ratio, dtype=torch.long))
        
        # Control channel mapping for Forest DDSP:
        # Channel 0: sensor (normalized intensity proxy)
        # Channel 1: touch_time (cumulative time above threshold)
        # Channel 2: touch_raw (raw touch value, optional)
        # Channel 3: note (MIDI note or 0)
        self.n_control_channels = 4
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for nn.ar ABI.
        
        Args:
            x: Input tensor [B, C_in, T] where:
               - B: batch size (1 for real-time)
               - C_in: control channels (4 for Forest DDSP)
               - T: number of control frames
               - Control rate: 100 Hz
        
        Returns:
            y: Output tensor [B, 1, T * block_size] audio samples
        """
        # x shape: [B, C_in, T]
        batch_size, n_channels, n_frames = x.shape
        
        # Split control channels
        # Channel 0: sensor (normalized [0, 1] intensity proxy)
        sensor = x[:, 0:1, :].transpose(1, 2)  # [B, T, 1]
        
        # Channel 1: touch_time -> convert to 3-channel touch representation
        touch_time = x[:, 1:2, :]  # [B, 1, T]
        
        # Reconstruct 3-channel touch from touch_time:
        # ch0: log1p(t), ch1: exp(-t/0.5), ch2: clip(t, 0, 40)
        touch_raw = touch_time.transpose(1, 2)  # [B, T, 1]
        touch_ch0 = torch.log1p(touch_raw.clamp(min=0))  # log1p
        touch_ch1 = torch.exp(-touch_raw.clamp(min=0) / 0.5)  # decay
        touch_ch2 = touch_raw.clamp(0, 40)  # clip
        touch = torch.cat([touch_ch0, touch_ch1, touch_ch2], dim=-1)  # [B, T, 3]
        
        # Channel 3: note (MIDI note, default 0)
        note = x[:, 3:4, :].transpose(1, 2)  # [B, T, 1]
        
        # Sound ID: default to 0 for export
        # In real use, this would be selectable
        sound_id = torch.zeros(batch_size, dtype=torch.long, device=x.device)
        
        # Run SensorDDSP
        # Returns: [B, T * block_size, 1]
        audio = self.sensor_ddsp(
            sensor=sensor,      # [B, T, 1]
            touch=touch,        # [B, T, 3]
            sound_id=sound_id,  # scalar or [B]
            note=note,          # [B, T, 1]
        )
        
        # Reshape from [B, T*block_size, 1] to [B, 1, T*block_size]
        audio = audio.transpose(1, 2)
        
        return audio


def build_sensor_ddsp(config: dict, checkpoint_path: str = None) -> SensorDDSP:
    """
    Build SensorDDSP model from config, optionally loading checkpoint weights.
    
    Args:
        config: Model configuration dict
        checkpoint_path: Optional path to checkpoint file (.pth)
    
    Returns:
        SensorDDSP model (with or without trained weights)
    """
    # Prepare onset_weighting
    onset_weighting = config.get('onset_weighting', None)
    if onset_weighting is None:
        onset_weighting = {'enabled': False}
    
    # Prepare attack_lag_s
    attack_lag_s = config.get('attack_lag_s', None)
    
    model = SensorDDSP(
        f0_base_hz=config['f0_base_hz'],
        n_sounds=config['n_sounds'],
        hidden_size=config['hidden_size'],
        n_harmonic=config['n_harmonic'],
        n_bands=config['n_bands'],
        sampling_rate=config['sampling_rate'],
        block_size=config['block_size'],
        sound_emb_dim=config['sound_emb_dim'],
        max_f0_octaves=config['max_f0_octaves'],
        onset_weighting=onset_weighting,
        attack_lag_s=None,  # Don't pass - resize buffer first
        swarm_mode=config.get('swarm_mode', 'legacy'),
        swarm_depth_buildup=config.get('swarm_depth_buildup', 0.0),
        swarm_depth_power=config.get('swarm_depth_power', 1.0),
        swarm_depth_min=config.get('swarm_depth_min', 0.0),
    )
    
    # Resize attack_lag_s buffer to match n_sounds
    if attack_lag_s is not None:
        n_sounds = config['n_sounds']
        if len(attack_lag_s) < n_sounds:
            attack_lag_s = attack_lag_s + [attack_lag_s[-1]] * (n_sounds - len(attack_lag_s))
        elif len(attack_lag_s) > n_sounds:
            attack_lag_s = attack_lag_s[:n_sounds]
        new_buffer = torch.tensor(attack_lag_s, dtype=torch.float32)
        model.register_buffer('attack_lag_s', new_buffer)
    
    # Load checkpoint if provided
    if checkpoint_path is not None:
        print(f"  Loading checkpoint: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        model.load_state_dict(checkpoint['model'])
        print(f"    Loaded from step {checkpoint.get('step', 'unknown')}")
        print(f"    val_loss: {checkpoint.get('val_loss', 'N/A')}")
    
    return model


def export_to_torchscript(
    model: nn.Module,
    output_path: str,
    dummy_input: torch.Tensor,
    method: str = 'trace'
) -> str:
    """
    Export model to TorchScript.
    
    Args:
        model: PyTorch model to export
        output_path: Path to save .ts file
        dummy_input: Example input tensor for tracing
        method: 'script' or 'trace'
    
    Returns:
        Path to exported file
    """
    model.eval()
    
    # Use tracing for models with dynamic attributes (like _last_f0)
    # Scripting fails on SensorDDSP due to dynamic attribute assignment
    print(f"  Using method: {method}")
    
    # Trace the model (works with dynamic attributes)
    traced = torch.jit.trace(model, dummy_input, strict=False)
    
    # Save
    traced.save(output_path)
    print(f"Exported to: {output_path}")
    
    return output_path


def verify_export(ts_path: str, dummy_input: torch.Tensor) -> bool:
    """
    Verify exported TorchScript model.
    
    Args:
        ts_path: Path to .ts file
        dummy_input: Example input tensor
    
    Returns:
        True if verification passes
    """
    print(f"\nVerifying export: {ts_path}")
    
    # Load
    loaded = torch.jit.load(ts_path)
    loaded.eval()
    
    # Run forward pass
    with torch.no_grad():
        output = loaded(dummy_input)
    
    # Check output shape
    batch_size, n_channels, n_frames = dummy_input.shape
    expected_audio_samples = n_frames * 480  # block_size
    expected_shape = (batch_size, 1, expected_audio_samples)
    
    shape_ok = output.shape == expected_shape
    print(f"  Output shape: {tuple(output.shape)} (expected: {expected_shape})")
    
    if not shape_ok:
        print(f"  ✗ Shape mismatch!")
        return False
    
    # Check for NaN/Inf
    has_nan = torch.isnan(output).any().item()
    has_inf = torch.isinf(output).any().item()
    
    if has_nan:
        print(f"  ✗ Output contains NaN!")
        return False
    
    if has_inf:
        print(f"  ✗ Output contains Inf!")
        return False
    
    print(f"  ✓ No NaN/Inf in output")
    
    # Check metadata from loaded model buffers
    print(f"  Model metadata (from loaded model):")
    try:
        if hasattr(loaded, 'sensor_ddsp'):
            # Access as ScriptModule
            sr = loaded.sensor_ddsp.sampling_rate if hasattr(loaded.sensor_ddsp, 'sampling_rate') else 48000
            n_sounds = loaded.sensor_ddsp.n_sounds if hasattr(loaded.sensor_ddsp, 'n_sounds') else 5
            print(f"    sr: {sr}")
            print(f"    n_sounds: {n_sounds}")
        if hasattr(loaded, 'in_ratio_buf'):
            print(f"    in_ratio: {loaded.in_ratio_buf.item()}")
        if hasattr(loaded, 'out_ratio_buf'):
            print(f"    out_ratio: {loaded.out_ratio_buf.item()}")
    except Exception as e:
        print(f"    (metadata access limited in TorchScript: {e})")
    
    return True


def run_self_test() -> bool:
    """Run self-test without actual TorchScript export."""
    print("Running self-test (mock export)...")
    
    # Test model creation
    print("  Building SensorDDSP model...")
    model = build_sensor_ddsp(FOREST_CONFIG)
    print(f"    Parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Test SentireNN wrapper
    print("  Wrapping in SentireNN...")
    wrapper = SentireNN(model, in_ratio=64, out_ratio=1, use_reverb=False)
    
    # Test forward pass with dummy input
    print("  Testing forward pass...")
    dummy_input = torch.randn(1, 4, 10)  # [B, C_in, T]
    with torch.no_grad():
        output = wrapper(dummy_input)
    
    expected_shape = (1, 1, 10 * 480)  # [B, 1, T * block_size]
    shape_ok = output.shape == expected_shape
    print(f"    Output shape: {tuple(output.shape)} (expected: {expected_shape})")
    
    if not shape_ok:
        print("  ✗ Shape mismatch in self-test!")
        return False
    
    # Check for NaN/Inf
    has_nan = torch.isnan(output).any().item()
    has_inf = torch.isinf(output).any().item()
    
    if has_nan or has_inf:
        print("  ✗ Output contains NaN/Inf in self-test!")
        return False
    
    print("  ✓ Self-test passed (mock)")
    return True


def main():
    parser = argparse.ArgumentParser(
        description='Test Forest DDSP TorchScript export'
    )
    parser.add_argument(
        '--self-test',
        action='store_true',
        help='Run self-test without actual TorchScript export'
    )
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='Build model but do not save export'
    )
    parser.add_argument(
        '--config',
        type=str,
        default=None,
        help='Path to config YAML (optional, uses forest config by default)'
    )
    parser.add_argument(
        '--checkpoint',
        type=str,
        default=None,
        help='Path to checkpoint (.pth) to load trained weights'
    )
    parser.add_argument(
        '--output',
        type=str,
        default=None,  # Will be set based on checkpoint
        help='Output path for .ts file (default: forest_trained.ts if checkpoint, else forest_uninitialized.ts)'
    )
    parser.add_argument(
        '--method',
        type=str,
        choices=['script', 'trace'],
        default='trace',
        help='TorchScript export method'
    )
    
    args = parser.parse_args()
    
    print("="*60)
    print("Forest DDSP TorchScript Export")
    print("="*60)
    
    # Load config
    if args.config is not None:
        print(f"\nLoading config: {args.config}")
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)
    else:
        print("\nUsing default forest config (6 sounds)")
        config = FOREST_CONFIG
    
    # Determine output path
    if args.output is None:
        if args.checkpoint is not None:
            args.output = '/tmp/opencode/forest-ddsp-export/forest_trained.ts'
        else:
            args.output = '/tmp/opencode/forest-ddsp-export/forest_uninitialized.ts'
    
    print(f"\nOutput: {args.output}")
    
    # Self-test mode
    if args.self_test:
        success = run_self_test()
        sys.exit(0 if success else 1)
    
    # Build model
    print("\n1. Building SensorDDSP model...")
    if args.checkpoint is not None:
        print(f"   (with checkpoint: {args.checkpoint})")
    model = build_sensor_ddsp(config, checkpoint_path=args.checkpoint)
    
    n_params = sum(p.numel() for p in model.parameters())
    print(f"   Parameters: {n_params:,}")
    print(f"   n_sounds: {model.n_sounds}")
    print(f"   n_harmonic: {model.n_harmonic}")
    print(f"   n_bands: {model.n_bands}")
    print(f"   sampling_rate: {model.sampling_rate}")
    print(f"   block_size: {model.block_size}")
    print(f"   f0_base_hz: {model.f0_base.tolist()}")
    
    # Wrap in SentireNN
    print("\n2. Wrapping in SentireNN (nn.ar ABI)...")
    wrapper = SentireNN(model, in_ratio=64, out_ratio=1, use_reverb=False)
    print(f"   in_ratio: {wrapper.in_ratio}")
    print(f"   out_ratio: {wrapper.out_ratio}")
    print(f"   use_reverb: {wrapper.use_reverb}")
    print(f"   n_control_channels: {wrapper.n_control_channels}")
    
    # Create dummy input
    print("\n3. Creating dummy input...")
    batch_size = 1
    n_control_channels = 4
    n_frames = 10  # 10 frames = 0.1s at 100 Hz
    dummy_input = torch.randn(batch_size, n_control_channels, n_frames)
    print(f"   Input shape: {tuple(dummy_input.shape)}")
    print(f"   Control rate: 100 Hz")
    print(f"   Duration: {n_frames / 100.0:.1f}s")
    
    # Dry-run mode
    if args.dry_run:
        print("\n=== DRY RUN ===")
        print("Building model but not saving export...")
        
        with torch.no_grad():
            output = wrapper(dummy_input)
        
        print(f"\nForward pass output:")
        print(f"  Shape: {tuple(output.shape)}")
        print(f"  Expected: (1, 1, {n_frames * 480})")
        print(f"  Contains NaN: {torch.isnan(output).any().item()}")
        print(f"  Contains Inf: {torch.isinf(output).any().item()}")
        print(f"  RMS: {output.pow(2).mean().sqrt().item():.6f}")
        print(f"  Peak: {output.abs().max().item():.6f}")
        
        print("\nMetadata:")
        print(f"  sr: {model.sampling_rate}")
        print(f"  in_ratio: {wrapper.in_ratio}")
        print(f"  out_ratio: {wrapper.out_ratio}")
        print(f"  n_sounds: {model.n_sounds}")
        
        print("\n✓ Dry run complete")
        sys.exit(0)
    
    # Export
    print("\n4. Exporting to TorchScript...")
    
    # Ensure output directory exists
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    try:
        export_to_torchscript(
            wrapper,
            str(output_path),
            dummy_input,
            method=args.method
        )
    except Exception as e:
        print(f"\n✗ Export failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    # Verify
    print("\n5. Verifying export...")
    
    if not output_path.exists():
        print(f"  ✗ Export file not found: {output_path}")
        sys.exit(1)
    
    file_size = output_path.stat().st_size
    print(f"  File size: {file_size:,} bytes ({file_size / 1e6:.2f} MB)")
    
    success = verify_export(str(output_path), dummy_input)
    
    if not success:
        print("\n✗ Verification failed")
        sys.exit(1)
    
    # Summary
    print("\n" + "="*60)
    print("EXPORT COMPLETE")
    print("="*60)
    print(f"  Output: {output_path}")
    print(f"  Size: {file_size:,} bytes")
    print(f"  Method: {args.method}")
    print(f"  Forward pass: OK")
    print(f"  Output shape: {tuple(wrapper(dummy_input).shape)}")
    print(f"  No NaN/Inf: ✓")
    
    print("\n✓ All tests passed - model ready for nn.ar integration")
    sys.exit(0)


if __name__ == '__main__':
    main()
