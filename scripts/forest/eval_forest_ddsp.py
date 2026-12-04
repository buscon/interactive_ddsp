#!/usr/bin/env python3
"""
Forest DDSP Evaluation Script

Renders audio from the trained model and computes evaluation metrics:
- Spectral convergence (multiscale FFT loss)
- RMS error
- Peak signal-to-noise ratio (PSNR)

Usage:
    python3 eval_forest_ddsp.py --checkpoint /path/to/state_best.pth
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import yaml
from scipy.io import wavfile

# Add project root to path for engine imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from engine_ddsp.sensor_ddsp import SensorDDSP
from engine_ddsp.synth import multiscale_fft, safe_log


# ============================================================================
# Helper Functions
# ============================================================================

def safe_write_wav(path: str, sample_rate: int, audio: np.ndarray):
    """Write audio to WAV file with safe clipping."""
    # Ensure audio is float32 in range [-1, 1]
    audio = np.clip(audio, -1.0, 1.0).astype(np.float32)
    
    # Write WAV
    wavfile.write(path, sample_rate, audio)
    print(f"  Written: {path}")


def compute_spectral_convergence(
    pred: torch.Tensor,
    target: torch.Tensor,
    scales: List[int],
    overlap: float = 0.75
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Compute multiscale spectral loss (spectral convergence).
    
    Args:
        pred: Predicted audio (B, T)
        target: Target audio (B, T)
        scales: FFT sizes
        overlap: Overlap ratio
    
    Returns:
        loss: Average spectral convergence loss
        details: Dict with per-scale losses
    """
    details = {}
    
    # Ensure same length
    min_len = min(pred.shape[-1], target.shape[-1])
    pred = pred[..., :min_len]
    target = target[..., :min_len]
    
    # Compute multiscale STFT
    pred_stfts = multiscale_fft(pred, scales, overlap)
    target_stfts = multiscale_fft(target, scales, overlap)
    
    total_loss = 0.0
    for i, scale in enumerate(scales):
        pred_spec = pred_stfts[i]
        target_spec = target_stfts[i]
        
        # Crop to minimum frames
        min_frames = min(pred_spec.shape[-1], target_spec.shape[-1])
        pred_spec = pred_spec[..., :min_frames]
        target_spec = target_spec[..., :min_frames]
        
        # Spectral convergence: |||pred| - |target|||_F / (|||pred|||_F + |||target|||_F + eps)
        pred_norm = torch.norm(pred_spec, p='fro', dim=(-1, -2))
        target_norm = torch.norm(target_spec, p='fro', dim=(-1, -2))
        diff_norm = torch.norm(pred_spec - target_spec, p='fro', dim=(-1, -2))
        
        sc = diff_norm / (pred_norm + target_norm + 1e-8)
        total_loss += sc.mean()
        
        details[f'sc_{scale}'] = sc.mean().item()
    
    return total_loss / len(scales), details


def compute_rms_error(pred: torch.Tensor, target: torch.Tensor) -> Tuple[torch.Tensor, float]:
    """
    Compute RMS error between two audio signals.
    
    Args:
        pred: Predicted audio (B, T)
        target: Target audio (B, T)
    
    Returns:
        rms_error: RMS error per sample
        mean_rms_error: Mean RMS error across batch
    """
    min_len = min(pred.shape[-1], target.shape[-1])
    pred = pred[..., :min_len]
    target = target[..., :min_len]
    
    # Compute RMS for each sample
    pred_rms = pred.pow(2).mean(dim=-1).sqrt()
    target_rms = target.pow(2).mean(dim=-1).sqrt()
    
    # RMS error (difference in RMS amplitudes)
    rms_error = (pred_rms - target_rms).abs()
    return rms_error, rms_error.mean().item()


def compute_psnr(pred: torch.Tensor, target: torch.Tensor) -> Tuple[torch.Tensor, float]:
    """
    Compute Peak Signal-to-Noise Ratio (PSNR) in dB.
    
    Args:
        pred: Predicted audio (B, T)
        target: Target audio (B, T)
    
    Returns:
        psnr: PSNR in dB for each sample
        mean_psnr: Mean PSNR across batch
    """
    min_len = min(pred.shape[-1], target.shape[-1])
    pred = pred[..., :min_len]
    target = target[..., :min_len]
    
    # MSE per sample
    mse = (pred - target).pow(2).mean(dim=-1)
    
    # Max power (assuming signals are in [-1, 1])
    max_power = torch.tensor(1.0, device=pred.device)
    
    # PSNR = 10 * log10(max_power / MSE)
    psnr = 10 * torch.log10(max_power / (mse + 1e-12))
    return psnr, psnr.mean().item()


def load_checkpoint(checkpoint_path: str, config: dict) -> SensorDDSP:
    """
    Load model from checkpoint.
    
    Args:
        checkpoint_path: Path to state_best.pth
        config: Model configuration
    
    Returns:
        Trained model
    """
    print(f"Loading checkpoint: {checkpoint_path}")
    
    # Build model
    model = build_forest_model(config)
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['model'])
    
    # Move to device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    model.eval()
    
    print(f"  Loaded from step {checkpoint.get('step', 'unknown')}")
    print(f"  val_loss: {checkpoint.get('val_loss', 'N/A')}")
    
    return model, device


def build_forest_model(config: dict) -> SensorDDSP:
    """Build SensorDDSP model from config."""
    model_config = config.get('model', {}).copy()
    
    # Remove non-constructor keys
    sound_names = model_config.pop('sound_names', None)
    lfo_rate_base = model_config.pop('lfo_rate_base', None)
    lfo_depth_mul_base = model_config.pop('lfo_depth_mul_base', None)
    lfo_depth_add_base = model_config.pop('lfo_depth_add_base', None)
    
    # Get f0_base
    f0_base = model_config.pop('f0_base_hz_override', None)
    if f0_base is None:
        n_sounds = model_config.get('n_sounds', 6)
        f0_base = [110.0] * n_sounds
    
    # Get attack_lag_s
    attack_lag_s = model_config.pop('attack_lag_s', None)
    
    # Get onset_weighting
    onset_weighting = model_config.pop('onset_weighting', None)
    
    # Build model
    model = SensorDDSP(
        f0_base_hz=f0_base,
        **model_config,
        onset_weighting=onset_weighting,
        attack_lag_s=None,
    )
    
    # Resize LFO buffers to match n_sounds
    n_sounds = model.n_sounds
    if lfo_rate_base is not None and len(lfo_rate_base) != n_sounds:
        if len(lfo_rate_base) < n_sounds:
            lfo_rate_base = lfo_rate_base + [lfo_rate_base[-1]] * (n_sounds - len(lfo_rate_base))
        else:
            lfo_rate_base = lfo_rate_base[:n_sounds]
        model.register_buffer('lfo_rate_base', torch.tensor(lfo_rate_base, dtype=torch.float32))
    
    if lfo_depth_mul_base is not None and len(lfo_depth_mul_base) != n_sounds:
        if len(lfo_depth_mul_base) < n_sounds:
            lfo_depth_mul_base = lfo_depth_mul_base + [lfo_depth_mul_base[-1]] * (n_sounds - len(lfo_depth_mul_base))
        else:
            lfo_depth_mul_base = lfo_depth_mul_base[:n_sounds]
        model.register_buffer('lfo_depth_mul_base', torch.tensor(lfo_depth_mul_base, dtype=torch.float32))
    
    if lfo_depth_add_base is not None and len(lfo_depth_add_base) != n_sounds:
        if len(lfo_depth_add_base) < n_sounds:
            lfo_depth_add_base = lfo_depth_add_base + [lfo_depth_add_base[-1]] * (n_sounds - len(lfo_depth_add_base))
        else:
            lfo_depth_add_base = lfo_depth_add_base[:n_sounds]
        model.register_buffer('lfo_depth_add_base', torch.tensor(lfo_depth_add_base, dtype=torch.float32))
    
    # Resize attack_lag_s
    if attack_lag_s is not None:
        if len(attack_lag_s) != n_sounds:
            if len(attack_lag_s) < n_sounds:
                attack_lag_s = attack_lag_s + [attack_lag_s[-1]] * (n_sounds - len(attack_lag_s))
            else:
                attack_lag_s = attack_lag_s[:n_sounds]
        new_buffer = torch.tensor(attack_lag_s, dtype=torch.float32)
        model.register_buffer('attack_lag_s', new_buffer)
    
    return model


def load_test_segments(manifest_path: str, data_root: str, split: str) -> List[dict]:
    """
    Load test/val segments from manifest.
    
    Args:
        manifest_path: Path to forest_manifest_prepared.json
        data_root: Directory containing npz files
        split: 'test' or 'val'
    
    Returns:
        List of segment info dicts
    """
    with open(manifest_path, 'r') as f:
        manifest = json.load(f)
    
    segments = manifest.get('segments', [])
    
    # Filter by split
    result = [
        seg for seg in segments
        if seg.get('split') == split and not seg.get('filtered', False)
    ]
    
    print(f"  {split} set: {len(result)} segments")
    return result


def process_segment(
    model: SensorDDSP,
    segment: dict,
    data_root: str,
    device: str,
    config: dict
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Process a single segment: load, render, compute metrics.
    
    Args:
        model: Trained SensorDDSP
        segment: Segment info from manifest
        data_root: Directory containing npz files
        device: 'cuda' or 'cpu'
        config: Configuration dict
    
    Returns:
        original_audio: Original audio (float32, [-1, 1])
        rendered_audio: Rendered audio (float32, [-1, 1])
        metrics: Dict with loss values
    """
    # Load npz
    npz_path = Path(data_root) / segment['filename']
    data = np.load(npz_path, allow_pickle=True)
    
    # Extract audio (int16 -> float32, normalize)
    target_audio = data['audio'].astype(np.float32) / 32767.0
    
    # Extract sensor
    sensor = data['sensor'].astype(np.float32)
    
    # Extract touch_time
    touch_time_raw = data['touch_time']
    if touch_time_raw.ndim > 0:
        touch_time_raw = touch_time_raw[0]
    touch_time = float(touch_time_raw)
    
    # Get sound_id
    sound_name = segment['freesound_id']
    sound_names = config.get('model', {}).get('sound_names', [])
    sound_id = sound_names.index(sound_name) if sound_name in sound_names else 0
    
    # Convert sensor to 3-channel touch representation
    t_scaled = sensor * 30.0
    touch_ch0 = np.log1p(t_scaled)
    touch_ch1 = np.exp(-t_scaled / 0.5)
    touch_ch2 = np.clip(t_scaled, 0, 40)
    touch = np.stack([touch_ch0, touch_ch1, touch_ch2], axis=-1)
    
    # Create note array
    note = np.zeros_like(sensor)
    
    # Convert to tensors
    sample_rate = config.get('data', {}).get('sample_rate', 48000)
    block_size = config.get('model', {}).get('block_size', 480)
    
    # Prepare tensors
    audio_t = torch.from_numpy(target_audio).unsqueeze(0).to(device)  # (1, T)
    sensor_t = torch.from_numpy(sensor.reshape(-1, 1)).unsqueeze(0).to(device)  # (1, T, 1)
    touch_t = torch.from_numpy(touch).unsqueeze(0).to(device)  # (1, T, 3)
    sound_id_t = torch.tensor([sound_id], dtype=torch.long).to(device)  # (1,)
    note_t = torch.from_numpy(note.reshape(-1, 1)).unsqueeze(0).to(device)  # (1, T, 1)
    
    # Render
    with torch.no_grad():
        pred_t = model(
            sensor=sensor_t,
            touch=touch_t,
            sound_id=sound_id_t,
            note=note_t,
        ).squeeze(-1)  # (1, T * block_size)
    
    # Convert to numpy
    rendered_audio = pred_t.squeeze(0).cpu().numpy()
    
    # Ensure same length for metrics
    min_len = min(len(target_audio), len(rendered_audio))
    target_audio = target_audio[:min_len]
    rendered_audio = rendered_audio[:min_len]
    
    # Compute metrics
    scales = config.get('loss', {}).get('scales', [4096, 2048, 1024, 512, 256, 128])
    overlap = config.get('loss', {}).get('overlap', 0.75)
    
    pred_t = torch.from_numpy(rendered_audio[:min_len]).unsqueeze(0).to(device)
    target_t = torch.from_numpy(target_audio[:min_len]).unsqueeze(0).to(device)
    
    sc_loss, sc_details = compute_spectral_convergence(pred_t, target_t, scales, overlap)
    rms_err, mean_rms = compute_rms_error(pred_t, target_t)
    psnr, mean_psnr = compute_psnr(pred_t, target_t)
    
    metrics = {
        'filename': segment['filename'],
        'freesound_id': sound_name,
        'spectral_loss': sc_loss.item(),
        'rms_error': mean_rms,
        'psnr_db': mean_psnr,
        'peak_dbfs': segment.get('peak_dbfs', 0),
        'touch_time_s': segment.get('touch_time_s', 0),
        'duration_s': segment.get('duration_s', 10.0),
    }
    
    return target_audio, rendered_audio, metrics


def main():
    parser = argparse.ArgumentParser(description='Forest DDSP Evaluation')
    parser.add_argument('--checkpoint', required=True, help='Path to state_best.pth')
    parser.add_argument('--config', default=None, help='Path to config YAML')
    parser.add_argument('--output-dir', default=None, help='Output directory for renders and results')
    
    args = parser.parse_args()
    
    # Configuration paths
    # Try task4c first, fall back to task4a
    worktree4c = Path(__file__).parent.parent.parent
    worktree4a = worktree4c.parent / 'forest-task4a'
    
    config_path = args.config
    if config_path is None:
        # Try task4c first
        if (worktree4c / 'configs' / 'forest_ddsp_v1.yaml').exists():
            config_path = str(worktree4c / 'configs' / 'forest_ddsp_v1.yaml')
        else:
            # Fall back to task4a
            config_path = str(worktree4a / 'configs' / 'forest_ddsp_v1.yaml')
    
    # Load config
    print("="*60)
    print("Forest DDSP Evaluation")
    print("="*60)
    print(f"\nConfig: {config_path}")
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Output directories
    output_root = Path(args.output_dir) if args.output_dir else Path(config.get('output', {}).get('root', '/tmp/opencode/forest-ddsp-training/'))
    run_name = 'forest_pilot_v1'
    run_dir = output_root / run_name
    
    renders_dir = run_dir / 'renders'
    renders_dir.mkdir(parents=True, exist_ok=True)
    
    # Check checkpoint
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        print(f"Error: Checkpoint not found: {checkpoint_path}")
        sys.exit(1)
    
    # Check data
    data_root = Path(config.get('data', {}).get('root', '/tmp/opencode/forest-ddsp-data/prepared/'))
    manifest_path = Path(config.get('data', {}).get('manifest', '/tmp/opencode/forest-ddsp-data/forest_manifest_prepared.json'))
    
    if not data_root.exists():
        print(f"Error: Data root not found: {data_root}")
        sys.exit(1)
    
    if not manifest_path.exists():
        print(f"Error: Manifest not found: {manifest_path}")
        sys.exit(1)
    
    print(f"Data root: {data_root}")
    print(f"Manifest: {manifest_path}")
    print(f"Output: {run_dir}")
    print(f"Renders: {renders_dir}")
    
    # Load model
    print("\nLoading model...")
    model, device = load_checkpoint(str(checkpoint_path), config)
    
    # Load segments
    print("\nLoading segments...")
    test_segments = load_test_segments(str(manifest_path), str(data_root), 'test')
    val_segments = load_test_segments(str(manifest_path), str(data_root), 'val')
    
    # Processing config
    sample_rate = config.get('data', {}).get('sample_rate', 48000)
    scales = config.get('loss', {}).get('scales', [4096, 2048, 1024, 512, 256, 128])
    overlap = config.get('loss', {}).get('overlap', 0.75)
    
    # Process test set
    print("\nProcessing test set...")
    test_metrics = []
    for i, segment in enumerate(test_segments):
        print(f"\n  [{i+1}/{len(test_segments)}] {segment['filename']}")
        
        target, rendered, metrics = process_segment(model, segment, str(data_root), str(device), config)
        test_metrics.append(metrics)
        
        # Save renders (original and rendered)
        base_name = Path(segment['filename']).stem
        safe_write_wav(str(renders_dir / f"{base_name}_original.wav"), sample_rate, target)
        safe_write_wav(str(renders_dir / f"{base_name}_rendered.wav"), sample_rate, rendered)
    
    # Process val set
    print("\nProcessing validation set...")
    val_metrics = []
    for i, segment in enumerate(val_segments):
        print(f"\n  [{i+1}/{len(val_segments)}] {segment['filename']}")
        
        target, rendered, metrics = process_segment(model, segment, str(data_root), str(device), config)
        val_metrics.append(metrics)
        
        # Save renders (original and rendered)
        base_name = Path(segment['filename']).stem
        safe_write_wav(str(renders_dir / f"{base_name}_original.wav"), sample_rate, target)
        safe_write_wav(str(renders_dir / f"{base_name}_rendered.wav"), sample_rate, rendered)
    
    # Compute mean metrics
    def mean_metric(metrics_list: List[dict], key: str) -> float:
        if not metrics_list:
            return 0.0
        return np.mean([m[key] for m in metrics_list])
    
    test_spectral_loss = mean_metric(test_metrics, 'spectral_loss')
    test_rms_error = mean_metric(test_metrics, 'rms_error')
    test_psnr = mean_metric(test_metrics, 'psnr_db')
    
    val_spectral_loss = mean_metric(val_metrics, 'spectral_loss')
    val_rms_error = mean_metric(val_metrics, 'rms_error')
    val_psnr = mean_metric(val_metrics, 'psnr_db')
    
    # Summary stats
    print("\n" + "="*60)
    print("Results Summary")
    print("="*60)
    
    print(f"\nTest set ({len(test_metrics)} segments):")
    print(f"  Spectral loss: {test_spectral_loss:.6f}")
    print(f"  RMS error: {test_rms_error:.6f}")
    print(f"  PSNR: {test_psnr:.2f} dB")
    
    print(f"\nValidation set ({len(val_metrics)} segments):")
    print(f"  Spectral loss: {val_spectral_loss:.6f}")
    print(f"  RMS error: {val_rms_error:.6f}")
    print(f"  PSNR: {val_psnr:.2f} dB")
    
    # Save eval results
    eval_results = {
        'checkpoint': str(checkpoint_path),
        'test': {
            'n_segments': len(test_metrics),
            'mean_spectral_loss': test_spectral_loss,
            'mean_rms_error': test_rms_error,
            'mean_psnr_db': test_psnr,
            'per_segment': test_metrics,
        },
        'validation': {
            'n_segments': len(val_metrics),
            'mean_spectral_loss': val_spectral_loss,
            'mean_rms_error': val_rms_error,
            'mean_psnr_db': val_psnr,
            'per_segment': val_metrics,
        },
    }
    
    results_path = run_dir / 'eval_results.json'
    with open(results_path, 'w') as f:
        json.dump(eval_results, f, indent=2)
    print(f"\nResults saved to: {results_path}")
    
    # Write summary
    checkpoint_info = torch.load(str(checkpoint_path), map_location='cpu', weights_only=False)
    summary_path = run_dir / 'EVAL_SUMMARY.txt'
    
    summary = f"""Forest DDSP Pilot Evaluation Summary
=====================================
Checkpoint: state_best.pth (step {checkpoint_info.get('step', 'unknown')}, val_loss={checkpoint_info.get('val_loss', 'N/A'):.6f})
Test segments: {len(test_metrics)}
Val segments: {len(val_metrics)}

Metrics (test set):
  Mean spectral loss: {test_spectral_loss:.3f}
  Mean RMS error: {test_rms_error:.6f}
  Mean PSNR: {test_psnr:.1f} dB

Metrics (val set):
  Mean spectral loss: {val_spectral_loss:.3f}
  Mean RMS error: {val_rms_error:.6f}
  Mean PSNR: {val_psnr:.1f} dB

Rendered files: {renders_dir}
  - test_*.wav ({len(test_metrics)} original + {len(test_metrics)} rendered = {2*len(test_metrics)} files)
  - val_*.wav ({len(val_metrics)} original + {len(val_metrics)} rendered = {2*len(val_metrics)} files)
  - Original audio also saved for A/B comparison
"""
    
    with open(summary_path, 'w') as f:
        f.write(summary)
    print(f"\nSummary saved to: {summary_path}")
    
    print("\n" + "="*60)
    print("Evaluation complete!")
    print("="*60)
    
    # Return exit code based on quality
    if test_psnr < 10:
        print("Warning: Low PSNR - check rendered audio quality")
        sys.exit(1)
    else:
        print("PSNR looks reasonable")
        sys.exit(0)


if __name__ == '__main__':
    main()
