#!/usr/bin/env python3
"""
Forest DDSP Training Script

Trains SensorDDSP on forest recordings with intensity proxy conditioning.
Adapted from train_sensor_ddsp_v5.py for npz-based forest data.

Usage:
    python3 train_forest_ddsp.py --config configs/forest_ddsp_v1.yaml --name forest_pilot_v1
    python3 train_forest_ddsp.py --config configs/forest_ddsp_v1.yaml --name forest_pilot_v1 --self-test
    python3 train_forest_ddsp.py --config configs/forest_ddsp_v1.yaml --name forest_pilot_v1 --steps 10
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter

# Add project root to path for engine imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from engine_ddsp.sensor_ddsp import SensorDDSP
from engine_ddsp.synth import multiscale_fft, safe_log


def sound_id_mapping(manifest: dict) -> dict[str, int]:
    """Train recordings get sorted IDs; unseen recordings deliberately use ID 0."""
    train_recordings = sorted({
        seg['freesound_id'] for seg in manifest.get('segments', [])
        if seg.get('split') == 'train' and not seg.get('filtered', False)
    })
    return {name: idx for idx, name in enumerate(train_recordings)}


def create_new_run_dir(output_root: Path, run_name: str) -> Path:
    """Create a fresh run directory; never reuse or overwrite training artifacts."""
    run_dir = (output_root / run_name).resolve()
    protected_dirs = {
        Path('/tmp/opencode/forest-ddsp-training/forest_pilot_v1').resolve(),
        (output_root / 'forest_pilot_v1').resolve(),
    }
    if any(protected == run_dir or protected in run_dir.parents for protected in protected_dirs):
        raise FileExistsError("Refusing to write into forest_pilot_v1")
    output_root.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=False, exist_ok=False)
    return run_dir


def screen_training_segments(
    manifest: dict,
    root: str,
    train_splits: list[str],
    max_crest_db: Optional[float],
) -> tuple[set[str], list[dict]]:
    """Screen only active manifest segments belonging to configured train splits."""
    excluded, records = set(), []
    if max_crest_db is None:
        return excluded, records
    for seg in manifest.get('segments', []):
        if seg.get('filtered', False) or seg.get('split') not in train_splits:
            continue
        audio = np.load(Path(root) / seg['filename'], allow_pickle=True)['audio'].astype(np.float64) / 32767.0
        peak = float(np.abs(audio).max(initial=0.0))
        rms = float(np.sqrt(np.mean(np.square(audio)))) if audio.size else 0.0
        crest_db = float(20 * np.log10(peak / rms)) if peak > 0 and rms > 0 else float('-inf')
        if crest_db > max_crest_db:
            excluded.add(seg['filename'])
            records.append({
                'filename': seg['filename'],
                'freesound_id': seg['freesound_id'],
                'split': seg['split'],
                'rms_dbfs': float(20 * np.log10(max(rms, 1e-12))),
                'peak_dbfs': float(20 * np.log10(max(peak, 1e-12))),
                'crest_db': crest_db,
                'threshold_db': float(max_crest_db),
                'reason': f'crest_db > {max_crest_db:g} dB',
            })
    return excluded, records


def compute_recording_gains(
    manifest_path: str,
    root: str,
    normalize: dict,
    excluded_filenames: Optional[set[str]] = None,
) -> dict:
    """Compute one scalar RMS gain per recording, using only its own segments."""
    if not normalize.get('enabled', False):
        return {}
    excluded_filenames = excluded_filenames or set()
    with open(manifest_path) as f:
        manifest = json.load(f)
    grouped = {}
    for seg in manifest.get('segments', []):
        grouped.setdefault(seg['freesound_id'], []).append(seg)
    target_rms = 10 ** (float(normalize.get('target_dbfs', -23.0)) / 20)
    max_gain = 10 ** (float(normalize.get('max_gain_db', 35.5)) / 20)
    max_peak_dbfs = normalize.get('max_peak_dbfs')
    peak_ceiling = 10 ** (float(max_peak_dbfs) / 20) if max_peak_dbfs is not None else None
    train_recordings = set(sound_id_mapping(manifest))
    gains = {}
    for rec, segments in grouped.items():
        squares, count, peak = 0.0, 0, 0.0
        retained = []
        for seg in segments:
            if seg.get('filtered', False) or seg['filename'] in excluded_filenames:
                continue
            retained.append(seg)
            audio = np.load(Path(root) / seg['filename'], allow_pickle=True)['audio'].astype(np.float64) / 32767.0
            squares += float(np.square(audio).sum())
            count += audio.size
            peak = max(peak, float(np.abs(audio).max(initial=0)))
        if not retained:
            if rec in train_recordings or any(not s.get('filtered', False) for s in segments):
                raise ValueError(f"Recording {rec} has no retained segments after screening")
            continue
        rms = np.sqrt(squares / count) if count else 0.0
        if rms <= 0:
            raise ValueError(f"Recording {rec} has zero RMS across retained segments")
        gain = min(target_rms / max(rms, 1e-12), max_gain)
        if peak_ceiling is not None:
            gain = min(gain, peak_ceiling / max(peak, 1e-12))
        after_peak = peak * gain
        total_segments = len(segments)
        gains[rec] = {
            'split': retained[0]['split'],
            'rms_dbfs_before': float(20 * np.log10(max(rms, 1e-12))),
            'gain_db': float(20 * np.log10(gain)),
            'peak_dbfs_after': float(20 * np.log10(max(after_peak, 1e-12))),
            'clipped': bool(after_peak > 1.0),
            'gain': float(gain),
            'n_segments_retained': len(retained),
            'n_segments_excluded': total_segments - len(retained),
        }
        if peak_ceiling is not None and after_peak > peak_ceiling * (1 + 1e-9):
            raise RuntimeError(f"Peak cap failed for recording {rec}: {gains[rec]['peak_dbfs_after']:.3f} dBFS")
    return gains


# ============================================================================
# Forest Dataset
# ============================================================================

class ForestDataset(Dataset):
    """
    Dataset for forest DDSP npz files.
    
    Loads prepared segments from npz files with:
    - audio: int16, 48kHz mono
    - sensor: float32, 100 Hz intensity proxy
    - touch_time: float32, cumulative time above threshold
    - metadata: dict with recording info
    """
    
    def __init__(
        self,
        manifest_path: str,
        splits: list[str],
        root: str,
        chunk_s: float = 10.0,
        sample_rate: int = 48000,
        sensor_rate_hz: int = 100,
        train: bool = True,
        seed: int = 0,
        gains: Optional[dict] = None,
        id_mapping: Optional[dict] = None,
        excluded_filenames: Optional[set[str]] = None,
    ):
        """
        Args:
            manifest_path: Path to forest_manifest_prepared.json
            splits: List of splits to include (e.g., ["train"])
            root: Directory containing npz files
            chunk_s: Segment duration in seconds
            sample_rate: Audio sample rate
            sensor_rate_hz: Sensor frame rate
            train: If True, shuffle segments
            seed: Random seed for shuffling
        """
        self.root = Path(root)
        self.chunk_s = chunk_s
        self.sample_rate = sample_rate
        self.sensor_rate_hz = sensor_rate_hz
        
        # Load manifest
        with open(manifest_path, 'r') as f:
            manifest = json.load(f)
        
        segments = manifest.get('segments', [])
        
        # Filter by splits
        self.segments = [
            seg for seg in segments
            if seg.get('split') in splits and not seg.get('filtered', False)
            and seg.get('filename') not in (excluded_filenames or set())
        ]
        
        # Build sound name to ID mapping
        # Use unique freesound_ids from segments
        sound_names = sorted(set(seg['freesound_id'] for seg in self.segments))
        self.sound_name_to_id = id_mapping or {name: idx for idx, name in enumerate(sound_names)}
        self.sound_id_to_name = {idx: name for name, idx in self.sound_name_to_id.items()}
        self.n_sounds = max(1, len(self.sound_name_to_id))
        self.gains = gains or {}
        
        print(f"ForestDataset: {len(self.segments)} segments, {self.n_sounds} sounds")
        print(f"  Sound names: {sound_names}")
        print(f"  Sound mapping: {self.sound_name_to_id}")
        
        # Shuffle for training
        if train:
            rng = np.random.RandomState(seed)
            indices = rng.permutation(len(self.segments))
            self.segments = [self.segments[i] for i in indices]
    
    def __len__(self) -> int:
        return len(self.segments)
    
    def __getitem__(self, idx: int) -> dict[str, Any]:
        seg = self.segments[idx]
        
        # Load npz file
        npz_path = self.root / seg['filename']
        data = np.load(npz_path, allow_pickle=True)
        
        # Extract audio (convert int16 to float32, normalize to [-1, 1])
        audio = data['audio'].astype(np.float32) / 32767.0
        audio *= self.gains.get(seg['freesound_id'], {}).get('gain', 1.0)
        
        # Extract sensor (intensity proxy)
        sensor = data['sensor'].astype(np.float32)
        
        # Extract touch_time (scalar or 1-element array)
        touch_time_raw = data['touch_time']
        if touch_time_raw.ndim > 0:
            touch_time_raw = touch_time_raw[0]
        touch_time = float(touch_time_raw)
        
        # Extract metadata
        metadata = data['metadata'].item()
        
        # Get sound_id
        sound_name = seg['freesound_id']
        sound_id = self.sound_name_to_id.get(sound_name, 0)
        
        # Convert sensor to 3-channel touch representation for SensorDDSP
        # Channel 0: log1p(t * 30) - scaled touch time
        # Channel 1: exp(-t / 0.5) - decay
        # Channel 2: clip(t, 0, 40) - clipped
        # For forest data, we use intensity proxy as a proxy for "touch"
        t_scaled = sensor * 30.0  # Scale to similar range as original touch_time
        touch_ch0 = np.log1p(t_scaled)
        touch_ch1 = np.exp(-t_scaled / 0.5)
        touch_ch2 = np.clip(t_scaled, 0, 40)
        touch = np.stack([touch_ch0, touch_ch1, touch_ch2], axis=-1)
        
        # Create note array (0 = use model's f0_base)
        note = np.zeros_like(sensor)
        
        return {
            'audio': audio,
            'sensor': sensor.reshape(-1, 1),  # (T, 1)
            'touch': touch,  # (T, 3)
            'touch_time': touch_time,
            'sound_id': sound_id,
            'sound': sound_name,
            'note': note.reshape(-1, 1),  # (T, 1)
            'filename': seg['filename'],
            'peak_dbfs': seg.get('peak_dbfs', 0),
        }


class ValDataset(ForestDataset):
    """Validation dataset that returns full segments."""
    
    def __init__(self, **kwargs):
        # Override train to False
        kwargs['train'] = False
        super().__init__(**kwargs)


# ============================================================================
# Model Wrapper
# ============================================================================

def build_forest_model(config: dict) -> SensorDDSP:
    """Build SensorDDSP model from config."""
    
    model_config = config.get('model', {}).copy()
    
    # Remove keys that are not SensorDDSP constructor arguments
    # These are registered as buffers in the model
    model_config.pop('sound_names', None)
    model_config.pop('lfo_rate_base', None)
    model_config.pop('lfo_depth_mul_base', None)
    model_config.pop('lfo_depth_add_base', None)
    
    # Get f0_base from override
    f0_base = model_config.pop('f0_base_hz_override', None)
    if f0_base is None:
        # Default: 110 Hz for all sounds
        n_sounds = model_config.get('n_sounds', 6)
        f0_base = [110.0] * n_sounds
    
    # Get attack_lag_s - don't pass to constructor to avoid buffer size mismatch
    # The model registers a 4-element default buffer, but we may have n_sounds != 4
    # We'll resize it after construction
    attack_lag_s = model_config.pop('attack_lag_s', None)
    
    # Get onset_weighting
    onset_weighting = model_config.pop('onset_weighting', None)
    
    # Build model (without attack_lag_s to avoid buffer mismatch)
    model = SensorDDSP(
        f0_base_hz=f0_base,
        **model_config,
        onset_weighting=onset_weighting,
        attack_lag_s=None,  # Set after construction
    )
    
    # Resize attack_lag_s buffer to match n_sounds and set values
    if attack_lag_s is not None:
        n_sounds = model.n_sounds
        # Ensure we have the right number of values
        if len(attack_lag_s) != n_sounds:
            # Pad or truncate to match n_sounds
            if len(attack_lag_s) < n_sounds:
                attack_lag_s = attack_lag_s + [attack_lag_s[-1]] * (n_sounds - len(attack_lag_s))
            else:
                attack_lag_s = attack_lag_s[:n_sounds]
        
        new_buffer = torch.tensor(attack_lag_s, dtype=torch.float32)
        model.register_buffer('attack_lag_s', new_buffer)
    
    return model


# ============================================================================
# Loss Functions
# ============================================================================

def compute_multiscale_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    scales: list[int],
    overlap: float,
    w_lin: float = 100.0,
    w_rms: float = 1.0,
    rms_mode: str = 'clip',
) -> tuple[torch.Tensor, dict[str, float]]:
    """
    Compute multiscale spectral loss.
    
    Args:
        pred: Predicted audio (B, T)
        target: Target audio (B, T)
        scales: FFT sizes
        overlap: Overlap ratio
        w_lin: Linear spectral weight
        w_rms: RMS envelope weight
    
    Returns:
        loss: Total loss
        losses: Dict with individual loss components
    """
    losses = {}
    total_loss = 0.0
    spectral_linear = 0.0
    spectral_log = 0.0
    
    # Ensure pred and target have the same length (crop to minimum)
    min_len = min(pred.shape[-1], target.shape[-1])
    pred = pred[..., :min_len]
    target = target[..., :min_len]
    
    # Compute multiscale STFT for both signals
    pred_stfts = multiscale_fft(pred, scales, overlap)
    target_stfts = multiscale_fft(target, scales, overlap)
    
    for i, scale in enumerate(scales):
        pred_spec = pred_stfts[i]
        target_spec = target_stfts[i]
        
        # Ensure same shape (crop to minimum)
        min_frames = min(pred_spec.shape[-1], target_spec.shape[-1])
        pred_spec = pred_spec[..., :min_frames]
        target_spec = target_spec[..., :min_frames]
        
        # Spectral convergence
        sc_loss = (pred_spec - target_spec).abs().mean()
        
        # Log magnitude
        pred_log = safe_log(pred_spec)
        target_log = safe_log(target_spec)
        mag_loss = (pred_log - target_log).abs().mean()
        
        # Combine
        scale_loss = w_lin * sc_loss + mag_loss
        total_loss += scale_loss / len(scales)
        spectral_linear += w_lin * sc_loss / len(scales)
        spectral_log += mag_loss / len(scales)
        
        losses[f'sc_{scale}'] = sc_loss.item()
        losses[f'mag_{scale}'] = mag_loss.item()
    
    # RMS envelope loss
    if rms_mode == 'frame_log':
        pred_frames = pred[..., :pred.shape[-1] // 480 * 480].reshape(pred.shape[0], -1, 480)
        target_frames = target[..., :target.shape[-1] // 480 * 480].reshape(target.shape[0], -1, 480)
        pred_rms = torch.log(pred_frames.pow(2).mean(-1).clamp_min(1e-12).sqrt() + 1e-4)
        target_rms = torch.log(target_frames.pow(2).mean(-1).clamp_min(1e-12).sqrt() + 1e-4)
    elif rms_mode == 'clip':
        pred_rms = pred.pow(2).mean(dim=-1, keepdim=True).clamp_min(1e-12).sqrt()
        target_rms = target.pow(2).mean(dim=-1, keepdim=True).clamp_min(1e-12).sqrt()
    else:
        raise ValueError(f"Unknown rms_mode: {rms_mode}")
    rms_loss = (pred_rms - target_rms).abs().mean()
    total_loss += w_rms * rms_loss
    
    losses['spectral_linear'] = float(spectral_linear.item() if torch.is_tensor(spectral_linear) else spectral_linear)
    losses['spectral_log'] = float(spectral_log.item() if torch.is_tensor(spectral_log) else spectral_log)
    losses['rms'] = rms_loss.item()
    losses['total'] = total_loss.item()
    
    return total_loss, losses


def compute_silence_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    threshold_db: float = -60.0,
) -> torch.Tensor:
    """
    Compute silence loss (penalize output when target is silent).
    
    Args:
        pred: Predicted audio (B, T)
        target: Target audio (B, T)
        threshold_db: Silence threshold in dB
    
    Returns:
        silence_loss: Loss for silent regions
    """
    # Compute target energy
    target_energy = target.pow(2).mean(dim=-1, keepdim=True)
    target_db = 10 * torch.log10(target_energy + 1e-12)
    
    # Mask for silent regions
    silence_mask = (target_db < threshold_db).float()
    
    # Penalize prediction in silent regions
    pred_energy = pred.pow(2).mean(dim=-1, keepdim=True)
    silence_loss = (pred_energy * silence_mask).mean()
    
    return silence_loss


# ============================================================================
# Training
# ============================================================================

def train_forest_ddsp(config: dict, args: argparse.Namespace):
    """Main training loop."""
    
    data_config = config.get('data', {})
    train_config = config.get('train', {})
    train_splits = data_config.get('train_splits', ['train'])
    val_splits = data_config.get('val_splits', ['val'])
    with open(data_config['manifest']) as f:
        manifest = json.load(f)
    normalize_config = data_config.get('normalize', {})
    excluded_filenames, excluded_records = screen_training_segments(
        manifest, data_config['root'], train_splits, normalize_config.get('max_crest_db')
    )
    id_mapping = sound_id_mapping(manifest)
    retained_train = [
        seg for seg in manifest.get('segments', [])
        if seg.get('split') in train_splits and not seg.get('filtered', False)
        and seg.get('filename') not in excluded_filenames
    ]
    retained_records = {seg['freesound_id'] for seg in retained_train}
    missing_train = set(id_mapping) - retained_records
    if missing_train:
        raise ValueError(f"Training recordings have no segments after screening: {sorted(missing_train)}")
    batch_size = train_config.get('batch', 8)
    if len(retained_train) < batch_size:
        raise ValueError(
            f"Only {len(retained_train)} training segments remain, fewer than batch size {batch_size}"
        )
    gains = compute_recording_gains(
        data_config['manifest'], data_config['root'], normalize_config, excluded_filenames
    )

    # Create output only after data/screening checks, and refuse all reused run names.
    output_root = Path(config.get('output', {}).get('root', '/tmp/opencode/forest-ddsp-training/'))
    run_name = args.name
    run_dir = create_new_run_dir(output_root, run_name)
    
    checkpoints_dir = run_dir / config.get('output', {}).get('checkpoints_dir', 'checkpoints')
    logs_dir = run_dir / config.get('output', {}).get('logs_dir', 'logs')
    renders_dir = run_dir / config.get('output', {}).get('renders_dir', 'renders')
    
    checkpoints_dir.mkdir()
    logs_dir.mkdir()
    renders_dir.mkdir()
    
    # TensorBoard
    writer = SummaryWriter(str(logs_dir), flush_secs=config.get('output', {}).get('tb_flush_secs', 20))
    
    # CSV log
    csv_path = run_dir / config.get('output', {}).get('log_csv', 'train_log.csv')
    csv_file = open(csv_path, 'w')
    csv_file.write("step,train_loss,report_loss,val_loss,silence_loss,spectral_linear,spectral_log,rms\n")
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Training on {device}")
    if device.type == 'cuda':
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
    
    # Set seeds
    torch.manual_seed(config.get('train', {}).get('seed', 0))
    np.random.seed(config.get('train', {}).get('seed', 0))
    import random
    random.seed(config.get('train', {}).get('seed', 0))
    
    # Build model
    print("\nBuilding model...")
    model = build_forest_model(config)
    model = model.to(device)
    
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {n_params:,}")
    print(f"  n_sounds: {model.n_sounds}")
    print(f"  f0_base: {model.f0_base.tolist()}")
    
    # Persist screening and gain diagnostics before model training.
    if normalize_config.get('max_crest_db') is not None:
        with open(run_dir / 'screened_segments.json', 'w') as f:
            json.dump(excluded_records, f, indent=2)
        print(
            f"Crest screening: {len(excluded_records)} train segments excluded "
            f"at max_crest_db={normalize_config['max_crest_db']}"
        )
        if not excluded_records:
            print("  No segments excluded.")
    for row in excluded_records:
        print(
            f"Excluded {row['filename']} split={row['split']} peak={row['peak_dbfs']:.2f} dBFS "
            f"crest={row['crest_db']:.2f} dB reason={row['reason']}"
        )
    if gains:
        with open(run_dir / 'gains.json', 'w') as f:
            json.dump({rec: {k: v for k, v in info.items() if k != 'gain'} for rec, info in gains.items()}, f, indent=2)
        print("Recording gains:")
        for rec, info in gains.items():
            print(
                f"  {rec} ({info['split']}): retained={info['n_segments_retained']} "
                f"excluded={info['n_segments_excluded']} rms={info['rms_dbfs_before']:.2f} dBFS "
                f"gain={info['gain_db']:+.2f} dB peak_after={info['peak_dbfs_after']:.2f} dBFS"
            )
    
    print("\nLoading datasets...")
    train_dataset = ForestDataset(
        manifest_path=data_config['manifest'],
        splits=train_splits,
        root=data_config['root'],
        chunk_s=data_config.get('chunk_s', 10.0),
        sample_rate=data_config.get('sample_rate', 48000),
        sensor_rate_hz=data_config.get('sensor_rate_hz', 100),
        train=True,
        seed=config.get('train', {}).get('seed', 0),
        gains=gains, id_mapping=id_mapping,
        excluded_filenames=excluded_filenames,
    )
    
    val_dataset = ValDataset(
        manifest_path=data_config['manifest'],
        splits=val_splits,
        root=data_config['root'],
        chunk_s=data_config.get('chunk_s', 10.0),
        sample_rate=data_config.get('sample_rate', 48000),
        sensor_rate_hz=data_config.get('sensor_rate_hz', 100),
        train=False,
        seed=config.get('train', {}).get('seed', 0),
        gains=gains, id_mapping=id_mapping,
    )
    
    print(f"  Train: {len(train_dataset)} segments")
    print(f"  Val: {len(val_dataset)} segments")
    if len(train_dataset) < batch_size:
        raise ValueError(f"Only {len(train_dataset)} train dataset rows remain, fewer than batch size {batch_size}")
    
    # Build dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=train_config.get('batch', 8),
        shuffle=True,
        drop_last=True,
        num_workers=data_config.get('num_workers', 4),
        prefetch_factor=data_config.get('prefetch_factor', 2) if data_config.get('num_workers', 4) > 0 else None,
        pin_memory=data_config.get('pin_memory', True),
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        drop_last=False,
    )
    
    # Optimizer
    lr_start = train_config.get('lr_start', 1e-3)
    lr_stop = train_config.get('lr_stop', 1e-4)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=lr_start)
    
    # LR scheduler
    decay_over = train_config.get('decay_over', 1000)
    
    def lr_at(step: int) -> float:
        """Learning rate at step."""
        # Warm-up for first 100 steps
        warmup = min(1.0, (step + 1) / 100.0)
        # Decay after decay_over steps
        if step < decay_over:
            decay = 1.0
        else:
            decay = max(0.0, 1.0 - (step - decay_over) / decay_over)
        return lr_start * warmup * decay + lr_stop * (1 - decay)
    
    # Loss config
    loss_config = config.get('loss', {})
    scales = loss_config.get('scales', [4096, 2048, 1024, 512, 256, 128])
    overlap = loss_config.get('overlap', 0.75)
    w_lin = loss_config.get('w_lin', 100.0)
    w_rms = loss_config.get('w_rms', 1.0)
    rms_mode = loss_config.get('rms_mode', 'clip')
    w_shape = loss_config.get('w_shape', 0.0)
    
    # Training loop
    steps = train_config.get('steps', 2000)
    eval_every = train_config.get('eval_every', 250)
    save_every = train_config.get('save_every', 250)
    max_grad_norm = train_config.get('max_grad_norm', 5.0)
    
    print(f"\nTraining for {steps} steps...")
    print(f"  Batch size: {train_config.get('batch', 8)}")
    print(f"  LR: {lr_start:.1e} -> {lr_stop:.1e} over {decay_over} steps")
    print(f"  Eval every: {eval_every} steps")
    print(f"  Save every: {save_every} steps")
    print()
    
    step = 0
    best_val_loss = float('inf')
    
    for epoch in range((steps // len(train_loader)) + 2):
        for batch in train_loader:
            if step >= steps:
                break
            
            # Update LR
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr_at(step)
            
            # Move to device
            audio = batch['audio'].to(device)
            sensor = batch['sensor'].to(device)  # (B, T, 1)
            touch = batch['touch'].to(device)    # (B, T, 3)
            sound_id = batch['sound_id'].to(device)  # (B,)
            note = batch['note'].to(device)  # (B, T, 1)
            
            # Forward pass
            model.train()
            pred = model(
                sensor=sensor,
                touch=touch,
                sound_id=sound_id,
                note=note,
            ).squeeze(-1)  # (B, T * block_size)
            
            # Compute loss
            loss, loss_dict = compute_multiscale_loss(
                pred, audio, scales, overlap, w_lin, w_rms, rms_mode
            )
            
            # Silence loss
            silence_loss = compute_silence_loss(pred, audio)
            total_loss = loss + 0.1 * silence_loss
            
            # Check for NaN/Inf
            if not torch.isfinite(total_loss).item():
                print(f"  Skipping step {step}: loss is {total_loss.item()}")
                optimizer.zero_grad()
                continue
            
            # Backward pass
            optimizer.zero_grad()
            total_loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            
            optimizer.step()
            
            # Logging
            if step % 25 == 0:
                print(f"step {step:5d}  train_loss {total_loss.item():.6f}  report_loss {loss.item():.6f}  lr {lr_at(step):.2e}")
            
            # TensorBoard
            writer.add_scalar('loss/train', total_loss.item(), step)
            writer.add_scalar('loss/report', loss.item(), step)
            writer.add_scalar('loss/silence', silence_loss.item(), step)
            writer.add_scalar('lr', lr_at(step), step)
            
            for k, v in loss_dict.items():
                writer.add_scalar(f'loss/{k}', v, step)
            
            # Evaluation
            if step % eval_every == 0 or step == steps - 1:
                model.eval()
                
                val_losses = []
                silence_losses = []
                
                with torch.no_grad():
                    for val_batch in val_loader:
                        val_audio = val_batch['audio'].to(device)
                        val_sensor = val_batch['sensor'].to(device)
                        val_touch = val_batch['touch'].to(device)
                        val_sound_id = val_batch['sound_id'].to(device)
                        val_note = val_batch['note'].to(device)
                        
                        val_pred = model(
                            sensor=val_sensor,
                            touch=val_touch,
                            sound_id=val_sound_id,
                            note=val_note,
                        ).squeeze(-1)
                        
                        val_loss, _ = compute_multiscale_loss(
                            val_pred, val_audio, scales, overlap, w_lin, w_rms, rms_mode
                        )
                        val_silence = compute_silence_loss(val_pred, val_audio)
                        
                        val_losses.append(val_loss.item())
                        silence_losses.append(val_silence.item())
                
                val_loss_mean = np.mean(val_losses) if val_losses else 0.0
                silence_loss_mean = np.mean(silence_losses) if silence_losses else 0.0
                
                print(f"  val_loss {val_loss_mean:.6f}  silence_loss {silence_loss_mean:.6f}")
                
                writer.add_scalar('loss/val', val_loss_mean, step)
                writer.add_scalar('loss/val_silence', silence_loss_mean, step)
                
                # Save best
                if val_loss_mean < best_val_loss:
                    best_val_loss = val_loss_mean
                    torch.save({
                        'model': model.state_dict(),
                        'step': step,
                        'val_loss': val_loss_mean,
                    }, checkpoints_dir / 'state_best.pth')
                    print(f"  New best val_loss: {val_loss_mean:.6f}")
                
                # CSV log
                csv_file.write(
                    f"{step},{total_loss.item():.6f},{loss.item():.6f},{val_loss_mean:.6f},"
                    f"{silence_loss_mean:.6f},{loss_dict['spectral_linear']:.6f},"
                    f"{loss_dict['spectral_log']:.6f},{loss_dict['rms']:.6f}\n"
                )
                csv_file.flush()
                
                model.train()
            
            # Checkpoint
            if step % save_every == 0 and step > 0:
                torch.save({
                    'model': model.state_dict(),
                    'step': step,
                    'optimizer': optimizer.state_dict(),
                }, checkpoints_dir / f'state_{step:07d}.pth')
                print(f"  Saved checkpoint at step {step}")
            
            step += 1
        
        if step >= steps:
            break
    
    # Final checkpoint
    torch.save({
        'model': model.state_dict(),
        'step': step,
        'optimizer': optimizer.state_dict(),
        'val_loss': best_val_loss,
    }, checkpoints_dir / 'state_final.pth')
    
    print(f"\nTraining complete!")
    print(f"  Final step: {step}")
    print(f"  Best val_loss: {best_val_loss:.6f}")
    print(f"  Run directory: {run_dir}")
    
    # Cleanup
    csv_file.close()
    writer.close()


def run_self_test(config: dict):
    """Run self-test without full training."""
    print("Running self-test...")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Build model
    print("  Building model...")
    model = build_forest_model(config)
    model = model.to(device)
    
    n_params = sum(p.numel() for p in model.parameters())
    print(f"    Parameters: {n_params:,}")
    
    # Build dataset
    data_config = config.get('data', {})
    print("  Loading dataset...")
    dataset = ForestDataset(
        manifest_path=data_config['manifest'],
        splits=['train'],
        root=data_config['root'],
        train=True,
        seed=0,
    )
    print(f"    Segments: {len(dataset)}")
    
    if len(dataset) == 0:
        print("  ✗ No training segments found!")
        return False
    
    # Test data loading
    print("  Testing data loading...")
    sample = dataset[0]
    print(f"    Audio shape: {sample['audio'].shape}")
    print(f"    Sensor shape: {sample['sensor'].shape}")
    print(f"    Touch shape: {sample['touch'].shape}")
    print(f"    Sound ID: {sample['sound_id']}")
    
    # Test forward pass
    print("  Testing forward pass...")
    model.eval()
    with torch.no_grad():
        audio_t = torch.from_numpy(sample['audio']).unsqueeze(0).to(device)
        sensor_t = torch.from_numpy(sample['sensor']).unsqueeze(0).to(device)
        touch_t = torch.from_numpy(sample['touch']).unsqueeze(0).to(device)
        sound_id_t = torch.tensor([sample['sound_id']], dtype=torch.long).to(device)
        note_t = torch.from_numpy(sample['note']).unsqueeze(0).to(device)
        
        pred = model(
            sensor=sensor_t,
            touch=touch_t,
            sound_id=sound_id_t,
            note=note_t,
        )
    
    print(f"    Output shape: {tuple(pred.shape)}")
    print(f"    Contains NaN: {torch.isnan(pred).any().item()}")
    print(f"    Contains Inf: {torch.isinf(pred).any().item()}")
    
    # Test gradient flow
    print("  Testing gradient flow...")
    model.train()
    pred = model(
        sensor=sensor_t,
        touch=touch_t,
        sound_id=sound_id_t,
        note=note_t,
    ).squeeze(-1)
    
    loss, _ = compute_multiscale_loss(pred, audio_t, [1024], 0.75)
    loss.backward()
    
    has_grad = any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
    print(f"    Gradients flowing: {has_grad}")
    
    if not has_grad:
        print("  ✗ No gradients flowing!")
        return False
    
    print("\n✓ Self-test passed")
    return True


def main():
    parser = argparse.ArgumentParser(description='Forest DDSP Training')
    parser.add_argument('--config', required=True, help='Path to config YAML')
    parser.add_argument('--name', required=True, help='Run name')
    parser.add_argument('--steps', type=int, default=None, help='Override training steps')
    parser.add_argument('--batch', type=int, default=None, help='Override batch size')
    parser.add_argument('--self-test', action='store_true', help='Run self-test only')
    parser.add_argument('--seed', type=int, default=None, help='Override random seed')
    
    args = parser.parse_args()
    
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Apply overrides
    if args.steps is not None:
        config['train']['steps'] = args.steps
    if args.batch is not None:
        config['train']['batch'] = args.batch
    if args.seed is not None:
        config['train']['seed'] = args.seed
    
    # Self-test mode
    if args.self_test:
        success = run_self_test(config)
        sys.exit(0 if success else 1)
    
    # Full training
    train_forest_ddsp(config, args)


if __name__ == '__main__':
    main()
