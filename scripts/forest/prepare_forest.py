#!/usr/bin/env python3
"""
Forest DDSP Data Preparation Script

Processes curated forest recordings into SensorDDSP-compatible npz format.
Implements Option A: segment-level peak filtering to exclude handling noise.

Usage:
    python prepare_forest.py [--self-test] [--dry-run] [--manifest PATH] [--output-dir PATH]
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

try:
    import librosa
    from scipy.signal import butter, sosfilt
except ImportError as e:
    print(f"Missing dependency: {e}")
    print("Install with: pip install librosa scipy numpy")
    sys.exit(1)


# Constants
SAMPLE_RATE_IN = 44100
SAMPLE_RATE_OUT = 48000
SEGMENT_DURATION = 10.0  # seconds
FRAME_HOP = 0.01  # 10ms = 100 Hz control rate
LPF_CUTOFF = 2.0  # Hz for intensity envelope smoothing
PEAK_THRESHOLD_DBFS = -10.0  # Exclude segments with peak > this
PEAK_JUMP_THRESHOLD_DB = 20.0  # Exclude segments with peak jump > this from adjacent


def butter_lowpass_sos(cutoff: float, fs: float, order: int = 4) -> np.ndarray:
    """Create lowpass Butterworth filter in SOS format."""
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    sos = butter(order, normal_cutoff, btype='low', analog=False, output='sos')
    return sos


def compute_peak_dbfs(audio: np.ndarray) -> float:
    """Compute peak amplitude in dBFS (full scale)."""
    peak = np.max(np.abs(audio))
    if peak < 1e-10:
        return -np.inf
    # For float audio normalized to [-1, 1], 0 dBFS = peak of 1.0
    return 20.0 * np.log10(peak)


def compute_rms_frames(audio: np.ndarray, sr: int, hop_duration: float) -> np.ndarray:
    """
    Compute RMS energy per frame at specified hop rate.
    
    Args:
        audio: Mono audio signal (float, normalized)
        sr: Sample rate
        hop_duration: Hop size in seconds (e.g., 0.01 for 10ms)
    
    Returns:
        RMS energy per frame
    """
    hop_length = int(sr * hop_duration)
    # Use librosa's RMS computation
    rms = librosa.feature.rms(y=audio, frame_length=hop_length, hop_length=hop_length)[0]
    return rms


def lowpass_filter(signal: np.ndarray, cutoff: float, sr: float, order: int = 4) -> np.ndarray:
    """Apply lowpass filter to signal."""
    sos = butter_lowpass_sos(cutoff, sr, order)
    filtered = sosfilt(sos, signal)
    return filtered


def normalize_to_01(signal: np.ndarray, epsilon: float = 1e-10) -> np.ndarray:
    """Normalize signal to [0, 1] range."""
    min_val = np.min(signal)
    max_val = np.max(signal)
    range_val = max_val - min_val
    if range_val < epsilon:
        return np.zeros_like(signal)
    return (signal - min_val) / range_val


def compute_touch_time(sensor: np.ndarray, threshold: float = 0.5) -> float:
    """
    Compute cumulative time where sensor exceeds threshold.
    
    Args:
        sensor: Normalized sensor signal at 100 Hz
        threshold: Threshold value (default 0.5)
    
    Returns:
        Cumulative time in seconds above threshold
    """
    above_threshold = sensor > threshold
    frame_duration = 1.0 / 100.0  # 10ms at 100 Hz
    return float(np.sum(above_threshold) * frame_duration)


def process_recording(
    recording_info: dict,
    output_dir: Path,
    dry_run: bool = False
) -> list[dict]:
    """
    Process a single recording into segments.
    
    Args:
        recording_info: Dict from manifest with recording metadata
        output_dir: Directory to save npz files
        dry_run: If True, don't save files
    
    Returns:
        List of segment metadata dicts
    """
    freesound_id = recording_info['freesound_id']
    audio_path = recording_info.get('local_path')
    
    if not audio_path:
        print(f"  No local_path for {freesound_id}, skipping")
        return []
    
    # Get excerpts (segments) from manifest
    excerpts_info = recording_info.get('excerpts', [])
    
    if not excerpts_info:
        print(f"  No excerpts defined for {freesound_id}, skipping")
        return []
    
    # Get split from recording level
    default_split = recording_info.get('split', 'train')
    
    if not os.path.exists(audio_path):
        print(f"  Audio file not found: {audio_path}")
        return []
    
    print(f"  Loading {audio_path}...")
    
    # Load audio at original sample rate
    audio, sr = librosa.load(audio_path, sr=None, mono=False, dtype=np.float32)
    
    # Convert stereo to mono (mean of channels)
    if audio.ndim == 1:
        audio_mono = audio
    elif audio.shape[0] == 2:
        audio_mono = 0.5 * (audio[0] + audio[1])
    else:
        # Handle multi-channel by averaging all
        audio_mono = np.mean(audio, axis=0)
    
    # Resample from 44.1kHz to 48kHz
    if sr != SAMPLE_RATE_OUT:
        audio_resampled = librosa.resample(
            audio_mono, 
            orig_sr=sr, 
            target_sr=SAMPLE_RATE_OUT
        )
    else:
        audio_resampled = audio_mono
    
    print(f"    Resampled from {sr}Hz to {SAMPLE_RATE_OUT}Hz")
    
    segment_results = []
    segment_peaks = []  # For adjacent segment jump detection
    
    # First pass: compute peaks for all excerpts
    for seg_idx, seg_info in enumerate(excerpts_info):
        start_s = seg_info['start_s']
        end_s = seg_info.get('end_s', start_s + SEGMENT_DURATION)
        duration = end_s - start_s
        
        start_sample = int(start_s * SAMPLE_RATE_OUT)
        end_sample = int(end_s * SAMPLE_RATE_OUT)
        
        segment_audio = audio_resampled[start_sample:end_sample]
        
        if len(segment_audio) < SAMPLE_RATE_OUT * 0.5:  # At least 0.5s
            print(f"    Segment {seg_idx} too short, skipping")
            segment_peaks.append(None)
            continue
        
        peak_dbfs = compute_peak_dbfs(segment_audio)
        segment_peaks.append(peak_dbfs)
    
    # Second pass: process segments with filtering
    for seg_idx, seg_info in enumerate(excerpts_info):
        start_s = seg_info['start_s']
        end_s = seg_info.get('end_s', start_s + SEGMENT_DURATION)
        duration = end_s - start_s
        # Use excerpt split if available, otherwise recording-level split
        split = seg_info.get('split', default_split)
        
        start_sample = int(start_s * SAMPLE_RATE_OUT)
        end_sample = int((start_s + duration) * SAMPLE_RATE_OUT)
        
        segment_audio = audio_resampled[start_sample:end_sample]
        
        if len(segment_audio) < SAMPLE_RATE_OUT * 0.5:
            continue
        
        peak_dbfs = segment_peaks[seg_idx]
        if peak_dbfs is None:
            continue
        
        # Check for peak jumps from adjacent segments
        peak_jump_flag = False
        if seg_idx > 0 and segment_peaks[seg_idx - 1] is not None:
            prev_peak = segment_peaks[seg_idx - 1]
            if not np.isinf(prev_peak) and not np.isinf(peak_dbfs):
                if abs(peak_dbfs - prev_peak) > PEAK_JUMP_THRESHOLD_DB:
                    peak_jump_flag = True
        
        if seg_idx < len(segment_peaks) - 1 and segment_peaks[seg_idx + 1] is not None:
            next_peak = segment_peaks[seg_idx + 1]
            if not np.isinf(next_peak) and not np.isinf(peak_dbfs):
                if abs(peak_dbfs - next_peak) > PEAK_JUMP_THRESHOLD_DB:
                    peak_jump_flag = True
        
        # Determine if segment should be filtered out
        filtered = False
        filter_reason = []
        
        if peak_dbfs > PEAK_THRESHOLD_DBFS:
            filtered = True
            filter_reason.append(f"peak>{PEAK_THRESHOLD_DBFS}dBFS")
        
        if peak_jump_flag:
            filtered = True
            filter_reason.append(f"peak_jump>{PEAK_JUMP_THRESHOLD_DB}dB")
        
        # Compute intensity proxy (causal sensor)
        # RMS at 100 Hz
        rms_frames = compute_rms_frames(
            segment_audio, 
            SAMPLE_RATE_OUT, 
            FRAME_HOP
        )
        
        # Low-pass filter at ~2 Hz for smooth envelope
        # The RMS frames are at 100 Hz
        rms_smooth = lowpass_filter(rms_frames, LPF_CUTOFF, 100.0, order=4)
        
        # Normalize to [0, 1] per recording segment
        sensor = normalize_to_01(rms_smooth)
        
        # Compute touch_time (cumulative time above 0.5 threshold)
        touch_time = compute_touch_time(sensor, threshold=0.5)
        
        # Prepare output filename
        # Format: {split}_{freesound_id}_{start_s}.npz
        output_filename = f"{split}_{freesound_id}_{start_s:.1f}.npz"
        output_path = output_dir / output_filename
        
        # Prepare metadata
        metadata = {
            'freesound_id': freesound_id,
            'recording_title': recording_info.get('title', ''),
            'start_s': start_s,
            'duration_s': duration,
            'split': split,
            'peak_dbfs': float(peak_dbfs) if not np.isinf(peak_dbfs) else -999.0,
            'filtered': filtered,
            'filter_reason': filter_reason if filter_reason else None,
            'sample_rate': SAMPLE_RATE_OUT,
            'sensor_rate_hz': 100.0,
            'touch_time_s': touch_time,
        }
        
        segment_result = {
            'path': str(output_path),
            'filename': output_filename,
            'freesound_id': freesound_id,
            'split': split,
            'start_s': start_s,
            'duration_s': duration,
            'peak_dbfs': metadata['peak_dbfs'],
            'filtered': filtered,
            'filter_reason': metadata['filter_reason'],
            'touch_time_s': touch_time,
            'sensor_min': float(np.min(sensor)),
            'sensor_max': float(np.max(sensor)),
            'sensor_mean': float(np.mean(sensor)),
            'audio_samples': len(segment_audio),
            'sensor_frames': len(sensor),
        }
        
        if not dry_run:
            # Convert audio to int16 for storage
            # Scale from [-1, 1] float to int16 range
            audio_int16 = np.clip(segment_audio * 32767, -32768, 32767).astype(np.int16)
            
            # Save npz file
            np.savez(
                output_path,
                audio=audio_int16,
                sensor=sensor.astype(np.float32),
                touch_time=np.array([touch_time], dtype=np.float32),
                metadata=metadata
            )
            print(f"    Saved segment {seg_idx}: {output_filename} (filtered={filtered})")
        
        segment_results.append(segment_result)
    
    return segment_results


def run_self_test() -> bool:
    """
    Run self-test without actual data.
    Verifies all functions work with mock data.
    """
    print("Running self-test...")
    
    # Test peak computation
    test_audio = np.random.randn(48000 * 10).astype(np.float32)  # 10s at 48kHz
    test_audio = test_audio / np.max(np.abs(test_audio))  # Normalize
    peak = compute_peak_dbfs(test_audio)
    assert np.isfinite(peak), "Peak should be finite"
    print(f"  ✓ compute_peak_dbfs: {peak:.2f} dBFS")
    
    # Test RMS computation
    rms = compute_rms_frames(test_audio, SAMPLE_RATE_OUT, FRAME_HOP)
    assert len(rms) > 0, "RMS should have frames"
    assert np.all(rms >= 0), "RMS should be non-negative"
    print(f"  ✓ compute_rms_frames: {len(rms)} frames")
    
    # Test lowpass filter
    filtered = lowpass_filter(rms, LPF_CUTOFF, 100.0)
    assert len(filtered) == len(rms), "Filtered should match input length"
    print(f"  ✓ lowpass_filter: output length matches")
    
    # Test normalization
    normalized = normalize_to_01(rms)
    assert np.min(normalized) >= 0.0, "Min should be >= 0"
    assert np.max(normalized) <= 1.0, "Max should be <= 1"
    print(f"  ✓ normalize_to_01: range [{np.min(normalized):.3f}, {np.max(normalized):.3f}]")
    
    # Test touch_time computation
    touch_time = compute_touch_time(normalized, threshold=0.5)
    assert touch_time >= 0.0, "Touch time should be non-negative"
    assert touch_time <= 10.0, "Touch time should be <= segment duration"
    print(f"  ✓ compute_touch_time: {touch_time:.2f}s")
    
    # Test with silent audio
    silent = np.zeros(48000).astype(np.float32)
    silent_peak = compute_peak_dbfs(silent)
    assert np.isinf(silent_peak), "Silent audio should have -inf peak"
    print(f"  ✓ Silent audio handling: peak={silent_peak}")
    
    print("Self-test PASSED ✓")
    return True


def main():
    parser = argparse.ArgumentParser(
        description='Prepare forest recordings for SensorDDSP training'
    )
    parser.add_argument(
        '--self-test',
        action='store_true',
        help='Run self-test with mock data'
    )
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='Process 1 segment and print stats without saving'
    )
    parser.add_argument(
        '--manifest',
        type=str,
        default='/tmp/opencode/forest-ddsp-data/forest_manifest_reviewed.json',
        help='Path to input manifest JSON'
    )
    parser.add_argument(
        '--input-dir',
        type=str,
        default='/tmp/opencode/forest-ddsp-data/raw',
        help='Directory containing raw WAV files'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='/tmp/opencode/forest-ddsp-data/prepared',
        help='Directory to save prepared npz files'
    )
    parser.add_argument(
        '--output-manifest',
        type=str,
        default='/tmp/opencode/forest-ddsp-data/forest_manifest_prepared.json',
        help='Path to output manifest JSON'
    )
    
    args = parser.parse_args()
    
    # Self-test mode
    if args.self_test:
        success = run_self_test()
        sys.exit(0 if success else 1)
    
    # Load manifest
    print(f"Loading manifest from {args.manifest}...")
    with open(args.manifest, 'r') as f:
        manifest = json.load(f)
    
    recordings = manifest.get('recordings', [])
    print(f"Found {len(recordings)} recordings in manifest")
    
    # Setup output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {output_dir}")
    
    # Process recordings
    all_segments = []
    processing_stats = {
        'total_recordings': len(recordings),
        'processed_recordings': 0,
        'total_segments': 0,
        'filtered_segments': 0,
        'kept_segments': 0,
        'by_split': {},
    }
    
    for rec_idx, recording in enumerate(recordings):
        freesound_id = recording.get('freesound_id', f'rec_{rec_idx}')
        
        print(f"\n[{rec_idx + 1}/{len(recordings)}] Processing {freesound_id}...")
        
        segments = process_recording(
            recording,
            output_dir,
            dry_run=args.dry_run
        )
        
        if segments:
            processing_stats['processed_recordings'] += 1
            all_segments.extend(segments)
            
            for seg in segments:
                split = seg['split']
                if split not in processing_stats['by_split']:
                    processing_stats['by_split'][split] = {'total': 0, 'filtered': 0, 'kept': 0}
                processing_stats['by_split'][split]['total'] += 1
                if seg['filtered']:
                    processing_stats['by_split'][split]['filtered'] += 1
                    processing_stats['filtered_segments'] += 1
                else:
                    processing_stats['by_split'][split]['kept'] += 1
                    processing_stats['kept_segments'] += 1
        
        # Dry run: only process first segment of first recording
        if args.dry_run:
            print("\n=== DRY RUN COMPLETE ===")
            print(f"Processed 1 segment from {freesound_id}")
            if segments:
                seg = segments[0]
                print(f"  Filename: {seg['filename']}")
                print(f"  Peak: {seg['peak_dbfs']:.2f} dBFS")
                print(f"  Filtered: {seg['filtered']}")
                if seg['filter_reason']:
                    print(f"  Filter reason: {seg['filter_reason']}")
                print(f"  Touch time: {seg['touch_time_s']:.2f}s")
                print(f"  Sensor range: [{seg['sensor_min']:.3f}, {seg['sensor_max']:.3f}]")
                print(f"  Sensor mean: {seg['sensor_mean']:.3f}")
                print(f"  Audio samples: {seg['audio_samples']}")
                print(f"  Sensor frames: {seg['sensor_frames']}")
            print("\nNo files saved (dry run mode)")
            break
    
    # Compute summary statistics
    if all_segments and not args.dry_run:
        peaks = [s['peak_dbfs'] for s in all_segments if s['peak_dbfs'] > -900]
        touch_times = [s['touch_time_s'] for s in all_segments]
        
        summary_stats = {
            'peak_dbfs': {
                'min': float(np.min(peaks)) if peaks else None,
                'max': float(np.max(peaks)) if peaks else None,
                'mean': float(np.mean(peaks)) if peaks else None,
                'std': float(np.std(peaks)) if peaks else None,
            },
            'touch_time_s': {
                'min': float(np.min(touch_times)) if touch_times else None,
                'max': float(np.max(touch_times)) if touch_times else None,
                'mean': float(np.mean(touch_times)) if touch_times else None,
            },
            'filter_rate': (
                processing_stats['filtered_segments'] / processing_stats['total_segments']
                if processing_stats['total_segments'] > 0 else 0.0
            ),
        }
    else:
        summary_stats = {}
    
    # Write output manifest
    if not args.dry_run:
        output_manifest = {
            'source_manifest': args.manifest,
            'processing_config': {
                'input_sample_rate': SAMPLE_RATE_IN,
                'output_sample_rate': SAMPLE_RATE_OUT,
                'segment_duration_s': SEGMENT_DURATION,
                'frame_hop_s': FRAME_HOP,
                'sensor_rate_hz': 100.0,
                'lpf_cutoff_hz': LPF_CUTOFF,
                'peak_threshold_dbfs': PEAK_THRESHOLD_DBFS,
                'peak_jump_threshold_db': PEAK_JUMP_THRESHOLD_DB,
            },
            'processing_stats': processing_stats,
            'summary_statistics': summary_stats,
            'segments': all_segments,
        }
        
        output_manifest_path = Path(args.output_manifest)
        output_manifest_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_manifest_path, 'w') as f:
            json.dump(output_manifest, f, indent=2)
        
        print(f"\n=== PROCESSING COMPLETE ===")
        print(f"Total recordings processed: {processing_stats['processed_recordings']}/{processing_stats['total_recordings']}")
        print(f"Total segments: {processing_stats['total_segments']}")
        print(f"  Kept for training: {processing_stats['kept_segments']}")
        print(f"  Filtered out: {processing_stats['filtered_segments']}")
        print(f"Filter rate: {summary_stats.get('filter_rate', 0):.1%}")
        print(f"\nSegments by split:")
        for split, stats in processing_stats['by_split'].items():
            print(f"  {split}: {stats['kept']} kept, {stats['filtered']} filtered")
        print(f"\nOutput manifest: {output_manifest_path}")
        print(f"Prepared files: {output_dir}/")
    else:
        print(f"\n=== DRY RUN SUMMARY ===")
        print(f"Would process {len(recordings)} recordings")
        print(f"Output would go to: {output_dir}")
        print(f"Manifest would be: {args.output_manifest}")


if __name__ == '__main__':
    main()
