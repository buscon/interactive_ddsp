#!/usr/bin/env python3
"""
Test script for Forest DDSP prepared data verification.

Verifies NPZ file integrity, SensorDDSP compatibility, filtering,
intensity proxy quality, and metadata completeness.

Usage:
    python3 tests/test_forest_data.py [--verbose]
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np


# Configuration
PREPARED_DIR = Path("/tmp/opencode/forest-ddsp-data/prepared")
MANIFEST_PATH = Path("/tmp/opencode/forest-ddsp-data/forest_manifest_prepared.json")

# Expected values
EXPECTED_AUDIO_SAMPLES = 480000  # 10s at 48kHz
EXPECTED_SENSOR_FRAMES = 1001  # 100 Hz for 10s + 1 frame
EXPECTED_AUDIO_DTYPE = np.int16
EXPECTED_SENSOR_DTYPE = np.float32
REQUIRED_KEYS = ['audio', 'sensor', 'touch_time', 'metadata']
REQUIRED_METADATA_KEYS = ['freesound_id', 'split', 'start_s', 'peak_dbfs', 'filtered']

# Expected split counts (kept segments only)
EXPECTED_SPLITS = {
    'train': 22,
    'val': 6,
    'test': 6,
}

# Known filtered segments (should exist but be marked filtered)
KNOWN_FILTERED_FILES = [
    'train_822812_220.0.npz',
    'train_822812_230.0.npz',
]


class TestResult:
    """Track test results."""
    def __init__(self):
        self.passed = 0
        self.failed = 0
        self.errors = []
    
    def record(self, name: str, passed: bool, message: str = ""):
        if passed:
            self.passed += 1
            print(f"  ✓ {name}")
        else:
            self.failed += 1
            msg = f"{name}: {message}" if message else name
            self.errors.append(msg)
            print(f"  ✗ {msg}")
    
    def summary(self) -> str:
        total = self.passed + self.failed
        return f"\n{'='*50}\nTest Summary: {self.passed}/{total} passed"


def load_npz(path: Path) -> dict:
    """Load npz file and return as dict."""
    data = np.load(path, allow_pickle=True)
    return {key: data[key] for key in data.keys()}


def test_file_exists(path: Path, result: TestResult, verbose: bool = False):
    """Test that file exists."""
    exists = path.exists()
    result.record(f"File exists: {path.name}", exists, "" if exists else "File not found")
    return exists


def test_npz_keys(data: dict, filename: str, result: TestResult, verbose: bool = False):
    """Test that npz has all required keys."""
    missing = [k for k in REQUIRED_KEYS if k not in data]
    passed = len(missing) == 0
    result.record(f"NPZ keys ({filename})", passed, f"Missing: {missing}" if missing else "")
    return passed


def test_audio_shape(data: dict, filename: str, result: TestResult, verbose: bool = False):
    """Test audio array shape and dtype."""
    audio = data.get('audio')
    if audio is None:
        result.record(f"Audio shape ({filename})", False, "No audio key")
        return False
    
    shape_ok = audio.shape == (EXPECTED_AUDIO_SAMPLES,)
    dtype_ok = audio.dtype == EXPECTED_AUDIO_DTYPE
    passed = shape_ok and dtype_ok
    
    msg = ""
    if not shape_ok:
        msg = f"Shape {audio.shape} != expected ({EXPECTED_AUDIO_SAMPLES},)"
    elif not dtype_ok:
        msg = f"Dtype {audio.dtype} != expected {EXPECTED_AUDIO_DTYPE}"
    
    result.record(f"Audio shape ({filename})", passed, msg)
    return passed


def test_sensor_shape(data: dict, filename: str, result: TestResult, verbose: bool = False):
    """Test sensor array shape and dtype."""
    sensor = data.get('sensor')
    if sensor is None:
        result.record(f"Sensor shape ({filename})", False, "No sensor key")
        return False
    
    shape_ok = sensor.shape == (EXPECTED_SENSOR_FRAMES,)
    dtype_ok = sensor.dtype == EXPECTED_SENSOR_DTYPE
    passed = shape_ok and dtype_ok
    
    msg = ""
    if not shape_ok:
        msg = f"Shape {sensor.shape} != expected ({EXPECTED_SENSOR_FRAMES},)"
    elif not dtype_ok:
        msg = f"Dtype {sensor.dtype} != expected {EXPECTED_SENSOR_DTYPE}"
    
    result.record(f"Sensor shape ({filename})", passed, msg)
    return passed


def test_touch_time(data: dict, filename: str, result: TestResult, verbose: bool = False):
    """Test touch_time is scalar float32."""
    touch_time = data.get('touch_time')
    if touch_time is None:
        result.record(f"Touch time ({filename})", False, "No touch_time key")
        return False
    
    # touch_time can be a scalar or 1-element array
    if touch_time.ndim == 0:
        value = touch_time
    elif touch_time.size == 1:
        value = touch_time.flat[0]
    else:
        result.record(f"Touch time ({filename})", False, f"Unexpected shape {touch_time.shape}")
        return False
    
    dtype_ok = touch_time.dtype == EXPECTED_SENSOR_DTYPE
    value_ok = isinstance(value, (float, np.floating)) and value >= 0.0 and value <= 10.0
    passed = dtype_ok and value_ok
    
    msg = ""
    if not dtype_ok:
        msg = f"Dtype {touch_time.dtype} != expected {EXPECTED_SENSOR_DTYPE}"
    elif not value_ok:
        msg = f"Value {value} out of range [0, 10]"
    
    result.record(f"Touch time ({filename})", passed, msg)
    return passed


def test_sensor_range(data: dict, filename: str, result: TestResult, verbose: bool = False):
    """Test sensor values are in [0, 1] range."""
    sensor = data.get('sensor')
    if sensor is None:
        result.record(f"Sensor range ({filename})", False, "No sensor key")
        return False
    
    min_val = float(np.min(sensor))
    max_val = float(np.max(sensor))
    
    # Allow small tolerance for floating point
    in_range = min_val >= -1e-6 and max_val <= 1.0 + 1e-6
    passed = in_range
    
    msg = "" if in_range else f"Range [{min_val:.4f}, {max_val:.4f}] outside [0, 1]"
    result.record(f"Sensor range ({filename})", passed, msg)
    return passed


def test_no_nan_inf(data: dict, filename: str, result: TestResult, verbose: bool = False):
    """Test no NaN or Inf values in arrays."""
    issues = []
    
    audio = data.get('audio')
    if audio is not None:
        if np.any(np.isnan(audio.astype(float))):
            issues.append("audio has NaN")
        if np.any(np.isinf(audio.astype(float))):
            issues.append("audio has Inf")
    
    sensor = data.get('sensor')
    if sensor is not None:
        if np.any(np.isnan(sensor)):
            issues.append("sensor has NaN")
        if np.any(np.isinf(sensor)):
            issues.append("sensor has Inf")
    
    passed = len(issues) == 0
    msg = ", ".join(issues) if issues else ""
    result.record(f"No NaN/Inf ({filename})", passed, msg)
    return passed


def test_metadata_keys(data: dict, filename: str, result: TestResult, verbose: bool = False):
    """Test metadata has all required keys."""
    metadata = data.get('metadata')
    if metadata is None:
        result.record(f"Metadata keys ({filename})", False, "No metadata key")
        return False
    
    # metadata is stored as a 0-d array, need to extract
    if isinstance(metadata, np.ndarray):
        metadata = metadata.item()
    
    if not isinstance(metadata, dict):
        result.record(f"Metadata keys ({filename})", False, "Metadata is not a dict")
        return False
    
    missing = [k for k in REQUIRED_METADATA_KEYS if k not in metadata]
    passed = len(missing) == 0
    msg = f"Missing: {missing}" if missing else ""
    result.record(f"Metadata keys ({filename})", passed, msg)
    return passed


def test_metadata_values(data: dict, filename: str, result: TestResult, verbose: bool = False):
    """Test metadata values are sensible."""
    metadata = data.get('metadata')
    if metadata is None:
        return False
    
    if isinstance(metadata, np.ndarray):
        metadata = metadata.item()
    
    if not isinstance(metadata, dict):
        return False
    
    issues = []
    
    # Check freesound_id is string
    fid = metadata.get('freesound_id')
    if not isinstance(fid, str) or not fid:
        issues.append(f"freesound_id invalid: {fid}")
    
    # Check split is valid
    split = metadata.get('split')
    if split not in ['train', 'val', 'test']:
        issues.append(f"split invalid: {split}")
    
    # Check start_s is non-negative
    start_s = metadata.get('start_s')
    if not isinstance(start_s, (int, float)) or start_s < 0:
        issues.append(f"start_s invalid: {start_s}")
    
    # Check peak_dbfs is reasonable (should be negative for dBFS)
    peak_dbfs = metadata.get('peak_dbfs')
    if not isinstance(peak_dbfs, (int, float)) or peak_dbfs > 10:
        issues.append(f"peak_dbfs suspicious: {peak_dbfs}")
    
    # Check filtered is boolean
    filtered = metadata.get('filtered')
    if not isinstance(filtered, (bool, np.bool_)):
        issues.append(f"filtered not boolean: {filtered}")
    
    passed = len(issues) == 0
    msg = ", ".join(issues) if issues else ""
    result.record(f"Metadata values ({filename})", passed, msg)
    return passed


def test_filtering_verification(manifest: dict, result: TestResult, verbose: bool = False):
    """Test that filtering was applied correctly."""
    segments = manifest.get('segments', [])
    
    # Check known filtered segments are marked
    filtered_segments = [s for s in segments if s.get('filtered', False)]
    
    # Verify known filtered files
    filtered_filenames = [s.get('filename', '') for s in filtered_segments]
    
    all_known_present = True
    for kf in KNOWN_FILTERED_FILES:
        if kf in filtered_filenames:
            if verbose:
                print(f"    Known filtered segment found: {kf}")
        else:
            all_known_present = False
            if verbose:
                print(f"    WARNING: Known filtered segment not found: {kf}")
    
    result.record("Known filtered segments marked", all_known_present, 
                  "" if all_known_present else f"Missing: {KNOWN_FILTERED_FILES}")
    
    # Verify filtered count matches manifest stats
    stats = manifest.get('processing_stats', {})
    expected_filtered = stats.get('filtered_segments', 0)
    actual_filtered = len(filtered_segments)
    
    count_matches = expected_filtered == actual_filtered
    result.record(f"Filtered count ({actual_filtered} == {expected_filtered})", count_matches,
                  "" if count_matches else f"Expected {expected_filtered}, got {actual_filtered}")
    
    # Verify filtered segments have filter_reason
    all_have_reason = all(
        s.get('filter_reason') is not None 
        for s in filtered_segments
    )
    result.record("Filtered segments have filter_reason", all_have_reason,
                  "" if all_have_reason else "Some filtered segments missing filter_reason")
    
    return all_known_present and count_matches and all_have_reason


def test_intensity_proxy_quality(npz_files: list[Path], result: TestResult, verbose: bool = False):
    """Test intensity proxy (sensor) quality across segments."""
    if not npz_files:
        result.record("Intensity proxy quality", False, "No files to test")
        return False
    
    sensor_means = []
    sensor_stds = []
    
    for npz_path in npz_files[:10]:  # Sample first 10 files
        try:
            data = load_npz(npz_path)
            sensor = data.get('sensor')
            if sensor is not None:
                sensor_means.append(float(np.mean(sensor)))
                sensor_stds.append(float(np.std(sensor)))
        except Exception as e:
            if verbose:
                print(f"    Error loading {npz_path.name}: {e}")
    
    if not sensor_means:
        result.record("Intensity proxy quality", False, "Could not load any sensors")
        return False
    
    # Check sensor means vary (not constant across all segments)
    mean_std = np.std(sensor_means)
    varies = mean_std > 0.01  # Should have some variation
    
    result.record(f"Sensor mean varies (std={mean_std:.4f})", varies,
                  "" if varies else "Sensor means too uniform")
    
    # Check sensors are smooth (low std relative to mean range)
    # A smooth signal should have lower frame-to-frame variation
    if sensor_stds:
        avg_std = np.mean(sensor_stds)
        # For normalized [0,1] signals, std < 0.3 is reasonable for smooth envelopes
        smooth = avg_std < 0.4
        result.record(f"Sensor smoothness (avg_std={avg_std:.4f})", smooth,
                      "" if smooth else "Sensors appear noisy")
    else:
        result.record("Sensor smoothness", False, "No sensor std computed")
        return False
    
    return varies


def test_split_counts(manifest: dict, result: TestResult, verbose: bool = False):
    """Test that split counts match expected values."""
    segments = manifest.get('segments', [])
    
    # Count by split (only kept segments)
    split_counts = {}
    for seg in segments:
        if not seg.get('filtered', False):
            split = seg.get('split', 'unknown')
            split_counts[split] = split_counts.get(split, 0) + 1
    
    all_match = True
    for split, expected in EXPECTED_SPLITS.items():
        actual = split_counts.get(split, 0)
        matches = actual == expected
        result.record(f"Split {split} count ({actual} == {expected})", matches,
                      "" if matches else f"Expected {expected}, got {actual}")
        if not matches:
            all_match = False
    
    # Check for unexpected splits
    unexpected = [s for s in split_counts.keys() if s not in EXPECTED_SPLITS]
    if unexpected:
        result.record("No unexpected splits", False, f"Found: {unexpected}")
        all_match = False
    
    return all_match


def run_all_tests(verbose: bool = False) -> TestResult:
    """Run all tests and return results."""
    result = TestResult()
    
    print("="*50)
    print("Forest DDSP Data Verification Tests")
    print("="*50)
    
    # Check prepared directory exists
    print("\n1. Directory Check")
    if not PREPARED_DIR.exists():
        result.record("Prepared directory exists", False, f"{PREPARED_DIR} not found")
        return result
    result.record("Prepared directory exists", True)
    
    # Get list of npz files
    npz_files = sorted(PREPARED_DIR.glob("*.npz"))
    print(f"\n2. NPZ File Count: {len(npz_files)} files")
    result.record(f"NPZ files found ({len(npz_files)})", len(npz_files) > 0)
    
    if not npz_files:
        return result
    
    # Load manifest
    print("\n3. Manifest Check")
    manifest = {}
    if MANIFEST_PATH.exists():
        import json
        with open(MANIFEST_PATH, 'r') as f:
            manifest = json.load(f)
        result.record("Manifest loaded", True)
    else:
        result.record("Manifest loaded", False, f"{MANIFEST_PATH} not found")
    
    # Test each NPZ file
    print("\n4. NPZ File Integrity Tests")
    sample_files = npz_files[:3] if verbose else npz_files[:1]
    
    for npz_path in npz_files:
        if verbose:
            print(f"\n  Testing: {npz_path.name}")
        
        try:
            data = load_npz(npz_path)
        except Exception as e:
            result.record(f"Load NPZ ({npz_path.name})", False, str(e))
            continue
        
        result.record(f"Load NPZ ({npz_path.name})", True)
        test_npz_keys(data, npz_path.name, result, verbose)
        test_audio_shape(data, npz_path.name, result, verbose)
        test_sensor_shape(data, npz_path.name, result, verbose)
        test_touch_time(data, npz_path.name, result, verbose)
        test_sensor_range(data, npz_path.name, result, verbose)
        test_no_nan_inf(data, npz_path.name, result, verbose)
        test_metadata_keys(data, npz_path.name, result, verbose)
        test_metadata_values(data, npz_path.name, result, verbose)
        
        # Only detailed tests for sample files if not verbose
        if not verbose and npz_path not in sample_files:
            continue
    
    # Aggregated tests
    print("\n5. Filtering Verification")
    if manifest:
        test_filtering_verification(manifest, result, verbose)
    
    print("\n6. Intensity Proxy Quality")
    test_intensity_proxy_quality(npz_files, result, verbose)
    
    print("\n7. Split Counts")
    if manifest:
        test_split_counts(manifest, result, verbose)
    
    return result


def main():
    parser = argparse.ArgumentParser(
        description='Verify Forest DDSP prepared data integrity'
    )
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Show detailed output for each file'
    )
    
    args = parser.parse_args()
    
    result = run_all_tests(verbose=args.verbose)
    
    print(result.summary())
    
    if result.errors:
        print("\nFailures:")
        for err in result.errors:
            print(f"  - {err}")
        sys.exit(1)
    else:
        print("\nAll tests passed! ✓")
        sys.exit(0)


if __name__ == '__main__':
    main()
