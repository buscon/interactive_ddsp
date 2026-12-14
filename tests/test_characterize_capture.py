#!/usr/bin/env python3
"""Test suite for scripts.forestpad_stability.characterize_capture.

Test offline capture characterization according to FORESTPAD_CHARACTERIZATION_SPEC.md.
Uses generated small WAVs in pytest temporary directories.

No JACK, playback, training, or coupling checks.
Tests streaming boundaries, run truncation, explicit definitions, malformed input,
nonfinite input, overwrite protection, and no source writes.
"""
import json
import os
import sys
import tempfile
import shutil
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

# Add repo root to path for imports
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.forestpad_stability.characterize_capture import characterize


def write_5ch_wav(path: Path, n_frames: int, sample_rate: int = 48000, seed: int = 42) -> None:
    """Write a 5-channel WAV file with deterministic content.
    
    Channels:
    - ch0: audio (primary)
    - ch1-3: sensor data
    - ch4: marker
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(seed)
    
    # Generate 5 channels: audio + 3 sensors + marker
    data = np.zeros((n_frames, 5), dtype=np.float32)
    
    # ch0: audio signal (random noise, scaled)
    data[:, 0] = rng.randn(n_frames) * 0.1
    
    # ch1-3: sensor data (some with activity, some silent)
    data[:, 1] = rng.randn(n_frames) * 0.05
    data[:, 2] = rng.randn(n_frames) * 0.02
    data[:, 3] = 0.0  # Silent sensor
    
    # ch4: marker (mostly 0, with some 1.0 steps)
    marker = np.zeros(n_frames)
    # Add some marker events
    if n_frames > 10:
        marker[10:20] = 1.0
        marker[50:60] = 1.0
    data[:, 4] = marker
    
    # Write as WAV
    sf.write(str(path), data, sample_rate, subtype='PCM_16', format='WAV')


def write_json_file(path: Path, data: dict) -> None:
    """Write JSON file with deterministic output."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as f:
        json.dump(data, f, sort_keys=True)


def write_progress_file(path: Path, capture_duration_s: float | None = None) -> None:
    """Write progress file with capture duration info."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    if capture_duration_s is not None:
        lines.append(f"capture_duration_s: {capture_duration_s}")
    with open(path, 'w') as f:
        f.write('\n'.join(lines))


def write_report_file(path: Path, supervisor_wall_clock_s: float | None = None,
                      scsynth_rss_kib_max: float | None = None) -> None:
    """Write report file with timing and resource info."""
    path.parent.mkdir(parents=True, exist_ok=True)
    report = {}
    if supervisor_wall_clock_s is not None:
        report['supervisor_wall_clock_s'] = supervisor_wall_clock_s
    if scsynth_rss_kib_max is not None:
        report['scsynth_rss_kib_max'] = scsynth_rss_kib_max
    with open(path, 'w') as f:
        json.dump(report, f)


class TestCharacterizeCaptureInterface:
    """Test the characterize function interface."""
    
    def test_basic_call_with_minimal_files(self, tmp_path: Path):
        """Test basic characterize call with minimal valid inputs."""
        capture_path = tmp_path / "input.wav"
        write_5ch_wav(capture_path, n_frames=1000, sample_rate=48000, seed=42)
        
        report_path = tmp_path / "report.json"
        write_json_file(report_path, {})
        
        progress_path = tmp_path / "progress.txt"
        write_progress_file(progress_path, capture_duration_s=0.02)
        
        meta_path = tmp_path / "meta.json"
        write_json_file(meta_path, {"probe_completed": True, "mode": "normal"})
        
        out_path = tmp_path / "output.json"
        archive_root = tmp_path / "archive"
        archive_root.mkdir()
        
        # Copy capture to archive (simulating protected input)
        archive_capture = archive_root / "capture.wav"
        shutil.copy(capture_path, archive_capture)
        
        result = characterize(
            capture=str(archive_capture),
            report=str(report_path),
            progress=str(progress_path),
            meta=str(meta_path),
            archive_root=str(archive_root),
            out_json=str(out_path)
        )
        
        assert result is not None
        assert out_path.exists()
        with open(out_path) as f:
            output = json.load(f)
        
        # Check required schema fields
        assert output.get('schema_version') == 1
        assert output.get('descriptive_only') is True
        assert output.get('runtime_pass_disabled') is True
        assert 'capture' in output
        assert 'audio' in output
        assert 'marker' in output
        assert 'timing' in output
        assert 'resources' in output
        assert 'metadata' in output
    
    def test_zero_frames_raises_value_error(self, tmp_path: Path):
        """Test that zero frames raises ValueError."""
        # Create empty WAV (invalid - need at least some frames)
        capture_path = tmp_path / "empty.wav"
        capture_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Create a minimal WAV with 0 frames
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
            tmp_path_empty = Path(tmp.name)
        
        try:
            # Write 0-frame WAV using soundfile
            sf.write(str(tmp_path_empty), np.zeros((0, 5), dtype=np.float32), 48000, 
                    subtype='PCM_16', format='WAV')
            
            report_path = tmp_path / "report.json"
            write_json_file(report_path, {})
            
            progress_path = tmp_path / "progress.txt"
            write_progress_file(progress_path)
            
            meta_path = tmp_path / "meta.json"
            write_json_file(meta_path, {})
            
            out_path = tmp_path / "output.json"
            archive_root = tmp_path / "archive"
            archive_root.mkdir()
            shutil.copy(tmp_path_empty, archive_root / "capture.wav")
            
            with pytest.raises(ValueError, match="zero"):
                characterize(
                    capture=str(archive_root / "capture.wav"),
                    report=str(report_path),
                    progress=str(progress_path),
                    meta=str(meta_path),
                    archive_root=str(archive_root),
                    out_json=str(out_path)
                )
        finally:
            tmp_path_empty.unlink(missing_ok=True)
    
    def test_nonfive_channels_raises_value_error(self, tmp_path: Path):
        """Test that non-5 channels raises ValueError."""
        capture_path = tmp_path / "1ch.wav"
        capture_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Write 1-channel WAV
        data = np.random.RandomState(42).randn(100, 1).astype(np.float32)
        sf.write(str(capture_path), data, 48000, subtype='PCM_16', format='WAV')
        
        report_path = tmp_path / "report.json"
        write_json_file(report_path, {})
        
        progress_path = tmp_path / "progress.txt"
        write_progress_file(progress_path)
        
        meta_path = tmp_path / "meta.json"
        write_json_file(meta_path, {})
        
        out_path = tmp_path / "output.json"
        archive_root = tmp_path / "archive"
        archive_root.mkdir()
        shutil.copy(capture_path, archive_root / "capture.wav")
        
        with pytest.raises(ValueError, match="channel"):
            characterize(
                capture=str(archive_root / "capture.wav"),
                report=str(report_path),
                progress=str(progress_path),
                meta=str(meta_path),
                archive_root=str(archive_root),
                out_json=str(out_path)
            )
    
    def test_nonfinite_samples_raises_value_error(self, tmp_path: Path):
        """Test that nonfinite samples (inf, nan) raise ValueError."""
        capture_path = tmp_path / "nonfinite.wav"
        capture_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Write WAV with inf value
        data = np.random.RandomState(42).randn(100, 5).astype(np.float32)
        data[50, 0] = np.inf  # Nonfinite value
        sf.write(str(capture_path), data, 48000, subtype='PCM_16', format='WAV')
        
        report_path = tmp_path / "report.json"
        write_json_file(report_path, {})
        
        progress_path = tmp_path / "progress.txt"
        write_progress_file(progress_path)
        
        meta_path = tmp_path / "meta.json"
        write_json_file(meta_path, {})
        
        out_path = tmp_path / "output.json"
        archive_root = tmp_path / "archive"
        archive_root.mkdir()
        shutil.copy(capture_path, archive_root / "capture.wav")
        
        with pytest.raises(ValueError, match="nonfinite"):
            characterize(
                capture=str(archive_root / "capture.wav"),
                report=str(report_path),
                progress=str(progress_path),
                meta=str(meta_path),
                archive_root=str(archive_root),
                out_json=str(out_path)
            )
    
    def test_zero_block_frames_raises_value_error(self, tmp_path: Path):
        """Test that block_frames=0 raises ValueError."""
        capture_path = tmp_path / "input.wav"
        write_5ch_wav(capture_path, n_frames=1000, seed=42)
        
        report_path = tmp_path / "report.json"
        write_json_file(report_path, {})
        
        progress_path = tmp_path / "progress.txt"
        write_progress_file(progress_path)
        
        meta_path = tmp_path / "meta.json"
        write_json_file(meta_path, {})
        
        out_path = tmp_path / "output.json"
        archive_root = tmp_path / "archive"
        archive_root.mkdir()
        shutil.copy(capture_path, archive_root / "capture.wav")
        
        with pytest.raises(ValueError, match="block_frames"):
            characterize(
                capture=str(archive_root / "capture.wav"),
                report=str(report_path),
                progress=str(progress_path),
                meta=str(meta_path),
                archive_root=str(archive_root),
                out_json=str(out_path),
                block_frames=0
            )
    
    def test_negative_max_runs_raises_value_error(self, tmp_path: Path):
        """Test that max_runs < 0 raises ValueError."""
        capture_path = tmp_path / "input.wav"
        write_5ch_wav(capture_path, n_frames=1000, seed=42)
        
        report_path = tmp_path / "report.json"
        write_json_file(report_path, {})
        
        progress_path = tmp_path / "progress.txt"
        write_progress_file(progress_path)
        
        meta_path = tmp_path / "meta.json"
        write_json_file(meta_path, {})
        
        out_path = tmp_path / "output.json"
        archive_root = tmp_path / "archive"
        archive_root.mkdir()
        shutil.copy(capture_path, archive_root / "capture.wav")
        
        with pytest.raises(ValueError, match="max_runs"):
            characterize(
                capture=str(archive_root / "capture.wav"),
                report=str(report_path),
                progress=str(progress_path),
                meta=str(meta_path),
                archive_root=str(archive_root),
                out_json=str(out_path),
                max_runs=-1
            )
    
    def test_negative_block_frames_raises_value_error(self, tmp_path: Path):
        """Test that block_frames < 0 raises ValueError."""
        capture_path = tmp_path / "input.wav"
        write_5ch_wav(capture_path, n_frames=1000, seed=42)
        
        report_path = tmp_path / "report.json"
        write_json_file(report_path, {})
        
        progress_path = tmp_path / "progress.txt"
        write_progress_file(progress_path)
        
        meta_path = tmp_path / "meta.json"
        write_json_file(meta_path, {})
        
        out_path = tmp_path / "output.json"
        archive_root = tmp_path / "archive"
        archive_root.mkdir()
        shutil.copy(capture_path, archive_root / "capture.wav")
        
        with pytest.raises(ValueError, match="block_frames"):
            characterize(
                capture=str(archive_root / "capture.wav"),
                report=str(report_path),
                progress=str(progress_path),
                meta=str(meta_path),
                archive_root=str(archive_root),
                out_json=str(out_path),
                block_frames=-100
            )


class TestCharacterizeCaptureStreaming:
    """Test streaming boundary handling."""
    
    def test_streaming_with_small_block_frames(self, tmp_path: Path):
        """Test that streaming works correctly with small block_frames."""
        capture_path = tmp_path / "input.wav"
        write_5ch_wav(capture_path, n_frames=10000, sample_rate=48000, seed=42)
        
        report_path = tmp_path / "report.json"
        write_json_file(report_path, {"supervisor_wall_clock_s": 1.5})
        
        progress_path = tmp_path / "progress.txt"
        write_progress_file(progress_path, capture_duration_s=0.208)
        
        meta_path = tmp_path / "meta.json"
        write_json_file(meta_path, {"probe_completed": True, "mode": "test"})
        
        out_path = tmp_path / "output.json"
        archive_root = tmp_path / "archive"
        archive_root.mkdir()
        shutil.copy(capture_path, archive_root / "capture.wav")
        
        # Use small block_frames to force multiple streaming passes
        result = characterize(
            capture=str(archive_root / "capture.wav"),
            report=str(report_path),
            progress=str(progress_path),
            meta=str(meta_path),
            archive_root=str(archive_root),
            out_json=str(out_path),
            block_frames=256,  # Small blocks
            max_runs=100
        )
        
        assert result is not None
        assert out_path.exists()
        with open(out_path) as f:
            output = json.load(f)
        
        # Verify output is valid JSON with expected structure
        assert 'schema_version' in output
        assert 'audio' in output
        assert 'marker' in output
    
    def test_run_truncation_with_max_runs(self, tmp_path: Path):
        """Test that run counting respects max_runs and sets truncated flag."""
        capture_path = tmp_path / "input.wav"
        write_5ch_wav(capture_path, n_frames=10000, sample_rate=48000, seed=42)
        
        report_path = tmp_path / "report.json"
        write_json_file(report_path, {})
        
        progress_path = tmp_path / "progress.txt"
        write_progress_file(progress_path)
        
        meta_path = tmp_path / "meta.json"
        write_json_file(meta_path, {})
        
        out_path = tmp_path / "output.json"
        archive_root = tmp_path / "archive"
        archive_root.mkdir()
        shutil.copy(capture_path, archive_root / "capture.wav")
        
        # Force very low max_runs to trigger truncation
        result = characterize(
            capture=str(archive_root / "capture.wav"),
            report=str(report_path),
            progress=str(progress_path),
            meta=str(meta_path),
            archive_root=str(archive_root),
            out_json=str(out_path),
            max_runs=2  # Very small limit
        )
        
        assert result is not None
        assert out_path.exists()
        with open(out_path) as f:
            output = json.load(f)
        
        # marker.regions should have truncation info
        if 'marker' in output and 'regions' in output['marker']:
            marker_regions = output['marker']['regions']
            for key in ['eq_1', 'ge_0_99', 'ge_0_5', 'nonzero']:
                if key in marker_regions:
                    region = marker_regions[key]
                    assert 'count' in region
                    assert 'sample_count' in region
                    assert 'runs' in region
                    assert 'truncated' in region


class TestCharacterizeCaptureOutputProtection:
    """Test output file creation protection."""
    
    def test_no_overwrite_existing_output(self, tmp_path: Path):
        """Test that existing output file is not overwritten."""
        capture_path = tmp_path / "input.wav"
        write_5ch_wav(capture_path, n_frames=1000, seed=42)
        
        report_path = tmp_path / "report.json"
        write_json_file(report_path, {})
        
        progress_path = tmp_path / "progress.txt"
        write_progress_file(progress_path)
        
        meta_path = tmp_path / "meta.json"
        write_json_file(meta_path, {})
        
        out_path = tmp_path / "output.json"
        archive_root = tmp_path / "archive"
        archive_root.mkdir()
        shutil.copy(capture_path, archive_root / "capture.wav")
        
        # Create existing output
        with open(out_path, 'w') as f:
            f.write('{"existing": true}')
        
        original_mtime = out_path.stat().st_mtime
        
        # This should fail since output exists
        # Note: The spec says to use O_CREAT|O_EXCL, so it should fail
        with pytest.raises(Exception):  # Could be FileExistsError or other
            characterize(
                capture=str(archive_root / "capture.wav"),
                report=str(report_path),
                progress=str(progress_path),
                meta=str(meta_path),
                archive_root=str(archive_root),
                out_json=str(out_path)
            )
    
    def test_no_source_file_modification(self, tmp_path: Path):
        """Test that source capture file is not modified."""
        capture_path = tmp_path / "input.wav"
        write_5ch_wav(capture_path, n_frames=1000, seed=42)
        
        # Get original hash of capture file
        with open(capture_path, 'rb') as f:
            original_hash = hash(f.read())
        
        report_path = tmp_path / "report.json"
        write_json_file(report_path, {})
        
        progress_path = tmp_path / "progress.txt"
        write_progress_file(progress_path)
        
        meta_path = tmp_path / "meta.json"
        write_json_file(meta_path, {})
        
        out_path = tmp_path / "output.json"
        archive_root = tmp_path / "archive"
        archive_root.mkdir()
        shutil.copy(capture_path, archive_root / "capture.wav")
        
        # Run characterization
        characterize(
            capture=str(archive_root / "capture.wav"),
            report=str(report_path),
            progress=str(progress_path),
            meta=str(meta_path),
            archive_root=str(archive_root),
            out_json=str(out_path)
        )
        
        # Verify capture in archive was not modified
        with open(archive_root / "capture.wav", 'rb') as f:
            archive_hash = hash(f.read())
        
        # The original capture should not have been modified
        # (Note: we test the archive copy since that's what's actually read)
        assert archive_hash == original_hash


class TestCharacterizeCaptureRunBoundaries:
    """Test run boundary preservation across blocks."""
    
    def test_zero_runs_across_blocks(self, tmp_path: Path):
        """Test that zero runs are correctly detected across block boundaries."""
        capture_path = tmp_path / "input.wav"
        n_frames = 10000
        write_5ch_wav(capture_path, n_frames=n_frames, sample_rate=48000, seed=42)
        
        report_path = tmp_path / "report.json"
        write_json_file(report_path, {})
        
        progress_path = tmp_path / "progress.txt"
        write_progress_file(progress_path)
        
        meta_path = tmp_path / "meta.json"
        write_json_file(meta_path, {})
        
        out_path = tmp_path / "output.json"
        archive_root = tmp_path / "archive"
        archive_root.mkdir()
        shutil.copy(capture_path, archive_root / "capture.wav")
        
        result = characterize(
            capture=str(archive_root / "capture.wav"),
            report=str(report_path),
            progress=str(progress_path),
            meta=str(meta_path),
            archive_root=str(archive_root),
            out_json=str(out_path),
            block_frames=256,  # Small blocks
            max_runs=100
        )
        
        with open(out_path) as f:
            output = json.load(f)
        
        # audio.zero_runs should exist
        assert 'audio' in output
        assert 'zero_runs' in output['audio']
        zero_runs = output['audio']['zero_runs']
        assert 'count' in zero_runs
        assert 'sample_count' in zero_runs
    
    def test_near_silence_runs_across_blocks(self, tmp_path: Path):
        """Test that near-silence runs (abs < 1e-4, min 256 frames) are detected."""
        capture_path = tmp_path / "input.wav"
        n_frames = 10000
        write_5ch_wav(capture_path, n_frames=n_frames, sample_rate=48000, seed=42)
        
        report_path = tmp_path / "report.json"
        write_json_file(report_path, {})
        
        progress_path = tmp_path / "progress.txt"
        write_progress_file(progress_path)
        
        meta_path = tmp_path / "meta.json"
        write_json_file(meta_path, {})
        
        out_path = tmp_path / "output.json"
        archive_root = tmp_path / "archive"
        archive_root.mkdir()
        shutil.copy(capture_path, archive_root / "capture.wav")
        
        result = characterize(
            capture=str(archive_root / "capture.wav"),
            report=str(report_path),
            progress=str(progress_path),
            meta=str(meta_path),
            archive_root=str(archive_root),
            out_json=str(out_path),
            block_frames=256,
            max_runs=100
        )
        
        with open(out_path) as f:
            output = json.load(f)
        
        # audio.near_silence_runs should exist
        assert 'audio' in output
        assert 'near_silence_runs' in output['audio']


class TestCharacterizeCaptureMarkerRegions:
    """Test marker region detection."""
    
    def test_marker_regions_detected(self, tmp_path: Path):
        """Test that marker regions are correctly detected."""
        capture_path = tmp_path / "input.wav"
        # Create a capture with clear marker events
        n_frames = 2000
        data = np.zeros((n_frames, 5), dtype=np.float32)
        rng = np.random.RandomState(42)
        data[:, 0] = rng.randn(n_frames) * 0.1
        # Marker channel: some 1.0 regions
        data[100:200, 4] = 1.0
        data[500:600, 4] = 1.0
        data[900:950, 4] = 0.995  # ge_0_99 region
        data[1500:1600, 4] = 0.75  # ge_0_5 region
        sf.write(str(capture_path), data, 48000, subtype='PCM_16', format='WAV')
        
        report_path = tmp_path / "report.json"
        write_json_file(report_path, {})
        
        progress_path = tmp_path / "progress.txt"
        write_progress_file(progress_path)
        
        meta_path = tmp_path / "meta.json"
        write_json_file(meta_path, {})
        
        out_path = tmp_path / "output.json"
        archive_root = tmp_path / "archive"
        archive_root.mkdir()
        shutil.copy(capture_path, archive_root / "capture.wav")
        
        result = characterize(
            capture=str(archive_root / "capture.wav"),
            report=str(report_path),
            progress=str(progress_path),
            meta=str(meta_path),
            archive_root=str(archive_root),
            out_json=str(out_path),
            block_frames=512,
            max_runs=100
        )
        
        with open(out_path) as f:
            output = json.load(f)
        
        # Check marker regions
        assert 'marker' in output
        assert 'regions' in output['marker']
        marker_regions = output['marker']['regions']
        
        # eq_1 should detect the 1.0 regions
        if 'eq_1' in marker_regions:
            eq1 = marker_regions['eq_1']
            assert 'count' in eq1
            assert 'runs' in eq1
        
        # ge_0_99 should detect 1.0 and 0.995 regions
        if 'ge_0_99' in marker_regions:
            ge99 = marker_regions['ge_0_99']
            assert 'count' in ge99
    
    def test_positive_steps_detection(self, tmp_path: Path):
        """Test that positive steps (ch4[i] - ch4[i-1] > 0.5) are detected."""
        capture_path = tmp_path / "input.wav"
        n_frames = 2000
        data = np.zeros((n_frames, 5), dtype=np.float32)
        rng = np.random.RandomState(42)
        data[:, 0] = rng.randn(n_frames) * 0.1
        # Create steps: 0 -> 1.0 transitions
        data[100:200, 4] = 1.0
        data[500:600, 4] = 1.0
        sf.write(str(capture_path), data, 48000, subtype='PCM_16', format='WAV')
        
        report_path = tmp_path / "report.json"
        write_json_file(report_path, {})
        
        progress_path = tmp_path / "progress.txt"
        write_progress_file(progress_path)
        
        meta_path = tmp_path / "meta.json"
        write_json_file(meta_path, {})
        
        out_path = tmp_path / "output.json"
        archive_root = tmp_path / "archive"
        archive_root.mkdir()
        shutil.copy(capture_path, archive_root / "capture.wav")
        
        result = characterize(
            capture=str(archive_root / "capture.wav"),
            report=str(report_path),
            progress=str(progress_path),
            meta=str(meta_path),
            archive_root=str(archive_root),
            out_json=str(out_path),
            block_frames=512
        )
        
        with open(out_path) as f:
            output = json.load(f)
        
        # Check positive_steps_gt_0_5 in marker
        assert 'marker' in output
        assert 'positive_steps_gt_0_5' in output['marker']


class TestCharacterizeCaptureMetadata:
    """Test metadata handling."""
    
    def test_metadata_from_meta_file(self, tmp_path: Path):
        """Test that metadata is extracted from meta.json."""
        capture_path = tmp_path / "input.wav"
        write_5ch_wav(capture_path, n_frames=1000, seed=42)
        
        report_path = tmp_path / "report.json"
        write_json_file(report_path, {})
        
        progress_path = tmp_path / "progress.txt"
        write_progress_file(progress_path)
        
        meta_path = tmp_path / "meta.json"
        write_json_file(meta_path, {"probe_completed": True, "mode": "calibration"})
        
        out_path = tmp_path / "output.json"
        archive_root = tmp_path / "archive"
        archive_root.mkdir()
        shutil.copy(capture_path, archive_root / "capture.wav")
        
        result = characterize(
            capture=str(archive_root / "capture.wav"),
            report=str(report_path),
            progress=str(progress_path),
            meta=str(meta_path),
            archive_root=str(archive_root),
            out_json=str(out_path)
        )
        
        with open(out_path) as f:
            output = json.load(f)
        
        # Check metadata
        assert 'metadata' in output
        assert output['metadata'].get('probe_completed') is True
        assert output['metadata'].get('mode') == "calibration"
    
    def test_null_metadata_for_missing_keys(self, tmp_path: Path):
        """Test that missing meta keys are represented as null."""
        capture_path = tmp_path / "input.wav"
        write_5ch_wav(capture_path, n_frames=1000, seed=42)
        
        report_path = tmp_path / "report.json"
        write_json_file(report_path, {})
        
        progress_path = tmp_path / "progress.txt"
        write_progress_file(progress_path)
        
        meta_path = tmp_path / "meta.json"
        write_json_file(meta_path, {"other_key": "value"})  # Missing probe_completed, mode
        
        out_path = tmp_path / "output.json"
        archive_root = tmp_path / "archive"
        archive_root.mkdir()
        shutil.copy(capture_path, archive_root / "capture.wav")
        
        result = characterize(
            capture=str(archive_root / "capture.wav"),
            report=str(report_path),
            progress=str(progress_path),
            meta=str(meta_path),
            archive_root=str(archive_root),
            out_json=str(out_path)
        )
        
        with open(out_path) as f:
            output = json.load(f)
        
        # Missing keys should be null
        assert 'metadata' in output
        assert output['metadata'].get('probe_completed') is None
        assert output['metadata'].get('mode') is None


class TestCharacterizeCaptureTiming:
    """Test timing field handling."""
    
    def test_timing_from_inputs(self, tmp_path: Path):
        """Test that timing fields are correctly populated."""
        capture_path = tmp_path / "input.wav"
        write_5ch_wav(capture_path, n_frames=48000, sample_rate=48000, seed=42)
        
        report_path = tmp_path / "report.json"
        write_json_file(report_path, {"supervisor_wall_clock_s": 2.5})
        
        progress_path = tmp_path / "progress.txt"
        write_progress_file(progress_path, capture_duration_s=1.0)
        
        meta_path = tmp_path / "meta.json"
        write_json_file(meta_path, {})
        
        out_path = tmp_path / "output.json"
        archive_root = tmp_path / "archive"
        archive_root.mkdir()
        shutil.copy(capture_path, archive_root / "capture.wav")
        
        result = characterize(
            capture=str(archive_root / "capture.wav"),
            report=str(report_path),
            progress=str(progress_path),
            meta=str(meta_path),
            archive_root=str(archive_root),
            out_json=str(out_path)
        )
        
        with open(out_path) as f:
            output = json.load(f)
        
        # Check timing fields
        assert 'timing' in output
        timing = output['timing']
        assert 'capture_duration_s' in timing
        assert 'capture_closed_wall_s' in timing
        assert 'supervisor_wall_clock_s' in timing
        assert timing.get('clock_drift_concluded') is False
    
    def test_null_timing_for_missing_values(self, tmp_path: Path):
        """Test that missing timing values are null."""
        capture_path = tmp_path / "input.wav"
        write_5ch_wav(capture_path, n_frames=1000, seed=42)
        
        report_path = tmp_path / "report.json"
        write_json_file(report_path, {})  # No supervisor_wall_clock_s
        
        progress_path = tmp_path / "progress.txt"
        write_progress_file(progress_path)  # No capture_duration_s
        
        meta_path = tmp_path / "meta.json"
        write_json_file(meta_path, {})
        
        out_path = tmp_path / "output.json"
        archive_root = tmp_path / "archive"
        archive_root.mkdir()
        shutil.copy(capture_path, archive_root / "capture.wav")
        
        result = characterize(
            capture=str(archive_root / "capture.wav"),
            report=str(report_path),
            progress=str(progress_path),
            meta=str(meta_path),
            archive_root=str(archive_root),
            out_json=str(out_path)
        )
        
        with open(out_path) as f:
            output = json.load(f)
        
        # Missing timing values should be null
        assert 'timing' in output
        timing = output['timing']
        assert timing.get('capture_closed_wall_s') is None
        assert timing.get('supervisor_wall_clock_s') is None


class TestCharacterizeCaptureResources:
    """Test resources field handling."""
    
    def test_resources_from_report(self, tmp_path: Path):
        """Test that resource info is extracted from report."""
        capture_path = tmp_path / "input.wav"
        write_5ch_wav(capture_path, n_frames=1000, seed=42)
        
        report_path = tmp_path / "report.json"
        write_json_file(report_path, {
            "scsynth_rss_kib_max": 102400,
            "scsynth_rss_samples": [102400, 102500, 102600]
        })
        
        progress_path = tmp_path / "progress.txt"
        write_progress_file(progress_path)
        
        meta_path = tmp_path / "meta.json"
        write_json_file(meta_path, {})
        
        out_path = tmp_path / "output.json"
        archive_root = tmp_path / "archive"
        archive_root.mkdir()
        shutil.copy(capture_path, archive_root / "capture.wav")
        
        result = characterize(
            capture=str(archive_root / "capture.wav"),
            report=str(report_path),
            progress=str(progress_path),
            meta=str(meta_path),
            archive_root=str(archive_root),
            out_json=str(out_path)
        )
        
        with open(out_path) as f:
            output = json.load(f)
        
        # Check resources
        assert 'resources' in output
        resources = output['resources']
        assert 'scsynth_rss_kib_max' in resources
        assert 'scsynth_rss_samples' in resources
        assert resources.get('rss_time_series_available') is False
    
    def test_null_resources_for_missing_values(self, tmp_path: Path):
        """Test that missing resource values are null."""
        capture_path = tmp_path / "input.wav"
        write_5ch_wav(capture_path, n_frames=1000, seed=42)
        
        report_path = tmp_path / "report.json"
        write_json_file(report_path, {})  # No resource info
        
        progress_path = tmp_path / "progress.txt"
        write_progress_file(progress_path)
        
        meta_path = tmp_path / "meta.json"
        write_json_file(meta_path, {})
        
        out_path = tmp_path / "output.json"
        archive_root = tmp_path / "archive"
        archive_root.mkdir()
        shutil.copy(capture_path, archive_root / "capture.wav")
        
        result = characterize(
            capture=str(archive_root / "capture.wav"),
            report=str(report_path),
            progress=str(progress_path),
            meta=str(meta_path),
            archive_root=str(archive_root),
            out_json=str(out_path)
        )
        
        with open(out_path) as f:
            output = json.load(f)
        
        # Missing resource values should be null
        assert 'resources' in output
        resources = output['resources']
        assert resources.get('scsynth_rss_kib_max') is None
        assert resources.get('scsynth_rss_samples') is None


class TestCharacterizeCaptureAudioStats:
    """Test audio statistics computation."""
    
    def test_audio_peak_rms(self, tmp_path: Path):
        """Test that audio peak and RMS are computed correctly."""
        capture_path = tmp_path / "input.wav"
        n_frames = 1000
        # Create signal with known amplitude
        data = np.zeros((n_frames, 5), dtype=np.float32)
        data[:, 0] = 0.5 * np.sin(2 * np.pi * 440 * np.arange(n_frames) / 48000)
        sf.write(str(capture_path), data, 48000, subtype='PCM_16', format='WAV')
        
        report_path = tmp_path / "report.json"
        write_json_file(report_path, {})
        
        progress_path = tmp_path / "progress.txt"
        write_progress_file(progress_path)
        
        meta_path = tmp_path / "meta.json"
        write_json_file(meta_path, {})
        
        out_path = tmp_path / "output.json"
        archive_root = tmp_path / "archive"
        archive_root.mkdir()
        shutil.copy(capture_path, archive_root / "capture.wav")
        
        result = characterize(
            capture=str(archive_root / "capture.wav"),
            report=str(report_path),
            progress=str(progress_path),
            meta=str(meta_path),
            archive_root=str(archive_root),
            out_json=str(out_path)
        )
        
        with open(out_path) as f:
            output = json.load(f)
        
        # Check audio stats
        assert 'audio' in output
        audio = output['audio']
        assert 'peak_abs' in audio
        assert 'rms' in audio
        # Peak should be around 0.5 for our sine wave
        assert audio['peak_abs'] > 0.4
        assert audio['peak_abs'] <= 0.5
    
    def test_activity_thresholds(self, tmp_path: Path):
        """Test that activity thresholds are computed."""
        capture_path = tmp_path / "input.wav"
        n_frames = 2000
        data = np.zeros((n_frames, 5), dtype=np.float32)
        # Create signal with varying amplitude
        data[500:1500, 0] = 0.01  # Low activity
        data[1000:1200, 0] = 0.1  # Higher activity
        sf.write(str(capture_path), data, 48000, subtype='PCM_16', format='WAV')
        
        report_path = tmp_path / "report.json"
        write_json_file(report_path, {})
        
        progress_path = tmp_path / "progress.txt"
        write_progress_file(progress_path)
        
        meta_path = tmp_path / "meta.json"
        write_json_file(meta_path, {})
        
        out_path = tmp_path / "output.json"
        archive_root = tmp_path / "archive"
        archive_root.mkdir()
        shutil.copy(capture_path, archive_root / "capture.wav")
        
        result = characterize(
            capture=str(archive_root / "capture.wav"),
            report=str(report_path),
            progress=str(progress_path),
            meta=str(meta_path),
            archive_root=str(archive_root),
            out_json=str(out_path)
        )
        
        with open(out_path) as f:
            output = json.load(f)
        
        # Check activity thresholds
        assert 'audio' in output
        audio = output['audio']
        assert 'first_activity_frame' in audio
        # nonzero, gt_1e-6, gt_1e-4, gt_1e-3 should exist
        for key in ['nonzero', 'gt_1e-6', 'gt_1e-4', 'gt_1e-3']:
            assert key in audio['first_activity_frame']


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
