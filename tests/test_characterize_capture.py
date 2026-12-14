#!/usr/bin/env python3
"""Test suite for scripts.forestpad_stability.characterize_capture.

Test offline capture characterization according to FORESTPAD_CHARACTERIZATION_SPEC.md.
Uses generated small WAVs in pytest temporary directories.

No JACK, playback, training, or coupling checks.

Key requirements per spec:
- Interface: characterize(capture, report, progress, meta, *, block_frames=262144, max_runs=100) -> dict
- CLI only: --capture, --report, --progress, --meta, --archive-root, --out-json
- WAV: FLOAT format to preserve exact values (1.0, NaN, Inf)
- Progress: capture_closed_wall=<float>
- Report: scsynth_rss_samples as integer
- Runs: zero (min 1), near-silence (min 256, < 1e-4)
- Deterministic JSON output, no partial writes on failure
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.forestpad_stability.characterize_capture import characterize


def write_json_file(path: Path, data: dict) -> None:
    """Write JSON file with deterministic output."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as f:
        json.dump(data, f, sort_keys=True)


def sha256_path(path: Path) -> str:
    """Return SHA-256 hex digest of file content."""
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        h.update(f.read())
    return h.hexdigest()


def write_float_wav(path: Path, data: np.ndarray, sample_rate: int = 48000) -> None:
    """Write a FLOAT format WAV file (not PCM_16) to preserve exact values."""
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), data, sample_rate, format='WAV', subtype='FLOAT')


def write_progress_file(path: Path, capture_duration_s: float | None = None,
                        capture_closed_wall_s: float | None = None) -> None:
    """Write progress file with capture_closed_wall=<float> format."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    if capture_duration_s is not None:
        lines.append(f"capture_duration_s: {capture_duration_s}")
    if capture_closed_wall_s is not None:
        lines.append(f"capture_closed_wall: {capture_closed_wall_s}")
    with open(path, 'w') as f:
        f.write('\n'.join(lines))


def write_report_file(path: Path, supervisor_wall_clock_s: float | None = None,
                      scsynth_rss_kib_max: float | None = None,
                      scsynth_rss_samples: int | None = None) -> None:
    """Write report file with resources as integers."""
    path.parent.mkdir(parents=True, exist_ok=True)
    report = {}
    if supervisor_wall_clock_s is not None:
        report['supervisor_wall_clock_s'] = supervisor_wall_clock_s
    if scsynth_rss_kib_max is not None:
        report['scsynth_rss_kib_max'] = scsynth_rss_kib_max
    if scsynth_rss_samples is not None:
        report['scsynth_rss_samples'] = scsynth_rss_samples
    with open(path, 'w') as f:
        json.dump(report, f, sort_keys=True)


def make_5ch_data(n_frames: int, seed: int = 42,
                  ch0_amplitude: float = 0.1,
                  marker_values: list[tuple[int, int, float]] | None = None) -> np.ndarray:
    """Create 5-channel data with optional marker regions."""
    data = np.zeros((n_frames, 5), dtype=np.float32)
    rng = np.random.RandomState(seed)

    # ch0: audio (primary)
    data[:, 0] = rng.randn(n_frames) * ch0_amplitude

    # ch1-3: sensor data
    data[:, 1] = rng.randn(n_frames) * 0.05
    data[:, 2] = rng.randn(n_frames) * 0.02
    data[:, 3] = 0.0

    # ch4: marker
    if marker_values:
        for start, end, val in marker_values:
            data[start:end, 4] = val

    return data


class TestCharacterizeCaptureInterface:
    """Test the characterize function interface with correct signature."""

    def test_basic_call_with_minimal_files(self, tmp_path: Path):
        """Test basic characterize call with minimal valid inputs."""
        capture_path = tmp_path / "input.wav"
        data = make_5ch_data(1000, seed=42)
        write_float_wav(capture_path, data, sample_rate=48000)

        report_path = tmp_path / "report.json"
        write_report_file(report_path)

        progress_path = tmp_path / "progress.txt"
        write_progress_file(progress_path, capture_duration_s=0.0208)

        meta_path = tmp_path / "meta.json"
        write_json_file(meta_path, {"probe_completed": True, "mode": "normal"})

        out_path = tmp_path / "output.json"

        # Interface: characterize(capture, report, progress, meta, *, block_frames, max_runs)
        result = characterize(
            capture=str(capture_path),
            report=str(report_path),
            progress=str(progress_path),
            meta=str(meta_path),
            block_frames=262144,
            max_runs=100
        )

        assert result is not None
        assert out_path.exists()
        with open(out_path) as f:
            output = json.load(f)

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
        capture_path = tmp_path / "empty.wav"
        capture_path.parent.mkdir(parents=True, exist_ok=True)
        # Write 0-frame WAV using float format
        sf.write(str(capture_path), np.zeros((0, 5), dtype=np.float32), 48000,
                 format='WAV', subtype='FLOAT')

        report_path = tmp_path / "report.json"
        write_report_file(report_path)

        progress_path = tmp_path / "progress.txt"
        write_progress_file(progress_path)

        meta_path = tmp_path / "meta.json"
        write_json_file(meta_path, {})

        out_path = tmp_path / "output.json"

        with pytest.raises(ValueError, match="zero"):
            characterize(
                capture=str(capture_path),
                report=str(report_path),
                progress=str(progress_path),
                meta=str(meta_path),
                block_frames=262144,
                max_runs=100
            )

    def test_nonfive_channels_raises_value_error(self, tmp_path: Path):
        """Test that non-5 channels raises ValueError."""
        capture_path = tmp_path / "1ch.wav"
        capture_path.parent.mkdir(parents=True, exist_ok=True)

        # Write 1-channel WAV
        data = np.random.RandomState(42).randn(100, 1).astype(np.float32)
        sf.write(str(capture_path), data, 48000, format='WAV', subtype='FLOAT')

        report_path = tmp_path / "report.json"
        write_report_file(report_path)

        progress_path = tmp_path / "progress.txt"
        write_progress_file(progress_path)

        meta_path = tmp_path / "meta.json"
        write_json_file(meta_path, {})

        out_path = tmp_path / "output.json"

        with pytest.raises(ValueError, match="channel"):
            characterize(
                capture=str(capture_path),
                report=str(report_path),
                progress=str(progress_path),
                meta=str(meta_path),
                block_frames=262144,
                max_runs=100
            )

    def test_nonfinite_samples_raises_value_error(self, tmp_path: Path):
        """Test that nonfinite samples (inf, nan) raise ValueError."""
        capture_path = tmp_path / "nonfinite.wav"
        capture_path.parent.mkdir(parents=True, exist_ok=True)

        # Write WAV with inf value
        data = np.random.RandomState(42).randn(100, 5).astype(np.float32)
        data[50, 0] = np.inf
        sf.write(str(capture_path), data, 48000, format='WAV', subtype='FLOAT')

        report_path = tmp_path / "report.json"
        write_report_file(report_path)

        progress_path = tmp_path / "progress.txt"
        write_progress_file(progress_path)

        meta_path = tmp_path / "meta.json"
        write_json_file(meta_path, {})

        out_path = tmp_path / "output.json"

        with pytest.raises(ValueError, match="nonfinite"):
            characterize(
                capture=str(capture_path),
                report=str(report_path),
                progress=str(progress_path),
                meta=str(meta_path),
                block_frames=262144,
                max_runs=100
            )

    def test_nan_samples_raises_value_error(self, tmp_path: Path):
        """Test that NaN samples raise ValueError."""
        capture_path = tmp_path / "nan.wav"
        capture_path.parent.mkdir(parents=True, exist_ok=True)

        # Write WAV with nan value
        data = np.random.RandomState(42).randn(100, 5).astype(np.float32)
        data[50, 0] = np.nan
        sf.write(str(capture_path), data, 48000, format='WAV', subtype='FLOAT')

        report_path = tmp_path / "report.json"
        write_report_file(report_path)

        progress_path = tmp_path / "progress.txt"
        write_progress_file(progress_path)

        meta_path = tmp_path / "meta.json"
        write_json_file(meta_path, {})

        out_path = tmp_path / "output.json"

        with pytest.raises(ValueError, match="nonfinite"):
            characterize(
                capture=str(capture_path),
                report=str(report_path),
                progress=str(progress_path),
                meta=str(meta_path),
                block_frames=262144,
                max_runs=100
            )

    def test_zero_block_frames_raises_value_error(self, tmp_path: Path):
        """Test that block_frames=0 raises ValueError."""
        capture_path = tmp_path / "input.wav"
        data = make_5ch_data(1000, seed=42)
        write_float_wav(capture_path, data, sample_rate=48000)

        report_path = tmp_path / "report.json"
        write_report_file(report_path)

        progress_path = tmp_path / "progress.txt"
        write_progress_file(progress_path)

        meta_path = tmp_path / "meta.json"
        write_json_file(meta_path, {})

        out_path = tmp_path / "output.json"

        with pytest.raises(ValueError, match="block_frames"):
            characterize(
                capture=str(capture_path),
                report=str(report_path),
                progress=str(progress_path),
                meta=str(meta_path),
                block_frames=0,
                max_runs=100
            )

    def test_negative_max_runs_raises_value_error(self, tmp_path: Path):
        """Test that max_runs < 0 raises ValueError."""
        capture_path = tmp_path / "input.wav"
        data = make_5ch_data(1000, seed=42)
        write_float_wav(capture_path, data, sample_rate=48000)

        report_path = tmp_path / "report.json"
        write_report_file(report_path)

        progress_path = tmp_path / "progress.txt"
        write_progress_file(progress_path)

        meta_path = tmp_path / "meta.json"
        write_json_file(meta_path, {})

        out_path = tmp_path / "output.json"

        with pytest.raises(ValueError, match="max_runs"):
            characterize(
                capture=str(capture_path),
                report=str(report_path),
                progress=str(progress_path),
                meta=str(meta_path),
                block_frames=262144,
                max_runs=-1
            )

    def test_negative_block_frames_raises_value_error(self, tmp_path: Path):
        """Test that block_frames < 0 raises ValueError."""
        capture_path = tmp_path / "input.wav"
        data = make_5ch_data(1000, seed=42)
        write_float_wav(capture_path, data, sample_rate=48000)

        report_path = tmp_path / "report.json"
        write_report_file(report_path)

        progress_path = tmp_path / "progress.txt"
        write_progress_file(progress_path)

        meta_path = tmp_path / "meta.json"
        write_json_file(meta_path, {})

        out_path = tmp_path / "output.json"

        with pytest.raises(ValueError, match="block_frames"):
            characterize(
                capture=str(capture_path),
                report=str(report_path),
                progress=str(progress_path),
                meta=str(meta_path),
                block_frames=-100,
                max_runs=100
            )


class TestCharacterizeCaptureStreaming:
    """Test streaming boundary handling."""

    def test_streaming_with_small_block_frames(self, tmp_path: Path):
        """Test that streaming works correctly with small block_frames."""
        capture_path = tmp_path / "input.wav"
        data = make_5ch_data(10000, seed=42)
        write_float_wav(capture_path, data, sample_rate=48000)

        report_path = tmp_path / "report.json"
        write_report_file(report_path, supervisor_wall_clock_s=1.5)

        progress_path = tmp_path / "progress.txt"
        write_progress_file(progress_path, capture_duration_s=0.208)

        meta_path = tmp_path / "meta.json"
        write_json_file(meta_path, {"probe_completed": True, "mode": "test"})

        out_path = tmp_path / "output.json"

        # Use small block_frames to force multiple streaming passes
        result = characterize(
            capture=str(capture_path),
            report=str(report_path),
            progress=str(progress_path),
            meta=str(meta_path),
            block_frames=256,
            max_runs=100
        )

        assert result is not None
        assert out_path.exists()
        with open(out_path) as f:
            output = json.load(f)

        assert 'schema_version' in output
        assert 'audio' in output
        assert 'marker' in output

    def test_run_truncation_with_max_runs(self, tmp_path: Path):
        """Test that run counting respects max_runs and sets truncated flag."""
        capture_path = tmp_path / "input.wav"
        data = make_5ch_data(10000, seed=42)
        write_float_wav(capture_path, data, sample_rate=48000)

        report_path = tmp_path / "report.json"
        write_report_file(report_path)

        progress_path = tmp_path / "progress.txt"
        write_progress_file(progress_path)

        meta_path = tmp_path / "meta.json"
        write_json_file(meta_path, {})

        out_path = tmp_path / "output.json"

        # Force very low max_runs to trigger truncation
        result = characterize(
            capture=str(capture_path),
            report=str(report_path),
            progress=str(progress_path),
            meta=str(meta_path),
            block_frames=256,
            max_runs=2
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


class TestCharacterizeCaptureDeterministicOutput:
    """Test deterministic JSON output."""

    def test_deterministic_output_same_inputs(self, tmp_path: Path):
        """Test that same inputs produce identical output JSON."""
        capture_path = tmp_path / "input.wav"
        data = make_5ch_data(1000, seed=42)
        write_float_wav(capture_path, data, sample_rate=48000)

        report_path = tmp_path / "report.json"
        write_report_file(report_path, supervisor_wall_clock_s=1.5)

        progress_path = tmp_path / "progress.txt"
        write_progress_file(progress_path, capture_duration_s=0.0208)

        meta_path = tmp_path / "meta.json"
        write_json_file(meta_path, {"probe_completed": True, "mode": "test"})

        out_path1 = tmp_path / "output1.json"
        out_path2 = tmp_path / "output2.json"

        # Run twice
        characterize(
            capture=str(capture_path),
            report=str(report_path),
            progress=str(progress_path),
            meta=str(meta_path),
            block_frames=256,
            max_runs=100
        )
        result1 = sha256_path(out_path1)

        characterize(
            capture=str(capture_path),
            report=str(report_path),
            progress=str(progress_path),
            meta=str(meta_path),
            block_frames=256,
            max_runs=100
        )
        result2 = sha256_path(out_path2)

        assert result1 == result2, "Output JSON should be deterministic"


class TestCharacterizeCaptureRunBoundaries:
    """Test run boundary preservation across blocks."""

    def test_zero_runs_across_blocks(self, tmp_path: Path):
        """Test that zero runs are correctly detected across block boundaries."""
        capture_path = tmp_path / "input.wav"
        n_frames = 10000
        data = make_5ch_data(n_frames, seed=42)
        # Add a zero region at boundary
        data[500:1000, 0] = 0.0
        write_float_wav(capture_path, data, sample_rate=48000)

        report_path = tmp_path / "report.json"
        write_report_file(report_path)

        progress_path = tmp_path / "progress.txt"
        write_progress_file(progress_path)

        meta_path = tmp_path / "meta.json"
        write_json_file(meta_path, {})

        out_path = tmp_path / "output.json"

        result = characterize(
            capture=str(capture_path),
            report=str(report_path),
            progress=str(progress_path),
            meta=str(meta_path),
            block_frames=256,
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

    def test_near_silence_runs_min_256_frames(self, tmp_path: Path):
        """Test that near-silence runs require >= 256 frames."""
        capture_path = tmp_path / "input.wav"
        n_frames = 10000
        data = make_5ch_data(n_frames, seed=42, ch0_amplitude=0.0)

        # Create a 255-frame near-silence run (should be excluded)
        data[500:755, 0] = 1e-5  # < 1e-4 but < 256 frames

        # Create a 256-frame near-silence run (should be included)
        data[1000:1256, 0] = 1e-5  # < 1e-4 and >= 256 frames

        write_float_wav(capture_path, data, sample_rate=48000)

        report_path = tmp_path / "report.json"
        write_report_file(report_path)

        progress_path = tmp_path / "progress.txt"
        write_progress_file(progress_path)

        meta_path = tmp_path / "meta.json"
        write_json_file(meta_path, {})

        out_path = tmp_path / "output.json"

        result = characterize(
            capture=str(capture_path),
            report=str(report_path),
            progress=str(progress_path),
            meta=str(meta_path),
            block_frames=256,
            max_runs=100
        )

        with open(out_path) as f:
            output = json.load(f)

        # near_silence_runs should have exactly 1 run (the 256-frame one)
        assert 'audio' in output
        assert 'near_silence_runs' in output['audio']
        ns_runs = output['audio']['near_silence_runs']
        assert ns_runs['count'] == 1, f"Expected 1 near-silence run, got {ns_runs['count']}"
        # 255-frame run should be excluded
        # Verify the included run is at least 256 frames
        total_ns_frames = sum(r['end'] - r['start'] for r in ns_runs['runs'])
        assert total_ns_frames >= 256

    def test_near_silence_run_255_frames_excluded(self, tmp_path: Path):
        """Test that a 255-frame near-silence run is excluded."""
        capture_path = tmp_path / "input.wav"
        n_frames = 10000
        data = make_5ch_data(n_frames, seed=42, ch0_amplitude=0.0)

        # Only a 255-frame near-silence run
        data[500:755, 0] = 1e-5  # < 1e-4 and < 256 frames

        write_float_wav(capture_path, data, sample_rate=48000)

        report_path = tmp_path / "report.json"
        write_report_file(report_path)

        progress_path = tmp_path / "progress.txt"
        write_progress_file(progress_path)

        meta_path = tmp_path / "meta.json"
        write_json_file(meta_path, {})

        out_path = tmp_path / "output.json"

        result = characterize(
            capture=str(capture_path),
            report=str(report_path),
            progress=str(progress_path),
            meta=str(meta_path),
            block_frames=256,
            max_runs=100
        )

        with open(out_path) as f:
            output = json.load(f)

        # near_silence_runs should have 0 runs since 255 < 256
        assert 'audio' in output
        assert 'near_silence_runs' in output['audio']
        ns_runs = output['audio']['near_silence_runs']
        assert ns_runs['count'] == 0, f"Expected 0 near-silence runs for <256 frames, got {ns_runs['count']}"


class TestCharacterizeCaptureCrossBlockRuns:
    """Test cross-block run detection."""

    def test_cross_block_zero_run(self, tmp_path: Path):
        """Test that zero runs spanning block boundaries are merged."""
        capture_path = tmp_path / "input.wav"
        n_frames = 1024  # Exactly 4 blocks of 256
        data = make_5ch_data(n_frames, seed=42, ch0_amplitude=0.0)

        # Create a zero run that spans multiple blocks (100 frames at block boundary)
        # Blocks: 0-255, 256-511, 512-767, 768-1023
        # Put zero from 240 to 300 (spans blocks 0 and 1)
        data[240:300, 0] = 0.0

        write_float_wav(capture_path, data, sample_rate=48000)

        report_path = tmp_path / "report.json"
        write_report_file(report_path)

        progress_path = tmp_path / "progress.txt"
        write_progress_file(progress_path)

        meta_path = tmp_path / "meta.json"
        write_json_file(meta_path, {})

        out_path = tmp_path / "output.json"

        result = characterize(
            capture=str(capture_path),
            report=str(report_path),
            progress=str(progress_path),
            meta=str(meta_path),
            block_frames=256,
            max_runs=100
        )

        with open(out_path) as f:
            output = json.load(f)

        # Should detect the 60-frame zero run
        assert 'audio' in output
        assert 'zero_runs' in output['audio']
        zero_runs = output['audio']['zero_runs']
        assert zero_runs['count'] >= 1, "Should detect the cross-block zero run"

    def test_cross_block_positive_marker_step(self, tmp_path: Path):
        """Test that positive marker steps (ch4[i] - ch4[i-1] > 0.5) are detected."""
        capture_path = tmp_path / "input.wav"
        n_frames = 1000
        data = make_5ch_data(n_frames, seed=42, ch0_amplitude=0.1)

        # Create a step at block boundary
        # Block 0: 0-255, Block 1: 256-511
        # Set marker to 0 at end of block 0, 1 at start of block 1
        data[254:256, 4] = [0.0, 1.0]  # Step at index 255 (255 - 254 = 1.0 > 0.5)

        write_float_wav(capture_path, data, sample_rate=48000)

        report_path = tmp_path / "report.json"
        write_report_file(report_path)

        progress_path = tmp_path / "progress.txt"
        write_progress_file(progress_path)

        meta_path = tmp_path / "meta.json"
        write_json_file(meta_path, {})

        out_path = tmp_path / "output.json"

        result = characterize(
            capture=str(capture_path),
            report=str(report_path),
            progress=str(progress_path),
            meta=str(meta_path),
            block_frames=256,
            max_runs=100
        )

        with open(out_path) as f:
            output = json.load(f)

        # positive_steps_gt_0_5 should detect the step
        assert 'marker' in output
        assert 'positive_steps_gt_0_5' in output['marker']
        steps = output['marker']['positive_steps_gt_0_5']
        assert steps > 0, "Should detect the cross-block positive marker step"


class TestCharacterizeCaptureMetadata:
    """Test metadata handling."""

    def test_metadata_from_meta_file(self, tmp_path: Path):
        """Test that metadata is extracted from meta.json."""
        capture_path = tmp_path / "input.wav"
        data = make_5ch_data(1000, seed=42)
        write_float_wav(capture_path, data, sample_rate=48000)

        report_path = tmp_path / "report.json"
        write_report_file(report_path)

        progress_path = tmp_path / "progress.txt"
        write_progress_file(progress_path)

        meta_path = tmp_path / "meta.json"
        write_json_file(meta_path, {"probe_completed": True, "mode": "calibration"})

        out_path = tmp_path / "output.json"

        result = characterize(
            capture=str(capture_path),
            report=str(report_path),
            progress=str(progress_path),
            meta=str(meta_path),
            block_frames=256,
            max_runs=100
        )

        with open(out_path) as f:
            output = json.load(f)

        assert 'metadata' in output
        assert output['metadata'].get('probe_completed') is True
        assert output['metadata'].get('mode') == "calibration"

    def test_null_metadata_for_missing_keys(self, tmp_path: Path):
        """Test that missing meta keys are represented as null."""
        capture_path = tmp_path / "input.wav"
        data = make_5ch_data(1000, seed=42)
        write_float_wav(capture_path, data, sample_rate=48000)

        report_path = tmp_path / "report.json"
        write_report_file(report_path)

        progress_path = tmp_path / "progress.txt"
        write_progress_file(progress_path)

        meta_path = tmp_path / "meta.json"
        write_json_file(meta_path, {"other_key": "value"})  # Missing probe_completed, mode

        out_path = tmp_path / "output.json"

        result = characterize(
            capture=str(capture_path),
            report=str(report_path),
            progress=str(progress_path),
            meta=str(meta_path),
            block_frames=256,
            max_runs=100
        )

        with open(out_path) as f:
            output = json.load(f)

        assert 'metadata' in output
        assert output['metadata'].get('probe_completed') is None
        assert output['metadata'].get('mode') is None

    def test_non_dict_meta_raises_error(self, tmp_path: Path):
        """Test that non-dict meta JSON raises error."""
        capture_path = tmp_path / "input.wav"
        data = make_5ch_data(1000, seed=42)
        write_float_wav(capture_path, data, sample_rate=48000)

        report_path = tmp_path / "report.json"
        write_report_file(report_path)

        progress_path = tmp_path / "progress.txt"
        write_progress_file(progress_path)

        meta_path = tmp_path / "meta.json"
        # Write a list instead of dict
        with open(meta_path, 'w') as f:
            json.dump(["not", "a", "dict"], f)

        out_path = tmp_path / "output.json"

        with pytest.raises((ValueError, TypeError, json.JSONDecodeError)):
            characterize(
                capture=str(capture_path),
                report=str(report_path),
                progress=str(progress_path),
                meta=str(meta_path),
                block_frames=256,
                max_runs=100
            )

    def test_malformed_meta_raises_error(self, tmp_path: Path):
        """Test that malformed meta JSON raises error."""
        capture_path = tmp_path / "input.wav"
        data = make_5ch_data(1000, seed=42)
        write_float_wav(capture_path, data, sample_rate=48000)

        report_path = tmp_path / "report.json"
        write_report_file(report_path)

        progress_path = tmp_path / "progress.txt"
        write_progress_file(progress_path)

        meta_path = tmp_path / "meta.json"
        with open(meta_path, 'w') as f:
            f.write("{invalid json")

        out_path = tmp_path / "output.json"

        with pytest.raises((ValueError, json.JSONDecodeError)):
            characterize(
                capture=str(capture_path),
                report=str(report_path),
                progress=str(progress_path),
                meta=str(meta_path),
                block_frames=262144,
                max_runs=100
            )


class TestCharacterizeCaptureTiming:
    """Test timing field handling."""

    def test_timing_from_inputs(self, tmp_path: Path):
        """Test that timing fields are correctly populated."""
        capture_path = tmp_path / "input.wav"
        data = make_5ch_data(48000, seed=42)
        write_float_wav(capture_path, data, sample_rate=48000)

        report_path = tmp_path / "report.json"
        write_report_file(report_path, supervisor_wall_clock_s=2.5)

        progress_path = tmp_path / "progress.txt"
        write_progress_file(progress_path, capture_duration_s=1.0)

        meta_path = tmp_path / "meta.json"
        write_json_file(meta_path, {})

        out_path = tmp_path / "output.json"

        result = characterize(
            capture=str(capture_path),
            report=str(report_path),
            progress=str(progress_path),
            meta=str(meta_path),
            block_frames=262144,
            max_runs=100
        )

        with open(out_path) as f:
            output = json.load(f)

        assert 'timing' in output
        timing = output['timing']
        assert 'capture_duration_s' in timing
        assert 'capture_closed_wall_s' in timing
        assert 'supervisor_wall_clock_s' in timing
        assert timing.get('clock_drift_concluded') is False

    def test_null_timing_for_missing_values(self, tmp_path: Path):
        """Test that missing timing values are null."""
        capture_path = tmp_path / "input.wav"
        data = make_5ch_data(1000, seed=42)
        write_float_wav(capture_path, data, sample_rate=48000)

        report_path = tmp_path / "report.json"
        write_report_file(report_path)  # No supervisor_wall_clock_s

        progress_path = tmp_path / "progress.txt"
        write_progress_file(progress_path)  # No capture_closed_wall_s

        meta_path = tmp_path / "meta.json"
        write_json_file(meta_path, {})

        out_path = tmp_path / "output.json"

        result = characterize(
            capture=str(capture_path),
            report=str(report_path),
            progress=str(progress_path),
            meta=str(meta_path),
            block_frames=262144,
            max_runs=100
        )

        with open(out_path) as f:
            output = json.load(f)

        assert 'timing' in output
        timing = output['timing']
        assert timing.get('capture_closed_wall_s') is None
        assert timing.get('supervisor_wall_clock_s') is None


class TestCharacterizeCaptureResources:
    """Test resources field handling."""

    def test_resources_from_report(self, tmp_path: Path):
        """Test that resource info is extracted from report."""
        capture_path = tmp_path / "input.wav"
        data = make_5ch_data(1000, seed=42)
        write_float_wav(capture_path, data, sample_rate=48000)

        report_path = tmp_path / "report.json"
        write_report_file(report_path, scsynth_rss_kib_max=102400,
                          scsynth_rss_samples=100)

        progress_path = tmp_path / "progress.txt"
        write_progress_file(progress_path)

        meta_path = tmp_path / "meta.json"
        write_json_file(meta_path, {})

        out_path = tmp_path / "output.json"

        result = characterize(
            capture=str(capture_path),
            report=str(report_path),
            progress=str(progress_path),
            meta=str(meta_path),
            block_frames=262144,
            max_runs=100
        )

        with open(out_path) as f:
            output = json.load(f)

        assert 'resources' in output
        resources = output['resources']
        assert 'scsynth_rss_kib_max' in resources
        assert 'scsynth_rss_samples' in resources
        assert resources.get('rss_time_series_available') is False
        assert resources['scsynth_rss_samples'] == 100  # Integer from report

    def test_null_resources_for_missing_values(self, tmp_path: Path):
        """Test that missing resource values are null."""
        capture_path = tmp_path / "input.wav"
        data = make_5ch_data(1000, seed=42)
        write_float_wav(capture_path, data, sample_rate=48000)

        report_path = tmp_path / "report.json"
        write_report_file(report_path)  # No resource info

        progress_path = tmp_path / "progress.txt"
        write_progress_file(progress_path)

        meta_path = tmp_path / "meta.json"
        write_json_file(meta_path, {})

        out_path = tmp_path / "output.json"

        result = characterize(
            capture=str(capture_path),
            report=str(report_path),
            progress=str(progress_path),
            meta=str(meta_path),
            block_frames=262144,
            max_runs=100
        )

        with open(out_path) as f:
            output = json.load(f)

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
        data = np.zeros((n_frames, 5), dtype=np.float32)
        data[:, 0] = 0.5 * np.sin(2 * np.pi * 440 * np.arange(n_frames) / 48000)
        sf.write(str(capture_path), data, 48000, format='WAV', subtype='FLOAT')

        report_path = tmp_path / "report.json"
        write_report_file(report_path)

        progress_path = tmp_path / "progress.txt"
        write_progress_file(progress_path)

        meta_path = tmp_path / "meta.json"
        write_json_file(meta_path, {})

        out_path = tmp_path / "output.json"

        result = characterize(
            capture=str(capture_path),
            report=str(report_path),
            progress=str(progress_path),
            meta=str(meta_path),
            block_frames=262144,
            max_runs=100
        )

        with open(out_path) as f:
            output = json.load(f)

        assert 'audio' in output
        audio = output['audio']
        assert 'peak_abs' in audio
        assert 'rms' in audio
        assert audio['peak_abs'] > 0.4
        assert audio['peak_abs'] <= 0.5

    def test_activity_thresholds(self, tmp_path: Path):
        """Test that activity thresholds are computed."""
        capture_path = tmp_path / "input.wav"
        n_frames = 2000
        data = np.zeros((n_frames, 5), dtype=np.float32)
        data[500:1500, 0] = 0.01
        data[1000:1200, 0] = 0.1
        sf.write(str(capture_path), data, 48000, format='WAV', subtype='FLOAT')

        report_path = tmp_path / "report.json"
        write_report_file(report_path)

        progress_path = tmp_path / "progress.txt"
        write_progress_file(progress_path)

        meta_path = tmp_path / "meta.json"
        write_json_file(meta_path, {})

        out_path = tmp_path / "output.json"

        result = characterize(
            capture=str(capture_path),
            report=str(report_path),
            progress=str(progress_path),
            meta=str(meta_path),
            block_frames=262144,
            max_runs=100
        )

        with open(out_path) as f:
            output = json.load(f)

        assert 'audio' in output
        audio = output['audio']
        assert 'first_activity_frame' in audio
        for key in ['nonzero', 'gt_1e-6', 'gt_1e-4', 'gt_1e-3']:
            assert key in audio['first_activity_frame']

    def test_negative_activity_frame(self, tmp_path: Path):
        """Test that negative activity (abs(ch0) <= 0) first frame is 0."""
        capture_path = tmp_path / "input.wav"
        n_frames = 1000
        data = np.zeros((n_frames, 5), dtype=np.float32)
        data[0, 0] = 0.0  # First sample is zero (negative activity)
        sf.write(str(capture_path), data, 48000, format='WAV', subtype='FLOAT')

        report_path = tmp_path / "report.json"
        write_report_file(report_path)

        progress_path = tmp_path / "progress.txt"
        write_progress_file(progress_path)

        meta_path = tmp_path / "meta.json"
        write_json_file(meta_path, {})

        out_path = tmp_path / "output.json"

        result = characterize(
            capture=str(capture_path),
            report=str(report_path),
            progress=str(progress_path),
            meta=str(meta_path),
            block_frames=262144,
            max_runs=100
        )

        with open(out_path) as f:
            output = json.load(f)

        # First sample is 0, so nonzero activity starts at 0
        assert 'audio' in output
        audio = output['audio']
        assert audio['first_activity_frame']['nonzero'] == 0


class TestCharacterizeCaptureMarkerRegions:
    """Test marker region detection."""

    def test_marker_regions_detected(self, tmp_path: Path):
        """Test that marker regions are correctly detected."""
        capture_path = tmp_path / "input.wav"
        n_frames = 2000
        data = make_5ch_data(n_frames, seed=42, ch0_amplitude=0.1)

        # Create marker regions
        data[100:200, 4] = 1.0  # eq_1 region
        data[500:600, 4] = 1.0  # eq_1 region
        data[900:950, 4] = 0.995  # ge_0_99 region
        data[1500:1600, 4] = 0.75  # ge_0_5 region

        sf.write(str(capture_path), data, 48000, format='WAV', subtype='FLOAT')

        report_path = tmp_path / "report.json"
        write_report_file(report_path)

        progress_path = tmp_path / "progress.txt"
        write_progress_file(progress_path)

        meta_path = tmp_path / "meta.json"
        write_json_file(meta_path, {})

        out_path = tmp_path / "output.json"

        result = characterize(
            capture=str(capture_path),
            report=str(report_path),
            progress=str(progress_path),
            meta=str(meta_path),
            block_frames=512,
            max_runs=100
        )

        with open(out_path) as f:
            output = json.load(f)

        assert 'marker' in output
        assert 'regions' in output['marker']
        marker_regions = output['marker']['regions']

        # eq_1 should detect the 1.0 regions
        if 'eq_1' in marker_regions:
            eq1 = marker_regions['eq_1']
            assert 'count' in eq1
            assert 'runs' in eq1
            assert eq1['count'] >= 2, f"Expected >=2 eq_1 regions, got {eq1['count']}"

    def test_positive_steps_detection(self, tmp_path: Path):
        """Test that positive steps (ch4[i] - ch4[i-1] > 0.5) are detected."""
        capture_path = tmp_path / "input.wav"
        n_frames = 2000
        data = make_5ch_data(n_frames, seed=42, ch0_amplitude=0.1)

        # Create steps: 0 -> 1.0 transitions
        data[100:200, 4] = 1.0
        data[500:600, 4] = 1.0

        sf.write(str(capture_path), data, 48000, format='WAV', subtype='FLOAT')

        report_path = tmp_path / "report.json"
        write_report_file(report_path)

        progress_path = tmp_path / "progress.txt"
        write_progress_file(progress_path)

        meta_path = tmp_path / "meta.json"
        write_json_file(meta_path, {})

        out_path = tmp_path / "output.json"

        result = characterize(
            capture=str(capture_path),
            report=str(report_path),
            progress=str(progress_path),
            meta=str(meta_path),
            block_frames=512,
            max_runs=100
        )

        with open(out_path) as f:
            output = json.load(f)

        assert 'marker' in output
        assert 'positive_steps_gt_0_5' in output['marker']

    def test_exact_marker_value_detection(self, tmp_path: Path):
        """Test exact 1.0 and 0.99 detection in marker regions."""
        capture_path = tmp_path / "input.wav"
        n_frames = 1000
        data = make_5ch_data(n_frames, seed=42, ch0_amplitude=0.1)

        # Exact values: 1.0, 0.99, 0.995, 0.5, 0.49, 0.0
        data[100:110, 4] = 1.0      # eq_1, ge_0_99, ge_0_5, nonzero
        data[200:210, 4] = 0.99     # NOT eq_1, ge_0_99, ge_0_5, nonzero
        data[300:310, 4] = 0.995    # NOT eq_1, ge_0_99, ge_0_5, nonzero
        data[400:410, 4] = 0.5      # NOT eq_1, NOT ge_0_99, ge_0_5, nonzero
        data[500:510, 4] = 0.49     # NOT eq_1, NOT ge_0_99, NOT ge_0_5, nonzero
        data[600:610, 4] = 0.0      # NOT any

        sf.write(str(capture_path), data, 48000, format='WAV', subtype='FLOAT')

        report_path = tmp_path / "report.json"
        write_report_file(report_path)

        progress_path = tmp_path / "progress.txt"
        write_progress_file(progress_path)

        meta_path = tmp_path / "meta.json"
        write_json_file(meta_path, {})

        out_path = tmp_path / "output.json"

        result = characterize(
            capture=str(capture_path),
            report=str(report_path),
            progress=str(progress_path),
            meta=str(meta_path),
            block_frames=256,
            max_runs=100
        )

        with open(out_path) as f:
            output = json.load(f)

        regions = output['marker']['regions']

        # eq_1: only exact 1.0 values (10 samples = 1 region)
        if 'eq_1' in regions:
            assert regions['eq_1']['count'] == 1

        # ge_0_99: 1.0, 0.99, 0.995 (30 samples = 1 contiguous region)
        if 'ge_0_99' in regions:
            assert regions['ge_0_99']['count'] == 1, f"ge_0_99 count: {regions['ge_0_99']['count']}"

        # ge_0_5: 1.0, 0.99, 0.995, 0.5 (40 samples = 1 contiguous region)
        if 'ge_0_5' in regions:
            assert regions['ge_0_5']['count'] == 1, f"ge_0_5 count: {regions['ge_0_5']['count']}"

        # nonzero: all non-zero values (40 samples)
        if 'nonzero' in regions:
            assert regions['nonzero']['count'] == 1, f"nonzero count: {regions['nonzero']['count']}"


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
