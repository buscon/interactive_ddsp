"""Offline, synthetic tests for the frozen characterization interface."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import soundfile as sf

from scripts.forestpad_stability.characterize_capture import characterize


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/forestpad_stability/characterize_capture.py"


@pytest.fixture
def inputs(tmp_path):
    root = tmp_path / "archive"
    root.mkdir()
    capture = root / "capture.wav"
    report = root / "report.json"
    progress = root / "progress.txt"
    meta = root / "meta.json"
    data = np.zeros((1024, 5), dtype=np.float32)
    data[:, 0] = 0.5
    sf.write(capture, data, 48000, subtype="FLOAT")
    report.write_text(json.dumps({"supervisor_wall_clock_s": 21.5,
                                  "scsynth_rss_kib_max": 296772,
                                  "scsynth_rss_samples": 272}))
    progress.write_text("capture_closed wall=18.032519406\n")
    meta.write_text(json.dumps({"probe_completed": True, "mode": "continuous"}))
    return capture, report, progress, meta, root


def write_audio(inputs, data):
    sf.write(inputs[0], data, 48000, subtype="FLOAT")


def analyze(inputs, **kwargs):
    return characterize(*inputs[:4], **kwargs)


def summary(count, sample_count, runs, truncated=False):
    return {"count": count, "sample_count": sample_count,
            "runs": [{"start": a, "end": b} for a, b in runs],
            "truncated": truncated}


def test_metadata_and_signal(inputs):
    result = analyze(inputs, block_frames=256)
    assert result["schema_version"] == 1
    assert result["descriptive_only"] is True
    assert result["runtime_pass_disabled"] is True
    cap = result["capture"]
    assert (cap["sample_rate"], cap["channels"], cap["frames"]) == (48000, 5, 1024)
    assert cap["duration_s"] == pytest.approx(1024 / 48000)
    assert (cap["format"], cap["subtype"], cap["all_finite"]) == ("WAV", "FLOAT", True)
    audio = result["audio"]
    assert audio["peak_abs"] == pytest.approx(0.5)
    assert audio["rms"] == pytest.approx(0.5)
    assert all(value == 0 for value in audio["first_activity_frame"].values())
    assert audio["zero_runs"] == summary(0, 0, [])
    assert audio["near_silence_runs"] == summary(0, 0, [])
    assert result["marker"]["peak"] == 0
    assert result["marker"]["positive_steps_gt_0_5"] == 0
    for region in result["marker"]["regions"].values():
        assert region == summary(0, 0, [])
    timing = result["timing"]
    assert timing["capture_duration_s"] == pytest.approx(1024 / 48000)
    assert timing["capture_closed_wall_s"] == pytest.approx(18.032519406)
    assert timing["supervisor_wall_clock_s"] == 21.5
    assert timing["clock_drift_concluded"] is False
    assert result["resources"] == {"scsynth_rss_kib_max": 296772,
                                   "scsynth_rss_samples": 272,
                                   "rss_time_series_available": False}
    assert result["metadata"] == {"probe_completed": True, "mode": "continuous"}


def test_missing_optional_metadata(inputs):
    inputs[1].write_text("{}")
    inputs[2].write_text("unrelated line\n")
    inputs[3].write_text("{}")
    result = analyze(inputs)
    assert result["timing"]["capture_closed_wall_s"] is None
    assert result["timing"]["supervisor_wall_clock_s"] is None
    assert result["resources"]["scsynth_rss_kib_max"] is None
    assert result["resources"]["scsynth_rss_samples"] is None
    assert result["metadata"] == {"probe_completed": None, "mode": None}


def test_audio_reads_are_bounded(inputs, monkeypatch):
    original = sf.SoundFile.read
    reads = []

    def bounded(self, frames=-1, *args, **kwargs):
        assert 0 < frames <= 128
        reads.append(frames)
        return original(self, frames, *args, **kwargs)

    monkeypatch.setattr(sf.SoundFile, "read", bounded)
    analyze(inputs, block_frames=128)
    assert reads


def test_negative_and_zero_activity(inputs):
    data = np.zeros((400, 5), dtype=np.float32)
    write_audio(inputs, data)
    activity = analyze(inputs)["audio"]["first_activity_frame"]
    assert activity == dict.fromkeys(("nonzero", "gt_1e-6", "gt_1e-4", "gt_1e-3"))
    data[10, 0] = -0.05
    write_audio(inputs, data)
    assert all(i == 10 for i in analyze(inputs)["audio"]["first_activity_frame"].values())


def test_runs_across_blocks_and_minimum(inputs):
    data = np.zeros((1600, 5), dtype=np.float32)
    data[:, 0] = 0.5
    data[200:456, 0] = 0.0  # 56 + 200 frames across the 256 boundary
    data[600:855, 0] = 0.00005  # 255, excluded
    data[1024:1280, 0] = 0.00005  # 256, included
    write_audio(inputs, data)
    audio = analyze(inputs, block_frames=256)["audio"]
    assert audio["zero_runs"] == summary(1, 256, [(200, 455)])
    assert audio["near_silence_runs"] == summary(2, 512, [(200, 455), (1024, 1279)])


def test_marker_definitions_and_step_boundary(inputs):
    data = np.zeros((600, 5), dtype=np.float32)
    data[:, 0] = 0.5
    data[256:260, 4] = [1.0, 0.995, 0.5, 0.1]
    write_audio(inputs, data)
    marker = analyze(inputs, block_frames=256)["marker"]
    assert marker["peak"] == 1
    assert marker["positive_steps_gt_0_5"] == 1
    assert marker["regions"] == {
        "eq_1": summary(1, 1, [(256, 256)]),
        "ge_0_99": summary(1, 2, [(256, 257)]),
        "ge_0_5": summary(1, 3, [(256, 258)]),
        "nonzero": summary(1, 4, [(256, 259)]),
    }


def test_truncation_counts_all_runs(inputs):
    data = np.zeros((24, 5), dtype=np.float32)
    data[:, 0] = 0.5
    data[[2, 5, 8, 11], 4] = 1.0
    write_audio(inputs, data)
    regions = analyze(inputs, block_frames=4, max_runs=2)["marker"]["regions"]
    for region in regions.values():
        assert region == summary(4, 4, [(2, 2), (5, 5)], True)


def test_many_transitions_capped_summary(inputs):
    data = np.zeros((20000, 5), dtype=np.float32)
    data[:, 0] = 0.5
    data[::2, 4] = 1.0
    write_audio(inputs, data)
    result = analyze(inputs, block_frames=257, max_runs=2)
    for region in result["marker"]["regions"].values():
        assert region == summary(10000, 10000, [(0, 0), (2, 2)], True)


@pytest.mark.parametrize("channel,value", [(0, np.nan), (0, np.inf),
                                           (1, np.nan), (4, np.inf)])
def test_nonfinite_rejected(inputs, channel, value):
    data = np.zeros((20, 5), dtype=np.float32)
    data[5, channel] = value
    write_audio(inputs, data)
    with pytest.raises(ValueError):
        analyze(inputs)


@pytest.mark.parametrize("frames,channels", [(0, 5), (10, 4), (10, 6)])
def test_invalid_capture_shape(inputs, frames, channels):
    write_audio(inputs, np.zeros((frames, channels), dtype=np.float32))
    with pytest.raises(ValueError):
        analyze(inputs)


@pytest.mark.parametrize("kwargs", [{"block_frames": 0}, {"block_frames": -1},
                                    {"max_runs": -1}])
def test_invalid_parameters(inputs, kwargs):
    with pytest.raises(ValueError):
        analyze(inputs, **kwargs)


@pytest.mark.parametrize("index,contents", [(1, "{"), (1, "[]"),
                                             (3, "{"), (3, "[]")])
def test_invalid_json_objects(inputs, index, contents):
    inputs[index].write_text(contents)
    with pytest.raises((ValueError, json.JSONDecodeError)):
        analyze(inputs)


@pytest.mark.parametrize("index", range(4))
def test_missing_input(inputs, index):
    inputs[index].unlink()
    with pytest.raises((ValueError, OSError)):
        analyze(inputs)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cli(inputs, output, *, capture=None, archive=None):
    capture_path, report, progress, meta, root = inputs
    cmd = [sys.executable, str(SCRIPT), "--capture", str(capture or capture_path),
           "--report", str(report), "--progress", str(progress), "--meta", str(meta),
           "--archive-root", str(archive or root), "--out-json", str(output)]
    env = dict(os.environ, JACK_NO_START_SERVER="1", PYTHONDONTWRITEBYTECODE="1")
    return subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=30)


def test_cli_deterministic_and_read_only(inputs, tmp_path):
    before = [digest(p) for p in inputs[:4]]
    out1, out2 = tmp_path / "one.json", tmp_path / "two.json"
    first, second = cli(inputs, out1), cli(inputs, out2)
    assert first.returncode == 0, first.stderr
    assert second.returncode == 0, second.stderr
    assert digest(out1) == digest(out2)
    assert out1.read_bytes() == out2.read_bytes()
    assert [digest(p) for p in inputs[:4]] == before
    assert json.loads(out1.read_text())["runtime_pass_disabled"] is True


def test_cli_refuses_existing_file_and_symlink(inputs, tmp_path):
    existing = tmp_path / "existing.json"
    existing.write_text("preserve")
    assert cli(inputs, existing).returncode != 0
    assert existing.read_text() == "preserve"
    link = tmp_path / "link.json"
    link.symlink_to(tmp_path / "not-yet-created")
    assert cli(inputs, link).returncode != 0
    assert link.is_symlink()
    assert not (tmp_path / "not-yet-created").exists()


def test_cli_refuses_archive_output_including_symlink(inputs, tmp_path):
    output = inputs[4] / "forbidden.json"
    assert cli(inputs, output).returncode != 0
    assert not output.exists()
    alias = tmp_path / "archive-alias"
    alias.symlink_to(inputs[4], target_is_directory=True)
    assert cli(inputs, alias / "forbidden.json").returncode != 0
    assert not output.exists()


def test_cli_refuses_capture_parent_even_outside_selected_root(inputs, tmp_path):
    # A resolved capture must be inside archive root; its parent is protected too.
    output = inputs[0].parent / "forbidden.json"
    assert cli(inputs, output, archive=tmp_path).returncode != 0
    assert not output.exists()


def test_cli_refuses_capture_outside_root(inputs, tmp_path):
    outside = tmp_path / "outside.wav"
    sf.write(outside, np.zeros((10, 5), dtype=np.float32), 48000, subtype="FLOAT")
    output = tmp_path / "output.json"
    assert cli(inputs, output, capture=outside).returncode != 0
    assert not output.exists()


def test_cli_error_leaves_no_output(inputs, tmp_path):
    data = np.zeros((10, 5), dtype=np.float32)
    data[1, 4] = np.inf
    write_audio(inputs, data)
    output = tmp_path / "output.json"
    assert cli(inputs, output).returncode != 0
    assert not output.exists()


def test_single_audio_pass(inputs, monkeypatch):
    original = sf.SoundFile.read
    reads = []

    def bounded(self, frames=-1, *args, **kwargs):
        assert 0 < frames <= 128
        reads.append(frames)
        return original(self, frames, *args, **kwargs)

    monkeypatch.setattr(sf.SoundFile, "read", bounded)
    analyze(inputs, block_frames=128)
    assert sum(reads) == 1024


def test_cross_block_run_followed_by_run_same_block(inputs):
    data = np.zeros((768, 5), dtype=np.float32)
    data[:, 0] = 0.5
    data[200:280, 4] = 1
    data[300:310, 4] = 1
    write_audio(inputs, data)
    region = analyze(inputs, block_frames=256)["marker"]["regions"]["eq_1"]
    assert region == summary(2, 90, [(200, 279), (300, 309)])


def test_separate_near_silence_runs_across_blocks(inputs):
    data = np.zeros((1200, 5), dtype=np.float32)
    data[:, 0] = 0.5
    data[0:300, 0] = 0
    data[450:750, 0] = 0
    write_audio(inputs, data)
    runs = analyze(inputs, block_frames=256)["audio"]["near_silence_runs"]
    assert runs == summary(2, 600, [(0, 299), (450, 749)])


def test_partial_near_silence_at_eof(inputs):
    data = np.zeros((700, 5), dtype=np.float32)
    data[:, 0] = 0.5
    data[400:, 0] = 0
    write_audio(inputs, data)
    runs = analyze(inputs, block_frames=256)["audio"]["near_silence_runs"]
    assert runs == summary(1, 300, [(400, 699)])


@pytest.mark.parametrize("key", ["supervisor_wall_clock_s", "scsynth_rss_kib_max",
                                  "scsynth_rss_samples"])
def test_bool_report_number_rejected(inputs, key):
    inputs[1].write_text(json.dumps({key: True}))
    with pytest.raises(ValueError):
        analyze(inputs)
