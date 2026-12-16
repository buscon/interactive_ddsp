import importlib.util
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf


SOURCE = Path(__file__).resolve().parents[2] / "scripts/sustained_touch/analysis/offline.py"
spec = importlib.util.spec_from_file_location("offline", SOURCE)
offline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(offline)


def wav(path, samples, sr=24000, format="WAV"):
    sf.write(path, samples, sr, format=format, subtype="FLOAT" if format == "WAV" else "PCM_16")
    return path


def tone(seconds=4, sr=24000, frequency=1000):
    t = np.arange(int(sr * seconds)) / sr
    return t, np.sin(2 * np.pi * frequency * t)


def test_am_depth_and_resolution(tmp_path):
    t, carrier = tone(10)
    path = wav(tmp_path / "am.wav", 0.3 * (1 + 0.4 * np.sin(2 * np.pi * 3 * t)) * carrier)
    result = offline.analyze(path, 0, 10)
    peak = result["modulation"]["peak"]
    assert peak["frequency_hz"] == pytest.approx(3, abs=0.11)
    assert peak["relative_depth"] == pytest.approx(0.4, abs=0.03)
    assert result["modulation"]["bands"]["0.05_0.5_hz"]["status"] == "insufficient_resolution"
    assert result["bounds"]["last_sample_exclusive"] == 240000


def test_hf_conventions_and_silence():
    t, low = tone(2)
    x = low + np.sin(2 * np.pi * 6000 * t)
    assert offline.high_frequency(x, 24000, "linear_gt_2k")["value"] == pytest.approx(0.5, abs=0.001)
    assert offline.high_frequency(x, 24000, "db_4k_10k_over_50_10k")["value"] == pytest.approx(-3.0103, abs=0.01)
    mixed = low + np.sin(2 * np.pi * 3000 * t) + np.sin(2 * np.pi * 11000 * t)
    assert offline.high_frequency(mixed, 24000, "linear_gt_2k")["value"] == pytest.approx(2 / 3, abs=0.001)
    assert offline.high_frequency(mixed, 24000, "db_4k_10k_over_50_10k")["value"] < -200
    assert offline.high_frequency(np.zeros(24000), 24000, "linear_gt_2k")["value"] is None
    with pytest.raises(ValueError):
        offline.high_frequency(x, 16000, "db_4k_10k_over_50_10k")


def test_replicates():
    def r(value):
        return {"rms_250ms_dbfs": {"range_db": value}}
    assert offline.replicate_summary([r(2)])["status"] == "single_seed_no_dispersion"
    stats = offline.replicate_summary([r(2), r(4)])
    assert stats["n"] == 2 and stats["min"] == 2 and stats["max"] == 4
    assert stats["std_sample_ddof_1"] == pytest.approx(np.sqrt(2))
    assert stats["iqr"] == 1


def test_bounds(tmp_path):
    _, x = tone()
    path = wav(tmp_path / "a.wav", x)
    for onset, end, start, stop in [(0, 5, None, None), (1, 1, None, None),
                                     (0, 4, -1, 2), (0, 4, 1, None),
                                     (float("nan"), 2, None, None)]:
        with pytest.raises(ValueError):
            offline.analyze(path, onset, end, start, stop)
    assert offline.analyze(path, 0, 4, 1, 2)["bounds"]["first_sample_inclusive"] == 24000


def test_reject_heldout_and_symlinks(tmp_path):
    _, x = tone(1)
    target = wav(tmp_path / "a.wav", x)
    for name in ("curve_007.wav", "curve_014.wav", "curve_020.wav", "830737.wav"):
        with pytest.raises(ValueError):
            offline.open_input(tmp_path / name)
    link = tmp_path / "link.wav"
    link.symlink_to(target)
    with pytest.raises(OSError):
        offline.open_input(link)
    directory = tmp_path / "dirlink"
    directory.symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(OSError):
        offline.open_input(directory / "a.wav")
    nested = tmp_path / "test"
    nested.mkdir()
    with pytest.raises(ValueError):
        offline.open_input(nested / "x.wav")
    # Unrelated checkpoint numbers must not be blocked.
    with offline.open_input(wav(tmp_path / "checkpoint_8307379.wav", x))[0]:
        pass
    hard = tmp_path / "hard.wav"
    os.link(target, hard)
    with pytest.raises(ValueError, match="hard-linked"):
        offline.open_input(hard)


def test_header_guard_and_nonfinite(tmp_path, monkeypatch):
    _, x = tone(1)
    stereo = wav(tmp_path / "stereo.wav", np.column_stack([x, x]))
    aiff = wav(tmp_path / "audio.aiff", x, format="AIFF")
    original_read = sf.SoundFile.read
    def guarded_read(self, *args, **kwargs):
        assert self.channels == 1 and self.format == "WAV", "samples read before header guard"
        return original_read(self, *args, **kwargs)
    monkeypatch.setattr(sf.SoundFile, "read", guarded_read)
    for path in (stereo, aiff):
        with pytest.raises(ValueError, match="mono WAV"):
            offline.analyze(path, 0, 1)
    x[10] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        offline.analyze(wav(tmp_path / "nan.wav", x), 0, 1)


def test_cli_no_clobber_and_repo_refusal(tmp_path):
    _, x = tone(1)
    path = wav(tmp_path / "a.wav", x)
    output = tmp_path / "out.json"
    args = ["--input", str(path), "--output", str(output), "--hold-onset-s", "0", "--hold-end-s", "1"]
    offline.main(args)
    data = json.loads(output.read_text())
    assert data["diagnostic_only"] and len(data["records"][0]["input"]["sha256"]) == 64
    assert data["records"][0]["input"]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    original = output.read_bytes()
    with pytest.raises(FileExistsError):
        offline.main(args)
    assert output.read_bytes() == original
    with pytest.raises(ValueError, match="repository"):
        offline.write_exclusive(SOURCE.parent / "forbidden.json", {})


def test_fractional_boundaries_constant_envelope_and_output_symlinks(tmp_path):
    sr = 44100
    _, x = tone(1, sr)
    path = wav(tmp_path / "input.wav", x, sr)
    assert offline.analyze(path, 0.07, 0.8)["bounds"]["first_sample_inclusive"] == 3087
    assert offline.modulation(np.ones(1000), 0.01)["peak"] is None
    with pytest.raises(ValueError):
        offline.high_frequency(x, sr, "unknown")
    link = tmp_path / "link"
    link.symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(OSError):
        offline.write_exclusive(link / "out.json", {})
    outlink = tmp_path / "out.json"
    outlink.symlink_to(path)
    with pytest.raises(FileExistsError):
        offline.write_exclusive(outlink, {})
    assert offline.metric_summary([None])["status"] == "no_valid_values"


def test_missing_cli_bounds():
    with pytest.raises(SystemExit):
        offline.main(["--input", "missing.wav", "--output", "missing.json"])


def test_rms_and_eof(tmp_path):
    sr = 24000
    x = np.concatenate([np.full(6000, 0.1), np.full(6000, 0.2), np.zeros(12001)])
    path = wav(tmp_path / "steps.wav", x, sr)
    result = offline.analyze(path, 0, len(x) / sr)
    assert result["bounds"]["last_sample_exclusive"] == len(x)
    assert result["rms_250ms_dbfs"]["frame_count"] == 4
    assert result["rms_250ms_dbfs"]["minimum"] == pytest.approx(-240)
    assert result["rms_250ms_dbfs"]["maximum"] == pytest.approx(20 * np.log10(0.2), abs=1e-5)
    assert result["rms_250ms_dbfs"]["range_db"] == pytest.approx(240 + 20 * np.log10(0.2), abs=1e-5)
