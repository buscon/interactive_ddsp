import importlib.util
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import soundfile as sf

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/sustained_touch/band_diagnostics/diagnostic.py"
spec = importlib.util.spec_from_file_location("band_diagnostic", SCRIPT)
d = importlib.util.module_from_spec(spec)
spec.loader.exec_module(d)


SR = 20000


def tone(mod_hz=5, carrier=300, duration=6):
    t = np.arange(int(SR * duration)) / SR
    return (1 + 0.5 * np.sin(2 * np.pi * mod_hz * t)) * np.sin(2 * np.pi * carrier * t)


def test_modulation_distinguishes_rate_and_band():
    low = d.features(tone(), SR, 300)
    high = d.features(tone(12, 4000), SR, 300)
    assert low["bands"]["80_600"]["modulation"]["2_8_hz"]["peak_hz"] == pytest.approx(5, abs=.3)
    assert high["bands"]["2000_8000"]["modulation"]["8_15_hz"]["peak_hz"] == pytest.approx(12, abs=.3)


def test_noise_modulation_and_slow_exploratory():
    rng = np.random.default_rng(42)
    t = np.arange(19 * SR) / SR
    x = rng.normal(size=len(t)) * (1 + .6 * np.sin(2 * np.pi * .25 * t))
    result = d.features(x, SR, 300)
    slow = result["bands"]["2000_8000"]["modulation"]["0.15_0.35_hz"]
    assert slow["peak_hz"] == pytest.approx(.25, abs=.08)
    assert slow["status"] == "exploratory"


def test_pitch_drift_and_silence():
    t = np.arange(6 * SR) / SR
    x = np.sin(2 * np.pi * (280 * t + 20 / 12 * t * t))
    drift = d.features(x, SR, 300)["low_peak"]
    assert drift["centroid_range_hz"] > 10
    assert d.features(np.zeros(len(t)), SR, 300)["low_peak"]["status"] == "silent"


def test_invalid_inputs():
    for x, sr, pitch in [(tone(), 16000, 300), (tone(), SR, 0),
                          (tone(duration=2), SR, 300), (np.array([np.nan] * SR * 4), SR, 300)]:
        with pytest.raises(ValueError):
            d.features(x, sr, pitch)


def test_outside_window_does_not_leak():
    x = tone(duration=6)
    y = np.r_[np.full(SR, 1e5), x, np.full(SR, -1e5)]
    assert d.features(x, SR, 300) == d.features(y[SR:-SR], SR, 300)


def test_snapshot_bounds_and_output_no_clobber(tmp_path):
    p = tmp_path / "input.wav"
    x = tone(duration=6)
    sf.write(p, np.r_[np.ones(SR), x, np.ones(SR)], SR, subtype="FLOAT")
    record = d.analyze(p, 1, 7, 1, 7, 300)
    assert record["bounds"]["first_sample"] == SR
    assert record["bounds"]["last_sample_exclusive"] == 7 * SR
    assert record["features"] == d.features(x.astype(np.float32).astype(float), SR, 300)
    with pytest.raises(ValueError):
        d.analyze(p, 1, 7, .9, 7, 300)
    out = tmp_path / "output.json"
    args = ["--input", str(p), "--output", str(out), "--hold-onset-s", "1",
            "--hold-end-s", "7", "--start-s", "1", "--stop-s", "7", "--pitch-hz", "300"]
    d.main(args)
    before = out.read_bytes()
    with pytest.raises(FileExistsError):
        d.main(args)
    assert out.read_bytes() == before


def test_reject_stereo_and_heldout_path(tmp_path):
    p = tmp_path / "stereo.wav"
    sf.write(p, np.zeros((SR * 4, 2)), SR)
    with pytest.raises(ValueError, match="mono"):
        d.analyze(p, 0, 4, 0, 4, 300)
    with pytest.raises(ValueError, match="heldout"):
        d.analyze(tmp_path / "curve_007.wav", 0, 4, 0, 4, 300)


@pytest.mark.parametrize("file_format,channels", [("WAV", 2), ("AIFF", 1)])
def test_header_rejected_before_full_snapshot(tmp_path, monkeypatch, file_format, channels):
    p = tmp_path / "invalid.audio"
    sf.write(p, np.zeros((SR, channels)), SR, format=file_format)
    original = d.offline.open_input
    reads = []

    class ObservedStream:
        def __init__(self, stream):
            self.stream = stream

        def read(self, size=-1):
            if size == -1:
                reads.append(size)
                raise AssertionError("full snapshot attempted")
            return self.stream.read(size)

        def __getattr__(self, name):
            return getattr(self.stream, name)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.stream.close()

    def open_observed(path):
        stream, path = original(path)
        return ObservedStream(stream), path

    monkeypatch.setattr(d.offline, "open_input", open_observed)
    with pytest.raises(ValueError, match="mono WAV"):
        d.analyze(p, 0, 1, 0, 1, 300)
    assert reads == []


def test_exact_eof_clamp(tmp_path):
    # Decimal(str(frames / sr)) * sr exceeds frames for this length.
    sr, frames = 20001, 80011
    assert d.Decimal(str(frames / sr)) * sr > frames
    p = tmp_path / "end.wav"
    sf.write(p, np.zeros(frames), sr)
    result = d.analyze(p, 0, frames / sr, 0, frames / sr, 300)
    assert result["bounds"]["last_sample_exclusive"] == frames


def test_direct_cli_error(tmp_path):
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    proc = subprocess.run([sys.executable, str(SCRIPT), "--input", str(tmp_path / "missing.wav"),
                           "--output", str(tmp_path / "out.json"), "--hold-onset-s", "0",
                           "--hold-end-s", "4", "--start-s", "0", "--stop-s", "4",
                           "--pitch-hz", "300"], text=True, capture_output=True, env=env)
    assert proc.returncode == 2
    assert proc.stderr.startswith("error: ")
    assert "Traceback" not in proc.stderr
