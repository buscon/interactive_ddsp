#!/usr/bin/env python3
"""Exploratory single-WAV band diagnostics, not source separation or causality.

Only the selected half-open hold/subwindow is decoded before processing; no
samples outside it enter filters or frames. Each Butterworth order-4 bandpass is
forward/backward SOS filtered within that window, with scipy's odd padding;
one second at each edge is discarded (a pragmatic transient reduction, not a
guarantee). The minimum input is 4 s; consequently this implementation cannot
analyze the originally planned 2 s post-onset windows. It never implicitly
extends or broadens requested windows. RMS frames are 10 ms long, every 5 ms, complete frames only.
Envelope spectra use linear detrending and a periodic Hann. Reported relative
power sums squared one-sided sinusoid amplitudes; Hann leakage and RMS
smoothing bias it. 0.15-0.35 Hz is exploratory: 19 s contains only 2.85
cycles at 0.15 Hz before edge trimming, not robust evidence.

Low-band spectral centroid and bandwidth use 250 ms Hann frames every 50 ms,
within +/-25% of the explicitly provided pitch, restricted to 80-600 Hz.
FFT bin spacing is about 4 Hz; Hann main-lobe width and time averaging mean
this is not 4 Hz resolving power. Nearby harmonics/noise can affect the result.
Neither drift nor modulation proves an acoustic source or perceptual effect.
"""
import argparse
from decimal import Decimal, ROUND_CEILING
import hashlib
import io
import math
import platform
from pathlib import Path
import sys

import numpy as np
import scipy
from scipy import signal
import soundfile as sf

# Direct script invocation does not otherwise put the repository root on sys.path.
if str(Path(__file__).resolve().parents[3]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.sustained_touch.analysis import offline


def _modulation(env, rate):
    duration = len(env) / rate
    result = {}
    if env.mean() <= 1e-12:
        return {key: {"status": "silent", "peak_hz": None, "relative_power": None}
                for key in ("0.15_0.35_hz", "2_8_hz", "8_15_hz")}
    window = signal.windows.hann(len(env), sym=False)
    freq = np.fft.rfftfreq(len(env), 1 / rate)
    amp = 2 * np.abs(np.fft.rfft(signal.detrend(env) * window)) / window.sum() / env.mean()
    for lo, hi, key in ((.15, .35, "0.15_0.35_hz"), (2, 8, "2_8_hz"), (8, 15, "8_15_hz")):
        mask = (freq >= lo) & (freq < hi)
        if not mask.any() or duration * lo < 2:
            result[key] = {"status": "insufficient_resolution", "peak_hz": None, "relative_power": None}
            continue
        indices = np.flatnonzero(mask)
        result[key] = {"status": "exploratory" if lo == .15 else "ok",
                       "peak_hz": float(freq[indices[np.argmax(amp[indices])]]),
                       "relative_power": float(np.sum(amp[mask] ** 2))}
    return result


def features(x, sr, pitch):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1 or not np.isfinite(x).all() or np.any(np.abs(x) > 1e6) or not isinstance(sr, (int, np.integer)) or sr <= 16000:
        raise ValueError("finite mono samples and sample rate strictly above 16000 Hz required")
    if not math.isfinite(pitch) or not 80 <= pitch <= 600:
        raise ValueError("explicit known pitch must be within 80-600 Hz")
    if len(x) < 4 * sr:
        raise ValueError("window must be at least 4 seconds before edge trimming")
    size, hop = round(.01 * sr), round(.005 * sr)
    if hop < 1:
        raise ValueError("invalid hop")
    bands = {}
    filtered_low = None
    for lo, hi in ((80, 600), (2000, 8000)):
        sos = signal.butter(4, [lo, hi], btype="bandpass", fs=sr, output="sos")
        filtered = signal.sosfiltfilt(sos, x)[sr:-sr]
        if lo == 80:
            filtered_low = filtered
        env = offline._frames(filtered, size, hop)
        bands[f"{lo}_{hi}"] = {"rms_mean": float(env.mean()),
                                  "modulation": _modulation(env, sr / hop),
                                  "envelope_frames": len(env),
                                  "envelope_duration_s": len(env) * hop / sr}
    n, step = round(.25 * sr), round(.05 * sr)
    freq = np.fft.rfftfreq(n, 1 / sr)
    mask = (freq >= max(80, pitch * .75)) & (freq <= min(600, pitch * 1.25))
    if mask.sum() < 3:
        raise ValueError("pitch neighborhood has fewer than three FFT bins")
    centers, widths = [], []
    window = signal.windows.hann(n, sym=False)
    for i in range(0, len(filtered_low) - n + 1, step):
        power = np.abs(np.fft.rfft(filtered_low[i:i+n] * window))[mask] ** 2
        if power.sum() <= 1e-20:
            continue
        center = np.sum(freq[mask] * power) / power.sum()
        centers.append(center)
        widths.append(np.sqrt(np.sum((freq[mask] - center) ** 2 * power) / power.sum()))
    peak = {"status": "ok", "centroid_range_hz": float(np.ptp(centers)),
            "centroid_mean_hz": float(np.mean(centers)), "bandwidth_mean_hz": float(np.mean(widths)),
            "valid_frames": len(centers)} if centers else {"status": "silent"}
    return {"bands": bands, "low_peak": peak,
            "parameters": {"filter": "order-4 Butterworth SOS forward/backward, scipy odd padding",
                           "edge_trim_s_each": 1, "rms_window_samples": size, "hop_samples": hop,
                           "envelope_rate_hz": sr / hop, "stft_window_samples": n,
                           "stft_hop_samples": step, "stft_bin_spacing_hz": sr / n,
                           "pitch_hz": pitch, "pitch_search_fraction": .25}}


def analyze(path, onset, end, start, stop, pitch):
    if not all(math.isfinite(v) for v in (onset, end, start, stop)) or not 0 <= onset <= start < stop <= end:
        raise ValueError("invalid hold or subwindow")
    stream, p = offline.open_input(path)
    with stream:
        with sf.SoundFile(stream, mode="r", closefd=False) as audio:
            if audio.format != "WAV" or audio.channels != 1:
                raise ValueError("input must be mono WAV")
            sr, frames = audio.samplerate, len(audio)
            if sr <= 16000:
                raise ValueError("sample rate must be strictly above 16000 Hz")
            if end > frames / sr:
                raise ValueError("hold outside WAV")
            first, last = (int((Decimal(str(t)) * sr).to_integral_value(rounding=ROUND_CEILING))
                           for t in (start, stop))
            if stop == frames / sr:
                last = frames
            if last > frames or last <= first:
                raise ValueError("invalid sample interval")
        stream.seek(0)
        snapshot = stream.read()
    with sf.SoundFile(io.BytesIO(snapshot)) as audio:
        if audio.format != "WAV" or audio.channels != 1 or audio.samplerate != sr or len(audio) != frames:
            raise ValueError("WAV changed during snapshot")
        audio.seek(first)
        x = audio.read(last - first, dtype="float64")
        if len(x) != last - first:
            raise ValueError("truncated WAV")
    return {"input": {"path": str(p), "sha256": hashlib.sha256(snapshot).hexdigest(),
                      "sample_rate_hz": sr, "frames": frames},
            "bounds": {"hold_onset_s": onset, "hold_end_s": end, "start_s": start,
                       "stop_s": stop, "first_sample": first, "last_sample_exclusive": last},
            "features": features(x, sr, pitch)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--hold-onset-s", type=float, required=True)
    parser.add_argument("--hold-end-s", type=float, required=True)
    parser.add_argument("--start-s", type=float, required=True)
    parser.add_argument("--stop-s", type=float, required=True)
    parser.add_argument("--pitch-hz", type=float, required=True)
    args = parser.parse_args(argv)
    record = analyze(args.input, args.hold_onset_s, args.hold_end_s, args.start_s, args.stop_s, args.pitch_hz)
    result = {"diagnostic_only": True, "n": 1, "limitations": __doc__,
              "code": {"sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                       "offline_sha256": hashlib.sha256(Path(offline.__file__).read_bytes()).hexdigest(),
                       "python": platform.python_version(), "numpy": np.__version__,
                       "scipy": scipy.__version__, "soundfile": sf.__version__},
              "record": record}
    offline.write_exclusive(args.output, result)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(2)
