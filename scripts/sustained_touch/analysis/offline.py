#!/usr/bin/env python3
"""Diagnostic-only offline analysis of explicitly bounded delivered mono WAVs.

All intervals are half-open in delivered-file seconds. Start and end are rounded
up to sample indices; incomplete RMS frames are discarded. The 250 ms frames
are non-overlapping; the fine envelope uses 20 ms RMS frames every 10 ms.
RMS is in linear full-scale units; dBFS = 20 log10(max(RMS, 1e-12)).

Modulation: subtract a linear least-squares trend from the fine RMS envelope,
multiply by a periodic Hann window and take an rFFT. Peak depth is
2*abs(FFT[k])/sum(Hann)/mean(envelope), a relative sinusoidal amplitude
estimate, not ground truth or a perceptual measure. Window smoothing, spectral
leakage and short durations affect it. Bands are half-open except the last:
[.05,.5), [.5,2), [2,8] Hz; two cycles at the lower edge and a bin are
required. Band power is sum of squared relative one-sided bin amplitudes.

HF uses the periodogram of the whole analysis interval (constant detrending,
periodic Hann, spectrum scaling). linear_gt_2k is power above 2 kHz divided
by power from DC through Nyquist. db_4k_10k_over_50_10k is 10 log10 of
power in [4k,10k] divided by [50,10k], both including endpoints. Undefined
ratios are null. These conventions are distinct and not interchangeable.

Use only a controlled filesystem: concurrent directory renames or input
modification cannot be excluded. Path-based heldout checks cannot identify
renamed copies. Whole-file snapshots require memory proportional to file size.
Linux procfs is required for output verification. Failed writes may leave an
incomplete newly created output; pre-existing files are never overwritten.
"""
import argparse
from decimal import Decimal, ROUND_CEILING
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import re
import stat
import subprocess
import sys

import numpy as np
import scipy
from scipy import signal
import soundfile as sf


FLOOR = 1e-12
BANDS = ((0.05, 0.5), (0.5, 2.0), (2.0, 8.0))
HELDOUT = re.compile(r"(?:^|[^a-z0-9])(?:curve[_-]?(?:007|014|020)|830737)(?:$|[^a-z0-9])", re.I)


def _check_path(path):
    p = Path(path)
    if ".." in p.parts:
        raise ValueError("parent traversal is forbidden")
    absolute = Path(os.path.abspath(p))
    for candidate in (str(p), str(absolute), str(absolute.resolve(strict=False))):
        parts = Path(candidate).parts
        if any(part.lower() == "test" for part in parts) or HELDOUT.search(candidate):
            raise ValueError("heldout path forbidden")
    return absolute


def _open_parent(path):
    """Open each directory relative to an already-open dir, never following links."""
    if not all(hasattr(os, x) for x in ("O_NOFOLLOW", "O_DIRECTORY")):
        raise RuntimeError("no-follow directory opens unavailable")
    p = _check_path(path)
    fd = os.open("/", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for part in p.parts[1:-1]:
            next_fd = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            os.close(fd)
            fd = next_fd
        return fd, p.name, p
    except BaseException:
        os.close(fd)
        raise


def open_input(path):
    parent, name, p = _open_parent(path)
    try:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
    finally:
        os.close(parent)
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise ValueError("input must be a regular file")
    if os.fstat(fd).st_nlink != 1:
        os.close(fd)
        raise ValueError("hard-linked input forbidden")
    return os.fdopen(fd, "rb"), p


def _reject_repo_output(p):
    # Refuse any working tree, including linked worktrees and nested repos.
    for parent in (p.parent, *p.parent.parents):
        if os.path.lexists(parent / ".git"):
            raise ValueError("output inside git repository")
    result = subprocess.run(
        ["git", "-C", str(p.parent), "rev-parse", "--is-inside-work-tree"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, check=False,
    )
    if result.returncode == 0 and result.stdout.strip() == "true":
        raise ValueError("output inside git repository")


def write_exclusive(path, result):
    parent, name, p = _open_parent(path)
    try:
        _reject_repo_output(p)
        # Validate the opened directory itself, not just its original pathname.
        # Linux procfs is required: otherwise directory-renaming cannot be checked.
        proc = f"/proc/self/fd/{parent}"
        if not os.path.exists(proc):
            raise RuntimeError("descriptor path verification unavailable")
        actual = Path(os.readlink(proc))
        if not actual.is_absolute() or str(actual).endswith(" (deleted)"):
            raise RuntimeError("output directory has no stable pathname")
        _reject_repo_output(actual / name)
        if actual != p.parent:
            raise RuntimeError("output directory changed during validation")
        data = (json.dumps(result, indent=2, allow_nan=False) + "\n").encode()
        fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                     0o600, dir_fd=parent)
        # Leave a possibly incomplete new file on write failure. Removing by
        # pathname could delete somebody else's concurrently substituted file.
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
    finally:
        os.close(parent)


def _frames(x, size, hop):
    if len(x) < size:
        return np.empty(0, dtype=np.float64)
    starts = np.arange(0, len(x) - size + 1, hop)
    return np.array([np.sqrt(np.mean(x[i:i + size] ** 2)) for i in starts])


def modulation(env, hop_s):
    if len(env) < 3 or np.mean(env) <= FLOOR:
        return {"status": "silent_or_too_short", "bands": {}, "peak": None}
    duration = len(env) * hop_s
    window = signal.windows.hann(len(env), sym=False)
    detrended = signal.detrend(env, type="linear")
    freq = np.fft.rfftfreq(len(env), hop_s)
    amplitudes = 2 * np.abs(np.fft.rfft(detrended * window)) / window.sum() / env.mean()
    bands = {}
    eligible = np.zeros(len(freq), dtype=bool)
    for index, (lo, hi) in enumerate(BANDS):
        mask = (freq >= lo) & ((freq <= hi) if index == 2 else (freq < hi))
        key = f"{lo:g}_{hi:g}_hz"
        if duration * lo < 2 or not mask.any():
            bands[key] = {"status": "insufficient_resolution", "relative_power": None}
        else:
            bands[key] = {"status": "ok", "relative_power": float(np.sum(amplitudes[mask] ** 2))}
            eligible |= mask
    peak = None
    if eligible.any() and np.max(amplitudes[eligible]) > 1e-12:
        indices = np.flatnonzero(eligible)
        k = indices[np.argmax(amplitudes[indices])]
        peak = {"frequency_hz": float(freq[k]), "relative_depth": float(amplitudes[k])}
    return {"status": "ok", "envelope_duration_s": duration,
            "frequency_resolution_hz": 1 / duration, "bands": bands, "peak": peak}


def high_frequency(x, sr, convention):
    if convention not in ("linear_gt_2k", "db_4k_10k_over_50_10k"):
        raise ValueError("unknown high frequency convention")
    if convention == "db_4k_10k_over_50_10k" and sr / 2 < 10000:
        raise ValueError("10 kHz convention requires sample rate >= 20 kHz")
    if sr / 2 <= 2000:
        raise ValueError("sample rate must exceed 4 kHz")
    f, p = signal.periodogram(x, fs=sr, window="hann", detrend="constant", scaling="spectrum")
    if convention == "linear_gt_2k":
        num, den = p[f > 2000].sum(), p.sum()
    else:
        num = p[(f >= 4000) & (f <= 10000)].sum()
        den = p[(f >= 50) & (f <= 10000)].sum()
    if den <= 0 or (convention != "linear_gt_2k" and num <= 0):
        return {"value": None, "status": "undefined_zero_power"}
    ratio = float(num / den)
    return {"value": ratio if convention == "linear_gt_2k" else 10 * math.log10(ratio),
            "status": "ok"}


def analyze(path, onset, end, sub_start=None, sub_end=None, convention="linear_gt_2k"):
    bounds = [onset, end] + ([] if sub_start is None else [sub_start]) + ([] if sub_end is None else [sub_end])
    if not all(math.isfinite(v) for v in bounds) or onset < 0 or end <= onset:
        raise ValueError("invalid explicit hold bounds")
    if (sub_start is None) != (sub_end is None):
        raise ValueError("both subwindow bounds are required")
    start, stop = (onset, end) if sub_start is None else (sub_start, sub_end)
    if not onset <= start < stop <= end:
        raise ValueError("analysis subwindow outside hold")
    stream, p = open_input(path)
    with stream:
        with sf.SoundFile(stream, mode="r", closefd=False) as audio:
            if audio.format != "WAV" or audio.channels != 1:
                raise ValueError("input must be mono WAV")
            sr, frames = audio.samplerate, len(audio)
            if end > frames / sr:
                raise ValueError("hold outside delivered WAV")
            first, last = (int((Decimal(str(t)) * sr).to_integral_value(rounding=ROUND_CEILING))
                           for t in (start, stop))
            if stop == frames / sr:
                last = frames
            if last <= first or last > frames:
                raise ValueError("empty or invalid sample interval")
        # Snapshot only after the header check. Hash and decode precisely these
        # same bytes, rather than a potentially changed second reading.
        stream.seek(0)
        snapshot = stream.read()
        digest = hashlib.sha256(snapshot).hexdigest()
        with sf.SoundFile(io.BytesIO(snapshot), mode="r") as audio:
            if audio.format != "WAV" or audio.channels != 1 or audio.samplerate != sr or len(audio) != frames:
                raise ValueError("WAV changed during snapshot")
            audio.seek(first)
            x = audio.read(last - first, dtype="float64", always_2d=False)
            if len(x) != last - first or not np.isfinite(x).all():
                raise ValueError("truncated or nonfinite samples")
    rms_size = round(sr * 0.25)
    fine_size, fine_hop = round(sr * 0.02), round(sr * 0.01)
    rms = _frames(x, rms_size, rms_size)
    if not len(rms):
        raise ValueError("analysis window shorter than 250 ms")
    db = 20 * np.log10(np.maximum(rms, FLOOR))
    env = _frames(x, fine_size, fine_hop)
    hf = high_frequency(x, sr, convention)
    return {
        "input": {"path": str(p), "sha256": digest, "sample_rate_hz": sr, "frames": frames},
        "bounds": {"hold_onset_s": onset, "hold_end_s": end,
                   "analysis_start_s": start, "analysis_end_s": stop,
                   "first_sample_inclusive": first, "last_sample_exclusive": last},
        "rms_250ms_dbfs": {"minimum": float(db.min()), "maximum": float(db.max()),
                           "range_db": float(np.ptp(db)), "frame_count": len(rms)},
        "modulation": modulation(env, fine_hop / sr),
        "high_frequency": {"convention": convention, **hf},
    }


def replicate_summary(records):
    values = np.array([r["rms_250ms_dbfs"]["range_db"] for r in records], dtype=np.float64)
    if not len(values):
        raise ValueError("at least one replicate required")
    if len(values) == 1:
        return {"n": 1, "status": "single_seed_no_dispersion", "value": float(values[0])}
    return {"n": len(values), "status": "descriptive_only", "min": float(values.min()),
            "max": float(values.max()), "std_sample_ddof_1": float(values.std(ddof=1)),
            "iqr": float(np.percentile(values, 75) - np.percentile(values, 25))}


def metric_summary(values):
    valid = [float(v) for v in values if v is not None]
    if not valid:
        return {"n": 0, "excluded": len(values), "status": "no_valid_values"}
    summary = replicate_summary([{"rms_250ms_dbfs": {"range_db": v}} for v in valid])
    summary["excluded"] = len(values) - len(valid)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", action="append", required=True, help="delivered mono WAV; repeat for replicates")
    parser.add_argument("--output", required=True, help="new JSON file outside every git repository")
    parser.add_argument("--hold-onset-s", type=float, required=True)
    parser.add_argument("--hold-end-s", type=float, required=True)
    parser.add_argument("--sub-start-s", type=float)
    parser.add_argument("--sub-end-s", type=float)
    parser.add_argument("--hf-convention", choices=["linear_gt_2k", "db_4k_10k_over_50_10k"], default="linear_gt_2k")
    args = parser.parse_args(argv)
    records = [analyze(p, args.hold_onset_s, args.hold_end_s, args.sub_start_s,
                       args.sub_end_s, args.hf_convention) for p in args.input]
    source_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    result = {"diagnostic_only": True, "limitations": [
        "Not evidence of deterministic or perceptual equivalence.",
        "RMS variability and modulation depth are different measures.",
        "RMS smoothing and finite duration bias modulation estimates.",
        "Replicates must be independently identified by the operator.",
        "Controlled filesystem required: concurrent renames and modifications are not excluded.",
        "Path-based heldout checks cannot identify renamed copies.",
        "Whole-file snapshots require memory proportional to file size.",
        "Failed writes may leave incomplete newly created files."],
        "parameters": {"rms_window_s": 0.25, "rms_hop_s": 0.25,
                       "rms_silent_floor_linear": FLOOR, "fine_window_s": 0.02,
                       "fine_hop_s": 0.01, "equations_and_units": __doc__},
        "code": {"sha256": source_hash, "python": platform.python_version(),
                 "numpy": np.__version__, "scipy": scipy.__version__,
                 "soundfile": sf.__version__},
        "records": records, "replicate_rms_range_db": replicate_summary(records),
        "replicate_high_frequency": metric_summary([r["high_frequency"]["value"] for r in records]),
        "replicate_peak_relative_depth": metric_summary([
            r["modulation"]["peak"]["relative_depth"] if r["modulation"]["peak"] else None
            for r in records])}
    write_exclusive(args.output, result)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(2)
