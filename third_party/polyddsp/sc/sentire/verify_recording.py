# SPDX-License-Identifier: GPL-3.0-only
"""Checks the takes made by record_sentire.scd.

Usage: python verify_recording.py <recording folder> [--include-test]

Each take: 48 kHz float AIFF with 13 finite channels of the full length, no
silent channel, no gap in a master channel, not clipped, a root that changes, pre-effects mix = continuous + touch, sensor in step with
its curve CSV, touch gate, timer and touch sound in step with the sensor.
Test takes are only opened with --include-test. Exit code 0 only if every take
passes and splits.json lists at least one train and one val take.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 48_000
RATE = 100                    # Hz of the curve CSV
BLOCK = 64                    # touch gate and timer lag the sensor by one block
THRESHOLD = 0.98              # touch threshold on the sensor
SILENT = 0.001                # peak
RESIDUAL_DB = -60.0
CLIPPED_FRACTION = 1e-4       # of master samples at full scale
SENSOR_LAG_TOL = 0.15         # s around the server latency
ONSET_RANGE = (-0.02, 0.15)   # s, touch sound after the touch gate
WINDOW = SR // 20             # samples, for the master gap check
GAP_WINDOWS = 4               # windows in a row (0.2 s) that make a gap
GAP_INPUT = 1e-4              # RMS before effects above which master must sound
GAP_RATIO = 0.02              # master RMS below this part of it is a gap
# these sounds pick a new root note at touches (not always a different one)
ROOT_CHANGES = ("02_forestPad", "03_harmonicSwarm", "05_moss_and_mist")


def onset_offset(touch, rises):
    """Offset in seconds, relative to the gate rises, where the touch layer
    grows most (mean over the touches, 50 ms windows)."""
    window = SR // 20
    energy = np.concatenate([[0.0], np.cumsum(touch.astype(np.float64) ** 2)])
    offsets = np.arange(-SR, SR + 1, SR // 200)
    rises = rises[(rises >= SR + window) & (rises < len(touch) - SR - window)]
    if not len(rises):
        return None

    def level(start):
        return 0.5 * np.log10(np.maximum(energy[start + window] - energy[start], 0)
                              / window + 1e-10)

    at = rises[:, None] + offsets[None, :]
    score = (level(at) - level(at - window)).mean(axis=0)
    return float(offsets[np.argmax(score)] / SR)


def master_gap(master, before):
    """Longest time in seconds in which a master channel is (nearly) silent
    although the same channel before the effects is not."""
    n = len(master) // WINDOW

    def rms(a):
        return np.sqrt((a[:n * WINDOW].astype(np.float64).reshape(n, WINDOW) ** 2).mean(1))

    loud = rms(before)
    gap = (loud > GAP_INPUT) & (rms(master) < GAP_RATIO * loud)
    edges = np.diff(np.concatenate([[0], gap.astype(int), [0]]))
    runs = np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)
    return int(runs.max(initial=0)) * WINDOW / SR


def check_take(path, split):
    fails, m = [], {}

    def need(ok, name):
        if not ok:
            fails.append(name)

    try:
        meta = json.loads(path.with_suffix(".json").read_text())
        start = float(meta["curve_start_s"])
        dur = float(meta["curve_dur_s"])
        end = float(meta["recording_end_s"])
        latency = float(meta["serverLatency_s"])
        curve_name = meta["curve"]
        need(meta["split"] == split, "sidecar split differs from splits.json")
        curve = np.loadtxt(path.parent / "proximity_curves" / f"{curve_name}.csv",
                           delimiter=",", skiprows=1)[:, 1]
        info = sf.info(path)
        x, sr = sf.read(path, dtype="float32", always_2d=True)
    except (OSError, KeyError, ValueError, RuntimeError) as e:
        return [f"unreadable: {e}"], m
    if not (sr == SR and x.shape[1] == 13 and info.subtype == "FLOAT"
            and info.format == "AIFF"):
        return [f"format {info.format}/{info.subtype}/{sr} Hz/{x.shape[1]} channels"], m
    if not np.isfinite(x).all():
        return ["non-finite samples"], m

    m["seconds"] = round(len(x) / SR, 3)
    # the curve ends at least `latency` after its nominal end; the file must be
    # as long as the recorder ran
    if len(x) / SR < start + latency + dur or abs(len(x) / SR - end) > 0.5:
        return [f"truncated or padded: {m['seconds']} s, recorded {end} s"], m
    need(len(curve) == round(dur * RATE), "curve CSV has the wrong length")

    for name, chans in (("master_left", [0]), ("master_right", [1]),
                        ("continuous_left", [4]), ("continuous_right", [5]),
                        ("touch_left", [6]), ("touch_right", [7])):
        m[f"{name}_peak"] = round(float(np.abs(x[:, chans]).max()), 4)
        need(m[f"{name}_peak"] > SILENT, f"silent {name}")
    m["master_gap_s"] = max(master_gap(x[:, c], x[:, c + 2]) for c in (0, 1))
    need(m["master_gap_s"] < GAP_WINDOWS * WINDOW / SR, "gap in the master")
    # only the master: the float stems before the effects may exceed full scale
    m["clipped"] = float((np.abs(x[:, :2]) >= 0.999).mean())
    need(m["clipped"] <= CLIPPED_FRACTION, "clipped")

    mix = x[:, 2:4].astype(np.float64)
    diff = mix - x[:, 4:6] - x[:, 6:8]
    m["residual_db"] = round(float(
        10 * np.log10(np.mean(diff ** 2) / (np.mean(mix ** 2) + 1e-20) + 1e-20)), 1)
    need(m["residual_db"] < RESIDUAL_DB, "mix != continuous + touch")

    sensor, gate, root = x[:, 8], x[:, 9] > 0.5, x[:, 10]
    proximity, timer = x[:, 11], x[:, 12].astype(np.float64)
    need(root.max() > 20, "no root frequency")
    open_ = proximity > 0.3
    m["continuous_rms_open"] = round(float(
        np.sqrt(np.mean(x[open_, 4:6] ** 2))), 4) if open_.any() else 0.0
    need(m["continuous_rms_open"] > SILENT / 10, "continuous layer silent while near")

    # sensor (ch8) against the curve: the curve is sent `latency` ahead
    grid = np.arange(0, round(dur * SR), 48)
    want = np.interp(grid / SR, np.arange(len(curve)) / RATE, curve)
    first = round(start * SR)

    def error(lag):
        return np.mean(np.abs(sensor[np.clip(first + lag + grid, 0, len(x) - 1)] - want))

    lag = min(range(-SR // 2, 3 * SR // 2, 240), key=error)
    lag = min(range(lag - 240, lag + 241, 48), key=error)
    m["sensor_lag_s"], m["sensor_mae"] = round(lag / SR, 3), round(float(error(lag)), 5)
    need(m["sensor_mae"] < 0.02, "sensor does not follow the curve")
    need(abs(lag / SR - latency) <= SENSOR_LAG_TOL, "sensor mistimed against the curve")

    rises = np.flatnonzero(gate[1:] & ~gate[:-1]) + 1
    wanted = int(np.sum((curve[1:] >= THRESHOLD) & (curve[:-1] < THRESHOLD)))
    m["touches"] = len(rises)
    notes = {round(float(root[r + 512])) for r in rises if r + 512 < len(root)}
    m["root_notes"] = len(notes)
    if meta.get("sound") in ROOT_CHANGES:
        need(len(notes) > 1, "root frequency never changes")
    need(len(rises) == wanted and len(rises) > 0, f"{len(rises)} touches, curve has {wanted}")
    crossings = np.flatnonzero((sensor[1:] > THRESHOLD) & (sensor[:-1] <= THRESHOLD)) + 1
    lags = {int(r - crossings[crossings <= r][-1]) if (crossings <= r).any() else -1
            for r in rises}
    need(lags <= {BLOCK}, f"touch gate not one block after the sensor: {sorted(lags)[:4]}")

    late = np.concatenate([np.zeros(BLOCK, dtype=bool), gate[:-BLOCK]])
    last = np.zeros(len(x), dtype=np.int64)
    edges = np.flatnonzero(late[1:] & ~late[:-1]) + 1
    last[edges] = edges
    expected = (np.arange(len(x)) - np.maximum.accumulate(last)) / SR * late
    m["timer_max_err_s"] = float(f"{np.abs(timer - expected).max():.3g}")
    need(m["timer_max_err_s"] <= 1e-4, "timer out of step with the touch gate")

    offset = onset_offset(x[:, 6] + x[:, 7], rises)
    m["touch_onset_s"] = offset
    need(offset is not None and ONSET_RANGE[0] <= offset <= ONSET_RANGE[1],
         "touch sound out of step with the touch gate")

    zero = (x[:, 4] == 0) & (x[:, 5] == 0) & (proximity > 0.05)
    zero[:SR // 2] = False
    c = np.concatenate([[0], np.cumsum(zero)])
    need(not ((c[BLOCK:] - c[:-BLOCK]) == BLOCK).any(), "dropout in the continuous layer")
    return fails, m


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--include-test", action="store_true")
    a = ap.parse_args()

    try:
        splits = json.loads((a.folder / "splits.json").read_text())
    except (OSError, ValueError) as e:
        sys.exit(f"FAIL: splits.json: {e}")
    bad = 0
    for name in ("train", "val"):
        if not splits.get(name):
            print(f"FAIL: splits.json lists no {name} take")
            bad += 1
    checked = 0
    for split in ("train", "val") + (("test",) if a.include_test else ()):
        for entry in splits.get(split, []):
            found = sorted(a.folder.glob(f"*{entry}.json"))
            if len(found) != 1:
                print(f"{entry}: FAIL ['{len(found)} takes match']")
                bad += 1
                continue
            fails, m = check_take(found[0].with_suffix(".aiff"), split)
            checked += 1
            bad += bool(fails)
            print(f"{found[0].stem} ({split}): {'FAIL ' + str(fails) if fails else 'PASS'}")
            print(f"   {m}")
    print(f"\ntakes checked: {checked}, failures: {bad}")
    sys.exit(0 if checked and not bad else 1)


if __name__ == "__main__":
    main()
