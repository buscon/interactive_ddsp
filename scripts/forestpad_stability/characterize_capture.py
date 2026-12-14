"""Describe a five-channel recording offline; this is not a stability verdict."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import sys

import numpy as np
import soundfile as sf


class _RunTracker:
    """Track inclusive runs with bounded retained examples across blocks."""

    def __init__(self, min_length, max_runs):
        self.min_length = min_length
        self.max_runs = max_runs
        self.open_start = None
        self.count = 0
        self.sample_count = 0
        self.runs = []

    def _close(self, end):
        length = end - self.open_start + 1
        if length >= self.min_length:
            self.count += 1
            self.sample_count += length
            if len(self.runs) < self.max_runs:
                self.runs.append({"start": int(self.open_start), "end": int(end)})
        self.open_start = None

    def feed(self, mask, offset):
        if not len(mask):
            return
        # Indices where a run opens or closes; both arrays are bounded by block size.
        transitions = np.flatnonzero(mask[1:] != mask[:-1]) + 1
        if self.open_start is not None and not mask[0]:
            self._close(offset - 1)
        if self.open_start is None and mask[0]:
            self.open_start = offset
        for index in transitions:
            position = offset + int(index)
            if mask[index]:
                self.open_start = position
            else:
                self._close(position - 1)

    def finish(self, frames):
        if self.open_start is not None:
            self._close(frames - 1)
        return {"count": self.count, "sample_count": self.sample_count,
                "runs": self.runs, "truncated": self.count > len(self.runs)}


def _json_object(path):
    with open(path, encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected JSON object")
    return value


def _number(obj, key):
    value = obj.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{key}: expected a finite number")
    if not math.isfinite(value):
        raise ValueError(f"{key}: expected a finite number")
    return value


def _progress(path):
    try:
        with open(path, encoding="utf-8") as handle:
            text = handle.read()
    except UnicodeDecodeError as exc:
        raise ValueError("progress must be UTF-8") from exc
    match = re.search(r"\bcapture_closed\s+wall=(\S+)", text)
    if not match:
        return None
    value = float(match.group(1))
    if not math.isfinite(value):
        raise ValueError("nonfinite capture_closed wall")
    return value


def characterize(capture, report, progress, meta, *, block_frames=262144, max_runs=100):
    if block_frames <= 0 or max_runs < 0:
        raise ValueError("invalid block_frames or max_runs")
    if not Path(capture).is_file():
        raise ValueError("capture must be an existing file")
    report_data, meta_data = _json_object(report), _json_object(meta)
    wall = _progress(progress)
    supervisor = _number(report_data, "supervisor_wall_clock_s")
    rss_max = _number(report_data, "scsynth_rss_kib_max")
    rss_samples = _number(report_data, "scsynth_rss_samples")
    trackers = {name: _RunTracker(minimum, max_runs) for name, minimum in (
        ("zero_runs", 1), ("near_silence_runs", 256), ("eq_1", 1),
        ("ge_0_99", 1), ("ge_0_5", 1), ("nonzero", 1))}
    thresholds = {"nonzero": 0.0, "gt_1e-6": 1e-6,
                  "gt_1e-4": 1e-4, "gt_1e-3": 1e-3}
    activity = dict.fromkeys(thresholds)
    peak = marker_peak = sum_sq = 0.0
    steps = 0
    previous_marker = None
    offset = 0
    with sf.SoundFile(capture) as audio:
        rate, frames, channels = audio.samplerate, len(audio), audio.channels
        format_name, subtype = audio.format, audio.subtype
        if frames == 0 or channels != 5:
            raise ValueError("capture must contain nonempty five-channel audio")
        while offset < frames:
            block = audio.read(min(block_frames, frames - offset),
                               dtype="float32", always_2d=True)
            if len(block) == 0:
                raise ValueError("truncated capture")
            if not np.isfinite(block).all():
                raise ValueError("nonfinite capture sample")
            ch0, marker = block[:, 0], block[:, 4]
            absolute = np.abs(ch0)
            peak = max(peak, float(np.max(absolute)))
            marker_peak = max(marker_peak, float(np.max(marker)))
            samples64 = ch0.astype(np.float64)
            sum_sq += float(np.dot(samples64, samples64))
            for name, threshold in thresholds.items():
                if activity[name] is None:
                    hits = np.flatnonzero(absolute > threshold)
                    if hits.size:
                        activity[name] = offset + int(hits[0])
            trackers["zero_runs"].feed(ch0 == 0, offset)
            trackers["near_silence_runs"].feed(absolute < 1e-4, offset)
            trackers["eq_1"].feed(marker == 1, offset)
            trackers["ge_0_99"].feed(marker >= 0.99, offset)
            trackers["ge_0_5"].feed(marker >= 0.5, offset)
            trackers["nonzero"].feed(marker != 0, offset)
            if previous_marker is not None and float(marker[0]) - previous_marker > 0.5:
                steps += 1
            steps += int(np.count_nonzero(np.diff(marker.astype(np.float64)) > 0.5))
            previous_marker = float(marker[-1])
            offset += len(block)
    results = {name: tracker.finish(frames) for name, tracker in trackers.items()}
    duration = frames / rate
    return {
        "schema_version": 1, "descriptive_only": True, "runtime_pass_disabled": True,
        "capture": {"sample_rate": rate, "channels": channels, "frames": frames,
                    "duration_s": duration, "format": format_name, "subtype": subtype,
                    "all_finite": True},
        "audio": {"peak_abs": peak, "rms": math.sqrt(sum_sq / frames),
                  "first_activity_frame": activity, "zero_runs": results["zero_runs"],
                  "near_silence_runs": results["near_silence_runs"]},
        "marker": {"peak": marker_peak, "positive_steps_gt_0_5": steps,
                   "regions": {name: results[name] for name in
                               ("eq_1", "ge_0_99", "ge_0_5", "nonzero")}},
        "timing": {"capture_duration_s": duration, "capture_closed_wall_s": wall,
                   "supervisor_wall_clock_s": supervisor, "clock_drift_concluded": False},
        "resources": {"scsynth_rss_kib_max": rss_max, "scsynth_rss_samples": rss_samples,
                      "rss_time_series_available": False},
        "metadata": {"probe_completed": meta_data.get("probe_completed"),
                     "mode": meta_data.get("mode")},
    }


def _inside(path, parent):
    return path == parent or parent in path.parents


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("capture", "report", "progress", "meta", "archive-root", "out-json"):
        parser.add_argument("--" + flag, required=True)
    args = parser.parse_args(argv)
    output = Path(args.out_json)
    created = False
    try:
        capture = Path(args.capture).resolve(strict=True)
        archive = Path(args.archive_root).resolve(strict=True)
        if not archive.is_dir() or not _inside(capture, archive):
            raise ValueError("capture must be inside archive root")
        parent = output.parent.resolve(strict=True)
        resolved_output = parent / output.name
        if _inside(resolved_output, archive) or _inside(resolved_output, capture.parent):
            raise ValueError("output must be outside archive and capture directory")
        if os.path.lexists(output):
            raise FileExistsError(f"output already exists: {output}")
        result = characterize(capture, args.report, args.progress, args.meta)
        serialized = json.dumps(result, sort_keys=True, allow_nan=False)
        fd = os.open(resolved_output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        created = True
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(serialized)
        except BaseException:
            # fdopen may itself fail before taking ownership of the descriptor.
            try:
                os.close(fd)
            except OSError:
                pass
            raise
    except (OSError, ValueError, TypeError) as exc:
        if created:
            resolved_output.unlink(missing_ok=True)
        print(f"characterize_capture: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
