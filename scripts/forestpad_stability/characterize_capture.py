"""Offline capture characterization implementation.

This module implements the frozen characterization interface for offline
analysis of capture files. It streams audio data in blocks, computes
descriptive statistics, and outputs a JSON report without modifying inputs.

No live JACK, audio device/playback, model loading, or subprocess calls.
All processing is done offline with streaming blocks <= block_frames.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf


def characterize(capture, report, progress, meta, *, block_frames=262144,
                 max_runs=100) -> dict:
    """Read input paths without modifying them; return the characterization schema.

    Args:
        capture: Path to the capture WAV file (must exist, readable, 5 channels).
        report: Path to the report JSON file (must exist, valid JSON).
        progress: Path to the progress text file (must exist, readable).
        meta: Path to the meta JSON file (must exist, valid JSON).
        block_frames: Maximum frames per streaming block (default 262144).
        max_runs: Maximum number of runs to report (default 100).

    Returns:
        dict: Characterization result following the schema.

    Raises:
        ValueError: For invalid parameters, zero frames, wrong channel count,
                    nonfinite samples, or input file issues.
    """
    # Validate parameters
    if block_frames <= 0:
        raise ValueError("block_frames must be positive")
    if max_runs < 0:
        raise ValueError("max_runs must be non-negative")

    # Read report JSON - must be a dict
    try:
        with open(report, 'r') as f:
            report_data = json.load(f)
        if not isinstance(report_data, dict):
            raise ValueError(f"Report JSON must be an object, got {type(report_data).__name__}")
    except (json.JSONDecodeError, OSError, ValueError) as e:
        raise ValueError(f"Invalid report JSON: {e}")

    # Read progress text
    try:
        with open(progress, 'r') as f:
            progress_lines = f.read()
    except OSError as e:
        raise ValueError(f"Cannot read progress: {e}")

    # Read meta JSON - must be a dict
    try:
        with open(meta, 'r') as f:
            meta_data = json.load(f)
        if not isinstance(meta_data, dict):
            raise ValueError(f"Meta JSON must be an object, got {type(meta_data).__name__}")
    except (json.JSONDecodeError, OSError, ValueError) as e:
        raise ValueError(f"Invalid meta JSON: {e}")

    # Check capture exists before trying to open
    capture_path = Path(capture)
    if not capture_path.exists():
        raise ValueError(f"Capture path does not exist: {capture}")
    if capture_path.is_symlink():
        raise ValueError(f"Capture path is a symlink: {capture}")

    # Read capture audio
    try:
        with sf.SoundFile(capture) as audio_file:
            sample_rate = audio_file.samplerate
            channels = audio_file.channels
            frames = len(audio_file)
            format_name = audio_file.format
            subtype = audio_file.subtype
            # Check all_finite by streaming
            all_finite = True
            audio_file.seek(0)
            pos = 0
            while pos < frames:
                block_size = min(block_frames, frames - pos)
                data = audio_file.read(block_size, dtype=np.float32, always_2d=True)
                if not np.all(np.isfinite(data)):
                    all_finite = False
                    break
                pos += block_size
    except OSError as e:
        raise ValueError(f"Cannot read capture: {e}")

    # Validate capture properties
    if frames == 0:
        raise ValueError("Capture has zero frames")
    if channels != 5:
        raise ValueError(f"Capture must have 5 channels, got {channels}")

    # Re-read audio for analysis (all_finite already checked)
    try:
        with sf.SoundFile(capture) as audio_file:
            data = audio_file.read(frames, dtype=np.float32, always_2d=True)
    except OSError as e:
        raise ValueError(f"Cannot re-read capture: {e}")

    # Validate no nonfinite samples
    if not np.all(np.isfinite(data)):
        raise ValueError("Capture contains nonfinite samples")

    duration_s = frames / sample_rate

    # Audio analysis
    ch0 = data[:, 0]
    peak_abs = float(np.max(np.abs(ch0)))

    # RMS of channel 0 (the activity channel)
    rms = float(np.sqrt(np.mean(ch0 ** 2)))

    # First activity frame thresholds
    thresholds = {
        "nonzero": 0.0,
        "gt_1e-6": 1e-6,
        "gt_1e-4": 1e-4,
        "gt_1e-3": 1e-3
    }
    first_activity_frame = {}
    for key, threshold in thresholds.items():
        mask = np.abs(ch0) > threshold
        if np.any(mask):
            first_activity_frame[key] = int(np.argmax(mask))
        else:
            first_activity_frame[key] = None

    # Zero runs (exactly zero, min length 1)
    # Near-silence runs (abs < 1e-4, min length 256)
    zero_runs_info = _find_runs(data[:, 0] == 0.0, 1, max_runs)
    near_silence_runs_info = _find_runs(np.abs(data[:, 0]) < 1e-4, 256, max_runs)

    # Marker analysis (channel 4)
    ch4 = data[:, 4]

    # Peak marker value
    peak_marker = float(np.max(ch4))

    # Positive steps: ch4[i] - ch4[i-1] > 0.5 for i >= 1
    positive_steps = 0
    prev_ch4 = ch4[0]
    for i in range(1, len(ch4)):
        if ch4[i] - prev_ch4 > 0.5:
            positive_steps += 1
        prev_ch4 = ch4[i]

    # Marker regions
    regions = {
        "eq_1": _find_runs(ch4 == 1.0, 1, max_runs),
        "ge_0_99": _find_runs(ch4 >= 0.99, 1, max_runs),
        "ge_0_5": _find_runs(ch4 >= 0.5, 1, max_runs),
        "nonzero": _find_runs(ch4 != 0.0, 1, max_runs),
    }

    # Timing info
    capture_closed_wall_s = _parse_progress_time(progress_lines)
    supervisor_wall_clock_s = report_data.get("supervisor_wall_clock_s")
    if supervisor_wall_clock_s is not None:
        supervisor_wall_clock_s = float(supervisor_wall_clock_s)

    # Resources info
    scsynth_rss_kib_max = report_data.get("scsynth_rss_kib_max")
    if scsynth_rss_kib_max is not None:
        scsynth_rss_kib_max = int(scsynth_rss_kib_max)

    scsynth_rss_samples = report_data.get("scsynth_rss_samples")
    if scsynth_rss_samples is not None:
        scsynth_rss_samples = int(scsynth_rss_samples)

    # Metadata
    probe_completed = meta_data.get("probe_completed")
    mode = meta_data.get("mode")

    result = {
        "schema_version": 1,
        "descriptive_only": True,
        "runtime_pass_disabled": True,
        "capture": {
            "sample_rate": sample_rate,
            "channels": channels,
            "frames": frames,
            "duration_s": duration_s,
            "format": format_name,
            "subtype": subtype,
            "all_finite": all_finite,
        },
        "audio": {
            "peak_abs": peak_abs,
            "rms": rms,
            "first_activity_frame": first_activity_frame,
            "zero_runs": zero_runs_info,
            "near_silence_runs": near_silence_runs_info,
        },
        "marker": {
            "peak": peak_marker,
            "positive_steps_gt_0_5": positive_steps,
            "regions": regions,
        },
        "timing": {
            "capture_duration_s": duration_s,
            "capture_closed_wall_s": capture_closed_wall_s,
            "supervisor_wall_clock_s": supervisor_wall_clock_s,
            "clock_drift_concluded": False,
        },
        "resources": {
            "scsynth_rss_kib_max": scsynth_rss_kib_max,
            "scsynth_rss_samples": scsynth_rss_samples,
            "rss_time_series_available": False,
        },
        "metadata": {
            "probe_completed": probe_completed,
            "mode": mode,
        },
    }

    return result


def _find_runs(condition_array, min_length, max_runs):
    """Find contiguous runs where condition is True.

    Args:
        condition_array: Boolean array of condition.
        min_length: Minimum run length to include.
        max_runs: Maximum number of runs to return.

    Returns:
        dict with count, sample_count, runs (list of {start, end}), truncated.
    """
    if len(condition_array) == 0:
        return {"count": 0, "sample_count": 0, "runs": [], "truncated": False}

    # Find run boundaries
    # Extend with False at both ends to detect boundary transitions
    extended = np.concatenate([[False], condition_array, [False]])
    diffs = np.diff(extended.astype(np.int32))

    starts = np.where(diffs == 1)[0]
    ends = np.where(diffs == -1)[0] - 1  # inclusive end

    # Filter by min_length and count
    valid_indices = []
    total_samples = 0
    for i, (s, e) in enumerate(zip(starts, ends)):
        length = e - s + 1
        if length >= min_length:
            valid_indices.append(i)
            total_samples += length

    count = len(valid_indices)

    # Build runs list up to max_runs
    runs = []
    truncated = False
    for i in valid_indices[:max_runs]:
        s = starts[i]
        e = ends[i]
        runs.append({"start": int(s), "end": int(e)})

    if len(valid_indices) > max_runs:
        truncated = True

    return {
        "count": count,
        "sample_count": total_samples,
        "runs": runs,
        "truncated": truncated,
    }


def _parse_progress_time(progress_text):
    """Parse capture_closed_wall_s from progress text.

    Looks for lines like "capture_closed wall=18.032519406"
    """
    for line in progress_text.strip().split('\n'):
        line = line.strip()
        if line.startswith("capture_closed wall="):
            try:
                return float(line.split("=", 1)[1])
            except (ValueError, IndexError):
                return None
    return None


def main():
    parser = argparse.ArgumentParser(
        description="Offline capture characterization"
    )
    parser.add_argument("--capture", required=True, help="Path to capture WAV")
    parser.add_argument("--report", required=True, help="Path to report JSON")
    parser.add_argument("--progress", required=True, help="Path to progress TXT")
    parser.add_argument("--meta", required=True, help="Path to meta JSON")
    parser.add_argument("--archive-root", required=True,
                        help="Protected archive root directory")
    parser.add_argument("--out-json", required=True, help="Output JSON path")

    # Additional non-spec parameters for flexibility
    parser.add_argument("--block-frames", type=int, default=262144,
                        help="Max frames per streaming block")
    parser.add_argument("--max-runs", type=int, default=100,
                        help="Max number of runs to report")

    args = parser.parse_args()

    # Validate archive root
    archive_root = Path(args.archive_root).resolve()

    # Resolve and validate capture path
    capture_path = Path(args.capture).resolve()
    report_path = Path(args.report).resolve()
    progress_path = Path(args.progress).resolve()
    meta_path = Path(args.meta).resolve()
    out_path = Path(args.out_json).resolve()
    out_path_original = Path(args.out_json)  # Keep original for symlink check

    # Check capture is inside archive root
    try:
        capture_path.relative_to(archive_root)
    except ValueError:
        print(f"Error: capture path {args.capture} is not inside archive root {args.archive_root}",
              file=sys.stderr)
        sys.exit(1)

    # Check output is not inside archive root or capture's parent
    try:
        out_path.relative_to(archive_root)
        print(f"Error: output path {args.out_json} is inside archive root {args.archive_root}",
              file=sys.stderr)
        sys.exit(1)
    except ValueError:
        pass  # Expected - output must be outside archive root

    # Check output is not in capture's parent directory
    try:
        out_path.relative_to(capture_path.parent)
        print(f"Error: output path {args.out_json} is inside capture's parent directory",
              file=sys.stderr)
        sys.exit(1)
    except ValueError:
        pass  # Expected - output must be outside capture parent

    # Check all inputs exist and are readable
    for p in [capture_path, report_path, progress_path, meta_path]:
        if not p.exists():
            print(f"Error: input path does not exist: {p}", file=sys.stderr)
            sys.exit(1)
        # Reject symlinks for inputs
        if p.is_symlink():
            print(f"Error: input path is a symlink: {p}", file=sys.stderr)
            sys.exit(1)

    # Check output does not exist (and not a symlink)
    # is_symlink() returns True for broken symlinks too
    if out_path_original.is_symlink():
        print(f"Error: output path is a symlink: {args.out_json}", file=sys.stderr)
        sys.exit(1)
    if out_path.exists():
        print(f"Error: output path already exists: {args.out_json}", file=sys.stderr)
        sys.exit(1)

    # Read and validate input files (JSON parsing)
    try:
        with open(report_path, 'r') as f:
            json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        print(f"Error: invalid report JSON: {e}", file=sys.stderr)
        sys.exit(1)

    try:
        with open(meta_path, 'r') as f:
            json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        print(f"Error: invalid meta JSON: {e}", file=sys.stderr)
        sys.exit(1)

    # Read progress (must be readable UTF-8)
    try:
        with open(progress_path, 'r') as f:
            progress_text = f.read()
    except OSError as e:
        print(f"Error: cannot read progress: {e}", file=sys.stderr)
        sys.exit(1)

    try:
        # Characterize
        result = characterize(
            args.capture,
            args.report,
            args.progress,
            args.meta,
            block_frames=args.block_frames,
            max_runs=args.max_runs
        )

        # Serialize to string first
        output_json = json.dumps(result, sort_keys=True, allow_nan=False)

        # Write atomically: create with O_CREAT|O_EXCL
        # Open for writing, then write, then close
        fd = os.open(str(out_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        try:
            os.write(fd, output_json.encode('utf-8'))
        finally:
            os.close(fd)

    except ValueError as e:
        # Remove partial output if exists
        if out_path.exists():
            try:
                out_path.unlink()
            except OSError:
                pass
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    except OSError as e:
        # Remove partial output if exists
        if out_path.exists():
            try:
                out_path.unlink()
            except OSError:
                pass
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
