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

    # Read progress text - strict UTF-8
    try:
        with open(progress, 'rb') as f:
            progress_bytes = f.read()
        progress_lines = progress_bytes.decode('utf-8')
    except (OSError, UnicodeDecodeError) as e:
        raise ValueError(f"Cannot read progress: {e}")

    # Read meta JSON - must be a dict
    try:
        with open(meta, 'r') as f:
            meta_data = json.load(f)
        if not isinstance(meta_data, dict):
            raise ValueError(f"Meta JSON must be an object, got {type(meta_data).__name__}")
    except (json.JSONDecodeError, OSError, ValueError) as e:
        raise ValueError(f"Invalid meta JSON: {e}")

    # Validate metadata fields are not nonfinite
    # Only check numeric fields in report_data (not bool)
    for key in ["supervisor_wall_clock_s", "scsynth_rss_kib_max", "scsynth_rss_samples"]:
        val = report_data.get(key)
        if val is not None and not isinstance(val, bool):
            if isinstance(val, (int, float)) and not np.isfinite(val):
                raise ValueError(f"Report field {key} contains nonfinite value")

    # Check capture exists (but don't resolve yet for symlink check)
    capture_path = Path(capture)
    if not capture_path.exists():
        raise ValueError(f"Capture path does not exist: {capture}")
    if capture_path.is_symlink():
        raise ValueError(f"Capture path is a symlink: {capture}")

    # Single streaming pass - open audio file once
    audio_file = sf.SoundFile(capture)
    try:
        sample_rate = audio_file.samplerate
        channels = audio_file.channels
        frames = len(audio_file)

        if frames == 0:
            raise ValueError("Capture has zero frames")
        if channels != 5:
            raise ValueError(f"Capture must have 5 channels, got {channels}")

        format_name = audio_file.format
        subtype = audio_file.subtype

        # State for streaming
        ch0_rms_acc = 0.0  # float64
        peak_abs = 0.0
        first_activity_frame = None
        prev_ch4 = None
        positive_steps = 0

        # Run accumulators
        zero_runs = []  # List of (start, end)
        near_silence_runs = []
        eq_1_runs = []
        ge_0_99_runs = []
        ge_0_5_runs = []
        nonzero_runs = []

        # Open run tracking - start position of ongoing run, or None
        # Also track if the open run was started in this block (for min_length check)
        open_zero_start = None
        open_near_silence_start = None
        open_eq_1_start = None
        open_ge_0_99_start = None
        open_ge_0_5_start = None
        open_nonzero_start = None

        # Track original start of partial runs (for cross-block extension)
        # This is the start of the partial run BEFORE it meets min_length
        open_zero_partial_start = None
        open_near_silence_partial_start = None
        open_eq_1_partial_start = None
        open_ge_0_99_partial_start = None
        open_ge_0_5_partial_start = None
        open_nonzero_partial_start = None

        # Track if we're extending an open run (True) or adding a new run (False)
        open_zero_extending = False
        open_near_silence_extending = False
        open_eq_1_extending = False
        open_ge_0_99_extending = False
        open_ge_0_5_extending = False
        open_nonzero_extending = False

        pos = 0
        audio_file.seek(0)

        while pos < frames:
            block_size = min(block_frames, frames - pos)
            data = audio_file.read(block_size, dtype=np.float32, always_2d=True)

            ch0 = data[:, 0]
            ch4 = data[:, 4]

            # Check for nonfinite samples in this block
            if not np.all(np.isfinite(data)):
                raise ValueError("Capture contains nonfinite samples")

            # Accumulate RMS (float64) - vectorized
            ch0_rms_acc += np.sum(ch0.astype(np.float64) ** 2)

            # Peak abs (vectorized)
            block_peak = float(np.max(np.abs(ch0)))
            if block_peak > peak_abs:
                peak_abs = block_peak

            # First activity frame (only set once)
            if first_activity_frame is None:
                mask = np.abs(ch0) > 0.0
                if np.any(mask):
                    first_activity_frame = int(pos + np.argmax(mask))

            # Update all six run trackers with vectorized boolean masks
            # Vectorized transition detection using extended mask
            def track_runs(block_mask, open_start, open_extending, open_partial_start,
                          min_length, runs_list):
                """Track runs in a block, handling cross-block runs.

                Returns (new_open_start, new_open_extending, new_partial_start) for next block.
                """
                extended = np.concatenate([[False], block_mask, [False]])
                diffs = np.diff(extended.astype(np.int32))
                starts = np.where(diffs == 1)[0] + pos
                ends = np.where(diffs == -1)[0] - 1 + pos

                if len(ends) == 0:
                    return (None, False, None)  # No runs in this block

                # If we have an open run and the first sample is True, extend it
                if open_start is not None and block_mask[0]:
                    # The first run in this block extends the open run
                    first_run_end = ends[0]
                    # Use partial start if available (for runs that started partial)
                    run_start = open_partial_start if open_partial_start is not None else open_start
                    extended_length = first_run_end - run_start + 1
                    if extended_length >= min_length:
                        # Check if the run is already in the list
                        if len(runs_list) > 0:
                            # Extend the last run
                            last_start, last_end = runs_list[-1]
                            runs_list[-1] = (last_start, first_run_end)
                        else:
                            # Add the run for the first time (this is the case when the partial
                            # run just now meets min_length after extension)
                            runs_list.append((run_start, first_run_end))
                    else:
                        # Still partial, keep open
                        pass

                    # Check if the run continues beyond this block
                    if block_mask[-1]:
                        # Run continues - set open_start for next block
                        return (ends[-1] + 1 if len(ends) > 1 else None, True, open_partial_start)
                    else:
                        # Run ended - clear open_start
                        return (None, False, None)

                # Process all runs in this block
                new_open_start = None
                new_open_extending = False
                new_partial_start = None
                for i, (s, e) in enumerate(zip(starts, ends)):
                    length = e - s + 1
                    if length >= min_length:
                        runs_list.append((s, e))
                    if i == len(ends) - 1 and block_mask[-1]:
                        # Last run continues to next block
                        # Track the original start of partial runs
                        new_partial_start = s if length < min_length else None
                        new_open_start = ends[-1] + 1
                        new_open_extending = True

                return (new_open_start, new_open_extending, new_partial_start)

            # Process each tracker
            (open_zero_start, open_zero_extending, open_zero_partial_start) = track_runs(
                ch0 == 0.0, open_zero_start, open_zero_extending, open_zero_partial_start,
                1, zero_runs)
            (open_near_silence_start, open_near_silence_extending, open_near_silence_partial_start) = track_runs(
                np.abs(ch0) < 1e-4, open_near_silence_start, open_near_silence_extending, open_near_silence_partial_start,
                256, near_silence_runs)
            (open_eq_1_start, open_eq_1_extending, open_eq_1_partial_start) = track_runs(
                ch4 == 1.0, open_eq_1_start, open_eq_1_extending, open_eq_1_partial_start,
                1, eq_1_runs)
            (open_ge_0_99_start, open_ge_0_99_extending, open_ge_0_99_partial_start) = track_runs(
                ch4 >= 0.99, open_ge_0_99_start, open_ge_0_99_extending, open_ge_0_99_partial_start,
                1, ge_0_99_runs)
            (open_ge_0_5_start, open_ge_0_5_extending, open_ge_0_5_partial_start) = track_runs(
                ch4 >= 0.5, open_ge_0_5_start, open_ge_0_5_extending, open_ge_0_5_partial_start,
                1, ge_0_5_runs)
            (open_nonzero_start, open_nonzero_extending, open_nonzero_partial_start) = track_runs(
                ch4 != 0.0, open_nonzero_start, open_nonzero_extending, open_nonzero_partial_start,
                1, nonzero_runs)

            # Positive steps - vectorized
            if pos > 0:
                # ch4[1:] - ch4[:-1] for block transitions
                pass
            # Handle first element of block
            if prev_ch4 is not None and len(ch4) > 0:
                if (ch4[0] - prev_ch4) > 0.5:
                    positive_steps += 1

            # Vectorized positive steps for rest of block
            if len(ch4) > 1:
                diffs = ch4[1:] - ch4[:-1]
                positive_steps += int(np.sum(diffs > 0.5))

            prev_ch4 = ch4[-1] if len(ch4) > 0 else None

            pos += block_size

        # Finalize: close any open runs at end of file
        def finalize_runs(open_start, open_partial_start, runs_list, min_length, frames):
            if open_start is not None:
                end_pos = frames - 1
                # Use partial start if available (for runs that started partial)
                run_start = open_partial_start if open_partial_start is not None else open_start
                run_length = end_pos - run_start + 1
                if run_length >= min_length:
                    # Extend the last run
                    last_start, last_end = runs_list[-1]
                    runs_list[-1] = (last_start, end_pos)

        finalize_runs(open_zero_start, open_zero_partial_start, zero_runs, 1, frames)
        finalize_runs(open_near_silence_start, open_near_silence_partial_start, near_silence_runs, 256, frames)
        finalize_runs(open_eq_1_start, open_eq_1_partial_start, eq_1_runs, 1, frames)
        finalize_runs(open_ge_0_99_start, open_ge_0_99_partial_start, ge_0_99_runs, 1, frames)
        finalize_runs(open_ge_0_5_start, open_ge_0_5_partial_start, ge_0_5_runs, 1, frames)
        finalize_runs(open_nonzero_start, open_nonzero_partial_start, nonzero_runs, 1, frames)

        # Compute RMS from accumulated squared values
        rms = float(np.sqrt(ch0_rms_acc / frames))

        # First activity frame thresholds
        audio_file.seek(0)
        pos = 0
        thresholds = {
            "nonzero": 0.0,
            "gt_1e-6": 1e-6,
            "gt_1e-4": 1e-4,
            "gt_1e-3": 1e-3
        }
        first_activity_frame = {}
        found_any = {k: False for k in thresholds}

        while pos < frames and not all(found_any.values()):
            block_size = min(block_frames, frames - pos)
            data = audio_file.read(block_size, dtype=np.float32, always_2d=True)
            ch0 = data[:, 0]

            for key, threshold in thresholds.items():
                if not found_any[key]:
                    mask = np.abs(ch0) > threshold
                    if np.any(mask):
                        first_activity_frame[key] = int(pos + np.argmax(mask))
                        found_any[key] = True

            pos += block_size

        # Fill in None for thresholds with no activity
        for key in thresholds:
            if not found_any[key]:
                first_activity_frame[key] = None

        # Compute peak marker (vectorized)
        audio_file.seek(0)
        peak_marker = 0.0
        pos = 0
        while pos < frames:
            block_size = min(block_frames, frames - pos)
            data = audio_file.read(block_size, dtype=np.float32, always_2d=True)
            if len(data) == 0:
                break
            ch4 = data[:, 4]
            block_peak = float(np.max(np.abs(ch4)))
            if block_peak > peak_marker:
                peak_marker = block_peak
            if len(data) < block_size:
                break
            pos += block_size

        # Format results
        def format_runs(runs_list, max_runs):
            count = len(runs_list)
            sample_count = sum(end - start + 1 for start, end in runs_list)
            truncated = count > max_runs
            runs = [{"start": int(s), "end": int(e)} for s, e in runs_list[:max_runs]]
            return {"count": count, "sample_count": sample_count, "runs": runs, "truncated": truncated}

        zero_runs_info = format_runs(zero_runs, max_runs)
        near_silence_runs_info = format_runs(near_silence_runs, max_runs)
        regions = {
            "eq_1": format_runs(eq_1_runs, max_runs),
            "ge_0_99": format_runs(ge_0_99_runs, max_runs),
            "ge_0_5": format_runs(ge_0_5_runs, max_runs),
            "nonzero": format_runs(nonzero_runs, max_runs),
        }

    finally:
        audio_file.close()

    # Timing info
    capture_closed_wall_s = _parse_progress_time(progress_lines)

    # Resources info
    supervisor_wall_clock_s = report_data.get("supervisor_wall_clock_s")
    if supervisor_wall_clock_s is not None:
        supervisor_wall_clock_s = float(supervisor_wall_clock_s)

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
            "duration_s": frames / sample_rate,
            "format": format_name,
            "subtype": subtype,
            "all_finite": True,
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
            "capture_duration_s": frames / sample_rate,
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


def _parse_progress_time(progress_text):
    """Parse capture_closed_wall_s from progress text.

    Looks for lines like "capture_closed wall=18.032519406"
    """
    for line in progress_text.strip().split('\n'):
        line = line.strip()
        if line.startswith("capture_closed wall="):
            try:
                val = float(line.split("=", 1)[1])
                if not np.isfinite(val):
                    raise ValueError(f"Nonfinite value in progress: {val}")
                return val
            except (ValueError, IndexError) as e:
                raise ValueError(f"Invalid progress time format: {e}")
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

    # Check all inputs exist (symlink check before resolve)
    for p in [args.capture, args.report, args.progress, args.meta]:
        path = Path(p)
        if not path.exists():
            print(f"Error: input path does not exist: {p}", file=sys.stderr)
            sys.exit(1)

    # Check output does not exist (symlink check first)
    out_path_original = Path(args.out_json)
    if out_path_original.is_symlink():
        print(f"Error: output path is a symlink: {args.out_json}", file=sys.stderr)
        sys.exit(1)
    if out_path.exists():
        print(f"Error: output path already exists: {args.out_json}", file=sys.stderr)
        sys.exit(1)

    # CLI does all validation BEFORE os.open
    # 1. Validate parameters
    if args.block_frames <= 0:
        print(f"Error: block_frames must be positive", file=sys.stderr)
        sys.exit(1)
    if args.max_runs < 0:
        print(f"Error: max_runs must be non-negative", file=sys.stderr)
        sys.exit(1)

    # 2. Validate JSON inputs
    try:
        with open(report_path, 'r') as f:
            report_data = json.load(f)
        if not isinstance(report_data, dict):
            print(f"Error: Report JSON must be an object", file=sys.stderr)
            sys.exit(1)
    except (json.JSONDecodeError, OSError) as e:
        print(f"Error: invalid report JSON: {e}", file=sys.stderr)
        sys.exit(1)

    try:
        with open(meta_path, 'r') as f:
            meta_data = json.load(f)
        if not isinstance(meta_data, dict):
            print(f"Error: Meta JSON must be an object", file=sys.stderr)
            sys.exit(1)
    except (json.JSONDecodeError, OSError) as e:
        print(f"Error: invalid meta JSON: {e}", file=sys.stderr)
        sys.exit(1)

    # 3. Validate metadata fields (no nonfinite, no bool numeric)
    for key in ["supervisor_wall_clock_s", "scsynth_rss_kib_max", "scsynth_rss_samples"]:
        val = report_data.get(key)
        if val is not None and not isinstance(val, bool):
            if isinstance(val, (int, float)) and not np.isfinite(val):
                print(f"Error: Report field {key} contains nonfinite value", file=sys.stderr)
                sys.exit(1)

    # 4. Read and validate progress (strict UTF-8, no nonfinite)
    try:
        with open(progress_path, 'rb') as f:
            progress_bytes = f.read()
        progress_lines = progress_bytes.decode('utf-8')
    except (OSError, UnicodeDecodeError) as e:
        print(f"Error: cannot read progress: {e}", file=sys.stderr)
        sys.exit(1)

    try:
        _parse_progress_time(progress_lines)
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    # 5. Validate capture exists and is not symlink
    if capture_path.is_symlink():
        print(f"Error: capture path is a symlink: {args.capture}", file=sys.stderr)
        sys.exit(1)

    # 6. Run characterize and generate JSON
    result = characterize(
        args.capture,
        args.report,
        args.progress,
        args.meta,
        block_frames=args.block_frames,
        max_runs=args.max_runs
    )

    output_json = json.dumps(result, sort_keys=True, allow_nan=False)

    # Now do os.open O_EXCL - CLI validation is complete
    created = False
    fd = None
    try:
        # First try to create the file
        try:
            fd = os.open(str(out_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
            created = True
        except FileExistsError:
            print(f"Error: output path already exists: {args.out_json}", file=sys.stderr)
            sys.exit(1)

        # Write using fdopen for buffered write
        try:
            with os.fdopen(fd, 'w', encoding='utf-8') as f:
                f.write(output_json)
            fd = None  # fd is closed by fdopen context manager
        except Exception:
            # If write fails, remove the file we created
            if created:
                try:
                    out_path.unlink()
                except OSError:
                    pass
            raise

    except ValueError as e:
        # Remove file only if we created it
        if created:
            try:
                out_path.unlink()
            except OSError:
                pass
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    except OSError as e:
        # Remove file only if we created it
        if created:
            try:
                out_path.unlink()
            except OSError:
                pass
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    except Exception:
        # Remove file only if we created it
        if created:
            try:
                out_path.unlink()
            except OSError:
                pass
        raise


if __name__ == "__main__":
    main()