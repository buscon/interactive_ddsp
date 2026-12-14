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
    # probe_completed (bool) and mode (str) - only check numeric fields in meta
    # report fields: supervisor_wall_clock_s, scsynth_rss_kib_max, scsynth_rss_samples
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

    # Open audio file and validate
    audio_file = None
    try:
        audio_file = sf.SoundFile(capture)
        sample_rate = audio_file.samplerate
        channels = audio_file.channels
        frames = len(audio_file)

        if frames == 0:
            raise ValueError("Capture has zero frames")
        if channels != 5:
            raise ValueError(f"Capture must have 5 channels, got {channels}")

        format_name = audio_file.format
        subtype = audio_file.subtype

        # First pass: check all_finite by streaming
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

        if not all_finite:
            raise ValueError("Capture contains nonfinite samples")

    except OSError as e:
        raise ValueError(f"Cannot read capture: {e}")
    finally:
        if audio_file is not None:
            audio_file.close()

    # Second pass: compute all metrics in a single streaming pass
    # Use float64 for accumulating squared RMS
    ch0_rms_acc = 0.0
    peak_abs = 0.0
    first_activity_frame = None
    zero_run_start = None
    zero_runs = []
    near_silence_run_start = None
    near_silence_runs = []
    prev_ch4 = None
    positive_steps = 0

    audio_file = sf.SoundFile(capture)
    audio_file.seek(0)
    pos = 0

    try:
        while pos < frames:
            block_size = min(block_frames, frames - pos)
            data = audio_file.read(block_size, dtype=np.float32, always_2d=True)

            ch0 = data[:, 0]
            ch4 = data[:, 4]

            # Accumulate RMS (float64)
            ch0_rms_acc += np.sum(ch0.astype(np.float64) ** 2)

            # Peak abs (float32, then convert to float)
            block_peak = float(np.max(np.abs(ch0)))
            if block_peak > peak_abs:
                peak_abs = block_peak

            # First activity frame (only set once)
            if first_activity_frame is None:
                mask = np.abs(ch0) > 0.0
                if np.any(mask):
                    first_activity_frame = int(pos + np.argmax(mask))

            # Zero runs across blocks (min 1)
            is_zero = (ch0 == 0.0)
            for i, val in enumerate(is_zero):
                if val:
                    if zero_run_start is None:
                        zero_run_start = pos + i
                else:
                    if zero_run_start is not None:
                        if (pos + i) - zero_run_start >= 1:
                            zero_runs.append((zero_run_start, (pos + i) - 1))
                        zero_run_start = None
            # Carry over for next block
            if is_zero[-1] and zero_run_start is not None:
                pass  # Continue the run
            elif not is_zero[-1]:
                zero_run_start = None

            # Near-silence runs (min 256)
            is_near_silence = (np.abs(ch0) < 1e-4)
            for i, val in enumerate(is_near_silence):
                if val:
                    if near_silence_run_start is None:
                        near_silence_run_start = pos + i
                else:
                    if near_silence_run_start is not None:
                        if (pos + i) - near_silence_run_start >= 256:
                            near_silence_runs.append((near_silence_run_start, (pos + i) - 1))
                        near_silence_run_start = None
            # Carry over for next block
            if is_near_silence[-1] and near_silence_run_start is not None:
                pass  # Continue the run
            elif not is_near_silence[-1]:
                near_silence_run_start = None

            # Marker analysis - positive steps need to be counted once per transition
            for i in range(len(ch4)):
                ch4_val = ch4[i]
                # Positive step: ch4[i] - ch4[i-1] > 0.5
                if prev_ch4 is not None and (ch4_val - prev_ch4) > 0.5:
                    positive_steps += 1
                prev_ch4 = ch4_val

            pos += block_size

        # Close any open runs at end of file
        if zero_run_start is not None:
            end_pos = frames - 1
            if end_pos - zero_run_start + 1 >= 1:
                zero_runs.append((zero_run_start, end_pos))

        if near_silence_run_start is not None:
            end_pos = frames - 1
            if end_pos - near_silence_run_start + 1 >= 256:
                near_silence_runs.append((near_silence_run_start, end_pos))

    finally:
        audio_file.close()

    # Compute RMS from accumulated squared values
    rms = float(np.sqrt(ch0_rms_acc / frames))

    # First activity frame thresholds
    thresholds = {
        "nonzero": 0.0,
        "gt_1e-6": 1e-6,
        "gt_1e-4": 1e-4,
        "gt_1e-3": 1e-3
    }
    first_activity_frame = {}
    # We need to re-run to find all first activity frames
    audio_file = sf.SoundFile(capture)
    audio_file.seek(0)
    pos = 0
    found_any = {k: False for k in thresholds}
    try:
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
    finally:
        audio_file.close()

    # Re-compute marker regions in streaming fashion (only regions, not steps)
    # positive_steps was already computed in the first streaming pass
    eq_1_runs = []
    ge_0_99_runs = []
    ge_0_5_runs = []
    nonzero_runs = []
    prev_ch4 = None
    eq_1_start = None
    ge_0_99_start = None
    ge_0_5_start = None
    nonzero_start = None

    audio_file = sf.SoundFile(capture)
    audio_file.seek(0)
    pos = 0
    try:
        while pos < frames:
            block_size = min(block_frames, frames - pos)
            data = audio_file.read(block_size, dtype=np.float32, always_2d=True)
            ch4 = data[:, 4]

            for i in range(len(ch4)):
                ch4_val = ch4[i]
                is_eq_1 = (ch4_val == 1.0)
                is_ge_0_99 = (ch4_val >= 0.99)
                is_ge_0_5 = (ch4_val >= 0.5)
                is_nonzero = (ch4_val != 0.0)

                # Track eq_1
                if is_eq_1:
                    if eq_1_start is None:
                        eq_1_start = pos + i
                else:
                    if eq_1_start is not None:
                        if (pos + i) - eq_1_start >= 1:
                            eq_1_runs.append((eq_1_start, (pos + i) - 1))
                        eq_1_start = None

                # Track ge_0_99
                if is_ge_0_99:
                    if ge_0_99_start is None:
                        ge_0_99_start = pos + i
                else:
                    if ge_0_99_start is not None:
                        if (pos + i) - ge_0_99_start >= 1:
                            ge_0_99_runs.append((ge_0_99_start, (pos + i) - 1))
                        ge_0_99_start = None

                # Track ge_0_5
                if is_ge_0_5:
                    if ge_0_5_start is None:
                        ge_0_5_start = pos + i
                else:
                    if ge_0_5_start is not None:
                        if (pos + i) - ge_0_5_start >= 1:
                            ge_0_5_runs.append((ge_0_5_start, (pos + i) - 1))
                        ge_0_5_start = None

                # Track nonzero
                if is_nonzero:
                    if nonzero_start is None:
                        nonzero_start = pos + i
                else:
                    if nonzero_start is not None:
                        if (pos + i) - nonzero_start >= 1:
                            nonzero_runs.append((nonzero_start, (pos + i) - 1))
                        nonzero_start = None

            pos += block_size

        # Close any open runs
        if eq_1_start is not None:
            if frames - 1 - eq_1_start + 1 >= 1:
                eq_1_runs.append((eq_1_start, frames - 1))
        if ge_0_99_start is not None:
            if frames - 1 - ge_0_99_start + 1 >= 1:
                ge_0_99_runs.append((ge_0_99_start, frames - 1))
        if ge_0_5_start is not None:
            if frames - 1 - ge_0_5_start + 1 >= 1:
                ge_0_5_runs.append((ge_0_5_start, frames - 1))
        if nonzero_start is not None:
            if frames - 1 - nonzero_start + 1 >= 1:
                nonzero_runs.append((nonzero_start, frames - 1))

    finally:
        audio_file.close()

    # Compute marker peak (max of ch4)
    audio_file = sf.SoundFile(capture)
    audio_file.seek(0)
    peak_marker = 0.0
    try:
        while True:
            block_size = min(block_frames, frames)
            data = audio_file.read(block_size, dtype=np.float32, always_2d=True)
            if len(data) == 0:
                break
            ch4 = data[:, 4]
            block_peak = float(np.max(np.abs(ch4)))
            if block_peak > peak_marker:
                peak_marker = block_peak
            if len(data) < block_size:
                break
    finally:
        audio_file.close()

    # Format run lists with truncation
    def format_runs(runs, max_runs):
        count = len(runs)
        sample_count = sum(end - start + 1 for start, end in runs)
        truncated = count > max_runs
        formatted_runs = [{"start": s, "end": e} for s, e in runs[:max_runs]]
        return {"count": count, "sample_count": sample_count, "runs": formatted_runs, "truncated": truncated}

    zero_runs_info = format_runs(zero_runs, max_runs)
    near_silence_runs_info = format_runs(near_silence_runs, max_runs)
    regions = {
        "eq_1": format_runs(eq_1_runs, max_runs),
        "ge_0_99": format_runs(ge_0_99_runs, max_runs),
        "ge_0_5": format_runs(ge_0_5_runs, max_runs),
        "nonzero": format_runs(nonzero_runs, max_runs),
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
            "duration_s": frames / sample_rate,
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

    # Read progress (must be readable UTF-8) - done in characterize()
    # Characterize will do strict UTF-8 decoding

    # Create output file atomically with O_CREAT|O_EXCL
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

        # Characterize
        result = characterize(
            args.capture,
            args.report,
            args.progress,
            args.meta,
            block_frames=args.block_frames,
            max_runs=args.max_runs
        )

        # Serialize to string
        output_json = json.dumps(result, sort_keys=True, allow_nan=False)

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
