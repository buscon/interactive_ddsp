#!/usr/bin/env python3
"""Read-only, fail-closed Contact D development-data audit.

Reports READY_FOR_DEV only when every development evidence gate passes.
It never claims full training readiness: the sealed D1 test takes
025-030 stay sealed (never opened, hashed or listed) and the
acoustic-alignment diagnostic remains a prominently reported caveat.
"""
import argparse
import csv
import errno
import hashlib
import io
import json
import os
from pathlib import Path
import re
import stat

import numpy as np

TAKE = re.compile(r"contactD_curve_[0-9]{3}\Z")
SUM = re.compile(r"([0-9a-fA-F]{64}) [ *](.+)\Z")

# Documented export geometry at 48 kHz: the signed marker plus the
# limiter latency give the raw shared-stem start of the target.
RATE, MARKER, LIMITER = 48000, 960, 480
AUDIO_START = MARKER + LIMITER            # 1440: raw target start
DOUBLE_SHIFT = 2 * AUDIO_START             # 2880: shift applied twice
FRAME_RATE, HOLD_RATE = 100, 20
BLOCK = RATE // FRAME_RATE                 # 480 samples per 100 Hz frame
FRAMES_PER_OBS = FRAME_RATE // HOLD_RATE   # five frames per 20 Hz row

# Explicit per-take inventory; raw/ and ddsp/ are never listed or globbed.
REQUIRED_TAKE_FILES = ("aligned_controls.npz", "alignment_manifest.json",
                       "audio.wav", "controls.csv", "events.npz", "take.json")

AUDIO_DERIVED_MARKERS = ("derived from audio", "detected from audio",
                         "detected in audio", "extracted from audio",
                         "estimated from audio", "audio-derived",
                         "audio_derived", "from the audio", "audio analysis",
                         "audio envelope", "audio onset detection")
NON_AUDIO_MARKERS = ("events.npz", "tracker", "sensor", "osc", "tick",
                     "marker", "control stream")

GATE_NAMES = ("split", "checksums", "checksum_take_coverage",
              "checksum_completeness", "raw_alignment_metadata",
              "per_take_alignment", "controls_hold", "events_coordinates",
              "event_provenance", "family_grouping", "matched_pairs")


def check(status, detail):
    return {"status": status, "detail": detail}


def aggregate(results, label):
    """Tri-state roll-up: any FAIL wins, else any UNVERIFIABLE, else PASS."""
    fails = [r["detail"] for r in results if r["status"] == "FAIL"]
    if fails:
        return check("FAIL", f"{label}: " + "; ".join(fails[:8]))
    unknown = [r["detail"] for r in results if r["status"] == "UNVERIFIABLE"]
    if unknown:
        return check("UNVERIFIABLE", f"{label}: " + "; ".join(unknown[:8]))
    return check("PASS", f"{label}: all {len(results)} development takes consistent")


def safe_read(root, relative):
    """Open each component without following links; reject nonregular/hard-linked files."""
    relative = str(relative)
    parts = relative.split("/")
    if not parts or any(p in ("", ".", "..") for p in parts) or relative.startswith("/"):
        raise ValueError("unsafe relative path")
    root_parts = Path(os.path.abspath(root)).parts
    if any("830737" in p or "v9" in p.lower() or p.lower() == "test"
           for p in root_parts[1:]):
        raise ValueError("forbidden dataset path")
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open("/", flags)
    try:
        for component in (*root_parts[1:], *parts[:-1]):
            try:
                nxt = os.open(component, flags, dir_fd=fd)
            except OSError as exc:
                if exc.errno == errno.ENOTDIR:
                    try:
                        info = os.stat(component, dir_fd=fd, follow_symlinks=False)
                    except OSError:
                        pass
                    else:
                        if stat.S_ISLNK(info.st_mode):
                            raise OSError(errno.ELOOP, "symlink rejected", component) from exc
                raise
            os.close(fd)
            fd = nxt
        file_fd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
        try:
            info = os.fstat(file_fd)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise ValueError("not a singly-linked regular file")
            with os.fdopen(file_fd, "rb") as stream:
                file_fd = -1
                return stream.read()
        finally:
            if file_fd != -1:
                os.close(file_fd)
    finally:
        os.close(fd)


def read_bytes(root, relative):
    """safe_read wrapper returning (data, error-check)."""
    try:
        return safe_read(root, relative), None
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            return None, check("FAIL", f"symlink rejected: {relative}")
        if exc.errno == errno.ENOENT:
            return None, check("UNVERIFIABLE", f"missing: {relative}")
        return None, check("UNVERIFIABLE", f"unreadable {relative}: {exc}")
    except ValueError as exc:
        return None, check("FAIL", f"unsafe or nonregular file: {relative}: {exc}")


def read_json(root, relative):
    data, err = read_bytes(root, relative)
    if err:
        return None, err
    try:
        return json.loads(data.decode("utf-8")), None
    except (ValueError, UnicodeError) as exc:
        return None, check("FAIL", f"malformed JSON in {relative}: {exc}")


def read_csv_rows(root, relative):
    data, err = read_bytes(root, relative)
    if err:
        return None, err
    try:
        rows = list(csv.reader(io.StringIO(data.decode("utf-8"))))
    except (ValueError, UnicodeError, csv.Error) as exc:
        return None, check("FAIL", f"malformed CSV {relative}: {exc}")
    if not rows:
        return None, check("FAIL", f"empty CSV {relative}")
    return rows, None


def load_npz_bytes(data, label):
    """Load .npz strictly from memory; never np.load(path), never pickles."""
    try:
        with np.load(io.BytesIO(data), allow_pickle=False) as archive:
            return {key: archive[key] for key in archive.files}, None
    except AssertionError:
        raise
    except Exception as exc:  # noqa: BLE001 - any parse failure is fail-closed
        return None, check("FAIL", f"unparseable npz {label}: {type(exc).__name__}: {exc}")


def alignment(record):
    validation = record.get("validation")
    if not isinstance(validation, dict):
        return "UNVERIFIABLE"
    values = (record.get("sample_rate"), record.get("start_sample"),
              validation.get("first_marker"), validation.get("limiter_latency"),
              validation.get("audio_start"))
    rate, start, marker, latency, audio_start = values
    valid = lambda v: type(v) is int and v >= 0
    if ((valid(start) and valid(marker) and start != marker) or
            (all(valid(v) for v in (marker, latency, audio_start))
             and audio_start != marker + latency)):
        return "FAIL"
    if not all(valid(v) for v in values):
        return "UNVERIFIABLE"
    return "PASS" if values == (RATE, MARKER, MARKER, LIMITER, AUDIO_START) else "UNVERIFIABLE"


def alignment_check(record):
    """Tri-state alignment with explicit double-shift / wrong-sign detection."""
    state = alignment(record)
    validation = record.get("validation")
    validation = validation if isinstance(validation, dict) else {}
    marker, latency, audio_start = (validation.get("first_marker"),
                                    validation.get("limiter_latency"),
                                    validation.get("audio_start"))
    valid = lambda v: type(v) is int and v >= 0
    detail = ("marker/limiter metadata only; no acoustic comparison; "
              "no correction is ever applied, let alone twice")
    if state == "FAIL" and all(valid(v) for v in (marker, latency, audio_start)):
        if audio_start in (0, DOUBLE_SHIFT):
            detail = (f"double-shift detected: audio_start={audio_start} "
                      f"(marker {marker} + limiter {latency} applied twice or reset to 0); "
                      "never re-shift an already-aligned export")
        elif audio_start == marker - latency:
            detail = (f"wrong-sign shift detected: audio_start={audio_start} "
                      f"= marker {marker} - limiter {latency}")
        else:
            detail = (f"inconsistent alignment fields: audio_start={audio_start} "
                      f"!= marker {marker} + limiter {latency}")
    return check(state, detail)


def family_grouping(records, sealed):
    """Compare exact development family labels, without inspecting test families."""
    groups = {"train": set(), "val": set()}
    missing = False
    for row in records:
        family, split = row.get("family"), row.get("split")
        if (split not in groups or not isinstance(family, str)
                or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_-]*", family)):
            missing = True
            continue
        groups[split].add(family)
    if groups["train"] & groups["val"]:
        return check("FAIL", "development family label occurs in both train and val")
    if missing or sealed:
        return check("UNVERIFIABLE", "missing/ambiguous labels or sealed test family labels not inspected")
    return check("PASS", "exact development family labels are disjoint across train and val")


def load_split(root, d1):
    try:
        records = json.loads(safe_read(root, "manifest.json"))
    except OSError as exc:
        return None, check("FAIL" if exc.errno == errno.ELOOP else "UNVERIFIABLE",
                            f"manifest unavailable: {exc}")
    except (ValueError, UnicodeError) as exc:
        return None, check("UNVERIFIABLE", f"manifest unavailable: {exc}")
    if not isinstance(records, list) or not records:
        return None, check("FAIL", "manifest must be a nonempty list")
    labels = {}
    for row in records:
        if not isinstance(row, dict):
            return None, check("FAIL", "invalid record")
        take, split = row.get("take"), row.get("split")
        if not isinstance(take, str) or not TAKE.fullmatch(take) or take in labels:
            return None, check("FAIL", "invalid or duplicate take")
        if split not in ("train", "val", "test"):
            return None, check("FAIL", "invalid split")
        # Test rows contribute take/split label metadata only; their payloads
        # are never opened, hashed or listed anywhere below.
        labels[take] = split
    if not any(s == "train" for s in labels.values()) or not any(s == "val" for s in labels.values()):
        return None, check("FAIL", "train and val must be nonempty")
    if sum(s == "test" for s in labels.values()) != (6 if d1 else 0):
        return None, check("FAIL", "unexpected test label count")
    dev = frozenset(t for t, s in labels.items() if s in ("train", "val"))
    sealed = frozenset(t for t, s in labels.items() if s == "test")
    return (dev, sealed, [r for r in records if r["take"] in dev]), check("PASS", "split labels validated")


def verify_sums(root, dev, sealed):
    """Verify listed development checksums; sealed entries are skipped, never opened."""
    result = {"check": None, "skipped": 0, "covered": frozenset(),
              "verified": frozenset(), "sums": {}}
    try:
        lines = safe_read(root, "SHA256SUMS").decode("utf-8").splitlines()
    except OSError as exc:
        status = "FAIL" if exc.errno == errno.ELOOP else "UNVERIFIABLE"
        result["check"] = check(status, f"checksums unavailable: {exc}")
        return result
    except (ValueError, UnicodeError) as exc:
        result["check"] = check("UNVERIFIABLE", f"checksums unavailable: {exc}")
        return result
    skipped, verified, errors, unknown, seen = 0, 0, [], [], set()
    covered, verified_files, sums = set(), set(), {}
    for line in lines:
        match = SUM.fullmatch(line)
        if not match:
            errors.append("malformed checksum")
            continue
        digest, name = match.groups()
        parts = name.split("/")
        if any(p in ("", ".", "..") for p in parts) or name.startswith("/"):
            errors.append("unsafe checksum path")
            continue
        if name in seen:
            errors.append("duplicate checksum path")
            continue
        seen.add(name)
        if len(parts) >= 2 and parts[0] in ("raw", "ddsp") and parts[1] in sealed:
            skipped += 1
            continue
        if any(take in part for part in parts for take in sealed):
            errors.append("sealed identity in unexpected path")
            continue
        # Only known development take paths are eligible, never other package files.
        if (len(parts) < 3 or parts[0] not in ("raw", "ddsp")
                or parts[1] not in dev or any(
                    "830737" in p or "v9" in p.lower() or "test" in p.lower() for p in parts)):
            continue
        sums[name] = digest.lower()
        try:
            data = safe_read(root, name)
        except ValueError:
            errors.append(f"unsafe file: {name}")
            continue
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                errors.append(f"symlink rejected: {name}")
            else:
                unknown.append(f"unreadable file: {name}")
            continue
        verified += 1
        if hashlib.sha256(data).hexdigest() != digest.lower():
            errors.append(f"checksum mismatch: {name}")
        else:
            covered.add(parts[1])
            verified_files.add(name)
    if errors:
        result["check"] = check("FAIL", "; ".join(errors))
    elif unknown or not verified:
        result["check"] = check("UNVERIFIABLE", "; ".join(unknown) or "no eligible checksums")
    else:
        result["check"] = check("PASS", f"{verified} listed development files verified; not a package-wide check")
    result.update(skipped=skipped, covered=frozenset(covered),
                  verified=frozenset(verified_files), sums=sums)
    return result


def required_inventory(sums_result, dev):
    """Every allowlisted dev take must list and verify all required files."""
    required = {f"ddsp/{take}/{name}" for take in dev for name in REQUIRED_TAKE_FILES}
    sums = sums_result["sums"]
    if not sums:
        return check("UNVERIFIABLE",
                     "no eligible development checksum entries; required inventory not established")
    missing = sorted(required - sums.keys())
    if missing:
        return check("FAIL", f"{len(missing)} required development files have no SHA256SUMS entry "
                             f"(e.g. {missing[:3]})")
    bad = sorted(required - sums_result["verified"])
    if bad:
        base = sums_result["check"]["status"]
        return check(base if base in ("FAIL", "UNVERIFIABLE") else "FAIL",
                     f"required development files listed but not verified: {bad[:3]}")
    return check("PASS", f"all {len(required)} required per-take development files listed and verified")


def per_take_alignment(root, take, record, manifest):
    """Validate ddsp/<take>/alignment_manifest.json against the package manifest."""
    rel = f"ddsp/{take}/alignment_manifest.json"
    if not isinstance(manifest, dict):
        return check("UNVERIFIABLE", f"{take}: {rel} not an object")
    if manifest.get("take_id") != take or manifest.get("split") != record.get("split"):
        return check("FAIL", f"{take}: alignment manifest identity mismatch")
    contact = manifest.get("contact")
    validation = record.get("validation")
    if not isinstance(contact, dict) or not isinstance(validation, dict):
        return check("UNVERIFIABLE", f"{take}: contact/validation sections missing")
    for key in ("first_marker", "end_frame", "limiter_latency", "audio_start",
                "audio_end", "gong_samples", "gongs", "n_frames", "raw_frames", "ticks"):
        if key in validation and key in contact and contact[key] != validation[key]:
            return check("FAIL", f"{take}: contact.{key} disagrees with package manifest validation.{key}")
        if key in validation and key not in contact:
            return check("UNVERIFIABLE", f"{take}: validation.{key} absent from per-take manifest")
    rate = manifest.get("sample_rate_hz")
    if type(rate) is not int or rate <= 0:
        return check("UNVERIFIABLE", f"{take}: sample_rate_hz missing/invalid")
    if rate != record.get("sample_rate"):
        return check("FAIL", f"{take}: sample rate disagrees with package manifest")
    marker, latency = contact.get("first_marker"), contact.get("limiter_latency")
    audio_start, audio_end, end_frame = (contact.get("audio_start"),
                                         contact.get("audio_end"), contact.get("end_frame"))
    ints = lambda *vs: all(type(v) is int and v >= 0 for v in vs)
    if not ints(marker, latency, audio_start, audio_end, end_frame):
        return check("UNVERIFIABLE", f"{take}: alignment fields missing/invalid")
    if audio_start != marker + latency:
        if audio_start in (0, DOUBLE_SHIFT):
            return check("FAIL", f"{take}: double-shift (audio_start={audio_start}); "
                                 "never re-apply the 1440 shift to an aligned export")
        if audio_start == marker - latency:
            return check("FAIL", f"{take}: wrong-sign shift (audio_start={audio_start})")
        return check("FAIL", f"{take}: audio_start {audio_start} != marker {marker} + limiter {latency}")
    if audio_end != end_frame + latency:
        return check("FAIL", f"{take}: audio_end {audio_end} != end_frame {end_frame} + limiter {latency}")
    if record.get("start_sample") != marker or record.get("control_end_exclusive") != end_frame:
        return check("FAIL", f"{take}: start/end disagree with package manifest")
    if (rate, marker, latency, audio_start) != (RATE, MARKER, LIMITER, AUDIO_START):
        return check("UNVERIFIABLE", f"{take}: consistent but noncanonical geometry "
                                    f"(rate {rate}, marker {marker}, limiter {latency}, start {audio_start})")
    n_frames, block, frame_rate = (manifest.get("n_frames"), manifest.get("block_size_samples"),
                                   manifest.get("frame_rate_hz"))
    if not ints(n_frames, block, frame_rate) or n_frames <= 0 or block <= 0 or frame_rate <= 0:
        return check("UNVERIFIABLE", f"{take}: frame grid fields missing/invalid")
    if block != rate // frame_rate:
        return check("FAIL", f"{take}: block {block} != rate {rate} / frame_rate {frame_rate}")
    if frame_rate != FRAME_RATE:
        return check("UNVERIFIABLE", f"{take}: frame rate {frame_rate} != documented {FRAME_RATE} Hz")
    duration = end_frame - marker
    if duration != n_frames * block:
        return check("FAIL", f"{take}: control window {duration} != n_frames {n_frames} * block {block}")
    if contact.get("n_frames") != n_frames:
        return check("FAIL", f"{take}: contact.n_frames disagrees with manifest n_frames")
    bounds = manifest.get("audio_sample_bounds")
    if not (isinstance(bounds, list) and len(bounds) == 2 and all(type(b) is int for b in bounds)):
        return check("UNVERIFIABLE", f"{take}: audio_sample_bounds missing/invalid")
    if bounds != [0, duration]:
        return check("FAIL", f"{take}: audio_sample_bounds {bounds} != [0, {duration}]")
    if manifest.get("raw_audio_samples") != duration:
        return check("FAIL", f"{take}: raw_audio_samples != target duration {duration}")
    convention = manifest.get("frame_sampling_convention")
    if convention != "frame_start_zoh":
        return check("UNVERIFIABLE", f"{take}: frame sampling convention {convention!r} not recognized")
    provenance = manifest.get("source_provenance")
    if not isinstance(provenance, dict):
        return check("UNVERIFIABLE", f"{take}: source_provenance missing")
    if provenance.get("manifest_filename") != "take.json":
        return check("FAIL", f"{take}: source_provenance manifest_filename unexpected")
    for filename, key in (("audio.wav", "audio_sha256"), ("controls.csv", "controls_sha256"),
                          ("take.json", "manifest_sha256")):
        want = provenance.get(key)
        if not isinstance(want, str):
            return check("UNVERIFIABLE", f"{take}: source_provenance.{key} missing")
        data, err = read_bytes(root, f"ddsp/{take}/{filename}")
        if err:
            return err
        if hashlib.sha256(data).hexdigest() != want.lower():
            return check("FAIL", f"{take}: source_provenance.{key} mismatch for {filename}")
    return check("PASS", f"{take}: marker {marker} + limiter {latency} = raw shared start "
                         f"{audio_start} at {rate} Hz; no double shift; payload hashes consistent")


def controls_hold(root, take, record, manifest):
    """Reconstruct the 100 Hz frame-start ZOH from 20 Hz controls.csv and compare."""
    npz_rel, csv_rel = f"ddsp/{take}/aligned_controls.npz", f"ddsp/{take}/controls.csv"
    data, err = read_bytes(root, npz_rel)
    if err:
        return err
    arrays, perr = load_npz_bytes(data, npz_rel)
    if perr:
        return perr
    rows, err = read_csv_rows(root, csv_rel)
    if err:
        return err
    names_arr, controls = arrays.get("channel_names"), arrays.get("controls")
    mask, times, bounds = arrays.get("valid_mask"), arrays.get("frame_times_s"), arrays.get("audio_sample_bounds")
    if any(a is None for a in (names_arr, controls, mask, times, bounds)):
        return check("UNVERIFIABLE", f"{take}: aligned_controls.npz missing required arrays")
    names = [str(n) for n in np.asarray(names_arr).tolist()]
    if not isinstance(manifest, dict):
        return check("UNVERIFIABLE", f"{take}: alignment manifest missing")
    declared = [c.get("name") for c in manifest.get("channels", [])
                if isinstance(c, dict)]
    if declared and declared != names:
        return check("FAIL", f"{take}: channel_names disagree with alignment manifest channels")
    header = rows[0]
    if not header or header[0] != "timestamp" or header[1:] != names:
        return check("FAIL", f"{take}: controls.csv header does not match channel_names")
    if controls.ndim != 2 or controls.shape[1] != len(names):
        return check("FAIL", f"{take}: controls is not a (n_frames, n_channels) array")
    n_frames = controls.shape[0]
    if mask.shape != controls.shape or not np.all((mask == 0) | (mask == 1)):
        return check("FAIL", f"{take}: valid_mask shape/values invalid")
    if times.ndim != 1 or times.shape[0] != n_frames or not np.all(np.isfinite(times)):
        return check("FAIL", f"{take}: frame_times_s invalid")
    if not np.allclose(times, np.arange(n_frames) / FRAME_RATE, atol=1e-7, rtol=0):
        return check("FAIL", f"{take}: frame_times_s is not the {FRAME_RATE} Hz frame-start grid")
    if manifest.get("n_frames") != n_frames and type(manifest.get("n_frames")) is int:
        return check("FAIL", f"{take}: manifest n_frames != controls rows")
    frame_rate = manifest.get("frame_rate_hz")
    if type(frame_rate) is int and frame_rate != FRAME_RATE:
        return check("FAIL", f"{take}: frame_rate_hz {frame_rate} != documented {FRAME_RATE} Hz")
    if not np.all(np.isfinite(controls)):
        return check("FAIL", f"{take}: non-finite control values (NaN/Inf) in aligned_controls.npz")
    body = rows[1:]
    obs = []
    for i, row in enumerate(body):
        if len(row) != len(header):
            return check("FAIL", f"{take}: controls.csv row {i} has wrong column count")
        try:
            stamp, vals = float(row[0]), [float(x) for x in row[1:]]
        except ValueError:
            return check("FAIL", f"{take}: controls.csv row {i} is not numeric")
        if not np.isfinite(stamp) or not all(np.isfinite(vals)):
            return check("FAIL", f"{take}: NaN/Inf in controls.csv row {i}")
        obs.append((stamp, vals))
    if not obs:
        return check("FAIL", f"{take}: controls.csv has no data rows")
    for i, (stamp, _) in enumerate(obs):
        if abs(stamp - i / HOLD_RATE) > 1e-6:
            return check("FAIL", f"{take}: timestamp {stamp} at row {i} is not the periodic "
                                 f"{HOLD_RATE} Hz grid")
    if len(obs) * FRAMES_PER_OBS != n_frames:
        return check("FAIL", f"{take}: {len(obs)} {HOLD_RATE} Hz rows x {FRAMES_PER_OBS} frames "
                             f"!= {n_frames} frames")
    # Timestamped frame-start zero-order hold: row i holds frames [5i, 5i+5),
    # boundaries included; grouping mere fives without timestamps would miss
    # a one-frame shift.
    expected = np.empty((n_frames, len(names)), dtype=np.float64)
    for i, (_, vals) in enumerate(obs):
        expected[i * FRAMES_PER_OBS:(i + 1) * FRAMES_PER_OBS, :] = vals
    if not np.allclose(controls.astype(np.float64), expected, rtol=1e-5, atol=1e-6):
        bad = np.argwhere(~np.isclose(controls.astype(np.float64), expected, rtol=1e-5, atol=1e-6))
        frame, chan = int(bad[0][0]), names[int(bad[0][1])]
        return check("FAIL", f"{take}: 100 Hz controls are not the {HOLD_RATE} Hz frame-start ZOH "
                             f"(first mismatch frame {frame}, channel {chan})")
    valid_idx = names.index("valid") if "valid" in names else None
    gate_idx = names.index("gate") if "gate" in names else None
    if valid_idx is None or gate_idx is None:
        return check("UNVERIFIABLE", f"{take}: valid/gate channels absent; tracking validity not checkable")
    valid_col, gate_col = controls[:, valid_idx], controls[:, gate_idx]
    if not np.all((valid_col == 0) | (valid_col == 1)) or not np.all((gate_col == 0) | (gate_col == 1)):
        return check("FAIL", f"{take}: valid/gate channels are not boolean tracking validity")
    if not np.array_equal(valid_col, gate_col):
        return check("FAIL", f"{take}: valid and gate tracking channels disagree")
    coverage = mask.astype(bool)
    # valid_mask is state coverage; conflating it with tracking validity or a
    # touch channel is a FAIL.
    for label, idx in (("valid", valid_idx), ("gate", gate_idx)):
        if np.any(valid_col != 1) and np.array_equal(
                coverage, np.repeat((controls[:, idx] != 0)[:, None], len(names), axis=1)):
            return check("FAIL", f"{take}: valid_mask conflates state coverage with the "
                                 f"{label} tracking channel")
    for idx, name in enumerate(names):
        if "touch" in name.lower() and np.any(controls[:, idx] != 1) and np.array_equal(
                coverage, np.repeat((controls[:, idx] != 0)[:, None], len(names), axis=1)):
            return check("FAIL", f"{take}: valid_mask conflates state coverage with touch "
                                 f"channel {name}")
    if not coverage.all():
        return check("FAIL", f"{take}: valid_mask reports incomplete state coverage "
                             f"({int((~coverage).sum())} False entries)")
    block = manifest.get("block_size_samples")
    if type(block) is int and block > 0:
        if [int(b) for b in bounds] != [0, n_frames * block]:
            return check("FAIL", f"{take}: audio_sample_bounds {list(bounds)} != [0, {n_frames * block}]")
    else:
        return check("UNVERIFIABLE", f"{take}: block_size_samples missing; bounds not checkable")
    if manifest.get("audio_sample_bounds") != [int(b) for b in bounds]:
        return check("FAIL", f"{take}: npz audio_sample_bounds disagree with manifest")
    start, end = record.get("start_sample"), record.get("control_end_exclusive")
    if type(start) is int and type(end) is int and end - start != n_frames * block:
        return check("FAIL", f"{take}: package control window {end - start} != {n_frames * block}")
    return check("PASS", f"{take}: {HOLD_RATE} Hz ZOH onto {FRAME_RATE} Hz frame grid verified "
                         f"({len(obs)} rows x {FRAMES_PER_OBS} frames incl. boundaries); finite; "
                         "valid/gate are tracking validity; valid_mask is state coverage")


def _audio_derived(text):
    low = text.lower()
    low = re.sub(r"\b(?:not|never)\s+(?:\w+\s+){0,2}audio", " ", low)
    return any(marker in low for marker in AUDIO_DERIVED_MARKERS)


def provenance_check(manifest, events_rows, take):
    """Event provenance must not be audio-derived; ambiguity stays UNVERIFIABLE."""
    texts = []
    contact = manifest.get("contact") if isinstance(manifest, dict) else None
    if isinstance(contact, dict):
        for key in ("event_provenance", "events_provenance", "provenance", "events"):
            value = contact.get(key)
            if isinstance(value, str) and value.strip():
                texts.append(value)
    if events_rows:
        header = events_rows[0]
        for j, name in enumerate(header):
            if "provenance" in name.lower() or name.lower() in ("source", "event_source"):
                texts += [row[j] for row in events_rows[1:] if len(row) > j and row[j].strip()]
    if not texts:
        return check("UNVERIFIABLE", f"{take}: event provenance not declared; audio-derived "
                                     "provenance would be rejected as model input")
    for text in texts:
        if _audio_derived(text):
            return check("FAIL", f"{take}: audio-derived event provenance rejected as model "
                                 f"input: {text[:120]}")
    if any(any(marker in text.lower() for marker in NON_AUDIO_MARKERS) for text in texts):
        return check("PASS", f"{take}: event provenance declared non-audio: {texts[0][:100]}")
    return check("UNVERIFIABLE", f"{take}: event provenance ambiguous: {texts[0][:120]}")


def events_check(root, take, record, manifest, events_rows):
    """Distinguish target-relative, raw and shared-stem event coordinates."""
    rel = f"ddsp/{take}/events.npz"
    data, err = read_bytes(root, rel)
    if err:
        return err
    arrays, perr = load_npz_bytes(data, rel)
    if perr:
        return perr
    results = []
    contact = manifest.get("contact") if isinstance(manifest, dict) else None
    if not isinstance(contact, dict):
        return check("UNVERIFIABLE", f"{take}: alignment manifest contact section missing")
    n_frames, block = manifest.get("n_frames"), manifest.get("block_size_samples")
    rate = record.get("sample_rate") or manifest.get("sample_rate_hz")
    marker, limiter = contact.get("first_marker"), contact.get("limiter_latency")
    if not all(type(v) is int for v in (n_frames, block, rate, marker, limiter)) \
            or min(n_frames, block, rate) <= 0 or marker < 0 or limiter < 0:
        return check("UNVERIFIABLE", f"{take}: frame geometry missing/invalid for event checks")
    if "gong_samples" not in arrays or "gong_onset" not in arrays:
        return check("UNVERIFIABLE", f"{take}: events.npz lacks gong_samples/gong_onset")
    gongs, onset = np.asarray(arrays["gong_samples"]), np.asarray(arrays["gong_onset"])
    if gongs.ndim != 1 or not np.issubdtype(gongs.dtype, np.integer):
        return check("FAIL", f"{take}: gong_samples is not a 1-D integer array")
    if onset.ndim != 1 or onset.shape[0] != n_frames or not np.all((onset == 0) | (onset == 1)):
        return check("FAIL", f"{take}: gong_onset must be a 0/1 array of length n_frames")
    gongs = gongs.astype(np.int64)
    if gongs.size and (gongs.min() < 0 or gongs.max() >= n_frames * block):
        return check("FAIL", f"{take}: gong sample outside the target window")
    grid = np.arange(n_frames) * block
    expected = np.zeros(n_frames, dtype=np.int64)
    expected[np.searchsorted(grid, gongs)] = 1  # next-or-equal frame start
    if not np.array_equal(onset.astype(np.int64), expected):
        return check("FAIL", f"{take}: gong_onset is not the next-or-equal frame-start impulse grid")
    want = contact.get("events_sha256")
    if not isinstance(want, str):
        results.append(check("UNVERIFIABLE", f"{take}: events_sha256 not declared"))
    elif hashlib.sha256(data).hexdigest() != want.lower():
        results.append(check("FAIL", f"{take}: events.npz bytes do not match contact.events_sha256"))
    else:
        results.append(check("PASS", f"{take}: events.npz digest matches manifest"))
    glist = gongs.tolist()
    if contact.get("gong_samples") != glist:
        results.append(check("FAIL", f"{take}: contact.gong_samples != events.npz gong_samples "
                                     "(target-relative)"))
    else:
        results.append(check("PASS", f"{take}: gong_samples target-relative consistent"))
    validation = record.get("validation")
    if isinstance(validation, dict) and validation.get("gong_samples") != glist:
        results.append(check("FAIL", f"{take}: package manifest validation.gong_samples disagrees"))
    if contact.get("gongs") != len(glist) or record.get("gongs") != len(glist) \
            or (isinstance(validation, dict) and validation.get("gongs") != len(glist)):
        results.append(check("FAIL", f"{take}: gong count fields disagree"))
    raw = [g + marker for g in glist]
    if record.get("gong_frames") != raw:
        got = record.get("gong_frames")
        if isinstance(got, list) and got == [g + marker + limiter for g in glist]:
            results.append(check("FAIL", f"{take}: gong_frames holds shared-stem coordinates "
                                         "(target + audio_start), not raw marker coordinates"))
        else:
            results.append(check("FAIL", f"{take}: gong_frames {got} != target + first_marker {raw}"))
    else:
        results.append(check("PASS", f"{take}: gong_frames are raw marker coordinates (target + {marker})"))
    if events_rows is None:
        results.append(check("UNVERIFIABLE", f"{take}: package events.csv unavailable; "
                                             "raw/shared coordinates not checked"))
    else:
        header, body = events_rows[0], events_rows[1:]
        try:
            ti = header.index("take")
            cols = {c: header.index(c) for c in ("target_sample", "raw_gong_sample", "raw_shared_sample")}
            tsi = header.index("t_s") if "t_s" in header else None
            si = header.index("split") if "split" in header else None
        except ValueError:
            results.append(check("FAIL", f"{take}: events.csv lacks coordinate columns"))
        else:
            rows_t = [r for r in body if len(r) > ti and r[ti] == take]
            if len(rows_t) != len(glist):
                results.append(check("FAIL", f"{take}: events.csv has {len(rows_t)} rows "
                                             f"for {len(glist)} gongs"))
            else:
                ok = True
                for row, gong, raw_sample in zip(rows_t, glist, raw):
                    try:
                        target = int(row[cols["target_sample"]])
                        raw_gong = int(row[cols["raw_gong_sample"]])
                        raw_shared = int(row[cols["raw_shared_sample"]])
                        stamp = float(row[tsi]) if tsi is not None else None
                    except (ValueError, IndexError):
                        results.append(check("FAIL", f"{take}: events.csv row is not numeric"))
                        ok = False
                        break
                    if target != gong or raw_gong != raw_sample or raw_shared != raw_sample + limiter \
                            or (stamp is not None and abs(stamp - gong / rate) > 1e-3):
                        results.append(check(
                            "FAIL", f"{take}: events.csv coordinates inconsistent (got target "
                            f"{target}, raw {raw_gong}, shared {raw_shared}; expected {gong}, "
                            f"{raw_sample}, {raw_sample + limiter})"))
                        ok = False
                        break
                    if si is not None and row[si] != record.get("split"):
                        results.append(check("FAIL", f"{take}: events.csv split disagrees with manifest"))
                        ok = False
                        break
                if ok:
                    results.append(check("PASS", f"{take}: events.csv target/raw-gong/raw-shared "
                                                 "coordinates consistent"))
    return aggregate(results, f"{take} events")


def pair_checks(root, dev, sealed, labels):
    """D2 matched pairs: adjacent rows + family/split equality (scheme verified
    in reproduction/review.py source: j%2==0 asserts same family and split)."""
    rows, err = read_csv_rows(root, "pair_checks.csv")
    if err:
        return err if err["status"] == "FAIL" else check(
            "UNVERIFIABLE", f"pair_checks.csv unavailable: {err['detail']}")
    header = rows[0]
    for column in ("take", "split", "scenario"):
        if column not in header:
            return check("FAIL", f"pair_checks.csv missing column {column}")
    ti, si, ci = header.index("take"), header.index("split"), header.index("scenario")
    entries = []
    for row in rows[1:]:
        if not row:
            continue
        if len(row) <= max(ti, si, ci):
            return check("FAIL", "pair_checks.csv row has too few columns")
        take = row[ti]
        if not TAKE.fullmatch(take):
            return check("FAIL", f"pair_checks.csv invalid take {take!r}")
        if take in sealed:
            return check("FAIL", f"pair_checks.csv references sealed take {take}")
        if take not in dev:
            return check("FAIL", f"pair_checks.csv references non-development take {take}")
        record = labels.get(take)
        if record is None or row[si] != record.get("split"):
            return check("FAIL", f"{take}: pair_checks split disagrees with manifest")
        entries.append((take, row[si], row[ci]))
    if len(entries) != len({e[0] for e in entries}):
        return check("FAIL", "duplicate take in pair_checks.csv")
    if len(entries) != len(dev):
        return check("UNVERIFIABLE", f"pair_checks.csv lists {len(entries)} of {len(dev)} "
                                     "development takes; adjacency scheme not applicable")
    if len(entries) % 2:
        return check("UNVERIFIABLE", "odd pair_checks.csv row count; adjacency scheme not applicable")
    for k in range(0, len(entries), 2):
        first, second = entries[k], entries[k + 1]
        if first[1] != second[1]:
            return check("FAIL", f"matched pair {first[0]}/{second[0]} straddles splits "
                                 f"{first[1]}/{second[1]}")
        family_a = labels[first[0]].get("family")
        family_b = labels[second[0]].get("family")
        if not isinstance(family_a, str) or family_a != family_b:
            return check("UNVERIFIABLE", f"pair {first[0]}/{second[0]} family mismatch; "
                                         "matched-pair identity not established")
        for take, _, scenario in (first, second):
            if isinstance(scenario, str) and scenario.rsplit("_", 1)[0] != labels[take].get("family"):
                return check("UNVERIFIABLE", f"{take}: scenario prefix disagrees with family label")
    return check("PASS", f"{len(entries) // 2} adjacent matched pairs share split and family "
                         "(scheme verified in reproduction/review.py source); no train/val straddle; "
                         "no sealed take referenced")


def no_pair_checks(root):
    """D1 declares no matched pairs; an unexpected pair_checks.csv stays UNVERIFIABLE."""
    data, err = read_bytes(root, "pair_checks.csv")
    if err:
        if err["status"] == "UNVERIFIABLE" and "missing" in err["detail"]:
            return check("PASS", "no pair_checks.csv in D1 (no matched pairs declared)")
        return err
    return check("UNVERIFIABLE", "unexpected pair_checks.csv in D1 is not audited")


def prepare(root, d1):
    split, result = load_split(root, d1)
    package = {"checks": {"split": result}, "skipped_test_entries": 0, "caveats": {}}
    return package, split


def finish(root, package, split, extra_sealed=frozenset(), d2=False):
    dev, sealed, records = split
    all_sealed = sealed | extra_sealed
    sums = verify_sums(root, dev, all_sealed)
    package["checks"]["checksums"] = sums["check"]
    package["skipped_test_entries"] = sums["skipped"]
    covered = sums["covered"]
    package["checks"]["checksum_take_coverage"] = check(
        "PASS" if dev <= covered else "UNVERIFIABLE",
        f"{len(covered)} of {len(dev)} development takes have at least one verified file; not file completeness")
    package["checks"]["checksum_completeness"] = required_inventory(sums, dev)
    package["checks"]["raw_alignment_metadata"] = aggregate(
        [alignment_check(r) for r in records], "raw alignment metadata")
    events_rows, _ = read_csv_rows(root, "events.csv")
    labels = {r["take"]: r for r in records}
    align_results, control_results, event_results, provenance_results = [], [], [], []
    for record in records:
        take = record["take"]
        manifest, err = read_json(root, f"ddsp/{take}/alignment_manifest.json")
        if err:
            align_results.append(err)
            control_results.append(err)
            event_results.append(err)
            provenance_results.append(err)
            continue
        align_results.append(per_take_alignment(root, take, record, manifest))
        control_results.append(controls_hold(root, take, record, manifest))
        event_results.append(events_check(root, take, record, manifest, events_rows))
        provenance_results.append(provenance_check(manifest, events_rows, take))
    package["checks"]["per_take_alignment"] = aggregate(align_results, "per-take alignment manifests")
    package["checks"]["controls_hold"] = aggregate(control_results, "20 Hz hold onto 100 Hz controls")
    package["checks"]["events_coordinates"] = aggregate(event_results, "event coordinates")
    package["checks"]["event_provenance"] = aggregate(provenance_results, "event provenance")
    package["checks"]["family_grouping"] = family_grouping(records, False)
    if d2:
        package["checks"]["matched_pairs"] = pair_checks(root, dev, all_sealed, labels)
    else:
        package["checks"]["matched_pairs"] = no_pair_checks(root)
    # Prominent caveats: reported always, never lifted, never blocking READY_FOR_DEV.
    package["caveats"]["sealed_test_family_uninspected"] = check(
        "UNVERIFIABLE" if all_sealed else "PASS",
        (f"{len(all_sealed)} sealed test takes are never opened, hashed or listed; only take/split "
         "label metadata is read and their family labels are not inspected"
         if all_sealed else "no sealed test takes in this package"))
    package["caveats"]["acoustic_alignment_diagnostic"] = check(
        "UNVERIFIABLE",
        "audio.wav payloads are checksummed but never acoustically compared with raw stems; "
        "marker 960 + limiter 480 = raw shared start 1440 at 48 kHz is metadata-only evidence; "
        "double-shift (2880/0) and wrong-sign shifts fail closed in metadata and no correction "
        "is ever applied, let alone twice")
    return package


def audit_package(root, d1):
    package, split = prepare(root, d1)
    return finish(root, package, split, d2=not d1) if split else package


def run(d1, d2):
    p1, s1 = prepare(d1, True)
    p2, s2 = prepare(d2, False)
    if s1 and s2:
        if (s1[0] & s2[0]) or (s1[1] & s2[0]):
            p2["checks"]["split"] = check("FAIL", "cross-package take identity collision")
        else:
            finish(d1, p1, s1, d2=False)
            finish(d2, p2, s2, extra_sealed=s1[1], d2=True)
    grouping = (family_grouping(s1[2] + s2[2], False) if s1 and s2 else
                check("UNVERIFIABLE", "both development manifests required"))
    gates = [p["checks"][name] for p in (p1, p2) for name in GATE_NAMES if name in p["checks"]]
    gates.append(grouping)
    ready = bool(s1 and s2) and all(g["status"] == "PASS" for g in gates)
    sealed = (s1[1] | s2[1]) if (s1 and s2) else frozenset()
    return {"status": "READY_FOR_DEV" if ready else "NOT_READY",
            "training_readiness": "NOT_CLAIMED",
            "packages": {"D1": p1, "D2": p2},
            "checks": {"development_family_grouping": grouping},
            "caveats": {
                "sealed_test_family_uninspected": check(
                    "UNVERIFIABLE" if sealed else "PASS",
                    (f"{len(sealed)} sealed test takes (D1 025-030) are never opened, hashed or "
                     "listed; only take/split label metadata is read and their family labels are "
                     "not inspected" if sealed else "no sealed test takes present")),
                "acoustic_alignment_diagnostic": check(
                    "UNVERIFIABLE",
                    "no acoustic comparison of audio.wav against raw shared stems; alignment evidence "
                    "is metadata-only (signed marker 960 + limiter 480 => raw target start 1440 at "
                    "48 kHz); double-shift (2880 or 0) and wrong-sign shifts FAIL in metadata; "
                    "corrections are never applied, let alone twice"),
            }}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--d1", type=Path, required=True)
    parser.add_argument("--d2", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.d1, args.d2)
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "READY_FOR_DEV" else 1


if __name__ == "__main__":
    raise SystemExit(main())
