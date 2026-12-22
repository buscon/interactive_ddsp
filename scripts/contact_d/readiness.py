#!/usr/bin/env python3
"""Read-only, fail-closed Contact D development-data audit.

Reports READY_FOR_DEV only when every development evidence gate passes.
It never claims full training readiness, and the sealed D1 test takes
025-030 are never opened, hashed or listed.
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
import wave

import numpy as np


def take_ids(first, last):
    return frozenset(f"contactD_curve_{i:03d}" for i in range(first, last + 1))


SEALED = take_ids(25, 30)
D1_DEV = take_ids(1, 24)
D2_DEV = take_ids(31, 54)

# Fixed capture geometry: 48 kHz audio, 20 Hz ticks, 100 Hz control frames.
# The shared target starts at the first marker plus the limiter latency.
RATE, BLOCK, PERIOD, N_TICKS = 48000, 480, 2400, 400
FRAMES_PER_TICK = PERIOD // BLOCK
MARKER, LIMITER = 960, 480
AUDIO_START = MARKER + LIMITER
CHANNELS = ["distance_m", "smooth_m", "valid", "gate", "pitch_hz",
            "close_hold", "tension", "armed", "gong_decay"]

SUM = re.compile(r"([0-9a-fA-F]{64}) [ *](.+)\Z")
FAMILY = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_-]*\Z")
DDSP_FILES = ("aligned_controls.npz", "alignment_manifest.json", "audio.wav",
              "controls.csv", "events.npz", "take.json")
RAW_FILES = ("ticks.jsonl", "stems.wav", "stems.wav.sync.csv")
D1_PACKAGE_FILES = ("manifest.json", "events.csv")
D2_PACKAGE_FILES = D1_PACKAGE_FILES + ("pair_checks.csv",)

D1_GATES = ("split", "checksums", "checksum_completeness", "alignment", "controls",
            "events", "event_provenance", "audio")
D2_GATES = D1_GATES + ("matched_pairs",)
JOINT_GATES = ("development_family_grouping", "test_family_disjoint")


class Defect(Exception):
    """Evidence contradicts the contract."""


def require(condition, message):
    if not condition:
        raise Defect(message)


def equal(label, got, want):
    require(type(got) is type(want) and got == want, f"{label}={got!r}, expected {want!r}")


def check(status, detail):
    return {"status": status, "detail": detail}


def gate(label, function, *args):
    """PASS, FAIL on contradicting or unreadable evidence, UNVERIFIABLE on absent evidence."""
    try:
        function(*args)
    except AssertionError:
        raise
    except (FileNotFoundError, KeyError) as exc:
        return check("UNVERIFIABLE", f"{label}: missing {exc}")
    except Defect as exc:
        return check("FAIL", f"{label}: {exc}")
    except Exception as exc:  # noqa: BLE001 - any other failure is fail-closed
        return check("FAIL", f"{label}: {type(exc).__name__}: {exc}")
    return check("PASS", f"{label}: consistent")


def aggregate(results):
    """Any FAIL wins, then any UNVERIFIABLE; nothing to aggregate is UNVERIFIABLE."""
    for status in ("FAIL", "UNVERIFIABLE"):
        details = [r["detail"] for r in results if r["status"] == status]
        if details:
            return check(status, "; ".join(details[:8]))
    if not results:
        return check("UNVERIFIABLE", "no development takes checked")
    return check("PASS", f"all {len(results)} development takes consistent")


def collect(checks, names):
    """A gate that did not run is UNVERIFIABLE, never silently skipped."""
    return {name: checks.get(name, check("UNVERIFIABLE", f"{name}: not run")) for name in names}


def safe_read(root, relative):
    """Open each component without following links; reject nonregular/hard-linked files."""
    parts = str(relative).split("/")
    if any(p in ("", ".", "..") for p in parts):
        raise ValueError("unsafe relative path")
    root_parts = Path(os.path.abspath(root)).parts[1:]
    if any("830737" in p or "v9" in p.lower() or p.lower() == "test" for p in root_parts):
        raise ValueError("forbidden dataset path")
    if any(take in p for p in (*root_parts, *parts) for take in SEALED):
        raise ValueError("sealed take path refused")
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open("/", flags)
    try:
        for component in (*root_parts, *parts[:-1]):
            nxt = os.open(component, flags, dir_fd=fd)
            os.close(fd)
            fd = nxt
        file_fd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
        with os.fdopen(file_fd, "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise ValueError("not a singly-linked regular file")
            return stream.read()
    finally:
        os.close(fd)


def read_json(root, relative):
    return json.loads(safe_read(root, relative).decode("utf-8"))


def csv_rows(data):
    return list(csv.reader(io.StringIO(data.decode("utf-8"))))


def load_npz(data):
    """Load .npz strictly from memory; never from a path, never pickles."""
    with np.load(io.BytesIO(data), allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def load_split(root, dev, sealed):
    """Validate the fixed take inventory; keep dev records and test family labels only."""
    rows = read_json(root, "manifest.json")
    require(isinstance(rows, list) and all(isinstance(r, dict) for r in rows),
            "manifest must be a list of records")
    takes = [r.get("take") for r in rows]
    require(all(isinstance(t, str) for t in takes) and sorted(takes) == sorted(dev | sealed),
            "manifest take IDs differ from the fixed inventory")
    require({r["take"] for r in rows if r.get("split") == "test"} == sealed,
            "test takes are not exactly the sealed set")
    records = {r["take"]: r for r in rows if r["take"] in dev}
    require(all(r.get("split") in ("train", "val") for r in records.values()),
            "development split must be train or val")
    require({r["split"] for r in records.values()} == {"train", "val"},
            "train and val must be nonempty")
    return records, [r.get("family") for r in rows if r["take"] in sealed]


def verify_sums(root, dev, package_files):
    """Hash listed development and package files; sealed entries are counted, never opened."""
    result = {"sums": {}, "skipped": 0}
    errors, missing = [], []
    try:
        lines = safe_read(root, "SHA256SUMS").decode("utf-8").splitlines()
    except FileNotFoundError:
        result["check"] = check("UNVERIFIABLE", "SHA256SUMS missing")
        return result
    except (OSError, ValueError) as exc:
        result["check"] = check("FAIL", f"SHA256SUMS unreadable: {exc}")
        return result
    seen = set()
    for line in lines:
        match = SUM.fullmatch(line)
        if not match:
            errors.append("malformed checksum")
            continue
        digest, name = match.groups()
        parts = name.split("/")
        if any(p in ("", ".", "..") for p in parts):
            errors.append("unsafe checksum path")
            continue
        if name in seen:
            errors.append("duplicate checksum path")
            continue
        seen.add(name)
        take_path = len(parts) >= 3 and parts[0] in ("raw", "ddsp")
        if take_path and parts[1] in SEALED:
            result["skipped"] += 1
            continue
        if any(take in name for take in SEALED):
            errors.append("sealed identity in unexpected path")
            continue
        eligible = name in package_files or (take_path and parts[1] in dev and not any(
            "830737" in p or "v9" in p.lower() or "test" in p.lower() for p in parts))
        if not eligible:
            continue
        result["sums"][name] = digest.lower()
        try:
            if hashlib.sha256(safe_read(root, name)).hexdigest() != digest.lower():
                errors.append(f"checksum mismatch: {name}")
        except FileNotFoundError:
            missing.append(f"listed file missing: {name}")
        except (OSError, ValueError) as exc:
            kind = "symlink rejected" if getattr(exc, "errno", None) in (
                errno.ELOOP, errno.ENOTDIR) else "unsafe file"
            errors.append(f"{kind}: {name}")
    if errors:
        result["check"] = check("FAIL", "; ".join(errors[:8]))
    elif missing or not result["sums"]:
        result["check"] = check("UNVERIFIABLE", "; ".join(missing[:8]) or "no eligible checksums")
    else:
        result["check"] = check("PASS", f"{len(result['sums'])} listed files verified")
    return result


def inventory(sums, dev, package_files):
    required = set(package_files)
    required |= {f"ddsp/{take}/{name}" for take in dev for name in DDSP_FILES}
    required |= {f"raw/{take}/{name}" for take in dev for name in RAW_FILES}
    missing = sorted(required - sums.keys())
    require(not missing, f"{len(missing)} required files have no SHA256SUMS entry: {missing[:3]}")


def raw_file(root, take, name, contact, sums):
    """Raw evidence must match both the alignment manifest and SHA256SUMS."""
    relative = f"raw/{take}/{name}"
    data = safe_read(root, relative)
    digest = hashlib.sha256(data).hexdigest()
    require(digest == contact["raw_sha256"][name], f"{name} differs from contact.raw_sha256")
    require(digest == sums[relative], f"{name} differs from SHA256SUMS")
    return data


def alignment_take(root, take, record, roles):
    manifest = read_json(root, f"ddsp/{take}/alignment_manifest.json")
    roles.add(str(manifest.get("dataset_role")))
    contact, validation = manifest["contact"], record["validation"]
    samples, frames = N_TICKS * PERIOD, N_TICKS * FRAMES_PER_TICK
    equal("take_id", manifest["take_id"], take)
    equal("split", manifest["split"], record["split"])
    geometry = {"first_marker": MARKER, "end_frame": MARKER + samples,
                "limiter_latency": LIMITER, "audio_start": AUDIO_START,
                "audio_end": AUDIO_START + samples, "n_frames": frames, "ticks": N_TICKS}
    for key, want in geometry.items():
        equal(f"contact.{key}", contact[key], want)
        equal(f"validation.{key}", validation[key], want)
    equal("record.sample_rate", record["sample_rate"], RATE)
    equal("record.start_sample", record["start_sample"], MARKER)
    equal("record.control_end_exclusive", record["control_end_exclusive"], MARKER + samples)
    for key, want in (("sample_rate_hz", RATE), ("frame_rate_hz", RATE // BLOCK),
                      ("block_size_samples", BLOCK), ("n_frames", frames),
                      ("audio_sample_bounds", [0, samples]), ("raw_audio_samples", samples),
                      ("frame_sampling_convention", "frame_start_zoh")):
        equal(key, manifest[key], want)
    provenance = manifest["source_provenance"]
    equal("source_provenance.manifest_filename", provenance["manifest_filename"], "take.json")
    for name, key in (("audio.wav", "audio_sha256"), ("controls.csv", "controls_sha256"),
                      ("take.json", "manifest_sha256")):
        require(hashlib.sha256(safe_read(root, f"ddsp/{take}/{name}")).hexdigest()
                == provenance[key], f"source_provenance.{key} mismatch")


def read_controls(root, take):
    """controls.csv as (timestamps, float values) after an exact header check."""
    rows = csv_rows(safe_read(root, f"ddsp/{take}/controls.csv"))
    require(rows[:1] == [["timestamp", *CHANNELS]], "controls.csv header is not the nine channels")
    require(len(rows) == N_TICKS + 1 and all(len(r) == len(CHANNELS) + 1 for r in rows),
            f"controls.csv is not {N_TICKS} complete rows")
    body = np.array(rows[1:], dtype=np.float64)
    return body[:, 0], body[:, 1:]


def controls_take(root, take, record):
    manifest = read_json(root, f"ddsp/{take}/alignment_manifest.json")
    arrays = load_npz(safe_read(root, f"ddsp/{take}/aligned_controls.npz"))
    frames = N_TICKS * FRAMES_PER_TICK
    controls, mask = arrays["controls"], arrays["valid_mask"]
    require(arrays["channel_names"].tolist() == CHANNELS,
            "npz channel_names are not the nine channels")
    require([c["name"] for c in manifest["channels"]] == CHANNELS,
            "manifest channels are not the nine channels")
    require(controls.shape == (frames, len(CHANNELS)), "controls array shape is wrong")
    require(mask.shape == controls.shape and bool(np.all(mask == 1)),
            "valid_mask does not report full state coverage")
    times = arrays["frame_times_s"]
    require(times.shape == (frames,) and np.allclose(
        times, np.arange(frames) * BLOCK / RATE, atol=1e-7, rtol=0),
        "frame_times_s is not the frame-start grid")
    require(arrays["audio_sample_bounds"].tolist() == [0, N_TICKS * PERIOD],
            "npz audio_sample_bounds are wrong")
    require(bool(np.all(np.isfinite(controls))), "non-finite control values")
    stamps, values = read_controls(root, take)
    require(np.array_equal(stamps, np.arange(N_TICKS) * PERIOD / RATE),
            "controls.csv timestamps are not the 20 Hz grid")
    held = np.repeat(values.astype(np.float32), FRAMES_PER_TICK, axis=0)
    require(np.array_equal(controls, held), "controls are not the frame-start ZOH of controls.csv")
    distance, valid, gate_column = (controls[:, CHANNELS.index(n)]
                                    for n in ("distance_m", "valid", "gate"))
    require(bool(np.all((valid == 0) | (valid == 1))), "valid is not boolean")
    require(np.array_equal(valid, gate_column), "valid and gate disagree")
    require(np.array_equal(distance < 0, valid == 0), "distance_m<0 does not match valid==0")
    invalid = int((valid == 0).sum())
    equal("contact.invalid_frames", manifest["contact"]["invalid_frames"], invalid)
    equal("validation.invalid_frames", record["validation"]["invalid_frames"], invalid)


def replay_gongs(distance, valid):
    """The tracker rule in dance_contact.scd: 3 readings <=0.70 m arm, then 2 above fire."""
    inside = outside = 0
    armed, fires = False, []
    for index, (metres, ok) in enumerate(zip(distance, valid)):
        if not (ok and metres >= 0):
            inside, outside, armed = 0, 0, False
        elif armed:
            outside = outside + 1 if metres > 0.70 else 0
            if outside >= 2:
                fires.append(index)
                inside, outside, armed = 0, 0, False
        else:
            inside = inside + 1 if metres <= 0.70 else 0
            armed = inside >= 3
    return fires


def provenance_take(root, take, record, sums):
    """Gongs come from tracker ticks and sync markers, and replay from distance alone."""
    contact = read_json(root, f"ddsp/{take}/alignment_manifest.json")["contact"]
    ticks = [json.loads(line) for line in raw_file(
        root, take, "ticks.jsonl", contact, sums).decode("utf-8").splitlines()]
    sync = csv_rows(raw_file(root, take, "stems.wav.sync.csv", contact, sums))
    require(sync[:1] == [["sequence", "sample_frame"]], "sync header is wrong")
    expected = list(range(N_TICKS))
    require([t["sequence"] for t in ticks] == expected,
            f"ticks.jsonl is not {N_TICKS} contiguous sequences")
    require([int(sequence) for sequence, _ in sync[1:]] == expected,
            f"stems.wav.sync.csv is not {N_TICKS} contiguous sequences")
    frames = [int(frame) for _, frame in sync[1:]]
    require(frames[0] == MARKER, "first sync frame is not the first marker")
    _, values = read_controls(root, take)
    distance, valid = (values[:, CHANNELS.index(n)] for n in ("distance_m", "valid"))
    require([t["valid"] for t in ticks] == (valid == 1).tolist(),
            "ticks valid disagrees with controls.csv")
    gongs = [t["sequence"] for t in ticks if t["gong"] is True]
    require(gongs == record["gong_ticks"], "tick gongs differ from manifest gong_ticks")
    events = load_npz(safe_read(root, f"ddsp/{take}/events.npz"))["gong_samples"].tolist()
    require([frames[i] - frames[0] for i in gongs] == events,
            "sync frames of gong ticks differ from events.npz gong_samples")
    require(replay_gongs(distance, valid) == gongs,
            "controls.csv distance/valid replay differs from tick gongs")


def pcm_params(audio):
    return audio.getnchannels(), audio.getsampwidth(), audio.getframerate()


def audio_take(root, take, sums):
    """audio.wav must be the PCM16 rounding of the raw shared stem at the target offset."""
    contact = read_json(root, f"ddsp/{take}/alignment_manifest.json")["contact"]
    samples = N_TICKS * PERIOD
    with wave.open(io.BytesIO(raw_file(root, take, "stems.wav", contact, sums))) as stems:
        require(pcm_params(stems) == (6, 3, RATE), "stems.wav is not six-channel PCM24 48 kHz")
        total = stems.getnframes()
        data = stems.readframes(total)
    require(len(data) == total * 18 and total >= AUDIO_START + samples, "stems.wav is too short")
    pcm = np.frombuffer(data, np.uint8).reshape(total, 6, 3)
    require(np.array_equal(pcm[:, 4], pcm[:, 5]), "shared stem channels differ")
    part = pcm[AUDIO_START:AUDIO_START + samples, 4].astype(np.int32)
    shared = part[:, 0] | part[:, 1] << 8 | part[:, 2] << 16
    shared -= (shared & 0x800000) << 1
    expected = np.rint(shared / 256).clip(-32768, 32767).astype("<i2")
    with wave.open(io.BytesIO(safe_read(root, f"ddsp/{take}/audio.wav"))) as audio:
        require(pcm_params(audio) == (1, 2, RATE), "audio.wav is not mono PCM16 48 kHz")
        require(audio.getnframes() == samples, f"audio.wav is not {samples} frames")
        require(audio.readframes(samples) == expected.tobytes(),
                "audio.wav differs from the raw shared stem")


def dev_events(root, dev):
    """Package events.csv, filtered to development takes as it is loaded."""
    rows = csv_rows(safe_read(root, "events.csv"))
    return [row for row in (dict(zip(rows[0], r)) for r in rows[1:]) if row["take"] in dev]


def events_take(root, take, record, events):
    if isinstance(events, Exception):
        raise events
    manifest = read_json(root, f"ddsp/{take}/alignment_manifest.json")
    contact, validation = manifest["contact"], record["validation"]
    data = safe_read(root, f"ddsp/{take}/events.npz")
    arrays = load_npz(data)
    gongs, onset = arrays["gong_samples"], arrays["gong_onset"]
    frames = N_TICKS * FRAMES_PER_TICK
    require(gongs.ndim == 1 and np.issubdtype(gongs.dtype, np.integer),
            "gong_samples is not a 1-D integer array")
    require(bool(np.all(gongs >= 0)), "negative gong sample")
    require(bool(np.all(gongs <= (frames - 1) * BLOCK)), "gong sample after the last frame start")
    expected = np.zeros(frames, dtype=np.uint8)
    expected[np.searchsorted(np.arange(frames) * BLOCK, gongs)] = 1  # next-or-equal frame
    require(np.array_equal(onset, expected), "gong_onset is not the frame-start impulse grid")
    require(hashlib.sha256(data).hexdigest() == contact["events_sha256"],
            "events.npz differs from contact.events_sha256")
    samples = gongs.tolist()
    equal("contact.gong_samples", contact["gong_samples"], samples)
    equal("validation.gong_samples", validation["gong_samples"], samples)
    equal("contact.gongs", contact["gongs"], len(samples))
    equal("record.gongs", record["gongs"], len(samples))
    equal("validation.gongs", validation["gongs"], len(samples))
    equal("record.gong_frames", record["gong_frames"], [g + MARKER for g in samples])
    rows = [row for row in events if row["take"] == take]
    require(len(rows) == len(samples), "events.csv row count differs from gong count")
    for row, sample in zip(rows, samples):
        equal("events.csv target_sample", int(row["target_sample"]), sample)
        equal("events.csv raw_gong_sample", int(row["raw_gong_sample"]), sample + MARKER)
        equal("events.csv raw_shared_sample", int(row["raw_shared_sample"]), sample + AUDIO_START)
        equal("events.csv t_s", float(row["t_s"]), sample / RATE)
        equal("events.csv split", row["split"], record["split"])


def matched_pairs(root, records):
    """A matched pair is the two takes of one family: same split and seed, two scenarios."""
    families = {}
    for record in records.values():
        families.setdefault(record["family"], []).append(record)
    for family, pair in families.items():
        require(len(pair) == 2, f"family {family} does not have exactly two takes")
        first, second = pair
        require(first["split"] == second["split"], f"family {family} straddles splits")
        require(first["seed"] == second["seed"], f"family {family} has different seeds")
        require(first["scenario_name"] != second["scenario_name"],
                f"family {family} repeats one scenario")
    rows = csv_rows(safe_read(root, "pair_checks.csv"))
    entries = [dict(zip(rows[0], r)) for r in rows[1:]]
    require(sorted(e["take"] for e in entries) == sorted(records),
            "pair_checks.csv takes differ from the D2 takes")
    for entry in entries:
        record = records[entry["take"]]
        require(entry["scenario"] == record["scenario_name"],
                f"{entry['take']}: pair_checks scenario differs from scenario_name")
        require(entry["split"] == record["split"],
                f"{entry['take']}: pair_checks split differs from manifest")


def labels(values):
    if not values or not all(isinstance(v, str) and FAMILY.fullmatch(v) for v in values):
        raise KeyError("usable family labels")
    return set(values)


def development_families(records):
    train, val = (labels([r.get("family") for r in records if r["split"] == split])
                  for split in ("train", "val"))
    require(not train & val, "a development family occurs in both train and val")


def test_families(records, test_labels):
    development = labels([r.get("family") for r in records])
    require(not labels(test_labels) & development, "a test family label also occurs in development")


def audit_takes(root, dev, records, package_files, d2):
    sums = verify_sums(root, dev, package_files)
    roles = set()
    try:
        events = dev_events(root, dev)
    except (OSError, ValueError, KeyError, IndexError, csv.Error) as exc:
        events = exc
    per_take = {
        "alignment": lambda t, r: alignment_take(root, t, r, roles),
        "controls": lambda t, r: controls_take(root, t, r),
        "events": lambda t, r: events_take(root, t, r, events),
        "event_provenance": lambda t, r: provenance_take(root, t, r, sums["sums"]),
        "audio": lambda t, r: audio_take(root, t, sums["sums"]),
    }
    checks = {name: aggregate([gate(take, function, take, records[take])
                               for take in sorted(records)])
              for name, function in per_take.items()}
    checks["checksums"] = sums["check"]
    checks["checksum_completeness"] = gate("inventory", inventory, sums["sums"], dev, package_files)
    if d2:
        checks["matched_pairs"] = gate("pairs", matched_pairs, root, records)
    return checks, sums["skipped"], sorted(roles)


def run(d1, d2):
    specs = (("D1", d1, D1_DEV, SEALED, D1_PACKAGE_FILES, D1_GATES),
             ("D2", d2, D2_DEV, frozenset(), D2_PACKAGE_FILES, D2_GATES))
    splits, packages = {}, {}
    for name, root, dev, sealed, _, _ in specs:
        result = gate("split", lambda: splits.__setitem__(name, load_split(root, dev, sealed)))
        packages[name] = {"checks": {"split": result}, "skipped_test_entries": 0,
                          "dataset_role": []}
    joint = {}
    # No payload is touched unless both inventories are exactly as fixed.
    if len(splits) == len(specs):
        for name, root, dev, _, package_files, _ in specs:
            checks, skipped, roles = audit_takes(root, dev, splits[name][0], package_files,
                                                 name == "D2")
            packages[name]["checks"].update(checks)
            packages[name].update(skipped_test_entries=skipped, dataset_role=roles)
        records = [r for name in ("D1", "D2") for r in splits[name][0].values()]
        joint["development_family_grouping"] = gate(
            "development families", development_families, records)
        joint["test_family_disjoint"] = gate(
            "test families", test_families, records, splits["D1"][1])
    for name, *_, gates in specs:
        packages[name]["checks"] = collect(packages[name]["checks"], gates)
    joint = collect(joint, JOINT_GATES)
    results = [c for p in packages.values() for c in p["checks"].values()] + list(joint.values())
    ready = all(c["status"] == "PASS" for c in results)
    return {"status": "READY_FOR_DEV" if ready else "NOT_READY",
            "training_readiness": "NOT_CLAIMED", "packages": packages, "checks": joint}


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
