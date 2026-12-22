import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

SCRIPT = Path(__file__).parents[2] / "scripts/contact_d/readiness.py"
spec = importlib.util.spec_from_file_location("readiness", SCRIPT)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)

CHANNELS = ["distance_m", "smooth_m", "valid", "gate", "pitch_hz",
            "close_hold", "tension", "armed", "gong_decay"]
N_FRAMES, BLOCK, RATE = 20, 480, 48000
MARKER, LIMITER, AUDIO_START = 960, 480, 1440
SEALED = {f"contactD_curve_{i:03d}" for i in range(25, 31)}


# ---------------------------------------------------------------- legacy mini fixture
def fixture(root, d1=True):
    root.mkdir()
    records = []
    for i, split in enumerate(["train", "val"] + (["test"] * 6 if d1 else []), 1):
        take = f"contactD_curve_{i + (0 if d1 else 30):03}"
        records.append(dict(take=take, split=split, family="f", tag_ids=[0, 1],
                            sample_rate=48000, start_sample=960,
                            validation=dict(first_marker=960, limiter_latency=480,
                                            audio_start=1440)))
        p = root / "ddsp" / take / "aligned_controls.npz"
        p.parent.mkdir(parents=True)
        p.write_bytes(b"synthetic " + bytes([i]))
    (root / "manifest.json").write_text(json.dumps(records))
    lines = []
    for p in sorted((root / "ddsp").glob("*/*")):
        lines.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(root)}")
    (root / "SHA256SUMS").write_text("\n".join(lines))
    return records


# ---------------------------------------------------------------- full positive fixture
def _take_record(take, split, family, scenario, gongs, audio_start=AUDIO_START):
    duration = N_FRAMES * BLOCK
    end_frame = MARKER + duration
    return {
        "take": take, "split": split, "family": family, "scenario_name": scenario,
        "version": "D", "sample_rate": RATE, "start_sample": MARKER,
        "control_end_exclusive": end_frame, "control_s": duration / RATE,
        "ticks": N_FRAMES // 5, "gongs": len(gongs),
        "gong_ticks": [g // 2400 for g in gongs],
        "gong_frames": [g + MARKER for g in gongs],
        "validation": {"channel_peaks": [0.1] * 6, "raw_frames": duration + 192000,
                       "ticks": N_FRAMES // 5, "first_marker": MARKER,
                       "end_frame": end_frame, "limiter_latency": LIMITER,
                       "audio_start": audio_start, "audio_end": end_frame + LIMITER,
                       "gong_samples": list(gongs), "gongs": len(gongs),
                       "n_frames": N_FRAMES, "invalid_frames": 1},
    }


def write_take(root, take, split, family, scenario, gongs, *, audio_start=AUDIO_START,
               nan=False, hold_shift=False, conflate=False, audio_derived=False,
               drop_provenance=False):
    d = root / "ddsp" / take
    d.mkdir(parents=True, exist_ok=True)
    n_frames, block, rate = N_FRAMES, BLOCK, RATE
    duration = n_frames * block
    end_frame = MARKER + duration
    n_obs = n_frames // 5
    obs = []
    for i in range(n_obs):
        valid = 0.0 if i == 1 else 1.0  # one invalid-tracking observation
        obs.append((i / 20.0, [6.0 + 0.1 * i, 6.0, valid, valid, 329.62756, 0.0, 0.0, 0.0, 0.0]))
    lines = ["timestamp," + ",".join(CHANNELS)]
    for stamp, vals in obs:
        lines.append(f"{stamp:.2f}," + ",".join(repr(v) for v in vals))
    (d / "controls.csv").write_text("\n".join(lines) + "\n")
    controls = np.zeros((n_frames, len(CHANNELS)), dtype=np.float32)
    for i, (_, vals) in enumerate(obs):
        controls[i * 5:(i + 1) * 5, :] = vals
    if hold_shift:
        controls[4, :] = controls[5, :]  # one-frame shift across an observation boundary
    if nan:
        controls[2, 0] = np.nan
    mask = np.ones((n_frames, len(CHANNELS)), dtype=bool)
    if conflate:
        mask = np.repeat((controls[:, 2] != 0)[:, None], len(CHANNELS), axis=1)
    np.savez(d / "aligned_controls.npz", controls=controls, valid_mask=mask,
             frame_times_s=np.arange(n_frames) / 100.0,
             channel_names=np.array(CHANNELS),
             audio_sample_bounds=np.array([0, duration], dtype=np.int64))
    gong_samples = np.array(gongs, dtype=np.int64)
    onset = np.zeros(n_frames, dtype=np.uint8)
    if gong_samples.size:
        onset[np.searchsorted(np.arange(n_frames) * block, gong_samples)] = 1
    np.savez(d / "events.npz", gong_samples=gong_samples, gong_onset=onset)
    (d / "audio.wav").write_bytes(b"RIFF" + take.encode() + b"\x00" * 32)
    take_json = {"schema_version": "paired_take_v1", "take_id": take,
                 "profile": "mono_48k_100hz_v1", "audio": {"path": "audio.wav"},
                 "controls": {"path": "controls.csv", "format": "wide_periodic_csv",
                              "timestamp_column": "timestamp", "timestamp_unit": "seconds",
                              "timestamp_origin": "recording_start", "same_time_policy": "reject",
                              "unrepresentable_event_policy": "reject", "max_gap_s": None},
                 "channels": [{"name": c} for c in CHANNELS],
                 "clock": {"mode": "shared_clock", "offset_s": 0.0},
                 "alignment": {"partial_frame_policy": "drop_trailing_partial", "window_s": None,
                               "require_full_coverage": True, "reject_gaps": True}}
    (d / "take.json").write_text(json.dumps(take_json))
    events_text = ("events.npz gong_samples relative to audio.wav, "
                   "gong_onset at next or equal frame start")
    if audio_derived:
        events_text = "gong_samples detected from audio.wav envelope onset detection"
    contact = {"raw_frames": duration + 192000, "ticks": n_obs, "first_marker": MARKER,
               "end_frame": end_frame, "limiter_latency": LIMITER, "audio_start": audio_start,
               "audio_end": end_frame + LIMITER, "gong_samples": list(gongs), "gongs": len(gongs),
               "n_frames": n_frames, "invalid_frames": 1,
               "source": "shared channel 5 of 6, verified equal to channel 6",
               "events": events_text,
               "events_sha256": hashlib.sha256((d / "events.npz").read_bytes()).hexdigest()}
    if not drop_provenance and not audio_derived:
        contact["event_provenance"] = "sensor tracker ticks (OSC)"
    alignment_manifest = {
        "schema_version": "paired_take_aligned_v1", "take_id": take, "split": split,
        "profile": "mono_48k_100hz_v1", "dataset_role": "dev", "sample_rate_hz": rate,
        "audio_sample_width_bytes": 2, "frame_rate_hz": 100, "block_size_samples": block,
        "frame_sampling_convention": "frame_start_zoh", "n_frames": n_frames,
        "n_channels": len(CHANNELS), "audio_sample_bounds": [0, duration],
        "raw_audio_samples": duration, "dropped_trailing_samples": 0,
        "partial_frame_policy": "drop_trailing_partial",
        "channels": [{"name": c, "column": c, "semantics": "state"} for c in CHANNELS],
        "controls_spec": {"format": "wide_periodic_csv", "timestamp_column": "timestamp",
                          "timestamp_unit": "seconds", "timestamp_origin": "recording_start"},
        "clock": {"mode": "shared_clock", "offset_s": 0.0}, "contact": contact,
        "validity": {"all_valid": True, "per_channel": {
            c: {"valid_frames": n_frames, "total_frames": n_frames, "valid_fraction": 1.0,
                "event_count": n_obs} for c in CHANNELS}},
        "source_provenance": {
            "manifest_filename": "take.json",
            "manifest_sha256": hashlib.sha256((d / "take.json").read_bytes()).hexdigest(),
            "audio_relpath": "audio.wav",
            "audio_sha256": hashlib.sha256((d / "audio.wav").read_bytes()).hexdigest(),
            "controls_relpath": "controls.csv",
            "controls_sha256": hashlib.sha256((d / "controls.csv").read_bytes()).hexdigest()}}
    (d / "alignment_manifest.json").write_text(json.dumps(alignment_manifest))
    return _take_record(take, split, family, scenario, gongs, audio_start=audio_start)


def build_package(root, d1=True, **knobs):
    """Full synthetic package: dev takes with all six required files, sealed sentinels."""
    root.mkdir(parents=True, exist_ok=True)
    records, gongs_map = [], {}
    if d1:
        dev = []
        for i in range(1, 25):
            split = "train" if i <= 18 else "val"
            family = ("train_a", "train_b", "train_c")[i % 3] if i <= 18 else ("val_a", "val_b")[(i - 19) % 2]
            dev.append((f"contactD_curve_{i:03d}", split, family))
        sealed = sorted(SEALED)
    else:
        dev = []
        for k in range(12):
            split = "val" if k in (1, 3, 11) else "train"
            family = f"pair{k:02d}_{split}"
            dev.append((f"contactD_curve_{31 + 2 * k:03d}", split, family))
            dev.append((f"contactD_curve_{32 + 2 * k:03d}", split, family))
        sealed = []
    for idx, (take, split, family) in enumerate(dev):
        gongs = [4800] if idx % 4 == 0 else []
        scenario = family + ("_graze" if idx % 2 == 0 else "_confirm")
        records.append(write_take(root, take, split, family, scenario, gongs, **knobs))
        gongs_map[take] = (split, gongs)
    for take in sealed:
        d = root / "ddsp" / take
        d.mkdir(parents=True, exist_ok=True)
        (d / "aligned_controls.npz").write_bytes(b"SEALED-PAYLOAD-" + take.encode())
        records.append({"take": take, "split": "test", "family": "sealed_family"})
    (root / "manifest.json").write_text(json.dumps(records))
    ev = ["take,render_utc,split,t_s,target_sample,raw_gong_sample,raw_shared_sample"]
    for take, (split, gongs) in gongs_map.items():
        for g in gongs:
            ev.append(f"{take},2026-12-22T00:00:00+00:00,{split},{g / RATE},{g},"
                      f"{g + MARKER},{g + MARKER + LIMITER}")
    (root / "events.csv").write_text("\n".join(ev) + "\n")
    if not d1:
        pc = ["take,split,scenario,runs,gong_s,shortcut_extras_s"]
        for idx, (take, split, family) in enumerate(dev):
            scenario = family + ("_graze" if idx % 2 == 0 else "_confirm")
            gong_s = " ".join(str(g / RATE) for g in gongs_map[take][1])
            pc.append(f"{take},{split},{scenario},O10,{gong_s},")
        (root / "pair_checks.csv").write_text("\n".join(pc) + "\n")
    lines = []
    for p in sorted((root / "ddsp").glob("*/*")):
        lines.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(root)}")
    (root / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    return records


def build_both(tmp_path, **knobs):
    d1, d2 = tmp_path / "d1", tmp_path / "d2"
    build_package(d1, True, **knobs)
    build_package(d2, False, **knobs)
    return d1, d2


def rehash(root, relpath):
    """Update one SHA256SUMS line after tampering with a listed file."""
    sums = root / "SHA256SUMS"
    digest = hashlib.sha256((root / relpath).read_bytes()).hexdigest()
    lines = [f"{digest}  {relpath}" if line.endswith("  " + relpath) else line
             for line in sums.read_text().splitlines()]
    sums.write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------- legacy tests
def test_sealed_files_never_opened_or_hashed(tmp_path, monkeypatch):
    d1, d2 = tmp_path / "d1", tmp_path / "d2"
    records = fixture(d1)
    fixture(d2, False)
    sealed = {r["take"] for r in records if r["split"] == "test"}
    original_open = os.open
    original_hash = hashlib.sha256
    sealed_bytes = {b"synthetic " + bytes([i]) for i in range(3, 9)}
    opened = []

    def spy(path, *args, **kwargs):
        opened.append(str(path))
        assert not any(take in str(path) for take in sealed)
        assert "830737" not in str(path) and "V9" not in str(path)
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(os, "open", spy)
    def hash_spy(data=b""):
        assert data not in sealed_bytes
        return original_hash(data)
    monkeypatch.setattr(audit.hashlib, "sha256", hash_spy)
    result = audit.run(d1, d2)
    assert result["status"] == "NOT_READY"
    assert result["packages"]["D1"]["skipped_test_entries"] == 6
    assert opened


@pytest.mark.parametrize("change", ["duplicate", "test_count", "bad_split"])
def test_invalid_manifest_prevents_payload_access(tmp_path, monkeypatch, change):
    d1 = tmp_path / "d1"
    records = fixture(d1)
    if change == "duplicate":
        records.append(records[0])
    elif change == "test_count":
        records.pop()
    else:
        records[0]["split"] = "unknown"
    (d1 / "manifest.json").write_text(json.dumps(records))
    def forbidden(*args, **kwargs):
        raise AssertionError("checksums must not be accessed")
    monkeypatch.setattr(audit, "verify_sums", forbidden)
    assert audit.audit_package(d1, True)["checks"]["split"]["status"] == "FAIL"


def test_symlink_is_rejected(tmp_path):
    d1 = tmp_path / "d1"
    fixture(d1)
    target = d1 / "ddsp/contactD_curve_001/aligned_controls.npz"
    target.unlink()
    target.symlink_to("/etc/passwd")
    result = audit.audit_package(d1, True)
    assert result["checks"]["checksums"]["status"] == "FAIL"


@pytest.mark.parametrize("filename,check_name", [
    ("manifest.json", "split"), ("SHA256SUMS", "checksums"),
])
def test_required_metadata_symlink_fails(tmp_path, filename, check_name):
    d1 = tmp_path / "d1"
    fixture(d1)
    target = d1 / filename
    target.unlink()
    target.symlink_to("/etc/passwd")
    assert audit.audit_package(d1, True)["checks"][check_name]["status"] == "FAIL"


def test_intermediate_symlink_fails(tmp_path):
    d1 = tmp_path / "d1"
    fixture(d1)
    directory = d1 / "ddsp/contactD_curve_001"
    directory.rename(d1 / "other")
    directory.symlink_to(d1 / "other", target_is_directory=True)
    assert audit.audit_package(d1, True)["checks"]["checksums"]["status"] == "FAIL"


def test_traversal_is_rejected(tmp_path):
    d1 = tmp_path / "d1"
    fixture(d1)
    with (d1 / "SHA256SUMS").open("a") as f:
        f.write("\n" + "0" * 64 + "  ddsp/contactD_curve_001/../../../../etc/passwd")
    result = audit.audit_package(d1, True)
    assert result["checks"]["checksums"]["status"] == "FAIL"


def test_nested_sealed_identity_is_not_opened(tmp_path, monkeypatch):
    d1 = tmp_path / "d1"
    fixture(d1)
    with (d1 / "SHA256SUMS").open("a") as f:
        f.write("\n" + "0" * 64 + "  ddsp/contactD_curve_001/contactD_curve_003/secret")
    original = os.open
    def spy(path, *args, **kwargs):
        assert "contactD_curve_003" not in str(path)
        return original(path, *args, **kwargs)
    monkeypatch.setattr(os, "open", spy)
    result = audit.audit_package(d1, True)
    assert result["checks"]["checksums"]["status"] == "FAIL"


def test_alignment_is_independent_and_ambiguous_is_unverifiable():
    assert audit.alignment({"sample_rate": 48000, "start_sample": 960,
                            "validation": {"first_marker": 960, "limiter_latency": 480,
                                           "audio_start": 1440}}) == "PASS"
    assert audit.alignment({"sample_rate": 48000, "start_sample": 960}) == "UNVERIFIABLE"
    assert audit.alignment({"sample_rate": 48000, "start_sample": 960,
                            "validation": {"first_marker": 960, "limiter_latency": 480,
                                           "audio_start": 960}}) == "FAIL"
    assert audit.alignment({"sample_rate": 48000, "start_sample": 900,
                            "validation": {"first_marker": 900, "limiter_latency": 480,
                                           "audio_start": 1380}}) == "UNVERIFIABLE"
    assert audit.alignment({"validation": {"first_marker": 960, "limiter_latency": 480,
                                           "audio_start": 960}}) == "FAIL"


def test_family_leakage_and_missing_evidence():
    train = {"split": "train", "family": "alpha"}
    val = {"split": "val", "family": "alpha"}
    assert audit.family_grouping([train, val], sealed=False)["status"] == "FAIL"
    val["family"] = "beta"
    assert audit.family_grouping([train, val], sealed=False)["status"] == "PASS"
    assert audit.family_grouping([train, val], sealed=True)["status"] == "UNVERIFIABLE"
    val.pop("family")
    assert audit.family_grouping([train, val], sealed=False)["status"] == "UNVERIFIABLE"
    val["family"] = " beta "
    assert audit.family_grouping([train, val], sealed=False)["status"] == "UNVERIFIABLE"


def test_missing_pair_and_checksum_completeness_evidence(tmp_path):
    d1, d2 = tmp_path / "d1", tmp_path / "d2"
    fixture(d1)
    fixture(d2, False)
    sums = d2 / "SHA256SUMS"
    sums.write_text(sums.read_text().splitlines()[0] + "\n")
    result = audit.run(d1, d2)
    assert result["packages"]["D2"]["checks"]["matched_pairs"]["status"] == "UNVERIFIABLE"
    for package in result["packages"].values():
        assert package["checks"]["checksums"]["status"] == "PASS"
        # missing required dev checksum entries are a concrete inventory defect
        assert package["checks"]["checksum_completeness"]["status"] == "FAIL"
    assert result["packages"]["D1"]["checks"]["checksum_take_coverage"]["status"] == "PASS"
    assert result["packages"]["D2"]["checks"]["checksum_take_coverage"]["status"] == "UNVERIFIABLE"
    assert result["status"] == "NOT_READY"


def test_cross_package_family_leakage(tmp_path):
    d1, d2 = tmp_path / "d1", tmp_path / "d2"
    rows1, rows2 = fixture(d1), fixture(d2, False)
    rows1[0]["family"], rows1[1]["family"] = "alpha", "beta"
    rows2[0]["family"], rows2[1]["family"] = "gamma", "alpha"
    (d1 / "manifest.json").write_text(json.dumps(rows1))
    (d2 / "manifest.json").write_text(json.dumps(rows2))
    result = audit.run(d1, d2)
    assert result["checks"]["development_family_grouping"]["status"] == "FAIL"


def test_cli_nonzero_and_no_write(tmp_path):
    d1, d2 = tmp_path / "d1", tmp_path / "d2"
    fixture(d1)
    fixture(d2, False)
    before = sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*"))
    proc = subprocess.run([sys.executable, "-B", str(SCRIPT), "--d1", str(d1),
                           "--d2", str(d2)], capture_output=True, text=True)
    assert proc.returncode != 0
    assert json.loads(proc.stdout)["status"] == "NOT_READY"
    assert before == sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*"))


# ---------------------------------------------------------------- new: sealed spy with all checks active
def test_sealed_never_opened_listed_or_hashed_with_all_checks_active(tmp_path, monkeypatch):
    d1, d2 = build_both(tmp_path)
    sealed_bytes = {b"SEALED-PAYLOAD-" + t.encode() for t in SEALED}
    opened, hashed = [], []
    original_open, original_hash = os.open, hashlib.sha256

    def open_spy(path, *args, **kwargs):
        opened.append(str(path))
        assert not any(take in str(path) for take in SEALED), str(path)
        return original_open(path, *args, **kwargs)

    def listdir_spy(*args, **kwargs):
        raise AssertionError("audit must never call os.listdir")

    def scandir_spy(*args, **kwargs):
        raise AssertionError("audit must never call os.scandir")

    def hash_spy(data=b""):
        hashed.append(data)
        assert data not in sealed_bytes
        return original_hash(data)

    monkeypatch.setattr(os, "open", open_spy)
    monkeypatch.setattr(os, "listdir", listdir_spy)
    monkeypatch.setattr(os, "scandir", scandir_spy)
    monkeypatch.setattr(audit.hashlib, "sha256", hash_spy)
    result = audit.run(d1, d2)
    assert result["status"] == "READY_FOR_DEV"  # every gate ran, none touched sealed data
    assert result["packages"]["D1"]["skipped_test_entries"] == 6
    assert opened and hashed
    assert result["caveats"]["sealed_test_family_uninspected"]["status"] == "UNVERIFIABLE"


# ---------------------------------------------------------------- new: positive fixture
def test_positive_fixture_reaches_ready_for_dev_while_sealed_caveat_remains(tmp_path):
    d1, d2 = build_both(tmp_path)
    result = audit.run(d1, d2)
    assert result["status"] == "READY_FOR_DEV"
    assert result["training_readiness"] == "NOT_CLAIMED"
    gates = [c for p in result["packages"].values() for c in p["checks"].values()]
    gates.append(result["checks"]["development_family_grouping"])
    bad = [g for g in gates if g["status"] != "PASS"]
    assert not bad, bad
    assert result["caveats"]["sealed_test_family_uninspected"]["status"] == "UNVERIFIABLE"
    assert result["caveats"]["acoustic_alignment_diagnostic"]["status"] == "UNVERIFIABLE"
    assert result["packages"]["D1"]["skipped_test_entries"] == 6
    assert result["packages"]["D2"]["checks"]["matched_pairs"]["status"] == "PASS"


def test_cli_ready_for_dev_exits_zero_and_writes_nothing(tmp_path):
    d1, d2 = build_both(tmp_path)
    before = sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*"))
    proc = subprocess.run([sys.executable, "-B", str(SCRIPT), "--d1", str(d1),
                           "--d2", str(d2)], capture_output=True, text=True)
    assert proc.returncode == 0
    out = json.loads(proc.stdout)
    assert out["status"] == "READY_FOR_DEV"
    assert out["training_readiness"] == "NOT_CLAIMED"
    assert before == sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*"))


def test_main_exit_codes(tmp_path, monkeypatch):
    d1, d2 = build_both(tmp_path)
    monkeypatch.setattr(sys, "argv", ["readiness.py", "--d1", str(d1), "--d2", str(d2)])
    assert audit.main() == 0
    (d2 / "pair_checks.csv").write_text("take,split,scenario\ncontactD_curve_025,test,x\n")
    monkeypatch.setattr(sys, "argv", ["readiness.py", "--d1", str(d1), "--d2", str(d2)])
    assert audit.main() == 1


# ---------------------------------------------------------------- new: checksum completeness
def test_missing_required_dev_checksum_entry_fails(tmp_path):
    d1, d2 = build_both(tmp_path)
    rel = "ddsp/contactD_curve_001/audio.wav"
    sums = d1 / "SHA256SUMS"
    sums.write_text("\n".join(l for l in sums.read_text().splitlines()
                              if not l.endswith("  " + rel)) + "\n")
    result = audit.run(d1, d2)
    gate = result["packages"]["D1"]["checks"]["checksum_completeness"]
    assert gate["status"] == "FAIL"
    assert "audio.wav" in gate["detail"]
    assert result["packages"]["D1"]["checks"]["checksums"]["status"] == "PASS"
    assert result["status"] == "NOT_READY"


# ---------------------------------------------------------------- new: pair checks
def test_pair_train_val_straddle_fails(tmp_path):
    d1, d2 = build_both(tmp_path)
    pc = (d2 / "pair_checks.csv").read_text().splitlines()
    pc[1], pc[3] = pc[3], pc[1]  # first adjacent pair is now val take + train take
    (d2 / "pair_checks.csv").write_text("\n".join(pc) + "\n")
    result = audit.run(d1, d2)
    gate = result["packages"]["D2"]["checks"]["matched_pairs"]
    assert gate["status"] == "FAIL"
    assert "straddles" in gate["detail"]


def test_pair_referencing_sealed_take_fails(tmp_path):
    d1, d2 = build_both(tmp_path)
    with (d2 / "pair_checks.csv").open("a") as f:
        f.write("contactD_curve_025,test,midway_graze,O1,,\n")
    result = audit.run(d1, d2)
    gate = result["packages"]["D2"]["checks"]["matched_pairs"]
    assert gate["status"] == "FAIL"
    assert "sealed" in gate["detail"]


# ---------------------------------------------------------------- new: alignment shifts
@pytest.mark.parametrize("bad_start,expect", [(2880, "double-shift"), (0, "double-shift"),
                                               (480, "wrong-sign")])
def test_double_shift_and_wrong_sign_fail(tmp_path, bad_start, expect):
    d1 = tmp_path / "d1"
    build_package(d1, True, audio_start=bad_start)
    result = audit.audit_package(d1, True)
    assert result["checks"]["per_take_alignment"]["status"] == "FAIL"
    assert expect in result["checks"]["per_take_alignment"]["detail"]
    assert result["checks"]["raw_alignment_metadata"]["status"] == "FAIL"


def test_ambiguous_alignment_is_unverifiable(tmp_path):
    assert audit.alignment({"sample_rate": 48000, "start_sample": 960,
                            "validation": {"first_marker": 960, "limiter_latency": 480}}) == "UNVERIFIABLE"
    assert audit.alignment({"sample_rate": 48000, "start_sample": 960,
                            "validation": {"first_marker": 960, "limiter_latency": 480,
                                           "audio_start": 1440 + 480}}) == "FAIL"
    d1 = tmp_path / "d1"
    build_package(d1, True)
    for take in ("contactD_curve_001", "contactD_curve_002"):
        p = d1 / "ddsp" / take / "alignment_manifest.json"
        doc = json.loads(p.read_text())
        doc["contact"].pop("audio_start")
        p.write_text(json.dumps(doc))
        rehash(d1, f"ddsp/{take}/alignment_manifest.json")
    recs = json.loads((d1 / "manifest.json").read_text())
    for r in recs:
        if r["take"] in ("contactD_curve_001", "contactD_curve_002"):
            r["validation"].pop("audio_start")
    (d1 / "manifest.json").write_text(json.dumps(recs))
    result = audit.audit_package(d1, True)
    assert result["checks"]["per_take_alignment"]["status"] == "UNVERIFIABLE"
    assert result["checks"]["raw_alignment_metadata"]["status"] == "UNVERIFIABLE"


# ---------------------------------------------------------------- new: controls
def _tamper_npz(root, take, mutate):
    rel = f"ddsp/{take}/aligned_controls.npz"
    path = root / rel
    with np.load(path) as z:
        arrays = {k: z[k] for k in z.files}
    mutate(arrays)
    np.savez(path, **arrays)
    rehash(root, rel)


def test_nan_inf_controls_fail(tmp_path):
    d1, d2 = build_both(tmp_path)
    _tamper_npz(d1, "contactD_curve_001",
                lambda a: a["controls"].__setitem__((2, 0), np.inf))
    result = audit.run(d1, d2)
    gate = result["packages"]["D1"]["checks"]["controls_hold"]
    assert gate["status"] == "FAIL"
    assert "finite" in gate["detail"]


def test_broken_20hz_hold_one_frame_shift_fails(tmp_path):
    d1, d2 = build_both(tmp_path)
    def shift(a):
        a["controls"][4, :] = a["controls"][5, :]
    _tamper_npz(d1, "contactD_curve_001", shift)
    result = audit.run(d1, d2)
    gate = result["packages"]["D1"]["checks"]["controls_hold"]
    assert gate["status"] == "FAIL"
    assert "ZOH" in gate["detail"]


def test_validity_touch_coverage_conflation_fails(tmp_path):
    d1, d2 = build_both(tmp_path, conflate=True)
    result = audit.run(d1, d2)
    gate = result["packages"]["D1"]["checks"]["controls_hold"]
    assert gate["status"] == "FAIL"
    assert "conflates" in gate["detail"]


# ---------------------------------------------------------------- new: events / provenance
def test_audio_derived_gong_provenance_fails(tmp_path):
    d1, d2 = build_both(tmp_path, audio_derived=True)
    result = audit.run(d1, d2)
    gate = result["packages"]["D1"]["checks"]["event_provenance"]
    assert gate["status"] == "FAIL"
    assert "audio-derived" in gate["detail"]


def test_ambiguous_gong_provenance_is_unverifiable(tmp_path):
    d1, d2 = build_both(tmp_path, drop_provenance=True)
    for pkg in (d1, d2):
        for p in (pkg / "ddsp").glob("*/alignment_manifest.json"):
            doc = json.loads(p.read_text())
            doc["contact"]["events"] = "stored per take"
            p.write_text(json.dumps(doc))
            rehash(pkg, str(p.relative_to(pkg)))
    result = audit.run(d1, d2)
    gate = result["packages"]["D1"]["checks"]["event_provenance"]
    assert gate["status"] == "UNVERIFIABLE"
    assert result["status"] == "NOT_READY"


def test_event_coordinate_tamper_fails(tmp_path):
    d1, d2 = build_both(tmp_path)
    ev = (d1 / "events.csv").read_text().splitlines()
    # take 001 has a gong at target 4800 -> raw 5760, shared 6240
    ev[1] = ev[1].replace(",5760,6240", ",5760,5760")  # shared-stem coordinate collapsed
    (d1 / "events.csv").write_text("\n".join(ev) + "\n")
    result = audit.run(d1, d2)
    gate = result["packages"]["D1"]["checks"]["events_coordinates"]
    assert gate["status"] == "FAIL"
    assert "shared" in gate["detail"] or "coordinates" in gate["detail"]


def test_gong_frames_in_shared_coordinates_fail(tmp_path):
    d1, d2 = build_both(tmp_path)
    recs = json.loads((d1 / "manifest.json").read_text())
    for r in recs:
        if r["take"] == "contactD_curve_001":
            r["gong_frames"] = [g + LIMITER for g in r["gong_frames"]]  # shared-stem coords
    (d1 / "manifest.json").write_text(json.dumps(recs))
    result = audit.run(d1, d2)
    gate = result["packages"]["D1"]["checks"]["events_coordinates"]
    assert gate["status"] == "FAIL"
    assert "shared-stem" in gate["detail"]


# ---------------------------------------------------------------- new: source hygiene
def test_source_never_lists_directories_or_loads_paths():
    src = SCRIPT.read_text()
    assert "os.listdir" not in src
    assert "os.scandir" not in src
    assert ".glob(" not in src and "glob.glob" not in src and "iglob" not in src
    assert "allow_pickle=True" not in src
    assert "/home/" not in src
    for line in src.splitlines():
        if "np.load(" in line and '"""' not in line:
            assert "io.BytesIO" in line


# ---------------------------------------------------------------- new: error-branch coverage
def test_reader_error_paths(tmp_path):
    root = tmp_path / "p"
    root.mkdir()
    (root / "bad.json").write_text("{oops")
    _, err = audit.read_json(root, "bad.json")
    assert err["status"] == "FAIL" and "malformed JSON" in err["detail"]
    (root / "empty.csv").write_text("")
    _, err = audit.read_csv_rows(root, "empty.csv")
    assert err["status"] == "FAIL" and "empty CSV" in err["detail"]
    (root / "bad.csv").write_bytes(b"\xff\xfe")
    _, err = audit.read_csv_rows(root, "bad.csv")
    assert err["status"] == "FAIL" and "malformed CSV" in err["detail"]
    _, err = audit.load_npz_bytes(b"junk", "x.npz")
    assert err["status"] == "FAIL" and "unparseable npz" in err["detail"]
    _, err = audit.read_bytes(root, "nope.txt")
    assert err["status"] == "UNVERIFIABLE" and "missing" in err["detail"]
    with pytest.raises(ValueError):
        audit.safe_read(root, "../escape")
    with pytest.raises(ValueError):
        audit.safe_read(str(tmp_path / "v9"), "x")


def test_load_split_branches(tmp_path):
    root = tmp_path / "p"
    root.mkdir()
    (root / "manifest.json").write_bytes(b"\xff invalid utf8")
    assert audit.load_split(root, True)[1]["status"] == "UNVERIFIABLE"
    (root / "manifest.json").write_text(json.dumps({"x": 1}))
    assert audit.load_split(root, True)[1]["status"] == "FAIL"
    (root / "manifest.json").write_text(
        json.dumps([{"take": "contactD_curve_001", "split": "train"}, 5]))
    assert audit.load_split(root, True)[1]["status"] == "FAIL"
    (root / "manifest.json").write_text(
        json.dumps([{"take": "contactD_curve_001", "split": "train"}]))
    assert audit.load_split(root, True)[1]["status"] == "FAIL"


def test_verify_sums_error_branches(tmp_path):
    root = tmp_path / "p"
    fixture(root)
    dev = frozenset({"contactD_curve_001", "contactD_curve_002"})
    sealed = frozenset(f"contactD_curve_{i:03}" for i in range(3, 9))
    sums = root / "SHA256SUMS"
    original = sums.read_text()
    lines = original.splitlines()
    sums.write_text("garbage\n" + original)
    r = audit.verify_sums(root, dev, sealed)
    assert r["check"]["status"] == "FAIL" and "malformed checksum" in r["check"]["detail"]
    sums.write_text(original + "\n" + lines[0])
    r = audit.verify_sums(root, dev, sealed)
    assert "duplicate checksum path" in r["check"]["detail"]
    sums.write_text("0" * 64 + lines[0][64:] + "\n" + "\n".join(lines[1:]))
    r = audit.verify_sums(root, dev, sealed)
    assert "checksum mismatch" in r["check"]["detail"]
    (root / "ddsp/contactD_curve_001/sub").mkdir()
    sums.write_text(original + "\n" + "0" * 64 + "  ddsp/contactD_curve_001/sub")
    r = audit.verify_sums(root, dev, sealed)
    assert "unsafe file" in r["check"]["detail"]
    (root / "ddsp/contactD_curve_001/aligned_controls.npz").unlink()
    sums.write_text(original)
    r = audit.verify_sums(root, dev, sealed)
    assert r["check"]["status"] == "UNVERIFIABLE" and "unreadable file" in r["check"]["detail"]
    sums.write_bytes(b"\xff\xfe invalid")
    r = audit.verify_sums(root, dev, sealed)
    assert r["check"]["status"] == "UNVERIFIABLE" and "checksums unavailable" in r["check"]["detail"]


def test_required_inventory_listed_but_unverified():
    required = {f"ddsp/contactD_curve_001/{f}" for f in audit.REQUIRED_TAKE_FILES}
    sr = {"check": audit.check("UNVERIFIABLE", "unreadable"), "sums": {r: "a" * 64 for r in required},
          "verified": frozenset(sorted(required)[:-1])}
    assert audit.required_inventory(sr, frozenset({"contactD_curve_001"}))["status"] == "UNVERIFIABLE"
    sr["check"] = audit.check("PASS", "ok")
    assert audit.required_inventory(sr, frozenset({"contactD_curve_001"}))["status"] == "FAIL"


PAIR_DEV = frozenset({"contactD_curve_031", "contactD_curve_032"})
PAIR_DEV3 = frozenset({"contactD_curve_031", "contactD_curve_032", "contactD_curve_033"})
PAIR_LABELS = {"contactD_curve_031": {"split": "train", "family": "fam"},
               "contactD_curve_032": {"split": "train", "family": "fam"}}


@pytest.mark.parametrize("header,rows,labels,dev,status,fragment", [
    ("take,split", ["contactD_curve_031,train"], PAIR_LABELS, PAIR_DEV, "FAIL", "missing column"),
    ("take,split,scenario", ["contactD_curve_031"], PAIR_LABELS, PAIR_DEV, "FAIL", "too few columns"),
    ("take,split,scenario", ["contactD_curve_99x,train,fam_graze"], PAIR_LABELS, PAIR_DEV, "FAIL", "invalid take"),
    ("take,split,scenario", ["contactD_curve_099,train,fam_graze"], PAIR_LABELS, PAIR_DEV, "FAIL", "non-development"),
    ("take,split,scenario", ["contactD_curve_031,val,fam_graze"], PAIR_LABELS, PAIR_DEV, "FAIL", "split disagrees"),
    ("take,split,scenario", ["contactD_curve_031,train,fam_graze", "contactD_curve_031,train,fam_graze"],
     PAIR_LABELS, PAIR_DEV, "FAIL", "duplicate take"),
    ("take,split,scenario", ["contactD_curve_031,train,fam_graze"], PAIR_LABELS, PAIR_DEV, "UNVERIFIABLE", "lists 1 of 2"),
    ("take,split,scenario", ["contactD_curve_031,train,fam_graze", "contactD_curve_032,train,fam_graze",
                             "contactD_curve_031,train,fam_graze"], PAIR_LABELS, PAIR_DEV, "FAIL", "duplicate take"),
    ("take,split,scenario", ["contactD_curve_031,train,fam_graze", "contactD_curve_032,train,fam_graze",
                             "contactD_curve_033,train,fam_graze"],
     {"contactD_curve_031": {"split": "train", "family": "fam"},
      "contactD_curve_032": {"split": "train", "family": "fam"},
      "contactD_curve_033": {"split": "train", "family": "fam"}}, PAIR_DEV3, "UNVERIFIABLE", "odd pair_checks.csv row count"),
    ("take,split,scenario", ["contactD_curve_031,train,fam_graze", "contactD_curve_032,train,fam_graze"],
     {"contactD_curve_031": {"split": "train", "family": "fam"},
      "contactD_curve_032": {"split": "train", "family": "other"}}, PAIR_DEV, "UNVERIFIABLE", "family mismatch"),
    ("take,split,scenario", ["contactD_curve_031,train,wrong_graze", "contactD_curve_032,train,fam_graze"],
     PAIR_LABELS, PAIR_DEV, "UNVERIFIABLE", "scenario prefix"),
])
def test_pair_checks_branches(tmp_path, header, rows, labels, dev, status, fragment):
    root = tmp_path / "pairs"
    root.mkdir()
    (root / "pair_checks.csv").write_text(header + "\n" + "\n".join(rows) + "\n")
    r = audit.pair_checks(root, dev, frozenset(), labels)
    assert r["status"] == status and fragment in r["detail"]


def test_unexpected_pair_checks_in_d1_is_unverifiable(tmp_path):
    d1 = tmp_path / "d1"
    fixture(d1)
    (d1 / "pair_checks.csv").write_text("take,split,scenario\ncontactD_curve_001,train,f\n")
    r = audit.audit_package(d1, True)
    assert r["checks"]["matched_pairs"]["status"] == "UNVERIFIABLE"
    assert "unexpected" in r["checks"]["matched_pairs"]["detail"]


def test_cross_package_take_collision_fails(tmp_path):
    d1, d2 = tmp_path / "a", tmp_path / "b"
    recs = fixture(d1)
    fixture(d2, False)
    (d2 / "manifest.json").write_text(json.dumps([r for r in recs if r["split"] != "test"]))
    result = audit.run(d1, d2)
    gate = result["packages"]["D2"]["checks"]["split"]
    assert gate["status"] == "FAIL" and "collision" in gate["detail"]
    assert result["status"] == "NOT_READY"


def test_alignment_check_generic_inconsistency_detail():
    r = audit.alignment_check({"sample_rate": 48000, "start_sample": 960,
                               "validation": {"first_marker": 960, "limiter_latency": 480,
                                              "audio_start": 1000}})
    assert r["status"] == "FAIL" and "inconsistent alignment fields" in r["detail"]
