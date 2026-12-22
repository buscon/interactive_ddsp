import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

SCRIPT = Path(__file__).parents[2] / "scripts/contact_d/readiness.py"
spec = importlib.util.spec_from_file_location("readiness", SCRIPT)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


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
        assert package["checks"]["checksum_completeness"]["status"] == "UNVERIFIABLE"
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
