"""Synthetic-only CPU tests for scripts/multivoice/validate_v7_dataset.py."""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts" / "multivoice"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import validate_v7_dataset as v7  # noqa: E402


SR = 48_000
N_CH = 13
TRAIN_IDS = sorted(v7.EXPECTED_TRAIN_IDS)
VAL_IDS = sorted(v7.EXPECTED_VAL_IDS)
TEST_IDS = sorted(v7.FORBIDDEN_TEST_IDS)


def _make_13ch_signal(
    n_frames: int,
    *,
    resid_db: float = -80.0,
    bad_prefix_frames: int = 0,
    bad_prefix_resid_db: float = -15.0,
    seed: int = 0,
) -> np.ndarray:
    """Build synthetic 13-channel v7 float32 audio with exact stem residual."""
    rng = np.random.default_rng(seed)
    audio = np.zeros((n_frames, N_CH), dtype=np.float32)
    cont = rng.normal(0.0, 0.2, size=(n_frames, 2)).astype(np.float32)
    touch = rng.normal(0.0, 0.1, size=(n_frames, 2)).astype(np.float32)
    pre = (cont + touch).astype(np.float32)

    noise = rng.normal(0.0, 1.0, size=(n_frames, 2)).astype(np.float64)
    pre_rms = np.sqrt(np.mean(pre.astype(np.float64) ** 2))

    def _scaled_noise(sl: slice, target_db: float) -> np.ndarray:
        seg = noise[sl]
        seg_rms = np.sqrt(np.mean(seg ** 2))
        if seg_rms == 0:
            return seg
        gain = pre_rms * (10.0 ** (target_db / 20.0)) / seg_rms
        return (seg * gain).astype(np.float32)

    if bad_prefix_frames > 0:
        pre[:bad_prefix_frames] = pre[:bad_prefix_frames] + _scaled_noise(
            slice(0, bad_prefix_frames), bad_prefix_resid_db
        )
        if bad_prefix_frames < n_frames:
            pre[bad_prefix_frames:] = pre[bad_prefix_frames:] + _scaled_noise(
                slice(bad_prefix_frames, n_frames), resid_db
            )
    else:
        pre = pre + _scaled_noise(slice(0, n_frames), resid_db)

    audio[:, 0:2] = pre
    audio[:, 2:4] = pre
    audio[:, 4:6] = cont
    audio[:, 6:8] = touch
    return audio


def _write_take(
    root: Path,
    curve_id: str,
    split: str,
    audio: np.ndarray,
    *,
    sound: str = "03_harmonicSwarm",
    sr: int = SR,
    fmt: str = "AIFF",
    subtype: str = "FLOAT",
    sidecar_overrides: dict | None = None,
) -> tuple[Path, Path]:
    base = f"{sound}_curve_{curve_id}"
    aiff_path = root / f"{base}.aiff"
    json_path = root / f"{base}.json"
    sf.write(str(aiff_path), audio, sr, format=fmt, subtype=subtype)
    meta = {
        "sound": sound,
        "curve": f"curve_{curve_id}",
        "base": base,
        "split": split,
        "sampleRate_Hz": sr,
        "n_channels": int(audio.shape[1]),
    }
    if sidecar_overrides:
        meta.update(sidecar_overrides)
    json_path.write_text(json.dumps(meta, indent=2))
    return aiff_path, json_path


def _write_splits(root: Path, splits: dict) -> Path:
    p = root / "splits.json"
    p.write_text(json.dumps(splits, indent=2))
    return p


def _populate_full_dataset(
    ds: Path,
    *,
    overrides: dict[str, tuple[np.ndarray, dict]] | None = None,
    include_test: bool = False,
) -> list[tuple[Path, Path]]:
    """Populate all 14 train + 3 val takes (and optional chmod-000 test takes)."""
    overrides = overrides or {}
    default_clean = _make_13ch_signal(30_000, resid_db=-80.0, seed=99)
    for cid in TRAIN_IDS:
        if cid in overrides:
            audio, kw = overrides[cid]
            _write_take(ds, cid, "train", audio, **kw)
        else:
            _write_take(ds, cid, "train", default_clean)
    for cid in VAL_IDS:
        if cid in overrides:
            audio, kw = overrides[cid]
            _write_take(ds, cid, "val", audio, **kw)
        else:
            _write_take(ds, cid, "val", default_clean)

    locked_test_files: list[tuple[Path, Path]] = []
    splits_obj: dict[str, list[str]] = {"train": list(TRAIN_IDS), "val": list(VAL_IDS)}
    if include_test:
        for cid in TEST_IDS:
            aiff_p, json_p = _write_take(
                ds, cid, "test", _make_13ch_signal(30_000, resid_db=-10.0, seed=3)
            )
            os.chmod(aiff_p, 0o000)
            os.chmod(json_p, 0o000)
            locked_test_files.append((aiff_p, json_p))
        splits_obj["test"] = list(TEST_IDS)

    _write_splits(ds, splits_obj)
    return locked_test_files


@pytest.fixture()
def tmp_opencode_dir():
    base = Path("/tmp/opencode")
    base.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=base, prefix="v7val_test_") as d:
        yield Path(d)


def test_valid_dataset_passes_and_excludes_test_before_open(tmp_opencode_dir: Path):
    ds = tmp_opencode_dir / "dataset"
    ds.mkdir()
    out_dir = tmp_opencode_dir / "out_session"

    train_len = 24_000 + 1_920 + 240_000
    train_audio = _make_13ch_signal(
        train_len, resid_db=-80.0, bad_prefix_frames=24_000, bad_prefix_resid_db=-15.0, seed=1
    )
    locked = _populate_full_dataset(
        ds, overrides={"001": (train_audio, {})}, include_test=True
    )

    try:
        report = v7.validate_dataset(
            ds, out_dir=out_dir, chunk_frames=4096, write_sha256sums=True
        )
    finally:
        for aiff_p, json_p in locked:
            os.chmod(aiff_p, 0o644)
            os.chmod(json_p, 0o644)

    assert report["schema_version"] == v7.SCHEMA_VERSION
    assert report["aggregate_status"] == "PASS"
    assert report["manifest"]["selected_train_ids"] == TRAIN_IDS
    assert report["manifest"]["selected_val_ids"] == VAL_IDS
    assert report["manifest"]["excluded_test_ids"] == TEST_IDS
    assert report["manifest"]["excluded_test_count"] == 3

    takes = {t["id"]: t for t in report["takes"]}
    assert takes["001"]["status"] == "PASS"
    assert takes["001"]["supports_train_crop_240k"] is True
    assert takes["001"]["authoritative_resid_db"] < -70.0
    assert takes["001"]["supplemental_resid_db"] > -30.0
    assert takes["004"]["status"] == "PASS"
    assert (out_dir / "report.json").is_file()
    sha_text = (out_dir / "SHA256SUMS").read_text()
    sha_files = [line.split("  ", 1)[1] for line in sha_text.splitlines()]
    for tid in TEST_IDS:
        assert all(f"curve_{tid}" not in fname for fname in sha_files)
    assert "03_harmonicSwarm_curve_001.aiff" in sha_files


def test_val_0_to_05s_noise_fails_authoritative_window(tmp_opencode_dir: Path):
    ds = tmp_opencode_dir / "dataset"
    ds.mkdir()
    out_dir = tmp_opencode_dir / "out_val_fail"

    val_audio = _make_13ch_signal(
        40_000, resid_db=-80.0, bad_prefix_frames=24_000, bad_prefix_resid_db=-15.0, seed=2
    )
    _populate_full_dataset(ds, overrides={"004": (val_audio, {})})

    report = v7.validate_dataset(ds, out_dir=out_dir, chunk_frames=4096)
    takes = {t["id"]: t for t in report["takes"]}
    assert takes["001"]["status"] == "PASS"
    assert takes["001"]["supports_train_crop_240k"] is False
    assert takes["004"]["status"] == "FAIL"
    assert takes["004"]["authoritative_resid_db"] > -60.0
    assert takes["004"]["supplemental_resid_db"] < -70.0
    assert report["aggregate_status"] == "FAIL"


def test_near_threshold_band_never_passes(tmp_opencode_dir: Path):
    ds = tmp_opencode_dir / "dataset"
    ds.mkdir()
    out_dir = tmp_opencode_dir / "out_near"

    _populate_full_dataset(
        ds, overrides={"001": (_make_13ch_signal(30_000, resid_db=-60.0, seed=1), {})}
    )

    report = v7.validate_dataset(ds, out_dir=out_dir)
    takes = {t["id"]: t for t in report["takes"]}
    assert takes["001"]["status"] == "NEAR_THRESHOLD_RECHECK"
    assert report["aggregate_status"] == "NEAR_THRESHOLD_RECHECK"


def test_streaming_matches_independent_float64_calculation(tmp_opencode_dir: Path):
    ds = tmp_opencode_dir / "dataset"
    ds.mkdir()
    out_dir = tmp_opencode_dir / "out_exact"

    audio = _make_13ch_signal(31_337, resid_db=-68.5, seed=7)
    _populate_full_dataset(ds, overrides={"001": (audio, {})})

    report = v7.validate_dataset(ds, out_dir=out_dir, chunk_frames=1024)
    takes = {t["id"]: t for t in report["takes"]}

    seg = audio[24_000:].astype(np.float64)
    pre = seg[:, [2, 3]]
    resid = pre - seg[:, [4, 5]] - seg[:, [6, 7]]
    power = float(np.mean(pre ** 2)) + 1e-20
    expected_db = 10.0 * np.log10(float(np.mean(resid ** 2)) / power + 1e-20)
    assert abs(takes["001"]["authoritative_resid_db"] - expected_db) < 1e-9


@pytest.mark.parametrize(
    "bad_splits",
    [
        # Duplicate within split
        {"train": TRAIN_IDS + ["001"], "val": VAL_IDS},
        # Duplicate across splits
        {"train": TRAIN_IDS, "val": VAL_IDS + ["001"]},
        # Unexpected split key
        {"train": TRAIN_IDS, "val": VAL_IDS, "dev": ["999"]},
        # Held-out 830737 or test substring
        {"train": ["830737"] + TRAIN_IDS[1:], "val": VAL_IDS},
        {"train": TRAIN_IDS, "val": ["test_004"] + VAL_IDS[1:]},
        # Empty train
        {"train": [], "val": VAL_IDS},
        # Forbidden test IDs 007, 014, 020 injected into train or val
        {"train": TRAIN_IDS + ["007"], "val": VAL_IDS},
        {"train": ["014"] + TRAIN_IDS[1:], "val": VAL_IDS},
        {"train": TRAIN_IDS, "val": VAL_IDS + ["020"]},
        # Unknown ID outside allowlist
        {"train": ["099"] + TRAIN_IDS[1:], "val": VAL_IDS},
        {"train": TRAIN_IDS, "val": ["099"] + VAL_IDS[1:]},
        # Missing required train or val ID
        {"train": TRAIN_IDS[:-1], "val": VAL_IDS},
        {"train": TRAIN_IDS, "val": VAL_IDS[:-1]},
        # Swapped train and val IDs
        {"train": ["004"] + TRAIN_IDS[1:], "val": ["001"] + VAL_IDS[1:]},
    ],
)
def test_manifest_validation_rejects_adversarial_splits_before_open(
    tmp_opencode_dir: Path, bad_splits: dict
):
    ds = tmp_opencode_dir / "dataset"
    ds.mkdir()
    out_dir = tmp_opencode_dir / "out_bad_manifest"
    _write_splits(ds, bad_splits)

    # Prove _validate_take (and therefore any sidecar/audio open) is NEVER called
    with mock.patch("validate_v7_dataset._validate_take") as spy_take:
        with pytest.raises(ValueError):
            v7.validate_dataset(ds, out_dir=out_dir)
        spy_take.assert_not_called()


def test_symlinks_intermediate_and_root_escape_refused(tmp_opencode_dir: Path):
    ds = tmp_opencode_dir / "dataset"
    ds.mkdir()
    outside = tmp_opencode_dir / "outside"
    outside.mkdir()

    _populate_full_dataset(ds)
    real_aiff, _ = _write_take(outside, "001", "train", _make_13ch_signal(30_000, seed=1))
    sym_aiff = ds / "03_harmonicSwarm_curve_001.aiff"
    sym_aiff.unlink()
    sym_aiff.symlink_to(real_aiff)

    report = v7.validate_dataset(ds, out_dir=tmp_opencode_dir / "out_sym")
    takes = {t["id"]: t for t in report["takes"]}
    assert takes["001"]["status"] == "FAIL"
    assert report["aggregate_status"] == "FAIL"

    sym_root = tmp_opencode_dir / "sym_dataset"
    sym_root.symlink_to(ds)
    with pytest.raises(ValueError, match="symlink"):
        v7.validate_dataset(sym_root, out_dir=tmp_opencode_dir / "out_sym_root")

    with pytest.raises(ValueError):
        v7.safe_open_relative(ds, "../outside/03_harmonicSwarm_curve_001.aiff")


def test_source_mutation_during_read_fails_closed(tmp_opencode_dir: Path):
    ds = tmp_opencode_dir / "dataset"
    ds.mkdir()
    _populate_full_dataset(ds)

    real_fstat = os.fstat
    calls = {"n": 0}

    def mutating_fstat(fd: int):
        st = real_fstat(fd)
        calls["n"] += 1
        if calls["n"] == 3:
            fake = list(st)
            fake[6] = st.st_size + 128
            return os.stat_result(fake)
        return st

    with mock.patch("validate_v7_dataset.os.fstat", side_effect=mutating_fstat):
        report = v7.validate_dataset(ds, out_dir=tmp_opencode_dir / "out_race")
    assert report["aggregate_status"] == "FAIL"


def test_nonfinite_format_rate_channel_length_and_alignment_failures(tmp_opencode_dir: Path):
    ds = tmp_opencode_dir / "dataset"
    ds.mkdir()

    nan_audio = _make_13ch_signal(30_000, seed=1)
    nan_audio[25_000, 2] = np.nan

    _populate_full_dataset(
        ds,
        overrides={
            "001": (nan_audio, {}),
            "002": (_make_13ch_signal(30_000, seed=2), {"subtype": "PCM_16"}),
            "003": (_make_13ch_signal(30_000, seed=3), {"sr": 44_100}),
            "005": (_make_13ch_signal(30_000, seed=4)[:, :12], {}),
            "006": (_make_13ch_signal(24_000, seed=5), {}),
            "008": (
                _make_13ch_signal(30_000, seed=6),
                {"sidecar_overrides": {"sound": "02_forestPad"}},
            ),
        },
    )

    report = v7.validate_dataset(ds, out_dir=tmp_opencode_dir / "out_bad_audio")
    takes = {t["id"]: t for t in report["takes"]}
    assert takes["001"]["status"] == "FAIL"
    assert takes["001"]["all_finite"] is False
    assert takes["002"]["status"] == "FAIL"
    assert takes["003"]["status"] == "FAIL"
    assert takes["005"]["status"] == "FAIL"
    assert takes["006"]["status"] == "UNAVAILABLE"
    assert takes["008"]["status"] == "FAIL"
    assert takes["004"]["status"] == "PASS"
    assert report["aggregate_status"] == "FAIL"

    with pytest.raises(ValueError, match="64"):
        v7.validate_dataset(
            ds,
            out_dir=tmp_opencode_dir / "out_bad_align",
            train_skip_frames=24_001,
        )


def test_no_clobber_and_partial_write_failure(tmp_opencode_dir: Path):
    ds = tmp_opencode_dir / "dataset"
    ds.mkdir()
    _populate_full_dataset(ds)

    existing_out = tmp_opencode_dir / "existing_out"
    existing_out.mkdir()
    sentinel = existing_out / "report.json"
    sentinel.write_text("do not overwrite")

    with pytest.raises(FileExistsError):
        v7.validate_dataset(ds, out_dir=existing_out)
    assert sentinel.read_text() == "do not overwrite"

    partial_out = tmp_opencode_dir / "partial_out"
    with mock.patch("validate_v7_dataset.os.write", side_effect=OSError("disk full")):
        with pytest.raises(OSError, match="disk full"):
            v7.validate_dataset(ds, out_dir=partial_out)
    assert not (partial_out / "report.json").exists()
