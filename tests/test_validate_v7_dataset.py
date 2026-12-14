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

    # Add controlled residual to ch2/3 so (pre - cont - touch) has target dB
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

    # Train: 0..0.5s noisy (-15 dB), 24000..end clean (-80 dB) -> train PASSES
    train_len = 24_000 + 1_920 + 240_000
    train_audio = _make_13ch_signal(
        train_len, resid_db=-80.0, bad_prefix_frames=24_000, bad_prefix_resid_db=-15.0, seed=1
    )
    _write_take(ds, "001", "train", train_audio)

    # Val: 0..end clean (-80 dB) -> val PASSES
    val_audio = _make_13ch_signal(30_000, resid_db=-80.0, seed=2)
    _write_take(ds, "004", "val", val_audio)

    # Test take: unreadable (chmod 000) to prove validator never opens test sidecar or AIFF
    test_audio = _make_13ch_signal(30_000, resid_db=-10.0, seed=3)
    test_aiff, test_json = _write_take(ds, "007", "test", test_audio)
    os.chmod(test_aiff, 0o000)
    os.chmod(test_json, 0o000)

    _write_splits(ds, {"train": ["001"], "val": ["004"], "test": ["007"]})

    try:
        report = v7.validate_dataset(
            ds, out_dir=out_dir, chunk_frames=4096, write_sha256sums=True
        )
    finally:
        os.chmod(test_aiff, 0o644)
        os.chmod(test_json, 0o644)

    assert report["schema_version"] == v7.SCHEMA_VERSION
    assert report["aggregate_status"] == "PASS"
    assert report["manifest"]["selected_train_ids"] == ["001"]
    assert report["manifest"]["selected_val_ids"] == ["004"]
    assert report["manifest"]["excluded_test_ids"] == ["007"]
    assert report["manifest"]["excluded_test_count"] == 1

    takes = {t["id"]: t for t in report["takes"]}
    assert takes["001"]["status"] == "PASS"
    assert takes["001"]["supports_train_crop_240k"] is True
    assert takes["001"]["authoritative_resid_db"] < -70.0
    assert takes["001"]["supplemental_resid_db"] > -30.0
    assert takes["004"]["status"] == "PASS"
    assert (out_dir / "report.json").is_file()
    sha_text = (out_dir / "SHA256SUMS").read_text()
    assert "007" not in sha_text
    assert "001" in sha_text


def test_val_0_to_05s_noise_fails_authoritative_window(tmp_opencode_dir: Path):
    ds = tmp_opencode_dir / "dataset"
    ds.mkdir()
    out_dir = tmp_opencode_dir / "out_val_fail"

    _write_take(ds, "001", "train", _make_13ch_signal(40_000, resid_db=-80.0, seed=1))
    # Val has clean [24000:] but noisy [0:24000] -> authoritative [0:] MUST FAIL
    val_audio = _make_13ch_signal(
        40_000, resid_db=-80.0, bad_prefix_frames=24_000, bad_prefix_resid_db=-15.0, seed=2
    )
    _write_take(ds, "004", "val", val_audio)
    _write_splits(ds, {"train": ["001"], "val": ["004"]})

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

    _write_take(ds, "001", "train", _make_13ch_signal(30_000, resid_db=-60.0, seed=1))
    _write_take(ds, "004", "val", _make_13ch_signal(30_000, resid_db=-80.0, seed=2))
    _write_splits(ds, {"train": ["001"], "val": ["004"]})

    report = v7.validate_dataset(ds, out_dir=out_dir)
    takes = {t["id"]: t for t in report["takes"]}
    assert takes["001"]["status"] == "NEAR_THRESHOLD_RECHECK"
    assert report["aggregate_status"] == "NEAR_THRESHOLD_RECHECK"


def test_streaming_matches_independent_float64_calculation(tmp_opencode_dir: Path):
    ds = tmp_opencode_dir / "dataset"
    ds.mkdir()
    out_dir = tmp_opencode_dir / "out_exact"

    # Non-multiple of chunk_frames (4096) to exercise tail chunking
    audio = _make_13ch_signal(31_337, resid_db=-68.5, seed=7)
    _write_take(ds, "001", "train", audio)
    _write_take(ds, "004", "val", _make_13ch_signal(10_000, resid_db=-75.0, seed=8))
    _write_splits(ds, {"train": ["001"], "val": ["004"]})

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
        {"train": ["001", "001"], "val": ["004"]},
        {"train": ["001"], "val": ["001"]},
        {"train": ["001"], "dev": ["004"]},
        {"train": ["830737"], "val": ["004"]},
        {"train": ["001"], "val": ["test_004"]},
        {"train": [], "val": ["004"]},
    ],
)
def test_manifest_validation_rejects_bad_splits_before_open(
    tmp_opencode_dir: Path, bad_splits: dict
):
    ds = tmp_opencode_dir / "dataset"
    ds.mkdir()
    out_dir = tmp_opencode_dir / "out_bad_manifest"
    _write_splits(ds, bad_splits)

    with pytest.raises(ValueError):
        v7.validate_dataset(ds, out_dir=out_dir)


def test_symlinks_intermediate_and_root_escape_refused(tmp_opencode_dir: Path):
    ds = tmp_opencode_dir / "dataset"
    ds.mkdir()
    outside = tmp_opencode_dir / "outside"
    outside.mkdir()

    real_aiff, _ = _write_take(outside, "001", "train", _make_13ch_signal(30_000, seed=1))
    # Symlinked AIFF inside dataset
    (ds / "03_harmonicSwarm_curve_001.aiff").symlink_to(real_aiff)
    (ds / "03_harmonicSwarm_curve_001.json").write_text(
        json.dumps(
            {
                "sound": "03_harmonicSwarm",
                "curve": "curve_001",
                "base": "03_harmonicSwarm_curve_001",
                "split": "train",
                "sampleRate_Hz": SR,
                "n_channels": N_CH,
            }
        )
    )
    _write_take(ds, "004", "val", _make_13ch_signal(30_000, seed=2))
    _write_splits(ds, {"train": ["001"], "val": ["004"]})

    report = v7.validate_dataset(ds, out_dir=tmp_opencode_dir / "out_sym")
    takes = {t["id"]: t for t in report["takes"]}
    assert takes["001"]["status"] == "FAIL"
    assert report["aggregate_status"] == "FAIL"

    # Intermediate symlink component in dataset_root
    sym_root = tmp_opencode_dir / "sym_dataset"
    sym_root.symlink_to(ds)
    with pytest.raises(ValueError, match="symlink"):
        v7.validate_dataset(sym_root, out_dir=tmp_opencode_dir / "out_sym_root")

    # Root escape via ../
    with pytest.raises(ValueError):
        v7.safe_open_relative(ds, "../outside/03_harmonicSwarm_curve_001.aiff")


def test_source_mutation_during_read_fails_closed(tmp_opencode_dir: Path):
    ds = tmp_opencode_dir / "dataset"
    ds.mkdir()
    _write_take(ds, "001", "train", _make_13ch_signal(30_000, seed=1))
    _write_take(ds, "004", "val", _make_13ch_signal(30_000, seed=2))
    _write_splits(ds, {"train": ["001"], "val": ["004"]})

    real_fstat = os.fstat
    calls = {"n": 0}

    def mutating_fstat(fd: int):
        st = real_fstat(fd)
        calls["n"] += 1
        if calls["n"] == 3:
            # Simulate mtime/size mutation on post-read fstat check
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

    # 1. Non-finite NaN
    nan_audio = _make_13ch_signal(30_000, seed=1)
    nan_audio[25_000, 2] = np.nan
    _write_take(ds, "001", "train", nan_audio)

    # 2. Wrong subtype (PCM_16 instead of FLOAT)
    _write_take(ds, "002", "train", _make_13ch_signal(30_000, seed=2), subtype="PCM_16")

    # 3. Wrong sample rate (44100)
    _write_take(ds, "003", "train", _make_13ch_signal(30_000, seed=3), sr=44_100)

    # 4. Wrong channel count (12)
    _write_take(ds, "005", "train", _make_13ch_signal(30_000, seed=4)[:, :12])

    # 5. Empty authoritative window (<= 24000 frames for train) -> UNAVAILABLE
    _write_take(ds, "006", "train", _make_13ch_signal(24_000, seed=5))

    # 6. Mismatched sidecar metadata
    _write_take(
        ds,
        "008",
        "train",
        _make_13ch_signal(30_000, seed=6),
        sidecar_overrides={"sound": "02_forestPad"},
    )

    _write_take(ds, "004", "val", _make_13ch_signal(30_000, seed=7))
    _write_splits(
        ds,
        {"train": ["001", "002", "003", "005", "006", "008"], "val": ["004"]},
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

    # Alignment check: non-64-aligned skip/delay must fail closed
    with pytest.raises(ValueError, match="64"):
        v7.validate_dataset(
            ds,
            out_dir=tmp_opencode_dir / "out_bad_align",
            train_skip_frames=24_001,
        )


def test_no_clobber_and_partial_write_failure(tmp_opencode_dir: Path):
    ds = tmp_opencode_dir / "dataset"
    ds.mkdir()
    _write_take(ds, "001", "train", _make_13ch_signal(30_000, seed=1))
    _write_take(ds, "004", "val", _make_13ch_signal(30_000, seed=2))
    _write_splits(ds, {"train": ["001"], "val": ["004"]})

    existing_out = tmp_opencode_dir / "existing_out"
    existing_out.mkdir()
    sentinel = existing_out / "report.json"
    sentinel.write_text("do not overwrite")

    with pytest.raises(FileExistsError):
        v7.validate_dataset(ds, out_dir=existing_out)
    assert sentinel.read_text() == "do not overwrite"

    # Simulate partial write failure inside write_exclusive_text
    partial_out = tmp_opencode_dir / "partial_out"
    with mock.patch("validate_v7_dataset.os.write", side_effect=OSError("disk full")):
        with pytest.raises(OSError, match="disk full"):
            v7.validate_dataset(ds, out_dir=partial_out)
    assert not (partial_out / "report.json").exists()
