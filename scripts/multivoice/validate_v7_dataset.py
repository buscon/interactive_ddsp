#!/usr/bin/env python3
"""Standalone CPU validator for 13-channel harmonicSwarm v7 AIFF datasets.

Uses Python standard library, NumPy, and soundfile only (no Torch or polyddsp).
Implements manifest-first allowlisting, directory-descriptor nofollow opening,
fstat race checks, bounded-chunk float64 residual accumulation, and no-clobber
exclusive outputs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

SCHEMA_VERSION = "harmonicswarm_v7_validation_1.0"
HELDOUT_TEST_ID = "830737"
EXPECTED_SOUND = "03_harmonicSwarm"
EXPECTED_TRAIN_IDS = frozenset({
    "001", "002", "003", "005", "006", "008", "009",
    "010", "012", "013", "015", "016", "018", "019",
})
EXPECTED_VAL_IDS = frozenset({"004", "011", "017"})
FORBIDDEN_TEST_IDS = frozenset({"007", "014", "020"})
EXPECTED_SR = 48_000
EXPECTED_CHANNELS = 13
EXPECTED_FORMAT = "AIFF"
EXPECTED_SUBTYPE = "FLOAT"
SC_BLOCK = 64
TRAIN_SKIP_FRAMES = 24_000
VAL_SKIP_FRAMES = 0
DELAY_CONTINUOUS = 1_920
DELAY_TOUCH = 1_920
TRAIN_CROP_FRAMES = 240_000
MAX_STEM_RESIDUAL_DB = -60.0
NEAR_THRESHOLD_LOW_DB = -61.0
NEAR_THRESHOLD_HIGH_DB = -59.0
RESIDUAL_EPS = 1e-20

CH_PRE_L, CH_PRE_R = 2, 3
CH_CONT_L, CH_CONT_R = 4, 5
CH_TOUCH_L, CH_TOUCH_R = 6, 7

ALLOWED_SPLITS = ("train", "val", "test")
DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
FILE_FLAGS = os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC


def check_dependencies() -> None:
    """Fail closed if libsndfile AIFF/FLOAT support is unavailable."""
    if not sf.check_format(EXPECTED_FORMAT, EXPECTED_SUBTYPE):
        raise RuntimeError(
            f"soundfile/libsndfile lacks {EXPECTED_FORMAT}/{EXPECTED_SUBTYPE} support"
        )


def assert_no_heldout(value: str | Path) -> None:
    """Refuse held-out 830737 or case-insensitive 'test' path components."""
    parts = Path(str(value)).parts
    for part in parts:
        if HELDOUT_TEST_ID in part:
            raise ValueError(f"held-out id {HELDOUT_TEST_ID} refused: {value}")
        if part.lower() == "test":
            raise ValueError(f"test path component refused: {value}")


def _stat_key(st: os.stat_result) -> tuple[int, int, int, int]:
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)


def open_dir_nofollow(dir_path: Path) -> int:
    """Open a directory without following symlinks in any path component."""
    raw = os.fspath(dir_path)
    if not raw:
        raise ValueError("empty directory path")
    if os.path.isabs(raw):
        cur_fd = os.open("/", DIR_FLAGS)
        parts = [p for p in Path(raw).parts if p not in ("/", "")]
    else:
        cur_fd = os.open(".", DIR_FLAGS)
        parts = [p for p in Path(raw).parts if p not in ("", ".")]
    try:
        for part in parts:
            if part == "..":
                raise ValueError(f"parent traversal '..' refused in {dir_path}")
            try:
                next_fd = os.open(part, DIR_FLAGS, dir_fd=cur_fd)
            except OSError as exc:
                raise ValueError(
                    f"refused non-directory or symlink component {part!r} in {dir_path}: {exc}"
                ) from exc
            os.close(cur_fd)
            cur_fd = next_fd
        return cur_fd
    except Exception:
        os.close(cur_fd)
        raise


def safe_open_relative(root_path: Path, rel_path: str) -> tuple[int, os.stat_result]:
    """Open a regular file inside root_path without symlinks or root escape."""
    assert_no_heldout(rel_path)
    rel = Path(rel_path)
    if rel.is_absolute() or not rel.parts:
        raise ValueError(f"relative path required inside dataset root: {rel_path}")
    for part in rel.parts:
        if part in ("", ".", ".."):
            raise ValueError(f"unsafe relative component {part!r} in {rel_path}")

    cur_fd = open_dir_nofollow(root_path)
    try:
        for dpart in rel.parts[:-1]:
            try:
                next_fd = os.open(dpart, DIR_FLAGS, dir_fd=cur_fd)
            except OSError as exc:
                raise ValueError(
                    f"symlink or invalid directory {dpart!r} in {rel_path}: {exc}"
                ) from exc
            os.close(cur_fd)
            cur_fd = next_fd

        leaf = rel.parts[-1]
        try:
            fd = os.open(leaf, FILE_FLAGS, dir_fd=cur_fd)
        except OSError as exc:
            raise ValueError(
                f"cannot safely open {rel_path} (missing or symlink): {exc}"
            ) from exc

        try:
            st_fd = os.fstat(fd)
            if not stat.S_ISREG(st_fd.st_mode):
                raise ValueError(f"not a regular file: {rel_path}")
            st_dir = os.stat(leaf, dir_fd=cur_fd, follow_symlinks=False)
            if (st_fd.st_dev, st_fd.st_ino) != (st_dir.st_dev, st_dir.st_ino):
                raise ValueError(f"path substitution race detected on {rel_path}")
            return fd, st_fd
        except Exception:
            os.close(fd)
            raise
    finally:
        os.close(cur_fd)


def read_safe_bytes(root_path: Path, rel_path: str) -> tuple[bytes, str]:
    """Read a small JSON/manifest file via validated fd with fstat race check."""
    fd, st_before = safe_open_relative(root_path, rel_path)
    try:
        with os.fdopen(fd, "rb", closefd=False) as fobj:
            data = fobj.read()
        st_after = os.fstat(fd)
        if _stat_key(st_before) != _stat_key(st_after):
            raise ValueError(f"source mutation detected while reading {rel_path}")
        digest = hashlib.sha256(data).hexdigest()
        return data, digest
    finally:
        os.close(fd)


def _normalize_curve_id(raw_id: Any, sound: str) -> str:
    if not isinstance(raw_id, str) or not raw_id.strip():
        raise ValueError(f"invalid curve id in manifest: {raw_id!r}")
    cid = raw_id.strip()
    if HELDOUT_TEST_ID in cid or "test" in cid.lower():
        raise ValueError(f"forbidden curve id {cid!r} in manifest")
    prefix = f"{sound}_curve_"
    if cid.startswith(prefix):
        cid = cid[len(prefix) :]
    elif cid.startswith("curve_"):
        cid = cid[len("curve_") :]
    if not cid or "/" in cid or "\\" in cid or ".." in cid:
        raise ValueError(f"unsafe normalized curve id {cid!r}")
    return cid


def parse_manifest(
    root_path: Path, sound: str = EXPECTED_SOUND
) -> dict[str, Any]:
    """Parse splits.json first and construct disjoint train/val allowlists."""
    raw_bytes, manifest_sha256 = read_safe_bytes(root_path, "splits.json")
    try:
        parsed = json.loads(raw_bytes.decode("utf-8"))
    except Exception as exc:
        raise ValueError(f"malformed splits.json: {exc}") from exc

    if not isinstance(parsed, dict):
        raise ValueError("splits.json must be a JSON object")

    unknown_keys = set(parsed.keys()) - set(ALLOWED_SPLITS)
    if unknown_keys:
        raise ValueError(f"unexpected split keys in splits.json: {sorted(unknown_keys)}")

    seen_all: set[str] = set()
    normalized: dict[str, list[str]] = {"train": [], "val": [], "test": []}

    for split_name in ALLOWED_SPLITS:
        if split_name not in parsed:
            continue
        entries = parsed[split_name]
        if not isinstance(entries, list):
            raise ValueError(f"splits.json[{split_name!r}] must be a list")
        for item in entries:
            cid = _normalize_curve_id(item, sound)
            if cid in seen_all:
                raise ValueError(f"duplicate curve id {cid!r} in splits.json")
            seen_all.add(cid)
            normalized[split_name].append(cid)

    if not normalized["train"] or not normalized["val"]:
        raise ValueError("splits.json must contain non-empty 'train' and 'val' splits")

    for split_name in ("train", "val"):
        forbidden = sorted(set(normalized[split_name]) & FORBIDDEN_TEST_IDS)
        if forbidden:
            raise ValueError(
                f"forbidden test id(s) {forbidden} in {split_name!r} split"
            )

    train_set = set(normalized["train"])
    val_set = set(normalized["val"])
    test_set = set(normalized["test"])

    unknown_train = sorted(train_set - EXPECTED_TRAIN_IDS)
    missing_train = sorted(EXPECTED_TRAIN_IDS - train_set)
    unknown_val = sorted(val_set - EXPECTED_VAL_IDS)
    missing_val = sorted(EXPECTED_VAL_IDS - val_set)
    unknown_test = sorted(test_set - FORBIDDEN_TEST_IDS)

    if unknown_train or missing_train or unknown_val or missing_val or unknown_test:
        raise ValueError(
            "splits.json membership mismatch: "
            f"unknown_train={unknown_train}, missing_train={missing_train}, "
            f"unknown_val={unknown_val}, missing_val={missing_val}, "
            f"unknown_test={unknown_test}"
        )

    return {
        "path": "splits.json",
        "sha256": manifest_sha256,
        "selected_train_ids": normalized["train"],
        "selected_val_ids": normalized["val"],
        "excluded_test_ids": normalized["test"],
        "excluded_test_count": len(normalized["test"]),
    }


class _WindowAccumulator:
    """Streaming float64 accumulator matching data_v7.py stereo residual."""

    def __init__(self, skip_frames: int) -> None:
        self.skip_frames = skip_frames
        self.sum_pre_sq = 0.0
        self.sum_resid_sq = 0.0
        self.n_frames = 0

    def update(self, chunk: np.ndarray, chunk_start: int) -> None:
        chunk_end = chunk_start + int(chunk.shape[0])
        if chunk_end <= self.skip_frames:
            return
        local_start = max(0, self.skip_frames - chunk_start)
        seg = chunk[local_start:]
        if seg.shape[0] == 0:
            return
        pre = seg[:, [CH_PRE_L, CH_PRE_R]].astype(np.float64)
        cont = seg[:, [CH_CONT_L, CH_CONT_R]].astype(np.float64)
        touch = seg[:, [CH_TOUCH_L, CH_TOUCH_R]].astype(np.float64)
        resid = pre - cont - touch
        self.sum_pre_sq += float(np.sum(pre * pre))
        self.sum_resid_sq += float(np.sum(resid * resid))
        self.n_frames += int(seg.shape[0])

    def finalize_db(self) -> float | None:
        if self.n_frames <= 0:
            return None
        n_elem = float(2 * self.n_frames)
        power = (self.sum_pre_sq / n_elem) + RESIDUAL_EPS
        resid_mean_sq = self.sum_resid_sq / n_elem
        return float(10.0 * np.log10(resid_mean_sq / power + RESIDUAL_EPS))


def _validate_sidecar(
    root_path: Path,
    json_rel: str,
    curve_id: str,
    base: str,
    split: str,
    sound: str,
) -> tuple[dict[str, Any] | None, str | None, list[str]]:
    errors: list[str] = []
    try:
        raw_bytes, digest = read_safe_bytes(root_path, json_rel)
        meta = json.loads(raw_bytes.decode("utf-8"))
    except Exception as exc:
        return None, None, [f"sidecar open/parse error: {exc}"]

    if not isinstance(meta, dict):
        return None, digest, ["sidecar JSON must be an object"]

    expected = {
        "curve": f"curve_{curve_id}",
        "base": base,
        "split": split,
        "sound": sound,
    }
    for key, exp_val in expected.items():
        if meta.get(key) != exp_val:
            errors.append(
                f"sidecar {key}={meta.get(key)!r} != expected {exp_val!r}"
            )
    if meta.get("sampleRate_Hz") != EXPECTED_SR:
        errors.append(
            f"sidecar sampleRate_Hz={meta.get('sampleRate_Hz')!r} != {EXPECTED_SR}"
        )
    if meta.get("n_channels") != EXPECTED_CHANNELS:
        errors.append(
            f"sidecar n_channels={meta.get('n_channels')!r} != {EXPECTED_CHANNELS}"
        )
    return meta, digest, errors


def _validate_take(
    root_path: Path,
    *,
    curve_id: str,
    split: str,
    sound: str,
    train_skip_frames: int,
    val_skip_frames: int,
    delay_continuous: int,
    delay_touch: int,
    chunk_frames: int,
    compute_sha256: bool,
) -> tuple[dict[str, Any], dict[str, str]]:
    base = f"{sound}_curve_{curve_id}"
    json_rel = f"{base}.json"
    aiff_rel = f"{base}.aiff"
    auth_skip = train_skip_frames if split == "train" else val_skip_frames
    supp_skip = val_skip_frames if split == "train" else train_skip_frames
    max_delay = max(delay_continuous, delay_touch)

    alignment_ok = (
        auth_skip % SC_BLOCK == 0
        and supp_skip % SC_BLOCK == 0
        and delay_continuous % SC_BLOCK == 0
        and delay_touch % SC_BLOCK == 0
    )

    _, json_sha, errors = _validate_sidecar(
        root_path, json_rel, curve_id, base, split, sound
    )
    hashes: dict[str, str] = {}
    if compute_sha256 and json_sha is not None:
        hashes[json_rel] = json_sha

    record: dict[str, Any] = {
        "id": curve_id,
        "base": base,
        "split": split,
        "aiff_relpath": aiff_rel,
        "json_relpath": json_rel,
        "frames": 0,
        "sample_rate": None,
        "channels": None,
        "format": None,
        "subtype": None,
        "all_finite": None,
        "authoritative_skip_frames": auth_skip,
        "authoritative_post_skip_frames": 0,
        "authoritative_post_delay_frames": 0,
        "authoritative_resid_db": None,
        "supplemental_skip_frames": supp_skip,
        "supplemental_post_skip_frames": 0,
        "supplemental_resid_db": None,
        "supports_train_crop_240k": False if split == "train" else None,
        "alignment_64_ok": alignment_ok,
        "status": "FAIL",
        "errors": errors,
    }

    try:
        fd, st_before = safe_open_relative(root_path, aiff_rel)
    except Exception as exc:
        errors.append(f"audio open error: {exc}")
        return record, hashes

    try:
        with os.fdopen(fd, "rb", closefd=False) as fobj:
            with sf.SoundFile(fobj, mode="r") as sfile:
                record["frames"] = int(sfile.frames)
                record["sample_rate"] = int(sfile.samplerate)
                record["channels"] = int(sfile.channels)
                record["format"] = str(sfile.format)
                record["subtype"] = str(sfile.subtype)

                if sfile.format != EXPECTED_FORMAT:
                    errors.append(f"format {sfile.format!r} != {EXPECTED_FORMAT!r}")
                if sfile.subtype != EXPECTED_SUBTYPE:
                    errors.append(f"subtype {sfile.subtype!r} != {EXPECTED_SUBTYPE!r}")
                if sfile.samplerate != EXPECTED_SR:
                    errors.append(f"sample_rate {sfile.samplerate} != {EXPECTED_SR}")
                if sfile.channels != EXPECTED_CHANNELS:
                    errors.append(f"channels {sfile.channels} != {EXPECTED_CHANNELS}")

                if errors:
                    st_after = os.fstat(fd)
                    if _stat_key(st_before) != _stat_key(st_after):
                        errors.append("source mutation detected during header inspection")
                    return record, hashes

                auth_acc = _WindowAccumulator(auth_skip)
                supp_acc = _WindowAccumulator(supp_skip)
                all_finite = True
                pos = 0

                while True:
                    chunk = sfile.read(chunk_frames, dtype="float32", always_2d=True)
                    if chunk.shape[0] == 0:
                        break
                    if not np.all(np.isfinite(chunk)):
                        all_finite = False
                    auth_acc.update(chunk, pos)
                    supp_acc.update(chunk, pos)
                    pos += int(chunk.shape[0])

                record["all_finite"] = all_finite
                if not all_finite:
                    errors.append("non-finite samples detected")

                if compute_sha256:
                    os.lseek(fd, 0, os.SEEK_SET)
                    h = hashlib.sha256()
                    while True:
                        buf = os.read(fd, 1024 * 1024)
                        if not buf:
                            break
                        h.update(buf)
                    hashes[aiff_rel] = h.hexdigest()

        st_after = os.fstat(fd)
        if _stat_key(st_before) != _stat_key(st_after):
            errors.append("source mutation detected during audio streaming")
            record["status"] = "FAIL"
            return record, hashes
    except Exception as exc:
        errors.append(f"audio read error: {exc}")
        return record, hashes
    finally:
        os.close(fd)

    post_skip = max(0, record["frames"] - auth_skip)
    supp_post_skip = max(0, record["frames"] - supp_skip)
    post_delay = max(0, post_skip - max_delay)
    record["authoritative_post_skip_frames"] = post_skip
    record["supplemental_post_skip_frames"] = supp_post_skip
    record["authoritative_post_delay_frames"] = post_delay
    if split == "train":
        record["supports_train_crop_240k"] = post_delay >= TRAIN_CROP_FRAMES

    auth_db = auth_acc.finalize_db()
    supp_db = supp_acc.finalize_db()
    record["authoritative_resid_db"] = auth_db
    record["supplemental_resid_db"] = supp_db

    if errors:
        record["status"] = "FAIL"
    elif auth_db is None or post_skip == 0:
        errors.append("authoritative window has 0 samples")
        record["status"] = "UNAVAILABLE"
    elif post_skip <= max_delay:
        errors.append(
            f"post_skip_frames ({post_skip}) <= max_delay ({max_delay})"
        )
        record["status"] = "FAIL"
    elif auth_db > NEAR_THRESHOLD_HIGH_DB:
        errors.append(
            f"authoritative residual {auth_db:.3f} dB exceeds {MAX_STEM_RESIDUAL_DB} dB"
        )
        record["status"] = "FAIL"
    elif auth_db >= NEAR_THRESHOLD_LOW_DB:
        record["status"] = "NEAR_THRESHOLD_RECHECK"
    else:
        record["status"] = "PASS"

    return record, hashes


def _ensure_disjoint_out_dir(dataset_root: Path, out_dir: Path) -> None:
    ds_res = dataset_root.resolve()
    out_res = out_dir.resolve()
    if out_res == ds_res or ds_res in out_res.parents or out_res in ds_res.parents:
        raise ValueError(
            f"out_dir ({out_res}) must be outside and disjoint from dataset_root ({ds_res})"
        )


def write_exclusive_text(path: Path, text: str) -> None:
    """Create a new file with O_CREAT|O_EXCL; clean up only on partial write."""
    fd = os.open(
        os.fspath(path),
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC,
        0o644,
    )
    created = True
    try:
        data = text.encode("utf-8")
        view = memoryview(data)
        total = 0
        while total < len(data):
            written = os.write(fd, view[total:])
            if written <= 0:
                raise OSError("short write while writing output file")
            total += written
        created = False
    finally:
        os.close(fd)
        if created:
            try:
                os.unlink(os.fspath(path))
            except OSError:
                pass


def validate_dataset(
    dataset_root: str | Path,
    *,
    out_dir: str | Path,
    sound: str = EXPECTED_SOUND,
    train_skip_frames: int = TRAIN_SKIP_FRAMES,
    val_skip_frames: int = VAL_SKIP_FRAMES,
    delay_continuous: int = DELAY_CONTINUOUS,
    delay_touch: int = DELAY_TOUCH,
    chunk_frames: int = 65_536,
    write_sha256sums: bool = False,
) -> dict[str, Any]:
    """Validate selected train/val takes of a 13-ch harmonicSwarm v7 dataset."""
    check_dependencies()

    root_path = Path(dataset_root)
    out_path = Path(out_dir)
    assert_no_heldout(root_path)
    assert_no_heldout(out_path)

    # Validate alignment & parameters fail-closed before opening files
    for label, val in (
        ("train_skip_frames", train_skip_frames),
        ("val_skip_frames", val_skip_frames),
        ("delay_continuous", delay_continuous),
        ("delay_touch", delay_touch),
    ):
        if val < 0 or val % SC_BLOCK != 0:
            raise ValueError(f"{label}={val} must be non-negative and 64-frame aligned")
    if chunk_frames <= 0:
        raise ValueError("chunk_frames must be positive")

    # Ensure root_path has no symlink components before anything else
    root_fd = open_dir_nofollow(root_path)
    os.close(root_fd)

    _ensure_disjoint_out_dir(root_path, out_path)
    if out_path.exists():
        raise FileExistsError(f"output directory already exists (no-clobber): {out_path}")

    manifest = parse_manifest(root_path, sound=sound)

    # Create fresh non-overwriting output directory
    out_path.parent.mkdir(parents=True, exist_ok=True)
    os.mkdir(os.fspath(out_path), 0o755)

    takes: list[dict[str, Any]] = []
    sha_entries: dict[str, str] = {}
    if write_sha256sums:
        sha_entries[manifest["path"]] = manifest["sha256"]

    for split_name, id_list in (
        ("train", manifest["selected_train_ids"]),
        ("val", manifest["selected_val_ids"]),
    ):
        for cid in id_list:
            rec, take_hashes = _validate_take(
                root_path,
                curve_id=cid,
                split=split_name,
                sound=sound,
                train_skip_frames=train_skip_frames,
                val_skip_frames=val_skip_frames,
                delay_continuous=delay_continuous,
                delay_touch=delay_touch,
                chunk_frames=chunk_frames,
                compute_sha256=write_sha256sums,
            )
            takes.append(rec)
            sha_entries.update(take_hashes)

    statuses = [t["status"] for t in takes]
    if not statuses or "FAIL" in statuses:
        agg = "FAIL"
    elif "NEAR_THRESHOLD_RECHECK" in statuses:
        agg = "NEAR_THRESHOLD_RECHECK"
    elif "UNAVAILABLE" in statuses:
        agg = "UNAVAILABLE"
    else:
        agg = "PASS"

    script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    report = {
        "schema_version": SCHEMA_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "validator": {
            "script": str(Path(__file__).name),
            "sha256": script_sha,
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "soundfile": sf.__version__,
            "libsndfile": sf.__libsndfile_version__,
        },
        "source": {
            "dataset_root": str(root_path),
            "sound": sound,
            "expected_sr": EXPECTED_SR,
            "expected_channels": EXPECTED_CHANNELS,
            "expected_format": EXPECTED_FORMAT,
            "expected_subtype": EXPECTED_SUBTYPE,
            "sc_block": SC_BLOCK,
            "delays": {
                "continuous": delay_continuous,
                "touch": delay_touch,
            },
            "max_stem_residual_db": MAX_STEM_RESIDUAL_DB,
            "near_threshold_band_db": [NEAR_THRESHOLD_LOW_DB, NEAR_THRESHOLD_HIGH_DB],
            "train_crop_frames": TRAIN_CROP_FRAMES,
        },
        "manifest": manifest,
        "takes": takes,
        "methods": {
            "residual_formula": "10*log10((mean((pre - cont - touch)^2) / (mean(pre^2) + 1e-20)) + 1e-20)",
            "streaming_dtype": "float32 chunks accumulated in float64",
            "chunk_frames": chunk_frames,
        },
        "uncertainties": [
            "Float64 streaming accumulation is not claimed bitwise equivalent to loader float32.",
            "Values in [-61.0, -59.0] dB are classified NEAR_THRESHOLD_RECHECK and require separate float32 recheck.",
        ],
        "aggregate_status": agg,
    }

    report_text = json.dumps(report, indent=2) + "\n"
    report_path = out_path / "report.json"
    write_exclusive_text(report_path, report_text)

    if write_sha256sums:
        sha_entries["report.json"] = hashlib.sha256(report_text.encode("utf-8")).hexdigest()
        lines = [f"{digest}  {rel}" for rel, digest in sorted(sha_entries.items())]
        write_exclusive_text(out_path / "SHA256SUMS", "\n".join(lines) + "\n")

    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Validate 13-channel harmonicSwarm v7 dataset safely on CPU."
    )
    parser.add_argument("dataset_root", help="Path to dataset root containing splits.json")
    parser.add_argument("--out-dir", required=True, help="Fresh output session directory")
    parser.add_argument("--sound", default=EXPECTED_SOUND)
    parser.add_argument("--chunk-frames", type=int, default=65_536)
    parser.add_argument("--write-sha256sums", action="store_true")
    args = parser.parse_args()

    report = validate_dataset(
        args.dataset_root,
        out_dir=args.out_dir,
        sound=args.sound,
        chunk_frames=args.chunk_frames,
        write_sha256sums=args.write_sha256sums,
    )
    print(f"aggregate_status={report['aggregate_status']} takes={len(report['takes'])}")
    return 0 if report["aggregate_status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
