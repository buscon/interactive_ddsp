#!/usr/bin/env python3
"""
Auditable curation script for "Sensing the Forest" (Freesound pack 42937 /
Zenodo record 18911328, Part 2/2) foliage-wind candidate recordings.

Safety & provenance guarantees:
- Strict HTTP 206 Partial Content enforcement for ZIP64 range reads; aborts
  immediately if the server returns HTTP 200 (never downloads the full 20 GB ZIP).
- Strict per-file and total compressed byte caps enforced before downloading.
- Verifies ZIP local header, uncompressed size, and CRC-32 on every extracted member.
- Computes SHA-256 of every original extracted WAV file.
- Filters strictly to recordings after 2025-02-28 (RØDE LavalierGO + RØDE AI-Micro).
- Audits both Zenodo record-level license metadata (cc-by-4.0 on 18911328 vs cc-zero
  on 18909809) and per-file Freesound/README license (Creative Commons 0).
- Splits strictly by original recording (and distinct calendar dates) into
  train/val/test BEFORE excerpt windowing; verifies zero recording/hash overlap.
- Labels all excerpts `UNVERIFIED_UNHEARD` (objective DSP metrics only; never claims
  human listening verification) and produces a targeted user audition list.

Usage:
    # Offline unit self-test (no network required)
    python3 scripts/forest/curate_forest.py --self-test

    # Curate capped candidate set via verified HTTP 206 range reads
    python3 scripts/forest/curate_forest.py \
        --out-dir /tmp/opencode/forest-ddsp-data \
        --n-recordings 6 \
        --max-total-mb 200

    # Independently verify an existing manifest against files on disk
    python3 scripts/forest/curate_forest.py \
        --verify-manifest /tmp/opencode/forest-ddsp-data/forest_manifest.json
"""
import argparse
import hashlib
import json
import math
import os
import re
import struct
import sys
import urllib.request
import wave
import zlib
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ZENODO_PART1_ID = 18909809
ZENODO_PART2_ID = 18911328
ZENODO_PART2_DOI = "10.5281/zenodo.18911328"
ZENODO_PART2_ZIP_NAME = "42937__sensingtheforest__natural-soundscape-dataset-part-2.zip"
ZENODO_PART2_ZIP_URL = (
    f"https://zenodo.org/api/records/{ZENODO_PART2_ID}/files/"
    f"{ZENODO_PART2_ZIP_NAME}/content"
)
ZENODO_PART2_API_URL = f"https://zenodo.org/api/records/{ZENODO_PART2_ID}"
FREESOUND_PACK_ID = 42937
FREESOUND_PACK_URL = f"https://freesound.org/people/sensingtheforest/packs/{FREESOUND_PACK_ID}/"
MIC_UPGRADE_CUTOFF = "2025-02-28"
USER_AGENT = "interactive-ddsp-forest-curation/1.0"

WAV_NAME_RE = re.compile(
    r"^(?P<fs_id>\d+)__sensingtheforest__(?P<date>\d{4}-\d{2}-\d{2})_(?P<hhmm>\d{4})\.wav$"
)


class HttpRangeError(RuntimeError):
    """Raised when HTTP 206 range protocol, size caps, or ZIP integrity checks fail."""


class HttpRangeZipReader:
    """Minimal ZIP64 reader over strict HTTP 206 byte-range requests."""

    def __init__(
        self,
        url: str,
        total_size: int,
        max_total_bytes: int = 200 * 1024 * 1024,
        max_file_bytes: int = 40 * 1024 * 1024,
        timeout: int = 45,
        opener=None,
    ):
        self.url = url
        self.total_size = int(total_size)
        self.max_total_bytes = int(max_total_bytes)
        self.max_file_bytes = int(max_file_bytes)
        self.timeout = int(timeout)
        self._opener = opener if opener is not None else urllib.request.urlopen
        self.bytes_downloaded = 0

    def fetch_range(self, start: int, end: int) -> bytes:
        if start < 0 or end < start or end >= self.total_size:
            raise HttpRangeError(
                f"Invalid byte range {start}-{end} for total_size={self.total_size}"
            )
        expected_len = end - start + 1
        if expected_len > self.max_file_bytes:
            raise HttpRangeError(
                f"Range request {expected_len} bytes exceeds max_file_bytes={self.max_file_bytes}"
            )
        if self.bytes_downloaded + expected_len > self.max_total_bytes:
            raise HttpRangeError(
                f"Range request would exceed max_total_bytes={self.max_total_bytes} "
                f"(already={self.bytes_downloaded}, requested={expected_len})"
            )

        req = urllib.request.Request(
            self.url,
            headers={
                "Range": f"bytes={start}-{end}",
                "User-Agent": USER_AGENT,
            },
        )
        resp = self._opener(req, timeout=self.timeout)
        try:
            status = getattr(resp, "status", None)
            if status is None and hasattr(resp, "getcode"):
                status = resp.getcode()
            if status != 206:
                raise HttpRangeError(
                    f"ABORT: server returned HTTP {status} instead of 206 Partial Content"
                )
            data = resp.read(expected_len + 1)
            if len(data) != expected_len:
                raise HttpRangeError(
                    f"Range length mismatch: expected {expected_len}, got {len(data)}"
                )
            self.bytes_downloaded += len(data)
            return data
        finally:
            resp.close()

    def read_central_directory(self) -> List[Dict[str, Any]]:
        tail_len = min(65536, self.total_size)
        tail_start = self.total_size - tail_len
        tail = self.fetch_range(tail_start, self.total_size - 1)

        eocd_pos = tail.rfind(b"PK\x05\x06")
        if eocd_pos < 0:
            raise HttpRangeError("ZIP End-of-Central-Directory signature not found")

        loc_pos = tail.rfind(b"PK\x06\x07", 0, eocd_pos)
        if loc_pos >= 0:
            _, _, z64_eocd_off, _ = struct.unpack("<4sIQI", tail[loc_pos : loc_pos + 20])
            z64_rec = self.fetch_range(z64_eocd_off, z64_eocd_off + 55)
            (
                sig,
                _rec_sz,
                _vmade,
                _vneed,
                _dno,
                _cd_dno,
                _n_disk,
                _n_total,
                cd_size,
                cd_offset,
            ) = struct.unpack("<4sQHHIIQQQQ", z64_rec)
            if sig != b"PK\x06\x06":
                raise HttpRangeError("Invalid ZIP64 EOCD signature")
        else:
            _, _, _, _, _, cd_size, cd_offset, _ = struct.unpack(
                "<4sHHHHIIH", tail[eocd_pos : eocd_pos + 22]
            )

        if cd_size > 4 * 1024 * 1024:
            raise HttpRangeError(f"Central Directory unexpectedly large: {cd_size} bytes")

        cd = self.fetch_range(cd_offset, cd_offset + cd_size - 1)
        entries: List[Dict[str, Any]] = []
        pos = 0
        while pos + 46 <= len(cd):
            if cd[pos : pos + 4] != b"PK\x01\x02":
                break
            (
                _sig,
                _vmade,
                _vneed,
                _flags,
                method,
                _mtime,
                _mdate,
                crc,
                csize,
                usize,
                fname_len,
                extra_len,
                cmt_len,
                _disk_start,
                _iattr,
                _eattr,
                lho,
            ) = struct.unpack("<4sHHHHHHIIIHHHHHII", cd[pos : pos + 46])
            fname = cd[pos + 46 : pos + 46 + fname_len].decode("utf-8", errors="replace")
            extra = cd[pos + 46 + fname_len : pos + 46 + fname_len + extra_len]
            ep = 0
            while ep + 4 <= len(extra):
                hid, hsz = struct.unpack("<HH", extra[ep : ep + 4])
                edata = extra[ep + 4 : ep + 4 + hsz]
                if hid == 0x0001:
                    eoff = 0
                    if usize == 0xFFFFFFFF and eoff + 8 <= len(edata):
                        usize = struct.unpack("<Q", edata[eoff : eoff + 8])[0]
                        eoff += 8
                    if csize == 0xFFFFFFFF and eoff + 8 <= len(edata):
                        csize = struct.unpack("<Q", edata[eoff : eoff + 8])[0]
                        eoff += 8
                    if lho == 0xFFFFFFFF and eoff + 8 <= len(edata):
                        lho = struct.unpack("<Q", edata[eoff : eoff + 8])[0]
                        eoff += 8
                ep += 4 + hsz
            entries.append(
                {
                    "name": fname,
                    "method": int(method),
                    "crc32": f"{crc:08x}",
                    "compressed_size": int(csize),
                    "uncompressed_size": int(usize),
                    "local_header_offset": int(lho),
                }
            )
            pos += 46 + fname_len + extra_len + cmt_len
        return entries

    def extract_member(self, entry: Dict[str, Any]) -> Tuple[bytes, Dict[str, Any]]:
        lho = int(entry["local_header_offset"])
        csize = int(entry["compressed_size"])
        usize = int(entry["uncompressed_size"])
        method = int(entry["method"])
        expected_crc = str(entry["crc32"]).lower()

        if csize > self.max_file_bytes:
            raise HttpRangeError(
                f"Member {entry['name']} compressed_size={csize} exceeds cap {self.max_file_bytes}"
            )

        lh = self.fetch_range(lho, lho + 29)
        sig, _vn, _fl, lh_method, _mt, _md, _lcrc, _lcs, _lus, fn_len, ex_len = struct.unpack(
            "<4sHHHHHIIIHH", lh
        )
        if sig != b"PK\x03\x04":
            raise HttpRangeError(f"Invalid local file header signature for {entry['name']}")
        if lh_method != method:
            raise HttpRangeError(
                f"Compression method mismatch for {entry['name']}: CD={method} LH={lh_method}"
            )

        data_start = lho + 30 + fn_len + ex_len
        data_end = data_start + csize - 1
        comp = self.fetch_range(data_start, data_end)

        if method == 0:
            raw = comp
        elif method == 8:
            raw = zlib.decompress(comp, -zlib.MAX_WBITS)
        else:
            raise HttpRangeError(f"Unsupported ZIP compression method {method} for {entry['name']}")

        if len(raw) != usize:
            raise HttpRangeError(
                f"Uncompressed size mismatch for {entry['name']}: got {len(raw)}, expected {usize}"
            )
        actual_crc = f"{zlib.crc32(raw) & 0xFFFFFFFF:08x}"
        if actual_crc != expected_crc:
            raise HttpRangeError(
                f"CRC-32 mismatch for {entry['name']}: got {actual_crc}, expected {expected_crc}"
            )

        range_info = {
            "local_header_offset": lho,
            "data_range_bytes": [data_start, data_end],
            "compressed_size": csize,
            "uncompressed_size": usize,
            "crc32_verified": actual_crc,
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
        return raw, range_info


def parse_readme_licenses(readme_text: str) -> Dict[str, Dict[str, str]]:
    """Parse per-sound URL and license entries from Pack 42937 README text."""
    records: Dict[str, Dict[str, str]] = {}
    cur_id: Optional[str] = None
    for line in readme_text.splitlines():
        m_file = re.match(r"^\s*\*\s+(\d+)__sensingtheforest__(\S+)", line)
        if m_file:
            cur_id = m_file.group(1)
            records[cur_id] = {"readme_filename": f"{cur_id}__sensingtheforest__{m_file.group(2)}"}
            continue
        if cur_id is not None:
            m_url = re.match(r"^\s*\*\s+url:\s+(\S+)", line)
            if m_url:
                records[cur_id]["freesound_url"] = m_url.group(1)
                continue
            m_lic = re.match(r"^\s*\*\s+license:\s+(.+)$", line)
            if m_lic:
                records[cur_id]["freesound_license"] = m_lic.group(1).strip()
                continue
    return records


def select_candidates(
    entries: List[Dict[str, Any]],
    readme_licenses: Dict[str, Dict[str, str]],
    n_recordings: int = 6,
    min_ratio: float = 0.56,
    max_ratio: float = 0.65,
    preferred_months: Tuple[str, ...] = ("2025-06", "2025-07", "2025-08"),
    preferred_hours: Tuple[str, ...] = ("12", "13", "19", "20", "21"),
) -> List[Dict[str, Any]]:
    """
    Deterministically select post-2025-02-28 CC0 candidate recordings likely to
    contain daytime/evening summer foliage wind/gusts (heuristic, UNVERIFIED_UNHEARD).

    Enforces:
    - date > 2025-02-28 (RØDE LavalierGO + RØDE AI-Micro hardware)
    - Verified per-file license == 'Creative Commons 0' in README
    - Distinct calendar dates across selected recordings (no same-day leakage)
    - Balanced spread across preferred summer months when available
    """
    pool: List[Dict[str, Any]] = []
    for e in entries:
        m = WAV_NAME_RE.match(e["name"])
        if not m:
            continue
        fs_id = m.group("fs_id")
        date_str = m.group("date")
        hhmm = m.group("hhmm")
        if date_str <= MIC_UPGRADE_CUTOFF:
            continue
        lic_info = readme_licenses.get(fs_id)
        if not lic_info or lic_info.get("freesound_license") != "Creative Commons 0":
            continue
        usize = int(e["uncompressed_size"])
        csize = int(e["compressed_size"])
        if usize <= 0:
            continue
        ratio = csize / float(usize)
        if not (min_ratio <= ratio <= max_ratio):
            continue
        if date_str[:7] not in preferred_months:
            continue
        if hhmm[:2] not in preferred_hours:
            continue

        item = dict(e)
        item.update(
            {
                "freesound_id": fs_id,
                "freesound_url": lic_info.get("freesound_url", f"https://freesound.org/s/{fs_id}/"),
                "freesound_license": lic_info["freesound_license"],
                "date": date_str,
                "hhmm": hhmm,
                "month": date_str[:7],
                "compression_ratio": round(ratio, 6),
            }
        )
        pool.append(item)

    if len(pool) < n_recordings:
        raise RuntimeError(
            f"Candidate pool too small ({len(pool)} < {n_recordings}); check filters."
        )

    # Sort deterministically by closeness to target ratio 0.605, then date, then freesound_id
    target_ratio = 0.5 * (min_ratio + max_ratio)
    by_month: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for item in pool:
        by_month[item["month"]].append(item)
    for month_items in by_month.values():
        month_items.sort(
            key=lambda x: (abs(x["compression_ratio"] - target_ratio), x["date"], x["freesound_id"])
        )

    # Round-robin across preferred months, enforcing distinct calendar dates
    selected: List[Dict[str, Any]] = []
    used_dates = set()
    used_ids = set()
    month_order = [m for m in preferred_months if m in by_month]
    while len(selected) < n_recordings:
        progressed = False
        for m in month_order:
            for item in by_month[m]:
                if item["date"] in used_dates or item["freesound_id"] in used_ids:
                    continue
                selected.append(item)
                used_dates.add(item["date"])
                used_ids.add(item["freesound_id"])
                progressed = True
                break
            if len(selected) >= n_recordings:
                break
        if not progressed:
            break

    if len(selected) < n_recordings:
        raise RuntimeError(
            f"Could not select {n_recordings} distinct-date candidates (got {len(selected)})."
        )
    # Sort chronologically so split assignment is completely deterministic
    selected.sort(key=lambda x: (x["date"], x["hhmm"], x["freesound_id"]))
    return selected


def assign_recording_splits(
    recordings: List[Dict[str, Any]],
    n_val: int = 1,
    n_test: int = 1,
) -> Dict[str, str]:
    """
    Assign splits strictly at the original-recording level BEFORE windowing.
    With 6 chronological recordings [0..5]:
      - test: index 5 (latest date, held-out future recording)
      - val : index 2 (middle date)
      - train: remaining indices
    """
    n = len(recordings)
    if n < (1 + n_val + n_test):
        raise ValueError(f"Need at least {1 + n_val + n_test} recordings for train/val/test, got {n}")
    if n_val != 1 or n_test != 1:
        # Generic deterministic tail assignment
        split_map: Dict[str, str] = {}
        for i, rec in enumerate(recordings):
            if i >= n - n_test:
                split_map[rec["freesound_id"]] = "test"
            elif i >= n - n_test - n_val:
                split_map[rec["freesound_id"]] = "val"
            else:
                split_map[rec["freesound_id"]] = "train"
        return split_map

    val_idx = n // 2 - 1 if n >= 4 else 1
    test_idx = n - 1
    split_map = {}
    for i, rec in enumerate(recordings):
        if i == test_idx:
            split_map[rec["freesound_id"]] = "test"
        elif i == val_idx:
            split_map[rec["freesound_id"]] = "val"
        else:
            split_map[rec["freesound_id"]] = "train"
    return split_map


def analyze_wav_excerpts(
    wav_path: str,
    window_s: float = 10.0,
    max_excerpts: int = 6,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """
    Compute objective DSP metrics on non-overlapping 10-second windows of a WAV file.
    Does NOT claim human listening; marks all excerpts `UNVERIFIED_UNHEARD`.
    """
    with wave.open(wav_path, "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sampwidth != 2:
        raise ValueError(f"Expected 16-bit PCM WAV, got sampwidth={sampwidth} in {wav_path}")

    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if n_channels > 1:
        samples = samples.reshape(-1, n_channels)
        mono = samples.mean(axis=1)
    else:
        mono = samples

    duration_s = n_frames / float(sr)
    win_samples = int(round(window_s * sr))
    n_windows = n_frames // win_samples
    sub_samples = max(1, int(round(0.5 * sr)))  # 0.5 s sub-frames for envelope swell std

    candidates: List[Dict[str, Any]] = []
    for w_idx in range(n_windows):
        s0 = w_idx * win_samples
        s1 = s0 + win_samples
        seg = mono[s0:s1]

        rms = float(np.sqrt(np.mean(seg * seg) + 1e-12))
        peak = float(np.max(np.abs(seg)))
        rms_db = 20.0 * math.log10(max(rms, 1e-9))
        peak_db = 20.0 * math.log10(max(peak, 1e-9))
        clipped = int(np.sum(np.abs(seg) >= 0.999))

        # 0.5-second RMS envelope modulation std (dB) -> objective gust/swell proxy
        n_sub = len(seg) // sub_samples
        sub_rms = np.sqrt(
            np.mean(seg[: n_sub * sub_samples].reshape(n_sub, sub_samples) ** 2, axis=1) + 1e-12
        )
        sub_db = 20.0 * np.log10(np.maximum(sub_rms, 1e-9))
        env_mod_std_db = float(np.std(sub_db))

        # Spectral energy ratio in 200-2500 Hz (broadband foliage rustle band)
        spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))) ** 2
        freqs = np.fft.rfftfreq(len(seg), d=1.0 / sr)
        total_pow = float(np.sum(spec) + 1e-12)
        foliage_band_pow = float(np.sum(spec[(freqs >= 200.0) & (freqs <= 2500.0)]))
        high_band_pow = float(np.sum(spec[freqs > 4000.0]))

        candidates.append(
            {
                "window_index": w_idx,
                "start_s": round(w_idx * window_s, 3),
                "end_s": round((w_idx + 1) * window_s, 3),
                "rms_dbfs": round(rms_db, 2),
                "peak_dbfs": round(peak_db, 2),
                "clipped_samples": clipped,
                "env_mod_std_db": round(env_mod_std_db, 3),
                "band_200_2500_ratio": round(foliage_band_pow / total_pow, 4),
                "band_gt_4000_ratio": round(high_band_pow / total_pow, 4),
                "audition_status": "UNVERIFIED_UNHEARD",
            }
        )

    # Filter out clipped or near-silent windows; rank by envelope swell std (objective)
    clean = [
        c
        for c in candidates
        if c["clipped_samples"] == 0 and c["peak_dbfs"] < -0.5 and c["rms_dbfs"] > -55.0
    ]
    ranked = sorted(
        clean if len(clean) >= max_excerpts else candidates,
        key=lambda c: (-c["env_mod_std_db"], -c["band_200_2500_ratio"], c["window_index"]),
    )
    chosen = sorted(ranked[:max_excerpts], key=lambda c: c["start_s"])

    audio_meta = {
        "sample_rate_hz": sr,
        "channels": n_channels,
        "sample_width_bytes": sampwidth,
        "num_frames": n_frames,
        "duration_s": round(duration_s, 3),
        "total_non_overlapping_windows": n_windows,
    }
    return audio_meta, chosen


def validate_manifest_invariants(manifest: Dict[str, Any], check_disk: bool = True) -> None:
    """Verify leak-free splits, non-overlapping excerpts, licenses, and disk SHA-256."""
    recs = manifest.get("recordings", [])
    if not recs:
        raise AssertionError("Manifest contains zero recordings")

    split_ids: Dict[str, set] = defaultdict(set)
    split_hashes: Dict[str, set] = defaultdict(set)
    split_dates: Dict[str, set] = defaultdict(set)

    for rec in recs:
        split = rec["split"]
        if split not in ("train", "val", "test"):
            raise AssertionError(f"Invalid split: {split}")
        if rec["date"] <= MIC_UPGRADE_CUTOFF:
            raise AssertionError(f"Recording {rec['freesound_id']} not after {MIC_UPGRADE_CUTOFF}")
        if rec["freesound_license"] != "Creative Commons 0":
            raise AssertionError(f"Non-CC0 per-file license: {rec['freesound_license']}")

        split_ids[split].add(rec["freesound_id"])
        split_hashes[split].add(rec["original_sha256"])
        split_dates[split].add(rec["date"])

        # Check non-overlapping excerpt boundaries and UNVERIFIED_UNHEARD tagging
        prev_end = -1.0
        for ex in rec["excerpts"]:
            if ex["start_s"] < prev_end:
                raise AssertionError(
                    f"Overlapping excerpt in {rec['freesound_id']}: {ex['start_s']} < {prev_end}"
                )
            if ex["end_s"] <= ex["start_s"]:
                raise AssertionError(f"Invalid excerpt duration in {rec['freesound_id']}")
            if ex.get("audition_status") != "UNVERIFIED_UNHEARD":
                raise AssertionError(
                    f"Expected UNVERIFIED_UNHEARD status, got {ex.get('audition_status')}"
                )
            prev_end = ex["end_s"]

        if check_disk:
            local_path = rec["local_path"]
            if not os.path.exists(local_path):
                raise AssertionError(f"Missing audio file on disk: {local_path}")
            actual_size = os.path.getsize(local_path)
            if actual_size != rec["uncompressed_size"]:
                raise AssertionError(
                    f"Size mismatch for {local_path}: {actual_size} != {rec['uncompressed_size']}"
                )
            h = hashlib.sha256()
            with open(local_path, "rb") as f:
                for chunk in iter(lambda: f.read(1024 * 1024), b""):
                    h.update(chunk)
            if h.hexdigest() != rec["original_sha256"]:
                raise AssertionError(
                    f"SHA-256 mismatch for {local_path}: {h.hexdigest()} != {rec['original_sha256']}"
                )

    for s1, s2 in (("train", "val"), ("train", "test"), ("val", "test")):
        if split_ids[s1] & split_ids[s2]:
            raise AssertionError(f"Recording ID overlap between {s1} and {s2}")
        if split_hashes[s1] & split_hashes[s2]:
            raise AssertionError(f"SHA-256 overlap between {s1} and {s2}")
        if split_dates[s1] & split_dates[s2]:
            raise AssertionError(f"Calendar date overlap between {s1} and {s2}")


def run_curation(
    out_dir: str,
    n_recordings: int = 6,
    max_total_mb: float = 200.0,
    max_file_mb: float = 40.0,
    window_s: float = 10.0,
    excerpts_per_recording: int = 6,
) -> str:
    os.makedirs(out_dir, exist_ok=True)
    raw_dir = os.path.join(out_dir, "raw")
    os.makedirs(raw_dir, exist_ok=True)

    # 1. Fetch Zenodo Part 2 record metadata (small JSON)
    req = urllib.request.Request(ZENODO_PART2_API_URL, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=20) as r:
        part2_meta = json.loads(r.read().decode("utf-8"))

    zip_file_meta = None
    for fmeta in part2_meta.get("files", []):
        if fmeta["key"] == ZENODO_PART2_ZIP_NAME:
            zip_file_meta = fmeta
            break
    if zip_file_meta is None:
        raise RuntimeError(f"ZIP {ZENODO_PART2_ZIP_NAME} not found in Zenodo record {ZENODO_PART2_ID}")

    total_zip_size = int(zip_file_meta["size"])
    reader = HttpRangeZipReader(
        url=ZENODO_PART2_ZIP_URL,
        total_size=total_zip_size,
        max_total_bytes=int(max_total_mb * 1024 * 1024),
        max_file_bytes=int(max_file_mb * 1024 * 1024),
    )

    # 2. Read ZIP64 Central Directory via HTTP 206 (~158 KB)
    entries = reader.read_central_directory()

    # 3. Extract internal _readme_and_license.txt (~9 KB) and parse licenses
    readme_entry = next((e for e in entries if e["name"] == "_readme_and_license.txt"), None)
    if readme_entry is None:
        raise RuntimeError("_readme_and_license.txt not found inside Part 2 ZIP")
    readme_bytes, readme_range_info = reader.extract_member(readme_entry)
    readme_path = os.path.join(out_dir, "part2_internal_readme.txt")
    with open(readme_path, "wb") as f:
        f.write(readme_bytes)
    readme_licenses = parse_readme_licenses(readme_bytes.decode("utf-8", errors="replace"))

    # 4. Select candidate recordings (post-2025-02-28, CC0, summer daytime/evening, distinct dates)
    selected = select_candidates(entries, readme_licenses, n_recordings=n_recordings)
    split_map = assign_recording_splits(selected, n_val=1, n_test=1)

    # 5. Extract each selected WAV via verified HTTP 206 range + CRC-32 + SHA-256
    manifest_recordings: List[Dict[str, Any]] = []
    audition_queue: List[Dict[str, Any]] = []

    for rec in selected:
        local_path = os.path.join(raw_dir, rec["name"])
        if os.path.exists(local_path) and os.path.getsize(local_path) == rec["uncompressed_size"]:
            with open(local_path, "rb") as f:
                raw_bytes = f.read()
            actual_crc = f"{zlib.crc32(raw_bytes) & 0xFFFFFFFF:08x}"
            if actual_crc != rec["crc32"]:
                raw_bytes, range_info = reader.extract_member(rec)
                with open(local_path, "wb") as f:
                    f.write(raw_bytes)
            else:
                range_info = {
                    "local_header_offset": rec["local_header_offset"],
                    "compressed_size": rec["compressed_size"],
                    "uncompressed_size": rec["uncompressed_size"],
                    "crc32_verified": actual_crc,
                    "sha256": hashlib.sha256(raw_bytes).hexdigest(),
                    "reused_cached_file": True,
                }
        else:
            raw_bytes, range_info = reader.extract_member(rec)
            with open(local_path, "wb") as f:
                f.write(raw_bytes)

        audio_meta, excerpts = analyze_wav_excerpts(
            local_path, window_s=window_s, max_excerpts=excerpts_per_recording
        )
        split = split_map[rec["freesound_id"]]

        rec_entry = {
            "freesound_id": rec["freesound_id"],
            "freesound_url": rec["freesound_url"],
            "freesound_license": rec["freesound_license"],
            "zenodo_record_id": ZENODO_PART2_ID,
            "zenodo_doi": ZENODO_PART2_DOI,
            "zenodo_record_license": part2_meta.get("metadata", {}).get("license", {}).get("id"),
            "zip_member_name": rec["name"],
            "date": rec["date"],
            "hhmm": rec["hhmm"],
            "hardware_era": "post_2025-02-28_rode_lavaliergo_aimicro",
            "split": split,
            "local_path": local_path,
            "compressed_size": rec["compressed_size"],
            "uncompressed_size": rec["uncompressed_size"],
            "compression_ratio": rec["compression_ratio"],
            "crc32": range_info["crc32_verified"],
            "original_sha256": range_info["sha256"],
            "range_extraction": range_info,
            "audio_metadata": audio_meta,
            "audition_status": "UNVERIFIED_UNHEARD",
            "excerpts": excerpts,
        }
        manifest_recordings.append(rec_entry)

        # Flag the highest-modulation excerpt of each recording for user audition
        if excerpts:
            top_ex = max(excerpts, key=lambda c: c["env_mod_std_db"])
            audition_queue.append(
                {
                    "freesound_id": rec["freesound_id"],
                    "split": split,
                    "date": rec["date"],
                    "hhmm": rec["hhmm"],
                    "local_path": local_path,
                    "start_s": top_ex["start_s"],
                    "end_s": top_ex["end_s"],
                    "rms_dbfs": top_ex["rms_dbfs"],
                    "env_mod_std_db": top_ex["env_mod_std_db"],
                    "band_200_2500_ratio": top_ex["band_200_2500_ratio"],
                    "audition_status": "UNVERIFIED_UNHEARD",
                }
            )

    manifest = {
        "schema_version": "forest_curation_v1",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "audition_disclaimer": (
            "No human or automated listening was performed. All recordings and excerpts "
            "are UNVERIFIED_UNHEARD candidates selected solely by date (>2025-02-28), "
            "summer season, time of day, DEFLATE entropy, and objective DSP envelope/band "
            "metrics. User audition is required before any training."
        ),
        "sources": {
            "freesound_pack_id": FREESOUND_PACK_ID,
            "freesound_pack_url": FREESOUND_PACK_URL,
            "zenodo_part1_id": ZENODO_PART1_ID,
            "zenodo_part1_license": "cc-zero",
            "zenodo_part2_id": ZENODO_PART2_ID,
            "zenodo_part2_doi": ZENODO_PART2_DOI,
            "zenodo_part2_url": f"https://zenodo.org/records/{ZENODO_PART2_ID}",
            "zenodo_part2_license": part2_meta.get("metadata", {}).get("license", {}).get("id"),
            "zenodo_part2_zip_name": ZENODO_PART2_ZIP_NAME,
            "zenodo_part2_zip_size_bytes": total_zip_size,
            "zenodo_part2_zip_checksum": zip_file_meta.get("checksum"),
            "part2_internal_readme_crc32": readme_range_info["crc32_verified"],
            "part2_internal_readme_sha256": readme_range_info["sha256"],
            "license_discrepancy_note": (
                "Zenodo Part 1 (18909809) metadata declares cc-zero, whereas Zenodo Part 2 "
                "(18911328) metadata declares cc-by-4.0 even though its README.txt and internal "
                "_readme_and_license.txt declare every sound Creative Commons 0 (CC0 1.0). "
                "Full attribution to Sensing the Forest (AHRC AH/X011585/2) is preserved."
            ),
        },
        "download_budget": {
            "max_total_mb": max_total_mb,
            "max_file_mb": max_file_mb,
            "http_range_bytes_downloaded": reader.bytes_downloaded,
            "http_range_mb_downloaded": round(reader.bytes_downloaded / (1024 * 1024), 2),
        },
        "split_summary": {
            s: [r["freesound_id"] for r in manifest_recordings if r["split"] == s]
            for s in ("train", "val", "test")
        },
        "user_audition_queue": audition_queue,
        "recordings": manifest_recordings,
    }

    validate_manifest_invariants(manifest, check_disk=True)

    manifest_path = os.path.join(out_dir, "forest_manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"Curation complete: {manifest_path}")
    print(f"  Recordings curated : {len(manifest_recordings)} (split: {manifest['split_summary']})")
    print(f"  HTTP 206 downloaded: {manifest['download_budget']['http_range_mb_downloaded']} MB")
    print(f"  Audition status    : UNVERIFIED_UNHEARD ({len(audition_queue)} priority clips queued)")
    return manifest_path


def run_self_test() -> int:
    """Offline self-test verifying HTTP 200 abort, caps, CRC check, and leak-free splits."""
    print("Running curate_forest.py offline self-test...")

    # 1. HTTP 200 must abort immediately without downloading body
    class FakeResp200:
        status = 200
        def read(self, n=-1):
            raise AssertionError("read() should not be called on HTTP 200!")
        def close(self):
            pass

    reader_200 = HttpRangeZipReader(
        url="https://example.invalid/huge.zip",
        total_size=20_000_000_000,
        opener=lambda req, timeout=10: FakeResp200(),
    )
    try:
        reader_200.fetch_range(0, 63)
        raise AssertionError("Expected HttpRangeError on HTTP 200")
    except HttpRangeError as exc:
        assert "HTTP 200" in str(exc)

    # 2. Byte cap enforcement
    reader_cap = HttpRangeZipReader(
        url="https://example.invalid/huge.zip",
        total_size=100_000_000,
        max_total_bytes=1024,
        max_file_bytes=512,
        opener=lambda req, timeout=10: FakeResp200(),
    )
    try:
        reader_cap.fetch_range(0, 1000)
        raise AssertionError("Expected HttpRangeError on file cap")
    except HttpRangeError as exc:
        assert "max_file_bytes" in str(exc)

    # 3. Candidate selection filters out pre-Feb-28-2025 and non-CC0 entries, enforces distinct dates
    fake_entries = [
        {"name": "100__sensingtheforest__2025-02-20_1300.wav", "compressed_size": 600, "uncompressed_size": 1000, "crc32": "00000000", "method": 8, "local_header_offset": 0},
        {"name": "101__sensingtheforest__2025-06-01_1300.wav", "compressed_size": 600, "uncompressed_size": 1000, "crc32": "00000001", "method": 8, "local_header_offset": 1},
        {"name": "102__sensingtheforest__2025-06-02_1300.wav", "compressed_size": 605, "uncompressed_size": 1000, "crc32": "00000002", "method": 8, "local_header_offset": 2},
        {"name": "103__sensingtheforest__2025-07-03_1300.wav", "compressed_size": 602, "uncompressed_size": 1000, "crc32": "00000003", "method": 8, "local_header_offset": 3},
        {"name": "104__sensingtheforest__2025-07-03_2000.wav", "compressed_size": 601, "uncompressed_size": 1000, "crc32": "00000004", "method": 8, "local_header_offset": 4},
        {"name": "105__sensingtheforest__2025-08-04_1300.wav", "compressed_size": 604, "uncompressed_size": 1000, "crc32": "00000005", "method": 8, "local_header_offset": 5},
        {"name": "106__sensingtheforest__2025-08-05_2000.wav", "compressed_size": 603, "uncompressed_size": 1000, "crc32": "00000006", "method": 8, "local_header_offset": 6},
        {"name": "107__sensingtheforest__2025-06-10_1300.wav", "compressed_size": 600, "uncompressed_size": 1000, "crc32": "00000007", "method": 8, "local_header_offset": 7},
        {"name": "108__sensingtheforest__2025-07-15_1300.wav", "compressed_size": 600, "uncompressed_size": 1000, "crc32": "00000008", "method": 8, "local_header_offset": 8},
    ]
    fake_readme = "\n".join(
        [
            "  * 100__sensingtheforest__2025-02-20_1300.wav.wav\n    * url: https://freesound.org/s/100/\n    * license: Creative Commons 0",
            "  * 101__sensingtheforest__2025-06-01_1300.wav.wav\n    * url: https://freesound.org/s/101/\n    * license: Attribution 4.0",
            "  * 102__sensingtheforest__2025-06-02_1300.wav.wav\n    * url: https://freesound.org/s/102/\n    * license: Creative Commons 0",
            "  * 103__sensingtheforest__2025-07-03_1300.wav.wav\n    * url: https://freesound.org/s/103/\n    * license: Creative Commons 0",
            "  * 104__sensingtheforest__2025-07-03_2000.wav.wav\n    * url: https://freesound.org/s/104/\n    * license: Creative Commons 0",
            "  * 105__sensingtheforest__2025-08-04_1300.wav.wav\n    * url: https://freesound.org/s/105/\n    * license: Creative Commons 0",
            "  * 106__sensingtheforest__2025-08-05_2000.wav.wav\n    * url: https://freesound.org/s/106/\n    * license: Creative Commons 0",
            "  * 107__sensingtheforest__2025-06-10_1300.wav.wav\n    * url: https://freesound.org/s/107/\n    * license: Creative Commons 0",
            "  * 108__sensingtheforest__2025-07-15_1300.wav.wav\n    * url: https://freesound.org/s/108/\n    * license: Creative Commons 0",
        ]
    )
    lic_map = parse_readme_licenses(fake_readme)
    chosen = select_candidates(fake_entries, lic_map, n_recordings=6)
    chosen_ids = {c["freesound_id"] for c in chosen}
    assert "100" not in chosen_ids, "Pre-Feb-28 recording should be excluded"
    assert "101" not in chosen_ids, "Non-CC0 recording should be excluded"
    assert len({c["date"] for c in chosen}) == 6, "Selected recordings must have distinct dates"

    # 4. Recording-level splits & invariant checker
    splits = assign_recording_splits(chosen, n_val=1, n_test=1)
    fake_manifest = {
        "recordings": [
            {
                "freesound_id": c["freesound_id"],
                "freesound_license": c["freesound_license"],
                "date": c["date"],
                "split": splits[c["freesound_id"]],
                "original_sha256": hashlib.sha256(c["freesound_id"].encode()).hexdigest(),
                "uncompressed_size": 1000,
                "local_path": "/nonexistent",
                "excerpts": [
                    {"start_s": 0.0, "end_s": 10.0, "audition_status": "UNVERIFIED_UNHEARD"},
                    {"start_s": 20.0, "end_s": 30.0, "audition_status": "UNVERIFIED_UNHEARD"},
                ],
            }
            for c in chosen
        ]
    }
    validate_manifest_invariants(fake_manifest, check_disk=False)

    # 5. Overlap detection must fail visibly
    bad_manifest = json.loads(json.dumps(fake_manifest))
    bad_manifest["recordings"][-1]["original_sha256"] = bad_manifest["recordings"][0]["original_sha256"]
    try:
        validate_manifest_invariants(bad_manifest, check_disk=False)
        raise AssertionError("Expected SHA-256 overlap rejection")
    except AssertionError as exc:
        assert "SHA-256 overlap" in str(exc)

    print("PASS: curate_forest.py offline self-test (5/5 checks passed)")
    return 0


def main():
    parser = argparse.ArgumentParser(
        description="Curate Sensing the Forest (Pack 42937 / Zenodo 18911328) candidates via HTTP 206"
    )
    parser.add_argument("--self-test", action="store_true", help="Run offline unit self-test and exit")
    parser.add_argument(
        "--verify-manifest",
        default=None,
        help="Verify an existing forest_manifest.json against audio files on disk",
    )
    parser.add_argument(
        "--out-dir",
        default="/tmp/opencode/forest-ddsp-data",
        help="Output directory outside git (default: /tmp/opencode/forest-ddsp-data)",
    )
    parser.add_argument("--n-recordings", type=int, default=6, help="Number of recordings to curate")
    parser.add_argument(
        "--max-total-mb",
        type=float,
        default=200.0,
        help="Strict cap on total HTTP 206 compressed download in MB (default: 200)",
    )
    parser.add_argument(
        "--max-file-mb",
        type=float,
        default=40.0,
        help="Strict cap per individual compressed file in MB (default: 40)",
    )
    parser.add_argument("--window-s", type=float, default=10.0, help="Excerpt window duration in s")
    parser.add_argument(
        "--excerpts-per-recording",
        type=int,
        default=6,
        help="Non-overlapping excerpts selected per recording (default: 6)",
    )
    args = parser.parse_args()

    if args.self_test:
        sys.exit(run_self_test())

    if args.verify_manifest:
        with open(args.verify_manifest) as f:
            manifest = json.load(f)
        validate_manifest_invariants(manifest, check_disk=True)
        print(
            f"PASS: verified {len(manifest['recordings'])} recordings in {args.verify_manifest} "
            f"(splits={manifest['split_summary']})"
        )
        sys.exit(0)

    run_curation(
        out_dir=args.out_dir,
        n_recordings=args.n_recordings,
        max_total_mb=args.max_total_mb,
        max_file_mb=args.max_file_mb,
        window_s=args.window_s,
        excerpts_per_recording=args.excerpts_per_recording,
    )


if __name__ == "__main__":
    main()
