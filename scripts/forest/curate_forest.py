#!/usr/bin/env python3
"""
Auditable curation script for "Sensing the Forest" (Freesound pack 42937 /
Zenodo record 18911328, Part 2/2) foliage-wind candidate recordings.

Safety & provenance guarantees:
- Strict HTTP 206 Partial Content enforcement for ZIP64 range reads:
  - Aborts immediately if server returns HTTP 200 (never downloads the full 20 GB ZIP).
  - Verifies exact `Content-Range: bytes <start>-<end>/<total_size>` on every range read.
- Strict per-file compressed cap, cumulative total compressed cap, and bounded
  decompression (`zlib.decompressobj` with `max_length`, defending against zip bombs).
- Verifies ZIP local file header signature, compression method, embedded filename,
  exact uncompressed size, and CRC-32 on every extracted member.
- Computes SHA-256 of every original extracted WAV file.
- Filters strictly to recordings after 2025-02-28 (RØDE LavalierGO + RØDE AI-Micro).
- Preserves full Zenodo Part 2 CC BY 4.0 attribution (Luigi Marino, Peter Batchelor,
  Anna Xambó Sedó; DOI 10.5281/zenodo.18911328; CC BY 4.0 URL) alongside per-file
  Freesound/README CC0 1.0 evidence.
- Splits strictly by original recording (and distinct calendar dates) into
  train/val/test BEFORE excerpt windowing; verifies zero recording/hash/date overlap.
- Never falls back to clipped or below-threshold windows; raises RuntimeError if
  insufficient clean excerpts exist.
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

    # Build a reviewed v2 manifest from existing local WAVs (no network, preserves original)
    python3 scripts/forest/curate_forest.py \
        --emit-reviewed-manifest /tmp/opencode/forest-ddsp-data/forest_manifest.json \
        --reviewed-output /tmp/opencode/forest-ddsp-data/forest_manifest_reviewed.json
"""
import argparse
import hashlib
import json
import math
import os
import re
import struct
import sys
import tempfile
import urllib.request
import wave
import zlib
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ZENODO_PART1_ID = 18909809
ZENODO_PART1_DOI = "10.5281/zenodo.18909809"
ZENODO_PART2_ID = 18911328
ZENODO_PART2_DOI = "10.5281/zenodo.18911328"
ZENODO_PART2_DOI_URL = f"https://doi.org/{ZENODO_PART2_DOI}"
ZENODO_PART2_TITLE = "Sensing the Forest - Natural Soundscape Dataset - Part 2/2"
ZENODO_PART2_CREATORS = [
    {"name": "Luigi Marino", "zenodo_name": "Marino, Luigi", "affiliation": None, "orcid": None},
    {
        "name": "Peter Batchelor",
        "zenodo_name": "Batchelor, Peter",
        "affiliation": "De Montfort University",
        "orcid": "0000-0002-6530-2275",
    },
    {
        "name": "Anna Xambó Sedó",
        "zenodo_name": "Xambó Sedó, Anna",
        "affiliation": "Queen Mary University of London",
        "orcid": "0000-0003-2333-6941",
    },
]
ZENODO_PART2_LICENSE_ID = "cc-by-4.0"
ZENODO_PART2_LICENSE_URL = "https://creativecommons.org/licenses/by/4.0/"
CC0_LICENSE_URL = "https://creativecommons.org/publicdomain/zero/1.0/"
ZENODO_PART2_ZIP_NAME = "42937__sensingtheforest__natural-soundscape-dataset-part-2.zip"
ZENODO_PART2_ZIP_URL = (
    f"https://zenodo.org/api/records/{ZENODO_PART2_ID}/files/"
    f"{ZENODO_PART2_ZIP_NAME}/content"
)
ZENODO_PART2_API_URL = f"https://zenodo.org/api/records/{ZENODO_PART2_ID}"
FREESOUND_PACK_ID = 42937
FREESOUND_PACK_URL = f"https://freesound.org/people/sensingtheforest/packs/{FREESOUND_PACK_ID}/"
MIC_UPGRADE_CUTOFF = "2025-02-28"
DEFAULT_MIN_RMS_DBFS = -65.0
DEFAULT_MAX_PEAK_DBFS = -0.5
USER_AGENT = "interactive-ddsp-forest-curation/1.1"

WAV_NAME_RE = re.compile(
    r"^(?P<fs_id>\d+)__sensingtheforest__(?P<date>\d{4}-\d{2}-\d{2})_(?P<hhmm>\d{4})\.wav$"
)


class HttpRangeError(RuntimeError):
    """Raised when HTTP 206 range protocol, size caps, or ZIP integrity checks fail."""


class ManifestValidationError(ValueError):
    """Raised when manifest invariants, splits, bounds, licenses, or disk hashes fail."""


def build_part2_attribution_block() -> Dict[str, Any]:
    """Full CC BY 4.0 attribution for Zenodo Part 2 (18911328) + CC0 1.0 per-file evidence."""
    return {
        "title": ZENODO_PART2_TITLE,
        "creators": ZENODO_PART2_CREATORS,
        "creator_citation": "Luigi Marino, Peter Batchelor, Anna Xambó Sedó",
        "project": "Sensing the Forest (AHRC AH/X011585/2)",
        "doi": ZENODO_PART2_DOI,
        "doi_url": ZENODO_PART2_DOI_URL,
        "zenodo_record_url": f"https://zenodo.org/records/{ZENODO_PART2_ID}",
        "zenodo_record_license_id": ZENODO_PART2_LICENSE_ID,
        "zenodo_record_license_url": ZENODO_PART2_LICENSE_URL,
        "per_file_freesound_license": "Creative Commons 0",
        "per_file_freesound_license_url": CC0_LICENSE_URL,
        "freesound_pack_url": FREESOUND_PACK_URL,
    }


class HttpRangeZipReader:
    """Minimal ZIP64 reader over strict HTTP 206 byte-range requests with zip-bomb bounds."""

    def __init__(
        self,
        url: str,
        total_size: int,
        max_total_bytes: int = 200 * 1024 * 1024,
        max_file_bytes: int = 40 * 1024 * 1024,
        max_uncompressed_bytes: int = 64 * 1024 * 1024,
        timeout: int = 45,
        opener=None,
    ):
        self.url = url
        self.total_size = int(total_size)
        self.max_total_bytes = int(max_total_bytes)
        self.max_file_bytes = int(max_file_bytes)
        self.max_uncompressed_bytes = int(max_uncompressed_bytes)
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

            # Verify exact Content-Range: bytes <start>-<end>/<total_size>
            headers = getattr(resp, "headers", None)
            content_range = headers.get("Content-Range") if headers is not None else None
            expected_cr = f"bytes {start}-{end}/{self.total_size}"
            if content_range is None or content_range.strip() != expected_cr:
                raise HttpRangeError(
                    f"ABORT: Content-Range mismatch: got {content_range!r}, expected {expected_cr!r}"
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

    def _bounded_inflate(self, comp: bytes, expected_usize: int, name: str) -> bytes:
        """Bounded DEFLATE decompression defending against zip bombs / forged usize."""
        limit = min(self.max_uncompressed_bytes, expected_usize)
        decomp = zlib.decompressobj(-zlib.MAX_WBITS)
        # Decompress at most (limit + 1) bytes so oversized streams are caught without OOM
        raw = decomp.decompress(comp, limit + 1)
        if len(raw) > limit or len(decomp.unconsumed_tail) > 0:
            raise HttpRangeError(
                f"Zip-bomb/size guard triggered for {name}: decompressed output exceeded "
                f"bound ({limit} bytes)"
            )
        tail = decomp.flush(limit + 1 - len(raw))
        if len(raw) + len(tail) > limit or not decomp.eof:
            raise HttpRangeError(
                f"Zip-bomb/truncation guard triggered for {name}: stream exceeded bound or did not reach EOF"
            )
        return raw + tail

    def extract_member(self, entry: Dict[str, Any]) -> Tuple[bytes, Dict[str, Any]]:
        lho = int(entry["local_header_offset"])
        csize = int(entry["compressed_size"])
        usize = int(entry["uncompressed_size"])
        method = int(entry["method"])
        expected_crc = str(entry["crc32"]).lower()
        expected_name = str(entry["name"])

        if csize > self.max_file_bytes:
            raise HttpRangeError(
                f"Member {expected_name} compressed_size={csize} exceeds cap {self.max_file_bytes}"
            )
        if usize > self.max_uncompressed_bytes:
            raise HttpRangeError(
                f"Member {expected_name} uncompressed_size={usize} exceeds cap "
                f"{self.max_uncompressed_bytes}"
            )

        lh = self.fetch_range(lho, lho + 29)
        sig, _vn, _fl, lh_method, _mt, _md, _lcrc, _lcs, _lus, fn_len, ex_len = struct.unpack(
            "<4sHHHHHIIIHH", lh
        )
        if sig != b"PK\x03\x04":
            raise HttpRangeError(f"Invalid local file header signature for {expected_name}")
        if lh_method != method:
            raise HttpRangeError(
                f"Compression method mismatch for {expected_name}: CD={method} LH={lh_method}"
            )
        if fn_len <= 0 or fn_len > 4096:
            raise HttpRangeError(f"Invalid local header filename length {fn_len} for {expected_name}")

        # Verify embedded filename in local file header matches Central Directory entry name
        lh_fname_bytes = self.fetch_range(lho + 30, lho + 30 + fn_len - 1)
        lh_fname = lh_fname_bytes.decode("utf-8", errors="replace")
        if lh_fname != expected_name:
            raise HttpRangeError(
                f"Local header filename mismatch: LH={lh_fname!r}, CD={expected_name!r}"
            )

        data_start = lho + 30 + fn_len + ex_len
        data_end = data_start + csize - 1
        comp = self.fetch_range(data_start, data_end)

        if method == 0:
            raw = comp
        elif method == 8:
            raw = self._bounded_inflate(comp, usize, expected_name)
        else:
            raise HttpRangeError(
                f"Unsupported ZIP compression method {method} for {expected_name}"
            )

        if len(raw) != usize:
            raise HttpRangeError(
                f"Uncompressed size mismatch for {expected_name}: got {len(raw)}, expected {usize}"
            )
        actual_crc = f"{zlib.crc32(raw) & 0xFFFFFFFF:08x}"
        if actual_crc != expected_crc:
            raise HttpRangeError(
                f"CRC-32 mismatch for {expected_name}: got {actual_crc}, expected {expected_crc}"
            )

        range_info = {
            "local_header_offset": lho,
            "local_header_filename_verified": lh_fname,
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

    target_ratio = 0.5 * (min_ratio + max_ratio)
    by_month: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for item in pool:
        by_month[item["month"]].append(item)
    for month_items in by_month.values():
        month_items.sort(
            key=lambda x: (abs(x["compression_ratio"] - target_ratio), x["date"], x["freesound_id"])
        )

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
    selected.sort(key=lambda x: (x["date"], x["hhmm"], x["freesound_id"]))
    return selected


def assign_recording_splits(
    recordings: List[Dict[str, Any]],
    n_val: int = 1,
    n_test: int = 1,
) -> Dict[str, str]:
    """Assign splits strictly at the original-recording level BEFORE windowing."""
    n = len(recordings)
    if n < (1 + n_val + n_test):
        raise ValueError(f"Need at least {1 + n_val + n_test} recordings for train/val/test, got {n}")
    if n_val != 1 or n_test != 1:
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
    min_rms_dbfs: float = DEFAULT_MIN_RMS_DBFS,
    max_peak_dbfs: float = DEFAULT_MAX_PEAK_DBFS,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """
    Compute objective DSP metrics on non-overlapping windows of a WAV file.

    Strictly refuses clipped windows (`clipped_samples > 0` or `peak_dbfs >= max_peak_dbfs`)
    and windows below `min_rms_dbfs`. Never silently falls back to clipped windows;
    raises RuntimeError if fewer than `max_excerpts` qualifying windows exist.
    Marks all excerpts `UNVERIFIED_UNHEARD`.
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
        samples_ch = samples.reshape(-1, n_channels)
        mono = samples_ch.mean(axis=1)
    else:
        samples_ch = samples.reshape(-1, 1)
        mono = samples

    duration_s = n_frames / float(sr)
    win_samples = int(round(window_s * sr))
    n_windows = n_frames // win_samples
    sub_samples = max(1, int(round(0.5 * sr)))

    candidates: List[Dict[str, Any]] = []
    for w_idx in range(n_windows):
        s0 = w_idx * win_samples
        s1 = s0 + win_samples
        seg = mono[s0:s1]
        raw_seg = samples_ch[s0:s1, :]  # original per-channel samples for clip/peak check

        rms = float(np.sqrt(np.mean(seg * seg) + 1e-12))
        peak = float(np.max(np.abs(raw_seg)))
        rms_db = 20.0 * math.log10(max(rms, 1e-9))
        peak_db = 20.0 * math.log10(max(peak, 1e-9))
        clipped = int(np.sum(np.abs(raw_seg) >= 0.999))

        n_sub = len(seg) // sub_samples
        sub_rms = np.sqrt(
            np.mean(seg[: n_sub * sub_samples].reshape(n_sub, sub_samples) ** 2, axis=1) + 1e-12
        )
        sub_db = 20.0 * np.log10(np.maximum(sub_rms, 1e-9))
        env_mod_std_db = float(np.std(sub_db))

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

    # Hard filter: never admit clipped or below-threshold windows
    clean = [
        c
        for c in candidates
        if c["clipped_samples"] == 0
        and c["peak_dbfs"] < max_peak_dbfs
        and c["rms_dbfs"] >= min_rms_dbfs
    ]
    if len(clean) < max_excerpts:
        raise RuntimeError(
            f"Insufficient qualifying non-clipped excerpts in {wav_path}: "
            f"found {len(clean)} < required {max_excerpts} "
            f"(min_rms_dbfs={min_rms_dbfs}, max_peak_dbfs={max_peak_dbfs})"
        )

    ranked = sorted(
        clean,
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
        "selection_criteria": {
            "window_s": window_s,
            "min_rms_dbfs": min_rms_dbfs,
            "max_peak_dbfs": max_peak_dbfs,
            "require_zero_clipped_samples": True,
        },
    }
    return audio_meta, chosen


def validate_manifest_invariants(
    manifest: Dict[str, Any],
    check_disk: bool = True,
    strict_attribution: bool = False,
) -> List[str]:
    """
    Verify leak-free 3-way splits, split_summary consistency, excerpt bounds vs WAV
    duration, clipping/finite/RMS-floor invariants, licenses/attribution, audio
    metadata, and disk hashes/CRC-32.

    Returns a list of non-fatal compatibility warnings (only for v1 manifests when
    strict_attribution=False). Raises ManifestValidationError on any violation.
    """
    warnings_out: List[str] = []
    is_v2_strict = strict_attribution or (manifest.get("schema_version") == "forest_curation_v2")
    recs = manifest.get("recordings", [])
    if not recs:
        raise ManifestValidationError("Manifest contains zero recordings")

    # Attribution & URL completeness check (strict for v2 or --strict-attribution)
    sources = manifest.get("sources", {})
    attr = sources.get("zenodo_part2_attribution")
    if attr is None:
        msg = (
            "Manifest is missing sources.zenodo_part2_attribution (v1 schema); "
            "emit a reviewed v2 manifest for full CC BY 4.0 creator/DOI/license-URL metadata."
        )
        if is_v2_strict:
            raise ManifestValidationError(msg)
        warnings_out.append(msg)
    else:
        names = {c.get("name") for c in attr.get("creators", [])}
        required_creators = {"Luigi Marino", "Peter Batchelor", "Anna Xambó Sedó"}
        if not required_creators.issubset(names):
            raise ManifestValidationError(
                f"Incomplete Part 2 creators in attribution: got {sorted(names)}"
            )
        if attr.get("doi") != ZENODO_PART2_DOI or attr.get("doi_url") != ZENODO_PART2_DOI_URL:
            raise ManifestValidationError("Invalid DOI or DOI URL in Part 2 attribution")
        if (
            attr.get("zenodo_record_license_id") != ZENODO_PART2_LICENSE_ID
            or attr.get("zenodo_record_license_url") != ZENODO_PART2_LICENSE_URL
        ):
            raise ManifestValidationError("Invalid Part 2 CC BY 4.0 license ID or URL in attribution")
        if (
            attr.get("per_file_freesound_license") != "Creative Commons 0"
            or attr.get("per_file_freesound_license_url") != CC0_LICENSE_URL
        ):
            raise ManifestValidationError("Invalid per-file CC0 license or URL in attribution")

    # Determine RMS floor for strict validation
    sel_crit = manifest.get("selection_criteria", {})
    min_rms_floor = float(sel_crit.get("min_rms_dbfs", DEFAULT_MIN_RMS_DBFS))
    if not math.isfinite(min_rms_floor):
        raise ManifestValidationError(f"Non-finite min_rms_dbfs floor: {min_rms_floor!r}")

    split_ids: Dict[str, set] = defaultdict(set)
    split_hashes: Dict[str, set] = defaultdict(set)
    split_dates: Dict[str, set] = defaultdict(set)

    for rec in recs:
        split = rec.get("split")
        if split not in ("train", "val", "test"):
            raise ManifestValidationError(f"Invalid split: {split!r}")
        if rec.get("date", "") <= MIC_UPGRADE_CUTOFF:
            raise ManifestValidationError(
                f"Recording {rec.get('freesound_id')} date {rec.get('date')!r} not after {MIC_UPGRADE_CUTOFF}"
            )
        if rec.get("freesound_license") != "Creative Commons 0":
            raise ManifestValidationError(
                f"Non-CC0 per-file license on {rec.get('freesound_id')}: {rec.get('freesound_license')!r}"
            )
        z_lic = rec.get("zenodo_record_license")
        z_rid = rec.get("zenodo_record_id")
        if z_rid == ZENODO_PART2_ID or is_v2_strict:
            if z_lic != ZENODO_PART2_LICENSE_ID:
                raise ManifestValidationError(
                    f"Expected Part 2 zenodo_record_license={ZENODO_PART2_LICENSE_ID!r} "
                    f"on {rec.get('freesound_id')}, got {z_lic!r}"
                )
        elif z_lic not in ("cc-by-4.0", "cc-zero"):
            raise ManifestValidationError(
                f"Unexpected zenodo_record_license on {rec.get('freesound_id')}: {z_lic!r}"
            )

        if is_v2_strict:
            if rec.get("zenodo_record_license_url") != ZENODO_PART2_LICENSE_URL:
                raise ManifestValidationError(
                    f"Missing or wrong zenodo_record_license_url on {rec.get('freesound_id')}"
                )
            if rec.get("freesound_license_url") != CC0_LICENSE_URL:
                raise ManifestValidationError(
                    f"Missing or wrong freesound_license_url on {rec.get('freesound_id')}"
                )
            crc_str = rec.get("crc32")
            if not isinstance(crc_str, str) or not re.match(r"^[0-9a-f]{8}$", crc_str.lower()):
                raise ManifestValidationError(
                    f"Missing or invalid crc32 on {rec.get('freesound_id')}: {crc_str!r}"
                )

        fs_id = rec["freesound_id"]
        split_ids[split].add(fs_id)
        split_hashes[split].add(rec["original_sha256"])
        split_dates[split].add(rec["date"])

        # Audio metadata validation
        ameta = rec.get("audio_metadata")
        if not isinstance(ameta, dict):
            raise ManifestValidationError(f"Missing audio_metadata on {fs_id}")
        for req_k in ("sample_rate_hz", "channels", "sample_width_bytes", "duration_s"):
            if req_k not in ameta:
                raise ManifestValidationError(f"Missing audio_metadata.{req_k} on {fs_id}")
        declared_sr = int(ameta["sample_rate_hz"])
        declared_ch = int(ameta["channels"])
        declared_sw = int(ameta["sample_width_bytes"])
        declared_dur = float(ameta["duration_s"])
        if declared_sr <= 0 or declared_ch <= 0 or declared_sw != 2 or not (math.isfinite(declared_dur) and declared_dur > 0.0):
            raise ManifestValidationError(
                f"Invalid audio_metadata on {fs_id}: sr={declared_sr}, ch={declared_ch}, sw={declared_sw}, dur={declared_dur}"
            )

        disk_dur = None
        if check_disk:
            local_path = rec["local_path"]
            if not os.path.exists(local_path):
                raise ManifestValidationError(f"Missing audio file on disk: {local_path}")
            actual_size = os.path.getsize(local_path)
            if actual_size != rec["uncompressed_size"]:
                raise ManifestValidationError(
                    f"Size mismatch for {local_path}: {actual_size} != {rec['uncompressed_size']}"
                )
            h = hashlib.sha256()
            crc_val = 0
            with open(local_path, "rb") as f:
                for chunk in iter(lambda: f.read(1024 * 1024), b""):
                    h.update(chunk)
                    crc_val = zlib.crc32(chunk, crc_val)
            if h.hexdigest() != rec["original_sha256"]:
                raise ManifestValidationError(
                    f"SHA-256 mismatch for {local_path}: {h.hexdigest()} != {rec['original_sha256']}"
                )
            if "crc32" in rec:
                actual_crc = f"{crc_val & 0xFFFFFFFF:08x}"
                if actual_crc != str(rec["crc32"]).lower():
                    raise ManifestValidationError(
                        f"CRC-32 mismatch for {local_path}: {actual_crc} != {rec['crc32']}"
                    )
            with wave.open(local_path, "rb") as wf:
                disk_sr = wf.getframerate()
                disk_ch = wf.getnchannels()
                disk_sw = wf.getsampwidth()
                disk_dur = wf.getnframes() / float(disk_sr)
            if disk_sr != declared_sr or disk_ch != declared_ch or disk_sw != declared_sw:
                raise ManifestValidationError(
                    f"WAV format mismatch for {local_path}: "
                    f"disk=({disk_sr},{disk_ch},{disk_sw}) vs manifest=({declared_sr},{declared_ch},{declared_sw})"
                )
            if abs(disk_dur - declared_dur) > 0.01:
                raise ManifestValidationError(
                    f"WAV duration mismatch for {local_path}: disk={disk_dur:.3f}s vs manifest={declared_dur:.3f}s"
                )

        effective_dur = disk_dur if disk_dur is not None else declared_dur

        # Check non-overlapping finite excerpt boundaries, bounds vs duration, non-clipping, RMS floor
        excerpts = rec.get("excerpts", [])
        if not excerpts:
            raise ManifestValidationError(f"Recording {fs_id} has zero excerpts")
        prev_end = 0.0
        for ex in excerpts:
            start_s = float(ex["start_s"])
            end_s = float(ex["end_s"])
            if not (math.isfinite(start_s) and math.isfinite(end_s)):
                raise ManifestValidationError(
                    f"Non-finite excerpt bounds [{start_s}, {end_s}) in {fs_id}"
                )
            if start_s < 0.0 or end_s <= start_s:
                raise ManifestValidationError(
                    f"Invalid excerpt interval [{start_s}, {end_s}) in {fs_id}"
                )
            if start_s < prev_end:
                raise ManifestValidationError(
                    f"Overlapping excerpt in {fs_id}: {start_s} < {prev_end}"
                )
            if end_s > effective_dur + 1e-6:
                raise ManifestValidationError(
                    f"Excerpt end_s={end_s} exceeds WAV duration {effective_dur:.3f}s in {fs_id}"
                )
            if is_v2_strict:
                for req_ex_k in ("rms_dbfs", "peak_dbfs", "clipped_samples"):
                    if req_ex_k not in ex:
                        raise ManifestValidationError(
                            f"Missing excerpt.{req_ex_k} in {fs_id}"
                        )
            if "rms_dbfs" in ex:
                rms_val = float(ex["rms_dbfs"])
                if not math.isfinite(rms_val):
                    raise ManifestValidationError(f"Non-finite rms_dbfs in {fs_id}: {rms_val!r}")
                if rms_val < min_rms_floor:
                    raise ManifestValidationError(
                        f"Excerpt rms_dbfs={rms_val} below floor {min_rms_floor} in {fs_id}"
                    )
            if ex.get("clipped_samples", 0) != 0:
                raise ManifestValidationError(
                    f"Clipped excerpt admitted in {fs_id}: clipped_samples={ex.get('clipped_samples')}"
                )
            if "peak_dbfs" in ex:
                peak_val = float(ex["peak_dbfs"])
                if not math.isfinite(peak_val):
                    raise ManifestValidationError(f"Non-finite peak_dbfs in {fs_id}: {peak_val!r}")
                if peak_val >= DEFAULT_MAX_PEAK_DBFS:
                    raise ManifestValidationError(
                        f"Near-clipped excerpt admitted in {fs_id}: peak_dbfs={peak_val}"
                    )
            if ex.get("audition_status") != "UNVERIFIED_UNHEARD":
                raise ManifestValidationError(
                    f"Expected UNVERIFIED_UNHEARD status in {fs_id}, got {ex.get('audition_status')!r}"
                )
            prev_end = end_s

    # Ensure all three splits (train, val, test) are present and non-empty
    for req_split in ("train", "val", "test"):
        if not split_ids[req_split]:
            raise ManifestValidationError(f"Missing or empty required split: {req_split!r}")

    # Require split_summary in v2 strict mode; always validate if present
    if is_v2_strict and "split_summary" not in manifest:
        raise ManifestValidationError("Missing required split_summary in strict v2 manifest")
    if "split_summary" in manifest:
        summary = manifest["split_summary"]
        if not isinstance(summary, dict) or set(summary.keys()) != {"train", "val", "test"}:
            raise ManifestValidationError(
                f"split_summary keys mismatch: got {sorted(summary.keys()) if isinstance(summary, dict) else type(summary)}"
            )
        for sp in ("train", "val", "test"):
            if set(summary[sp]) != split_ids[sp] or len(summary[sp]) != len(split_ids[sp]):
                raise ManifestValidationError(
                    f"split_summary[{sp!r}] mismatch: summary={summary[sp]} vs actual={sorted(split_ids[sp])}"
                )

    # Disjointness across all split pairs
    for s1, s2 in (("train", "val"), ("train", "test"), ("val", "test")):
        if split_ids[s1] & split_ids[s2]:
            raise ManifestValidationError(f"Recording ID overlap between {s1} and {s2}")
        if split_hashes[s1] & split_hashes[s2]:
            raise ManifestValidationError(f"SHA-256 overlap between {s1} and {s2}")
        if split_dates[s1] & split_dates[s2]:
            raise ManifestValidationError(f"Calendar date overlap between {s1} and {s2}")

    return warnings_out


def _guard_no_overwrite(output_path: str, source_path: Optional[str] = None) -> None:
    """Prevent aliasing via resolved realpath/samefile and refuse overwriting existing manifests."""
    dst_real = os.path.realpath(output_path)
    if source_path is not None:
        src_real = os.path.realpath(source_path)
        if src_real == dst_real:
            raise ValueError(
                f"Refusing to overwrite source manifest (resolved path alias): {dst_real}"
            )
        if os.path.exists(output_path) and os.path.exists(source_path) and os.path.samefile(source_path, output_path):
            raise ValueError(
                f"Refusing to overwrite source manifest (samefile): {output_path}"
            )
    if os.path.exists(output_path):
        raise FileExistsError(
            f"Refusing to overwrite existing manifest at {output_path}; choose a fresh path."
        )


def emit_reviewed_manifest(source_manifest_path: str, output_manifest_path: str) -> str:
    """
    Create an explicit reviewed v2 manifest from an existing manifest + local WAVs
    without overwriting any existing manifest and without downloading anything.
    """
    _guard_no_overwrite(output_manifest_path, source_path=source_manifest_path)

    with open(source_manifest_path) as f:
        src = json.load(f)

    validate_manifest_invariants(src, check_disk=True, strict_attribution=False)

    reviewed = json.loads(json.dumps(src))
    reviewed["schema_version"] = "forest_curation_v2"
    reviewed["reviewed_from_manifest"] = os.path.realpath(source_manifest_path)
    reviewed["generated_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    reviewed["sources"]["zenodo_part2_attribution"] = build_part2_attribution_block()
    reviewed["sources"]["zenodo_part2_license_url"] = ZENODO_PART2_LICENSE_URL
    reviewed["sources"]["freesound_cc0_license_url"] = CC0_LICENSE_URL
    reviewed["selection_criteria"] = {
        "window_s": 10.0,
        "min_rms_dbfs": DEFAULT_MIN_RMS_DBFS,
        "max_peak_dbfs": DEFAULT_MAX_PEAK_DBFS,
        "require_zero_clipped_samples": True,
        "peak_clip_evaluated_on": "original_stereo_channels",
        "fallback_to_clipped_disabled": True,
    }
    reviewed["retrospective_guard_note"] = (
        "Hardened HTTP 206 Content-Range, local-header filename, and bounded decompression "
        "guards were added after the original WAV extraction and were not retrospectively "
        "executed during the original download; local WAVs remain verified on disk by size, "
        "CRC-32, SHA-256, and WAV header checks."
    )

    new_audition_queue = []
    for rec in reviewed["recordings"]:
        audio_meta, excerpts = analyze_wav_excerpts(
            rec["local_path"],
            window_s=10.0,
            max_excerpts=len(rec["excerpts"]),
            min_rms_dbfs=DEFAULT_MIN_RMS_DBFS,
            max_peak_dbfs=DEFAULT_MAX_PEAK_DBFS,
        )
        rec["audio_metadata"] = audio_meta
        rec["excerpts"] = excerpts
        rec["zenodo_record_license_url"] = ZENODO_PART2_LICENSE_URL
        rec["freesound_license_url"] = CC0_LICENSE_URL
        top_ex = max(excerpts, key=lambda c: c["env_mod_std_db"])
        new_audition_queue.append(
            {
                "freesound_id": rec["freesound_id"],
                "split": rec["split"],
                "date": rec["date"],
                "hhmm": rec["hhmm"],
                "local_path": rec["local_path"],
                "start_s": top_ex["start_s"],
                "end_s": top_ex["end_s"],
                "rms_dbfs": top_ex["rms_dbfs"],
                "env_mod_std_db": top_ex["env_mod_std_db"],
                "band_200_2500_ratio": top_ex["band_200_2500_ratio"],
                "audition_status": "UNVERIFIED_UNHEARD",
            }
        )
    reviewed["user_audition_queue"] = new_audition_queue

    validate_manifest_invariants(reviewed, check_disk=True, strict_attribution=True)
    with open(output_manifest_path, "w") as f:
        json.dump(reviewed, f, indent=2)
    print(f"PASS: wrote and strictly verified reviewed manifest: {output_manifest_path}")
    return output_manifest_path


def run_curation(
    out_dir: str,
    n_recordings: int = 6,
    max_total_mb: float = 200.0,
    max_file_mb: float = 40.0,
    window_s: float = 10.0,
    excerpts_per_recording: int = 6,
    min_rms_dbfs: float = DEFAULT_MIN_RMS_DBFS,
) -> str:
    manifest_path = os.path.join(out_dir, "forest_manifest.json")
    _guard_no_overwrite(manifest_path)
    os.makedirs(out_dir, exist_ok=True)
    raw_dir = os.path.join(out_dir, "raw")
    os.makedirs(raw_dir, exist_ok=True)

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

    entries = reader.read_central_directory()

    readme_entry = next((e for e in entries if e["name"] == "_readme_and_license.txt"), None)
    if readme_entry is None:
        raise RuntimeError("_readme_and_license.txt not found inside Part 2 ZIP")
    readme_bytes, readme_range_info = reader.extract_member(readme_entry)
    readme_path = os.path.join(out_dir, "part2_internal_readme.txt")
    with open(readme_path, "wb") as f:
        f.write(readme_bytes)
    readme_licenses = parse_readme_licenses(readme_bytes.decode("utf-8", errors="replace"))

    selected = select_candidates(entries, readme_licenses, n_recordings=n_recordings)
    split_map = assign_recording_splits(selected, n_val=1, n_test=1)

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
            local_path,
            window_s=window_s,
            max_excerpts=excerpts_per_recording,
            min_rms_dbfs=min_rms_dbfs,
            max_peak_dbfs=DEFAULT_MAX_PEAK_DBFS,
        )
        split = split_map[rec["freesound_id"]]

        rec_entry = {
            "freesound_id": rec["freesound_id"],
            "freesound_url": rec["freesound_url"],
            "freesound_license": rec["freesound_license"],
            "freesound_license_url": CC0_LICENSE_URL,
            "zenodo_record_id": ZENODO_PART2_ID,
            "zenodo_doi": ZENODO_PART2_DOI,
            "zenodo_record_license": part2_meta.get("metadata", {}).get("license", {}).get("id"),
            "zenodo_record_license_url": ZENODO_PART2_LICENSE_URL,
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
        "schema_version": "forest_curation_v2",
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
            "freesound_cc0_license_url": CC0_LICENSE_URL,
            "zenodo_part1_id": ZENODO_PART1_ID,
            "zenodo_part1_doi": ZENODO_PART1_DOI,
            "zenodo_part1_license": "cc-zero",
            "zenodo_part2_id": ZENODO_PART2_ID,
            "zenodo_part2_doi": ZENODO_PART2_DOI,
            "zenodo_part2_url": f"https://zenodo.org/records/{ZENODO_PART2_ID}",
            "zenodo_part2_license": part2_meta.get("metadata", {}).get("license", {}).get("id"),
            "zenodo_part2_license_url": ZENODO_PART2_LICENSE_URL,
            "zenodo_part2_attribution": build_part2_attribution_block(),
            "zenodo_part2_zip_name": ZENODO_PART2_ZIP_NAME,
            "zenodo_part2_zip_size_bytes": total_zip_size,
            "zenodo_part2_zip_checksum": zip_file_meta.get("checksum"),
            "part2_internal_readme_crc32": readme_range_info["crc32_verified"],
            "part2_internal_readme_sha256": readme_range_info["sha256"],
            "license_discrepancy_note": (
                "Zenodo Part 1 (18909809) metadata declares cc-zero, whereas Zenodo Part 2 "
                "(18911328) metadata declares cc-by-4.0 even though its README.txt and internal "
                "_readme_and_license.txt declare every sound Creative Commons 0 (CC0 1.0). "
                "Full CC BY 4.0 attribution (Luigi Marino, Peter Batchelor, Anna Xambó Sedó; "
                "DOI 10.5281/zenodo.18911328; https://creativecommons.org/licenses/by/4.0/) is "
                "preserved alongside per-file CC0 1.0 evidence."
            ),
        },
        "selection_criteria": {
            "window_s": window_s,
            "min_rms_dbfs": min_rms_dbfs,
            "max_peak_dbfs": DEFAULT_MAX_PEAK_DBFS,
            "require_zero_clipped_samples": True,
            "fallback_to_clipped_disabled": True,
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

    validate_manifest_invariants(manifest, check_disk=True, strict_attribution=True)

    manifest_path = os.path.join(out_dir, "forest_manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"Curation complete: {manifest_path}")
    print(f"  Recordings curated : {len(manifest_recordings)} (split: {manifest['split_summary']})")
    print(f"  HTTP 206 downloaded: {manifest['download_budget']['http_range_mb_downloaded']} MB")
    print(f"  Audition status    : UNVERIFIED_UNHEARD ({len(audition_queue)} priority clips queued)")
    return manifest_path


def _make_fake_zip_blob(member_name: str, payload: bytes, lh_name: Optional[str] = None) -> Tuple[bytes, Dict[str, Any]]:
    """Build a minimal in-memory ZIP local-header + DEFLATE member for offline tests."""
    comp_obj = zlib.compressobj(level=6, method=zlib.DEFLATED, wbits=-zlib.MAX_WBITS)
    comp = comp_obj.compress(payload) + comp_obj.flush()
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    lh_fname = (lh_name if lh_name is not None else member_name).encode("utf-8")
    lh = struct.pack(
        "<4sHHHHHIIIHH",
        b"PK\x03\x04",
        20,
        0,
        8,
        0,
        0,
        crc,
        len(comp),
        len(payload),
        len(lh_fname),
        0,
    )
    blob = lh + lh_fname + comp
    entry = {
        "name": member_name,
        "method": 8,
        "crc32": f"{crc:08x}",
        "compressed_size": len(comp),
        "uncompressed_size": len(payload),
        "local_header_offset": 0,
    }
    return blob, entry


def _make_range_opener(blob: bytes, bad_content_range: Optional[str] = None):
    """Create a mock urllib opener serving strict HTTP 206 ranges from `blob`."""
    class FakeResp206:
        def __init__(self, data: bytes, cr: str):
            self.status = 206
            self._data = data
            self.headers = {"Content-Range": cr}
        def read(self, n=-1):
            return self._data if n < 0 else self._data[:n]
        def close(self):
            pass

    def opener(req, timeout=10):
        rng = req.get_header("Range")
        m = re.match(r"^bytes=(\d+)-(\d+)$", rng)
        s, e = int(m.group(1)), int(m.group(2))
        cr = bad_content_range if bad_content_range is not None else f"bytes {s}-{e}/{len(blob)}"
        return FakeResp206(blob[s : e + 1], cr)

    return opener


def run_self_test() -> int:
    """Comprehensive offline self-test (no network required)."""
    print("Running curate_forest.py offline self-test...")
    checks = 0

    # 1. HTTP 200 must abort immediately without reading body
    class FakeResp200:
        status = 200
        headers = {}
        def read(self, n=-1):
            raise AssertionError("read() must not be called on HTTP 200!")
        def close(self):
            pass

    reader_200 = HttpRangeZipReader(
        url="https://example.invalid/huge.zip",
        total_size=20_000_000_000,
        opener=lambda req, timeout=10: FakeResp200(),
    )
    caught = False
    try:
        reader_200.fetch_range(0, 63)
    except HttpRangeError as exc:
        caught = "HTTP 200" in str(exc)
    assert caught, "Expected HttpRangeError on HTTP 200"
    checks += 1

    # 2. Exact Content-Range mismatch must abort
    blob, entry = _make_fake_zip_blob("test.wav", b"hello forest audio " * 20)
    reader_bad_cr = HttpRangeZipReader(
        url="https://example.invalid/z.zip",
        total_size=len(blob),
        opener=_make_range_opener(blob, bad_content_range=f"bytes 0-10/{len(blob)}"),
    )
    caught = False
    try:
        reader_bad_cr.fetch_range(0, 29)
    except HttpRangeError as exc:
        caught = "Content-Range mismatch" in str(exc)
    assert caught, "Expected HttpRangeError on Content-Range mismatch"
    checks += 1

    # 3. Single-file cap AND cumulative total byte budget enforcement
    reader_budget = HttpRangeZipReader(
        url="https://example.invalid/z.zip",
        total_size=len(blob),
        max_file_bytes=20,
        max_total_bytes=30,
        opener=_make_range_opener(blob),
    )
    caught_file = False
    try:
        reader_budget.fetch_range(0, 24)  # 25 bytes > max_file_bytes=20
    except HttpRangeError as exc:
        caught_file = "max_file_bytes" in str(exc)
    assert caught_file, "Expected max_file_bytes rejection"

    _ = reader_budget.fetch_range(0, 19)  # 20 bytes OK
    caught_cum = False
    try:
        reader_budget.fetch_range(20, 34)  # +15 = 35 > max_total_bytes=30
    except HttpRangeError as exc:
        caught_cum = "max_total_bytes" in str(exc)
    assert caught_cum, "Expected cumulative max_total_bytes rejection"
    checks += 1

    # 4. Embedded local-header filename mismatch must be rejected
    bad_name_blob, bad_name_entry = _make_fake_zip_blob("expected.wav", b"abc" * 50, lh_name="evil.wav")
    reader_bad_name = HttpRangeZipReader(
        url="https://example.invalid/z.zip",
        total_size=len(bad_name_blob),
        opener=_make_range_opener(bad_name_blob),
    )
    caught = False
    try:
        reader_bad_name.extract_member(bad_name_entry)
    except HttpRangeError as exc:
        caught = "Local header filename mismatch" in str(exc)
    assert caught, "Expected local header filename mismatch rejection"
    checks += 1

    # 5. Zip-bomb bounded decompression guard (forged small usize)
    bomb_blob, bomb_entry = _make_fake_zip_blob("bomb.wav", b"A" * 50000)
    bomb_entry_forged = dict(bomb_entry)
    bomb_entry_forged["uncompressed_size"] = 100  # forged small usize
    reader_bomb = HttpRangeZipReader(
        url="https://example.invalid/z.zip",
        total_size=len(bomb_blob),
        max_uncompressed_bytes=4096,
        opener=_make_range_opener(bomb_blob),
    )
    caught = False
    try:
        reader_bomb.extract_member(bomb_entry_forged)
    except HttpRangeError as exc:
        caught = "Zip-bomb" in str(exc)
    assert caught, "Expected zip-bomb bounded decompression rejection"
    checks += 1

    # 6. CRC-32 mismatch rejection
    crc_blob, crc_entry = _make_fake_zip_blob("crc.wav", b"forest wind test" * 10)
    crc_entry_bad = dict(crc_entry)
    crc_entry_bad["crc32"] = "deadbeef"
    reader_crc = HttpRangeZipReader(
        url="https://example.invalid/z.zip",
        total_size=len(crc_blob),
        opener=_make_range_opener(crc_blob),
    )
    caught = False
    try:
        reader_crc.extract_member(crc_entry_bad)
    except HttpRangeError as exc:
        caught = "CRC-32 mismatch" in str(exc)
    assert caught, "Expected CRC-32 mismatch rejection"
    checks += 1

    # 7. Clipped-window refusal on original stereo channels (one channel clipped, other zero)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        clipped_wav = tf.name
    try:
        sr = 8000
        # 20 seconds stereo: L=+32767 (clipped), R=0 (mono downmix would be 0.5 / -6 dBFS!)
        stereo = np.zeros((sr * 20, 2), dtype=np.int16)
        stereo[:, 0] = 32767
        with wave.open(clipped_wav, "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(stereo.tobytes())
        caught = False
        try:
            analyze_wav_excerpts(clipped_wav, window_s=10.0, max_excerpts=1)
        except RuntimeError as exc:
            caught = "Insufficient qualifying non-clipped excerpts" in str(exc)
        assert caught, "Expected RuntimeError refusing stereo-one-channel-clipped windows"
    finally:
        if os.path.exists(clipped_wav):
            os.remove(clipped_wav)
    checks += 1

    # 7b. Resolved samefile / symlink alias guard prevents overwriting existing manifest
    with tempfile.TemporaryDirectory() as td:
        orig_p = os.path.join(td, "orig.json")
        link_p = os.path.join(td, "alias.json")
        with open(orig_p, "w") as f:
            f.write("{}")
        os.symlink(orig_p, link_p)
        caught_alias = False
        try:
            _guard_no_overwrite(link_p, source_path=orig_p)
        except ValueError as exc:
            caught_alias = "alias" in str(exc) or "samefile" in str(exc)
        assert caught_alias, "Expected symlink alias rejection in _guard_no_overwrite"
    checks += 1

    # 8. Candidate selection + recording-level split + manifest validation (no swallowed assertions!)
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
    assert "100" not in chosen_ids and "101" not in chosen_ids
    assert len({c["date"] for c in chosen}) == 6

    splits = assign_recording_splits(chosen, n_val=1, n_test=1)
    valid_manifest = {
        "schema_version": "forest_curation_v2",
        "sources": {"zenodo_part2_attribution": build_part2_attribution_block()},
        "selection_criteria": {"min_rms_dbfs": DEFAULT_MIN_RMS_DBFS},
        "split_summary": {
            sp: [c["freesound_id"] for c in chosen if splits[c["freesound_id"]] == sp]
            for sp in ("train", "val", "test")
        },
        "recordings": [
            {
                "freesound_id": c["freesound_id"],
                "freesound_license": c["freesound_license"],
                "freesound_license_url": CC0_LICENSE_URL,
                "zenodo_record_id": ZENODO_PART2_ID,
                "zenodo_record_license": ZENODO_PART2_LICENSE_ID,
                "zenodo_record_license_url": ZENODO_PART2_LICENSE_URL,
                "crc32": c["crc32"],
                "date": c["date"],
                "split": splits[c["freesound_id"]],
                "original_sha256": hashlib.sha256(c["freesound_id"].encode()).hexdigest(),
                "uncompressed_size": 1000,
                "local_path": "/nonexistent",
                "audio_metadata": {
                    "sample_rate_hz": 44100,
                    "channels": 2,
                    "sample_width_bytes": 2,
                    "duration_s": 300.0,
                },
                "excerpts": [
                    {"start_s": 0.0, "end_s": 10.0, "rms_dbfs": -45.0, "clipped_samples": 0, "peak_dbfs": -10.0, "audition_status": "UNVERIFIED_UNHEARD"},
                    {"start_s": 20.0, "end_s": 30.0, "rms_dbfs": -50.0, "clipped_samples": 0, "peak_dbfs": -10.0, "audition_status": "UNVERIFIED_UNHEARD"},
                ],
            }
            for c in chosen
        ],
    }
    validate_manifest_invariants(valid_manifest, check_disk=False, strict_attribution=True)
    checks += 1

    # 9. Negative manifest mutation tests (strict v2: split_summary, crc32, licenses/URLs,
    #    finite bounds/rms & floor, audio_metadata, overlap)
    def assert_manifest_fails(mutator, expected_substr: str):
        m = json.loads(json.dumps(valid_manifest))
        mutator(m)
        err_msg = None
        try:
            validate_manifest_invariants(m, check_disk=False, strict_attribution=True)
        except ManifestValidationError as exc:
            err_msg = str(exc)
        assert err_msg is not None and expected_substr in err_msg, (
            f"Expected ManifestValidationError containing {expected_substr!r}, got {err_msg!r}"
        )

    assert_manifest_fails(
        lambda m: m["recordings"][-1].__setitem__("original_sha256", m["recordings"][0]["original_sha256"]),
        "SHA-256 overlap",
    )
    assert_manifest_fails(
        lambda m: m.pop("split_summary"),
        "Missing required split_summary",
    )
    assert_manifest_fails(
        lambda m: m["split_summary"]["test"].append("999999"),
        "split_summary['test'] mismatch",
    )
    assert_manifest_fails(
        lambda m: m["recordings"][0].pop("crc32"),
        "Missing or invalid crc32",
    )
    assert_manifest_fails(
        lambda m: m["recordings"][0]["excerpts"][-1].__setitem__("end_s", 350.0),
        "exceeds WAV duration",
    )
    assert_manifest_fails(
        lambda m: m["recordings"][0]["excerpts"][0].__setitem__("start_s", float("nan")),
        "Non-finite excerpt bounds",
    )
    assert_manifest_fails(
        lambda m: m["recordings"][0]["excerpts"][0].__setitem__("rms_dbfs", float("nan")),
        "Non-finite rms_dbfs",
    )
    assert_manifest_fails(
        lambda m: m["recordings"][0]["excerpts"][0].__setitem__("rms_dbfs", -70.0),
        "below floor",
    )
    assert_manifest_fails(
        lambda m: m["recordings"][0]["audio_metadata"].__setitem__("sample_rate_hz", 0),
        "Invalid audio_metadata",
    )
    assert_manifest_fails(
        lambda m: [r.__setitem__("split", "train") for r in m["recordings"]],
        "Missing or empty required split",
    )
    assert_manifest_fails(
        lambda m: m["recordings"][0].__setitem__("zenodo_record_license", "cc-zero"),
        "Expected Part 2 zenodo_record_license='cc-by-4.0'",
    )
    assert_manifest_fails(
        lambda m: m["recordings"][0].__setitem__("zenodo_record_license_url", "https://example.invalid"),
        "Missing or wrong zenodo_record_license_url",
    )
    assert_manifest_fails(
        lambda m: m["sources"]["zenodo_part2_attribution"].__setitem__("doi_url", "https://example.invalid"),
        "Invalid DOI or DOI URL",
    )
    checks += 1

    print(f"PASS: curate_forest.py offline self-test ({checks}/{checks} checks passed)")
    return 0


def main():
    parser = argparse.ArgumentParser(
        description="Curate Sensing the Forest (Pack 42937 / Zenodo 18911328) candidates via HTTP 206"
    )
    parser.add_argument("--self-test", action="store_true", help="Run offline unit self-test and exit")
    parser.add_argument(
        "--verify-manifest",
        default=None,
        help="Verify an existing manifest against audio files on disk",
    )
    parser.add_argument(
        "--strict-attribution",
        action="store_true",
        help="Fail --verify-manifest if v2 CC BY 4.0 attribution block is missing",
    )
    parser.add_argument(
        "--emit-reviewed-manifest",
        default=None,
        help="Build a reviewed v2 manifest from an existing manifest + local WAVs (no downloads)",
    )
    parser.add_argument(
        "--reviewed-output",
        default="/tmp/opencode/forest-ddsp-data/forest_manifest_reviewed.json",
        help="Output path for --emit-reviewed-manifest (must differ from input)",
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
    parser.add_argument(
        "--min-rms-dbfs",
        type=float,
        default=DEFAULT_MIN_RMS_DBFS,
        help=f"Minimum excerpt RMS in dBFS (default: {DEFAULT_MIN_RMS_DBFS})",
    )
    args = parser.parse_args()

    if args.self_test:
        sys.exit(run_self_test())

    if args.emit_reviewed_manifest:
        emit_reviewed_manifest(args.emit_reviewed_manifest, args.reviewed_output)
        sys.exit(0)

    if args.verify_manifest:
        with open(args.verify_manifest) as f:
            manifest = json.load(f)
        warns = validate_manifest_invariants(
            manifest, check_disk=True, strict_attribution=args.strict_attribution
        )
        for w in warns:
            print(f"WARN: {w}")
        print(
            f"PASS: verified {len(manifest['recordings'])} recordings in {args.verify_manifest} "
            f"(schema={manifest.get('schema_version')}, splits={manifest.get('split_summary')}, "
            f"checks=3-splits+split_summary+bounds_vs_wav+licenses+crc32+sha256+zero_overlap)"
        )
        sys.exit(0)

    run_curation(
        out_dir=args.out_dir,
        n_recordings=args.n_recordings,
        max_total_mb=args.max_total_mb,
        max_file_mb=args.max_file_mb,
        window_s=args.window_s,
        excerpts_per_recording=args.excerpts_per_recording,
        min_rms_dbfs=args.min_rms_dbfs,
    )


if __name__ == "__main__":
    main()
