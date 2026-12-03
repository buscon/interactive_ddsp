"""Portable Paired Take v1 contract, offline validation, and alignment.

This module implements the ``paired_take_v1`` interchange contract and offline
alignment to a ``[frames, channels]`` grid with explicit sample bounds,
per-frame validity masks, and source provenance.

Scope note: Output bundles produced here are portable intermediate artifacts
(``portable_paired_take_aligned_v1_not_sentire_trainer_ready``), NOT
trainer-ready Sentire datasets.
"""
from __future__ import annotations

import bisect
import csv
import hashlib
import json
import math
import re
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

SCHEMA_VERSION = "paired_take_v1"
ALIGNED_SCHEMA_VERSION = "paired_take_aligned_v1"
DATASET_ROLE = "portable_paired_take_aligned_v1_not_sentire_trainer_ready"
SUPPORTED_PROFILE = "mono_48k_100hz_v1"
SAMPLE_RATE_HZ = 48000
FRAME_RATE_HZ = 100
BLOCK_SIZE_SAMPLES = 480

_TAKE_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_TIME_EPS = 1e-12


class PairedTakeError(Exception):
    """Base error for paired-take operations."""


class PairedTakeValidationError(PairedTakeError):
    """Raised when a paired take manifest, audio, control log, or clock fails validation."""


@dataclass(frozen=True)
class ChannelSpec:
    name: str
    osc_address: str
    osc_arg_index: int
    unit: str
    semantics: str
    initial_value: float | None
    column: str


@dataclass(frozen=True)
class ClockFit:
    mode: str
    slope: float
    intercept_s: float
    verification_residual_s: float | None
    max_verification_residual_s: float | None
    anchor_audio_min_s: float | None
    anchor_audio_max_s: float | None


@dataclass(frozen=True)
class PairedTakeManifest:
    manifest_path: Path
    take_root: Path
    schema_version: str
    take_id: str
    profile: str
    audio_relpath: str
    audio_path: Path
    controls_relpath: str
    controls_path: Path
    controls_format: str
    timestamp_column: str
    timestamp_unit: str
    timestamp_origin: str
    timestamp_meaning: str
    same_time_policy: str
    unrepresentable_event_policy: str
    max_gap_s: float | None
    channels: tuple[ChannelSpec, ...]
    clock: ClockFit
    partial_frame_policy: str
    window_s: tuple[float, float] | None
    require_full_coverage: bool
    reject_gaps: bool


def _is_finite_number(val: Any) -> bool:
    if isinstance(val, bool):
        return False
    if not isinstance(val, (int, float)):
        return False
    return math.isfinite(float(val))


def _require_nonempty_str(val: Any, field: str) -> str:
    if not isinstance(val, str) or not val.strip():
        raise PairedTakeValidationError(f"Field '{field}' must be a non-empty string.")
    return val.strip()


def _parse_finite_float(raw: Any, context: str) -> float:
    if isinstance(raw, bool):
        raise PairedTakeValidationError(f"{context}: boolean is not a valid finite float.")
    try:
        v = float(raw)
    except (TypeError, ValueError) as exc:
        raise PairedTakeValidationError(f"{context}: invalid float value {raw!r}.") from exc
    if not math.isfinite(v):
        raise PairedTakeValidationError(f"{context}: non-finite value {raw!r} is not allowed.")
    return v


def _resolve_safe_subpath(root: Path, relpath: str, field: str) -> Path:
    rel_str = _require_nonempty_str(relpath, field)
    p = Path(rel_str)
    if p.is_absolute():
        raise PairedTakeValidationError(
            f"Field '{field}' must be a relative path inside take root, got absolute path {rel_str!r}."
        )
    if ".." in p.parts:
        raise PairedTakeValidationError(
            f"Field '{field}' must not contain path traversal ('..'): {rel_str!r}."
        )
    root_resolved = root.resolve()
    target_resolved = (root_resolved / p).resolve()
    try:
        target_resolved.relative_to(root_resolved)
    except ValueError as exc:
        raise PairedTakeValidationError(
            f"Field '{field}' escapes take root directory: {rel_str!r}."
        ) from exc
    if not target_resolved.is_file():
        raise PairedTakeValidationError(f"Field '{field}' file not found: {target_resolved}")
    return target_resolved


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _unit_scale_to_seconds(unit: str) -> float:
    if unit == "seconds":
        return 1.0
    if unit == "milliseconds":
        return 1e-3
    raise PairedTakeValidationError(
        f"Unsupported controls.timestamp_unit {unit!r}; expected 'seconds' or 'milliseconds'."
    )


def _validate_clock(clock_cfg: Any, ts_unit: str) -> ClockFit:
    if not isinstance(clock_cfg, dict):
        raise PairedTakeValidationError("Manifest 'clock' section must be a mapping.")
    mode = _require_nonempty_str(clock_cfg.get("mode"), "clock.mode")
    scale = _unit_scale_to_seconds(ts_unit)

    if mode == "shared_clock":
        if "offset_s" not in clock_cfg or not _is_finite_number(clock_cfg["offset_s"]):
            raise PairedTakeValidationError("shared_clock requires finite numeric 'clock.offset_s'.")
        return ClockFit(
            mode=mode,
            slope=1.0,
            intercept_s=float(clock_cfg["offset_s"]),
            verification_residual_s=None,
            max_verification_residual_s=None,
            anchor_audio_min_s=None,
            anchor_audio_max_s=None,
        )

    if mode == "independent_clocks":
        anchors_raw = clock_cfg.get("fit_anchors")
        if not isinstance(anchors_raw, list) or len(anchors_raw) < 2:
            raise PairedTakeValidationError(
                "independent_clocks requires 'clock.fit_anchors' with at least 2 anchor points."
            )
        verif_raw = clock_cfg.get("verification_marker")
        if not isinstance(verif_raw, dict):
            raise PairedTakeValidationError(
                "independent_clocks requires a separate 'clock.verification_marker' object."
            )
        max_res = clock_cfg.get("max_verification_residual_s")
        if not _is_finite_number(max_res) or float(max_res) <= 0.0:
            raise PairedTakeValidationError(
                "independent_clocks requires positive finite 'clock.max_verification_residual_s'."
            )
        max_res_f = float(max_res)

        ctrl_s_list: list[float] = []
        audio_s_list: list[float] = []
        for idx, item in enumerate(anchors_raw):
            if not isinstance(item, dict):
                raise PairedTakeValidationError(f"clock.fit_anchors[{idx}] must be a mapping.")
            ct = _parse_finite_float(item.get("control_time"), f"clock.fit_anchors[{idx}].control_time") * scale
            at = _parse_finite_float(item.get("audio_time_s"), f"clock.fit_anchors[{idx}].audio_time_s")
            ctrl_s_list.append(ct)
            audio_s_list.append(at)

        verif_ct = _parse_finite_float(verif_raw.get("control_time"), "clock.verification_marker.control_time") * scale
        verif_at = _parse_finite_float(verif_raw.get("audio_time_s"), "clock.verification_marker.audio_time_s")

        # Verification marker must be separate from every fit anchor
        for idx, (ct, at) in enumerate(zip(ctrl_s_list, audio_s_list)):
            if abs(verif_ct - ct) <= _TIME_EPS and abs(verif_at - at) <= _TIME_EPS:
                raise PairedTakeValidationError(
                    f"clock.verification_marker duplicates fit_anchors[{idx}]; must be a held-out marker."
                )

        x = np.asarray(ctrl_s_list, dtype=np.float64)
        y = np.asarray(audio_s_list, dtype=np.float64)
        x_mean = float(x.mean())
        y_mean = float(y.mean())
        denom = float(np.sum((x - x_mean) ** 2))
        if denom <= 1e-18:
            raise PairedTakeValidationError(
                "clock.fit_anchors must have at least 2 distinct control_time values."
            )
        slope = float(np.sum((x - x_mean) * (y - y_mean)) / denom)
        intercept = float(y_mean - slope * x_mean)
        if not math.isfinite(slope) or not math.isfinite(intercept) or slope <= 0.0:
            raise PairedTakeValidationError(
                f"Fitted independent_clocks slope must be finite and > 0, got slope={slope!r}."
            )

        pred_verif_at = slope * verif_ct + intercept
        residual = abs(pred_verif_at - verif_at)
        if residual > max_res_f:
            raise PairedTakeValidationError(
                f"independent_clocks verification residual {residual:.6f}s exceeds "
                f"max_verification_residual_s={max_res_f:.6f}s."
            )

        return ClockFit(
            mode=mode,
            slope=slope,
            intercept_s=intercept,
            verification_residual_s=residual,
            max_verification_residual_s=max_res_f,
            anchor_audio_min_s=float(y.min()),
            anchor_audio_max_s=float(y.max()),
        )

    raise PairedTakeValidationError(
        f"Unsupported clock.mode {mode!r}; expected 'shared_clock' or 'independent_clocks'."
    )


def load_paired_take_manifest(manifest_path: str | Path) -> PairedTakeManifest:
    """Load and validate a paired_take_v1 manifest (YAML or JSON)."""
    mpath = Path(manifest_path).resolve()
    if not mpath.is_file():
        raise PairedTakeValidationError(f"Manifest file not found: {mpath}")
    try:
        raw_text = mpath.read_text(encoding="utf-8")
        if mpath.suffix.lower() == ".json":
            cfg = json.loads(raw_text)
        else:
            cfg = yaml.safe_load(raw_text)
    except Exception as exc:
        raise PairedTakeValidationError(f"Failed to parse manifest {mpath}: {exc}") from exc

    if not isinstance(cfg, dict):
        raise PairedTakeValidationError("Manifest root must be a YAML/JSON mapping.")

    schema_version = _require_nonempty_str(cfg.get("schema_version"), "schema_version")
    if schema_version != SCHEMA_VERSION:
        raise PairedTakeValidationError(
            f"Unsupported schema_version {schema_version!r}; expected {SCHEMA_VERSION!r}."
        )

    take_id = _require_nonempty_str(cfg.get("take_id"), "take_id")
    if take_id in (".", "..") or not _TAKE_ID_RE.match(take_id):
        raise PairedTakeValidationError(
            f"Invalid take_id {take_id!r}; must match ^[A-Za-z0-9._-]+$ and not be '.' or '..'."
        )

    profile = _require_nonempty_str(cfg.get("profile"), "profile")
    if profile != SUPPORTED_PROFILE:
        raise PairedTakeValidationError(
            f"Unsupported profile {profile!r}; expected {SUPPORTED_PROFILE!r}."
        )

    take_root = mpath.parent
    audio_cfg = cfg.get("audio")
    if not isinstance(audio_cfg, dict):
        raise PairedTakeValidationError("Manifest 'audio' section must be a mapping.")
    audio_relpath = _require_nonempty_str(audio_cfg.get("path"), "audio.path")
    audio_path = _resolve_safe_subpath(take_root, audio_relpath, "audio.path")

    ctrl_cfg = cfg.get("controls")
    if not isinstance(ctrl_cfg, dict):
        raise PairedTakeValidationError("Manifest 'controls' section must be a mapping.")
    controls_relpath = _require_nonempty_str(ctrl_cfg.get("path"), "controls.path")
    controls_path = _resolve_safe_subpath(take_root, controls_relpath, "controls.path")
    controls_format = _require_nonempty_str(ctrl_cfg.get("format"), "controls.format")
    if controls_format not in ("sparse_event_csv", "wide_periodic_csv"):
        raise PairedTakeValidationError(
            f"Unsupported controls.format {controls_format!r}; "
            "expected 'sparse_event_csv' or 'wide_periodic_csv'."
        )
    timestamp_column = _require_nonempty_str(
        ctrl_cfg.get("timestamp_column", "timestamp"), "controls.timestamp_column"
    )
    timestamp_unit = _require_nonempty_str(ctrl_cfg.get("timestamp_unit"), "controls.timestamp_unit")
    _unit_scale_to_seconds(timestamp_unit)
    timestamp_origin = _require_nonempty_str(ctrl_cfg.get("timestamp_origin"), "controls.timestamp_origin")
    timestamp_meaning = _require_nonempty_str(ctrl_cfg.get("timestamp_meaning"), "controls.timestamp_meaning")

    same_time_policy = _require_nonempty_str(
        ctrl_cfg.get("same_time_policy", "last_wins"), "controls.same_time_policy"
    )
    if same_time_policy not in ("last_wins", "reject"):
        raise PairedTakeValidationError(
            f"Unsupported controls.same_time_policy {same_time_policy!r}; expected 'last_wins' or 'reject'."
        )

    unrep_policy = _require_nonempty_str(
        ctrl_cfg.get("unrepresentable_event_policy", "reject"),
        "controls.unrepresentable_event_policy",
    )
    if unrep_policy != "reject":
        raise PairedTakeValidationError(
            f"Unsupported controls.unrepresentable_event_policy {unrep_policy!r}; "
            "only 'reject' is supported in paired_take_v1."
        )

    max_gap_raw = ctrl_cfg.get("max_gap_s", None)
    if max_gap_raw is None:
        max_gap_s = None
    elif _is_finite_number(max_gap_raw) and float(max_gap_raw) > 0.0:
        max_gap_s = float(max_gap_raw)
    else:
        raise PairedTakeValidationError("controls.max_gap_s must be null or a positive finite float.")

    # Channels
    channels_raw = cfg.get("channels")
    if not isinstance(channels_raw, list) or len(channels_raw) == 0:
        raise PairedTakeValidationError("Manifest 'channels' must be a non-empty list.")
    seen_names: set[str] = set()
    seen_osc: set[tuple[str, int]] = set()
    channels: list[ChannelSpec] = []
    for idx, ch in enumerate(channels_raw):
        if not isinstance(ch, dict):
            raise PairedTakeValidationError(f"channels[{idx}] must be a mapping.")
        name = _require_nonempty_str(ch.get("name"), f"channels[{idx}].name")
        if name in seen_names:
            raise PairedTakeValidationError(f"Duplicate channel name {name!r}.")
        seen_names.add(name)

        osc_addr = _require_nonempty_str(ch.get("osc_address"), f"channels[{idx}].osc_address")
        if not osc_addr.startswith("/") or len(osc_addr) < 2:
            raise PairedTakeValidationError(
                f"channels[{idx}].osc_address must start with '/' and be non-empty, got {osc_addr!r}."
            )
        osc_idx_raw = ch.get("osc_arg_index")
        if isinstance(osc_idx_raw, bool) or not isinstance(osc_idx_raw, int) or osc_idx_raw < 0:
            raise PairedTakeValidationError(
                f"channels[{idx}].osc_arg_index must be a non-negative integer, got {osc_idx_raw!r}."
            )
        if (osc_addr, osc_idx_raw) in seen_osc:
            raise PairedTakeValidationError(
                f"Duplicate OSC mapping ({osc_addr!r}, {osc_idx_raw}) in channels[{idx}]."
            )
        seen_osc.add((osc_addr, osc_idx_raw))

        unit = _require_nonempty_str(ch.get("unit"), f"channels[{idx}].unit")
        semantics = _require_nonempty_str(ch.get("semantics"), f"channels[{idx}].semantics")
        if semantics == "trigger":
            raise PairedTakeValidationError(
                f"channels[{idx}] ({name!r}) declares trigger semantics, which cannot be "
                "represented on a ZOH state grid and is rejected by paired_take_v1."
            )
        if semantics != "state":
            raise PairedTakeValidationError(
                f"channels[{idx}].semantics must be 'state', got {semantics!r}."
            )

        if "initial_value" not in ch:
            raise PairedTakeValidationError(
                f"channels[{idx}] ({name!r}) must explicitly declare 'initial_value' (finite float or null)."
            )
        init_raw = ch["initial_value"]
        if init_raw is None:
            init_val = None
        elif _is_finite_number(init_raw):
            init_val = float(init_raw)
        else:
            raise PairedTakeValidationError(
                f"channels[{idx}].initial_value must be null or a finite number, got {init_raw!r}."
            )

        col = _require_nonempty_str(ch.get("column", name), f"channels[{idx}].column")
        channels.append(
            ChannelSpec(
                name=name,
                osc_address=osc_addr,
                osc_arg_index=osc_idx_raw,
                unit=unit,
                semantics=semantics,
                initial_value=init_val,
                column=col,
            )
        )

    clock_fit = _validate_clock(cfg.get("clock"), timestamp_unit)

    align_cfg = cfg.get("alignment")
    if not isinstance(align_cfg, dict):
        raise PairedTakeValidationError("Manifest 'alignment' section must be a mapping.")
    partial_policy = _require_nonempty_str(
        align_cfg.get("partial_frame_policy"), "alignment.partial_frame_policy"
    )
    if partial_policy not in ("reject", "drop_trailing_partial"):
        raise PairedTakeValidationError(
            f"Unsupported alignment.partial_frame_policy {partial_policy!r}; "
            "expected 'reject' or 'drop_trailing_partial'."
        )
    window_raw = align_cfg.get("window_s", None)
    window_s: tuple[float, float] | None
    if window_raw is None:
        window_s = None
    elif (
        isinstance(window_raw, list)
        and len(window_raw) == 2
        and _is_finite_number(window_raw[0])
        and _is_finite_number(window_raw[1])
        and 0.0 <= float(window_raw[0]) < float(window_raw[1])
    ):
        window_s = (float(window_raw[0]), float(window_raw[1]))
    else:
        raise PairedTakeValidationError(
            "alignment.window_s must be null or [start_s, end_s] with 0 <= start_s < end_s."
        )

    req_full = align_cfg.get("require_full_coverage", False)
    rej_gaps = align_cfg.get("reject_gaps", False)
    if not isinstance(req_full, bool) or not isinstance(rej_gaps, bool):
        raise PairedTakeValidationError(
            "alignment.require_full_coverage and alignment.reject_gaps must be booleans."
        )

    return PairedTakeManifest(
        manifest_path=mpath,
        take_root=take_root,
        schema_version=schema_version,
        take_id=take_id,
        profile=profile,
        audio_relpath=audio_relpath,
        audio_path=audio_path,
        controls_relpath=controls_relpath,
        controls_path=controls_path,
        controls_format=controls_format,
        timestamp_column=timestamp_column,
        timestamp_unit=timestamp_unit,
        timestamp_origin=timestamp_origin,
        timestamp_meaning=timestamp_meaning,
        same_time_policy=same_time_policy,
        unrepresentable_event_policy=unrep_policy,
        max_gap_s=max_gap_s,
        channels=tuple(channels),
        clock=clock_fit,
        partial_frame_policy=partial_policy,
        window_s=window_s,
        require_full_coverage=req_full,
        reject_gaps=rej_gaps,
    )


def _inspect_audio_wav(audio_path: Path) -> tuple[int, int, int]:
    """Validate WAV header against mono_48k_100hz_v1 without hidden resampling."""
    try:
        with wave.open(str(audio_path), "rb") as wf:
            n_channels = wf.getnchannels()
            sample_rate = wf.getframerate()
            n_samples = wf.getnframes()
            comptype = wf.getcomptype()
            sampwidth = wf.getsampwidth()
    except wave.Error as exc:
        raise PairedTakeValidationError(f"Invalid or unsupported WAV file {audio_path}: {exc}") from exc

    if comptype != "NONE":
        raise PairedTakeValidationError(
            f"Compressed WAV ({comptype!r}) is not supported; require uncompressed PCM WAV."
        )
    if n_channels != 1:
        raise PairedTakeValidationError(
            f"Profile {SUPPORTED_PROFILE} requires mono audio (1 channel), got {n_channels} channels."
        )
    if sample_rate != SAMPLE_RATE_HZ:
        raise PairedTakeValidationError(
            f"Profile {SUPPORTED_PROFILE} requires {SAMPLE_RATE_HZ} Hz audio (no hidden resampling), "
            f"got {sample_rate} Hz."
        )
    if n_samples <= 0:
        raise PairedTakeValidationError(f"Audio file {audio_path} has 0 samples.")
    return n_samples, sample_rate, sampwidth


def _load_per_channel_events(
    manifest: PairedTakeManifest,
) -> tuple[list[list[tuple[float, float]]], list[int]]:
    """Parse control CSV into per-channel (audio_time_s, value) lists with ordering & same-time checks."""
    scale = _unit_scale_to_seconds(manifest.timestamp_unit)
    slope = manifest.clock.slope
    intercept = manifest.clock.intercept_s
    n_ch = len(manifest.channels)

    raw_events: list[list[tuple[float, float]]] = [[] for _ in range(n_ch)]
    same_time_overwrites = [0 for _ in range(n_ch)]

    with manifest.controls_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise PairedTakeValidationError(f"Control CSV {manifest.controls_path} is empty or has no header.")
        fields = set(reader.fieldnames)

        if manifest.controls_format == "sparse_event_csv":
            required = {manifest.timestamp_column, "osc_address", "osc_arg_index", "value"}
            missing = required - fields
            if missing:
                raise PairedTakeValidationError(
                    f"sparse_event_csv missing required columns: {sorted(missing)}"
                )
            osc_to_idx = {(c.osc_address, c.osc_arg_index): i for i, c in enumerate(manifest.channels)}

            for row_num, row in enumerate(reader, start=2):
                if None in row or any(v is None for v in row.values()):
                    raise PairedTakeValidationError(
                        f"Malformed CSV row {row_num} in {manifest.controls_path}."
                    )
                t_ctrl_s = _parse_finite_float(row[manifest.timestamp_column], f"row {row_num} timestamp") * scale
                addr = row["osc_address"].strip()
                try:
                    arg_idx = int(row["osc_arg_index"])
                except (TypeError, ValueError) as exc:
                    raise PairedTakeValidationError(
                        f"row {row_num}: invalid osc_arg_index {row['osc_arg_index']!r}."
                    ) from exc
                if (addr, arg_idx) not in osc_to_idx:
                    raise PairedTakeValidationError(
                        f"row {row_num}: undeclared OSC channel ({addr!r}, {arg_idx}) "
                        "cannot be silently dropped."
                    )
                val = _parse_finite_float(row["value"], f"row {row_num} value")
                ch_i = osc_to_idx[(addr, arg_idx)]
                t_audio = slope * t_ctrl_s + intercept
                _append_channel_event(
                    raw_events[ch_i],
                    same_time_overwrites,
                    ch_i,
                    t_audio,
                    val,
                    manifest.channels[ch_i].name,
                    manifest.same_time_policy,
                    row_num,
                )

        elif manifest.controls_format == "wide_periodic_csv":
            required = {manifest.timestamp_column} | {c.column for c in manifest.channels}
            missing = required - fields
            if missing:
                raise PairedTakeValidationError(
                    f"wide_periodic_csv missing required columns: {sorted(missing)}"
                )
            for row_num, row in enumerate(reader, start=2):
                if None in row or any(v is None for v in row.values()):
                    raise PairedTakeValidationError(
                        f"Malformed CSV row {row_num} in {manifest.controls_path}."
                    )
                t_ctrl_s = _parse_finite_float(row[manifest.timestamp_column], f"row {row_num} timestamp") * scale
                t_audio = slope * t_ctrl_s + intercept
                for ch_i, ch in enumerate(manifest.channels):
                    val = _parse_finite_float(row[ch.column], f"row {row_num} col {ch.column!r}")
                    _append_channel_event(
                        raw_events[ch_i],
                        same_time_overwrites,
                        ch_i,
                        t_audio,
                        val,
                        ch.name,
                        manifest.same_time_policy,
                        row_num,
                    )

    return raw_events, same_time_overwrites


def _append_channel_event(
    ch_events: list[tuple[float, float]],
    same_time_overwrites: list[int],
    ch_i: int,
    t_audio: float,
    val: float,
    ch_name: str,
    same_time_policy: str,
    row_num: int,
) -> None:
    if ch_events:
        prev_t, _ = ch_events[-1]
        if t_audio < prev_t - _TIME_EPS:
            raise PairedTakeValidationError(
                f"Channel {ch_name!r} has out-of-order timestamp at CSV row {row_num}: "
                f"{t_audio:.9f}s < previous {prev_t:.9f}s."
            )
        if abs(t_audio - prev_t) <= _TIME_EPS:
            if same_time_policy == "reject":
                raise PairedTakeValidationError(
                    f"Channel {ch_name!r} has duplicate timestamp {t_audio:.9f}s at CSV row {row_num} "
                    "(same_time_policy='reject')."
                )
            # Deterministic last-write-wins in CSV row order
            ch_events[-1] = (prev_t, val)
            same_time_overwrites[ch_i] += 1
            return
    ch_events.append((t_audio, val))


def align_paired_take(manifest: PairedTakeManifest) -> dict[str, Any]:
    """Validate audio + controls and align to the 100 Hz frame-start ZOH grid."""
    n_audio_samples, sr, sampwidth = _inspect_audio_wav(manifest.audio_path)
    audio_duration_s = n_audio_samples / float(sr)

    if manifest.window_s is None:
        start_sample = 0
        raw_end_sample = n_audio_samples
        win_start_s = 0.0
        win_end_s = audio_duration_s
    else:
        win_start_s, win_end_s = manifest.window_s
        start_sample = int(round(win_start_s * sr))
        raw_end_sample = int(round(win_end_s * sr))
        if start_sample < 0 or raw_end_sample > n_audio_samples or start_sample >= raw_end_sample:
            raise PairedTakeValidationError(
                f"alignment.window_s [{win_start_s}, {win_end_s}] is out of audio bounds [0, {audio_duration_s}]."
            )

    # Independent clocks must not extrapolate outside fit anchor audio span
    if manifest.clock.mode == "independent_clocks":
        amin = manifest.clock.anchor_audio_min_s
        amax = manifest.clock.anchor_audio_max_s
        assert amin is not None and amax is not None
        if win_start_s < amin - 1e-9 or win_end_s > amax + 1e-9:
            raise PairedTakeValidationError(
                f"Alignment window [{win_start_s:.6f}s, {win_end_s:.6f}s] extrapolates beyond "
                f"independent_clocks fit_anchors audio span [{amin:.6f}s, {amax:.6f}s]."
            )

    window_samples = raw_end_sample - start_sample
    rem = window_samples % BLOCK_SIZE_SAMPLES
    if rem != 0:
        if manifest.partial_frame_policy == "reject":
            raise PairedTakeValidationError(
                f"Audio window length ({window_samples} samples) is not divisible by block_size "
                f"({BLOCK_SIZE_SAMPLES}) under partial_frame_policy='reject' (trailing {rem} samples)."
            )
        dropped_trailing_samples = rem
    else:
        dropped_trailing_samples = 0

    n_frames = window_samples // BLOCK_SIZE_SAMPLES
    if n_frames <= 0:
        raise PairedTakeValidationError(
            f"Audio window ({window_samples} samples) is shorter than one frame ({BLOCK_SIZE_SAMPLES} samples)."
        )
    end_sample = start_sample + n_frames * BLOCK_SIZE_SAMPLES

    frame_times = (start_sample + np.arange(n_frames, dtype=np.int64) * BLOCK_SIZE_SAMPLES) / float(sr)
    frame_times_list = frame_times.tolist()

    per_ch_events, same_time_overwrites = _load_per_channel_events(manifest)
    n_channels = len(manifest.channels)

    # Reject unrepresentable off-grid sub-frame state transitions (distinct timestamps with
    # different values whose earlier state is overwritten before the next frame sample point).
    for ch_i, ch in enumerate(manifest.channels):
        evs = per_ch_events[ch_i]
        for idx in range(len(evs) - 1):
            t_a, v_a = evs[idx]
            t_b, v_b = evs[idx + 1]
            if v_a == v_b:
                continue
            # First frame k with frame_times[k] >= t_a - eps
            k_next = bisect.bisect_left(frame_times_list, t_a - _TIME_EPS)
            if k_next < n_frames and t_b <= frame_times_list[k_next] + _TIME_EPS:
                raise PairedTakeValidationError(
                    f"Unrepresentable off-grid event on channel {ch.name!r}: value {v_a} at "
                    f"t={t_a:.6f}s is overwritten by {v_b} at t={t_b:.6f}s before frame {k_next} "
                    f"(t={frame_times_list[k_next]:.6f}s)."
                )

    controls = np.full((n_frames, n_channels), np.nan, dtype=np.float32)
    valid_mask = np.zeros((n_frames, n_channels), dtype=bool)
    per_channel_validity: dict[str, dict[str, Any]] = {}

    for ch_i, ch in enumerate(manifest.channels):
        evs = per_ch_events[ch_i]
        ev_times = [t for t, _ in evs]
        ev_vals = [v for _, v in evs]

        init_filled = 0
        gap_stale = 0
        uncovered_leading = 0

        for k, t_f in enumerate(frame_times_list):
            pos = bisect.bisect_right(ev_times, t_f + _TIME_EPS) - 1
            if pos < 0:
                if ch.initial_value is not None:
                    controls[k, ch_i] = np.float32(ch.initial_value)
                    valid_mask[k, ch_i] = True
                    init_filled += 1
                else:
                    uncovered_leading += 1
            else:
                dt = t_f - ev_times[pos]
                if manifest.max_gap_s is not None and dt > manifest.max_gap_s + _TIME_EPS:
                    gap_stale += 1
                else:
                    controls[k, ch_i] = np.float32(ev_vals[pos])
                    valid_mask[k, ch_i] = True

        if manifest.reject_gaps and gap_stale > 0:
            raise PairedTakeValidationError(
                f"Channel {ch.name!r} has {gap_stale} frames exceeding max_gap_s={manifest.max_gap_s}s "
                "(alignment.reject_gaps=true)."
            )

        valid_count = int(valid_mask[:, ch_i].sum())
        per_channel_validity[ch.name] = {
            "valid_frames": valid_count,
            "total_frames": n_frames,
            "valid_fraction": float(valid_count / n_frames),
            "initial_filled_frames": init_filled,
            "uncovered_leading_frames": uncovered_leading,
            "gap_stale_frames": gap_stale,
            "same_time_overwrites": same_time_overwrites[ch_i],
            "event_count": len(evs),
        }

    if manifest.require_full_coverage and not bool(valid_mask.all()):
        invalid_total = int((~valid_mask).sum())
        raise PairedTakeValidationError(
            f"alignment.require_full_coverage=true failed: {invalid_total} invalid [frame, channel] cells."
        )

    overall_valid_fraction = float(valid_mask.mean())
    metadata: dict[str, Any] = {
        "schema_version": ALIGNED_SCHEMA_VERSION,
        "source_schema_version": manifest.schema_version,
        "dataset_role": DATASET_ROLE,
        "take_id": manifest.take_id,
        "profile": manifest.profile,
        "sample_rate_hz": sr,
        "audio_sample_width_bytes": sampwidth,
        "frame_rate_hz": FRAME_RATE_HZ,
        "block_size_samples": BLOCK_SIZE_SAMPLES,
        "frame_sampling_convention": "frame_start_zoh",
        "n_frames": n_frames,
        "n_channels": n_channels,
        "audio_sample_bounds": [start_sample, end_sample],
        "raw_audio_samples": n_audio_samples,
        "dropped_trailing_samples": dropped_trailing_samples,
        "partial_frame_policy": manifest.partial_frame_policy,
        "controls_spec": {
            "format": manifest.controls_format,
            "timestamp_column": manifest.timestamp_column,
            "timestamp_unit": manifest.timestamp_unit,
            "timestamp_origin": manifest.timestamp_origin,
            "timestamp_meaning": manifest.timestamp_meaning,
            "same_time_policy": manifest.same_time_policy,
            "unrepresentable_event_policy": manifest.unrepresentable_event_policy,
            "max_gap_s": manifest.max_gap_s,
        },
        "channels": [
            {
                "name": c.name,
                "osc_address": c.osc_address,
                "osc_arg_index": c.osc_arg_index,
                "unit": c.unit,
                "semantics": c.semantics,
                "initial_value": c.initial_value,
                "column": c.column,
            }
            for c in manifest.channels
        ],
        "clock": {
            "mode": manifest.clock.mode,
            "slope": manifest.clock.slope,
            "intercept_s": manifest.clock.intercept_s,
            "verification_residual_s": manifest.clock.verification_residual_s,
            "max_verification_residual_s": manifest.clock.max_verification_residual_s,
            "anchor_audio_min_s": manifest.clock.anchor_audio_min_s,
            "anchor_audio_max_s": manifest.clock.anchor_audio_max_s,
        },
        "validity": {
            "overall_valid_fraction": overall_valid_fraction,
            "all_valid": bool(valid_mask.all()),
            "per_channel": per_channel_validity,
        },
        "source_provenance": {
            "manifest_filename": manifest.manifest_path.name,
            "manifest_sha256": _sha256_file(manifest.manifest_path),
            "audio_relpath": manifest.audio_relpath,
            "audio_sha256": _sha256_file(manifest.audio_path),
            "controls_relpath": manifest.controls_relpath,
            "controls_sha256": _sha256_file(manifest.controls_path),
        },
    }

    return {
        "controls": controls,
        "valid_mask": valid_mask,
        "frame_times_s": frame_times,
        "channel_names": np.asarray([c.name for c in manifest.channels], dtype=str),
        "audio_sample_bounds": [start_sample, end_sample],
        "n_frames": n_frames,
        "n_channels": n_channels,
        "metadata": metadata,
    }


def prepare_paired_take(manifest_path: str | Path, out_dir: str | Path) -> dict[str, Any]:
    """Validate, align, and write a paired-take output bundle without overwriting existing files."""
    manifest = load_paired_take_manifest(manifest_path)
    out_path = Path(out_dir).resolve()

    # Guard against overwriting source directory or existing output
    protected_dirs = {
        manifest.take_root.resolve(),
        manifest.audio_path.parent.resolve(),
        manifest.controls_path.parent.resolve(),
    }
    if out_path in protected_dirs:
        raise PairedTakeError(f"Output directory {out_path} must not equal raw source directory.")
    if out_path.exists():
        if not out_path.is_dir():
            raise PairedTakeError(f"Output path {out_path} already exists and is not a directory.")
        if any(out_path.iterdir()):
            raise PairedTakeError(
                f"Output directory {out_path} already exists and is non-empty; refusing to overwrite."
            )

    # Validate & align completely in memory BEFORE touching the filesystem
    aligned = align_paired_take(manifest)

    out_path.mkdir(parents=True, exist_ok=True)
    npz_path = out_path / "aligned_controls.npz"
    meta_path = out_path / "alignment_manifest.json"
    if npz_path.exists() or meta_path.exists():
        raise PairedTakeError(f"Refusing to overwrite existing alignment outputs in {out_path}.")

    np.savez(
        npz_path,
        controls=aligned["controls"],
        valid_mask=aligned["valid_mask"],
        frame_times_s=aligned["frame_times_s"],
        channel_names=aligned["channel_names"],
        audio_sample_bounds=np.asarray(aligned["audio_sample_bounds"], dtype=np.int64),
    )
    meta_path.write_text(json.dumps(aligned["metadata"], indent=2, sort_keys=False) + "\n", encoding="utf-8")

    return {
        "out_dir": str(out_path),
        "npz_path": str(npz_path),
        "manifest_path": str(meta_path),
        "n_frames": aligned["n_frames"],
        "n_channels": aligned["n_channels"],
        "audio_sample_bounds": aligned["audio_sample_bounds"],
    }
