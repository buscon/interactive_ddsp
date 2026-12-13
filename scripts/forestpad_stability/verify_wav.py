"""Independent raw-sample checks; unresolved signal semantics stay inconclusive."""
from __future__ import annotations

import json
import math
from pathlib import Path
import re

import numpy as np
import soundfile as sf


UNRESOLVED = (
    "DiskOut frame multiple and final partial-buffer/tail behavior",
    "marker onset/count/spacing semantics",
    "model-specific RMS, leading latency, gap, and gate-response thresholds",
    "capture clock drift acceptance",
)


def inspect_runtime_log(log_path: Path) -> dict:
    """Inspect anchored SC diagnostics; log completeness is decided by the supervisor."""
    try:
        lines = log_path.read_text(errors="replace").splitlines()
    except OSError as exc:
        return {"log_exists": False, "log_read_error": str(exc),
                "log_errors": [], "log_keyword_warnings": []}
    errors = list(dict.fromkeys(
        line for line in lines
        if re.match(r"^\s*ERROR:\s*\S", line, re.IGNORECASE)
    ))
    keyword_warnings = [
        line for line in lines
        if re.match(r"^\s*WARNING:\s*\S", line, re.IGNORECASE)
        and re.search(
            r"keyword|argument|arg\b", line, re.IGNORECASE,
        )
        and re.search(
            r"not found|unknown|unrecognized|unsupported|not understood|"
            r"not accepted|invalid|rejected|does not understand",
            line, re.IGNORECASE,
        )
    ]
    raw_exit_codes = re.findall(
        r"exited with exit code\s+(-?\d+)", "\n".join(lines), re.IGNORECASE)

    def safe_exit_code(raw: str):
        digits = raw.lstrip("-").lstrip("0") or "0"
        if digits == "0":
            return 0
        if len(digits) > 18:
            return raw
        return int(("-" if raw.startswith("-") else "") + digits)

    exit_codes = [safe_exit_code(code) for code in raw_exit_codes]

    def is_nonzero(code) -> bool:
        if isinstance(code, int):
            return code != 0
        return bool(code.lstrip("-").lstrip("0"))

    crashes = [line for line in lines if re.search(
        r"killed by jack|exception in real time", line, re.IGNORECASE)]
    return {
        "log_exists": True,
        "log_errors": errors,
        "log_keyword_warnings": keyword_warnings,
        "log_keyword_warning": bool(keyword_warnings),
        "log_runtime_error": bool(errors),
        "log_server_exit_codes": exit_codes,
        "log_crash_lines": crashes,
        "log_server_crash": bool(crashes or any(is_nonzero(code) for code in exit_codes)),
    }


def _approved_calibration(calibration, sample_rate: int) -> bool:
    return bool(
        isinstance(calibration, dict)
        and calibration.get("independently_reviewed") is True
        and calibration.get("thresholds_approved") is True
        and calibration.get("sample_rate") == sample_rate
        and calibration.get("diskout_tail_validated") is True
        and calibration.get("marker_semantics_validated") is True
        and calibration.get("signal_thresholds_validated") is True
    )


def analyze_capture(path: Path, mode: str, expected: int, sample_rate: int,
                    calibration=None, log_path: Path | None = None) -> tuple[str, dict]:
    """Return FAIL for deterministic defects, otherwise INCONCLUSIVE.

    This version deliberately has no PASS path: no pilot calibration is approved
    in-tree and frame-tail/marker/audio semantics are not yet established.
    """
    checks: dict = {"unresolved": list(UNRESOLVED), "mode": mode}
    failures: list[str] = []
    if not path.is_file():
        checks.update(inspect_runtime_log(log_path) if log_path else {"log_exists": False})
        failures.append("capture.wav missing")
        if not checks["log_exists"]:
            failures.append("sclang log missing")
        elif checks.get("log_runtime_error"):
            failures.append("SuperCollider log contains ERROR:")
        if checks.get("log_keyword_warning"):
            failures.append("SuperCollider reported unknown keyword argument")
        if checks.get("log_server_crash"):
            failures.append("SuperCollider log reports server failure")
        checks["failures"] = failures
        return "FAIL", checks
    try:
        info = sf.info(str(path))
        checks.update(frames=info.frames, channels=info.channels,
                      sample_rate=info.samplerate, format=info.format,
                      subtype=info.subtype, duration_s=info.duration)
        if info.channels != 5:
            failures.append(f"expected 5 channels, got {info.channels}")
        if info.samplerate != sample_rate:
            failures.append(f"expected {sample_rate} Hz, got {info.samplerate}")
        if info.subtype != "FLOAT":
            failures.append(f"expected float WAV, got {info.subtype}")
        if info.frames <= 0:
            failures.append("capture contains no frames")
        # Bound memory independently of soak duration.
        finite = True
        max_abs = 0.0
        with sf.SoundFile(str(path), "r") as audio:
            for block in audio.blocks(blocksize=262144, dtype="float32", always_2d=True):
                if not np.isfinite(block).all():
                    finite = False
                    break
                if block.size:
                    max_abs = max(max_abs, float(np.max(np.abs(block))))
        checks["all_samples_finite"] = finite
        checks["max_abs_sample"] = max_abs
        if not finite:
            failures.append("capture contains NaN or Inf")
        if not math.isfinite(info.duration) or info.duration <= 0:
            failures.append("invalid measured capture duration")
    except Exception as exc:
        failures.append(f"cannot independently parse capture: {type(exc).__name__}: {exc}")

    checks.update(inspect_runtime_log(log_path) if log_path else {"log_exists": False})
    if checks["log_exists"]:
        if checks["log_keyword_warning"]:
            failures.append("SuperCollider reported unknown keyword argument")
        if checks["log_runtime_error"]:
            failures.append("SuperCollider log contains ERROR:")
        if checks["log_server_crash"]:
            failures.append("SuperCollider log reports server failure")
    else:
        failures.append("sclang log missing")

    checks["calibration_present_and_approved"] = _approved_calibration(calibration, sample_rate)
    checks["expected_measurement"] = expected
    checks["failures"] = failures
    checks["calibration_note"] = (
        "Approval metadata does not establish semantic validity by itself; "
        "independent reviewers must verify the calibration artifact."
    )
    if failures:
        return "FAIL", checks
    # Even a supplied calibration cannot switch this experimental verifier to PASS.
    checks["inconclusive_reason"] = (
        "runtime PASS is disabled pending independent pilot-result review and "
        "explicit approval of validated frame, marker, clock, and signal criteria"
    )
    return "INCONCLUSIVE", checks
