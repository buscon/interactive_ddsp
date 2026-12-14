#!/usr/bin/env python3
"""Experimental forestPad nn.ar stability capture supervisor.

Runtime observations are never PASS without an independently approved calibration
file. The DiskOut tail, marker behavior, and audio thresholds remain unresolved.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from forestpad_stability.verify_wav import analyze_capture, inspect_runtime_log
DEFAULT_MODEL = "/home/marcello/Documents/polyddsp-runs/export/forestPad.ts"
RUN_ROOT = Path("/tmp/opencode")
UNRESOLVED = [
    "DiskOut frame multiple and final partial-buffer/tail behavior",
    "Impulse.kr/K2A marker timing, shape, and detection threshold",
    "model-specific RMS, leading latency, gap semantics, and gate response thresholds",
    "continuous capture clock/frame drift acceptance",
    "memory RSS is observed only; no leak threshold or synth-count baseline is implemented",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_env(jack_name: str | None = None) -> dict[str, str]:
    env = dict(os.environ)
    env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               QT_QPA_PLATFORM="offscreen", CUDA_VISIBLE_DEVICES="")
    env.pop("DISPLAY", None)
    env.pop("WAYLAND_DISPLAY", None)
    # Missing variables are reset to "system" by SC's LinuxPlatform startup.
    # Empty values suppress scsynth's connection requests, not external managers.
    env["SC_JACK_DEFAULT_INPUTS"] = ""
    env["SC_JACK_DEFAULT_OUTPUTS"] = ""
    env.pop("JACK_START_SERVER", None)
    env.pop("SC_JACK_CLIENT_NAME", None)
    env["JACK_NO_START_SERVER"] = "1"
    if jack_name:
        env["JACK_DEFAULT_SERVER"] = jack_name
    return env


def allocate_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def compile_probe(out_dir: Path, timeout: int = 120) -> tuple[bool, str]:
    """Compile source through Interpreter.compile without booting scsynth."""
    wrapper = out_dir / "compile_check.scd"
    probe = (ROOT / "stability_probe.scd").resolve()
    wrapper.write_text(
        "(\nvar src, compiled;\n"
        f'src = File.readAllString("{probe}");\n'
        "compiled = thisProcess.interpreter.compile(src);\n"
        'if (compiled.isNil) { "GATE-COMPILE-FAIL".postln; 1.exit } '
        '{ "GATE-COMPILE-OK".postln; 0.exit };\n)\n',
        encoding="utf-8",
    )
    log = out_dir / "compile.log"
    with log.open("w") as stream:
        try:
            proc = subprocess.run(
                ["sclang", str(wrapper)], stdin=subprocess.DEVNULL,
                stdout=stream, stderr=subprocess.STDOUT,
                env=build_env(), timeout=timeout, check=False,
            )
        except subprocess.TimeoutExpired:
            return False, "compile check timed out"
    text = log.read_text(errors="replace")
    ok = proc.returncode == 0 and "GATE-COMPILE-OK" in text
    if "GATE-COMPILE-FAIL" in text or "syntax error" in text.lower():
        ok = False
    return ok, text[-4000:]


def _process_identity(pid: int) -> dict | None:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
        fields = stat[stat.rfind(")") + 2:].split()
        args = Path(f"/proc/{pid}/cmdline").read_bytes().decode(errors="replace").split("\0")
        args = [arg for arg in args if arg]
        executable = Path(os.readlink(f"/proc/{pid}/exe")).name
        return {
            "pid": pid, "ppid": int(fields[1]), "pgrp": int(fields[2]),
            "session_id": int(fields[3]), "start_time": int(fields[19]),
            "executable": executable, "argv": args,
        }
    except (OSError, ValueError, IndexError):
        return None


def _same_process(identity: dict, expected_executable: str,
                  port: int | None = None) -> bool:
    current = _process_identity(identity["pid"])
    if not current:
        return False
    if any(current[key] != identity[key] for key in
           ("pid", "start_time", "session_id", "executable")):
        return False
    if current["executable"] != expected_executable:
        return False
    if port is not None:
        argv = current["argv"]
        return any(argv[i] == "-u" and argv[i + 1] == str(port)
                   for i in range(len(argv) - 1))
    return True


def _capture_scsynth_identity(pid: int, port: int, session_id: int) -> dict | None:
    identity = _process_identity(pid)
    if (identity is None or identity["executable"] != "scsynth" or
            identity["session_id"] != session_id):
        return None
    argv = identity["argv"]
    if not any(argv[i] == "-u" and argv[i + 1] == str(port)
               for i in range(len(argv) - 1)):
        return None
    return identity


def _pidfd_for_identity(identity: dict, executable: str,
                        port: int | None = None) -> int | None:
    if not hasattr(os, "pidfd_open") or not hasattr(signal, "pidfd_send_signal"):
        return None
    try:
        pidfd = os.pidfd_open(identity["pid"])
    except (OSError, ProcessLookupError):
        return None
    if not _same_process(identity, executable, port):
        os.close(pidfd)
        return None
    return pidfd


def _signal_identity(identity: dict, sig: int, executable: str,
                     port: int | None = None) -> bool:
    pidfd = _pidfd_for_identity(identity, executable, port)
    if pidfd is None:
        return False
    try:
        signal.pidfd_send_signal(pidfd, sig)
        return True
    except ProcessLookupError:
        return False
    finally:
        os.close(pidfd)


def _terminate_owned_process(proc, identity: dict | None, grace: float = 2.0) -> bool:
    """Terminate only the exact launched sclang process, never its process group."""
    if proc is None or identity is None or proc.poll() is not None:
        return True
    pidfd = _pidfd_for_identity(identity, "sclang")
    if pidfd is None:
        return False
    try:
        try:
            signal.pidfd_send_signal(pidfd, signal.SIGTERM)
        except ProcessLookupError:
            return True
    finally:
        os.close(pidfd)
    try:
        proc.wait(timeout=grace)
        return True
    except subprocess.TimeoutExpired:
        if not _signal_identity(identity, signal.SIGKILL, "sclang"):
            return proc.poll() is not None
        try:
            proc.wait(timeout=1)
            return True
        except subprocess.TimeoutExpired:
            return False


def _terminate_owned_scsynth(identity: dict | None, port: int,
                             grace: float = 2.0) -> bool:
    """Terminate only a previously identified scsynth in this run's session."""
    if identity is None:
        return True
    pid_path = Path(f"/proc/{identity['pid']}")
    if not _same_process(identity, "scsynth", port):
        return not pid_path.exists()
    if not _signal_identity(identity, signal.SIGTERM, "scsynth", port):
        return not pid_path.exists()
    deadline = time.monotonic() + grace
    while time.monotonic() < deadline:
        if not _same_process(identity, "scsynth", port):
            return not pid_path.exists()
        time.sleep(0.05)
    if not _signal_identity(identity, signal.SIGKILL, "scsynth", port):
        return not pid_path.exists()
    deadline = time.monotonic() + 1
    while time.monotonic() < deadline:
        if not _same_process(identity, "scsynth", port):
            return not pid_path.exists()
        time.sleep(0.05)
    return False


def _rss_kib(pid: int) -> int | None:
    """Return observed Linux VmRSS, not a leak/stability judgment."""
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1])
    except (OSError, ValueError, IndexError):
        pass
    return None


def supervise_probe(proc, out_dir: Path, port: int, timeout: int,
                    heartbeat_timeout: int, poll_interval: float = 1.0) -> tuple[int, dict]:
    """Supervise sclang; completion requires both explicit metadata and exit 0."""
    result: dict = {"scsynth_rss_kib_max": None, "scsynth_rss_samples": 0}
    status = 1
    completion_seen_at = None
    try:
        deadline = time.monotonic() + timeout
        last_progress = time.time()
    except Exception as exc:
        result["error"] = f"supervisor initialization failed: {type(exc).__name__}: {exc}"
        result["server_pid_observed"] = None
        return status, result

    while True:
        try:
            if proc.poll() is not None:
                break
            monotonic_now = time.monotonic()
            wall_now = time.time()
            if monotonic_now >= deadline:
                result.setdefault("error", "probe timed out")
                status = 3
                break

            meta_path = out_dir / "meta.json"
            if meta_path.exists():
                try:
                    meta = json.loads(meta_path.read_text())
                except Exception as exc:
                    result.setdefault(
                        "error",
                        f"probe metadata malformed: {type(exc).__name__}: {exc}",
                    )
                    break
                if not isinstance(meta, dict):
                    result.setdefault(
                        "error", "probe metadata malformed: expected JSON object"
                    )
                    break
                candidate = meta.get("server_pid")
                if isinstance(candidate, int):
                    identity = _capture_scsynth_identity(candidate, port, proc.pid)
                    if identity is not None:
                        result["scsynth_identity"] = identity
                        result["scsynth_pid"] = candidate
                        rss = _rss_kib(candidate)
                        if rss is not None:
                            result["scsynth_rss_samples"] += 1
                            result["scsynth_rss_kib_max"] = max(
                                rss, result["scsynth_rss_kib_max"] or 0
                            )
                if meta.get("probe_completed") is True:
                    completion_seen_at = completion_seen_at or monotonic_now
                elif isinstance(candidate, int) and "scsynth_identity" not in result:
                    result.setdefault(
                        "error", "scsynth process identity not verified in owned session"
                    )
                    break

            progress = out_dir / "progress.txt"
            if progress.exists():
                progress_mtime = progress.stat().st_mtime
                if progress_mtime > last_progress:
                    last_progress = progress_mtime
            if wall_now - last_progress > heartbeat_timeout:
                result.setdefault("error", "probe heartbeat stale")
                status = 3
                break
            if (completion_seen_at is not None
                    and monotonic_now - completion_seen_at > 20):
                result.setdefault(
                    "error", "completion metadata written but sclang did not exit"
                )
                break
            time.sleep(poll_interval)
        except Exception as exc:
            result.setdefault(
                "error", f"probe supervision failed: {type(exc).__name__}: {exc}"
            )
            break

    try:
        return_code = proc.poll()
    except Exception as exc:
        return_code = None
        result.setdefault("error", f"sclang poll failed: {type(exc).__name__}: {exc}")
    result["probe_exit_code"] = return_code
    result["server_pid_observed"] = result.get("scsynth_pid")
    if return_code is None:
        return status, result

    try:
        meta_path = out_dir / "meta.json"
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        if not isinstance(meta, dict):
            raise ValueError("probe metadata malformed: expected JSON object")
    except Exception as exc:
        result.setdefault(
            "error", f"probe metadata malformed: {type(exc).__name__}: {exc}"
        )
        meta = {}
    if return_code != 0:
        result.setdefault("error", f"sclang exited with status {return_code}")
        return 1, result
    if meta.get("probe_completed") is not True:
        result.setdefault(
            "error", "sclang exited 0 without explicit probe_completed metadata"
        )
        return 1, result
    if status != 3 and not result.get("error"):
        result["normal_completion"] = True
        return 0, result
    return status, result


def measure_jack_configuration(expected_rate: int, expected_period: int) -> dict:
    """Read the selected, already-running JACK server without creating ports."""
    if os.environ.get("JACK_NO_START_SERVER") != "1":
        raise RuntimeError("JACK_NO_START_SERVER=1 is required")
    if not os.environ.get("JACK_DEFAULT_SERVER"):
        raise RuntimeError("select the existing JACK server with JACK_DEFAULT_SERVER")
    lib = ctypes.CDLL("libjack.so.0")
    lib.jack_client_open.restype = ctypes.c_void_p
    lib.jack_client_open.argtypes = [ctypes.c_char_p, ctypes.c_uint,
                                     ctypes.POINTER(ctypes.c_uint)]
    lib.jack_client_close.argtypes = [ctypes.c_void_p]
    lib.jack_get_sample_rate.argtypes = [ctypes.c_void_p]
    lib.jack_get_sample_rate.restype = ctypes.c_uint
    lib.jack_get_buffer_size.argtypes = [ctypes.c_void_p]
    lib.jack_get_buffer_size.restype = ctypes.c_uint
    status = ctypes.c_uint()
    # jack_options_t: JackNoStartServer = 0x01. No ports are registered.
    client = lib.jack_client_open(b"forestpad_stability_query", 0x01,
                                  ctypes.byref(status))
    if not client:
        raise RuntimeError(f"selected JACK server unavailable (status {status.value})")
    try:
        measured = {
            "sample_rate": int(lib.jack_get_sample_rate(client)),
            "period_frames": int(lib.jack_get_buffer_size(client)),
            "server": os.environ["JACK_DEFAULT_SERVER"],
        }
    finally:
        lib.jack_client_close(client)
    if measured["sample_rate"] != expected_rate or measured["period_frames"] != expected_period:
        raise RuntimeError(f"JACK runtime configuration mismatch: {measured}")
    return measured


def verify_sc_client_name(log_path: Path, expected_name: str) -> None:
    """Require the JACK driver to report the actual name it registered."""
    try:
        log = log_path.read_text(errors="replace")
    except OSError as exc:
        raise RuntimeError(f"cannot verify SuperCollider JACK client name: {exc}") from exc
    records = [line for line in log.splitlines() if "JackDriver: client name is" in line]
    matches = [re.search(r"JackDriver: client name is '([^']+)'\s*$", line)
               if line.count("JackDriver: client name is") == 1 else None
               for line in records]
    names = [match.group(1) if match else None for match in matches]
    if not names or any(name != expected_name for name in names):
        raise RuntimeError(
            f"SuperCollider JACK client name was not verified as {expected_name!r}; "
            f"driver reported {names!r}"
        )


def execute(args: argparse.Namespace, out_dir: Path) -> tuple[int, dict]:
    jack_name = os.environ.get("JACK_DEFAULT_SERVER", "")
    port = allocate_port()
    if not jack_name:
        return 1, {"error": "JACK_DEFAULT_SERVER must explicitly select an existing server"}
    if (args.sr, args.period, args.bufsize, args.warmup) != (48000, 256, 1024, 4):
        return 1, {"error": "experimental runtime requires 48000 Hz, 256-frame period, "
                            "NN buffer 1024, warmup 4"}
    if not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]{0,62}", jack_name):
        return 1, {"error": "JACK server name has invalid characters or length"}
    client_name = f"forestpad_{uuid.uuid4().hex[:10]}"
    env = build_env(jack_name)
    sc_proc = None
    scsynth_identity = None
    sclang_identity = None
    status = 2
    details: dict = {}
    try:
        os.environ.pop("JACK_START_SERVER", None)
        jack_configuration = measure_jack_configuration(args.sr, args.period)

        child_env = dict(env, FP_STAB_MODE=args.mode, FP_STAB_MODEL=str(args.model),
                         FP_STAB_OUT=str(out_dir), FP_STAB_PORT=str(port),
                         FP_STAB_SR=str(args.sr), FP_STAB_BLOCKSIZE=str(args.period),
                         FP_STAB_BUFSIZE=str(args.bufsize), FP_STAB_WARMUP=str(args.warmup),
                         FP_STAB_CYCLES=str(args.cycles), FP_STAB_DURATION=str(args.duration),
                          FP_STAB_JACK_SERVER=jack_name,
                          FP_STAB_JACK_NAME=client_name)
        with (out_dir / "sclang.log").open("w") as log:
            process_started = time.monotonic()
            sc_proc = subprocess.Popen(
                ["sclang", str(ROOT / "stability_probe.scd")],
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                cwd=out_dir, env=child_env, start_new_session=True,
            )
            sclang_identity = _process_identity(sc_proc.pid)
            if (sclang_identity is None or sclang_identity["executable"] != "sclang" or
                    sclang_identity["session_id"] != sc_proc.pid or
                    sclang_identity["pgrp"] != sc_proc.pid):
                raise RuntimeError("could not verify launched sclang process identity")
            status, details = supervise_probe(
                sc_proc, out_dir, port, args.timeout, args.heartbeat_timeout,
            )
            scsynth_identity = details.get("scsynth_identity")
            details["supervisor_wall_clock_s"] = round(time.monotonic() - process_started, 3)
        details.update(jack_configuration=jack_configuration, mode=args.mode, port=port,
                       jack_server=jack_name, jack_client_name=client_name,
                       nn_buffer=args.bufsize, nn_warmup=args.warmup,
                       model_sha256=sha256_file(args.model), output=str(out_dir))
        if status == 0:
            verify_sc_client_name(out_dir / "sclang.log", client_name)
        minimum_runtime = args.duration if args.mode == "continuous" else args.cycles * 0.9
        if status == 0 and details["supervisor_wall_clock_s"] < minimum_runtime:
            status = 1
            details["error"] = (
                f"probe exited too early: {details['supervisor_wall_clock_s']}s "
                f"< required minimum {minimum_runtime}s"
            )
        if status == 0:
            calibration = None
            if args.calibration and args.calibration.exists():
                calibration = json.loads(args.calibration.read_text())
            verdict, checks = analyze_capture(
                out_dir / "capture.wav", args.mode, args.duration if args.mode == "continuous"
                else args.cycles, args.sr, calibration, out_dir / "sclang.log",
            )
            details.update(verdict=verdict, checks=checks)
            details["initial_runtime_verdict"] = verdict
            details["initial_runtime_log"] = {
                key: checks[key] for key in (
                    "log_exists", "log_errors", "log_keyword_warnings",
                    "log_runtime_error", "log_server_exit_codes",
                    "log_crash_lines", "log_server_crash",
                ) if key in checks
            }
            # Runtime PASS is reserved for an independently approved calibration;
            # current verifier intentionally cannot issue it.
            status = 1 if verdict == "FAIL" else 2
    except Exception as exc:
        # A supervisor/verifier exception is never a successful/inconclusive run.
        status = 1
        details["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        metadata_pid = None
        try:
            meta_path = out_dir / "meta.json"
            if meta_path.exists():
                metadata = json.loads(meta_path.read_text())
                if not isinstance(metadata, dict):
                    raise ValueError("metadata must be a JSON object")
                candidate = metadata.get("server_pid")
                if isinstance(candidate, int):
                    metadata_pid = candidate
                    if scsynth_identity is None and sclang_identity is not None:
                        scsynth_identity = _capture_scsynth_identity(
                            candidate, port, sclang_identity["session_id"]
                        )
        except Exception as exc:
            details["metadata_cleanup_error"] = f"{type(exc).__name__}: {exc}"
        cleanup_errors = (
            [f"could not verify cleanup metadata: {details['metadata_cleanup_error']}"]
            if "metadata_cleanup_error" in details else []
        )
        if sc_proc is not None:
            try:
                if not _terminate_owned_process(sc_proc, sclang_identity):
                    cleanup_errors.append("could not safely terminate owned sclang; no unsafe signal sent")
            except Exception as exc:
                cleanup_errors.append(f"sclang cleanup raised {type(exc).__name__}: {exc}")
        if scsynth_identity is not None:
            try:
                if not _terminate_owned_scsynth(scsynth_identity, port):
                    cleanup_errors.append("owned scsynth identity changed or did not exit; no further signal sent")
            except Exception as exc:
                cleanup_errors.append(f"scsynth cleanup raised {type(exc).__name__}: {exc}")
        elif sc_proc is not None:
            cleanup_errors.append(
                "scsynth ownership unverified; no child signal sent" +
                (" (metadata absent)" if metadata_pid is None else " (metadata PID not verified)")
            )
        if cleanup_errors:
            status = 1
            details["cleanup_error"] = "; ".join(cleanup_errors)
        # Inspect after both owned processes have exited. If process shutdown
        # cannot be verified, the log may still be receiving asynchronous output.
        try:
            log_diagnostics = inspect_runtime_log(out_dir / "sclang.log")
        except Exception as exc:
            scanner_error = f"{type(exc).__name__}: {exc}"
            log_diagnostics = {
                "log_exists": False, "log_read_error": scanner_error,
                "log_errors": [], "log_keyword_warnings": [],
                "log_keyword_warning": False, "log_runtime_error": False,
                "log_server_exit_codes": [], "log_crash_lines": [],
                "log_server_crash": False,
            }
            details["finalization_error"] = f"runtime log inspection failed: {scanner_error}"
            cleanup_errors.append(details["finalization_error"])
            details["cleanup_error"] = "; ".join(cleanup_errors)
            status = 1
        try:
            process_exited = sc_proc is not None and sc_proc.poll() is not None
        except Exception as exc:
            poll_error = f"{type(exc).__name__}: {exc}"
            details["finalization_error"] = "; ".join(filter(
                None, [details.get("finalization_error"),
                       f"sclang poll failed: {poll_error}"]))
            cleanup_errors.append(f"sclang poll failed: {poll_error}")
            details["cleanup_error"] = "; ".join(cleanup_errors)
            status = 1
            process_exited = False
        log_diagnostics["log_complete"] = bool(
            process_exited and not cleanup_errors and log_diagnostics.get("log_exists")
        )
        log_diagnostics["log_completeness_note"] = (
            "Completion means owned sclang and observed owned scsynth shutdown was verified; "
            "unowned external writers are outside this harness's verification."
        )
        details["runtime_log"] = log_diagnostics
        if (not log_diagnostics["log_complete"]
                or not log_diagnostics.get("log_exists")
                or log_diagnostics.get("log_runtime_error")
                or log_diagnostics.get("log_keyword_warning")
                or log_diagnostics.get("log_server_crash")):
            status = 1
            reasons = []
            if not log_diagnostics["log_complete"] or not log_diagnostics.get("log_exists"):
                reasons.append("runtime log incomplete or unreadable")
            if log_diagnostics.get("log_runtime_error"):
                reasons.append("runtime log contains ERROR")
            if log_diagnostics.get("log_keyword_warning"):
                reasons.append("runtime log contains rejected keyword warning")
            if log_diagnostics.get("log_server_crash"):
                reasons.append("runtime log reports server failure")
            details["error"] = "; ".join(filter(None, [details.get("error"), *reasons]))
        final_failures = []
        if not log_diagnostics.get("log_exists"):
            final_failures.append("sclang log missing or unreadable")
        final_failures.extend(log_diagnostics.get("log_errors", []))
        final_failures.extend(log_diagnostics.get("log_keyword_warnings", []))
        final_failures.extend(log_diagnostics.get("log_crash_lines", []))
        if any(code != 0 for code in log_diagnostics.get("log_server_exit_codes", [])):
            final_failures.append("SuperCollider server exited nonzero")
        if sc_proc is not None:
            try:
                verify_sc_client_name(out_dir / "sclang.log", client_name)
            except Exception as exc:
                failure = f"final JACK client identity: {type(exc).__name__}: {exc}"
                final_failures.append(failure)
                details["error"] = "; ".join(filter(None, [details.get("error"), failure]))
                status = 1
        details["final_failures"] = final_failures
        if status in (1, 3):
            details["verdict"] = "FAIL"
        else:
            details.setdefault("verdict", "INCONCLUSIVE")
    return status, details


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("cycle", "continuous"), default="cycle")
    parser.add_argument("--model", type=Path, default=Path(DEFAULT_MODEL))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--cycles", type=int, default=200)
    parser.add_argument("--duration", type=int, default=600)
    parser.add_argument("--sr", type=int, default=48000)
    parser.add_argument("--period", type=int, default=256)
    parser.add_argument("--bufsize", type=int, default=1024)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=1000)
    parser.add_argument("--heartbeat-timeout", type=int, default=120)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--jack-server", help="explicit JACK server name (existing server only)")
    parser.add_argument("--compile-only", action="store_true")
    args = parser.parse_args(argv)
    if args.jack_server is not None:
        os.environ["JACK_DEFAULT_SERVER"] = args.jack_server
    os.environ["JACK_NO_START_SERVER"] = "1"
    out_dir = args.out or RUN_ROOT / f"forestpad-stab-{args.mode}-{uuid.uuid4().hex[:12]}"
    out_dir.mkdir(parents=True, exist_ok=False)
    if args.compile_only:
        ok, output = compile_probe(out_dir)
        (out_dir / "compile-result.txt").write_text(output)
        print(f"COMPILE_ONLY {'OK' if ok else 'FAIL'}: {out_dir}")
        return 0 if ok else 1
    if not args.model.is_file():
        print(f"ERROR: model missing: {args.model}", file=sys.stderr)
        return 2
    result, report = execute(args, out_dir)
    if "verdict" not in report:
        report["verdict"] = "FAIL" if result in (1, 3) else "ERROR"
    if result in (1, 3):
        report["verdict"] = "FAIL"
    report.update(unresolved=UNRESOLVED, runtime_verdict=report["verdict"],
                  harness_exit_code=result)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"{report['runtime_verdict']}: {out_dir}")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
