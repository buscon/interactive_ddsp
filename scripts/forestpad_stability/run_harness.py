#!/usr/bin/env python3
r"""Experimental forestPad nn.ar stability capture supervisor.

Runtime observations are never PASS without an independently approved calibration
file. The DiskOut tail, marker behavior, and audio thresholds remain unresolved.

Linux native adapter deployment (from the checkout root, outside the repo):
    adapter_dir=$(mktemp -d)
    export FORESTPAD_JACK_OBSERVER_NATIVE="$adapter_dir/jack_observer_native.so"
    cc -std=c11 -O2 -fPIC -shared -pthread -Wl,-z,defs \
        scripts/forestpad_stability/jack_observer_native.c -o "$FORESTPAD_JACK_OBSERVER_NATIVE"
    python3 scripts/forestpad_stability/run_harness.py --check-observer-native
Keep that environment and file for the monitored run. This check loads only
the adapter, not JACK. The observer separately checks latch creation and JACK.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import re
import select
import signal
import socket
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from forestpad_stability.jack_observer import JackObserver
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


def _preflight_native_adapter():
    path = Path(os.environ.get("FORESTPAD_JACK_OBSERVER_NATIVE",
                               str(ROOT / "jack_observer_native.so")))
    if not path.is_absolute() or not path.is_file():
        raise RuntimeError("build jack_observer_native.c and set FORESTPAD_JACK_OBSERVER_NATIVE "
                           "to the absolute shared-library path (see --help)")
    try:
        lib = ctypes.CDLL(str(path))
        for symbol in ("forestpad_latch_new", "forestpad_latch_take", "forestpad_latch_free",
                       "forestpad_shutdown_callback"):
            getattr(lib, symbol)
    except (OSError, AttributeError) as exc:
        raise RuntimeError(f"invalid native observer adapter {path}: {exc}") from exc
    return {"path": str(path), "sha256": sha256_file(path)}


def _preflight_runtime():
    if (not all(hasattr(os, name) for name in
                ("pidfd_open", "waitid", "P_PID", "WNOWAIT", "WNOHANG", "WEXITED", "CLD_EXITED"))
            or not hasattr(signal, "pidfd_send_signal") or not hasattr(select, "poll")):
        raise RuntimeError("Linux pidfd and non-reaping wait support required")
    if signal.getsignal(signal.SIGCHLD) != signal.SIG_DFL:
        raise RuntimeError("default SIGCHLD disposition required for session reservation")
    # Self is never our child: ECHILD verifies syscall availability without
    # observing or reaping anyone else's child. EPERM/ENOSYS must stop launch.
    try:
        os.waitid(os.P_PID, os.getpid(), os.WEXITED | os.WNOHANG | os.WNOWAIT)
    except ChildProcessError:
        pass
    else:
        raise RuntimeError("unexpected non-reaping wait preflight result")
    probe_fd = os.pidfd_open(os.getpid())
    try:
        if _fd_exited(probe_fd):
            raise RuntimeError("pidfd preflight failed")
    finally:
        os.close(probe_fd)
    return _preflight_native_adapter()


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
    with socket.socket(type=socket.SOCK_DGRAM) as sock:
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
        stat = Path(f"/proc/{pid}/stat").read_text(errors="replace")
        fields = stat[stat.rfind(")") + 2:].split()
        args = Path(f"/proc/{pid}/cmdline").read_bytes().decode(errors="replace").split("\0")
        if args and args[-1] == "":
            args.pop()
        executable = Path(os.readlink(f"/proc/{pid}/exe")).name
        return {
            "pid": pid, "ppid": int(fields[1]), "pgrp": int(fields[2]),
            "session_id": int(fields[3]), "start_time": int(fields[19]),
            "executable": executable, "argv": args,
        }
    except (OSError, ValueError, IndexError):
        return None


def _exact_udp(argv, port):
    if argv.count("-u") != 1 or "-t" in argv:
        return False
    value = argv.index("-u") + 1
    return value < len(argv) and argv[value] == str(port)


def _same_process(identity: dict, expected_executable: str,
                  port: int | None = None) -> bool | None:
    """True authorizes, False contradicts, None means currently unreadable."""
    current = _process_identity(identity["pid"])
    if current is None:
        return None
    if any(current[key] != identity[key] for key in
           ("pid", "start_time", "session_id", "executable")):
        return False
    if current["executable"] != expected_executable:
        return False
    if expected_executable == "sclang" and (
            current["pgrp"] != identity["pgrp"] or current["ppid"] != identity["ppid"]):
        return False
    if port is not None:
        return _exact_udp(current["argv"], port)
    return True


def _capture_scsynth_identity(pid: int, port: int, session_id: int) -> dict | None:
    identity = _process_identity(pid)
    if (identity is None or identity["executable"] != "scsynth" or
            identity["session_id"] != session_id):
        return None
    if not _exact_udp(identity["argv"], port):
        return None
    return identity


class _IdentityChanged(RuntimeError):
    """A positive contradiction must remain sticky even if a later read matches."""


def _pidfd_for_identity(identity: dict, executable: str,
                        port: int | None = None) -> int | None:
    if not hasattr(os, "pidfd_open") or not hasattr(signal, "pidfd_send_signal"):
        return None
    try:
        pidfd = os.pidfd_open(identity["pid"])
    except (OSError, ProcessLookupError):
        return None
    try:
        matches = _same_process(identity, executable, port)
        if matches is False:
            raise _IdentityChanged(f"could not pin {executable}: identity changed")
        if matches:
            return pidfd
    except BaseException:
        os.close(pidfd)
        raise
    os.close(pidfd)
    return None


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


def _leader_stat(pid):
    # /proc/PID/exe disappears on exit, but an unreaped child's stat remains.
    raw = Path(f"/proc/{pid}/stat").read_bytes()
    fields = raw.rsplit(b") ", 1)[1].split()
    return dict(pid=int(raw.split(b" ", 1)[0]), state=fields[0].decode("ascii"),
                ppid=int(fields[1]), pgrp=int(fields[2]), session_id=int(fields[3]),
                start_time=int(fields[19]))


def _session_members(leader, root=Path("/proc")):
    """Yield observations immediately; exhaustion certifies a complete scan."""
    failures = []
    with os.scandir(root) as entries:
        for entry in entries:
            if not entry.name.isdecimal() or int(entry.name) == leader["pid"]:
                continue
            path = Path(entry.path) / "stat"
            try:
                try:
                    fields = path.read_bytes().rsplit(b") ", 1)[1].split()
                except (FileNotFoundError, ProcessLookupError):
                    continue
                if int(fields[3]) != leader["pid"] or fields[0] in (b"Z", b"X"):
                    continue
                member = _process_identity(int(entry.name))
                if member is None:
                    # A live unreadable member makes the scan incomplete.
                    try:
                        state = path.read_bytes().rsplit(b") ", 1)[1].split()[0]
                    except (FileNotFoundError, ProcessLookupError):
                        continue
                    if state in (b"Z", b"X"):
                        continue
                    raise RuntimeError(f"unreadable session member {entry.name}")
                if (member["session_id"] != leader["pid"] or
                        member["start_time"] != int(fields[19])):
                    failures.append(f"session member changed during discovery: {entry.name}")
                yield member
            except (OSError, ValueError, IndexError, RuntimeError) as exc:
                failures.append(f"{type(exc).__name__}: {exc}")
    if failures:
        raise RuntimeError("; ".join(failures))


def _fd_exited(fd):
    poller = select.poll()
    poller.register(fd, select.POLLIN)
    events = poller.poll(0)
    if not events:
        return False
    flags = events[0][1]
    if flags & (select.POLLERR | select.POLLNVAL) or not flags & (select.POLLIN | select.POLLHUP):
        raise RuntimeError("invalid pidfd readiness")
    return True


class _Monitor:
    """Retain kernel handles until the final sweep. Never reap during discovery."""

    def __init__(self, port, target, observer, interrupted, evidence, mode="cycle"):
        self.port = port
        self.mode = mode
        self.target = target
        self.observer = observer
        self.interrupted = interrupted
        self.evidence = evidence
        self.identities = {}
        self.pending = {}
        self.reservation = None
        self.reservation_lost = False
        self.fds = {}
        self.blocked = set()
        self.sent = {}
        self.errors = []
        self.reaped = False
        self.started = time.monotonic()
        evidence.update(snapshots=0, signals=[], exits={}, scans=0,
                        observation="best effort; transient routes cannot be excluded")

    def elapsed(self):
        return round(time.monotonic() - self.started, 6)

    def fail(self, message):
        if message not in self.errors:
            self.errors.append(message)

    def check(self):
        try:
            self.observer.check()
        except Exception as exc:
            self.evidence.setdefault("observer_error", f"{type(exc).__name__}: {exc}")
        if self.interrupted:
            self.evidence.setdefault("interrupt_signal", self.interrupted[0])
        reason = self.evidence.get("observer_error")
        if reason or self.interrupted:
            self.evidence.setdefault("abort_detected_s", self.elapsed())
            raise RuntimeError(reason or f"received signal {self.interrupted[0]}")

    def pin(self, identity):
        name = identity["executable"]
        first = self.pending.setdefault(name, identity)
        if any(first[k] != identity[k] for k in ("pid", "start_time", "session_id")):
            self.blocked.add(name)
            raise RuntimeError(f"{name} identity changed before pin")
        try:
            fd = _pidfd_for_identity(identity, name, self.port if name == "scsynth" else None)
        except _IdentityChanged:
            self.blocked.add(name)
            raise
        if fd is None:
            # Keep the first identity. A retry in cleanup must still pass
            # post-open verification against the original PID/start time.
            self.evidence[name + "_pin_failure_s"] = self.elapsed()
            raise RuntimeError(f"could not pin {name} pidfd")
        self.fds[name] = fd
        self.identities[name] = identity
        self.evidence[name + "_identified_s"] = self.elapsed()

    def attach(self, proc):
        self.pid = proc.pid
        leader = _process_identity(proc.pid)
        if leader is None:
            self.evidence["leader_initially_unreadable"] = True
            raise RuntimeError("could not verify launched sclang process identity")
        self._verify_leader(leader)
        self.reservation = leader
        self.pin(leader)

    def _verify_leader(self, leader):
        if (leader["executable"] != "sclang" or leader["pid"] != self.pid or
                leader["session_id"] != self.pid or leader["pgrp"] != self.pid or
                leader["ppid"] != os.getpid() or
                (self.reservation and leader["start_time"] != self.reservation["start_time"])):
            self.reservation_lost = True
            raise RuntimeError("sclang ownership unverified; launched identity mismatch")

    def poll(self):
        # Unlike Popen.poll(), preserve the numeric SID even after exit.
        try:
            info = os.waitid(os.P_PID, self.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
        except ChildProcessError:
            self.reservation_lost = True
            raise
        if info is None:
            return None
        code = info.si_status if info.si_code == os.CLD_EXITED else -info.si_status
        observed = self.evidence.setdefault("observed_exit_code", code)
        if code != observed:
            self.fail(f"sclang terminal observations disagree: {observed} vs {code}")
        return code

    def _confirm_reservation(self):
        """Recover the private SID, never signal a leader based only on stat."""
        if self.reservation_lost:
            raise RuntimeError("sclang ownership unverified; leader child reservation lost")
        try:
            exited = self.poll() is not None
        except ChildProcessError:
            raise
        except OSError as exc:
            self.fail(f"sclang waitid failed: {exc}")
            self.evidence.setdefault("finalization_error", f"sclang waitid failed: {exc}")
            # A denied syscall does not reap the child. Require independent
            # evidence of the original direct child before any new discovery.
            exited = None
        if exited is not None and "sclang" in self.fds:
            return exited
        stat = _leader_stat(self.pid)
        if (stat["pid"] != self.pid or stat["ppid"] != os.getpid() or
                stat["session_id"] != self.pid or stat["pgrp"] != self.pid or
                (self.reservation and stat["start_time"] != self.reservation["start_time"])):
            self.reservation_lost = True
            raise RuntimeError("sclang ownership unverified; invalid child reservation")
        zombie = stat["state"] == "Z"
        if exited and not zombie:
            raise RuntimeError("leader exit disagrees with child stat")
        if self.reservation is None:
            # Remember the direct child's birth time across unreadable ticks.
            # stat reserves the SID, but can never supply a signal identity.
            self.reservation = stat
        if zombie:
            if "sclang" not in self.fds:
                self.evidence["recovered_zombie"] = stat
            self.evidence["exits"].setdefault("sclang", self.elapsed())
        elif "sclang" not in self.pending:
            leader = _process_identity(self.pid)
            if leader is None:
                raise RuntimeError("sclang ownership unverified; identity still unreadable")
            self._verify_leader(leader)
            self.pending["sclang"] = leader
        return zombie

    def discover(self):
        leader = self.reservation
        original = self.identities.get("scsynth") or self.pending.get("scsynth")
        members = []
        contradiction = False
        for member in _session_members(leader):
            members.append(member)
            if (original is not None and member["pid"] == original["pid"] and
                    (any(member[key] != original[key] for key in
                         ("pid", "start_time", "session_id", "executable")) or
                     not _exact_udp(member["argv"], self.port))):
                self.blocked.add("scsynth")
                contradiction = True
                self.fail("scsynth identity contradicted during session discovery")
        self.evidence["scans"] += 1
        self.evidence["last_session_members"] = [m["pid"] for m in members]
        if contradiction:
            raise RuntimeError("scsynth identity contradicted during session discovery")
        matches = [m for m in members if m["session_id"] == self.pid
                   and m["start_time"] >= leader["start_time"]
                   and m["executable"] == "scsynth" and _exact_udp(m["argv"], self.port)]
        server = self.identities.get("scsynth")
        if len(matches) > 1:
            self.blocked.add("scsynth")
            raise RuntimeError("ambiguous scsynth session candidates")
        if matches and "scsynth" not in self.blocked:
            if server is None:
                self.pin(matches[0])
            elif any(matches[0][k] != server[k] for k in ("pid", "start_time")):
                self.blocked.add("scsynth")
                raise RuntimeError("scsynth identity changed")
        return members

    def verify_metadata(self, meta, *, snapshot=False):
        server = self.identities.get("scsynth")
        if (not server or type(meta.get("server_pid")) is not int or
                type(meta.get("port")) is not int or meta.get("mode") != self.mode or
                type(meta.get("probe_completed")) is not bool or
                meta["server_pid"] != server["pid"] or meta.get("port") != self.port or
                meta.get("jack_name") != self.target):
            raise RuntimeError("metadata disagrees with verified scsynth ownership")
        if snapshot and meta.get("probe_completed") is not True:
            matches = _same_process(server, "scsynth", self.port)
            if matches is False:
                self.blocked.add("scsynth")
            if not matches or _fd_exited(self.fds["scsynth"]):
                raise RuntimeError("scsynth identity lost before completion")
            try:
                ports = self.observer.snapshot(self.target)
            except Exception as exc:
                self.evidence.setdefault("observer_error", f"{type(exc).__name__}: {exc}")
                self.evidence.setdefault("abort_detected_s", self.elapsed())
                raise
            self.evidence["last_ports"] = ports
            self.evidence["snapshots"] += 1
            self.check()

    def advance(self, name, deadline):
        fd = self.fds[name]
        if _fd_exited(fd):
            self.evidence["exits"].setdefault(name, self.elapsed())
            return True
        if name in self.blocked:
            return False
        identity = self.identities[name]
        port = self.port if name == "scsynth" else None
        previous = self.sent.get(name)
        if previous:
            sig, when = previous
            age = time.monotonic() - when
            if sig == signal.SIGKILL and age >= 1:
                self.fail(f"{name} exit not verified within 1s of SIGKILL")
            if sig == signal.SIGKILL or age < 2:
                return False
        matches = _same_process(identity, name, port)
        if not matches:
            if _fd_exited(fd):
                return True
            if matches is None:
                # Retry only on the next drain tick, on this same retained
                # handle, with no reset of TERM grace or the global deadline.
                retries = self.evidence.setdefault("identity_retries", {})
                retries[name] = retries.get(name, 0) + 1
                return False
            self.blocked.add(name)
            raise RuntimeError(f"{name} identity changed; refusing signal")
        if time.monotonic() >= deadline:
            return False
        sig = signal.SIGKILL if previous else signal.SIGTERM
        try:
            signal.pidfd_send_signal(fd, sig)
        except ProcessLookupError:
            return _fd_exited(fd)
        except OSError:
            self.blocked.add(name)
            raise
        self.sent[name] = (sig, time.monotonic())
        self.evidence["signals"].append(dict(pid=identity["pid"], signal=int(sig),
                                             elapsed_s=self.elapsed()))
        return False

    def drain(self):
        deadline = time.monotonic() + 7
        quiet = None
        while time.monotonic() < deadline:
            try:
                self.check()
            except Exception as exc:
                self.fail(str(exc))
            try:
                exited = self._confirm_reservation()
            except Exception as exc:
                self.fail(f"cleanup reservation: {exc}")
                empty = False
            else:
                # A failure to pin one process must never skip the other.
                if (not exited and "sclang" not in self.fds and
                        "sclang" in self.pending and "sclang" not in self.blocked):
                    try:
                        self.pin(self.pending["sclang"])
                    except Exception as exc:
                        self.fail(f"sclang cleanup: {exc}")
                try:
                    empty = not self.discover() and exited
                except Exception as exc:
                    self.fail(f"cleanup discovery: {exc}")
                    empty = False
            for name in self.fds:
                try:
                    if not self.advance(name, deadline):
                        empty = False
                except Exception as exc:
                    self.fail(f"{name} cleanup: {exc}")
                    empty = False
            now = time.monotonic()
            if now >= deadline:
                break
            if empty:
                if quiet is None:
                    quiet = now
                elif now - quiet >= .25:
                    self.evidence["quiet_s"] = round(now - quiet, 6)
                    return
            else:
                quiet = None
            time.sleep(.025)
        self.fail("session cleanup deadline exceeded; residual processes possible")

    def finish(self, proc):
        try:
            if proc is not None:
                self.pid = proc.pid
                self.drain()
                if "scsynth" not in self.fds:
                    self.fail("scsynth ownership unverified; no child signal sent")
        except Exception as exc:
            self.fail(f"cleanup failed: {exc}")
        finally:
            if proc is not None:
                try:
                    reaped = proc.wait(timeout=0)
                    self.evidence["reaped_exit_code"] = reaped
                    self.reaped = True
                    observed = self.evidence.get("observed_exit_code")
                    if observed is not None and observed != reaped:
                        reason = f"sclang exit status mismatch: observed {observed}, reaped {reaped}"
                        self.fail(reason)
                        self.evidence.setdefault("finalization_error", reason)
                except Exception as exc:
                    self.fail(f"sclang reap failed: {exc}")
                    self.evidence.setdefault("finalization_error", f"sclang reap failed: {exc}")
            for fd in self.fds.values():
                try:
                    os.close(fd)
                except Exception as exc:
                    self.fail(f"pidfd close failed: {exc}")
            try:
                self.check()
            except Exception as exc:
                self.fail(str(exc))
            try:
                self.observer.close()
                self.evidence["close_verified"] = True
            except Exception as exc:
                self.fail(f"observer close: {exc}")
                self.evidence["close_verified"] = False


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
    monitor = proc if isinstance(proc, _Monitor) else None
    result: dict = {"scsynth_rss_kib_max": None, "scsynth_rss_samples": 0}
    status = 1
    completion_seen_at = None
    partial_since = None
    partial_attempts = 0
    try:
        deadline = (monitor.started if monitor else time.monotonic()) + timeout
        last_progress = time.time()
    except Exception as exc:
        result["error"] = f"supervisor initialization failed: {type(exc).__name__}: {exc}"
        result["server_pid_observed"] = None
        return status, result

    while True:
        try:
            if monitor:
                monitor.check()
            terminal = proc.poll() is not None
            observed = time.monotonic()
            if observed >= deadline:
                result.setdefault("error", "probe timed out")
                status = 3
                break
            if completion_seen_at is not None and observed - completion_seen_at >= 20:
                result.setdefault("error", "completion metadata written but sclang did not exit")
                break
            if terminal:
                break
            if monitor:
                monitor.discover()
                monitor.check()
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
                except json.JSONDecodeError as exc:
                    # The SC writer truncates then rewrites. Never use stale
                    # metadata or retry after exit, and keep checking callbacks.
                    if partial_since is None:
                        partial_since = monotonic_now
                    text = exc.doc.strip()
                    incomplete = not text or (text.startswith("{") and not text.endswith("}"))
                    if (monitor and incomplete and partial_attempts < 2
                            and monotonic_now - partial_since < .1):
                        partial_attempts += 1
                        monitor.evidence["metadata_retries"] = partial_attempts
                        monitor.check()
                        time.sleep(min(.05, poll_interval))
                        continue
                    result.setdefault("error", f"probe metadata malformed: {exc}")
                    break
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
                if monitor:
                    monitor.verify_metadata(meta, snapshot=True)
                    partial_since = None
                if isinstance(candidate, int):
                    identity = (monitor.identities["scsynth"] if monitor else
                                _capture_scsynth_identity(candidate, port, proc.pid))
                    if identity is not None:
                        result["scsynth_identity"] = identity
                        result["scsynth_pid"] = candidate
                        rss = None if meta.get("probe_completed") is True else _rss_kib(candidate)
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

            elif monitor and (partial_since is not None or monitor.evidence["snapshots"]):
                raise RuntimeError("probe metadata disappeared")
            elif monitor and "scsynth" in monitor.fds and _fd_exited(monitor.fds["scsynth"]):
                raise RuntimeError("scsynth exited before boot metadata")
            progress = out_dir / "progress.txt"
            if progress.exists():
                progress_mtime = progress.stat().st_mtime
                if progress_mtime > last_progress:
                    last_progress = progress_mtime
            if wall_now - last_progress > heartbeat_timeout:
                result.setdefault("error", "probe heartbeat stale")
                status = 3
                break
            if monitor:
                monitor.check()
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
        if monitor:
            monitor.check()
            monitor.verify_metadata(meta)
            if not monitor.evidence["snapshots"]:
                raise RuntimeError("no live JACK target snapshot")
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
    interrupted = []
    previous = {}

    def request_abort(signum, _frame):
        if not interrupted:
            interrupted.append(int(signum))

    try:
        for sig in (signal.SIGINT, signal.SIGTERM):
            previous[sig] = signal.signal(sig, request_abort)
        status, details = _execute(args, out_dir, interrupted)
    except Exception as exc:
        status, details = 1, {"error": f"{type(exc).__name__}: {exc}", "verdict": "FAIL"}
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    if interrupted:
        status = 1
        details.update(verdict="FAIL", interrupt_signal=interrupted[0])
        details.setdefault("error", f"received signal {interrupted[0]}")
    return status, details


def _execute(args, out_dir, interrupted):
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
    monitor = None
    status = 1
    evidence = {}
    details = dict(mode=args.mode, port=port, jack_server=jack_name,
                   jack_client_name=client_name, nn_buffer=args.bufsize,
                   nn_warmup=args.warmup, output=str(out_dir), monitoring=evidence)
    cleanup_errors = []
    try:
        os.environ.pop("JACK_START_SERVER", None)
        if os.environ.get("JACK_NO_START_SERVER") != "1":
            raise RuntimeError("JACK_NO_START_SERVER=1 is required")
        evidence["native_adapter"] = _preflight_runtime()
        details["model_sha256"] = sha256_file(args.model)

        child_env = dict(env, FP_STAB_MODE=args.mode, FP_STAB_MODEL=str(args.model),
                         FP_STAB_OUT=str(out_dir), FP_STAB_PORT=str(port),
                         FP_STAB_SR=str(args.sr), FP_STAB_BLOCKSIZE=str(args.period),
                         FP_STAB_BUFSIZE=str(args.bufsize), FP_STAB_WARMUP=str(args.warmup),
                         FP_STAB_CYCLES=str(args.cycles), FP_STAB_DURATION=str(args.duration),
                          FP_STAB_JACK_SERVER=jack_name,
                          FP_STAB_JACK_NAME=client_name)
        observer = JackObserver(jack_name, args.sr, args.period)
        try:
            monitor = _Monitor(port, client_name, observer, interrupted, evidence, args.mode)
            details["jack_configuration"] = observer.configuration
            with (out_dir / "sclang.log").open("w") as log:
                monitor.check()
                process_started = time.monotonic()
                sc_proc = subprocess.Popen(
                    ["sclang", str(ROOT / "stability_probe.scd")],
                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                    cwd=out_dir, env=child_env, start_new_session=True,
                )
                monitor.attach(sc_proc)
                status, result = supervise_probe(
                    monitor, out_dir, port, args.timeout, args.heartbeat_timeout, .05,
                )
                details.update(result)
                details["supervisor_wall_clock_s"] = round(time.monotonic() - process_started, 3)
                if status == 0:
                    monitor.check()
                    # Preserve the pre-cleanup log boundary without postponing
                    # shutdown for WAV analysis. The live log remains separate.
                    initial_log = out_dir / "sclang.initial.log"
                    initial_log.write_bytes((out_dir / "sclang.log").read_bytes())
        finally:
            if monitor is None:
                observer.close()
            else:
                monitor.finish(sc_proc)
                cleanup_errors.extend(monitor.errors)
                if "finalization_error" in evidence:
                    details["finalization_error"] = evidence["finalization_error"]
                server = monitor.identities.get("scsynth")
                if server:
                    details.update(scsynth_identity=server, scsynth_pid=server["pid"],
                                   server_pid_observed=server["pid"])
                if "sclang" in monitor.identities:
                    details["sclang_identity"] = monitor.identities["sclang"]
        if status == 0:
            verify_sc_client_name(initial_log, client_name)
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
                else args.cycles, args.sr, calibration, initial_log,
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
            if evidence["signals"]:
                status = 1
                details["error"] = "process termination required after reported completion"
    except Exception as exc:
        # A supervisor/verifier exception is never a successful/inconclusive run.
        status = 1
        details.setdefault("error", f"{type(exc).__name__}: {exc}")
    finally:
        try:
            meta_path = out_dir / "meta.json"
            if sc_proc is not None and meta_path.exists():
                metadata = json.loads(meta_path.read_text())
                if not isinstance(metadata, dict):
                    raise ValueError("metadata must be a JSON object")
                monitor.verify_metadata(metadata)
                if status in (0, 2) and metadata.get("probe_completed") is not True:
                    raise ValueError("completion metadata changed")
            elif status in (0, 2):
                raise ValueError("completion metadata missing")
        except Exception as exc:
            details["metadata_cleanup_error"] = f"{type(exc).__name__}: {exc}"
            cleanup_errors.append(f"could not verify cleanup metadata: {details['metadata_cleanup_error']}")
        if cleanup_errors:
            status = 1
            details["cleanup_error"] = "; ".join(cleanup_errors)
            details["error"] = "; ".join(filter(None, [details.get("error"), details["cleanup_error"]]))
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
            details["finalization_error"] = "; ".join(filter(None, [
                details.get("finalization_error"), f"runtime log inspection failed: {scanner_error}"]))
            cleanup_errors.append(details["finalization_error"])
            details["cleanup_error"] = "; ".join(cleanup_errors)
            status = 1
        process_exited = monitor is not None and monitor.reaped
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
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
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
    checks = parser.add_mutually_exclusive_group()
    checks.add_argument("--compile-only", action="store_true")
    checks.add_argument("--check-observer-native", action="store_true",
                        help="check native adapter symbols and print path and hash without JACK")
    args = parser.parse_args(argv)
    if args.check_observer_native:
        try:
            print(json.dumps(_preflight_native_adapter()))
        except Exception as exc:
            print(f"Native adapter check failed: {exc}", file=sys.stderr)
            return 1
        return 0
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
