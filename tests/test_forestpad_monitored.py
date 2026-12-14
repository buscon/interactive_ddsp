"""Hermetic runtime tests: scripted clock, process table, observer and pidfds."""
import json
from pathlib import Path
import signal
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from forestpad_stability import run_harness as h

REAL_SESSION_MEMBERS = h._session_members


def identity(pid, **changes):
    row = dict(pid=pid, session_id=101, pgrp=101, ppid=99 if pid == 101 else 1, start_time=100,
               executable="sclang" if pid == 101 else "scsynth",
               argv=["sclang"] if pid == 101 else ["scsynth", "-u", "49999"])
    row.update(changes)
    return row


@pytest.fixture
def rig(monkeypatch, tmp_path):
    r = SimpleNamespace(now=0., rows={101: identity(101)}, dead=set(), handles={},
                        events=[], handlers={}, sent=[], fault=None, ignore=set(),
                        step=lambda: None, spawned=False, snapshots=0)

    def sleep(seconds):
        r.now += seconds
        r.step()

    def install(sig, handler):
        old = r.handlers.get(sig)
        r.handlers[sig] = handler
        return old

    def send(fd, sig):
        row = r.handles[fd]
        pid = row["pid"]
        assert row == r.rows[pid] and pid not in r.dead
        r.sent.append((pid, sig, r.now))
        if (pid, sig) not in r.ignore:
            r.dead.add(pid)

    def open_fd(pid):
        fd = pid + 1000
        assert fd not in r.handles
        r.handles[fd] = identity(pid) if pid == 99 else dict(r.rows[pid])
        return fd

    class Observer:
        configuration = dict(server="lab", sample_rate=48000, period_frames=256)

        def __init__(self, *args):
            assert args == ("lab", 48000, 256)
            r.events.append("armed")

        def check(self):
            r.events.append("check")
            if r.fault is not None:
                raise RuntimeError(r.fault)

        def snapshot(self, target):
            assert target == r.target
            r.snapshots += 1
            if getattr(r, "bad_snapshot", False):
                raise RuntimeError("unexpected ports")
            return {"inputs": ["in_1", "in_2"], "outputs": ["out_1", "out_2"]}

        def close(self):
            r.events.append("closed")
            if getattr(r, "late", False):
                raise RuntimeError("late connection")

    def wait(timeout):
        assert 101 in r.dead
        r.events.append("reaped")
        return getattr(r, "reap_code", 0)

    def launch(*args, **kw):
        assert kw["start_new_session"] and r.events[-1] == "check"
        r.spawned = True
        r.target = kw["env"]["FP_STAB_JACK_NAME"]
        kw["stdout"].write(f"JackDriver: client name is '{r.target}'\n")
        kw["stdout"].flush()
        r.events.append("launch")
        r.step()
        return SimpleNamespace(pid=101, wait=wait)

    def members(leader):
        assert "reaped" not in r.events
        return [v for k, v in r.rows.items() if k != 101 and k not in r.dead
                and v["session_id"] == leader["pid"]]

    def metadata(done=False, pid=202, mode="cycle"):
        (tmp_path / "meta.json").write_text(json.dumps(dict(
            server_pid=pid, port=49999, jack_name=r.target, mode=mode,
            probe_completed=done)))

    r.meta = metadata
    r.run = lambda: h.execute(SimpleNamespace(
        sr=48000, period=256, bufsize=1024, warmup=4, model=tmp_path / "model",
        mode="cycle", duration=1, cycles=1, timeout=3, heartbeat_timeout=10,
        calibration=None), tmp_path)
    monkeypatch.setenv("JACK_DEFAULT_SERVER", "lab")
    monkeypatch.setenv("JACK_NO_START_SERVER", "1")
    monkeypatch.setattr(h, "allocate_port", lambda: 49999)
    monkeypatch.setattr(h, "JackObserver", Observer)
    monkeypatch.setattr(h, "_preflight_native_adapter", lambda: {"path": "fake.so"})
    monkeypatch.setattr(h, "_leader_stat", lambda pid: dict(
        r.rows[pid], ppid=99, state="Z" if pid in r.dead else "S"))
    monkeypatch.setattr(h, "time", SimpleNamespace(monotonic=lambda: r.now,
                                                  time=lambda: r.now, sleep=sleep))
    monkeypatch.setattr(h, "signal", SimpleNamespace(
        signal=install, SIGINT=signal.SIGINT, SIGTERM=signal.SIGTERM,
        getsignal=lambda sig: signal.SIG_DFL, SIGCHLD=signal.SIGCHLD, SIG_DFL=signal.SIG_DFL,
        SIGKILL=signal.SIGKILL, pidfd_send_signal=send))
    monkeypatch.setattr(h, "subprocess", SimpleNamespace(
        Popen=launch, DEVNULL=-3, STDOUT=-2))
    def waitid(kind, pid, flags):
        assert flags == 13
        if pid == 99:
            raise ChildProcessError()
        return SimpleNamespace(si_code=1, si_status=0) if 101 in r.dead else None
    monkeypatch.setattr(h, "os", SimpleNamespace(
        environ=h.os.environ, pidfd_open=open_fd, close=r.handles.pop, getpid=lambda: 99,
        waitid=waitid, P_PID=1, WEXITED=4, WNOWAIT=8,
        WNOHANG=1, CLD_EXITED=1))
    monkeypatch.setattr(h, "_session_members", members)
    monkeypatch.setattr(h, "_process_identity", lambda pid: (
        dict(r.rows[pid]) if pid in r.rows and pid not in r.dead else None))
    monkeypatch.setattr(h, "_fd_exited", lambda fd: r.handles[fd]["pid"] in r.dead)
    monkeypatch.setattr(h, "_rss_kib", lambda pid: 123)
    monkeypatch.setattr(h, "sha256_file", lambda path: "abc")
    monkeypatch.setattr(h, "analyze_capture", lambda *a: ("INCONCLUSIVE", {}))
    yield r
    assert not r.handles and not any(r.handlers.values())


def test_prelaunch_failure(rig):
    rig.fault = "observer down"
    status, report = rig.run()
    assert status == 1 and not rig.spawned and "observer down" in report["error"]
    assert rig.events[-1] == "closed"


@pytest.mark.parametrize("failure", ["kernel", "handler", "observer", "empty"])
def test_preflight_refuses_unavailable_protection(rig, monkeypatch, failure):
    def denied(*a):
        raise PermissionError("denied")
    if failure == "kernel":
        monkeypatch.setattr(h.os, "pidfd_open", denied)
    elif failure == "handler":
        monkeypatch.setattr(h.signal, "getsignal", lambda sig: signal.SIG_IGN)
    elif failure == "observer":
        monkeypatch.setattr(h, "JackObserver", denied)
    else:
        rig.fault = ""
    status, report = rig.run()
    assert status == 1 and not rig.spawned and report["verdict"] == "FAIL"


def test_no_signal_on_unverified_leader(rig):
    rig.rows[101] = identity(101, session_id=42)
    status, report = rig.run()
    assert status == 1 and "ownership unverified" in report["cleanup_error"]
    assert not rig.sent and rig.events[-1] == "closed"


@pytest.mark.parametrize("misses", [1, 3])
def test_initial_leader_identity_temporarily_unreadable(rig, monkeypatch, misses):
    rig.rows[202] = identity(202)
    original = h._process_identity
    reads = []
    def flaky(pid):
        if pid == 101:
            reads.append(rig.now)
            if len(reads) <= misses:
                return None
        return original(pid)
    monkeypatch.setattr(h, "_process_identity", flaky)
    status, report = rig.run()
    assert status == 1 and "could not verify launched sclang" in report["error"]
    assert len(reads) >= misses + 3  # capture, post-open check, pre-signal check
    assert [(p, sig) for p, sig, _ in rig.sent] == [(101, signal.SIGTERM), (202, signal.SIGTERM)]
    assert rig.dead == {101, 202} and rig.now < 1
    assert report["monitoring"]["quiet_s"] >= .25 and "reaped" in rig.events


@pytest.mark.parametrize("fault", ["permanent", "ppid", "stat_change", "wrong_exe", "lost_child"])
def test_leader_recovery_never_uses_stat_alone(rig, monkeypatch, fault):
    original = h._process_identity
    reads = []
    def flaky(pid):
        reads.append(pid)
        if len(reads) == 1 or fault == "permanent":
            return None
        if len(reads) == 2:
            if fault == "ppid":
                return identity(101, ppid=55)
            if fault == "wrong_exe":
                return identity(101, executable="sh")
            if fault == "stat_change":
                rig.rows[101] = identity(101, start_time=101)
                return None
        return original(pid)
    monkeypatch.setattr(h, "_process_identity", flaky)
    if fault == "lost_child":
        def lost(*args):
            raise ChildProcessError("lost child")
        monkeypatch.setattr(h.os, "waitid", lost)
    status, report = rig.run()
    assert status == 1 and report["cleanup_error"] and not rig.sent
    assert rig.now < 7.1


@pytest.mark.parametrize("escalate", [False, True])
def test_retry_unreadable_server_before_signal_on_same_handle(rig, monkeypatch, escalate):
    rig.rows[202] = identity(202)
    rig.step = lambda: setattr(rig, "fault", "connection")
    if escalate:
        rig.ignore.add((202, signal.SIGTERM))
    original = h._process_identity
    reads = []
    def flaky(pid):
        if pid == 202:
            reads.append((rig.now, rig.handles[1202]))
            # First read validates pidfd. The next is TERM, then KILL.
            if len(reads) == (3 if escalate else 2):
                return None
        return original(pid)
    monkeypatch.setattr(h, "_process_identity", flaky)
    status, report = rig.run()
    assert status == 1 and "connection" in report["error"]
    assert all(handle is reads[0][1] for _, handle in reads)
    assert reads[-1][0] > reads[-2][0]
    assert [sig for pid, sig, _ in rig.sent if pid == 202] == (
        [signal.SIGTERM, signal.SIGKILL] if escalate else [signal.SIGTERM])
    assert rig.dead == {101, 202} and rig.now < 3
    assert report["monitoring"]["quiet_s"] >= .25


@pytest.mark.parametrize("fault", ["unreadable", "wrong_port", "ambiguous", "deadline"])
def test_no_retry_authorization_on_mismatch_or_expiry(rig, monkeypatch, fault):
    rig.rows[202] = identity(202)
    rig.step = lambda: setattr(rig, "fault", "shutdown")
    original = h._process_identity
    reads = []
    def flaky(pid):
        if pid == 202:
            reads.append(rig.now)
            if len(reads) == 2:
                if fault == "wrong_port":
                    return identity(202, argv=["scsynth", "-u", "1234"])
                if fault == "ambiguous":
                    rig.rows[203] = identity(203)
                return None
            if len(reads) > 2:
                if fault == "unreadable":
                    return None
                if fault == "deadline":
                    rig.now = 7.
        return original(pid)
    monkeypatch.setattr(h, "_process_identity", flaky)
    status, report = rig.run()
    assert status == 1 and "deadline" in report["cleanup_error"]
    assert [p for p, *_ in rig.sent] == [101] and rig.now < 7.1
    if fault in ("unreadable", "deadline"):
        assert len(reads) > 2


@pytest.mark.parametrize("code", [9, -15])
def test_reap_disagrees_with_observed_terminal_status(rig, code):
    rig.rows[202] = identity(202)
    rig.reap_code = code
    def step():
        rig.meta(rig.now >= 1)
        if rig.now >= 1:
            rig.dead.add(202)
        if rig.now >= 1.1:
            rig.dead.add(101)
    rig.step = step
    status, report = rig.run()
    assert status == 1 and report["verdict"] == "FAIL"
    assert report["probe_exit_code"] == 0 and report["monitoring"]["reaped_exit_code"] == code
    assert "exit status mismatch" in report["cleanup_error"]
    assert not report["runtime_log"]["log_complete"]


@pytest.mark.parametrize("early_exit,deny_wait", [(True, False), (True, True), (False, True)])
def test_recover_session_despite_attach_or_wait_failure(rig, monkeypatch, early_exit, deny_wait):
    rig.rows[202] = identity(202)
    if early_exit:
        rig.dead.add(101)
    if deny_wait:
        original = h.os.waitid
        def waitid(kind, pid, flags):
            if pid == 101:
                raise PermissionError("wait denied")
            return original(kind, pid, flags)
        monkeypatch.setattr(h.os, "waitid", waitid)
    status, report = rig.run()
    assert status == 1 and report["verdict"] == "FAIL"
    assert [pid for pid, *_ in rig.sent] == ([202] if early_exit else [101, 202])
    assert report["monitoring"]["quiet_s"] >= .25
    assert rig.events.index("reaped") < rig.events.index("closed")


@pytest.mark.parametrize("change", [{"ppid": 555}, {"session_id": 666}, {"pgrp": 0}])
def test_unreserved_zombie_does_not_authorize_discovery(rig, monkeypatch, change):
    rig.dead.add(101)
    rig.rows[202] = identity(202)
    original = h._leader_stat
    monkeypatch.setattr(h, "_leader_stat", lambda pid: dict(original(pid), **change))
    status, report = rig.run()
    assert status == 1 and report["cleanup_error"] and not rig.sent


@pytest.mark.parametrize("pid", [101, 202])
def test_transient_pidfd_open_retried_only_in_cleanup(rig, monkeypatch, pid):
    rig.rows[202] = identity(202)
    original = h.os.pidfd_open
    attempts = []
    def flaky(candidate):
        if candidate == pid:
            attempts.append(candidate)
            if len(attempts) == 1:
                raise InterruptedError("transient")
        return original(candidate)
    monkeypatch.setattr(h.os, "pidfd_open", flaky)
    status, report = rig.run()
    assert status == 1 and "could not pin" in report["error"]
    assert len(attempts) == 2 and sorted(rig.dead) == [101, 202]


def test_transient_pin_does_not_adopt_replacement(rig, monkeypatch):
    rig.rows[202] = identity(202)
    original = h.os.pidfd_open
    def flaky(pid):
        if pid == 202:
            del rig.rows[202]
            rig.rows[203] = identity(203)
            raise InterruptedError()
        return original(pid)
    monkeypatch.setattr(h.os, "pidfd_open", flaky)
    status, report = rig.run()
    assert status == 1 and report["cleanup_error"]
    assert [pid for pid, *_ in rig.sent] == [101]


def test_wait_denial_prevents_launch(rig, monkeypatch):
    def denied(*args):
        raise PermissionError("wait denied")
    monkeypatch.setattr(h.os, "waitid", denied)
    status, report = rig.run()
    assert status == 1 and not rig.spawned and "wait denied" in report["error"]


def test_echild_prevents_new_discovery(rig, monkeypatch):
    rig.rows[202] = identity(202)
    def lost(*args):
        raise ChildProcessError("no longer a child")
    monkeypatch.setattr(h.os, "waitid", lost)
    status, report = rig.run()
    assert status == 1 and "reservation lost" in report["cleanup_error"]
    assert report["monitoring"]["scans"] == 0
    assert [pid for pid, *_ in rig.sent] == [101]


def test_leader_pin_retry_independent_of_scan_failure(rig, monkeypatch):
    original = h.os.pidfd_open
    attempts = []
    def flaky(pid):
        if pid == 101 and not attempts:
            attempts.append(pid)
            raise InterruptedError()
        return original(pid)
    def denied(leader):
        raise PermissionError("cannot scan")
    monkeypatch.setattr(h.os, "pidfd_open", flaky)
    monkeypatch.setattr(h, "_session_members", denied)
    status, report = rig.run()
    assert status == 1 and "cannot scan" in report["cleanup_error"]
    assert [pid for pid, *_ in rig.sent] == [101]


def test_deadline_crossed_in_terminal_poll(rig, monkeypatch):
    rig.rows[202] = identity(202)
    original = h.os.waitid
    def waitid(kind, pid, flags):
        if pid == 101 and rig.now >= 1:
            rig.now = max(rig.now, 3.)
            rig.dead.update([101, 202])
        return original(kind, pid, flags)
    monkeypatch.setattr(h.os, "waitid", waitid)
    rig.step = lambda: rig.meta(rig.now >= 1)
    status, report = rig.run()
    assert status == 3 and "timed out" in report["error"]
    assert not report.get("normal_completion")


@pytest.mark.parametrize("case", ["partial", "permanent", "wrong_mode", "late_mode"])
def test_metadata_race_and_mode(rig, tmp_path, case):
    rig.rows[202] = identity(202)
    def step():
        if case == "permanent" or (case == "partial" and rig.now == 0):
            (tmp_path / "meta.json").write_text('{"server_pid":')
            return
        wrong = case == "wrong_mode" or (case == "late_mode" and rig.now >= 1.15)
        rig.meta(rig.now >= 1, mode="continuous" if wrong else "cycle")
        if rig.now >= 1:
            rig.dead.add(202)
        if rig.now >= 1.1:
            rig.dead.add(101)
    rig.step = step
    status, report = rig.run()
    if case == "partial":
        assert status == 2 and report["monitoring"]["metadata_retries"] == 1
    else:
        assert status == 1 and "metadata" in report["error"]
        if case == "permanent":
            assert rig.sent[0][2] <= .15


def test_initial_analysis_is_independent_of_late_cleanup_log(rig, tmp_path, monkeypatch):
    rig.rows[202] = identity(202)
    def step():
        rig.meta(rig.now >= 1)
        if rig.now >= 1:
            rig.dead.add(202)
        if rig.now >= 1.1:
            rig.dead.add(101)
        if 1.15 <= rig.now < 1.175:
            with (tmp_path / "sclang.log").open("a") as stream:
                stream.write("ERROR: late failure\n")
    rig.step = step
    def analyze(*args):
        assert rig.events[-1] == "closed"
        return "INCONCLUSIVE", h.inspect_runtime_log(args[-1])
    monkeypatch.setattr(h, "analyze_capture", analyze)
    status, report = rig.run()
    assert status == 1 and report["initial_runtime_log"]["log_errors"] == []
    assert report["runtime_log"]["log_errors"] == ["ERROR: late failure"]
    assert report["runtime_log"]["log_complete"]


def test_native_adapter_preflight(tmp_path, monkeypatch, capsys):
    path = tmp_path / "observer.so"
    monkeypatch.setenv("FORESTPAD_JACK_OBSERVER_NATIVE", str(path))
    lib = SimpleNamespace()
    monkeypatch.setattr(h.ctypes, "CDLL", lambda name: lib)
    with pytest.raises(RuntimeError, match="FORESTPAD_JACK_OBSERVER_NATIVE"):
        h._preflight_native_adapter()
    assert h.main(["--check-observer-native"]) == 1
    path.write_bytes(b"synthetic")
    with pytest.raises(RuntimeError, match="forestpad_latch"):
        h._preflight_native_adapter()
    for symbol in ("forestpad_latch_new", "forestpad_latch_free", "forestpad_latch_take",
                   "forestpad_shutdown_callback"):
        setattr(lib, symbol, lambda: None)
    evidence = h._preflight_native_adapter()
    assert evidence["path"] == str(path) and evidence["sha256"] == h.sha256_file(path)
    assert h.main(["--check-observer-native"]) == 0
    assert json.loads(capsys.readouterr().out) == evidence


def test_unavailable_adapter_blocks_observer_and_launch(rig, monkeypatch):
    def failed():
        raise RuntimeError("native adapter unavailable")
    monkeypatch.setattr(h, "_preflight_native_adapter", failed)
    status, report = rig.run()
    assert status == 1 and "native adapter unavailable" in report["error"]
    assert not rig.events and not rig.spawned


def test_initial_analysis_survives_cleanup_failure(rig, monkeypatch):
    rig.rows[202] = identity(202)
    def step():
        rig.meta(rig.now >= 1)
        if rig.now >= 1:
            rig.dead.add(202)
        if rig.now >= 1.1:
            rig.dead.add(101)
    rig.step = step
    original = h.os.waitid
    def flaky(kind, pid, flags):
        if rig.now >= 1.2:
            raise PermissionError("poll unavailable")
        return original(kind, pid, flags)
    monkeypatch.setattr(h.os, "waitid", flaky)
    status, report = rig.run()
    assert status == 1 and report["initial_runtime_verdict"] == "INCONCLUSIVE"
    assert "poll unavailable" in report["finalization_error"]
    assert not report["runtime_log"]["log_complete"]


def test_cleanup_rejects_late_quiet_observation(rig, monkeypatch):
    rig.rows[202] = identity(202)
    rig.step = lambda: setattr(rig, "fault", "shutdown")
    original = h._session_members
    def slow(leader):
        if rig.now >= .25:
            rig.now = 7.
        return original(leader)
    monkeypatch.setattr(h, "_session_members", slow)
    status, report = rig.run()
    assert status == 1 and "deadline" in report["cleanup_error"]
    assert "quiet_s" not in report["monitoring"]


def test_pin_revalidation_rejects_reuse(rig, monkeypatch):
    rig.rows[202] = identity(202)
    original = h.os.pidfd_open
    def replace(pid):
        fd = original(pid)
        if pid == 202:
            rig.rows[202] = identity(202, start_time=rig.rows[202]["start_time"] + 1)
        return fd
    monkeypatch.setattr(h.os, "pidfd_open", replace)
    status, report = rig.run()
    assert status == 1 and "pin scsynth" in report["error"]
    assert [pid for pid, *_ in rig.sent] == [101]


@pytest.mark.parametrize("delay", [0, .1, .4])
def test_early_abort_and_late_exec(rig, delay):
    def step():
        rig.fault = "connection"
        rig.rows[202] = identity(202, executable="sh") if rig.now < delay else identity(202)
    rig.step = step
    status, report = rig.run()
    assert status == 1 and "connection" in report["error"]
    assert [(p, s) for p, s, t in rig.sent] == [(101, signal.SIGTERM), (202, signal.SIGTERM)]
    assert rig.now >= delay + .25 and rig.events.index("reaped") < rig.events.index("closed")
    assert report["server_pid_observed"] == 202


@pytest.mark.parametrize("bad", [
    {"argv": ["scsynth", "-u", "49999", "-u", "50000"]},
    {"argv": ["scsynth", "-u", "", "49999"]},
    {"start_time": 99}, {"session_id": 666}, {"executable": "sh"},
])
def test_no_unowned_signal(rig, bad):
    rig.rows[202] = identity(202, **bad)
    rig.step = lambda: setattr(rig, "fault", "shutdown")
    status, report = rig.run()
    assert status == 1 and report["cleanup_error"] and rig.now < 7.1
    assert [p for p, *_ in rig.sent] == [101]


def test_multiple_candidates_never_pick_first(rig):
    rig.rows.update({202: identity(202), 203: identity(203)})
    status, report = rig.run()
    assert status == 1 and "ambiguous" in report["error"]
    assert [p for p, *_ in rig.sent] == [101]


def test_reused_pid_during_escalation(rig):
    rig.rows[202] = identity(202)
    rig.ignore.add((202, signal.SIGTERM))
    def step():
        rig.fault = "shutdown"
        if rig.now >= .1:
            rig.rows[202] = identity(202, start_time=200)
    rig.step = step
    status, report = rig.run()
    assert status == 1 and report["cleanup_error"]
    assert all(s == signal.SIGTERM for _, s, _ in rig.sent)


@pytest.mark.parametrize("change", ["executable", "port"])
def test_observed_contradiction_during_term_grace_blocks_later_kill(rig, change):
    rig.rows[202] = identity(202)
    rig.ignore.add((202, signal.SIGTERM))
    contradicted = []

    def step():
        rig.fault = "shutdown"
        if .1 <= rig.now < 1:
            rig.rows[202] = (
                identity(202, executable="other") if change == "executable"
                else identity(202, argv=["scsynth", "-u", "1234"]))
            contradicted.append(rig.now)
        else:
            rig.rows[202] = identity(202)

    rig.step = step
    status, report = rig.run()
    assert status == 1 and len(contradicted) > 5
    assert "identity contradicted" in report["cleanup_error"]
    assert "deadline" in report["cleanup_error"]
    assert [sig for pid, sig, _ in rig.sent if pid == 202] == [signal.SIGTERM]
    assert report["monitoring"]["signals"]
    assert not report["runtime_log"]["log_complete"]


@pytest.mark.parametrize("change", ["executable", "port"])
@pytest.mark.parametrize("unreadable_first", [False, True])
@pytest.mark.parametrize("pending", [False, True])
def test_actual_scanner_retains_contradiction_before_unreadable_member(
        rig, monkeypatch, tmp_path, change, unreadable_first, pending):
    rig.rows[202] = identity(202)
    rig.ignore.add((202, signal.SIGTERM))
    if pending:
        original_open = h.os.pidfd_open
        def delayed_pin(pid):
            if pid == 202:
                raise InterruptedError("synthetic pin unavailable")
            return original_open(pid)
        monkeypatch.setattr(h.os, "pidfd_open", delayed_pin)
    proc = tmp_path / "fake_proc"
    proc.mkdir()
    for pid in (202, 203):
        directory = proc / str(pid)
        directory.mkdir()
        (directory / "stat").write_text(
            f"{pid} (scsynth) S 101 101 101 " + "0 " * 15 + "100")

    scans = []
    original_identity = h._process_identity

    def read_identity(pid):
        if pid == 203:
            scans.append(rig.now)
            return None
        return original_identity(pid)

    class Entries:
        def __enter__(self):
            entries = [SimpleNamespace(name="202", path=str(proc / "202"))]
            if .1 <= rig.now < 1:
                unreadable = SimpleNamespace(name="203", path=str(proc / "203"))
                if unreadable_first:
                    entries.insert(0, unreadable)
                else:
                    entries.append(unreadable)
            return iter(entries)
        def __exit__(self, *_args):
            pass

    monkeypatch.setattr(h.os, "scandir", lambda _root: Entries(), raising=False)
    monkeypatch.setattr(h, "_process_identity", read_identity)
    monkeypatch.setattr(h, "_session_members", lambda leader: REAL_SESSION_MEMBERS(leader, proc))

    def step():
        rig.fault = "shutdown"
        if .1 <= rig.now < 1:
            rig.rows[202] = (
                identity(202, executable="other") if change == "executable"
                else identity(202, argv=["scsynth", "-u", "1234"]))
        else:
            rig.rows[202] = identity(202)

    rig.step = step
    status, report = rig.run()
    assert len(scans) > 5
    assert status == 1
    assert "identity contradicted" in report["cleanup_error"]
    assert "unreadable session member 203" in report["cleanup_error"]
    assert [sig for pid, sig, _ in rig.sent if pid == 202] == (
        [] if pending else [signal.SIGTERM])
    assert not report["runtime_log"]["log_complete"]


def test_signal_latched_and_independent_grace(rig):
    rig.ignore.update((p, signal.SIGTERM) for p in (101, 202))
    def step():
        rig.handlers[signal.SIGINT](signal.SIGINT, None)
        if rig.now >= .3:
            rig.rows[202] = identity(202)
    rig.step = step
    status, report = rig.run()
    assert status == 1 and "signal" in report["error"]
    for pid in (101, 202):
        term, kill = [(s, t) for p, s, t in rig.sent if p == pid]
        assert term[0] == signal.SIGTERM and kill[0] == signal.SIGKILL
        assert 2 <= kill[1] - term[1] < 2.1


def test_timeout_and_unresponsive_child(rig):
    rig.rows[202] = identity(202)
    rig.ignore.update((202, s) for s in (signal.SIGTERM, signal.SIGKILL))
    status, report = rig.run()
    assert status == 1 and "timed out" in report["error"]
    assert not report["runtime_log"]["log_complete"]
    assert "deadline" in report["cleanup_error"] and 10 <= rig.now < 10.2


def test_scan_failure_does_not_skip_pinned_cleanup(rig, monkeypatch):
    rig.rows[202] = identity(202)
    original = h._session_members
    def scan(leader):
        if rig.now >= .1:
            raise PermissionError("scan denied")
        return original(leader)
    monkeypatch.setattr(h, "_session_members", scan)
    status, report = rig.run()
    assert status == 1 and "scan denied" in report["cleanup_error"]
    assert [pid for pid, *_ in rig.sent] == [101, 202]


def test_leader_signal_error_does_not_skip_child(rig, monkeypatch):
    rig.rows[202] = identity(202)
    rig.step = lambda: setattr(rig, "fault", "connection")
    send = h.signal.pidfd_send_signal
    def deny_leader(fd, sig):
        if rig.handles[fd]["pid"] == 101:
            raise PermissionError("could not signal leader")
        send(fd, sig)
    monkeypatch.setattr(h.signal, "pidfd_send_signal", deny_leader)
    status, report = rig.run()
    assert status == 1 and "could not signal leader" in report["cleanup_error"]
    assert [pid for pid, *_ in rig.sent] == [202]
    assert not report["runtime_log"]["log_complete"]


def test_no_snapshot_no_completion(rig):
    rig.rows[202] = identity(202)
    def step():
        rig.meta(True)
        if rig.now >= 1:
            rig.dead.update((101, 202))
    rig.step = step
    status, report = rig.run()
    assert status == 1 and "no live JACK target snapshot" in report["error"]


def test_cli_persists_abort_and_observer_teardown_evidence(rig, tmp_path):
    out = tmp_path / "run"
    model = tmp_path / "model"
    model.write_bytes(b"mock")
    rig.rows[202] = identity(202)
    rig.late = True
    def step():
        if rig.now == 0:
            (out / "meta.json").write_text("{")
        elif rig.now > .1:
            rig.handlers[signal.SIGTERM](signal.SIGTERM, None)
    rig.step = step
    status = h.main(["--out", str(out), "--model", str(model), "--cycles", "1"])
    report = json.loads((out / "report.json").read_text())
    assert status == report["harness_exit_code"] == 1
    assert report["runtime_verdict"] == "FAIL"
    assert "metadata malformed" in report["error"] and "late connection" in report["error"]
    assert report["interrupt_signal"] == signal.SIGTERM
    assert report["monitoring"]["close_verified"] is False
    assert [item["pid"] for item in report["monitoring"]["signals"]] == [101, 202]


def test_session_scan_filters_before_proc_identity(tmp_path, monkeypatch):
    for pid, session, state in ((101, 101, "S"), (202, 101, "S"), (203, 101, "Z"),
                                (204, 500, "S")):
        path = tmp_path / str(pid)
        path.mkdir()
        (path / "stat").write_text(f"{pid} (a ) b) {state} 1 101 {session} " + "0 " * 15 + "100")
    (tmp_path / "205").mkdir()
    (tmp_path / "self").mkdir()
    reads = []
    def read(pid):
        reads.append(pid)
        return identity(pid)
    monkeypatch.setattr(h, "_process_identity", read)
    assert list(h._session_members(identity(101), tmp_path)) == [identity(202)]
    assert reads == [202]
    monkeypatch.setattr(h, "_process_identity", lambda pid: None)
    with pytest.raises(RuntimeError, match="unreadable"):
        list(h._session_members(identity(101), tmp_path))


@pytest.mark.parametrize("flags", [0, h.select.POLLIN, h.select.POLLHUP, h.select.POLLNVAL])
def test_pidfd_poll(flags, monkeypatch):
    monkeypatch.setattr(h, "select", SimpleNamespace(
        POLLIN=h.select.POLLIN, POLLHUP=h.select.POLLHUP, POLLERR=h.select.POLLERR,
        POLLNVAL=h.select.POLLNVAL, poll=lambda: SimpleNamespace(
            register=lambda *a: None, poll=lambda timeout: [(55, flags)] if flags else [])))
    if flags == h.select.POLLNVAL:
        with pytest.raises(RuntimeError):
            h._fd_exited(55)
    else:
        assert h._fd_exited(55) == bool(flags)


@pytest.mark.parametrize("case", ["normal", "late", "snapshot", "mismatch", "cleanup"])
def test_monitored_completion(rig, case):
    rig.late = case == "late"
    rig.bad_snapshot = case == "snapshot"
    rig.rows[202] = identity(202)
    def step():
        if rig.now >= 1.1:
            rig.dead.add(101)
        if rig.now >= 1:
            rig.dead.add(202)
        if case == "cleanup" and rig.now > 1.2:
            rig.fault = "cleanup event"
        rig.meta(rig.now >= 1, 333 if case == "mismatch" else 202)
    rig.step = step
    status, report = rig.run()
    assert status == (2 if case == "normal" else 1), report
    if case == "normal":
        assert report["runtime_log"]["log_complete"] and rig.snapshots > 1
        assert not rig.sent and report["verdict"] == "INCONCLUSIVE"
    else:
        assert report["verdict"] == "FAIL"
        assert {"late": "late connection", "snapshot": "unexpected ports",
                "mismatch": "metadata", "cleanup": "cleanup event"}[case] in report["error"]
