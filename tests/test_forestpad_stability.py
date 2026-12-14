"""Synthetic-only tests for the experimental ForestPad capture harness."""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from forestpad_stability import run_harness
from forestpad_stability.verify_wav import analyze_capture


@pytest.fixture(autouse=True)
def offline_safety(monkeypatch):
    """Block real JACK, child processes, signals, and process discovery."""
    def forbidden(*_args, **_kwargs):
        pytest.fail("unexpected real external operation")

    class FakeObserver:
        def __init__(self, server, rate, period):
            self.configuration = {"server": server, "sample_rate": rate,
                                  "period_frames": period}
        def check(self):
            pass
        def close(self):
            pass
        def snapshot(self, target):
            return {"inputs": [f"{target}:in_1", f"{target}:in_2"],
                    "outputs": [f"{target}:out_1", f"{target}:out_2"]}

    monkeypatch.setattr(run_harness, "JackObserver", FakeObserver)
    monkeypatch.setattr(run_harness, "_preflight_runtime", lambda: {"path": "mock-native"})
    monkeypatch.setattr(run_harness.ctypes, "CDLL", forbidden)
    monkeypatch.setattr(run_harness.subprocess, "Popen", forbidden)
    monkeypatch.setattr(run_harness.subprocess, "run", forbidden)
    monkeypatch.setattr(run_harness, "allocate_port", lambda: 43210)
    monkeypatch.setattr(run_harness, "_process_identity", lambda *_: None)
    monkeypatch.setattr(run_harness, "_session_members", forbidden)
    monkeypatch.setattr(run_harness, "_leader_stat", forbidden)
    monkeypatch.setattr(run_harness, "_rss_kib", forbidden)
    monkeypatch.setattr(run_harness, "_pidfd_for_identity", lambda *_: None)
    monkeypatch.setattr(run_harness, "_fd_exited", lambda *_: False)
    monkeypatch.setattr(run_harness.os, "pidfd_open", forbidden)
    monkeypatch.setattr(run_harness.os, "waitid", forbidden)
    monkeypatch.setattr(run_harness.os, "kill", forbidden)
    monkeypatch.setattr(run_harness.os, "killpg", forbidden)
    monkeypatch.setattr(run_harness.signal, "pidfd_send_signal", forbidden)
    monkeypatch.setattr(run_harness.signal, "signal", lambda *_: run_harness.signal.SIG_DFL)
    monkeypatch.setattr(run_harness.signal, "getsignal", lambda *_: run_harness.signal.SIG_DFL)
    # main() selects a server in os.environ. Keep those changes test-local.
    monkeypatch.setattr(run_harness.os, "environ", dict(run_harness.os.environ))


def _server(pid=654322):
    return dict(pid=pid, pgrp=654321, session_id=654321, start_time=778,
                executable="scsynth", argv=["scsynth", "-u", "43210"])


def _metadata(env, server, *, completed=True):
    return dict(server_pid=server["pid"], port=int(env["FP_STAB_PORT"]),
                mode=env["FP_STAB_MODE"], jack_name=env["FP_STAB_JACK_NAME"],
                probe_completed=completed)


def _mock_monitor(monkeypatch, proc, server, *, on_exit=None, outcomes=None, calls=None):
    """Simulate kernel observations; exercise real drain, finish and reporting.

    The supervisor can be scripted or real. During drain the leader has exited
    and the session is empty; retained handles still require exit verification.
    """
    clock = [100.]
    handles = {}
    seen = set()
    draining = False
    monitor_type = run_harness._Monitor
    attach = monitor_type.attach

    def sleep(seconds):
        clock[0] += seconds

    def pin(identity, name, port):
        assert name not in handles.values()
        assert identity["executable"] == name
        if name == "scsynth":
            assert identity == server and port == 43210
        fd = identity["pid"]
        handles[fd] = name
        return fd

    def attach_and_discover(monitor, child):
        assert child is proc
        attach(monitor, child)
        monitor.discover()
        if server is not None:
            assert monitor.identities["scsynth"] == server

    def reserved(monitor):
        nonlocal draining
        draining = True
        return True

    def exited(fd):
        name = handles[fd]
        if not draining:
            return False
        if name not in seen:
            seen.add(name)
            if calls is not None:
                calls.append(name)
            if on_exit:
                on_exit(name)
        outcome = (outcomes or {}).get(name, True)
        if outcome == "raise":
            raise RuntimeError(f"{name} cleanup exploded")
        # A negative observation forces actual identity revalidation. The
        # synthetic process table no longer matches, so no signal is safe.
        return outcome

    def wait(timeout):
        assert timeout == 0 and draining
        return proc.poll()

    monkeypatch.setattr(run_harness, "time", SimpleNamespace(
        monotonic=lambda: clock[0], time=lambda: clock[0], sleep=sleep))
    monkeypatch.setattr(run_harness, "os", SimpleNamespace(
        environ=run_harness.os.environ, close=handles.pop, getpid=lambda: 1))
    monkeypatch.setattr(run_harness, "_pidfd_for_identity", pin)
    monkeypatch.setattr(run_harness, "_fd_exited", exited)
    monkeypatch.setattr(run_harness, "_same_process", lambda *_: not draining)
    monkeypatch.setattr(run_harness, "_session_members",
                        lambda leader: [] if draining or server is None else [server])
    monkeypatch.setattr(monitor_type, "attach", attach_and_discover)
    monkeypatch.setattr(monitor_type, "poll", lambda monitor: proc.poll())
    monkeypatch.setattr(monitor_type, "_confirm_reservation", reserved)
    monkeypatch.setattr(proc, "wait", wait, raising=False)


@pytest.fixture
def capture(tmp_path):
    path = tmp_path / "capture.wav"

    def write(samples, sr=48000, subtype="FLOAT"):
        sf.write(path, samples, sr, subtype=subtype, format="WAV")
        return path
    return path, write


def valid_samples(frames=8192):
    data = np.zeros((frames, 5), dtype=np.float32)
    data[:, 0] = 0.05
    data[:, 1] = 220
    data[:, 2] = np.linspace(.2, .9, frames)
    data[:, 3] = (np.arange(frames) % 4000 > 2000).astype(np.float32)
    data[::1024, 4] = 1
    return data


def test_synthetic_wav_is_inconclusive_even_if_well_formed(tmp_path, capture):
    path, write = capture
    write(valid_samples())
    log = tmp_path / "sclang.log"
    log.write_text("capture closed normally\n")
    verdict, checks = analyze_capture(path, "continuous", 1, 48000, log_path=log)
    assert verdict == "INCONCLUSIVE"
    assert checks["all_samples_finite"]
    assert checks["channels"] == 5
    assert "final partial-buffer/tail behavior" in " ".join(checks["unresolved"])


@pytest.mark.parametrize("samples", [
    np.zeros((8192, 5), dtype=np.float32),
    np.zeros((1, 5), dtype=np.float32),
])
def test_silent_or_truncated_capture_is_never_pass(samples, tmp_path, capture):
    path, write = capture
    write(samples)
    log = tmp_path / "sclang.log"
    log.write_text("Server 'fp_stab' exited with exit code 0\n")
    verdict, checks = analyze_capture(path, "continuous", 600, 48000, log_path=log)
    assert verdict == "INCONCLUSIVE"
    assert checks["log_server_exit_codes"] == [0]
    assert not checks["failures"]


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_samples_fail(tmp_path, capture, bad):
    path, write = capture
    data = valid_samples()
    data[13, 0] = bad
    write(data)
    log = tmp_path / "sclang.log"
    log.write_text("capture closed normally\n")
    verdict, checks = analyze_capture(path, "continuous", 1, 48000, log_path=log)
    assert verdict == "FAIL"
    assert not checks["all_samples_finite"]


def test_invalid_format_fails(tmp_path, capture):
    path, write = capture
    write(np.zeros((100, 2), dtype=np.float32))
    log = tmp_path / "sclang.log"
    log.write_text("capture closed normally\n")
    verdict, checks = analyze_capture(path, "continuous", 1, 48000, log_path=log)
    assert verdict == "FAIL"
    assert any("5 channels" in item for item in checks["failures"])


def test_missing_capture_fails(tmp_path):
    verdict, checks = analyze_capture(tmp_path / "missing.wav", "cycle", 200, 48000)
    assert verdict == "FAIL"
    assert "capture.wav missing" in checks["failures"]


def test_runtime_logs_fail_closed(tmp_path, capture):
    path, write = capture
    write(valid_samples())
    log = tmp_path / "sclang.log"
    log.write_text("WARNING: keyword arg 'failure' not found\n")
    verdict, checks = analyze_capture(path, "cycle", 200, 48000, log_path=log)
    assert verdict == "FAIL"
    assert checks["log_keyword_warning"]
    assert checks["log_keyword_warnings"] == ["WARNING: keyword arg 'failure' not found"]


def test_actual_style_supercollider_error_fails_and_preserves_log_evidence(tmp_path, capture):
    path, write = capture
    write(valid_samples())
    log = tmp_path / "sclang.log"
    evidence = (
        "benign discussion: an error would be undesirable\n"
        "ERROR: an In: wrong number of channels (0)\n"
        "\t< FunctionDef in Method Volume:sendSynthDef >\n"
        "^^ The preceding error dump is for ERROR: an In: wrong number of channels (0)\n"
    )
    log.write_text(evidence)
    verdict, checks = analyze_capture(path, "cycle", 1, 48000, log_path=log)
    assert verdict == "FAIL"
    assert checks["log_runtime_error"]
    assert checks["log_errors"] == ["ERROR: an In: wrong number of channels (0)"]


def test_runtime_log_scopes_errors_and_detects_rejected_keyword_variations(tmp_path):
    log = tmp_path / "sclang.log"
    log.write_text(
        "A string says ERROR: this is not a log-level prefix\n"
        "No ERROR: was reported by the harness\n"
        "WARNING: keyword argument 'failure' was not found\n"
        "WARNING: unknown keyword: onFailure\n"
    )
    checks = run_harness.inspect_runtime_log(log)
    assert checks["log_errors"] == []
    assert checks["log_keyword_warning"]
    assert checks["log_keyword_warnings"] == [
        "WARNING: keyword argument 'failure' was not found",
        "WARNING: unknown keyword: onFailure",
    ]


def test_execute_checks_complete_log_after_owned_process_cleanup(tmp_path, monkeypatch):
    model = tmp_path / "model.ts"
    model.write_bytes(b"synthetic model")
    args = argparse.Namespace(
        sr=48000, period=256, mode="cycle", model=model, bufsize=1024,
        warmup=4, cycles=1, duration=0, timeout=10, heartbeat_timeout=10,
        calibration=None,
    )
    fake = FakeProc([0])
    identity = {
        "pid": 654321, "ppid": 1, "pgrp": 654321, "session_id": 654321,
        "start_time": 777, "executable": "sclang",
        "argv": ["/usr/bin/sclang", "probe.scd"],
    }
    server_identity = {
        "pid": 654322, "ppid": 654321, "pgrp": 654321, "session_id": 654321,
        "start_time": 778, "executable": "scsynth",
        "argv": ["/usr/bin/scsynth", "-u", "43210"],
    }
    monkeypatch.setenv("JACK_DEFAULT_SERVER", "selected")
    monkeypatch.setenv("JACK_NO_START_SERVER", "1")
    monkeypatch.setattr(run_harness, "allocate_port", lambda: 43210)
    monkeypatch.setattr(run_harness, "_process_identity", lambda _pid: dict(identity))
    monkeypatch.setattr(run_harness.subprocess, "Popen", lambda *_a, **_k: fake)

    def supervise(monitor, *_args):
        (tmp_path / "sclang.log").write_text(
            f"JackDriver: client name is '{monitor.target}'\n"
        )
        (tmp_path / "meta.json").write_text(json.dumps(dict(
            probe_completed=True, server_pid=server_identity["pid"], mode=monitor.mode,
            port=monitor.port, jack_name=monitor.target)))
        return 0, {
            "normal_completion": True, "supervisor_wall_clock_s": 2,
            "scsynth_identity": server_identity, "scsynth_pid": server_identity["pid"],
        }

    monkeypatch.setattr(run_harness, "supervise_probe", supervise)

    def on_exit(name):
        if name == "sclang":
            with (tmp_path / "sclang.log").open("a") as log:
                log.write("ERROR: late asynchronous boot failure\n")

    _mock_monitor(monkeypatch, fake, server_identity, on_exit=on_exit)
    status, report = run_harness.execute(args, tmp_path)
    assert status == 1
    assert report["runtime_log"]["log_errors"] == [
        "ERROR: late asynchronous boot failure",
    ]
    assert report["runtime_log"]["log_complete"]
    assert "late asynchronous boot failure" in (tmp_path / "sclang.log").read_text()


def test_no_calibration_can_enable_pass(tmp_path, capture):
    path, write = capture
    write(valid_samples())
    log = tmp_path / "sclang.log"
    log.write_text("normal close\n")
    calibration = {
        "independently_reviewed": True, "thresholds_approved": True,
        "sample_rate": 48000, "diskout_tail_validated": True,
        "marker_semantics_validated": True, "signal_thresholds_validated": True,
    }
    verdict, _ = analyze_capture(path, "cycle", 200, 48000, calibration, log)
    assert verdict == "INCONCLUSIVE"


def test_env_selects_named_server_without_autostart_or_default_connections(monkeypatch):
    monkeypatch.setenv("SC_JACK_DEFAULT_INPUTS", "system")
    monkeypatch.setenv("SC_JACK_DEFAULT_OUTPUTS", "system:playback_1")
    monkeypatch.setenv("JACK_START_SERVER", "true")
    monkeypatch.setenv("SC_JACK_CLIENT_NAME", "hostile")
    env = run_harness.build_env("selected")
    assert env["SC_JACK_DEFAULT_INPUTS"] == ""
    assert env["SC_JACK_DEFAULT_OUTPUTS"] == ""
    assert "DISPLAY" not in env
    assert env["JACK_NO_START_SERVER"] == "1"
    assert "JACK_START_SERVER" not in env
    assert "SC_JACK_CLIENT_NAME" not in env
    assert env["JACK_DEFAULT_SERVER"] == "selected"


def test_jack_measurement_is_read_only_and_fails_on_mismatch(monkeypatch):
    class Function:
        restype = None
        argtypes = None
        def __init__(self, callback):
            self.callback = callback
        def __call__(self, *args):
            return self.callback(*args)

    class FakeLib:
        def jack_client_open(self, name, options, status):
            return 7
        def __init__(self):
            self.jack_client_open = Function(self.open)
            self.jack_get_sample_rate = Function(lambda _client: 48000)
            self.jack_get_buffer_size = Function(lambda _client: 256)
            self.jack_client_close = Function(lambda _client: None)
        @staticmethod
        def open(name, options, status):
            assert name == b"forestpad_stability_query"
            assert options == 1  # JackNoStartServer
            return 7

    monkeypatch.setenv("JACK_DEFAULT_SERVER", "selected")
    monkeypatch.setenv("JACK_NO_START_SERVER", "1")
    monkeypatch.setattr(run_harness.ctypes, "CDLL", lambda _: FakeLib())
    assert run_harness.measure_jack_configuration(48000, 256) == {
        "sample_rate": 48000, "period_frames": 256, "server": "selected",
    }
    with pytest.raises(RuntimeError, match="mismatch"):
        run_harness.measure_jack_configuration(44100, 256)


def test_jack_measurement_requires_explicit_server_and_no_autostart(monkeypatch):
    monkeypatch.delenv("JACK_DEFAULT_SERVER", raising=False)
    monkeypatch.setenv("JACK_NO_START_SERVER", "1")
    with pytest.raises(RuntimeError, match="select the existing"):
        run_harness.measure_jack_configuration(48000, 256)
    monkeypatch.setenv("JACK_DEFAULT_SERVER", "selected")
    monkeypatch.delenv("JACK_NO_START_SERVER")
    with pytest.raises(RuntimeError, match="JACK_NO_START_SERVER"):
        run_harness.measure_jack_configuration(48000, 256)


def test_sc_client_name_verification_requires_exact_driver_report(tmp_path):
    log = tmp_path / "sclang.log"
    log.write_text("JackDriver: client name is 'forestpad_abc123'\n")
    run_harness.verify_sc_client_name(log, "forestpad_abc123")
    with pytest.raises(RuntimeError, match="not verified"):
        run_harness.verify_sc_client_name(log, "forestpad_other")
    log.write_text("booted without JACK driver report\n")
    with pytest.raises(RuntimeError, match="not verified"):
        run_harness.verify_sc_client_name(log, "forestpad_abc123")
    for malformed in ("JackDriver: client name is ''", "JackDriver: client name is '"):
        log.write_text("JackDriver: client name is 'forestpad_abc123'\n" + malformed + "\n")
        with pytest.raises(RuntimeError, match="not verified"):
            run_harness.verify_sc_client_name(log, "forestpad_abc123")
    for prefix in ("JackDriver: client name is 'other'", "JackDriver: client name is ''"):
        log.write_text(prefix + "JackDriver: client name is 'forestpad_abc123'\n")
        with pytest.raises(RuntimeError, match="not verified"):
            run_harness.verify_sc_client_name(log, "forestpad_abc123")
    log.write_text("JackDriver: client name is 'forestpad_abc123'\n"
                   "JackDriver: client name is 'forestpad_other'\n")
    with pytest.raises(RuntimeError, match="not verified"):
        run_harness.verify_sc_client_name(log, "forestpad_abc123")


def test_run_directories_are_unique(tmp_path):
    # Runtime output is exclusive; attempting to reuse an output is an error.
    path = tmp_path / "claimed"
    path.mkdir()
    with pytest.raises(FileExistsError):
        run_harness.main(["--compile-only", "--out", str(path)])


def test_compile_only_does_not_launch_jack(monkeypatch, tmp_path):
    called = []
    monkeypatch.setattr(run_harness, "JackObserver", lambda *_: pytest.fail("unexpected JACK access"))
    monkeypatch.setattr(run_harness.subprocess, "Popen",
                        lambda *a, **k: called.append(a) or None)
    monkeypatch.setattr(run_harness, "compile_probe", lambda *a: (True, "GATE-COMPILE-OK"))
    assert run_harness.main(["--compile-only", "--out", str(tmp_path / "compile")]) == 0
    assert called == []


def test_nn_graphs_are_deferred_until_registered_model_is_validated():
    source = (Path(__file__).parents[1] / "scripts/forestpad_stability/stability_probe.scd").read_text()
    action = source.index("loaded = true;")
    validation = source.index("fail.value(\"model info/sample rate/method dimensions are invalid\")")
    graph_build = source.index("cycleDef = SynthDef")
    assert action < validation < graph_build
    assert source.index("NN.load(\\fp") < action
    assert "server.options.numInputBusChannels = 2;" in source
    assert "server.options.numOutputBusChannels = 2;" in source
    assert "server.sampleRate != sr" in source
    assert "server.options.blockSize != blockSize" in source
    assert 'server.options.device = jackServer ++ ":" ++ jackName;' in source
    assert 'jackServer = "FP_STAB_JACK_SERVER".getenv ? "";' in source
    assert 'SC_JACK_CLIENT_NAME' not in source


def test_stereo_preboot_environment_and_private_bus_guards():
    source = (Path(__file__).parents[1] / "scripts/forestpad_stability/stability_probe.scd").read_text()
    boot = source.index("server.waitForBoot(")
    for check in (
        '"JACK_START_SERVER".unsetenv;',
        '"JACK_START_SERVER".getenv.notNil',
        '"JACK_NO_START_SERVER".getenv != "1"',
        '"SC_JACK_DEFAULT_INPUTS".getenv != ""',
        '"SC_JACK_DEFAULT_OUTPUTS".getenv != ""',
        '"JACK_DEFAULT_SERVER".getenv != jackServer',
    ):
        assert source.index(check) < boot
    assert source.index("bus.index < server.options.firstPrivateBus") > boot
    assert source.index("bus.index + bus.numChannels > server.options.numAudioBusChannels") > boot
    assert '} {\nserver.waitForBoot(' in source
    assert "DiskOut.ar(bufnum, In.ar(busnum, 5))" in source


@pytest.mark.parametrize("name", ["", "has space", "bad:name", "bad;cmd", "a" * 64])
def test_invalid_jack_server_is_rejected_before_measurement(monkeypatch, tmp_path, name):
    monkeypatch.setenv("JACK_DEFAULT_SERVER", name)
    monkeypatch.setattr(run_harness, "JackObserver",
                        lambda *a: pytest.fail("unexpected JACK access"))
    args = run_harness.argparse.Namespace(sr=48000, period=256, bufsize=1024, warmup=4)
    status, _ = run_harness.execute(args, tmp_path)
    assert status == 1


@pytest.mark.parametrize(("operation", "handler"), [
    ("NN.load(\\fp", 'fail.value("NN.load raised: "'),
    ("cycleDef = SynthDef", 'fail.value("SynthDef graph construction raised: "'),
])
def test_nn_setup_exceptions_fail_closed(operation, handler):
    source = (Path(__file__).parents[1] / "scripts/forestpad_stability/stability_probe.scd").read_text()
    position = source.index(operation)
    assert source.index(handler, position) > position
    assert source.rfind("try {", 0, position) > source.rfind("};", 0, position)
    assert "loaded = true;" in source


class FakeProc:
    def __init__(self, polls, returncode=0):
        self.polls = iter(polls)
        self.returncode = returncode
        self.pid = 654321

    def poll(self):
        return next(self.polls, self.returncode)


def test_supervisor_accepts_intentional_server_shutdown_after_completion(tmp_path, monkeypatch):
    (tmp_path / "meta.json").write_text(json.dumps({
        "probe_completed": True, "server_pid": 456,
    }))
    monkeypatch.setattr(run_harness.time, "sleep", lambda *_: None)
    proc = FakeProc([None, 0])
    status, report = run_harness.supervise_probe(proc, tmp_path, 49999, 10, 30)
    assert status == 0
    assert report["normal_completion"]
    assert report["probe_exit_code"] == 0


def test_supervisor_fails_if_server_dies_before_completion(tmp_path, monkeypatch):
    (tmp_path / "meta.json").write_text(json.dumps({
        "probe_completed": False, "server_pid": 456,
    }))
    proc = FakeProc([None], returncode=None)
    status, report = run_harness.supervise_probe(proc, tmp_path, 49999, 10, 30)
    assert status == 1
    assert "identity not verified" in report["error"]


def test_scsynth_identity_requires_owned_session_and_exact_u_port_pair(monkeypatch):
    base = {
        "pid": 876, "ppid": 654, "pgrp": 654, "session_id": 654,
        "start_time": 1001, "executable": "scsynth",
        "argv": ["/usr/bin/scsynth", "-u", "49999"],
    }
    monkeypatch.setattr(run_harness, "_process_identity", lambda _pid: dict(base))
    assert run_harness._capture_scsynth_identity(876, 49999, 654) == base

    base["argv"] = ["/usr/bin/scsynth", "-S", "49999"]
    assert run_harness._capture_scsynth_identity(876, 49999, 654) is None
    base["argv"] = ["/usr/bin/scsynth", "-u", "other", "49999"]
    assert run_harness._capture_scsynth_identity(876, 49999, 654) is None
    base["argv"] = ["/usr/bin/scsynth", "-u", "49999"]
    base["session_id"] = 999  # unrelated process/session
    assert run_harness._capture_scsynth_identity(876, 49999, 654) is None


def test_cleanup_refuses_reused_pid_and_does_not_signal_dead_original(monkeypatch):
    identity = {
        "pid": 876, "ppid": 654, "pgrp": 654, "session_id": 654,
        "start_time": 1001, "executable": "scsynth",
        "argv": ["/usr/bin/scsynth", "-u", "49999"],
    }
    current = dict(identity, start_time=2002)
    original_exists = Path.exists
    monkeypatch.setattr(Path, "exists", lambda path: (
        True if str(path) == "/proc/876" else original_exists(path)
    ))
    monkeypatch.setattr(run_harness, "_process_identity", lambda _pid: dict(current))
    monkeypatch.setattr(run_harness, "_signal_identity",
                        lambda *_a, **_k: pytest.fail("must not signal reused PID"))
    assert not run_harness._terminate_owned_scsynth(identity, 49999)
    monkeypatch.setattr(Path, "exists", lambda path: (
        False if str(path) == "/proc/876" else original_exists(path)
    ))
    monkeypatch.setattr(run_harness, "_process_identity", lambda _pid: None)
    assert run_harness._terminate_owned_scsynth(identity, 49999)


def test_missing_metadata_and_no_discovery_never_signal_child(tmp_path, monkeypatch):
    identity = {
        "pid": 654321, "ppid": 1, "pgrp": 654321, "session_id": 654321,
        "start_time": 777, "executable": "sclang",
        "argv": ["/usr/bin/sclang", "probe.scd"],
    }
    fake = FakeProc([0])
    model = tmp_path / "model.ts"
    model.write_bytes(b"synthetic model")
    args = argparse.Namespace(
        sr=48000, period=256, mode="continuous", model=model, bufsize=1024,
        warmup=4, cycles=1, duration=0, timeout=10, heartbeat_timeout=10,
        calibration=None,
    )
    monkeypatch.setenv("JACK_DEFAULT_SERVER", "selected")
    monkeypatch.setenv("JACK_NO_START_SERVER", "1")
    monkeypatch.setattr(run_harness, "allocate_port", lambda: 49999)
    monkeypatch.setattr(run_harness, "verify_sc_client_name", lambda *_: None)
    monkeypatch.setattr(run_harness, "_process_identity", lambda _pid: dict(identity))
    monkeypatch.setattr(run_harness.subprocess, "Popen", lambda *_a, **_k: fake)
    monkeypatch.setattr(run_harness, "supervise_probe", lambda *_a: (3, {
        "error": "probe timed out", "supervisor_wall_clock_s": 1,
    }))
    calls = []
    _mock_monitor(monkeypatch, fake, None, calls=calls)
    status, report = run_harness.execute(args, tmp_path)
    assert status != 0
    assert calls == ["sclang"] and not report["monitoring"]["signals"]
    assert "scsynth ownership unverified; no child signal sent" in report["cleanup_error"]
    assert "probe timed out" in report["error"]
    assert not report["runtime_log"]["log_complete"]


def test_supervisor_timeout_is_distinct_from_normal_exit(tmp_path, monkeypatch):
    monkeypatch.setattr(run_harness.time, "monotonic", lambda: 100.0)
    proc = FakeProc([None], returncode=None)
    status, report = run_harness.supervise_probe(proc, tmp_path, 49999, 0, 30)
    assert status == 3
    assert report["error"] == "probe timed out"


def test_execute_analysis_exception_is_nonzero(tmp_path, monkeypatch):
    model = tmp_path / "model.ts"
    model.write_bytes(b"synthetic model placeholder")
    args = argparse.Namespace(
        sr=48000, period=256, mode="continuous", model=model, bufsize=1024,
        warmup=4, cycles=1, duration=0, timeout=10, heartbeat_timeout=10,
        calibration=None,
    )
    fake = FakeProc([0])
    monkeypatch.setattr(run_harness, "allocate_port", lambda: 43210)
    monkeypatch.setenv("JACK_DEFAULT_SERVER", "selected")
    monkeypatch.setenv("JACK_NO_START_SERVER", "1")
    launched = {}
    server = _server()
    def fake_popen(*args, **kwargs):
        launched.update(command=args[0], env=kwargs["env"])
        return fake
    monkeypatch.setattr(run_harness.subprocess, "Popen", fake_popen)
    def fake_supervise(*_args):
        (tmp_path / "meta.json").write_text(json.dumps(_metadata(launched["env"], server)))
        (tmp_path / "sclang.log").write_text(
            f"JackDriver: client name is '{launched['env']['FP_STAB_JACK_NAME']}'\n"
        )
        return 0, {"normal_completion": True, "supervisor_wall_clock_s": 2}
    monkeypatch.setattr(run_harness, "supervise_probe", fake_supervise)
    monkeypatch.setattr(run_harness, "analyze_capture",
                        lambda *a: (_ for _ in ()).throw(RuntimeError("analysis fault")))
    monkeypatch.setattr(run_harness, "_process_identity", lambda _pid: {
        "pid": 654321, "ppid": 1, "pgrp": 654321, "session_id": 654321,
        "start_time": 777, "executable": "sclang",
        "argv": ["/usr/bin/sclang", "probe.scd"],
    })
    _mock_monitor(monkeypatch, fake, server)
    status, report = run_harness.execute(args, tmp_path)
    assert status != 0
    assert "analysis fault" in report["error"]
    assert report["scsynth_identity"] == server
    assert report["runtime_log"]["log_complete"]
    assert "cleanup_error" not in report
    assert launched["env"]["JACK_DEFAULT_SERVER"] == "selected"
    assert launched["env"]["JACK_NO_START_SERVER"] == "1"
    assert launched["env"]["FP_STAB_JACK_SERVER"] == "selected"
    assert launched["env"]["FP_STAB_JACK_NAME"].startswith("forestpad_")
    assert "SC_JACK_CLIENT_NAME" not in launched["env"]


def test_compile_gate_wrapper_uses_mutually_exclusive_exit_branches(tmp_path, monkeypatch):
    captured = {}

    class Result:
        returncode = 0

    def fake_run(command, **kwargs):
        captured["wrapper"] = Path(command[-1]).read_text()
        Path(kwargs["stdout"].name).write_text("GATE-COMPILE-OK\n")
        return Result()

    monkeypatch.setattr(run_harness.subprocess, "run", fake_run)
    ok, _ = run_harness.compile_probe(tmp_path)
    assert ok
    wrapper = captured["wrapper"]
    assert 'if (compiled.isNil) { "GATE-COMPILE-FAIL"' in wrapper
    assert '} { "GATE-COMPILE-OK"' in wrapper


@pytest.mark.parametrize("late", [
    "ERROR: late failure", "Server exited with exit code 1",
    "Killed by JACK", "Exception in real time",
    "WARNING: keyword arg 'failure' not found",
    "JackDriver: client name is 'forestpad_conflict'",
    "JackDriver: client name is ''", "JackDriver: client name is '", None,
])
def test_final_verdict_after_cleanup(tmp_path, monkeypatch, capsys, late):
    model = tmp_path / "model.ts"
    model.write_bytes(b"synthetic")
    out = tmp_path / f"out-{len(list(tmp_path.iterdir()))}"
    launched = {}
    fake = FakeProc([0])
    identity = {"pid": fake.pid, "ppid": 1, "pgrp": fake.pid, "session_id": fake.pid,
                "start_time": 1, "executable": "sclang"}
    server = _server()
    monkeypatch.setattr(run_harness, "allocate_port", lambda: 43210)
    monkeypatch.setattr(run_harness, "_process_identity", lambda *_: identity)
    def popen(*_a, **kw):
        launched.update(kw["env"])
        return fake
    monkeypatch.setattr(run_harness.subprocess, "Popen", popen)
    def supervise(*_a):
        (out / "meta.json").write_text(json.dumps(_metadata(launched, server)))
        (out / "sclang.log").write_text(
            f"JackDriver: client name is '{launched['FP_STAB_JACK_NAME']}'\n")
        sf.write(out / "capture.wav", valid_samples(), 48000, subtype="FLOAT")
        return 0, {"scsynth_identity": server}
    monkeypatch.setattr(run_harness, "supervise_probe", supervise)
    def cleanup(name):
        if name == "sclang" and late is not None:
            with (out / "sclang.log").open("a") as log:
                log.write(late + "\n")
    _mock_monitor(monkeypatch, fake, server, on_exit=cleanup)
    status = run_harness.main(["--out", str(out), "--model", str(model),
                               "--jack-server", "selected", "--mode", "continuous",
                               "--duration", "0"])
    report = json.loads((out / "report.json").read_text())
    assert report["initial_runtime_verdict"] == "INCONCLUSIVE"
    assert report["initial_runtime_log"]["log_errors"] == []
    assert report["checks"]["log_exists"]
    if late is None:
        assert report["checks"]["failures"] == []
        assert status == report["harness_exit_code"] == 2
        assert report["verdict"] == report["runtime_verdict"] == "INCONCLUSIVE"
        assert capsys.readouterr().out.startswith("INCONCLUSIVE:")
        return
    assert report["checks"]["failures"] == []
    assert report["final_failures"]
    assert (late.lower() in " ".join(report["final_failures"]).lower()
             or late == "Server exited with exit code 1"
             or (late.startswith("JackDriver:") and "client identity" in " ".join(report["final_failures"])))
    assert report["runtime_log"]["log_complete"]
    assert status == report["harness_exit_code"] == 1
    assert report["verdict"] == report["runtime_verdict"] == "FAIL"
    assert capsys.readouterr().out.startswith("FAIL:")


def test_supervisor_rejects_non_object_metadata(tmp_path):
    (tmp_path / "meta.json").write_text("[]")
    status, details = run_harness.supervise_probe(
        FakeProc([None], returncode=None), tmp_path, 49999, 10, 30)
    assert status == 1
    assert "metadata malformed" in details["error"]


def _run_report_case(tmp_path, monkeypatch, capsys, *, sclang_cleanup=True,
                     scsynth_cleanup=True, supervisor_status=0, capture_ok=True,
                     metadata="object", unreadable_log=False, poll_error=False,
                     log_line=None):
    model = tmp_path / "model.ts"
    model.write_bytes(b"synthetic")
    out = tmp_path / f"report-out-{len(list(tmp_path.iterdir()))}"
    launched = {}
    fake = FakeProc([0])
    identity = {"pid": fake.pid, "ppid": 1, "pgrp": fake.pid, "session_id": fake.pid,
                "start_time": 1, "executable": "sclang"}
    server = _server()
    calls = []
    monkeypatch.setattr(run_harness, "allocate_port", lambda: 43210)
    monkeypatch.setattr(run_harness, "_process_identity", lambda *_: identity)

    def popen(*_args, **kwargs):
        launched.update(kwargs["env"])
        return fake

    monkeypatch.setattr(run_harness.subprocess, "Popen", popen)

    def supervise(*_args):
        log_path = out / "sclang.log"
        log_path.write_text(
            f"JackDriver: client name is '{launched['FP_STAB_JACK_NAME']}'\n"
            + (f"{log_line}\n" if log_line else ""))
        if unreadable_log:
            original_read_text = Path.read_text

            def unreadable_read(path, *args, **kwargs):
                if path == log_path:
                    raise PermissionError("synthetic unreadable log")
                return original_read_text(path, *args, **kwargs)

            monkeypatch.setattr(Path, "read_text", unreadable_read)
        if capture_ok is True:
            sf.write(out / "capture.wav", valid_samples(), 48000, subtype="FLOAT")
        elif capture_ok is False:
            sf.write(out / "capture.wav", np.zeros((32, 2), dtype=np.float32),
                     48000, subtype="FLOAT")
        meta_path = out / "meta.json"
        if metadata == "deep":
            meta_path.write_text("[" * 10000 + "0" + "]" * 10000)
        else:
            meta = [] if metadata == "array" else _metadata(
                launched, server, completed=supervisor_status == 0)
            meta_path.write_text(json.dumps(meta))
        details = {"scsynth_identity": server}
        if supervisor_status == 3:
            details["error"] = "probe timed out"
        elif supervisor_status == 1:
            details["error"] = "original probe failure"
        if supervisor_status == 0:
            details["supervisor_wall_clock_s"] = 1
        return supervisor_status, details

    monkeypatch.setattr(run_harness, "supervise_probe", supervise)

    if poll_error:
        def raise_poll():
            raise OSError("poll unavailable")
        monkeypatch.setattr(fake, "poll", raise_poll)
    with monkeypatch.context() as lifecycle:
        _mock_monitor(lifecycle, fake, server, calls=calls, outcomes={
            "sclang": sclang_cleanup, "scsynth": scsynth_cleanup})
        status = run_harness.main([
            "--out", str(out), "--model", str(model), "--jack-server", "selected",
            "--mode", "continuous", "--duration", "0",
        ])
    report = json.loads((out / "report.json").read_text())
    return status, report, capsys.readouterr().out, calls


@pytest.mark.parametrize(("which", "outcome", "diagnostic"), [
    ("sclang", False, "sclang identity changed; refusing signal"),
    ("sclang", "raise", "sclang cleanup exploded"),
    ("scsynth", False, "scsynth identity changed; refusing signal"),
    ("scsynth", "raise", "scsynth cleanup exploded"),
])
def test_cleanup_failure_modes_are_independent_and_reported(
        tmp_path, monkeypatch, capsys, which, outcome, diagnostic):
    kwargs = {"sclang_cleanup": True, "scsynth_cleanup": True}
    kwargs[f"{which}_cleanup"] = outcome
    status, report, printed, calls = _run_report_case(
        tmp_path, monkeypatch, capsys, **kwargs)
    assert calls == ["sclang", "scsynth"]
    assert status == report["harness_exit_code"] == 1
    assert report["verdict"] == report["runtime_verdict"] == "FAIL"
    assert diagnostic in report["cleanup_error"]
    assert not report["monitoring"]["signals"]
    assert report["initial_runtime_verdict"] == "INCONCLUSIVE"
    assert report["runtime_log"]["log_complete"] is False
    assert printed.startswith("FAIL:")


@pytest.mark.parametrize("first_raises", [True, False])
def test_cleanup_attempts_remaining_owned_process_after_first_failure(
        tmp_path, monkeypatch, capsys, first_raises):
    status, report, printed, calls = _run_report_case(
        tmp_path, monkeypatch, capsys,
        sclang_cleanup="raise" if first_raises else False,
        scsynth_cleanup="raise",
    )
    assert calls == ["sclang", "scsynth"]
    assert status == report["harness_exit_code"] == 1
    assert ("sclang cleanup" in report["cleanup_error"]
            if first_raises else "sclang identity changed; refusing signal" in report["cleanup_error"])
    assert "scsynth cleanup" in report["cleanup_error"]
    assert report["runtime_log"]["log_complete"] is False
    assert report["verdict"] == report["runtime_verdict"] == "FAIL"
    assert printed.startswith("FAIL:")


def test_timeout_capture_failure_and_unreadable_log_verdicts(
        tmp_path, monkeypatch, capsys):
    status, report, printed, _ = _run_report_case(
        tmp_path, monkeypatch, capsys, supervisor_status=3)
    assert status == report["harness_exit_code"] == 3
    assert report["verdict"] == report["runtime_verdict"] == "FAIL"
    assert printed.startswith("FAIL:")

    status, report, printed, _ = _run_report_case(
        tmp_path, monkeypatch, capsys, capture_ok=False)
    assert status == report["harness_exit_code"] == 1
    assert report["verdict"] == report["runtime_verdict"] == "FAIL"
    assert report["checks"]["failures"]
    assert printed.startswith("FAIL:")

    status, report, printed, _ = _run_report_case(
        tmp_path, monkeypatch, capsys, unreadable_log=True)
    assert status == report["harness_exit_code"] == 1
    assert report["runtime_log"]["log_exists"] is False
    assert report["runtime_log"]["log_complete"] is False
    assert report["verdict"] == report["runtime_verdict"] == "FAIL"
    assert printed.startswith("FAIL:")


def test_nonobject_cleanup_metadata_fails_even_with_known_scsynth(
        tmp_path, monkeypatch, capsys):
    status, report, printed, calls = _run_report_case(
        tmp_path, monkeypatch, capsys, metadata="array")
    assert calls == ["sclang", "scsynth"]
    assert status == report["harness_exit_code"] == 1
    assert "metadata must be a JSON object" in report["metadata_cleanup_error"]
    assert "metadata must be a JSON object" in report["cleanup_error"]
    assert report["runtime_log"]["log_complete"] is False
    assert report["verdict"] == report["runtime_verdict"] == "FAIL"
    assert printed.startswith("FAIL:")


def test_deeply_nested_cleanup_metadata_still_cleans_and_persists_report(
        tmp_path, monkeypatch, capsys):
    status, report, printed, calls = _run_report_case(
        tmp_path, monkeypatch, capsys, metadata="deep")
    assert calls == ["sclang", "scsynth"]
    assert status == report["harness_exit_code"] == 1
    assert report["metadata_cleanup_error"].startswith("RecursionError:")
    assert "RecursionError" in report["cleanup_error"]
    assert report["runtime_log"]["log_complete"] is False
    assert report["verdict"] == report["runtime_verdict"] == "FAIL"
    assert printed.startswith("FAIL:")


@pytest.mark.parametrize("failure_site", ["supervisor-loop", "supervisor-final-read"])
def test_supervisor_recursive_metadata_preserves_identity_for_cleanup(
        tmp_path, monkeypatch, capsys, failure_site):
    model = tmp_path / "model.ts"
    model.write_bytes(b"synthetic")
    out = tmp_path / "out"
    fake = FakeProc([None])
    launched = {}
    cleanup_calls = []
    scsynth_identity = {
        "pid": 654322, "pgrp": fake.pid, "session_id": fake.pid,
        "start_time": 10, "executable": "scsynth",
        "argv": ["/usr/bin/scsynth", "-u", "43210"],
    }

    class TransitionProc:
        pid = fake.pid

        def __init__(self):
            self.poll_count = 0

        def poll(self):
            self.poll_count += 1
            if self.poll_count == 1:
                return None
            if self.poll_count == 2:
                if failure_site == "supervisor-loop":
                    (out / "meta.json").write_text("[" * 10000 + "0" + "]" * 10000)
                    return None
                (out / "meta.json").write_text("[" * 10000 + "0" + "]" * 10000)
                return 0
            return 0

    proc = TransitionProc()
    monkeypatch.setattr(run_harness, "allocate_port", lambda: 43210)
    monkeypatch.setattr(run_harness, "_process_identity", lambda *_: {
        "pid": fake.pid, "ppid": 1, "pgrp": fake.pid,
        "session_id": fake.pid, "start_time": 1, "executable": "sclang",
    })
    monkeypatch.setattr(run_harness, "_rss_kib", lambda _pid: None)

    def popen(*_args, **kwargs):
        launched.update(kwargs["env"])
        (out / "meta.json").write_text(json.dumps(
            _metadata(launched, scsynth_identity, completed=False)))
        (out / "sclang.log").write_text(
            f"JackDriver: client name is '{kwargs['env']['FP_STAB_JACK_NAME']}'\n")
        sf.write(out / "capture.wav", valid_samples(), 48000, subtype="FLOAT")
        return proc

    monkeypatch.setattr(run_harness.subprocess, "Popen", popen)
    _mock_monitor(monkeypatch, proc, scsynth_identity, calls=cleanup_calls)

    status = run_harness.main([
        "--out", str(out), "--model", str(model), "--jack-server", "selected",
        "--mode", "continuous", "--duration", "0",
    ])
    report = json.loads((out / "report.json").read_text())
    assert cleanup_calls == ["sclang", "scsynth"]
    assert report["scsynth_identity"] == scsynth_identity
    assert report["monitoring"]["snapshots"] == 1
    assert status == report["harness_exit_code"] == 1
    assert report["metadata_cleanup_error"].startswith("RecursionError:")
    assert "RecursionError" in report["error"]
    assert report["runtime_log"]["log_complete"] is False
    assert report["verdict"] == report["runtime_verdict"] == "FAIL"
    assert capsys.readouterr().out.startswith("FAIL:")


@pytest.mark.parametrize(
    "fault_site", ["metadata-exists", "progress-exists", "progress-stat", "poll"]
)
def test_supervisor_filesystem_and_poll_errors_retain_identity_for_cleanup(
        tmp_path, monkeypatch, capsys, fault_site):
    model = tmp_path / "model.ts"
    model.write_bytes(b"synthetic")
    out = tmp_path / "out"
    launched = {}
    cleanup_calls = []
    server_identity = {
        "pid": 654322, "pgrp": 654321, "session_id": 654321,
        "start_time": 10, "executable": "scsynth",
        "argv": ["/usr/bin/scsynth", "-u", "43210"],
    }

    class FaultProc:
        pid = 654321

        def __init__(self):
            self.poll_count = 0

        def poll(self):
            self.poll_count += 1
            if fault_site == "poll" and self.poll_count >= 2:
                raise OSError("synthetic process poll failure")
            return None if self.poll_count <= 2 else 0

    proc = FaultProc()
    monkeypatch.setattr(run_harness, "allocate_port", lambda: 43210)
    monkeypatch.setattr(run_harness, "_process_identity", lambda _pid: {
        "pid": proc.pid, "ppid": 1, "pgrp": proc.pid,
        "session_id": proc.pid, "start_time": 1, "executable": "sclang",
    })
    monkeypatch.setattr(run_harness, "_rss_kib", lambda _pid: None)
    original_exists = Path.exists
    metadata_exists_calls = 0

    def faulting_exists(path):
        nonlocal metadata_exists_calls
        if str(path) == str(out / "meta.json"):
            metadata_exists_calls += 1
            if fault_site == "metadata-exists" and metadata_exists_calls == 2:
                raise OSError("synthetic metadata exists failure")
        if fault_site == "progress-exists" and str(path) == str(out / "progress.txt"):
            raise OSError("synthetic progress exists failure")
        if fault_site == "progress-stat" and str(path) == str(out / "progress.txt"):
            return True
        return original_exists(path)

    original_stat = Path.stat

    def faulting_stat(path, *args, **kwargs):
        if fault_site == "progress-stat" and str(path) == str(out / "progress.txt"):
            raise OSError("synthetic progress stat failure")
        return original_stat(path, *args, **kwargs)

    monkeypatch.setattr(Path, "exists", faulting_exists)
    monkeypatch.setattr(Path, "stat", faulting_stat)

    def popen(*_args, **kwargs):
        launched.update(kwargs["env"])
        (out / "meta.json").write_text(json.dumps(
            _metadata(launched, server_identity, completed=False)))
        (out / "sclang.log").write_text(
            f"JackDriver: client name is '{kwargs['env']['FP_STAB_JACK_NAME']}'\n")
        sf.write(out / "capture.wav", valid_samples(), 48000, subtype="FLOAT")
        return proc

    monkeypatch.setattr(run_harness.subprocess, "Popen", popen)
    _mock_monitor(monkeypatch, proc, server_identity, calls=cleanup_calls)

    status = run_harness.main([
        "--out", str(out), "--model", str(model), "--jack-server", "selected",
        "--mode", "continuous", "--duration", "0",
    ])
    report = json.loads((out / "report.json").read_text())
    assert cleanup_calls == ["sclang", "scsynth"]
    assert status == report["harness_exit_code"] == 1
    assert report["scsynth_identity"] == server_identity
    assert report["monitoring"]["snapshots"] == 1
    assert "supervision failed" in report["error"] or "poll failed" in report["error"]
    assert report["verdict"] == report["runtime_verdict"] == "FAIL"
    assert capsys.readouterr().out.startswith("FAIL:")


def test_cleanup_preserves_original_probe_error(tmp_path, monkeypatch, capsys):
    status, report, printed, calls = _run_report_case(
        tmp_path, monkeypatch, capsys, supervisor_status=1,
        sclang_cleanup="raise", scsynth_cleanup="raise")
    assert calls == ["sclang", "scsynth"]
    assert status == report["harness_exit_code"] == 1
    assert "original probe failure" in report["error"]
    assert "sclang cleanup exploded" in report["cleanup_error"]
    assert "scsynth cleanup exploded" in report["cleanup_error"]
    assert report["runtime_log"]["log_complete"] is False
    assert report["verdict"] == report["runtime_verdict"] == "FAIL"
    assert printed.startswith("FAIL:")


def test_finalization_poll_and_scanner_exceptions_still_persist_report(
        tmp_path, monkeypatch, capsys):
    status, report, printed, _ = _run_report_case(
        tmp_path, monkeypatch, capsys, poll_error=True)
    assert status == report["harness_exit_code"] == 1
    assert "poll unavailable" in report["finalization_error"]
    assert report["runtime_log"]["log_complete"] is False
    assert report["verdict"] == report["runtime_verdict"] == "FAIL"
    assert printed.startswith("FAIL:")

    original_scanner = run_harness.inspect_runtime_log
    calls = []

    def broken_scanner(*args):
        calls.append(args)
        raise OSError("scanner exploded")

    monkeypatch.setattr(run_harness, "inspect_runtime_log", broken_scanner)
    status, report, printed, _ = _run_report_case(tmp_path, monkeypatch, capsys)
    assert len(calls) >= 1
    assert status == report["harness_exit_code"] == 1
    assert "scanner exploded" in report["finalization_error"]
    assert report["runtime_log"]["log_complete"] is False
    assert report["verdict"] == report["runtime_verdict"] == "FAIL"
    assert printed.startswith("FAIL:")
    monkeypatch.setattr(run_harness, "inspect_runtime_log", original_scanner)


def test_oversized_server_exit_code_is_classified_and_persisted(
        tmp_path, monkeypatch, capsys):
    huge = "9" * 5000
    status, report, printed, _ = _run_report_case(
        tmp_path, monkeypatch, capsys,
        log_line=f"Server exited with exit code {huge}\n"
                 f"Auxiliary server exited with exit code {'0' * 5000}")
    assert status == report["harness_exit_code"] == 1
    assert report["runtime_log"]["log_server_crash"] is True
    assert report["runtime_log"]["log_server_exit_codes"] == [huge, 0]
    assert "SuperCollider server exited nonzero" in report["final_failures"]
    assert report["verdict"] == report["runtime_verdict"] == "FAIL"
    assert printed.startswith("FAIL:")


def test_missing_capture_still_preserves_initial_log_error_evidence(
        tmp_path, monkeypatch, capsys):
    status, report, printed, _ = _run_report_case(
        tmp_path, monkeypatch, capsys, capture_ok=None,
        log_line="ERROR: capture runtime fault")
    assert status == report["harness_exit_code"] == 1
    assert report["checks"]["log_errors"] == ["ERROR: capture runtime fault"]
    assert "SuperCollider log contains ERROR:" in report["checks"]["failures"]
    assert report["verdict"] == report["runtime_verdict"] == "FAIL"
    assert printed.startswith("FAIL:")
