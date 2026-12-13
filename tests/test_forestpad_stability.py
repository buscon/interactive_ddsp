"""Synthetic-only tests for the experimental ForestPad capture harness."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from forestpad_stability import run_harness
from forestpad_stability.verify_wav import analyze_capture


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
    monkeypatch.setattr(run_harness, "measure_jack_configuration", lambda *_: {
        "sample_rate": 48000, "period_frames": 256, "server": "selected",
    })
    monkeypatch.setattr(run_harness, "allocate_port", lambda: 43210)
    monkeypatch.setattr(run_harness, "_process_identity", lambda _pid: dict(identity))
    monkeypatch.setattr(run_harness.subprocess, "Popen", lambda *_a, **_k: fake)

    def supervise(*_args):
        (tmp_path / "sclang.log").write_text(
            "JackDriver: client name is 'forestpad_latecheck'\n"
        )
        return 0, {
            "normal_completion": True, "supervisor_wall_clock_s": 2,
            "scsynth_identity": server_identity, "scsynth_pid": server_identity["pid"],
        }

    monkeypatch.setattr(run_harness, "supervise_probe", supervise)

    def terminate_sclang(*_args):
        with (tmp_path / "sclang.log").open("a") as log:
            log.write("ERROR: late asynchronous boot failure\n")
        return True

    monkeypatch.setattr(run_harness, "_terminate_owned_process", terminate_sclang)
    monkeypatch.setattr(run_harness, "_terminate_owned_scsynth", lambda *_a: True)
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


def test_env_selects_named_server_without_autostart_or_default_connections():
    env = run_harness.build_env("selected")
    assert "SC_JACK_DEFAULT_INPUTS" not in env
    assert "SC_JACK_DEFAULT_OUTPUTS" not in env
    assert "DISPLAY" not in env
    assert env["JACK_NO_START_SERVER"] == "1"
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


def test_run_directories_are_unique(tmp_path):
    # Runtime output is exclusive; attempting to reuse an output is an error.
    path = tmp_path / "claimed"
    path.mkdir()
    with pytest.raises(FileExistsError):
        run_harness.main(["--compile-only", "--out", str(path)])


def test_compile_only_does_not_launch_jack(monkeypatch, tmp_path):
    called = []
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
    assert "server.options.numInputBusChannels = 0;" in source
    assert "server.options.numOutputBusChannels = 0;" in source
    assert "server.sampleRate != sr" in source
    assert "server.options.blockSize != blockSize" in source
    assert 'server.options.device = jackServer ++ ":" ++ jackName;' in source
    assert 'jackServer = "FP_STAB_JACK_SERVER".getenv ? "";' in source
    assert 'SC_JACK_CLIENT_NAME' not in source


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


def test_missing_metadata_fails_closed_without_signaling_child(tmp_path, monkeypatch):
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
    monkeypatch.setattr(run_harness, "measure_jack_configuration", lambda *_: {
        "sample_rate": 48000, "period_frames": 256, "server": "selected",
    })
    monkeypatch.setattr(run_harness, "allocate_port", lambda: 49999)
    monkeypatch.setattr(run_harness, "verify_sc_client_name", lambda *_: None)
    monkeypatch.setattr(run_harness, "_process_identity", lambda _pid: dict(identity))
    monkeypatch.setattr(run_harness.subprocess, "Popen", lambda *_a, **_k: fake)
    monkeypatch.setattr(run_harness, "supervise_probe", lambda *_a: (3, {
        "error": "probe timed out", "supervisor_wall_clock_s": 1,
    }))
    monkeypatch.setattr(run_harness, "_signal_identity",
                        lambda *_a, **_k: pytest.fail("must not signal without metadata"))
    monkeypatch.setattr(run_harness, "_terminate_owned_process", lambda *_a: True)
    status, report = run_harness.execute(args, tmp_path)
    assert status != 0
    assert "metadata absent" in report["cleanup_error"]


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
    monkeypatch.setattr(run_harness, "measure_jack_configuration", lambda *_: {
        "sample_rate": 48000, "period_frames": 256, "server": "selected",
    })
    launched = {}
    def fake_popen(*args, **kwargs):
        launched.update(command=args[0], env=kwargs["env"])
        return fake
    monkeypatch.setattr(run_harness.subprocess, "Popen", fake_popen)
    def fake_supervise(*_args):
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
    monkeypatch.setattr(run_harness, "_terminate_owned_process", lambda *_a: True)
    status, report = run_harness.execute(args, tmp_path)
    assert status != 0
    assert "analysis fault" in report["error"]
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
    "WARNING: keyword arg 'failure' not found", None,
])
def test_final_verdict_after_cleanup(tmp_path, monkeypatch, capsys, late):
    model = tmp_path / "model.ts"
    model.write_bytes(b"synthetic")
    out = tmp_path / "out"
    launched = {}
    fake = FakeProc([0])
    identity = {"pid": fake.pid, "pgrp": fake.pid, "session_id": fake.pid,
                "start_time": 1, "executable": "sclang"}
    server = {"pid": 654322}
    monkeypatch.setattr(run_harness, "allocate_port", lambda: 43210)
    monkeypatch.setattr(run_harness, "measure_jack_configuration", lambda *_: {})
    monkeypatch.setattr(run_harness, "_process_identity", lambda *_: identity)
    def popen(*_a, **kw):
        launched.update(kw["env"])
        return fake
    monkeypatch.setattr(run_harness.subprocess, "Popen", popen)
    def supervise(*_a):
        (out / "sclang.log").write_text(
            f"JackDriver: client name is '{launched['FP_STAB_JACK_NAME']}'\n")
        sf.write(out / "capture.wav", valid_samples(), 48000, subtype="FLOAT")
        return 0, {"scsynth_identity": server}
    monkeypatch.setattr(run_harness, "supervise_probe", supervise)
    def cleanup(*_a):
        if late is not None:
            with (out / "sclang.log").open("a") as log:
                log.write(late + "\n")
        return True
    monkeypatch.setattr(run_harness, "_terminate_owned_process", cleanup)
    monkeypatch.setattr(run_harness, "_terminate_owned_scsynth", lambda *_: True)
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
    assert report["checks"]["failures"]
    assert (late.lower() in " ".join(report["checks"]["failures"]).lower()
            or late == "Server exited with exit code 1")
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
