"""Hermetic JACK observer tests; no libjack or JACK server is accessed."""
import ctypes
import gc
import subprocess
import sys
import threading
import weakref
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from forestpad_stability import jack_observer as module
from forestpad_stability.jack_observer import JackObserver, _LIVE_CLIENTS

REAL_LATCH = module._NativeShutdownLatch


@pytest.fixture(autouse=True)
def fake_latch(monkeypatch):
    class FakeLatch:
        def __init__(self):
            self.value = False
            self.argument = None
            self.callback = module._SHUTDOWN(self._callback)
        def _callback(self, _arg):
            self.value = True
        def seen(self):
            return self.value
        def destroy(self):
            pass
    monkeypatch.setattr(module, "_NativeShutdownLatch", FakeLatch)


class Function:
    def __init__(self, func):
        self.func = func

    def __call__(self, *args):
        return self.func(*args)


class FakeJack:
    def __init__(self):
        self.calls = []
        self.arrays = []
        self.ports = {
            "target:in_1": 1, "target:in_2": 1,
            "target:out_1": 2, "target:out_2": 2,
        }
        self.connections = {}
        self.fail = None
        self.fail_close = False
        self.callbacks = {}
        for name in ("jack_client_open", "jack_client_close", "jack_get_sample_rate",
                     "jack_get_buffer_size", "jack_set_port_connect_callback",
                     "jack_on_shutdown", "jack_activate", "jack_get_ports",
                     "jack_port_by_name", "jack_port_flags", "jack_port_type",
                     "jack_port_get_all_connections", "jack_free"):
            setattr(self, name, Function(getattr(self, "_" + name)))

    def _jack_client_open(self, name, options, status, server):
        self.calls.append(("open", name, options, server))
        return None if self.fail == "open" else 42

    def _jack_client_close(self, client):
        self.calls.append(("close", client))
        return 1 if self.fail_close else 0

    def _jack_get_sample_rate(self, client):
        return 44100 if self.fail == "rate" else 48000

    def _jack_get_buffer_size(self, client):
        return 128 if self.fail == "period" else 256

    def _jack_set_port_connect_callback(self, client, callback, arg):
        self.calls.append(("connect_callback", client))
        self.callbacks["connect"] = weakref.ref(callback)
        return 1 if self.fail == "callback" else 0

    def _jack_on_shutdown(self, client, callback, arg):
        self.calls.append(("shutdown_callback", client))
        self.callbacks["shutdown"] = weakref.ref(callback)
        self.shutdown_arg = arg

    def _jack_activate(self, client):
        self.calls.append(("activate", client))
        return 1 if self.fail == "activate" else 0

    def _array(self, strings):
        array = (ctypes.c_char_p * (len(strings) + 1))(
            *(s.encode() for s in strings), None)
        self.arrays.append(array)
        return ctypes.cast(array, ctypes.POINTER(ctypes.c_char_p))

    def _jack_get_ports(self, client, pattern, port_type, flags):
        if self.fail == "get_ports":
            return None
        return self._array(list(self.ports))

    def _jack_port_by_name(self, client, name):
        key = name.decode()
        return key if key in self.ports and self.fail != "by_name" else None

    def _jack_port_flags(self, port):
        return self.ports[port]

    def _jack_port_type(self, port):
        return b"wrong type" if self.fail == "type" else b"32 bit float mono audio"

    def _jack_port_get_all_connections(self, client, port):
        if self.fail == "connections":
            raise OSError("synthetic connection query error")
        connections = self.connections.get(port, [])
        return self._array(connections) if connections else None

    def _jack_free(self, ptr):
        self.calls.append(("free",))


def observer(lib):
    return JackObserver("selected", 48000, 256, lib=lib)


def test_open_is_explicit_portless_and_callbacks_before_activation():
    lib = FakeJack()
    obj = observer(lib)
    assert lib.calls[:4] == [
        ("open", b"forestpad_observer", 0x05, b"selected"),
        ("connect_callback", 42), ("shutdown_callback", 42), ("activate", 42)]
    assert obj.configuration == {"server": "selected", "sample_rate": 48000, "period_frames": 256}
    assert obj.snapshot("target") == {"inputs": ["target:in_1", "target:in_2"],
                                      "outputs": ["target:out_1", "target:out_2"]}
    obj.close()
    assert not obj.is_open
    with pytest.raises((RuntimeError, OSError)):
        obj.snapshot("target")


@pytest.mark.parametrize("failure", ["open", "rate", "period", "callback", "activate"])
def test_initialization_failures_close_client(failure):
    lib = FakeJack()
    lib.fail = failure
    with pytest.raises(RuntimeError):
        observer(lib)
    assert sum(c[0] == "close" for c in lib.calls) == (failure != "open")


@pytest.mark.parametrize("event", ["connect", "shutdown"])
def test_callbacks_survive_gc_and_latch(event):
    lib = FakeJack()
    obj = observer(lib)
    gc.collect()
    if event == "connect":
        lib.callbacks[event]()(1, 2, 1, None)
        lib.callbacks[event]()(1, 2, 0, None)
    else:
        lib.callbacks[event]()(lib.shutdown_arg)
    with pytest.raises(RuntimeError):
        obj.check()
    with pytest.raises((RuntimeError, OSError)):
        obj.snapshot("target")
    with pytest.raises(RuntimeError):
        obj.close()


@pytest.mark.parametrize("failure", ["missing", "extra", "wrong", "connected",
                                     "get_ports", "by_name", "type",
                                     "connections"])
def test_snapshot_fails_closed(failure):
    lib = FakeJack()
    obj = observer(lib)
    if failure == "missing":
        del lib.ports["target:in_1"]
    elif failure == "extra":
        lib.ports["target:in_3"] = 1
    elif failure == "wrong":
        lib.ports["target:in_1"] = 2
    elif failure in ("connected", "connections"):
        lib.connections["target:out_1"] = ["system:playback_1"]
        if failure == "connections":
            lib.fail = "connections"
    else:
        lib.fail = failure
    with pytest.raises((RuntimeError, OSError)):
        obj.snapshot("target")
    with pytest.raises(RuntimeError):
        obj.check()
    with pytest.raises(RuntimeError):
        obj.close()


def test_event_during_close_is_reported():
    lib = FakeJack()
    obj = observer(lib)
    original = lib.jack_client_close.func

    def close(client):
        lib.callbacks["connect"]()(1, 2, 1, None)
        return original(client)

    lib.jack_client_close.func = close
    with pytest.raises(RuntimeError, match="connection event"):
        obj.close()
    assert not obj.is_open


def test_close_failure_and_double_close():
    lib = FakeJack()
    obj = observer(lib)
    lib.fail_close = True
    with pytest.raises(RuntimeError):
        obj.close()
    assert not obj.is_open
    assert obj in _LIVE_CLIENTS
    lib.fail_close = False
    with pytest.raises(RuntimeError, match="quarantined"):
        obj.close()
    with pytest.raises(RuntimeError, match="closed"):
        obj.check()
    assert sum(call[0] == "close" for call in lib.calls) == 1


def test_constructor_failure_with_close_failure_retains_all_resources():
    lib = FakeJack()
    lib.fail = "activate"
    lib.fail_close = True
    before = set(_LIVE_CLIENTS)
    with pytest.raises(RuntimeError, match="close failed"):
        observer(lib)
    retained, = _LIVE_CLIENTS - before
    gc.collect()
    assert not retained.is_open
    assert lib.callbacks["connect"]() is not None
    assert lib.callbacks["shutdown"]() is not None
    lib.callbacks["shutdown"]()(lib.shutdown_arg)
    with pytest.raises(RuntimeError, match="closed"):
        retained.check()
    lib.fail_close = False
    with pytest.raises(RuntimeError, match="quarantined"):
        retained.close()
    assert retained in _LIVE_CLIENTS


def test_null_connection_list_ambiguity_is_documented():
    # libjack uses NULL for no links and may also use it for an error.
    # The observer cannot distinguish those cases, and must not claim it can.
    assert "ambiguous" in JackObserver.snapshot.__doc__


def test_native_adapter_declares_exact_shutdown_signature():
    source = (Path(__file__).parents[1] /
              "scripts/forestpad_stability/jack_observer_native.c").read_text()
    assert "void forestpad_shutdown_callback(void *arg)" in source
    assert "sem_post((sem_t *)arg)" in source


def test_close_exception_retains_client_and_callbacks():
    lib = FakeJack()
    obj = observer(lib)
    original = lib.jack_client_close.func

    def broken(_client):
        raise OSError("close failed")

    lib.jack_client_close.func = broken
    with pytest.raises(OSError):
        obj.close()
    gc.collect()
    assert not obj.is_open and obj in _LIVE_CLIENTS
    assert lib.callbacks["connect"]() is not None
    assert lib.callbacks["shutdown"]() is not None
    lib.jack_client_close.func = original
    with pytest.raises(RuntimeError, match="quarantined"):
        obj.close()


def test_concurrent_close_only_calls_native_once():
    lib = FakeJack()
    obj = observer(lib)
    entered = threading.Event()
    release = threading.Event()
    original = lib.jack_client_close.func

    def slow(client):
        entered.set()
        assert release.wait(5)
        return original(client)

    lib.jack_client_close.func = slow
    errors = []
    def close():
        try:
            obj.close()
        except Exception as exc:
            errors.append(exc)
    first = threading.Thread(target=close)
    second = threading.Thread(target=close)
    first.start()
    assert entered.wait(5)
    second.start()
    release.set()
    first.join(5)
    second.join(5)
    assert not first.is_alive() and not second.is_alive()
    assert not errors
    assert sum(call[0] == "close" for call in lib.calls) == 1


def test_post_close_methods_do_not_touch_native_handle():
    lib = FakeJack()
    obj = observer(lib)
    obj.close()
    def forbidden(*_args):
        pytest.fail("native handle used after close")
    for name in ("jack_client_close", "jack_get_ports", "jack_port_by_name",
                 "jack_port_flags", "jack_port_type", "jack_port_get_all_connections"):
        getattr(lib, name).func = forbidden
    with pytest.raises(RuntimeError, match="closed"):
        obj.check()
    with pytest.raises(RuntimeError, match="closed"):
        obj.snapshot("target")
    obj.close()


def test_missing_native_callback_symbol_does_not_allocate(monkeypatch):
    class NativeLib:
        def __init__(self):
            self.allocations = 0
            self.forestpad_latch_new = Function(self.allocate)
            self.forestpad_latch_take = Function(lambda *_: 0)
            self.forestpad_latch_free = Function(lambda *_: 0)

        def allocate(self):
            self.allocations += 1
            return 42

    lib = NativeLib()
    monkeypatch.setattr(module.ctypes, "CDLL", lambda *_a, **_kw: lib)
    def missing_symbol(*_args):
        raise AttributeError("missing native callback")
    monkeypatch.setattr(module, "_SHUTDOWN", missing_symbol)
    with pytest.raises(AttributeError, match="missing native callback"):
        REAL_LATCH()
    assert lib.allocations == 0


@pytest.mark.parametrize("uncertain", [False, True])
def test_compiled_adapter_with_fake_jack(tmp_path, monkeypatch, uncertain):
    source = Path(__file__).parents[1] / "scripts/forestpad_stability/jack_observer_native.c"
    library = tmp_path / "observer_native.so"
    # This process is the offline C compiler only; JACK and sclang are never started.
    subprocess.run(["cc", "-std=c11", "-Wall", "-Wextra", "-Werror",
                    "-fPIC", "-shared", str(source), "-o", str(library)],
                   check=True, capture_output=True)
    monkeypatch.setenv("FORESTPAD_JACK_OBSERVER_NATIVE", str(library))
    monkeypatch.setattr(module, "_NativeShutdownLatch", REAL_LATCH)
    lib = FakeJack()
    obj = observer(lib)
    # Invoke exactly the native callback registered with fake JACK.
    callback = lib.callbacks["shutdown"]()
    assert callback is not None
    callback(lib.shutdown_arg)
    with pytest.raises(RuntimeError, match="shutdown"):
        obj.check()
    with pytest.raises(RuntimeError, match="shutdown"):
        obj.check()  # native semaphore is consumed once, Python latch is sticky
    if uncertain:
        lib.fail_close = True
        with pytest.raises(RuntimeError, match="quarantined"):
            obj.close()
        assert not obj.is_open and obj in _LIVE_CLIENTS
        callback(lib.shutdown_arg)  # retained native storage remains valid
        lib.fail_close = False
        with pytest.raises(RuntimeError, match="quarantined"):
            obj.close()
        assert sum(c[0] == "close" for c in lib.calls) == 1
    else:
        with pytest.raises(RuntimeError, match="shutdown"):
            obj.close()
        assert not obj.is_open and obj not in _LIVE_CLIENTS
        obj.close()
