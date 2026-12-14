"""Portless, best-effort JACK graph observer.

Construct before launching the target; construction fails closed. ``check()``
raises after *any* connection/disconnection or server shutdown. ``snapshot``
requires the named client's exact stereo audio ports and no connections, and
latches errors. Call ``check`` throughout supervision and after process cleanup,
then ``close``. Closing is idempotent and reports late events and close errors.
Callbacks and snapshots are observational, not a way to prevent transient routes.
The optional ``lib`` argument is for hermetic libjack substitutes.
The native adapter must be built separately from jack_observer_native.c as a
shared library and its path supplied via FORESTPAD_JACK_OBSERVER_NATIVE, or
installed alongside this module as jack_observer_native.so. Missing native
code is an initialization failure, never an unmonitored fallback.
"""
from __future__ import annotations

import ctypes
import functools
import os
from pathlib import Path
import re
import threading


_CONNECT = ctypes.CFUNCTYPE(None, ctypes.c_uint32, ctypes.c_uint32,
                            ctypes.c_int, ctypes.c_void_p)
_SHUTDOWN = ctypes.CFUNCTYPE(None, ctypes.c_void_p)
_STRINGS = ctypes.POINTER(ctypes.c_char_p)

# Retain client, callback and latch if JACK close fails, even during init.
_LIVE_CLIENTS = set()


class _NativeShutdownLatch:
    """Native C adapter of the exact JACK callback type, using sem_post."""

    def __init__(self):
        path = os.environ.get(
            "FORESTPAD_JACK_OBSERVER_NATIVE",
            str(Path(__file__).with_name("jack_observer_native.so")))
        self._lib = ctypes.CDLL(path, use_errno=True)
        self._lib.forestpad_latch_new.argtypes = []
        self._lib.forestpad_latch_new.restype = ctypes.c_void_p
        self._lib.forestpad_latch_take.argtypes = [ctypes.c_void_p]
        self._lib.forestpad_latch_take.restype = ctypes.c_int
        self._lib.forestpad_latch_free.argtypes = [ctypes.c_void_p]
        self._lib.forestpad_latch_free.restype = ctypes.c_int
        self.callback = _SHUTDOWN(("forestpad_shutdown_callback", self._lib))
        self.argument = self._lib.forestpad_latch_new()
        if not self.argument:
            raise OSError(ctypes.get_errno(), "native latch initialization failed")
        self._seen = False
        self._destroyed = False

    def seen(self):
        if self._seen:
            return True
        result = self._lib.forestpad_latch_take(self.argument)
        if result == 1:
            self._seen = True
            return True
        if result != 0:
            raise OSError(ctypes.get_errno(), "native latch query failed")
        return False

    def destroy(self):
        if not self._destroyed:
            if self._lib.forestpad_latch_free(self.argument):
                raise OSError(ctypes.get_errno(), "native latch free failed")
            self._destroyed = True


def _serialized(method):
    @functools.wraps(method)
    def wrapped(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)
    return wrapped


class JackObserver:
    """Observe one explicitly named existing JACK server without creating ports."""

    def __init__(self, server: str, expected_rate: int, expected_period: int, *, lib=None):
        if not isinstance(server, str) or not re.fullmatch(
                r"[A-Za-z0-9_-][A-Za-z0-9_.-]{0,62}", server):
            raise ValueError("invalid JACK server name")
        self._lib = lib if lib is not None else ctypes.CDLL("libjack.so.0")
        self._lock = threading.RLock()
        self._client = None
        self._teardown_uncertain = False
        self._fault = None
        self._connection_seen = False
        self._connect_callback = _CONNECT(self._on_connect)
        self._configure()
        self._shutdown = _NativeShutdownLatch()
        status = ctypes.c_uint()
        # JackNoStartServer | JackServerName; jack_client_open is variadic.
        try:
            client = self._lib.jack_client_open(
                b"forestpad_observer", 0x05, ctypes.byref(status), server.encode())
        except BaseException:
            self._shutdown.destroy()
            raise
        if not client:
            self._shutdown.destroy()
            raise RuntimeError(f"JACK observer open failed (status {status.value})")
        self._client = client
        _LIVE_CLIENTS.add(self)
        try:
            rate = int(self._lib.jack_get_sample_rate(client))
            period = int(self._lib.jack_get_buffer_size(client))
            self.configuration = {"server": server, "sample_rate": rate, "period_frames": period}
            if (rate, period) != (expected_rate, expected_period):
                raise RuntimeError(f"JACK runtime configuration mismatch: {self.configuration}")
            if self._lib.jack_set_port_connect_callback(client, self._connect_callback, None):
                raise RuntimeError("JACK connect callback registration failed")
            self._lib.jack_on_shutdown(client, self._shutdown.callback, self._shutdown.argument)
            if self._lib.jack_activate(client):
                raise RuntimeError("JACK observer activation failed")
            self.check()
        except BaseException as exc:
            try:
                self.close()
            except Exception as close_exc:
                raise RuntimeError(f"{exc}; observer close failed: {close_exc}") from exc
            raise

    def _configure(self):
        lib = self._lib
        signatures = {
            "jack_client_open": (ctypes.c_void_p, [ctypes.c_char_p, ctypes.c_uint,
                                                    ctypes.POINTER(ctypes.c_uint)]),
            "jack_client_close": (ctypes.c_int, [ctypes.c_void_p]),
            "jack_get_sample_rate": (ctypes.c_uint32, [ctypes.c_void_p]),
            "jack_get_buffer_size": (ctypes.c_uint32, [ctypes.c_void_p]),
            "jack_set_port_connect_callback": (ctypes.c_int, [ctypes.c_void_p, _CONNECT, ctypes.c_void_p]),
            "jack_on_shutdown": (None, [ctypes.c_void_p, _SHUTDOWN, ctypes.c_void_p]),
            "jack_activate": (ctypes.c_int, [ctypes.c_void_p]),
            "jack_get_ports": (_STRINGS, [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_ulong]),
            "jack_port_by_name": (ctypes.c_void_p, [ctypes.c_void_p, ctypes.c_char_p]),
            "jack_port_flags": (ctypes.c_int, [ctypes.c_void_p]),
            "jack_port_type": (ctypes.c_char_p, [ctypes.c_void_p]),
            "jack_port_get_all_connections": (_STRINGS, [ctypes.c_void_p, ctypes.c_void_p]),
            "jack_free": (None, [ctypes.c_void_p]),
        }
        for name, (restype, argtypes) in signatures.items():
            fn = getattr(lib, name)
            fn.restype = restype
            fn.argtypes = argtypes

    def _on_connect(self, _a, _b, _connected, _arg):
        self._connection_seen = True

    @property
    @_serialized
    def is_open(self):
        return self._client is not None

    @_serialized
    def check(self):
        """Raise on a latched event, snapshot failure, or closed observer."""
        if not self.is_open:
            raise RuntimeError("JACK observer is closed")
        if self._shutdown.seen():
            raise RuntimeError("JACK server shutdown observed")
        if self._connection_seen:
            raise RuntimeError("JACK connection event observed")
        if self._fault:
            raise RuntimeError(f"JACK observer failed: {self._fault}")

    def _strings(self, pointer):
        if not pointer:
            raise RuntimeError("JACK returned a null list")
        try:
            values = []
            i = 0
            while pointer[i]:
                values.append(pointer[i].decode("utf-8", errors="strict"))
                i += 1
            return values
        finally:
            self._lib.jack_free(pointer)

    @_serialized
    def snapshot(self, target: str) -> dict:
        """Require target:in_1/in_2/out_1/out_2, audio type, and no links.

        Snapshot failures are sticky; absence of a port list fails closed.
        JACK's connection-list NULL is ambiguous: it may mean no connections
        or a query error. It cannot prove a healthy query. Graph queries are
        not atomic and are supplemented by callbacks and repeated checks.
        """
        try:
            self.check()
            if not isinstance(target, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", target):
                raise ValueError("invalid target client name")
            lib = self._lib
            names = self._strings(lib.jack_get_ports(self._client, None, None, 0))
            self.check()
            names = sorted(name for name in names if name.startswith(target + ":"))
            inputs = [f"{target}:in_1", f"{target}:in_2"]
            outputs = [f"{target}:out_1", f"{target}:out_2"]
            if names != sorted(inputs + outputs):
                raise RuntimeError(f"unexpected target ports: {names!r}")
            for name in names:
                self.check()
                port = lib.jack_port_by_name(self._client, name.encode())
                if not port:
                    raise RuntimeError(f"JACK port disappeared: {name}")
                flags = lib.jack_port_flags(port)
                expected = 1 if name in inputs else 2
                if flags & 3 != expected or lib.jack_port_type(port) != b"32 bit float mono audio":
                    raise RuntimeError(f"unexpected JACK port direction or type: {name}")
                pointer = lib.jack_port_get_all_connections(self._client, port)
                connections = self._strings(pointer) if pointer else None
                self.check()
                if connections is not None:
                    if not connections:
                        raise RuntimeError(f"unexpected empty JACK connection list: {name}")
                    raise RuntimeError(f"connected JACK port: {name}: {connections!r}")
            self.check()
            return {"inputs": inputs, "outputs": outputs}
        except Exception as exc:
            self._fault = self._fault or f"{type(exc).__name__}: {exc}"
            raise

    @_serialized
    def close(self):
        """Close at most once; quarantine all resources on uncertain teardown."""
        if self._teardown_uncertain:
            raise RuntimeError("JACK observer teardown uncertain; handle quarantined")
        if self._client is None:
            return
        client, self._client = self._client, None
        self._teardown_uncertain = True
        close_result = self._lib.jack_client_close(client)
        if close_result:
            raise RuntimeError("JACK observer close failed; resources quarantined")
        self._teardown_uncertain = False
        _LIVE_CLIENTS.discard(self)
        try:
            shutdown = self._shutdown.seen()
        finally:
            self._shutdown.destroy()
        if shutdown:
            raise RuntimeError("JACK server shutdown observed")
        if self._connection_seen:
            raise RuntimeError("JACK connection event observed")
        if self._fault:
            raise RuntimeError(f"JACK observer failed: {self._fault}")
