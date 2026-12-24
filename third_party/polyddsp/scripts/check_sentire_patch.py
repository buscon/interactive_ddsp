#!/usr/bin/env python3
"""Run sc/sentire/test_sentire_ddsp.scd against a copy of Sentire, silently.

``prepare`` copies a Sentire checkout (without its recordings) and installs the
patch in it. ``run`` starts a private dummy JACK server and sclang for one test
and writes recordings, logs and run.json into a new folder. Only processes
started here are ever stopped. ``analyze`` checks the recordings of a taps run.

Needs jackd, sclang, scsynth with nn.ar; numpy and soundfile, and torch for analyze.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TEST_SCD = ROOT / "sc" / "sentire" / "test_sentire_ddsp.scd"
PATCH = ROOT / "sc" / "sentire" / "06_ddsp_models.scd"
COPY = ["Config", "Extensions", "Frontend", "Gui", "Helper_Scripts", "Sounds",
        "main-headless.scd", "main.scd", "preload.scd", "VERSION"]
STUB = """#!/bin/bash
# test stub: no web server, only the pid file Sentire reads
mkdir -p /tmp/qrcode-sentire-$1
echo 999999999 > /tmp/qrcode-sentire-$1/start-frontend.pid
"""


def prepare(source: Path, target: Path, patch: Path) -> None:
    target.mkdir(parents=True, exist_ok=False)
    for name in COPY:
        src = source / name
        if src.is_dir():
            shutil.copytree(src, target / name)
        elif src.exists():
            shutil.copy2(src, target / name)
    (target / "Helper_Scripts" / "start-frontend.sh").write_text(STUB)
    shutil.copy2(patch, target / "Sounds" / "06_ddsp_models.scd")


class Jack:
    """A passive client on our own server: counts xruns, reads the period."""

    def __init__(self, server: str):
        lib = self.lib = ctypes.CDLL("libjack.so.0")
        lib.jack_client_open.restype = ctypes.c_void_p
        status = ctypes.c_int()
        self.client = ctypes.c_void_p(lib.jack_client_open(
            b"ddsptest_mon", 0x01 | 0x04, ctypes.byref(status), server.encode()))
        if not self.client.value:
            raise RuntimeError(f"cannot connect to {server}: {status.value}")
        self.times: list = []
        callback = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p)
        self.cb = callback(lambda _: self.times.append(time.time()) or 0)
        lib.jack_set_xrun_callback(self.client, self.cb, None)
        lib.jack_activate(self.client)
        self.period = lib.jack_get_buffer_size(self.client)

    def close(self):
        self.period = self.lib.jack_get_buffer_size(self.client)
        self.lib.jack_client_close(self.client)


def descendants(pid: int):
    # children are listed under the thread that started them
    kids = []
    try:
        for task in Path(f"/proc/{pid}/task").iterdir():
            kids += (task / "children").read_text().split()
    except OSError:
        pass
    for kid in map(int, kids):
        yield kid
        yield from descendants(kid)


def find_scsynth(pid: int):
    for child in descendants(pid):
        try:
            if Path(f"/proc/{child}/comm").read_text().strip() == "scsynth":
                return child
        except OSError:
            pass
    return None


def threads(pid: int) -> dict:
    """{tid: [comm, cpu seconds]} of a process"""
    tick = os.sysconf("SC_CLK_TCK")
    result = {}
    try:
        for task in Path(f"/proc/{pid}/task").iterdir():
            text = (task / "stat").read_text()
            name = text[text.index("(") + 1:text.rindex(")")]
            fields = text[text.rindex(")") + 2:].split()
            result[int(task.name)] = [name, (int(fields[11]) + int(fields[12])) / tick]
    except (OSError, ValueError):
        pass
    return result


def status_of(pid: int) -> dict:
    try:
        lines = Path(f"/proc/{pid}/status").read_text().splitlines()
    except OSError:
        return {}
    wanted = ("VmSize", "VmRSS", "Threads")
    return {k: int(v.split()[0]) for k, v in (l.split(":", 1) for l in lines) if k in wanted}


def run(sentire: Path, out: Path, mode: str, models: Path, period: int, port: int,
        sounds: str, extra: bool = False, timeout: float = 900) -> dict:
    out.mkdir(parents=True, exist_ok=False)
    server = f"ddsptest_{os.getpid()}_{port}"
    env = {k: v for k, v in os.environ.items() if k not in ("DISPLAY", "WAYLAND_DISPLAY")}
    env.update(JACK_DEFAULT_SERVER=server, JACK_NO_START_SERVER="1",
               QT_QPA_PLATFORM="offscreen", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               CUDA_VISIBLE_DEVICES="", SC_JACK_DEFAULT_OUTPUTS="none:none",
               SC_JACK_DEFAULT_INPUTS="none:none", SENTIRE_DDSP_MODELS=str(models),
               T_SENTIRE=str(sentire), T_OUT=str(out), T_PORT=str(port), T_MODE=mode,
               T_SOUNDS=sounds, T_EXTRA="1" if extra else "0")
    result = dict(mode=mode, period=period, port=port, jack_server=server,
                  models=str(models), samples=[])
    with open(out / "jackd.log", "w") as jlog, open(out / "sclang.log", "w") as log:
        jackd = subprocess.Popen(
            ["jackd", "--no-realtime", "--name", server, "-d", "dummy", "-r", "48000",
             "-p", str(period), "-C", "4", "-P", "4"],
            stdin=subprocess.DEVNULL, stdout=jlog, stderr=subprocess.STDOUT)
        monitor = sclang = None
        scsynth = None
        try:
            time.sleep(2)
            if jackd.poll() is not None:
                raise RuntimeError("jackd did not start")
            monitor = Jack(server)
            started = time.time()
            sclang = subprocess.Popen(
                ["sclang", "-u", str(port + 5), str(TEST_SCD)], env=env, cwd=str(out),
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, errors="replace", start_new_session=True)

            def pump():
                for line in sclang.stdout:
                    log.write(line)
                    log.flush()
            reader = threading.Thread(target=pump, daemon=True)
            reader.start()
            while sclang.poll() is None and time.time() - started < timeout:
                scsynth = scsynth or find_scsynth(sclang.pid)
                if scsynth and mode == "cpu":
                    result["samples"].append([time.time(), threads(scsynth)])
                elif scsynth and mode == "switch":    # threads and memory over time
                    status = status_of(scsynth)
                    if status:
                        result["samples"].append([time.time(), status])
                time.sleep(0.5)
            result["started"] = started
            result["timed_out"] = sclang.poll() is None
        finally:
            if sclang is not None:
                mine = list(descendants(sclang.pid))
                if sclang.poll() is None:
                    sclang.terminate()
                    try:
                        sclang.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        sclang.kill()
                for pid in mine:          # only our own children, if still alive
                    try:
                        if Path(f"/proc/{pid}/comm").read_text().strip() == "scsynth":
                            os.kill(pid, 15)
                    except OSError:
                        pass
                reader.join(timeout=5)
            if monitor:
                monitor.close()
                result["jack_period"] = monitor.period
                result["xruns_s_after_start"] = [round(t - started, 2) for t in monitor.times]
            jackd.terminate()
            jackd.wait(timeout=20)
    text = (out / "sclang.log").read_text(errors="replace")
    result["exit_code"] = sclang.returncode if sclang else None
    result["done"] = "TEST DONE" in text
    (out / "run.json").write_text(json.dumps(result) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "samples"}), flush=True)
    return result


# -- analysis -----------------------------------------------------------------
# channels of the taps / orig recordings, see test_sentire_ddsp.scd
ENV_L, ENV_R, MASTER_L, MASTER_R, CUSTOM, RAWGATE, IN_A, IN_B, IN_C, CONT, TOUCH, ROOTNODE, MARKER = range(13)
SR = 48000
NN_DELAY = 2 * 1024 - 64        # nn.ar, bufferSize 1024
BOUND = -40.0                   # dB, G1 and G3


def db(x: float) -> float:
    return float(10 * np.log10(x + 1e-30))


def rising(x, level=0.5):
    return np.flatnonzero((x[1:] > level) & (x[:-1] <= level)) + 1


def health(y) -> dict:
    """NaN / Inf / silence / clipping of every channel but the marker"""
    a = y[:, :MARKER]
    finite = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)
    return dict(nan=int(np.isnan(a).sum()), inf=int(np.isinf(a).sum()),
                env_peak=float(np.abs(finite[:, :2]).max()),
                master_peak=float(np.abs(finite[:, 2:4]).max()),
                env_clipped=int((np.abs(finite[:, :2]) >= 1).sum()),
                master_clipped=int((np.abs(finite[:, 2:4]) >= 1).sum()),
                env_rms_db=db(float((finite[:, :2] ** 2).mean())),
                touch_layer_peak=float(np.abs(finite[:, TOUCH]).max()))


def marker_at(y, value):
    hit = np.flatnonzero(y[:, MARKER] >= value - 1 + 0.01)
    return int(hit[0]) if len(hit) else None


def timing(y) -> dict:
    """lags of the signals the sound synth reads behind the raw taps, samples"""
    out: dict = {}
    raw, gate = rising(y[:, RAWGATE]), rising(y[:, IN_B])
    out["n_touches"] = [len(raw), len(gate)]
    if len(raw) and len(raw) == len(gate):
        out["gate_lag"] = sorted(set((gate - raw).tolist()))
        falls = rising(-y[:, RAWGATE], -0.5), rising(-y[:, IN_B], -0.5)
        out["gate_fall_lag"] = sorted(set((falls[1] - falls[0]).tolist()))
    for name, column in (("root_lag_input", IN_C), ("root_lag_node", ROOTNODE)):
        steps = np.flatnonzero(np.abs(np.diff(y[:, column])) > 0.5) + 1
        lags = []
        for i in steps:
            before = raw[raw <= i]
            if len(before) and i - before[-1] < 2048:
                lags.append(int(i - before[-1]))
        out[name] = sorted(set(lags))
        out[name + "_other_steps"] = int(len(steps) - len(lags))
    # the lag with the smallest sensor identity error
    start = marker_at(y, 2) or 0
    n = len(y) - 2048
    errors = [float(np.abs(y[start + d:n + d, IN_A] - y[start:n, CUSTOM]).max())
              for d in range(0, 1025)]
    d = int(np.argmin(errors))
    out["sensor_lag"], out["sensor_identity_max_error"] = d, errors[d]
    return out


def render(module, root, sensor, gate):
    import torch
    module.set_reset(1.0)
    x = torch.from_numpy(np.stack([root, sensor, gate]).astype(np.float32))[None]
    with torch.no_grad():
        return module(x)[0, 0].numpy()


def error_db(live, ref) -> float:
    return db(float(((live - ref) ** 2).sum()) / float((live ** 2).sum() + 1e-30))


def search_start(module, y):
    """start (64-sample steps) of the offline render of the recorded NN inputs
    that best matches the live output after the reset"""
    mark = marker_at(y, 3)
    live = y[:, ENV_L]
    sound = mark + int(np.argmax(np.abs(live[mark:]) > 1e-3))
    stop = min(len(y), sound + SR // 2)
    base = mark // 64 * 64
    best = (np.inf, None)
    for n0 in range(base - 2048, base + 4096, 64):
        ref = render(module, *(y[n0:stop - NN_DELAY, c] for c in (IN_C, IN_A, IN_B)))
        a = max(sound, n0 + NN_DELAY + 1024)
        e = error_db(live[a:stop], ref[a - n0 - NN_DELAY:stop - n0 - NN_DELAY])
        if e < best[0]:
            best = (e, n0)
    return best[1]


def bands_and_envelope(live, ref) -> dict:
    """octave band RMS difference and correlation of 20 ms RMS envelopes"""
    f = np.fft.rfftfreq(len(live), 1 / SR)
    a, b = np.abs(np.fft.rfft(live)) ** 2, np.abs(np.fft.rfft(ref)) ** 2
    bands = {}
    total = a.sum()
    for lo in (31.25 * 2 ** k for k in range(10)):
        sel = (f >= lo) & (f < 2 * lo)
        if a[sel].sum() > total * 1e-6:       # bands within 60 dB of the total
            bands[int(lo)] = round(db(float(a[sel].sum())) - db(float(b[sel].sum())), 3)
    n = SR // 50
    k = len(live) // n
    ea = np.sqrt((live[:k * n].reshape(k, n).astype(float) ** 2).mean(1))
    eb = np.sqrt((ref[:k * n].reshape(k, n).astype(float) ** 2).mean(1))
    on = np.maximum(ea, eb) > 1e-4
    return dict(band_diff_db=bands, max_band_diff_db=max(map(abs, bands.values())),
                envelope_r=float(np.corrcoef(ea, eb)[0, 1]),
                envelope_db_r=float(np.corrcoef(np.log10(ea[on] + 1e-6),
                                                np.log10(eb[on] + 1e-6))[0, 1]))


def analyze_take(path: Path, module) -> dict:
    import soundfile as sf
    y = sf.read(str(path), dtype="float32")[0]
    res = dict(file=str(path), health=health(y), timing=timing(y))
    if module is None or marker_at(y, 3) is None:
        return res
    live = y[:, ENV_L]
    n0 = search_start(module, y)
    res["reset_to_start_samples"] = n0 - marker_at(y, 3)
    # G1: offline render of the recorded NN inputs
    ref = render(module, *(y[n0:-NN_DELAY, c] for c in (IN_C, IN_A, IN_B)))
    a = n0 + NN_DELAY
    res["g1"] = dict(error_db=error_db(live[a:], ref), **bands_and_envelope(live[a:], ref))
    # G3: training taps; the root is moved to 64 samples after the raw gate
    t = res["timing"]
    if not (t.get("gate_lag") and t["root_lag_node"]):
        return res
    lg, shift = t["gate_lag"][0], t["root_lag_node"][0] - 64
    root = np.concatenate([y[shift:, ROOTNODE], np.full(shift, y[-1, ROOTNODE])])
    s = n0 - lg
    ref = render(module, *(c[s:-(NN_DELAY + 1024)] for c in (root, y[:, CUSTOM], y[:, RAWGATE])))
    a = s + NN_DELAY + lg
    scores = [error_db(live[a + r:a + r + len(ref) - 1024], ref[:-1024]) for r in range(-512, 513)]
    r = int(np.argmin(scores)) - 512
    res["g3"] = dict(residual_lag=r, error_db=scores[r + 512], error_db_at_zero=scores[512],
                     fixed_delay=NN_DELAY + lg)
    return res


def analyze(run_dir: Path, models: Path) -> list:
    import torch
    torch.set_num_threads(1)
    results = []
    for path in sorted(run_dir.glob("taps_*.wav")):
        sound = path.stem.split("taps_ddsp_")[1]
        results.append(analyze_take(path, torch.jit.load(str(models / f"{sound}.ts")).eval()))
        print(json.dumps(results[-1]), flush=True)
    (run_dir / "metrics.json").write_text(json.dumps(results, indent=1) + "\n")
    return results


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("prepare")
    a.add_argument("--source", type=Path, default=Path.home() / "sentire")
    a.add_argument("--target", type=Path, required=True)
    a.add_argument("--patch", type=Path, default=PATCH)
    b = sub.add_parser("run")
    b.add_argument("--sentire", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--mode", choices=["taps", "orig", "switch", "cpu", "boot", "after"], required=True)
    b.add_argument("--models", type=Path, default=Path.home() / "sentire-models")
    b.add_argument("--period", type=int, default=256)
    b.add_argument("--port", type=int, default=57610)
    b.add_argument("--sounds", default="")
    b.add_argument("--extra", action="store_true")
    b.add_argument("--timeout", type=float, default=900)
    c = sub.add_parser("analyze", help="G1, G2 and G3 of a taps run")
    c.add_argument("--run", type=Path, required=True)
    c.add_argument("--models", type=Path, required=True)
    args = vars(p.parse_args(argv))
    command = args.pop("command")
    if command == "prepare":
        prepare(args["source"].resolve(), args["target"].resolve(), args["patch"].resolve())
        return 0
    if command == "analyze":
        analyze(args["run"], args["models"])
        return 0
    for key in ("sentire", "out", "models"):
        args[key] = args[key].resolve()
    result = run(**args)
    return 0 if result["done"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
