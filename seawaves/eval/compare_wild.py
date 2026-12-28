"""Offline comparison of V2 and Wild."""
import hashlib
import argparse
import io
import json
import os
import ctypes
import fcntl
import secrets
import stat
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

from seawaves.common import scenarios
from seawaves.common.config import HOP, SR
from seawaves.common.synth import TAIL
from seawaves.export.build_wild import INPUTS, _check_directory, _identity, _open_chain
from seawaves.export.nnar_v2 import NEVER
from seawaves.export.build_v2 import source_state

SEED = 1234567
BLOCK = 1024
HEADROOM = 64.
STEM_TOLERANCE = 1e-4
REFERENCE_HASH = "9b036ba60bfe0cf0f6aec9c423769d6e84743fc700a27c48fbced73da0d614fb"
LISTENING_ROOT = Path("/home/marcello/data/seawaves_ddsp/listening")
REFERENCE = Path("/home/marcello/data/seawaves_ddsp/candidates/v2-20261224/seaWaves_v2.ts")
HISTORICAL_KEY = Path("/home/marcello/data/seawaves_ddsp/listening/"
                      "v3-layered-task2-fix2-20261225/key.json")
HISTORICAL_KEY_HASH = "2f6a57222069b8adcc9c2930eebaa3f26cbda19d8505ec5ebcac0d0d02f630dd"
SHORTLIST = (
    ("1_proximity", "03_approach_withdraw"),
    ("2_touch_decay", "04_touch_only"),
    ("3_long_hold_and_release", "07_long_hold"),
    ("4_release_while_near", "05_combined"),
    ("5_low_proximity_steps", "08_low_proximity_steps"),
    ("6_continuous_hold", "09_continuous_hold"),
)


def physical_gate(sensor):
    return (np.asarray(sensor, dtype=np.float32) > np.float32(.98)).astype(np.float32)


def control_streams(sensor, gate):
    return {"both": (sensor, gate), "proximity_only": (sensor, np.zeros_like(gate)),
            "touch_only": ((gate > .5).astype(np.float32), gate)}


def stream_hash(sensor, gate):
    return hashlib.sha256(np.stack([sensor, gate]).astype(np.float32).tobytes()).hexdigest()


def default_scenarios():
    result = {name: scenarios.controls(name) for name in scenarios.SCENARIOS}
    points = [(2, 0.), (4, .5), (7, .5), (8, 1.), (13, 1.), (15, 0.),
              (20, 0.), (20.5, .25), (23, .25), (24, .75), (26.5, .75), (28, 0.)]
    t = np.arange(30 * SR) / SR
    sensor = np.full(len(t), points[0][1], dtype=np.float64)
    for (t0, v0), (t1, v1) in zip(points, points[1:]):
        x = np.clip((t - t0) / (t1 - t0), 0., 1.)
        sensor += (v1 - v0) * (.5 - .5 * np.cos(np.pi * x))
    gate = np.zeros(len(t), np.float32)
    for start, duration in [(9., .02), (10.5, 1.5)]:
        a = int(round(start * SR))
        gate[a:a + int(round(duration * SR))] = 1.
    sensor = np.clip(sensor, 0., 1.).astype(np.float32)
    sensor[gate > .5] = 1.
    result["06_interaction_scripted"] = sensor, gate
    gate = np.zeros(18 * SR, np.float32)
    gate[2 * SR:14 * SR] = 1.
    result["07_long_hold"] = gate.copy(), gate
    sensor = np.zeros(24 * SR, np.float32)
    for i, level in enumerate((.1, .2, .3, .4, .5)):
        sensor[(2 + 4*i)*SR:(6 + 4*i)*SR] = level
    result["08_low_proximity_steps"] = sensor, physical_gate(sensor)
    sensor = np.zeros(46 * SR, np.float32)
    sensor[2*SR:42*SR] = 1.
    result["09_continuous_hold"] = sensor, physical_gate(sensor)
    return result


def verify_historical_controls(controls, key):
    for name in (*scenarios.SCENARIOS, "06_interaction_scripted", "07_long_hold"):
        expected = key["scenarios"][name]["stream_controls_sha256"]
        for stream, pair in control_streams(*controls[name]).items():
            if stream_hash(*pair) != expected[stream]:
                raise ValueError(f"historical control hash mismatch: {name}/{stream}")


def expected_checks(names):
    """Every check a run must report: {key: required}. Only V2 headroom is informational."""
    expected = {key: True for key in ("wild_hold_schedule", "wild_rendered_hold_events",
                                      "wild_proximity_levels", "measurement_coverage")}
    for kind in ("v2", "wild"):
        for probe in ("latency", "release", "partition", "reentry", "reset_partial_hop"):
            expected[f"{kind}_{probe}"] = True
        for name in names:
            for stream in ("both", "proximity_only", "touch_only"):
                prefix = f"{name}/{stream}/{kind}/"
                expected[prefix + "stems"] = expected[prefix + "audio"] = True
                expected[prefix + "headroom"] = kind == "wild"
    return expected


def verdict(checks, expected):
    """Fail closed: unknown keys or statuses fail, missing checks are not measured."""
    for key, check in checks.items():
        status = check.get("status")
        if (key not in expected or status not in ("PASS", "FAIL", "NOT_MEASURED", "INFO")
                or status == "FAIL" or (status == "INFO" and expected[key])):
            return "FAIL"
    if not expected or any(key not in checks
                           or (required and checks[key]["status"] == "NOT_MEASURED")
                           for key, required in expected.items()):
        return "NOT_MEASURED"
    return "PASS"


def physical_rule(sensor, gate):
    """How long a stream contradicts: gate iff mapped float32 proximity > 0.98."""
    count = int(np.count_nonzero((np.asarray(gate) > .5) != (physical_gate(sensor) > .5)))
    return {"inconsistent": count > 0, "mismatch_seconds": count / SR}


# Wild wave frames: a voice lasts 250 (WildMapper), its filter rings 20 more (TAIL).
WAVE_FRAMES = 250 + TAIL // HOP
# At its onset a Wild wave is 11..14 dB above the median near background
# (WildMapper). Envelope, modulation and a release fade take a few dB off, and
# the probe differs from the median by about 1 dB: -10 dB leaves a wide margin.
MIN_ONSET_DB = -10.
# Proximity 0.1..0.5 is 2.2 dB per step (design.json); bank levels predict
# 2.15..2.29 dB in the probe.
MIN_STEP_DB = 1.


def wild_schedule(high):
    """Frames at which Wild starts a wave, from the pooled gate (WildScheduler)."""
    age = phase = 0
    previous, since, starts = False, 125, []
    for frame, now in enumerate(high):
        since = min(since + 1, 125)
        start = False
        if not now:
            age = phase = 0
        elif not previous:
            age = phase = 0
            start = since >= 125
        else:
            age = min(age + 1, 7500)
            phase += 30000 + 12 * age
            if phase >= 18750000:
                phase -= 18750000
                start = True
        if start:
            since = 0
            starts.append(frame)
        previous = bool(now)
    return starts


def _rms(signal):
    return float(np.sqrt(np.mean(np.asarray(signal, np.float64) ** 2)))


def _db(ratio):
    return float(20 * np.log10(max(ratio, 1e-12)))


def proximity_probe(data):
    """Background level at constant proximity, 1 s each from a fresh instance.

    Same seed and noise, and nearly the same stretch of bank, so the differences
    come from proximity. (Scenario 08 cannot show this: the bank level changes
    more over its 24 s than one proximity step.)
    """
    levels = []
    for level in (.1, .2, .3, .4, .5, 1.):
        sensor = np.full(251 * HOP, level, np.float32)
        out = _render(_load(data), sensor, np.zeros_like(sensor))[0]
        levels.append(_rms(out[HOP:]))
    steps = [_db(levels[i + 1]) - _db(levels[i]) for i in range(4)]
    return {"status": "PASS" if min(steps) >= MIN_STEP_DB else "FAIL",
            "steps_db": steps, "minimum_step_db": MIN_STEP_DB,
            "levels_rms": levels[:5], "near_rms": levels[5]}


def audio_check(kind, sensor, gate, mix, background, waves, near_rms=None):
    """Required behaviour of the rendered audio, derived from the controls.

    Frame k of the controls is heard from output sample (k + 1) * 192. Presence
    means any nonzero sample, except for Wild wave onsets, which must reach
    MIN_ONSET_DB relative to ``near_rms`` (``proximity_probe``). The master fade
    ends 50 frames after the last active frame. V2 waves come from subtraction,
    so their absence is judged with STEM_TOLERANCE; Wild waves must be zero.
    """
    n = len(sensor)
    frames = n // HOP
    held = np.asarray(sensor, np.float32)[:frames * HOP].reshape(frames, HOP)[:, -1]
    high = np.asarray(gate, np.float32)[:frames * HOP].reshape(frames, HOP).max(1) > .5
    failures = []

    # exact silence without controls
    silent = np.ones(n, bool)
    for k in np.flatnonzero((held > 0) | high):
        silent[(k + 1) * HOP:(k + 52) * HOP] = False
    if any(np.any(np.asarray(part)[silent]) for part in (mix, background, waves)):
        failures.append("sound_without_controls")

    # no wave before the first touch
    end = (int(np.argmax(high)) + 1) * HOP if high.any() else n
    limit = 0. if kind == "wild" else STEM_TOLERANCE
    if np.any(np.abs(waves[:end]) > limit):
        failures.append("wave_before_touch")

    weakest = None
    if kind == "wild":
        starts = wild_schedule(high)
        # every scheduled wave is heard in its first 0.1 s
        for k in starts:
            part = waves[(k + 1) * HOP:(k + 26) * HOP]
            if len(part) < HOP:
                continue
            if near_rms is None:
                raise ValueError("near background level required")
            level = _db(_rms(part) / max(near_rms, 1e-12))
            weakest = level if weakest is None else min(weakest, level)
        if weakest is not None and weakest < MIN_ONSET_DB:
            failures.append("wave_missing_after_onset")
        # and nothing is left once it and its filter ringing are over
        ended = np.ones(n, bool)
        for k in starts:
            ended[(k + 1) * HOP:(k + 1 + WAVE_FRAMES) * HOP] = False
        if np.any(waves[ended]):
            failures.append("wave_after_event_end")
    else:
        # a touch after 0.5 s without one is always accepted: a wave within 0.5 s
        for k in np.flatnonzero(high):
            if not high[max(0, k - 125):k].any():
                part = waves[(k + 1) * HOP:(k + 1) * HOP + SR // 2]
                if len(part) >= HOP and not np.any(part):
                    failures.append("wave_missing_after_onset")
                    break

    # background in every 0.1 s while proximity >= 0.1 is held for >= 0.5 s
    near = np.concatenate([[False], held >= np.float32(.1), [False]]).astype(np.int8)
    step = SR // 10
    missing = False
    for first, stop in zip(np.flatnonzero(np.diff(near) == 1), np.flatnonzero(np.diff(near) == -1)):
        if stop - first < 125:
            continue
        part = background[(first + 1) * HOP:(stop + 1) * HOP]
        missing |= any(not np.any(part[i:i + step]) for i in range(0, len(part) - step + 1, step))
    if missing:
        failures.append("background_missing")
    result = {"status": "FAIL" if failures else "PASS", "failures": failures}
    if kind == "wild":
        result["weakest_onset_db_re_near"] = weakest
    return result


def timing_probe(data):
    """Measured latency and release-to-silence of the public forward.

    Silence, then a touch, then release. The sources give: first sound exactly
    192 samples after the touch; exact zero once the 50-frame master fade and
    the 192-sample transport are over.
    """
    onset, release, total = 10, 50, 150         # frames
    control = np.zeros(total * HOP, np.float32)
    control[onset * HOP:release * HOP] = 1.
    heard = np.flatnonzero(_render(_load(data), control, control)[0])
    latency = int(heard[0]) - onset * HOP if len(heard) else None
    tail = int(heard[-1]) + 1 - release * HOP if len(heard) else None
    bound = 51 * HOP
    return {"latency": {"status": "PASS" if latency == HOP else "FAIL",
                        "measured_samples": latency, "expected_samples": HOP},
            "release": {"status": "PASS" if tail is not None and tail <= bound else "FAIL",
                        "measured_samples": tail, "bound_samples": bound}}


def peak_check(pre):
    pre = np.asarray(pre)
    if not np.isfinite(pre).all():
        raise ValueError("nonfinite audio")
    peak = float(np.max(np.abs(pre), initial=0.))
    count = int(np.count_nonzero(np.abs(pre) > 1.))
    return {"status": "PASS" if peak <= 10 ** (-1 / 20) and not count else "FAIL",
            "pre_clamp_peak": peak, "clipped_samples": count}


def active_mask(sensor, gate):
    on = (np.asarray(sensor) > 0) | (np.asarray(gate) > .5)
    return np.concatenate([np.zeros(HOP, bool), on])[:len(on)]


def file_metrics(y, mask):
    y = np.asarray(y, np.float64)
    if not np.isfinite(y).all():
        raise ValueError("nonfinite audio")
    return {"sample_peak": float(np.max(np.abs(y), initial=0.)),
            "oversampled_peak_4x": float(np.max(np.abs(resample_poly(y, 4, 1)), initial=0.)),
            "full_rms": float(np.sqrt(np.mean(y ** 2))),
            "matched_rms": float(np.sqrt(np.mean(y[mask] ** 2))) if np.any(mask) else None}


def check_destination(parent, name):
    if not name or name in (".", "..") or "/" in name or "\x00" in name:
        raise ValueError("output must be a single fresh name")
    path = Path(parent) / name
    if os.path.lexists(path):
        raise FileExistsError(path)
    return path


class Output:
    """Exclusive, descriptor-anchored staging under a trusted parent."""

    def __init__(self, parent, name):
        self.parent = Path(parent)
        if not self.parent.is_absolute() or ".." in self.parent.parts:
            raise ValueError("invalid parent")
        self.name = name
        check_destination(self.parent, name)
        self.fds = []

    def __enter__(self):
        parent, self.chain = _open_chain(self.parent)
        self.fds.append(parent)
        self.parent_fd = parent
        try:
            fcntl.flock(parent, fcntl.LOCK_EX)
            check_destination(self.parent, self.name)
            self.staging_name = "." + self.name + "." + secrets.token_hex(12) + ".partial"
            os.mkdir(self.staging_name, 0o700, dir_fd=parent)
            root = os.open(self.staging_name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                           dir_fd=parent)
            self.fds.append(root)
            self.root_fd = root
            _check_directory(root)
            self.staging = self.parent / self.staging_name
            self.nodes = [(parent, self.staging_name, _identity(root))]
            self.dirs = {(): root}
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, *args):
        for fd in reversed(self.fds):
            os.close(fd)
        self.fds.clear()

    def verify(self):
        fd, chain = _open_chain(self.parent)
        os.close(fd)
        if chain != self.chain:
            raise RuntimeError("parent changed")
        for parent, name, identity in self.nodes:
            try:
                info = os.stat(name, dir_fd=parent, follow_symlinks=False)
            except OSError as error:
                raise RuntimeError("output changed") from error
            if (info.st_dev, info.st_ino) != identity:
                raise RuntimeError("output changed")

    def write(self, relative, data):
        parts = relative.split("/")
        if any(not p or p in (".", "..") or "\x00" in p for p in parts):
            raise ValueError("invalid output path")
        self.verify()
        key = ()
        fd = self.root_fd
        for component in parts[:-1]:
            key += (component,)
            if key not in self.dirs:
                os.mkdir(component, 0o700, dir_fd=fd)
                child = os.open(component, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                                dir_fd=fd)
                self.fds.append(child)
                _check_directory(child)
                self.nodes.append((fd, component, _identity(child)))
                self.dirs[key] = child
            fd = self.dirs[key]
        child = os.open(parts[-1], os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                        0o600, dir_fd=fd)
        self.nodes.append((fd, parts[-1], _identity(child)))
        with os.fdopen(child, "wb") as stream:
            stream.write(data)

    def publish(self):
        self.verify()
        libc = ctypes.CDLL(None, use_errno=True)
        rename = libc.renameat2
        rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int,
                           ctypes.c_char_p, ctypes.c_uint]
        rename.restype = ctypes.c_int
        if rename(self.parent_fd, os.fsencode(self.staging_name),
                  self.parent_fd, os.fsencode(self.name), 1):
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error), str(self.parent / self.name))
        # later writes go into the published folder
        self.nodes[0] = (self.parent_fd, self.name, self.nodes[0][2])


def _load(data):
    return torch.jit.load(io.BytesIO(data), map_location="cpu").eval()


def _render(model, sensor, gate, blocks=(BLOCK,), stems=False):
    sensor, gate = np.asarray(sensor, np.float32), np.asarray(gate, np.float32)
    if len(sensor) == 0 or sensor.shape != gate.shape or sensor.ndim != 1:
        raise ValueError("invalid controls")
    x = torch.zeros(1, 3, len(gate))
    x[0, 0] = SEED
    x[0, 1] = torch.from_numpy(sensor.copy())
    x[0, 2] = torch.from_numpy(gate.copy())
    output = []
    with torch.inference_mode():
        i = k = 0
        while i < len(gate):
            block = x[..., i:i + blocks[k % len(blocks)]]
            y = model.forward_stems(block) if stems else model(block)
            channels = 2 if stems else 1
            if tuple(y.shape) != (1, channels, block.shape[-1]):
                raise ValueError("bad output shape")
            output.append(y[0])
            i += block.shape[-1]
            k += 1
    out = torch.cat(output, -1).numpy().copy()
    if not np.isfinite(out).all():
        raise ValueError("nonfinite audio")
    return out


def render_stems(data, kind, sensor, gate, blocks=(BLOCK,)):
    model = _load(data)
    mix = _render(model, sensor, gate, blocks)[0]
    if kind == "wild":
        background, waves = _render(_load(data), sensor, gate, blocks, stems=True)
        err = float(np.max(np.abs(np.clip(background + waves, -1, 1) - mix)))
        return {"mix": mix, "background": background, "waves": waves,
                "state": {"accepted_events": int(model.map_state[0, 5])},
                "validation": {"status": "PASS" if err <= STEM_TOLERANCE else "FAIL",
                               "mix_error": err}}
    if kind != "v2":
        raise ValueError("unknown model")

    def diagnostic(mute_background=False, mute_waves=False):
        model = _load(data)
        model.gain /= HEADROOM
        if mute_background:
            mapper = model.mapper.mapper
            mapper.background = torch.full_like(mapper.background, -300.)
        if mute_waves:
            model.silent_db = float("inf")
        y = _render(model, sensor, gate, blocks)[0]
        if np.max(np.abs(y), initial=0.) >= 1.:
            raise ValueError("diagnostic saturated")
        return y * np.float32(HEADROOM)

    pre = diagnostic()
    background = diagnostic(mute_waves=True)
    waves = pre - background
    floor = diagnostic(mute_background=True, mute_waves=True)
    direct = diagnostic(mute_background=True) - floor
    err = float(np.max(np.abs(waves - direct)))
    mix_err = float(np.max(np.abs(np.clip(pre, -1, 1) - mix)))
    return {"mix": mix, "background": background, "waves": waves,
            "validation": {"status": "PASS" if max(err, mix_err) <= STEM_TOLERANCE else "FAIL",
                           "wave_error": err, "mix_error": mix_err,
                           "muted_floor_peak": float(np.max(np.abs(floor)))}}


def _wav(data):
    buffer = io.BytesIO()
    sf.write(buffer, data, SR, subtype="FLOAT", format="WAV")
    return buffer.getvalue()


def _hashes(data, encoded):
    """File hash, and a hash of the raw float32 samples: WAV headers hold a time stamp."""
    samples = np.ascontiguousarray(data, dtype=np.float32)
    return {"sha256": hashlib.sha256(encoded).hexdigest(),
            "samples_sha256": hashlib.sha256(samples.tobytes()).hexdigest()}


def wild_hold_trace(data, frames):
    mapper = _load(data).mapper
    state = mapper.initial_state(1, SEED)
    one = torch.ones(1, 1)
    events = []
    with torch.inference_mode():
        for frame in range(frames):
            _, _, state = mapper(one, one, state)
            if int(state[0, 4]) == frame:
                slot = 7 if int(state[0, 7]) == frame else 10
                events.append({"frame": frame, "age": int(state[0, 15]),
                               "intensity": float(state[0, slot + 2])})
    return {"starts": events}


def hold_trace_check(trace):
    starts = trace["starts"]
    valid = (len(starts) == 47 and starts[-1]["frame"] == 10000
             and sum(e["frame"] < 10000 for e in starts) == 46
             and sum(e["frame"] <= 7500 for e in starts) == 31
             and all(e["age"] == min(e["frame"], 7500)
                     and abs(e["intensity"] - e["age"] / 7500.) < 1e-12
                     for e in starts))
    return {"status": "PASS" if valid else "FAIL"}


def rendered_hold_check(length, count):
    status = "NOT_MEASURED" if length != 46 * SR else "PASS" if count == 46 else "FAIL"
    return {"status": status, "accepted_events": count, "expected_events": 46}


def reset_probe(data, kind):
    model = _load(data)
    n = 8 * HOP + 37
    sensor = np.full(n, .5, np.float32)
    gate = np.zeros(n, np.float32)
    gate[HOP:3*HOP] = 1.
    _render(model, sensor, gate)
    pending = model.out_fifo.clone()
    if kind == "v2":
        pending = pending.unsqueeze(0)
    missing = HOP - pending.shape[-1]
    extension = (pending[:, -1:].expand(-1, missing) if pending.shape[-1]
                 else torch.zeros(pending.shape[0], missing))
    due = torch.cat((pending, extension), dim=-1)
    k = torch.arange(HOP, dtype=due.dtype)
    weight = torch.cos(k * (1.5707963267948966 / (HOP - 1))).pow(2)
    weight[-1] = 0.
    expected = (due * weight).sum(0).clamp(-1., 1.).numpy()
    model.set_reset(1.)
    actual = _render(model, np.full(HOP, .5, np.float32),
                     np.zeros(HOP, np.float32), [HOP])[0]
    err = float(np.max(np.abs(actual - expected)))
    peak = float(np.max(np.abs(expected)))
    seed = int(model.map_state[0, 0])
    valid_seed = seed == (SEED + 7368787) % 16777213
    return {"status": "PASS" if peak > 0 and err <= 1e-6 and actual[-1] == 0 and valid_seed else "FAIL",
            "pending_peak": peak, "max_abs_error": err, "last_sample": float(actual[-1]),
            "seed_after_reset": seed,
            "pending_samples": int(pending.shape[-1]),
            "method": "V2 fades clamped FIFO; Wild fades separate stems then clamps sum"}


def stream_probe(data):
    n = 140 * HOP + 37
    sensor = np.ones(n, np.float32)
    sensor[20*HOP:80*HOP] = 0.
    gate = np.zeros(n, np.float32)
    gate[5*HOP:6*HOP] = 1.
    a = _render(_load(data), sensor, gate)[0]
    b = _render(_load(data), sensor, gate, [1, 1024, 7, 191, 192, 193, 64, 5000, 333])[0]
    quiet = _render(_load(data), sensor, np.zeros_like(gate))[0]
    error = float(np.max(np.abs(a - b)))
    reentry = float(np.max(np.abs(a[81*HOP:] - quiet[81*HOP:])))
    return {"partition": {"status": "PASS" if error < 1e-4 else "FAIL", "max_abs_error": error},
            "reentry": {"status": "PASS" if reentry < 1e-6 else "FAIL", "max_abs_error": reentry}}


def scenario_measurements(name, mix, waves):
    """Descriptive signal proxies; analysis boundaries follow the transport FIFO."""
    mix, waves = np.asarray(mix), np.asarray(waves)

    def window(signal, start, end):
        a = round(start * SR) + HOP
        b = round(end * SR) + HOP
        return signal[a:b] if 0 <= a < b <= len(signal) else None

    def rms(signal):
        return float(np.sqrt(np.mean(signal.astype(np.float64) ** 2)))

    def spectrum(signal):
        fft = np.fft.rfft(signal.astype(np.float64))
        energy = np.abs(fft) ** 2
        frequencies = np.fft.rfftfreq(len(signal), 1 / SR)
        total = float(energy.sum())
        return float(energy[frequencies >= 6000].sum() / total) if total else 0.

    if name == "08_low_proximity_steps":
        windows = [window(mix, 4.5 + 4*i, 6 + 4*i) for i in range(5)]
        if any(part is None for part in windows):
            return {"status": "NOT_MEASURED"}
        levels = [rms(part) for part in windows]
        return {"status": "INFO", "plateaus": {
            str(level): {"rms": levels[i],
                         "ratio_to_0.1": levels[i] / levels[0] if levels[0] else None,
                         "high_frequency_energy_fraction": spectrum(windows[i])}
            for i, level in enumerate((.1, .2, .3, .4, .5))}}

    onset_times = {"04_touch_only": (1., 11., 19.5),
                   "05_combined": (16., 29., 31., 43.),
                   "07_long_hold": (2.,), "09_continuous_hold": (2.,)}.get(name, ())
    onsets = []
    for onset in onset_times:
        at = round(onset * SR) + HOP
        early = window(waves, onset, onset + .1)
        decay = window(waves, onset + .2, onset + 1.)
        tail = window(waves, onset + 1., onset + 1.1)
        if early is None or decay is None or tail is None or at >= len(mix):
            continue
        onsets.append({"time_s": onset, "boundary_jump": float(abs(mix[at] - mix[at-1])),
                       "early_rms": rms(early), "decay_rms": rms(decay),
                       "tail_rms": rms(tail), "high_frequency_energy_fraction": spectrum(early),
                       "roughness_first_difference_rms": rms(np.diff(early))})
    result = {"status": "INFO" if len(onsets) == len(onset_times) else "NOT_MEASURED",
              "onsets": onsets}
    if name == "05_combined":
        release = window(waves, 17., 18.)
        result["release_while_near_rms"] = rms(release) if release is not None else None
    return result


def required_measurement_keys():
    return [f"{name}/{stream}/{kind}"
            for name in ("04_touch_only", "05_combined", "07_long_hold",
                         "08_low_proximity_steps", "09_continuous_hold")
            for stream in (("both",) if name == "08_low_proximity_steps"
                           else ("both", "proximity_only", "touch_only"))
            for kind in ("v2", "wild")]


def measurement_coverage(diagnostics):
    required = required_measurement_keys()
    failed = [key for key in required if diagnostics.get(key, {}).get("status") == "FAIL"]
    missing = [key for key in required
               if diagnostics.get(key, {}).get("status") not in ("INFO", "PASS", "FAIL")]
    return {"status": "FAIL" if failed else "NOT_MEASURED" if missing else "PASS",
            "missing": missing, "failed": failed}


def _model_inputs(paths, hashes):
    data = {}
    for kind in ("v2", "wild"):
        data[kind] = Path(paths[kind]).read_bytes()
        if hashlib.sha256(data[kind]).hexdigest() != hashes[kind]:
            raise ValueError(f"{kind} model hash mismatch")
        model = _load(data[kind])
        output_shape = (2, HOP) if kind == "wild" else (HOP,)
        if (model.forward_params.tolist() != [3, 1, 1, 1]
                or model.reset_params.tolist() != [2]
                or list(model.get_methods()) != ["forward"]
                or list(model.get_attributes()) != ["reset"]
                or int(model.quiet) != NEVER
                or model.sr != SR or model.hop != HOP or model.latency_samples != HOP
                or abs(model.gain - 10 ** (1.7575876641916413 / 20)) > 1e-9
                or int(model.playing) != 0 or int(model.resets) != 0
                or int(model.dry_left) != 3 or model.get_reset() != 0
                or tuple(model.in_fifo.shape) != (3, 0)
                or tuple(model.out_fifo.shape) != output_shape
                or bool(torch.count_nonzero(model.out_fifo))
                or not torch.equal(model.map_state, model.mapper.initial_state(1, 0))
                or not torch.equal(model.envelope_state, model.envelope.initial_state(1))
                or not torch.equal(model.tails, model.synth.initial_tail(2))
                or (kind == "wild" and not hasattr(model, "forward_stems"))):
            raise ValueError(f"{kind} model ABI or initial state invalid")
    return data


def _input_identities(paths):
    identities = {}
    for kind, path in paths.items():
        info = os.stat(path, follow_symlinks=False)
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f"{kind} model must be a regular file, not a symlink")
        identities[kind] = (info.st_dev, info.st_ino)
    return identities


def pinned_snapshot(expected):
    result = {}
    for path, digest in expected.items():
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
            with os.fdopen(fd, "rb") as stream:
                info = os.fstat(stream.fileno())
                if not stat.S_ISREG(info.st_mode):
                    raise ValueError("not a regular file")
                found = hashlib.sha256(stream.read()).hexdigest()
                current = os.stat(path, follow_symlinks=False)
                if (info.st_dev, info.st_ino) != (current.st_dev, current.st_ino):
                    raise ValueError("identity changed")
            if found != digest:
                raise ValueError("hash mismatch")
        except (OSError, ValueError) as error:
            raise ValueError(f"protected input {path}: {error}") from error
        result[str(path)] = {"sha256": found, "device": info.st_dev, "inode": info.st_ino}
    return result


def candidate_manifest(candidate, candidate_hash, expected_inputs):
    path = Path(candidate).parent / "manifest.json"
    try:
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        identity = pinned_snapshot({path: digest})
        manifest = json.loads(raw)
        actual = manifest["inputs"]
        valid = all(actual.get(str(path)) == wanted or
                    (path.name == "design.json" and any(
                        key.endswith("/seawaves/design.json") and value == wanted
                        for key, value in actual.items()))
                    for path, wanted in expected_inputs.items())
        if (not valid or manifest["candidate_sha256"] != candidate_hash
                or manifest["derivative"] != "V2 wild waves"
                or manifest["trusted_writer_precondition"] is not True
                or not manifest["source"]["source_commit"]):
            raise ValueError("metadata mismatch")
        return {"manifest": manifest, "snapshot": identity}
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"candidate manifest invalid: {error}") from error


def _run(parent, name, paths, hashes, controls, *, synthetic=False):
    """Run on snapshots; custom controls and parent are restricted to fixture use."""
    if not synthetic and Path(parent) != LISTENING_ROOT:
        raise ValueError("production output parent is not pinned")
    pinned = {**INPUTS, HISTORICAL_KEY: HISTORICAL_KEY_HASH} if not synthetic else {}
    protected = pinned_snapshot(pinned)
    provenance = candidate_manifest(paths["wild"], hashes["wild"], INPUTS) if not synthetic else None
    identities = _input_identities(paths)
    data = _model_inputs(paths, hashes)
    if not synthetic and hashes["v2"] != REFERENCE_HASH:
        raise ValueError("V2 reference hash mismatch")
    names = tuple(default_scenarios())
    if tuple(controls) != names:
        raise ValueError("scenario order mismatch")
    for sensor, gate in controls.values():
        if (sensor.ndim != 1 or gate.shape != sensor.shape or not len(sensor)
                or not np.isfinite(sensor).all() or not np.isfinite(gate).all()):
            raise ValueError("invalid controls")
    destination = check_destination(parent, name)
    source = source_state(destination)
    checks, files, definitions, diagnostics, shortlist = {}, {}, {}, {}, {}
    with Output(parent, name) as out:
        package = Path(__file__).resolve().parents[1]
        out.write("ATTRIBUTION.md", (package / "ATTRIBUTION.md").read_bytes())
        out.write("POLYDDSP_LICENSE.txt", (package / "POLYDDSP_LICENSE.txt").read_bytes())
        for kind in ("v2", "wild"):
            checks[f"{kind}_reset_partial_hop"] = reset_probe(data[kind], kind)
            for probe, result in {**timing_probe(data[kind]),
                                  **stream_probe(data[kind])}.items():
                checks[f"{kind}_{probe}"] = result
        checks["wild_proximity_levels"] = proximity_probe(data["wild"])
        near_rms = checks["wild_proximity_levels"]["near_rms"]
        trace = wild_hold_trace(data["wild"], 10001)
        diagnostics["wild_hold"] = trace
        checks["wild_hold_schedule"] = hold_trace_check(trace)
        for scenario, pair in controls.items():
            definitions[scenario] = {"seconds": len(pair[0]) / SR, "stream_controls_sha256": {},
                                     "physical_rule": {}}
            for stream, (sensor, gate) in control_streams(*pair).items():
                definitions[scenario]["stream_controls_sha256"][stream] = stream_hash(sensor, gate)
                definitions[scenario]["physical_rule"][stream] = physical_rule(sensor, gate)
                mask = active_mask(sensor, gate)
                results = {}
                for kind in ("v2", "wild"):
                    result = render_stems(data[kind], kind, sensor, gate)
                    results[kind] = result
                    if (scenario, stream, kind) == ("09_continuous_hold", "both", "wild"):
                        checks["wild_rendered_hold_events"] = rendered_hold_check(
                            len(sensor), result["state"]["accepted_events"])
                    diagnostics[f"{scenario}/{stream}/{kind}"] = scenario_measurements(
                        scenario, result["mix"], result["waves"])
                    check = result["validation"]
                    checks[f"{scenario}/{stream}/{kind}/stems"] = check
                    checks[f"{scenario}/{stream}/{kind}/audio"] = audio_check(
                        kind, sensor, gate, result["mix"], result["background"], result["waves"],
                        near_rms=near_rms)
                    pre = result["background"] + result["waves"]
                    peak = peak_check(pre)
                    if kind == "v2":
                        peak["status"] = "INFO"
                    checks[f"{scenario}/{stream}/{kind}/headroom"] = peak
                    for part in ("mix", "background", "waves"):
                        suffix = "" if part == "mix" else "__" + part
                        relative = f"{scenario}/{stream}/{kind}{suffix}.wav"
                        encoded = _wav(result[part])
                        out.write(relative, encoded)
                        files[relative] = {**file_metrics(result[part], mask),
                                           **_hashes(result[part], encoded)}
                a = file_metrics(results["v2"]["mix"], mask)["matched_rms"]
                b = file_metrics(results["wild"]["mix"], mask)["matched_rms"]
                diagnostics[f"{scenario}/{stream}/relative_mix"] = {
                    "matched_rms_ratio": b / a if a else None,
                    "matched_rms_db": float(20 * np.log10(b / a)) if a and b else None}
                if stream == "both":
                    for prefix, selected in SHORTLIST:
                        if selected != scenario:
                            continue
                        for content, audio in (
                                ("control", np.stack(pair, axis=1)),
                                ("v2", results["v2"]["mix"]), ("wild", results["wild"]["mix"])):
                            filename = f"{prefix}_{content.upper()}.wav"
                            encoded = _wav(audio)
                            out.write(f"shortlist/{filename}", encoded)
                            shortlist[filename] = {"scenario": scenario, "stream": stream,
                                                   "content": content, **_hashes(audio, encoded)}
        checks["measurement_coverage"] = measurement_coverage(diagnostics)
        status = verdict(checks, expected_checks(names))
        key = {"publication_status": "complete only if completion.json exists",
               "acceptance_status": status,
               "models": {k: {"path": str(paths[k]),
                                                          "sha256": hashes[k]} for k in data},
               "source": source, "candidate_provenance": provenance,
               "protected_inputs": protected, "sample_rate": SR, "seed": SEED,
               "callback_samples": BLOCK, "latency_samples": HOP,
               "scenarios": definitions, "shortlist": shortlist,
               "notes": ["CONTROL files are control signals, not speaker audio.",
                         "Isolated streams are counterfactual. Historical both streams can violate "
                         "the strict physical touch iff mapped proximity > 0.98 rule.",
                         "touch_only includes contact background; __waves isolates wave audio.",
                         "Masks use undelayed control shifted by 192 samples. Gate pooling is maximum per hop."]}
        metrics = {"status": status, "checks": checks, "files": files,
                   "diagnostics": diagnostics}
        records = {"key.json": (json.dumps(key, indent=2) + "\n").encode(),
                   "metrics.json": (json.dumps(metrics, indent=2, allow_nan=False) + "\n").encode()}
        for record, content in records.items():
            out.write(record, content)
        if ((provenance is not None and candidate_manifest(paths["wild"], hashes["wild"], INPUTS) != provenance)
                or pinned_snapshot(pinned) != protected or _input_identities(paths) != identities
                or any(Path(paths[k]).read_bytes() != data[k] for k in data)
                or source_state(destination) != source):
            raise RuntimeError("model or source changed")
        out.publish()
        # completion is claimed only after the drift checks and the rename
        out.write("completion.json", (json.dumps(
            {"completion": "complete", "acceptance_status": status,
             "sha256": {name: hashlib.sha256(content).hexdigest()
                        for name, content in records.items()}}, indent=2) + "\n").encode())
    return destination


def run(candidate, candidate_sha256, output, *, trusted_writer=False):
    if trusted_writer is not True:
        raise ValueError("trusted-writer opt-in required")
    output = Path(output)
    if (not output.is_absolute() or ".." in output.parts
            or output.parent != LISTENING_ROOT
            or Path(os.path.realpath(LISTENING_ROOT)) != LISTENING_ROOT):
        raise ValueError("output must be a fresh direct child of the pinned listening root")
    if (len(candidate_sha256) != 64
            or any(c not in "0123456789abcdef" for c in candidate_sha256)):
        raise ValueError("invalid candidate SHA-256 hash")
    check_destination(LISTENING_ROOT, output.name)
    controls = default_scenarios()
    verify_historical_controls(controls, json.loads(HISTORICAL_KEY.read_bytes()))
    return _run(LISTENING_ROOT, output.name,
                {"v2": REFERENCE, "wild": Path(candidate)},
                {"v2": REFERENCE_HASH, "wild": candidate_sha256},
                controls)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--candidate-sha256", required=True)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--trusted-writer", action="store_true")
    args = parser.parse_args()
    result = run(args.candidate, args.candidate_sha256, args.output_dir,
                 trusted_writer=args.trusted_writer)
    metrics = json.loads((result / "metrics.json").read_text())
    print(f"Published: {result}; acceptance: {metrics['status']}")
    raise SystemExit({"PASS": 0, "FAIL": 1, "NOT_MEASURED": 2}[metrics["status"]])


if __name__ == "__main__":
    main()
