#!/usr/bin/env python3
"""Render the four Sentire originals (SuperCollider NRT) and their DDSP clones.

    python3 scripts/similarity/forestpad/render.py --out ~/similarity-runs

Follows docs/similarity/SPEC.md. Needs sclang (with the Sentire classes), scsynth,
~/sentire, ~/sentire-models and, for the fidelity check, the training repository
(only its ``list_takes``) and the development recordings. No sound device.
"""
import argparse
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
HOME = Path.home()
SENTIRE = HOME / "sentire"
MODELS = HOME / "sentire-models"
TRAINING = HOME / "Documents/polyddsp-fork-wt-M"  # data_v7.list_takes and its guards
SCRATCH = Path("/tmp/opencode/similarity-sentire")

SR = 48_000
TOUCH_LEVEL = np.float32(0.98)
PROX_LAG = 256       # ch11 (mapped proximity) lags the raw sensor in every v7 take
TRIG_LAG = 64        # touch synth, timer and new root follow the recorded gate
CLONE_LATENCY = 192
NN_BLOCK = 1024      # nn.ar buffer size of 06_ddsp_models.scd
SEEDS = {"original_A": range(1, 9), "original_B": range(9, 13)}
CLONE_SEEDS = range(101, 105)
TOUCH_SEED_OFFSET = 1000  # the two stems must not share one noise sequence
SCENARIOS = ("levels", "sweep", "touch", "long_touch", "gesture")

# gate_lag: samples from raw sensor > 0.98 to the recorded gate (ch8 -> ch9).
# delays: limiter look-ahead of (continuous, touch), as removed from the training targets.
PAIRS = {
    "forestPad": dict(
        scd="02_forestPad.scd", gate_lag=64, delays=(960, 0), base=0,
        clones={"new": ("forestPad-20261227.ts", "305c74c9", "current"),
                "old": ("forestPad.ts", "40f22ae3", "older")},
        recordings="Dataset_v7_13ch_20261210"),
    "harmonicSwarm": dict(
        scd="03_harmonicSwarm.scd", gate_lag=64, delays=(1920, 1920), base=5,
        clones={"new": ("harmonicSwarm.ts", "9febdf7c", "current")},
        recordings="Dataset_v7_13ch_harmonicSwarm"),
    "mossAndMist": dict(
        scd="05_moss_and_mist.scd", gate_lag=64, delays=(0, 0), base=0,
        clones={"new": ("mossAndMist.ts", "44bbc5ff", "current")},
        recordings="Dataset_v7_13ch_mossAndMist_full_20261215"),
    "whisperingCanopy": dict(
        scd="01_canopy.scd", gate_lag=128, delays=(1920, 0), base=0,
        clones={"new": ("whisperingCanopy.ts", "866978e8", "current")},
        recordings="Dataset_v7_13ch_whisperingCanopy"),
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def shift(x, n):
    """Delay by n samples, holding the first value."""
    return np.concatenate([np.full(n, x[0], x.dtype), x[:len(x) - n]]) if n else x.copy()


def mono(x):
    return 0.5 * (x[:, 0] + x[:, 1])


# -- control scripts -----------------------------------------------------------

class Script:
    """Sensor and note breakpoints (linear in between; a step is two neighbours)."""

    def __init__(self, base):
        self.n, self.sensor, self.root = 0, 0.0, base
        self.points = [(0, 0.0, base)]
        self.events, self.holds = [], []

    def _point(self, n, sensor, root):
        if n > self.points[-1][0]:
            self.points.append((n, float(sensor), float(root)))

    def hold(self, seconds):
        self.n += int(round(seconds * SR / 64)) * 64

    def jump(self, sensor, root=None):
        root = self.root if root is None else root
        if self.points[-1][0] == self.n and self.n:  # a ramp ends here
            self.points[-1] = (self.n - 1, self.sensor, self.root)
        else:
            self._point(self.n - 1, self.sensor, self.root)
        if np.float32(sensor) > TOUCH_LEVEL >= np.float32(self.sensor):
            self.events.append({"sample": self.n, "kind": "touch"})
        self.sensor, self.root = sensor, root
        if self.points[-1][0] == self.n:  # sample 0
            self.points[-1] = (self.n, float(sensor), float(root))
        else:
            self._point(self.n, sensor, root)

    def ramp(self, sensor, seconds):
        self._point(self.n, self.sensor, self.root)
        self.hold(seconds)
        self.sensor = sensor
        self._point(self.n, sensor, self.root)

    def arrays(self):
        p = np.array(self.points)
        t = np.arange(self.n)
        return (np.interp(t, p[:, 0], p[:, 1]).astype(np.float32),
                np.interp(t, p[:, 0], p[:, 2]).astype(np.float32))


def scenario(name, notes, base, reverse=False):
    s = Script(base)
    if name == "levels":
        levels = sorted([i / 20 for i in range(21)] + [0.979, 0.98, 0.981])
        for v in levels[::-1] if reverse else levels:
            s.jump(0.0)
            s.hold(1)
            s.jump(v)
            s.hold(4)
            start = s.n / SR
            s.hold(6)
            s.holds.append({"value": v, "label": f"{v:g}", "start_s": start, "end_s": s.n / SR})
    elif name == "sweep":
        for period in (20, 8, 3):
            s.ramp(0.98, period / 2)
            s.ramp(0.0, period / 2)
            s.hold(2)
    elif name == "touch":
        s.hold(2)
        for held in (0.2, 1, 3, 6):
            s.jump(1.0)
            s.hold(held)
            s.jump(0.0)
            s.hold(5)
        for note in notes:  # onsets 4 s apart
            s.jump(1.0, note)
            s.hold(1)
            s.jump(0.0)
            s.hold(3)
    elif name == "long_touch":
        s.hold(1)
        s.jump(1.0)
        s.hold(45)
        s.jump(0.0)
        s.hold(5)
    elif name == "gesture":  # 4 x 15 s: approach, near movement, touch, release
        for k, (held, note) in enumerate(zip((1.5, 3, 0.5, 2.5), (1, 3, 0, 4))):
            s.hold(1)
            s.ramp(0.7, 4)
            for v, dur in ((0.9, 1), (0.6, 1.5), (0.97, 1), (0.8, 0.5), (0.96, 0.5)):
                s.ramp(v, dur)
            s.jump(1.0, notes[note % len(notes)])
            s.hold(held)
            s.jump(0.96)
            s.ramp(0.0, 2.5)
            s.hold(15 * (k + 1) - s.n / SR)
    else:
        raise ValueError(name)
    return s


def controls(sensor, root_script, gate_lag):
    """Clone inputs (root, raw sensor, gate) and original inputs
    (sensor for the mapping, root, touch trigger), lagged as in the recordings."""
    gate = shift((sensor > TOUCH_LEVEL).astype(np.float32), gate_lag)
    root = shift(root_script, gate_lag + TRIG_LAG)
    return (np.stack([root, sensor, gate]),
            np.stack([shift(sensor, PROX_LAG), root, shift(gate, TRIG_LAG)], axis=1))


# -- SuperCollider NRT ---------------------------------------------------------

def compile_defs(pairs):
    env = {k: v for k, v in os.environ.items() if k not in ("DISPLAY", "WAYLAND_DISPLAY")}
    env.update(QT_QPA_PLATFORM="offscreen", SIM_OUT=str(SCRATCH),
               SIM_SOUNDS=" ".join(f"{p}:{SENTIRE / 'Sounds' / PAIRS[p]['scd']}" for p in pairs))
    run = subprocess.run(["sclang", str(HERE / "defs.scd")], env=env, capture_output=True,
                         text=True, timeout=300, stdin=subprocess.DEVNULL)
    if "DEFS_WRITTEN" not in run.stdout or "ERROR" in run.stdout:
        raise RuntimeError("sclang failed:\n" + run.stdout[-6000:])
    return {w[1]: [float(x) for x in w[2:]]
            for w in (line.split() for line in run.stdout.splitlines()) if w[:1] == ["NOTES"]}


def _osc_str(s):
    b = s.encode() + b"\0"
    return b + b"\0" * (-len(b) % 4)


def _bundle(seconds, address, *args):
    tags, data = ",", b""
    for a in args:
        if isinstance(a, str):
            tags, data = tags + "s", data + _osc_str(a)
        else:
            tags, data = tags + "i", data + struct.pack(">i", a)
    msg = _osc_str(address) + _osc_str(tags) + data
    body = b"#bundle\0" + struct.pack(">Q", int(seconds * 2 ** 32)) + struct.pack(">i", len(msg)) + msg
    return struct.pack(">i", len(body)) + body


def nrt_stem(pair, stem, ctl_path, n, seed):
    """One stem as (n, 4): left, right, mapped proximity, timer."""
    base = SCRATCH / f"job_{os.getpid()}"
    osc, wav = base.with_suffix(".osc"), base.with_suffix(".wav")
    seed = seed + (TOUCH_SEED_OFFSET if stem == "touch" else 0)
    osc.write_bytes(b"".join([
        _bundle(0, "/d_load", str(SCRATCH / f"{pair}_ctl.scsyndef")),
        _bundle(0, "/d_load", str(SCRATCH / f"{pair}_{stem}.scsyndef")),
        _bundle(0, "/b_allocRead", 0, str(ctl_path)),
        _bundle(0, "/s_new", f"{pair}_ctl", 1000, 0, 0),
        _bundle(0, "/s_new", f"{pair}_{stem}", 1001, 1, 0, "seed", seed,
                "proximity", "a10", "timer", "a11", "freq", "a12", "touch", "a13"),
        _bundle((n + 128) / SR, "/c_set", 0, 0)]))
    run = subprocess.run(["scsynth", "-N", str(osc), "_", str(wav), str(SR), "WAV", "float",
                          "-i", "0", "-o", "4", "-b", "16", "-w", "1024", "-m", "65536"],
                         capture_output=True, text=True, timeout=1800)
    if run.returncode or "FAILURE" in run.stdout or not wav.is_file():
        raise RuntimeError(f"scsynth failed ({pair} {stem}):\n{run.stdout[-2000:]}")
    out = sf.read(str(wav), dtype="float32", always_2d=True)[0]
    wav.unlink()
    osc.unlink()
    assert len(out) >= n, (pair, stem, len(out), n)
    return out[:n]


def original(pair, ctl, seed, delays=(0, 0)):
    """(continuous, touch, proximity, timer), mono stems moved earlier by ``delays``."""
    n = len(ctl)
    total = n + max(delays)
    path = SCRATCH / f"ctl_{os.getpid()}.wav"
    sf.write(path, np.concatenate([ctl, np.repeat(ctl[-1:], total - n, axis=0)]), SR, subtype="FLOAT")
    stems, aux = [], None
    for stem, d in zip(("continuous", "touch"), delays):
        out = nrt_stem(pair, stem, path, total, seed)
        stems.append(mono(out)[d:d + n])
        aux = out[:n, 2:]
    path.unlink()
    return stems[0], stems[1], aux[:, 0], aux[:, 1]


# -- clone ---------------------------------------------------------------------

def clone_raw(model_file, inputs, seed, block=NN_BLOCK):
    """The exported model as nn.ar runs it: reset, then block by block."""
    import torch
    torch.set_num_threads(1)
    model = torch.jit.load(str(MODELS / model_file), map_location="cpu")
    model.set_reset(1.0)
    torch.manual_seed(seed)
    x = torch.from_numpy(np.ascontiguousarray(inputs))[None]
    with torch.no_grad():
        return np.concatenate([model(x[:, :, i:i + block])[0, 0].numpy()
                               for i in range(0, x.shape[2], block)])


def clone(model_file, inputs, seed):
    pad = np.repeat(inputs[:, -1:], CLONE_LATENCY, axis=1)
    out = clone_raw(model_file, np.concatenate([inputs, pad], axis=1), seed)
    assert not out[:CLONE_LATENCY].any(), "clone latency is not the declared zero prefill"
    return out[CLONE_LATENCY:]


# -- rendering -----------------------------------------------------------------

def write_wav(path, x):
    assert np.isfinite(x).all(), path
    sf.write(path, x.astype(np.float32), SR, subtype="FLOAT")


def render_job(job):
    out, pair, source, name, seed, notes = job
    p = PAIRS[pair]
    reverse = source.startswith("reversed_")
    sensor, root = scenario(name, notes, notes[p["base"]], reverse).arrays()
    inputs, ctl = controls(sensor, root, p["gate_lag"])
    if source.startswith("original"):
        cont, touch, _, _ = original(pair, ctl, seed, p["delays"])
        y = cont + touch
    else:
        y = clone(p["clones"][source.split("_", 1)[1]][0], inputs, seed)
    write_wav(out / pair / "audio" / source / f"{name}_s{seed}.wav", y)


def sources(pair, evidence):
    d = {k: list(v) for k, v in SEEDS.items()}
    for c in PAIRS[pair]["clones"]:
        seeds = list(CLONE_SEEDS)
        if evidence[f"clone_{c}"]["deterministic"]:
            seeds = seeds[:1]  # spec 2: a deterministic source has one run
        d[f"clone_{c}"] = d[f"reversed_{c}"] = seeds
    return d


def write_manifest(out, pair, notes, evidence):
    p = PAIRS[pair]
    base = notes[p["base"]]
    scd = SENTIRE / "Sounds" / p["scd"]
    deps = [SENTIRE / "Extensions" / f for f in (
        "classes/SentireSoundEnvironment.sc", "classes/SentireEnvelope.sc", "forks/SegWarp.sc")]
    clones = {}
    for name, (file, prefix, label) in p["clones"].items():
        digest = sha256(MODELS / file)
        assert digest.startswith(prefix), (file, digest)
        clones[name] = {"file": str(MODELS / file), "sha256": digest, "label": label}
    manifest = {
        "pair": pair,
        "original": {"file": str(scd), "sha256": sha256(scd),
                     "dependencies": [{"file": str(f), "sha256": sha256(f)} for f in deps]},
        "deterministic": False,
        "seed_mechanism": f"RandSeed.ir(1, seed) as first UGen of each stem synth; continuous uses "
                          f"the seed, touch uses seed + {TOUCH_SEED_OFFSET}; clones: "
                          f"torch.manual_seed(seed) after reset" + "".join(
            f"; clone {c} is deterministic (noise branch off: forward never advances the torch "
            f"generator), one run" for c in p["clones"] if evidence[f"clone_{c}"]["deterministic"]),
        "tuning_hz": base,
        "control": {"name": "sensor", "unit": "0..1"},
        "clones": clones,
        "latency_removed": {"original continuous": p["delays"][0], "original touch": p["delays"][1],
                            **{f"clone_{c}": CLONE_LATENCY for c in p["clones"]},
                            **{f"reversed_{c}": CLONE_LATENCY for c in p["clones"]}},
        "lags_samples": {
            "note": "transitions give sensor and note at the sensor sample; the renderer derives "
                    "gate = sensor > 0.98 and applies these lags (as in the training recordings)",
            "gate": p["gate_lag"], "root": p["gate_lag"] + TRIG_LAG,
            "original_touch_trigger_and_timer": p["gate_lag"] + TRIG_LAG,
            "original_proximity": PROX_LAG},
        "scenarios": {},
        "sources": sources(pair, evidence),
    }
    (out / pair / "controls").mkdir(parents=True, exist_ok=True)
    for name in SCENARIOS:
        s = scenario(name, notes, base)
        sensor, root = s.arrays()
        inputs, _ = controls(sensor, root, p["gate_lag"])
        k = SR // 100
        np.savez(out / pair / "controls" / f"{name}.npz", t=np.arange(0, s.n, k) / SR,
                 sensor=inputs[1, ::k], root=inputs[0, ::k], gate=inputs[2, ::k])
        manifest["scenarios"][name] = {
            "duration_s": s.n / SR,
            "transitions": [{"sample": n, "sensor": v, "root": r} for n, v, r in s.points],
            "events": s.events, "holds": s.holds}
    (out / pair / "manifest.json").write_text(json.dumps(manifest, indent=1))


def verify(out, pair):
    """All files 48 kHz mono float32, finite, not silent, one length per scenario."""
    m = json.loads((out / pair / "manifest.json").read_text())
    count = 0
    for name, sc in m["scenarios"].items():
        for source, seeds in m["sources"].items():
            if source.startswith("reversed") and name != "levels":
                continue
            digests = set()
            for seed in seeds:
                path = out / pair / "audio" / source / f"{name}_s{seed}.wav"
                info = sf.info(str(path))
                assert (info.samplerate, info.channels, info.subtype) == (SR, 1, "FLOAT"), path
                assert info.frames == round(sc["duration_s"] * SR), path
                x = sf.read(str(path), dtype="float32")[0]
                assert np.isfinite(x).all() and np.abs(x).max() > 1e-4, path
                digests.add(sha256(path))
                count += 1
            assert len(digests) == len(seeds), f"seeds do not change the output: {pair} {source} {name}"
    print(f"{pair}: {count} files verified")


def uses_generator(model_file, inputs):
    import torch
    model = torch.jit.load(str(MODELS / model_file), map_location="cpu")
    model.set_reset(1.0)
    torch.manual_seed(0)
    before = torch.get_rng_state()
    model(torch.from_numpy(np.ascontiguousarray(inputs))[None])
    return not torch.equal(before, torch.get_rng_state())


def seed_evidence(pair, notes):
    """Each stem changes with the seed and repeats with the same seed; clone likewise."""
    p = PAIRS[pair]
    sensor, root = scenario("gesture", notes, notes[p["base"]]).arrays()
    inputs, ctl = controls(sensor[:20 * SR], root[:20 * SR], p["gate_lag"])
    a, a2, b = (original(pair, ctl, s) for s in (1, 1, 2))
    result = {}
    for i, stem in enumerate(("continuous", "touch")):
        assert np.array_equal(a[i], a2[i]), (pair, stem, "same seed differs")
        assert not np.array_equal(a[i], b[i]), (pair, stem, "seed has no effect")
        result[stem] = {"same_seed_identical": True, "other_seed_rms_difference_db":
                        db_rms(a[i] - b[i]) - db_rms(a[i])}
    for c, (file, _, _) in p["clones"].items():
        x, y = clone(file, inputs, 101), clone(file, inputs, 102)
        assert np.array_equal(x, clone(file, inputs, 101)), (pair, c, "same seed differs")
        pad = inputs[:, :4 * SR]
        ref = clone_raw(file, pad, 101)
        blocks = {str(k): float(np.abs(clone_raw(file, pad, 101, k) - ref).max())
                  for k in (64, 192, 4096, pad.shape[1])}
        e = result[f"clone_{c}"] = {
            "deterministic": np.array_equal(x, y), "generator_used": uses_generator(file, pad),
            "same_seed_identical": True,
            "max_abs_difference_to_block_1024": blocks,
            "max_abs_difference_to_other_seed": float(np.abs(clone_raw(file, pad, 102) - ref).max())}
        # identical output counts as deterministic only if no generator is ever drawn from
        assert e["deterministic"] != e["generator_used"], (pair, c, e)
        # nn.ar's block size must matter no more than another noise draw
        assert max(blocks.values()) <= 1.5 * e["max_abs_difference_to_other_seed"] + 1e-6, (pair, c, e)
    return result


# -- fidelity against one development recording ---------------------------------

def db_rms(x):
    return float(10 * np.log10(np.mean(np.square(x, dtype=np.float64)) + 1e-20))


BANDS = (30, 125, 250, 500, 1000, 2000, 4000, 8000, 16000)


def band_frames(x):
    """(frames, bands) level in dB, 4096 Hann, hop 2400."""
    from numpy.lib.stride_tricks import sliding_window_view
    frames = sliding_window_view(x, 4096)[::2400] * np.hanning(4096)
    power = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    f = np.fft.rfftfreq(4096, 1 / SR)
    return 10 * np.log10(np.stack([power[:, (f >= lo) & (f < hi)].sum(1)
                                   for lo, hi in zip(BANDS, BANDS[1:])], 1) + 1e-12)


def compare(x, ref):
    """Level difference, envelope lag and per-band differences of x against ref."""
    fx, fr = band_frames(x), band_frames(ref)
    active = fr > fr.max() - 60  # bands within 60 dB of the loudest
    diff = np.where(active, np.abs(fx - fr), np.nan)
    long_term = np.abs(10 * np.log10((10 ** (fx / 10)).mean(0)) - 10 * np.log10((10 ** (fr / 10)).mean(0)))
    # lag (ms) of x against ref from 5 ms RMS envelopes, 1 ms hop, and the correlation there
    env = [np.sqrt(np.convolve(np.square(v, dtype=np.float64), np.ones(240) / 240, "same")[::48])
           for v in (x, ref)]
    env = [e - e.mean() for e in env]
    lags = range(-100, 101)
    scores = [float(np.dot(np.roll(env[0], -k)[100:-100], env[1][100:-100])) for k in lags]
    best = int(np.argmax(scores))
    r = scores[best] / (np.linalg.norm(env[0][100:-100]) * np.linalg.norm(env[1][100:-100]) + 1e-20)
    with np.errstate(all="ignore"):
        per_band = [float(np.nanmean(c)) if np.isfinite(c).any() else None for c in diff.T]
    return {"level_diff_db": db_rms(x) - db_rms(ref), "lag_ms": int(lags[best]), "envelope_correlation": float(r),
            "frame_band_diff_db": per_band, "long_term_band_diff_db": long_term.tolist()}


def average(dicts):
    out = {}
    for k in dicts[0]:
        a = np.array([[np.nan if v is None else v for v in np.atleast_1d(d[k])] for d in dicts], float)
        with np.errstate(all="ignore"):
            m = [None if np.isnan(c).all() else round(float(np.nanmean(c)), 3) for c in a.T]
        out[k] = m if np.ndim(dicts[0][k]) else m[0]
    return out


def fidelity(out, pair):
    sys.path.insert(0, str(TRAINING))
    from polyddsp.data_v7 import list_takes
    p = PAIRS[pair]
    aiff, _, meta = list_takes(SENTIRE / "Recordings" / p["recordings"], "val")[0]
    rec = sf.read(str(aiff), dtype="float32", always_2d=True)[0]
    sensor, gate, root = rec[:, 8], rec[:, 9], rec[:, 10]
    ctl = np.stack([shift(sensor, PROX_LAG), root, shift(gate, TRIG_LAG)], axis=1)
    skip = SR // 2
    want = {"continuous": mono(rec[:, 4:6])[skip:], "touch": mono(rec[:, 6:8])[skip:]}

    runs = [original(pair, ctl, seed) for seed in SEEDS["original_A"]]  # undelayed, like the recording
    result = {"take": str(aiff), "split": meta["split"], "recorded_sound_sha256": meta.get("sound_file_sha256"),
              "bands_hz": list(BANDS),
              "proximity_max_abs_error": float(np.abs(runs[0][2] - rec[:, 11])[skip:].max()),
              "timer_max_abs_error_s": float(np.abs(runs[0][3] - rec[:, 12])[skip:].max()),
              "original_vs_recording": {}, "seed_vs_seed": {}}
    for i, stem in enumerate(("continuous", "touch", "sum")):
        ys = [(r[0] + r[1] if stem == "sum" else r[i])[skip:] for r in runs]
        ref = want["continuous"] + want["touch"] if stem == "sum" else want[stem]
        result["original_vs_recording"][stem] = average([compare(y, ref) for y in ys])
        spread = [compare(ys[k], ys[(k + 1) % len(ys)]) for k in range(len(ys))]
        # magnitudes: signed differences would cancel around the cycle of seed pairs
        result["seed_vs_seed"][stem] = average(
            [{**d, "level_diff_db": abs(d["level_diff_db"]), "lag_ms": abs(d["lag_ms"])} for d in spread])

    # clone against the training target (stems moved earlier by their limiter delay)
    dc, dt = p["delays"]
    n = len(rec) - max(dc, dt)
    target = mono(rec[:, 4:6])[dc:dc + n] + mono(rec[:, 6:8])[dt:dt + n]
    inputs = np.stack([root, sensor, gate])
    for c, (file, _, _) in p["clones"].items():
        result[f"clone_{c}_vs_recording"] = average(
            [compare(clone(file, inputs, s)[skip:n], target[skip:]) for s in CLONE_SEEDS])
    (out / pair).mkdir(parents=True, exist_ok=True)
    (out / pair / "fidelity.json").write_text(json.dumps(result, indent=1))
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=HOME / "similarity-runs")
    ap.add_argument("--only", nargs="+", choices=list(PAIRS), default=list(PAIRS))
    ap.add_argument("--jobs", type=int, default=16)
    args = ap.parse_args()
    out = args.out.expanduser().resolve()
    SCRATCH.mkdir(parents=True, exist_ok=True)
    notes = compile_defs(args.only)
    with Pool(args.jobs) as pool:
        for pair in args.only:
            fid = pool.apply(fidelity, (out, pair))
            print(pair, "fidelity: proximity err", fid["proximity_max_abs_error"],
                  "timer err", fid["timer_max_abs_error_s"], flush=True)
            evidence = pool.apply(seed_evidence, (pair, notes[pair]))
            (out / pair / "seed_evidence.json").write_text(json.dumps(evidence, indent=1))
            shutil.rmtree(out / pair / "audio", ignore_errors=True)  # no stale seeds or scenarios
            for source in sources(pair, evidence):
                (out / pair / "audio" / source).mkdir(parents=True)
            write_manifest(out, pair, notes[pair], evidence)
            jobs = [(out, pair, source, name, seed, notes[pair])
                    for source, seeds in sources(pair, evidence).items() for name in SCENARIOS
                    if name == "levels" or not source.startswith("reversed") for seed in seeds]
            jobs.sort(key=lambda j: j[3] != "levels")  # long ones first
            list(pool.imap_unordered(render_job, jobs))
            verify(out, pair)
    shutil.rmtree(SCRATCH / "__pycache__", ignore_errors=True)


if __name__ == "__main__":
    main()
