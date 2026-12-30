#!/usr/bin/env python3
"""Render originals (scsynth NRT) and DDSP clones for contact, voice0 and voice1 (--pairs).

docs/similarity/SPEC.md sections 2, 3 and 7. Ends with the fidelity check and self-check:
    python3 scripts/similarity/contact/render.py --out ~/similarity-runs
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import functools
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import soundfile as sf
import torch

HERE = Path(__file__).resolve().parent
SR, TICK, BLOCK = 48000, 2400, 480   # TICK: one 20 Hz packet
LIMITER = 480                        # Limiter.ar(.., 0.005) delay, contact original only
PREROLL = 480                        # score.scd: synths start 10 ms before tick 0; trimmed
HOME = Path.home()
SRC = HOME / "worktrees/uwb-synth-dance-sentire/live-plot"
RUNS = HOME / "contact-d-v3-runs"
DATA = HOME / "Documents/uwb_synth/tubcloud-81ngiqf5/UWB_D_20261220T182624Z"
TAKE = "contactD_curve_019"          # development (validation) take, never 025-030
SEEDS = [101, 102, 103, 104]
VOICE = ("reed", "pad", "pulse", "glass", "active", "x", "y", "speed")

PAIRS = {
    "contact": dict(
        original=SRC / "dance_contact.scd", dependencies=[SRC / "sounds/eclipse.scd"],
        tuning=440.0, names=("distance_m",), control={"name": "distance_m", "unit": "m (-1: invalid)"},
        latency=LIMITER, clones={
            "new": (RUNS / "export-3ch-notes/shared.ts", "899825d5", "3ch with note-level loss"),
            "old": (RUNS / "export-voices/shared.ts", "ca7c66bf", "older 3ch, known wrong bass notes")}),
}
for _v, _root, _sha in ((0, 130.81, "5843ff17"), (1, 261.63, "764083ce")):
    PAIRS[f"voice{_v}"] = dict(
        original=SRC / "dance_voices.scd", dependencies=[SRC / "positions.py", SRC / "room.json"], tuning=_root, names=VOICE,
        control={"name": ",".join(VOICE), "unit": "weights, active, x, y in 0..1; speed m/s"},
        latency=0, clones={"current": (RUNS / f"export-voices/voice{_v}.ts", _sha, f"voice {_v} model")})


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------- scenarios

def ticks(seconds):
    return int(round(seconds * 20))


def steps(parts):
    """[(seconds, value)] -> one value per tick."""
    return np.array([v for s, v in parts for _ in range(ticks(s))], np.float64)


def path(points):
    """[(time_s, value...)] -> linear interpolation at the ticks, end excluded."""
    p = np.array(points, np.float64)
    t = np.arange(ticks(p[-1, 0])) / 20
    return np.stack([np.interp(t, p[:, 0], p[:, i]) for i in range(1, p.shape[1])], 1)


def contact_levels(values):
    x = steps([part for v in values for part in ((3, 6.4), (15, v))])
    holds = [dict(value=float(v), label=f"{v:g} m", start_s=18 * i + 12.0, end_s=18 * i + 18.0)
             for i, v in enumerate(values)]
    return x, holds


def contact_scenarios():
    values = [round(float(v), 2) for v in np.linspace(6.4, 1.2, 21)]
    values += [0.1, 0.3, 0.68, 0.72, 1.15, 1.25, 1.45, 1.55, 1.6, 1.7, 1.75, 3.0]
    x, holds = contact_levels(values)
    sweep = [(0, 6.4), (2, 6.4)]
    for period in (20, 8, 4):
        t = sweep[-1][0]
        sweep += [(t + period / 2, 0.8), (t + period, 6.4), (t + period + 2, 6.4)]
    far = 2.0
    touch = [(2, far)]
    for hold in (0.5, 1, 3):
        touch += [(hold, 0.5), (12, far)]
    touch += [(0.1, 0.5), (5, far)]                                    # two frames: no arm
    touch += [(1, 0.5), (0.05, far), (1, 0.5), (12, far)]              # one gong only
    touch += [(1, 0.5), (1, -1.0), (5, far)]                           # dropout disarms
    gesture = path([(0, 6.0), (6, 3.5), (10, 3.8), (16, 1.6), (20, 1.0), (22, 0.5), (26, 0.45),
                    (29, 1.8), (34, 4.0), (40, 2.0), (45, 0.8), (49, 0.9), (54, 3.0), (60, 5.5)])[:, 0]
    return {
        "levels": dict(x=x, holds=holds, gongs=3, reversed=contact_levels(values[::-1])[0]),
        "sweep": dict(x=path(sweep)[:, 0], gongs=0),
        "touch": dict(x=steps(touch), gongs=4),
        "gesture": dict(x=gesture, gongs=1),
    }


@functools.cache
def tracker():
    """Production Room and TagTrack of the installation, without writing into that worktree."""
    keep, sys.dont_write_bytecode = sys.dont_write_bytecode, True
    sys.path.insert(0, str(SRC))
    try:
        from positions import Room, TagTrack
    finally:
        sys.dont_write_bytecode = keep
    return Room(json.loads((SRC / "room.json").read_text())), TagTrack


def drive(points):
    """One scripted (x, y) in 0..1 or None per tick -> voice rows as the room would send them."""
    room, TagTrack = tracker()
    track = TagTrack()
    rows = np.zeros((len(points), 8))
    # The tracker needs one provisional fix, so the fix leads by one tick where the tag appears.
    for i in range(-1, len(points)):
        p = points[i] if i >= 0 else None
        if p is None and i + 1 < len(points) and points[i + 1] is not None:
            # Absent tick before an onset: reset the track so this row stays zero,
            # then prime the next onset with one provisional fix.
            if i >= 0:
                track.update(dict(reason="invalid_range", candidate_m=None), (i,), i * 0.05, room)
            p = points[i + 1]
        fix = (dict(reason="valid", candidate_m=(p[0] * room.width, p[1] * room.depth)) if p is not None
               else dict(reason="invalid_range", candidate_m=None))  # other reasons hold the voice
        info = track.update(fix, (i,), i * 0.05, room)
        q = info["position_m"]
        if i >= 0 and q is not None:
            rows[i] = (*room.weights(*q), 1.0, q[0] / room.width, q[1] / room.depth, info["speed_m_s"])
    return rows


def voice_levels(values):
    rows = drive([p for point in values for p in [None] * ticks(1) + [point] * ticks(7)])
    holds = []
    for i, (x, y) in enumerate(values):
        zones = "+".join(n for n, w in zip(VOICE, rows[160 * i + 80, :4]) if w > 0)
        holds.append(dict(value=x, label=f"{zones} x={x:g} y={y:g}", start_s=8 * i + 4.0, end_s=8 * i + 8.0))
    return rows, holds


def stops(*parts):
    """(seconds, point or None) -> one point per tick."""
    return [p for seconds, p in parts for _ in range(ticks(seconds))]


def voice_scenarios():
    steps_x = (.0625, .1875, .3125, .40, .60, .6875, .8125, .9375)
    values = ([(x, y) for y in (.25, .75) for x in steps_x] + [(x, .5) for x in steps_x]
              + [(x, y) for y in (.25, .75) for x in (.47, .53)] + [(x, y) for y in (.47, .53) for x in (.47, .53)])
    x, holds = voice_levels(values)

    def line(*points):
        return [tuple(p) for p in path(points)]

    sweep = line((0, .47, .25), (2, .47, .25), (12, .95, .25), (22, .47, .25), (32, .05, .25), (36, .1875, .25),
                 (46, .1875, .95), (56, .1875, .05), (59, .3125, .2))
    # 20 s on a circle of 0.9 m radius, speed 0 -> 2 -> 0 m/s
    t = np.arange(ticks(20)) / 20
    angle = np.cumsum(np.interp(t, [0, 10, 20], [0, 2, 0])) / 20 / 0.9
    circle = [(.2 + .9 / 8 * math.cos(a), .2 + .9 / 6 * math.sin(a)) for a in angle]
    end = circle[-1]
    sweep += circle + line((0, *end), (2, *end), (7, .7, .25), (12, .7, .75), (17, .3, .75), (22, .3, .25),
                           (24, .3, .25))
    touch = stops((1, None), *[part for s in (0.5, 1, 3) for part in ((s, (.1875, .25)), (3, None))])
    gesture = (stops((2, None))
               + line((0, .1, .2), (6, .35, .35), (12, .6, .3), (18, .8, .15), (24, .9, .7), (30, .55, .85),
                      (36, .3, .7), (41, .2, .9))
               + stops((3, None))
               + line((0, .47, .47), (6, .7, .3), (11, .15, .6), (14, .1, .5)))
    return {
        "levels": dict(x=x, holds=holds, reversed=voice_levels(values[::-1])[0]),
        "sweep": dict(x=drive(sweep)),
        "touch": dict(x=drive(touch)),
        "gesture": dict(x=drive(gesture)),
    }


# ---------------------------------------------------------------- original

def sc_rows(kind, x):
    """Tick lines for score.scd: an absent voice has 5 values, so no motion message is sent."""
    rows = [np.asarray(row).tolist() for row in x]
    return rows if kind == "contact" else [row if row[4] > 0 else row[:5] for row in rows]


def sc_originals(jobs, work, block=32):  # 32: the block of the training recorder (SPEC.md Changes)
    """jobs: {name: (kind, ticks)} -> {name: (mono audio of len(ticks)*TICK, gong samples)}."""
    env = {k: v for k, v in os.environ.items() if k not in ("DISPLAY", "WAYLAND_DISPLAY")}
    env.update(QT_QPA_PLATFORM="offscreen", SIM_SRC=str(SRC), SIM_DIR=str(work))
    lines = []
    for name, (kind, x) in jobs.items():
        latency = PAIRS[kind]["latency"]
        lines.append(f"{name} {kind} {(len(x) * TICK + PREROLL + latency) / SR!r}")
        (work / f"{name}.ticks").write_text("".join(json.dumps(row) + "\n" for row in sc_rows(kind, x)))
    (work / "jobs.txt").write_text("\n".join(lines) + "\n")
    run = subprocess.run(["sclang", "-D", str(HERE / "score.scd")], env=env, capture_output=True,
                         text=True, timeout=600, stdin=subprocess.DEVNULL)
    if "SCORES_WRITTEN" not in run.stdout or "ERROR" in run.stdout:
        raise RuntimeError("sclang failed:\n" + run.stdout[-4000:])

    def one(name):
        kind, x = jobs[name]
        wav = work / f"{name}.wav"
        r = subprocess.run(["scsynth", "-w", "128", "-m", "65536", "-z", str(block), "-o", "2", "-i", "0",
                            "-N", str(work / f"{name}.osc"), "_", str(wav), str(SR), "WAV", "float"],
                           env=env, capture_output=True, text=True, timeout=600)
        if r.returncode or any(w in r.stdout.lower() for w in ("failure", "exception", "*** error")):
            raise RuntimeError(f"scsynth failed on {name}:\n{r.stdout[-2000:]}")
        audio = sf.read(wav, dtype="float32", always_2d=True)[0]
        wav.unlink()
        start = PREROLL + PAIRS[kind]["latency"]
        mono = audio[start:start + len(x) * TICK].mean(1)
        assert len(mono) == len(x) * TICK, f"{name}: short render"
        gongs = []
        if kind == "contact":
            fired = (work / f"{name}.states").read_text().split()
            gongs = [i * TICK for i, f in enumerate(fired) if f == "1"]
        return name, (mono, gongs)

    return dict(map(one, jobs))


# ---------------------------------------------------------------- clones

def clone_input(kind, x, gongs):
    """Sample-rate controls [1, C, N] as in training."""
    n = len(x) * TICK
    if kind == "contact":
        valid = (x >= 0).astype(np.float32)
        proximity = np.where(x >= 0, 1 - np.minimum(x, 10) / 10, 0).astype(np.float32)
        c = np.stack([np.repeat(proximity, TICK), np.repeat(valid, TICK), np.zeros(n, np.float32)])
        for s in gongs:
            start = -(-s // BLOCK) * BLOCK
            c[2, start:start + BLOCK] = 1
    else:
        c = x.astype(np.float32).copy()
        c[:, 7] = np.clip(c[:, 7], 0, 2.5) / 2.5
        c = np.repeat(c, TICK, axis=0).T.copy()
    return torch.from_numpy(c)[None]


def run_clone(model_path, seed, x):
    """Fresh load = reset state. Returns mono float32 (stereo clones are downmixed)."""
    torch.set_num_threads(1)
    model = torch.jit.load(str(model_path), map_location="cpu")
    if seed is not None and hasattr(model, "seed"):
        model.seed = seed
    with torch.inference_mode():
        return model(x)[0].mean(0).numpy().astype(np.float32)


def clone_job(job):
    out, model_path, seed, kind, x, gongs = job
    write(out, run_clone(model_path, seed, clone_input(kind, x, gongs)))


def write(path_, audio):
    path_.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path_, np.asarray(audio, np.float32), SR, subtype="FLOAT")


# ---------------------------------------------------------------- manifest

def transitions(names, x):
    rows = np.asarray(x).reshape(len(x), -1).round(6)  # the smoother's last bits are no transition
    change = [0] + [i for i in range(1, len(rows)) if (rows[i] != rows[i - 1]).any()]
    return [dict(sample=i * TICK, **{n: round(float(v), 6) for n, v in zip(names, rows[i])}) for i in change]


def reserve_pair_dirs(out, pairs):
    """Atomically reserve pair directories; fails if any already exists."""
    out.mkdir(parents=True, exist_ok=True)
    reserved = []
    try:
        for pair in pairs:
            (out / pair).mkdir()  # no exist_ok: atomic fail if present
            reserved.append(pair)
    except FileExistsError:
        failed = pair
        for p in reserved:
            (out / p).rmdir()
        raise SystemExit(f"refusing to write into existing pair directories: {out / failed}")


def render(out, work, pool, pairs):
    scen = {pair: contact_scenarios() if pair == "contact" else voice_scenarios() for pair in pairs}
    repeat = "contact" if "contact" in pairs else pairs[0]
    jobs = {}
    for pair, table in scen.items():
        for name, s in table.items():
            jobs[f"{pair}.{name}"] = (pair, s["x"])
        jobs[f"{pair}.reversed"] = (pair, table["levels"]["reversed"])  # only its gongs are used
    jobs["determinism"] = (repeat, scen[repeat]["gesture"]["x"])
    originals = sc_originals(jobs, work)
    assert np.array_equal(originals["determinism"][0], originals[f"{repeat}.gesture"][0]), \
        "original is not reproducible"

    # A seed must reach the generator for a clone to count as random.
    probe = clone_input("contact", scen["contact"]["touch"]["x"][:100], []) if "contact" in pairs else None
    seeded = {}
    for pair in pairs:
        cfg = PAIRS[pair]
        for clone, (model_path, prefix, _) in cfg["clones"].items():
            assert sha(model_path).startswith(prefix), f"{model_path}: unexpected model"
            if pair == "contact":
                a, b = run_clone(model_path, 101, probe), run_clone(model_path, 102, probe)
                assert not np.array_equal(a, b), f"{clone}: the seed does not reach the noise"
                assert np.array_equal(a, run_clone(model_path, 101, probe)), f"{clone}: not reproducible"
                seeded[pair, clone] = SEEDS
            else:
                model = torch.jit.load(str(model_path), map_location="cpu")
                graph = str(model.step.inlined_graph)
                assert not hasattr(model, "seed") and "aten::rand" not in graph, f"{pair}: has a generator"
                seeded[pair, clone] = SEEDS[:1]

    clone_jobs = []
    for pair in pairs:
        cfg, root, table = PAIRS[pair], out / pair, scen[pair]
        manifest = dict(
            pair=pair,
            original=dict(file=str(cfg["original"]), sha256=sha(cfg["original"]),
                          dependencies=[dict(file=str(d), sha256=sha(d)) for d in cfg["dependencies"]]),
            deterministic=True,
            seed_mechanism="Original: the source has no random UGen, one run (seed 1 in the file name); two "
                           "renders of one score are sample-identical. The 10 ms synth pre-roll of the training "
                           "recorder is rendered and trimmed (not a latency). " + (
                               "Clones: LiveContact.seed is set after loading; it keys the hash noise of "
                               "every frame (101 and 102 differ)." if pair == "contact" else
                               "Clone: no noise input, no seed and no aten::rand in the graph, one run."),
            tuning_hz=cfg["tuning"], control=cfg["control"],
            clones={n: dict(file=str(p), sha256=sha(p), label=label)
                    for n, (p, _, label) in cfg["clones"].items()},
            latency_removed={"original_A": cfg["latency"],
                             **{f"{kind}_{n}": 0 for n in cfg["clones"] for kind in ("clone", "reversed")}},
            scenarios={}, sources={"original_A": [1]})
        for name, s in table.items():
            x = s["x"]
            audio, gongs = originals[f"{pair}.{name}"]
            assert len(gongs) == s.get("gongs", 0), f"{pair} {name}: {len(gongs)} gongs"
            if pair == "contact":
                events = [dict(sample=g, kind="gong") for g in gongs]
            elif name == "touch":
                on = x[:, 4] > 0
                events = [dict(sample=int(i) * TICK, kind="touch") for i in np.flatnonzero(on[1:] & ~on[:-1]) + 1]
            else:
                events = []
            manifest["scenarios"][name] = dict(duration_s=len(x) / 20, transitions=transitions(cfg["names"], x),
                                               events=events, holds=s.get("holds", []))
            held = np.repeat(np.asarray(x).reshape(len(x), -1), 5, axis=0)  # 100 Hz
            (root / "controls").mkdir(parents=True, exist_ok=True)
            np.savez(root / "controls" / f"{name}.npz", t=np.arange(len(held)) / 100,
                     **{n: held[:, i] for i, n in enumerate(cfg["names"])})
            write(root / "audio/original_A" / f"{name}_s1.wav", audio)
        for clone, (model_path, _, _) in cfg["clones"].items():
            seeds = seeded[pair, clone]
            for source, name, x, gongs in (
                    [("clone", n, s["x"], originals[f"{pair}.{n}"][1]) for n, s in table.items()]
                    + [("reversed", "levels", table["levels"]["reversed"], originals[f"{pair}.reversed"][1])]):
                manifest["sources"][f"{source}_{clone}"] = seeds
                clone_jobs += [(root / "audio" / f"{source}_{clone}" / f"{name}_s{seed}.wav",
                                model_path, seed if pair == "contact" else None, pair, x, gongs)
                               for seed in seeds]
        (root / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    list(pool.map(clone_job, sorted(clone_jobs, key=lambda j: -len(j[4]))))


# ---------------------------------------------------------------- fidelity

def compare(render_, target):
    """render minus recording: level, delay (waveform and 1 ms envelope), dB per octave band."""
    assert len(render_) == len(target)

    def db(p):
        return 10 * np.log10(p + 1e-20)

    def lag(a, b, limit):
        n = 1 << int(np.ceil(np.log2(2 * len(a))))
        c = np.fft.irfft(np.fft.rfft(a, n) * np.conj(np.fft.rfft(b, n)), n)
        lags = np.arange(-limit, limit + 1)
        k = lags[np.argmax(c[lags])]
        return int(k), float(c[k] / np.sqrt(np.sum(a * a) * np.sum(b * b) + 1e-20))

    def envelope(a):
        e = np.sqrt((a[:len(a) // 48 * 48].reshape(-1, 48) ** 2).mean(1))
        return e - e.mean()

    a, b = render_.astype(np.float64), target.astype(np.float64)
    wave_lag, wave_corr = lag(a, b, 4800)
    env_lag, env_corr = lag(envelope(a), envelope(b), 500)
    spec = []
    for y in (a, b):
        frames = np.lib.stride_tricks.sliding_window_view(y, 4096)[::2400] * np.hanning(4096)
        spec.append(np.abs(np.fft.rfft(frames, axis=1)) ** 2)
    f = np.fft.rfftfreq(4096, 1 / SR)
    pa, pb = (np.stack([s[:, (f >= c / 2 ** .5) & (f < c * 2 ** .5)].sum(1)
                        for c in 31.25 * 2.0 ** np.arange(10)], 1) for s in spec)
    floor = pb.mean(0).max() * 1e-6  # 60 dB below the loudest band
    bands = {}
    for i, c in enumerate(31.25 * 2.0 ** np.arange(10)):
        bands[f"{c:g} Hz"] = dict(
            mean_level_diff_db=float(db(pa[:, i].mean() + floor) - db(pb[:, i].mean() + floor)),
            frame_abs_diff_db=float(np.abs(db(pa[:, i] + floor) - db(pb[:, i] + floor)).mean()))
    return dict(level_diff_db=float(db(np.mean(a * a)) - db(np.mean(b * b))),
                recording_rms_dbfs=float(db(np.mean(b * b))),
                waveform_lag_samples=wave_lag, waveform_correlation=wave_corr,
                envelope_lag_ms=env_lag, envelope_correlation=env_corr,
                residual_db=float(db(np.mean((a - b) ** 2)) - db(np.mean(b * b))), bands=bands)


def fidelity(out, work, pairs):
    """Drive original and clones with one development take, through the code used above."""
    # Exact paths only: the folders also hold sealed takes and are never listed.
    raw = [json.loads(line) for line in (DATA / "raw" / TAKE / "ticks.jsonl").read_text().splitlines()]
    assert [t["sequence"] for t in raw] == list(range(400))
    n = len(raw) * TICK
    distance = np.array([t["distance_m"] for t in raw], np.float64)
    voices = {f"voice{v}": [t["voices"][v] for t in raw] for v in (0, 1)}
    take = {k: (k, distance if k == "contact" else voices[k]) for k in pairs}
    originals = sc_originals(take, work)
    other = sc_originals(take, work, block=64)  # not used: records the block-size effect
    for pair in pairs:
        cfg = PAIRS[pair]
        if pair == "contact":
            target = sf.read(DATA / "ddsp" / TAKE / "audio.wav", dtype="float32")[0]
            x, gongs = distance, originals[pair][1]
            with np.load(DATA / "ddsp" / TAKE / "events.npz", allow_pickle=False) as z:
                assert gongs == z["gong_samples"].tolist(), "tracker gongs differ from the recording"
        else:
            v = int(pair[-1])
            stems = sf.read(DATA / "raw" / TAKE / "stems.wav", start=960, frames=n, dtype="float32")[0]
            target = stems[:, 2 * v:2 * v + 2].mean(1)
            x = np.array([(row + [0, 0, 0])[:8] for row in voices[pair]], np.float64)
            x[:, :7] = np.minimum(x[:, :7], 1)
            gongs = []
        report = dict(take=TAKE, note="render minus recording. The rendered originals use control block 32 "
                      "('original'), the block of the recording; 'original_block64' is for comparison only.",
                      original=compare(originals[pair][0], target),
                      original_block64=compare(other[pair][0], target),
                      clones={name: compare(run_clone(model, 101 if pair == "contact" else None,
                                                      clone_input(pair, x, gongs)), target)
                              for name, (model, _, _) in cfg["clones"].items()})
        (out / pair / "fidelity.json").write_text(json.dumps(report, indent=1) + "\n")


# ---------------------------------------------------------------- self-check

def check(out, pairs):
    for pair in pairs:
        root = out / pair
        m = json.loads((root / "manifest.json").read_text())
        for entry in [m["original"], *m["original"]["dependencies"], *m["clones"].values()]:
            assert sha(entry["file"]) == entry["sha256"], entry["file"]
        files = 0
        for source, seeds in m["sources"].items():
            names = ["levels"] if source.startswith("reversed") else list(m["scenarios"])
            for name in names:
                for seed in seeds:
                    f = root / "audio" / source / f"{name}_s{seed}.wav"
                    info = sf.info(f)
                    assert (info.samplerate, info.channels, info.subtype) == (SR, 1, "FLOAT"), f
                    y = sf.read(f, dtype="float32")[0]
                    assert len(y) == round(m["scenarios"][name]["duration_s"] * SR), f"{f}: length"
                    assert np.isfinite(y).all() and np.abs(y).max() > 1e-6, f"{f}: silent or not finite"
                    files += 1
        holds = m["scenarios"]["levels"]["holds"]
        with np.load(root / "controls/levels.npz") as z:
            if pair != "contact":
                rows = np.stack([z[n] for n in VOICE], 1)
                assert not rows[rows[:, 4] == 0].any(), f"{pair}: an absent voice has controls"
            for h in holds:
                a, b = int(h["start_s"] * 100), int(h["end_s"] * 100)
                if pair == "contact":
                    assert np.all(z["distance_m"][a - 900:b] == h["value"]), h
                else:
                    zones, x, y = h["label"].split()
                    x, y = float(x[2:]), float(y[2:])
                    room = tracker()[0]
                    want = (*room.weights(x * room.width, y * room.depth), 1, x, y, 0)
                    assert x == h["value"] and np.allclose(rows[a:b], want, rtol=0, atol=1e-9), h
                    assert zones == "+".join(n for n, w in zip(VOICE, want[:4]) if w > 0), h
                    assert np.all(rows[a - 300:b, 4] == 1) and np.all(rows[a - 400:a - 300, 4] == 0), h
        assert len(holds) == (33 if pair == "contact" else 32)
        gongs = {n: len([e for e in s["events"] if e["kind"] == "gong"]) for n, s in m["scenarios"].items()}
        if pair == "contact":
            assert gongs == dict(levels=3, sweep=0, touch=4, gesture=1), gongs
        print(f"{pair}: check passed, {files} files, {len(holds)} holds, gongs {sum(gongs.values())}")


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--check-only", action="store_true")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--pairs", nargs="+", choices=list(PAIRS), default=list(PAIRS))
    args = p.parse_args()
    out = args.out.expanduser().resolve()
    assert not out.is_relative_to(HERE.parents[2]), "--out must be outside the repository"
    if not args.check_only:
        reserve_pair_dirs(out, args.pairs)
        spawn = multiprocessing.get_context("spawn")
        with tempfile.TemporaryDirectory() as work, ProcessPoolExecutor(args.workers, mp_context=spawn) as pool:
            render(out, Path(work), pool, args.pairs)
            fidelity(out, Path(work), args.pairs)
    check(out, args.pairs)


if __name__ == "__main__":
    main()
