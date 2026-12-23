"""Loader for the 13-channel v7 Sentire AIFF takes.

Channel layout (from the per-take JSON sidecar ``channels`` field):
0,1 master L/R | 2,3 sound-environment L/R pre-effects | 4,5 continuous L/R |
6,7 touch L/R | 8 raw sensor 0..1 | 9 touch gate 0/1 | 10 root Hz |
11 mapped proximity | 12 timer s.

The held-out recording 830737 and any /test/ path are refused in every
component. ``splits.json`` in the data folder decides which take belongs to
which split; it is read before any sidecar, and the files of test takes are
never opened by :func:`list_takes`. Only the train split is used for training.
The first 0.5 s of each take is skipped.

``splits.json``::

    {"train": ["curve_001", "curve_002"], "val": ["curve_004"],
     "test": ["curve_007"]}

An entry ``curve_NNN``, ``NNN`` or a number matches every take whose name is or
ends in ``curve_NNN``; any other entry matches only the take with exactly that
file name (without extension). ``train`` and ``val`` are required, ``test`` is
optional, other keys are refused. Every train and val entry must match a take.
Takes listed nowhere are ignored.

Targets: SC's ``Limiter.ar(sig, level, dur)`` delays its input by exactly
``2 * dur * sr`` samples (scsynth FilterUGens.cpp; confirmed by NRT renders).
The delay per sound and stem (continuous / touch) comes from the config:
forestPad 960 / 0, whisperingCanopy 1920 / 0, harmonicSwarm 1920 / 1920,
mossAndMist 0 / 0. The loader moves each target that much earlier and rebuilds
the mix as shifted continuous + shifted touch. The unshifted pre-FX mix (ch2/3)
is kept as ``mix_recorded``. (forestPad's post-limiter gain
``proximity.lag(0.2)`` moves with the continuous stem; it is slow.)

``phases.json`` (optional, whisperingCanopy only) lists for every train and val
take the phases of the patch's free-running oscillators at the first sample of
the file; see README_MULTIVOICE.md. With it, crops and whole takes are rendered in
step with the recording. It is data, never fitted here.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import torch

from polyddsp.model.multivoice import (
    CONTROL_DELAY, FRAME_HOP, GATE_HIST, N_TOUCH_SLOTS, SENSOR_DELAY,
    initial_state, one_pole_lag)
from polyddsp.model.sounds import make_sound
from polyddsp.model.sounds.base import SC_BLOCK

HELDOUT_TEST_ID = "830737"
SPLITS = ("train", "val", "test")
SR = 48_000
SKIP_S = 0.5
CONTINUOUS_DELAY = 960          # forestPad: Limiter(0.9) on the continuous layer
MAX_STEM_RESIDUAL_DB = -60.0    # ch2/3 must equal ch4/5 + ch6/7

# channel indices (0-based)
CH_MASTER_L, CH_MASTER_R = 0, 1
CH_PRE_L, CH_PRE_R = 2, 3            # sound-environment pre-effects mix
CH_CONT_L, CH_CONT_R = 4, 5
CH_TOUCH_L, CH_TOUCH_R = 6, 7
CH_SENSOR = 8
CH_GATE = 9
CH_ROOT = 10
CH_PROX = 11
CH_TIMER = 12
N_CHANNELS = 13


def assert_no_heldout(path) -> None:
    p = str(path)
    if HELDOUT_TEST_ID in Path(p).parts or any(
            HELDOUT_TEST_ID in part for part in Path(p).parts):
        raise ValueError(f"held-out test id {HELDOUT_TEST_ID} refused: {p}")
    if any(part.lower() == "test" for part in Path(p).parts):
        raise ValueError(f"/test/ path refused: {p}")


def read_splits(data_root) -> dict:
    """``splits.json`` as {"train": set, "val": set, "test": set} of take keys
    (``curve_NNN`` or a whole file name without extension)."""
    path = Path(data_root) / "splits.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"no splits.json in {data_root}: it must list the train, val and test "
            "takes, because no take is opened before its split is known "
            "(format: README_MULTIVOICE.md)")
    raw = json.loads(path.read_text())
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected an object with the lists train, val, test")
    unknown = sorted(set(raw) - set(SPLITS))
    if unknown:
        raise ValueError(f"{path}: unknown keys {unknown}; only train, val and test")
    missing = [k for k in ("train", "val") if k not in raw]
    if missing:
        raise ValueError(f"{path}: missing keys {missing}; train and val are required")
    if not all(isinstance(v, list) for v in raw.values()):
        raise ValueError(f"{path}: train, val and test must be lists")
    out = {k: {_take_key(e) for e in raw.get(k, [])} for k in SPLITS}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        # a file name such as x_curve_001 is also covered by curve_001
        both = {k for x, y in ((a, b), (b, a)) for k in out[x]
                if _take_keys(k) & out[y]}
        if both:
            raise ValueError(f"{path}: {sorted(both)} in both {a} and {b}")
    return out


def _take_key(entry) -> str:
    """A bare curve number becomes ``curve_NNN``; a file name stays as it is."""
    text = str(entry)
    number = re.fullmatch(r"(?:curve_)?(\d+)", text)
    return f"curve_{int(number.group(1)):03d}" if number else text


def _take_keys(stem: str) -> set:
    """The entry keys that select the take called ``stem``."""
    keys = {stem}
    number = re.search(r"(?:^|_)curve_(\d+)$", stem)
    if number:
        keys.add(f"curve_{int(number.group(1)):03d}")
    return keys


def split_of(stem: str, splits: dict):
    """The split of the take called ``stem``, or None if it is not listed."""
    keys = _take_keys(stem)
    found = [name for name in SPLITS if splits[name] & keys]
    if len(found) > 1:
        raise ValueError(f"take {stem} is in several splits: {found}")
    return found[0] if found else None


def list_takes(data_root, split="train"):
    """Return [(aiff_path, json_path, meta)] for a split ("train" or "val")."""
    if split not in ("train", "val"):
        raise ValueError(f"split must be 'train' or 'val', not {split!r}")
    root = Path(data_root)
    assert_no_heldout(root)
    splits = read_splits(root)
    files = [p for p in sorted(root.glob("*.json")) if p.name != "splits.json"]
    present = set().union(*[_take_keys(p.stem) for p in files])     # names only
    for name in ("train", "val"):
        absent = sorted(splits[name] - present)
        if absent:
            raise FileNotFoundError(
                f"{root / 'splits.json'}: {name} entries {absent} match no take "
                "(no .json file of that name)")
    takes = []
    for jf in files:
        assert_no_heldout(jf)
        if split_of(jf.stem, splits) != split:      # decided without opening it
            continue
        meta = json.loads(jf.read_text())
        if meta.get("split", split) != split:
            raise ValueError(f"{jf}: sidecar says split {meta['split']!r}, "
                             f"splits.json says {split!r}")
        aiff = jf.with_suffix(".aiff")
        if not aiff.is_file():
            raise FileNotFoundError(f"missing AIFF for {jf}")
        takes.append((aiff, jf, meta))
    return takes


def read_phases(data_root, sound):
    """``{take name: entry}`` from ``phases.json``, or None if there is no file."""
    path = Path(data_root) / "phases.json"
    if not path.is_file():
        return None
    raw = json.loads(path.read_text())
    patch = make_sound(sound).patch_stem
    if raw.get("sound") != patch:
        raise ValueError(f"{path} is for {raw.get('sound')}, not {patch}")
    return raw["takes"]


def attach_oscillators(take, model):
    """Add the oscillator state before every frame (``take["osc"]``) to a take
    loaded with ``phases``. ``model``: any CPU model of the sound; its weights do
    not matter."""
    lfos, partials = take["start_phases"]
    x = [torch.from_numpy(take[k])[None] for k in ("root_hz", "sensor", "gate")]
    take["osc"] = model.oscillator_tracks(
        *x, history_state(take, 0, model.envelope), torch.tensor(lfos, dtype=torch.float64),
        torch.tensor(partials, dtype=torch.float64))


def load_take(aiff_path, json_path=None, *, skip_s=SKIP_S, sr=SR,
              sound="forestPad", delays=None, phases=None):
    """Load one take; returns a dict of float32 arrays starting at skip_s.

    ``delays``: ``{"continuous": samples, "touch": samples}`` from the config.
    Only forestPad has a default. ``phases``: this take's entry of ``phases.json``.
    """
    import soundfile as sf

    spec = make_sound(sound)
    if delays is None:
        if sound != "forestPad":
            raise ValueError(f"no delays given for {sound}; set them in the config")
        delays = {"continuous": CONTINUOUS_DELAY, "touch": 0}
    dc, dt = int(delays["continuous"]), int(delays["touch"])
    if dc < 0 or dt < 0:
        raise ValueError("delays must not be negative")
    if spec.env_kr and (int(round(skip_s * sr)) % SC_BLOCK or dt % SC_BLOCK):
        raise ValueError(f"{sound} has control-rate envelopes: skip and touch "
                         f"delay must be multiples of {SC_BLOCK} samples")
    aiff_path = Path(aiff_path)
    assert_no_heldout(aiff_path)
    if aiff_path.is_symlink() or not aiff_path.is_file():
        raise ValueError(f"not a regular file: {aiff_path}")
    json_path = Path(json_path) if json_path else aiff_path.with_suffix(".json")
    if json_path.is_file():
        meta = json.loads(json_path.read_text())
        if meta.get("split") == "test":
            raise ValueError(f"test take refused: {aiff_path}")
        if int(meta.get("sampleRate_Hz", sr)) != sr:
            raise ValueError(f"take is {meta.get('sampleRate_Hz')} Hz, expected {sr}")
        if int(meta.get("n_channels", N_CHANNELS)) != N_CHANNELS:
            raise ValueError(f"take has {meta.get('n_channels')} channels")
        if meta.get("sound", spec.patch_stem) != spec.patch_stem:
            raise ValueError(f"take of {meta['sound']} loaded as {sound}: {aiff_path}")
    audio, rate = sf.read(str(aiff_path), dtype="float32", always_2d=True)
    if rate != sr:
        raise ValueError(f"AIFF is {rate} Hz, expected {sr}")
    if audio.shape[1] != N_CHANNELS:
        raise ValueError(f"AIFF has {audio.shape[1]} channels, expected {N_CHANNELS}")
    skip = int(round(skip_s * sr))
    start_phases = None
    if phases is not None:
        start_phases = spec.start_phases(phases, audio[:skip, CH_ROOT], audio[:skip, CH_TIMER])
    audio = audio[skip:]
    resid = audio[:, [CH_PRE_L, CH_PRE_R]] - audio[:, [CH_CONT_L, CH_CONT_R]] \
        - audio[:, [CH_TOUCH_L, CH_TOUCH_R]]
    power = float(np.mean(audio[:, [CH_PRE_L, CH_PRE_R]] ** 2)) + 1e-20
    resid_db = 10 * np.log10(float(np.mean(resid ** 2)) / power + 1e-20)
    if resid_db > MAX_STEM_RESIDUAL_DB:
        raise ValueError(f"pre-FX mix != continuous + touch ({resid_db:.1f} dB): {aiff_path}")
    mono = lambda a, b: 0.5 * (audio[:, a] + audio[:, b])
    n = len(audio) - max(dc, dt)
    continuous = mono(CH_CONT_L, CH_CONT_R)[dc:dc + n]
    touch = mono(CH_TOUCH_L, CH_TOUCH_R)[dt:dt + n]
    out = {
        "mix": continuous + touch,                    # aligned training target
        "continuous": continuous,
        "touch": touch,
        "mix_recorded": mono(CH_PRE_L, CH_PRE_R)[:n],  # ch2/3 as recorded
        "sensor": audio[:n, CH_SENSOR].copy(),
        "gate": audio[:n, CH_GATE].copy(),
        "root_hz": audio[:n, CH_ROOT].copy(),
        "proximity": audio[:n, CH_PROX].copy(),
        "timer": audio[:n, CH_TIMER].copy(),
        "sr": sr,
        "path": str(aiff_path),
        "sound": sound,
    }
    if start_phases is not None:
        out["start_phases"] = start_phases
    return out


def rising_edges(gate):
    """Sample indices of rising edges; a gate already high at sample 0 counts."""
    high = np.asarray(gate) > 0.5
    return np.flatnonzero(high & ~np.concatenate([[False], high[:-1]]))


def history_state(take, start, envelope):
    """The ``FrontendState`` (batch 1, CPU) the model needs to render a crop
    beginning at sample ``start``: touches still ringing, a touch still held,
    delayed controls and where the sound's two lags are. ``start`` must be on
    the frame grid. ``envelope`` is the model's proximity mapping module.
    """
    if start % FRAME_HOP:
        raise ValueError("start must be a multiple of the frame hop")
    gate = take["gate"]
    spec = make_sound(take.get("sound", "forestPad"))
    state = initial_state(1, torch.device("cpu"))
    state.lag[0] = torch.tensor(spec.lag_init)
    if "edges" not in take:                       # cached per take
        take["edges"] = rising_edges(gate)
        n = len(gate) // FRAME_HOP * FRAME_HOP
        delayed = np.concatenate(
            [np.zeros(SENSOR_DELAY, np.float32), take["sensor"]])[:n]
        frames = torch.from_numpy(delayed.reshape(-1, FRAME_HOP).mean(axis=1))
        with torch.no_grad():
            p = envelope(frames).unsqueeze(0)
        take["lags"] = torch.stack(
            [one_pole_lag(x, torch.tensor([y0]), s)[0] for x, y0, s in zip(
                spec.lag_inputs(p), spec.lag_init, (spec.lag_s0, spec.lag_s1))], dim=1)
    delayed_edges = take["edges"] + CONTROL_DELAY    # as the touch synth sees them

    past = delayed_edges[delayed_edges < start][::-1][:N_TOUCH_SLOTS] - start
    state.edge_pos[0, : len(past)] = torch.from_numpy(past.copy())
    for key, size, target in (("gate", GATE_HIST, state.gate_hist),
                              ("sensor", SENSOR_DELAY, state.sensor_hist)):
        hist = take[key][max(0, start - size):start]
        if len(hist):
            target[0, -len(hist):] = torch.from_numpy(hist.copy())
    if start:
        state.lag[0] = take["lags"][start // FRAME_HOP - 1]
    return state
