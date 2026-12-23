#!/usr/bin/env python3
"""Write a small artificial dataset for the multi-voice trainer.

No recording is involved: the controls are made up and the "recorded" audio is
the sound's own built-in synthesizer without a neural network (oracle mode),
shifted by the limiter delays of the config. It is for checking that the tools
work, not for judging sound quality.

Writes three train takes, one val take and one test take (13-channel 48 kHz
float AIFF + JSON sidecar) and ``splits.json``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from polyddsp.data_v7 import N_CHANNELS, SR, rising_edges  # noqa: E402
from polyddsp.model.multivoice import (  # noqa: E402
    CONTROL_DELAY, FRAME_HOP, SENSOR_DELAY, SentireMultiVoiceDDSP)
from polyddsp.model.sounds import SOUNDS, make_sound  # noqa: E402
from polyddsp.train_multivoice import load_config, render_take  # noqa: E402

SPLITS = {"train": [1, 2, 3], "val": [4], "test": [7]}
ROOTS_HZ = (130.81, 146.83, 174.61, 196.0)
CHANNELS = ("0,1 master L/R | 2,3 continuous+touch L/R | 4,5 continuous L/R | "
            "6,7 touch L/R | 8 sensor 0..1 | 9 touch gate 0/1 | 10 root Hz | "
            "11 mapped proximity | 12 timer s")


def make_controls(n, rng):
    """Smooth sensor curve, a few touches, one new root per touch."""
    t = np.arange(n) / SR
    sensor = np.clip(0.55 + 0.35 * np.sin(2 * np.pi * t / rng.uniform(4, 9)
                                          + rng.uniform(0, 6.3)), 0, 1)
    gate = np.zeros(n)
    root = np.full(n, rng.choice(ROOTS_HZ))
    at = rng.uniform(1.0, 1.5)
    while at * SR < n - SR:
        a, width = int(at * SR), rng.uniform(0.2, 1.0)
        gate[a:a + int(width * SR)] = 1.0
        root[a + CONTROL_DELAY:] = rng.choice(ROOTS_HZ)
        at += width + rng.uniform(0.8, 2.0)
    return {k: v.astype(np.float32)
            for k, v in (("root_hz", root), ("sensor", sensor), ("gate", gate))}


def make_take(model, delays, seconds, rng):
    """(n, 13) float32 audio-and-controls array."""
    n = int(seconds * SR) // FRAME_HOP * FRAME_HOP
    controls = make_controls(n, rng)
    stems = render_take(model, controls, "cpu", oracle=True)
    out = np.zeros((n, N_CHANNELS), np.float32)
    for channel, stem in ((4, "continuous"), (6, "touch")):
        delay = int(delays[stem])                     # as the patch's limiter would
        late = np.concatenate([np.zeros(delay, np.float32), stems[stem].numpy()])[:n]
        out[:, channel:channel + 2] = late[:, None]
    out[:, 2:4] = out[:, 4:6] + out[:, 6:8]
    out[:, 0:2] = out[:, 2:4]
    out[:, 8], out[:, 9], out[:, 10] = controls["sensor"], controls["gate"], controls["root_hz"]
    delayed = np.concatenate([np.zeros(SENSOR_DELAY, np.float32), controls["sensor"]])[:n]
    with torch.no_grad():
        out[:, 11] = model.envelope(torch.from_numpy(delayed)).numpy()
    gate = np.concatenate([np.zeros(CONTROL_DELAY), controls["gate"]])[:n]
    for edge in rising_edges(gate):
        end = edge + int(np.argmax(np.append(gate[edge:], 0.0) < 0.5))
        out[edge:end, 12] = np.arange(end - edge) / SR
    return out


def make_example(out_dir, sound="forestPad", seconds=10.0, seed=0):
    out_dir = Path(out_dir)
    if (out_dir / "splits.json").exists():
        raise FileExistsError(f"{out_dir} already holds a dataset")
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_config(ROOT / "configs" / "multivoice" / f"{sound}.yaml")
    delays = cfg.get("delays", {"continuous": 960, "touch": 0})
    torch.manual_seed(seed)
    model = SentireMultiVoiceDDSP(envelope_name=sound, use_noise=False).eval()
    stem = make_sound(sound).patch_stem
    rng = np.random.default_rng(seed)
    splits = {}
    for split, numbers in SPLITS.items():
        splits[split] = [f"curve_{i:03d}" for i in numbers]
        for curve in splits[split]:
            path = out_dir / f"{stem}_{curve}.aiff"
            sf.write(str(path), make_take(model, delays, seconds, rng), SR,
                     subtype="FLOAT", format="AIFF")
            path.with_suffix(".json").write_text(json.dumps({
                "sound": stem, "split": split, "sampleRate_Hz": SR,
                "n_channels": N_CHANNELS, "channels": CHANNELS,
                "synthetic": True}, indent=2))
    (out_dir / "splits.json").write_text(json.dumps(splits, indent=2))
    return out_dir


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("out_dir")
    p.add_argument("--sound", default="forestPad", choices=sorted(SOUNDS))
    p.add_argument("--seconds", type=float, default=10.0,
                   help="length of each take (training needs at least 6)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    make_example(args.out_dir, args.sound, args.seconds, args.seed)
    print(f"wrote {args.out_dir}")


if __name__ == "__main__":
    main()
