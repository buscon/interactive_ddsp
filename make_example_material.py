#!/usr/bin/env python3
"""Write a small artificial sound with its controls, to try the pipeline without recordings."""
import argparse
import csv
from pathlib import Path

import numpy as np
import soundfile as sf

RATE, SECONDS, CONTROL_RATE = 48000, 20, 20


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path, help="new folder to create")
    args = p.parse_args(argv)
    if args.out.exists():
        raise SystemExit(f"{args.out} already exists; choose a new folder")
    args.out.mkdir(parents=True)
    rng = np.random.default_rng(0)
    times = np.arange(SECONDS * CONTROL_RATE) / CONTROL_RATE
    for take in range(1, 6):
        # two slow random movements: "distance" drives loudness, "speed" drives brightness
        knots = np.linspace(0, SECONDS, 9)
        distance, speed = (np.interp(times, knots, rng.random(len(knots))) for _ in range(2))
        t = np.arange(SECONDS * RATE) / RATE
        loud = 0.3 * (1.0 - np.interp(t, times, distance))
        bright = np.interp(t, times, speed)
        # pitch follows the same rule as the model, so that the example can be learned
        mean = (np.interp(t, times, distance) + bright) / 2
        phase = 2 * np.pi * np.cumsum(220 + 440 / (1 + np.exp(-mean))) / RATE
        audio = loud * (np.sin(phase)
                        + bright * np.sin(2 * phase)
                        + 0.2 * bright * rng.standard_normal(len(t)))
        sf.write(args.out / f"example_{take:03d}.wav", audio.astype("float32"), RATE, subtype="PCM_16")
        with open(args.out / f"example_{take:03d}.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["time", "distance", "speed"])
            writer.writerows([f"{a:.3f}", f"{b:.4f}", f"{c:.4f}"] for a, b, c in zip(times, distance, speed))
    print(f"wrote 5 takes to {args.out}")


if __name__ == "__main__":
    main()
