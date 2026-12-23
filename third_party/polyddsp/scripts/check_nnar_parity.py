#!/usr/bin/env python3
"""Check that an exported .ts file sounds like the Python model.

The files are loaded from disk and fed in blocks of many sizes; the reference is
the renderer that scores the model during training.

1. Noise off: largest absolute sample difference at most 1e-4.
2. Noise on, same random numbers on both sides: the same limit.
3. Noise on, different random numbers: the noise alone, in octave bands, has the
   same RMS level within 1 dB, averaged over 32 runs.

2 and 3 only apply if the config has noise. Otherwise the exported file must
itself be noise-free. Exit code 0 means that everything passed.

Without --ts the model is exported to a temporary folder first. --data-root adds
the controls of the val takes; test takes are never opened.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from export_nnar import require_old_torch  # noqa: E402
from polyddsp.export.nnar import export_checkpoint, load_model, nonoise_path  # noqa: E402
from polyddsp.model.multivoice import CONTROL_DELAY, FRAME_HOP, SR  # noqa: E402
from polyddsp.train_multivoice import (  # noqa: E402
    CONTROLS, load_config, load_takes, render_take)

BLOCKS = (1, 37, 64, 100, 192, 256, 500, 512, 1024, 2048, "mixed")
TAKE_BLOCKS = (64, 1024, "mixed")          # val takes are about a minute long
TOL = 1e-4
MAX_BAND_DB = 1.0
MIN_PEAK = 1e-3                            # a silent reference would prove nothing
MIN_BAND_DB = -140.0                       # quieter bands are rounding error
NOISE_RUNS = 32
BAND_EDGES = [46.875 * 2 ** k for k in range(10)]     # Hz, octaves up to 24 kHz


def make_controls(seconds, seed=0, mute=True):
    """(3, n) root, sensor, gate: moving sensor, a silent stretch of the root
    (``mute``), touches from one sample to 0.6 s, some while earlier ones still ring."""
    n = int(round(seconds * SR))
    rng = np.random.default_rng(seed)
    t = np.arange(n) / SR
    sensor = 0.5 + 0.45 * np.sin(2 * np.pi * 0.23 * t) * np.cos(2 * np.pi * 0.071 * t)
    gate, root = np.zeros(n), np.full(n, 210.0)
    pos = 1000
    while pos < n - 100:
        width = int(rng.integers(1, 30000))
        gate[pos:pos + width] = 1.0
        root[pos + CONTROL_DELAY:] = rng.choice((210.0, 249.7, 280.3, 314.7, 374.2))
        pos += width + int(rng.integers(200, 40000))
    if mute:
        root[int(0.8 * n):int(0.83 * n)] = 0.0
    return torch.from_numpy(np.stack([root, sensor, gate]).astype(np.float32))


def block_sizes(n, block, seed=0):
    """Sizes that add up to ``n``; "mixed" draws each one from 1 to 3000."""
    rng = np.random.default_rng(seed)
    while n > 0:
        size = min(n, int(rng.integers(1, 3001)) if block == "mixed" else block)
        yield size
        n -= size


@torch.no_grad()
def run_ts(module, x, block):
    """Feed (3, n) controls from a cleared state; returns the output with the
    fixed latency removed, (n - latency,)."""
    module.set_reset(1.0)
    module.set_reset(0.0)
    out = [module(part.unsqueeze(0))[0, 0]
           for part in torch.split(x, list(block_sizes(x.shape[1], block)), dim=1)]
    y = torch.cat(out)
    assert y.shape[0] == x.shape[1]
    assert not y[:module.latency_samples].any(), "sound before the latency"
    return y[module.latency_samples:]


def run_python(model, x, chunk_s=10.0):
    take = {k: v.numpy() for k, v in zip(CONTROLS, x)}
    return render_take(model, take, "cpu", chunk_s=chunk_s)["mix"]


def max_error(y, reference):
    n = min(len(y), len(reference))
    assert n > 0.9 * len(reference)
    return float((y[:n] - reference[:n]).abs().max())


def band_power(x):
    """Mean square of ``x`` in each octave band."""
    power = np.abs(np.fft.rfft(x.double().numpy())) ** 2 * 2 / len(x) ** 2
    freq = np.fft.rfftfreq(len(x), 1 / SR)
    return np.array([power[(freq >= lo) & (freq < hi)].sum()
                     for lo, hi in zip(BAND_EDGES[:-1], BAND_EDGES[1:])])


def check(checkpoint, config, ts, *, data_root=None, seconds=20.0, blocks=BLOCKS,
          noise_runs=NOISE_RUNS, log=print):
    """Returns the report as a dict; ``report["passed"]`` is the verdict."""
    cfg = load_config(config)
    has_noise = load_model(None, cfg["model"]).use_noise
    module = torch.jit.load(str(ts)).eval()
    report = {"torch": torch.__version__, "sound": module.sound, "use_noise": has_noise,
              "tolerance": TOL, "noise_off": [], "failures": []}

    def expect(ok, what):
        log(("ok    " if ok else "FAIL  ") + what)
        if not ok:
            report["failures"].append(what)

    expect(module.use_noise == has_noise,
           f"noise is {'on' if module.use_noise else 'off'} in the file and "
           f"{'on' if has_noise else 'off'} in the config")
    plain = torch.jit.load(str(nonoise_path(ts))).eval() if has_noise else module
    expect(not plain.use_noise, "the file for the noise-off check has no noise")

    model = load_model(checkpoint, cfg["model"], use_noise=False)
    x = make_controls(seconds)
    signals = [("made-up controls", x, blocks)]
    if data_root is not None:
        takes = load_takes(cfg, "val", data_root)
        if not takes:
            raise RuntimeError("no val takes found; check splits.json")
        signals += [(Path(t["path"]).stem, torch.from_numpy(
            np.stack([t[k] for k in CONTROLS])), TAKE_BLOCKS) for t in takes]
    for name, controls, sizes in signals:
        reference = run_python(model, controls)
        peak = float(reference.abs().max())
        expect(peak > MIN_PEAK, f"{name}: the reference is not silent (peak {peak:.3f})")
        for block in sizes:
            error = max_error(run_ts(plain, controls, block), reference)
            report["noise_off"].append({"controls": name, "seconds": len(reference) / SR,
                                        "block": block, "max_abs_error": error,
                                        "peak": peak})
            expect(error <= TOL, f"noise off, {name}, block {block}: max error {error:.2e}")
    report["noise_off_max_abs_error"] = max(r["max_abs_error"] for r in report["noise_off"])

    if has_noise:
        noisy = load_model(checkpoint, cfg["model"])
        block = 10 * FRAME_HOP            # both sides then draw the same numbers
        torch.manual_seed(1)
        reference = run_python(noisy, x, chunk_s=block / SR)
        torch.manual_seed(1)
        error = max_error(run_ts(module, x, block), reference)
        report["noise_on_same_seed_max_abs_error"] = error
        expect(error <= TOL, f"noise on, same random numbers: max error {error:.2e}")

        # The noise alone: subtract the noise-free output of the same side. One
        # run is too short to measure the low bands (two Python runs differ by up
        # to 3 dB there), so the power is averaged over many independent runs.
        # No muted stretch: the click of cutting the noise off would hide the
        # very quiet bands above 6 kHz.
        x = make_controls(seconds, mute=False)
        quiet_ts, quiet_py = run_ts(plain, x, 512), run_python(model, x)
        power = {"ts": [], "python": []}
        for seed in range(noise_runs):
            torch.manual_seed(1000 + seed)
            power["ts"].append(band_power(run_ts(module, x, 512) - quiet_ts))
            torch.manual_seed(2000 + seed)
            power["python"].append(band_power(run_python(noisy, x) - quiet_py))
        mean = {k: np.mean(v, axis=0) for k, v in power.items()}
        # standard error of the difference between the two averages, in dB
        relative = [np.std(v, axis=0, ddof=1) / (mean[k] + 1e-30) / math.sqrt(noise_runs)
                    for k, v in power.items()]
        error_db = 10 / math.log(10) * np.hypot(*relative)
        report["noise_runs"] = noise_runs
        bands = []
        for i in range(len(BAND_EDGES) - 1):
            level = 10 * math.log10(mean["python"][i] + 1e-30)
            row = {"from_hz": BAND_EDGES[i], "to_hz": BAND_EDGES[i + 1],
                   "python_db": level, "checked": level > MIN_BAND_DB}
            if row["checked"]:
                row["difference_db"] = 10 * math.log10(mean["ts"][i] + 1e-30) - level
                row["standard_error_db"] = float(error_db[i])
                expect(abs(row["difference_db"]) <= MAX_BAND_DB,
                       f"noise {row['from_hz']:.0f}-{row['to_hz']:.0f} Hz: {level:.1f} dB, "
                       f"difference {row['difference_db']:+.2f} dB "
                       f"(standard error {row['standard_error_db']:.2f} dB)")
            bands.append(row)
        report["noise_bands"] = bands
        expect(any(b["checked"] for b in bands), "the noise is not silent")
    report["passed"] = not report["failures"]
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True, help="for example runs/x/best.pt")
    p.add_argument("--config", required=True, help="the config used for training")
    p.add_argument("--ts", default=None,
                   help="exported file to check; its _nonoise.ts must be next to it")
    p.add_argument("--data-root", default=None, help="recording folder (optional)")
    p.add_argument("--seconds", type=float, default=20.0,
                   help="length of the made-up controls")
    p.add_argument("--report", default=None, help="write the numbers to this new .json")
    args = p.parse_args(argv)
    if args.report and Path(args.report).exists():
        sys.exit(f"{args.report} already exists")
    with tempfile.TemporaryDirectory() as tmp:
        ts = args.ts
        if ts is None:
            require_old_torch()
            ts = Path(tmp) / "model.ts"
            export_checkpoint(args.checkpoint, load_config(args.config)["model"], ts)
        report = check(args.checkpoint, args.config, ts, data_root=args.data_root,
                       seconds=args.seconds)
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=2))
    print(f"{'PASSED' if report['passed'] else 'FAILED'}: noise-off max error "
          f"{report['noise_off_max_abs_error']:.2e} (limit {TOL:.0e})")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
