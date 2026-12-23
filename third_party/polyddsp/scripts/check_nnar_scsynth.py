#!/usr/bin/env python3
"""Check an exported .ts file inside SuperCollider (scsynth with nn.ar).

Renders made-up controls with scsynth in non-realtime mode, which uses no audio
device, and compares the result with the same file run in Python. Use a file
without noise: ``<name>_nonoise.ts``, or any export of a sound without noise.

Needs ``sclang`` and ``scsynth`` with the nn.ar extension. Your SuperCollider
startup file is not run.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from check_nnar_parity import SR, TOL, make_controls  # noqa: E402

BUFFERS = (64, 512, 2048)
SC_BLOCK = 64


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ts", required=True)
    p.add_argument("--seconds", type=float, default=10.0)
    p.add_argument("--timeout", type=float, default=600.0)
    args = p.parse_args(argv)
    ts = Path(args.ts).resolve()
    module = torch.jit.load(str(ts)).eval()
    if module.use_noise:
        sys.exit("this file has noise; use its _nonoise.ts copy")
    x = make_controls(args.seconds)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        sf.write(str(tmp / "in.wav"), x.numpy().T, SR, subtype="FLOAT")
        # an empty config folder: sclang then finds no startup file
        env = {k: v for k, v in os.environ.items()
               if k not in ("DISPLAY", "WAYLAND_DISPLAY")}
        env.update(XDG_CONFIG_HOME=str(tmp / "config"), QT_QPA_PLATFORM="offscreen",
                   OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="",
                   NNAR_TS=str(ts), NNAR_IN=str(tmp / "in.wav"), NNAR_OUT=str(tmp),
                   NNAR_BUFFERS=" ".join(map(str, BUFFERS)))
        run = subprocess.run(["sclang", str(ROOT / "sc" / "test_nnar_nrt.scd")], env=env,
                             stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, timeout=args.timeout)
        if run.returncode or "NNAR TEST DONE" not in run.stdout:
            print(run.stdout)
            sys.exit("FAILED: scsynth did not finish")
        with torch.no_grad():
            reference = module(x.unsqueeze(0))[0, 0].numpy()
        passed = float(np.abs(reference).max()) > 1e-3
        for size in BUFFERS:
            y = np.fromfile(tmp / f"out_{size}.raw", np.float32)
            delay = size - SC_BLOCK              # nn.ar collects a buffer first
            n = min(len(y) - delay, len(reference))
            ok = n > 0.95 * len(reference)
            error = float(np.abs(y[delay:delay + n] - reference[:n]).max()) if ok else np.inf
            ok = ok and error <= TOL and not y[:delay].any()
            passed = passed and ok
            print(f"{'ok   ' if ok else 'FAIL '} bufferSize {size}: {n} samples, nn.ar "
                  f"delay {delay}, max error {error:.2e}")
    print("PASSED" if passed else "FAILED")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
