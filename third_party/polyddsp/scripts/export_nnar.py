#!/usr/bin/env python3
"""Export a trained multi-voice model as TorchScript for nn.ar / nn~.

Give the config the model was trained with: it holds settings that the
checkpoint does not, for example whether the sound has noise.

Writes the file named by --out. If the sound has noise, a noise-free copy
(``<name>_nonoise.ts``, only for tests) is written next to it. Needs the
environment of requirements-multivoice-export.txt. See docs/NNAR_EXPORT.md.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from polyddsp.export.nnar import export_checkpoint  # noqa: E402
from polyddsp.train_multivoice import load_config  # noqa: E402


def require_old_torch():
    """nn.ar's libtorch 2.3.0 cannot read files written by a newer PyTorch."""
    if tuple(int(v) for v in torch.__version__.split(".")[:2]) > (2, 3):
        sys.exit(f"PyTorch {torch.__version__} is too new for nn.ar (libtorch 2.3.0); "
                 "install requirements-multivoice-export.txt in a separate environment")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True, help="for example runs/x/best.pt")
    p.add_argument("--config", required=True, help="the config used for training")
    p.add_argument("--out", required=True, help="output file, ending in .ts")
    args = p.parse_args(argv)
    require_old_torch()
    try:
        written = export_checkpoint(args.checkpoint, load_config(args.config)["model"],
                                    args.out)
    except (FileExistsError, FileNotFoundError, ValueError) as e:
        sys.exit(str(e))
    for path in written:
        noise = torch.jit.load(str(path)).use_noise
        print(f"wrote {path} (noise {'on' if noise else 'off'})")


if __name__ == "__main__":
    main()
