#!/usr/bin/env python3
"""Score a trained multi-voice model on the val takes and write listening files.

Uses the trainer's own loading and evaluation code, so on the same device the
numbers are those of the training run. For every val take six 32-bit float wav
files are written, not normalized and not clipped:

    <take>_<mix|continuous|touch>_<recording|model>.wav

"recording" is the training target (limiter delay removed, mix = continuous +
touch); "model" is exactly the audio that was scored. ``metrics.json`` holds the
numbers. Test takes are never opened.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from polyddsp.data_v7 import SR, assert_no_heldout  # noqa: E402
from polyddsp.model.multivoice import STEMS  # noqa: E402
from polyddsp.train_multivoice import (  # noqa: E402
    build_model, evaluate, load_config, load_takes, loss_settings, _summary)


def render(checkpoint, config, out_dir, *, data_root=None, device=None):
    """Returns the metrics dict."""
    cfg = load_config(config)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(out_dir)
    assert_no_heldout(out_dir)
    takes = load_takes(cfg, "val", data_root)
    if not takes:
        raise RuntimeError("no val takes found; check splits.json")
    model = build_model(cfg["model"])
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True),
                          strict=True)
    model.to(device)
    out_dir.mkdir(parents=True, exist_ok=True)

    def write(take, pred):
        name = Path(take["path"]).stem
        for stem in STEMS:
            audio = {"recording": take[stem][:len(pred[stem])], "model": pred[stem]}
            for kind, x in audio.items():
                sf.write(str(out_dir / f"{name}_{stem}_{kind}.wav"), x, SR,
                         subtype="FLOAT")

    fft_sizes, stem_weights = loss_settings(cfg)
    metrics = evaluate(model, takes, device=device, fft_sizes=fft_sizes,
                       stem_weights=stem_weights, on_render=write)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--checkpoint", required=True, help="for example runs/x/best.pt")
    p.add_argument("--config", required=True, help="the config used for training")
    p.add_argument("--data-root", default=None,
                   help="recording folder; overrides data_root of the config")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--device", default=None, help="default: cuda if available")
    args = p.parse_args(argv)
    metrics = render(args.checkpoint, args.config, args.out_dir,
                     data_root=args.data_root, device=args.device)
    print(_summary(metrics))
    print(f"wrote {args.out_dir}")


if __name__ == "__main__":
    main()
