#!/usr/bin/env python3
"""CLI for offline validation and alignment of paired_take_v1 bundles.

Produces a portable aligned bundle (``aligned_controls.npz`` +
``alignment_manifest.json``). This is an intermediate aligned representation
and NOT a trainer-ready Sentire dataset.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from engine_ddsp.paired_take import PairedTakeError, prepare_paired_take


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Validate and align a paired_take_v1 manifest (audio WAV + control CSV)."
    )
    p.add_argument(
        "--manifest",
        required=True,
        type=Path,
        help="Path to paired_take_v1 manifest (.yaml/.yml/.json).",
    )
    p.add_argument(
        "--out",
        required=True,
        type=Path,
        help="Destination directory for aligned_controls.npz and alignment_manifest.json (must not overwrite).",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        result = prepare_paired_take(args.manifest, args.out)
    except PairedTakeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"UNEXPECTED ERROR: {exc}", file=sys.stderr)
        return 1

    print(
        f"OK: aligned {result['n_frames']} frames x {result['n_channels']} channels "
        f"(samples {result['audio_sample_bounds'][0]}..{result['audio_sample_bounds'][1]}) "
        f"-> {result['out_dir']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
