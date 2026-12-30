#!/usr/bin/env python3
"""Listening files: <out>/<pair>/<scenario>/<source>.wav, links to each source's first run.

Same names and time windows in every pair; levels are left as rendered.
Usage: listen.py <pair_dir> [...] --out <dir>
"""
import argparse
from pathlib import Path


def build(pair_dir, out):
    first = {}
    for wav in sorted(Path(pair_dir).resolve().glob("audio/*/*.wav")):
        scenario, _, seed = wav.stem.rpartition("_s")
        key = (scenario, wav.parent.name)
        if key not in first or int(seed) < first[key][0]:
            first[key] = (int(seed), wav)
    if not first:
        raise SystemExit(f"no audio in {pair_dir}")
    for (scenario, source), (_, wav) in first.items():
        link = Path(out) / Path(pair_dir).name / scenario / f"{source}.wav"
        link.parent.mkdir(parents=True, exist_ok=True)
        link.unlink(missing_ok=True)
        link.symlink_to(wav)
    return len(first)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pairs", nargs="+")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    for p in args.pairs:
        print(p, build(p, args.out), "files")
