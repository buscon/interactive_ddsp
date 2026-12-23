#!/usr/bin/env python3
"""Turn a folder of NAME_NUMBER.wav + NAME_NUMBER.csv pairs into a training folder."""
import argparse
import csv
import json
import re
import shutil
import tempfile
from pathlib import Path

import soundfile as sf
import yaml

from engine_ddsp.paired_take import PairedTakeError, prepare_paired_take

NAME = re.compile(r"^([A-Za-z0-9-]+)_(\d+)$")
TEMPLATE = Path(__file__).resolve().parent / "config_paired_v1.yaml"


def read_controls(table, seconds):
    """Read and check a control table; return its rows, header first."""
    with open(table, newline="", encoding="utf-8-sig") as f:
        rows = [[cell.strip() for cell in row] for row in csv.reader(f) if row]
    if len(rows) < 2 or rows[0][0] != "time" or len(rows[0]) < 2:
        raise SystemExit(f"{table.name}: first column must be 'time', then one column per control")
    try:
        numbers = [[float(cell) for cell in row] for row in rows[1:]]
    except ValueError as exc:
        raise SystemExit(f"{table.name}: every value must be a number ({exc})")
    if any(len(row) != len(rows[0]) for row in numbers):
        raise SystemExit(f"{table.name}: every row needs {len(rows[0])} columns")
    times = [row[0] for row in numbers]
    if any(b <= a for a, b in zip(times, times[1:])):
        raise SystemExit(f"{table.name}: time must increase from row to row")
    if not (0 <= times[0] <= 1 and abs(seconds - times[-1]) <= 1):
        raise SystemExit(f"{table.name}: time runs {times[0]:g} to {times[-1]:g} s but the audio "
                         f"is {seconds:.1f} s; time must be seconds from the start of the audio")
    if not all(0 <= value <= 1 for row in numbers for value in row[1:]):
        raise SystemExit(f"{table.name}: every control value must be between 0 and 1")
    return rows


def build_take(wav, table, out, split):
    """Align one recording and write it as out/<sound>_curve_<number>/."""
    sound, number = NAME.match(wav.stem).groups()
    audio, rate = sf.read(wav, dtype="float32", always_2d=True)
    if rate != 48000:
        raise SystemExit(f"{wav.name}: must be 48000 Hz, is {rate} Hz (convert it first)")
    rows = read_controls(table, len(audio) / rate)
    header = rows[0]
    take_dir = out / f"{sound}_curve_{number}"
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        sf.write(tmp / "audio.wav", audio.mean(axis=1), rate, subtype="PCM_16")
        with open(tmp / "controls.csv", "w", newline="") as f:
            csv.writer(f).writerows(rows)
        manifest = {
            "schema_version": "paired_take_v1",
            "take_id": wav.stem,
            "profile": "mono_48k_100hz_v1",
            "audio": {"path": "audio.wav"},
            "controls": {
                "path": "controls.csv", "format": "wide_periodic_csv",
                "timestamp_column": "time", "timestamp_unit": "seconds",
                "timestamp_origin": "recording_start", "timestamp_meaning": "control_time",
            },
            "channels": [
                {"name": name, "osc_address": f"/control/{name}", "osc_arg_index": i,
                 "unit": "normalized", "semantics": "state", "initial_value": 0.0}
                for i, name in enumerate(header[1:])
            ],
            "clock": {"mode": "shared_clock", "offset_s": 0.0},
            "alignment": {"partial_frame_policy": "drop_trailing_partial"},
        }
        (tmp / "take.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False))
        try:
            prepare_paired_take(tmp / "take.yaml", take_dir)
        except PairedTakeError as exc:
            raise SystemExit(f"{wav.stem}: {exc}")
        shutil.copy(tmp / "audio.wav", take_dir / "audio.wav")
    info = take_dir / "alignment_manifest.json"
    data = json.loads(info.read_text())
    data["split"] = split
    info.write_text(json.dumps(data, indent=2))
    return header[1:], len(audio) / rate


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("material", type=Path, help="folder with .wav and .csv pairs")
    p.add_argument("out", type=Path, help="new training folder to create")
    p.add_argument("--val", nargs="*", help="take names kept for validation "
                   "(for a sound with none listed, its last take)")
    args = p.parse_args(argv)

    wavs = sorted(args.material.glob("*.wav"),
                  key=lambda w: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", w.stem)])
    if not wavs:
        raise SystemExit(f"no .wav files in {args.material}")
    for wav in wavs:
        if not NAME.match(wav.stem):
            raise SystemExit(f"{wav.name}: name must look like rain_001.wav")
        if not wav.with_suffix(".csv").exists():
            raise SystemExit(f"{wav.name}: missing {wav.stem}.csv")
    sounds = {}
    for wav in wavs:
        sounds.setdefault(NAME.match(wav.stem).group(1), []).append(wav.stem)
    val = set(args.val or [])
    unknown = val - {w.stem for w in wavs}
    if unknown:
        raise SystemExit(f"--val names not found: {sorted(unknown)}")
    for sound, takes in sounds.items():
        if not val & set(takes):
            val.add(takes[-1])
        if not set(takes) - val:
            raise SystemExit(f"sound '{sound}' needs at least two takes (one to train, one to check)")
    if args.out.exists():
        raise SystemExit(f"{args.out} already exists; choose a new folder")
    args.out.mkdir(parents=True)
    try:
        write_dataset(wavs, val, sounds, args.out)
    except BaseException:
        shutil.rmtree(args.out)  # created just above; leave nothing half-made
        raise


def write_dataset(wavs, val, sounds, out):
    takes_dir = out / "takes"
    takes_dir.mkdir()

    channels, shortest = None, float("inf")
    for wav in wavs:
        split = "val" if wav.stem in val else "train"
        names, seconds = build_take(wav, wav.with_suffix(".csv"), takes_dir, split)
        if channels not in (None, names):
            raise SystemExit(f"{wav.stem}: columns {names} differ from {channels}")
        channels, shortest = names, min(shortest, seconds)
        print(f"{split:5s} {wav.stem}  {seconds:.1f} s")
    if shortest < 10.0:
        raise SystemExit(f"shortest take is {shortest:.1f} s; every take needs at least 10 s")

    config = yaml.safe_load(TEMPLATE.read_text())
    config["data"]["root"] = str(takes_dir.resolve())
    config["model"]["n_sounds"] = len(sounds)
    config["train"].update(steps=10000, lr_decay_steps=10000, save_every=2500, eval_every=250)
    config["train"].pop("eval_curves", None)
    (out / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    print(f"\ncontrols: {channels}\nwrote {out / 'config.yaml'}")


if __name__ == "__main__":
    main()
