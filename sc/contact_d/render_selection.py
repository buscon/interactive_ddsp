#!/usr/bin/env python3
"""Render the listening selection in real time: replay.scd -> scsynth -> nn.ar.

Development takes only (scripts/contact_d/data.py). Starts its own `jackd -d dummy` under
a unique name (no sound card, no contact with other JACK servers) and stops it by PID.
Every capture is compared with the Python adapter fed with the recorded inputs, so a
missed deadline or a changed sample is detected. `--out` must not exist yet.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
import soundfile as sf
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts/contact_d"))
import data  # noqa: E402
import export as ex  # noqa: E402

SR, HOP, BLOCK_SC, DELAY = 48000, 480, 64, 3.0
RESET = int(DELAY * SR) + 432 - 87 * HOP  # as requested by replayDef in contact_d.scd
CLIPS = [("01_gong", "038", 7, 12), ("02_gong_dropout", "023", 3, 9),
         ("03_false_gong", "037", 6.5, 11), ("04_movement", "021", 0, 5),
         ("05_sustained", "033", 12, 17), ("06_silence", "019", 4, 8)]


class Jack:
    """Private dummy JACK server."""

    def __enter__(self):
        self.name = f"contactd_{os.getpid()}"
        self.process = subprocess.Popen(
            ["jackd", "--no-realtime", "--name", self.name, "-d", "dummy", "-r", str(SR), "-p", "256"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(1.5)
        if self.process.poll() is not None:
            raise RuntimeError("private jackd did not start")
        return self

    def __exit__(self, *_):
        self.process.terminate()
        self.process.wait(10)


def sc_env(**extra):
    env = {k: v for k, v in os.environ.items() if k not in ("DISPLAY", "WAYLAND_DISPLAY")}
    return env | dict(QT_QPA_PLATFORM="offscreen", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1") | extra


def threads(port):
    """{tid: CPU seconds} of the scsynth on `port`, or {} if it is not running."""
    for entry in Path("/proc").iterdir():
        try:
            argv = (entry / "cmdline").read_bytes().split(b"\0") if entry.name.isdigit() else []
            if argv and argv[0].endswith(b"scsynth") and str(port).encode() in argv:
                return {int(t.name): int((t / "schedstat").read_text().split()[0]) / 1e9
                        for t in (entry / "task").iterdir()}
        except OSError:
            continue
    return {}


def replay(model, controls, jack, buffer, port=57341):
    """Run replay.scd in real time; returns (recording [N, 4], measurements)."""
    with tempfile.TemporaryDirectory() as tmp:
        source, record, log = (Path(tmp) / n for n in ("controls.wav", "record.wav", "log.txt"))
        sf.write(source, controls, 100, subtype="FLOAT")
        env = sc_env(JACK_DEFAULT_SERVER=jack.name, JACK_NO_START_SERVER="1",
                     CONTACT_D_MODEL=str(model), CONTACT_D_CONTROLS=str(source),
                     CONTACT_D_RECORD=str(record), CONTACT_D_MODE="live",
                     CONTACT_D_BUFFER=str(buffer), CONTACT_D_PORT=str(port))
        with log.open("w") as f:
            process = subprocess.Popen(["sclang", str(HERE / "replay.scd")], env=env,
                                       stdin=subprocess.DEVNULL, stdout=f, stderr=f)
        try:
            deadline = time.time() + 30
            while "REPLAY_START" not in log.read_text() and time.time() < deadline:
                time.sleep(0.1)
            time.sleep(DELAY + 1)
            t0, before = time.perf_counter(), threads(port)
            time.sleep(len(controls) / 100 - 2)
            t1, after = time.perf_counter(), threads(port)
            process.wait(30)
        finally:
            if process.poll() is None:
                process.terminate()
        text = log.read_text()
        if "REPLAY_DONE" not in text or not before or after.keys() != before.keys():
            raise RuntimeError(text[-3000:])
        audio = sf.read(record, dtype="float32")[0]
    used = {t: (after[t] - before[t]) / (t1 - t0) for t in after}
    model_thread = used[max(used)]  # created last, with the synth
    line = next(x for x in text.splitlines() if x.startswith("SERVER_CPU"))
    return audio, dict(buffer=buffer, latency_samples=2 * buffer - BLOCK_SC,
                       process_cpu=sum(used.values()), model_thread_cpu=model_thread,
                       mean_ms_per_buffer=model_thread * buffer / SR * 1000,
                       deadline_ms=buffer / SR * 1000, sc_audio_thread=line)


def compare(live, recording, buffer):
    """Null test: (max abs difference, sample where the model was reset)."""
    x = torch.from_numpy(recording[:, 1:].T.copy())[None]
    y = torch.from_numpy(recording[:, 0].copy())
    latency, asked = 2 * buffer - BLOCK_SC, RESET

    def difference(start, count):
        live.set_reset(0)
        out = ex.stream(live, x[:, :, start:start + count], [buffer])
        wanted = y[start + latency:start + latency + count]
        return float((out[:len(wanted)] - wanted).abs().max())

    # nn.ar applies the reset at one of its buffer boundaries near `asked`.
    starts = range((asked // BLOCK_SC) * BLOCK_SC - 3 * buffer, asked + 2 * buffer, BLOCK_SC)
    start = min(starts, key=lambda s: difference(s, SR))
    return difference(start, len(y) - start), start


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name in ("--model", "--d1", "--d2", "--reference", "--out"):
        p.add_argument(name, type=Path, required=True)
    p.add_argument("--buffer", type=int, default=512)
    args = p.parse_args(argv)
    torch.set_num_threads(1)
    takes = {t.take_id[-3:]: t for t in data.load_dev(args.d1, args.d2, "3ch", "val")}
    live = torch.jit.load(str(args.model))
    args.out.mkdir(parents=True)
    report = {}
    with Jack() as jack:
        for name, take_id, start, end in CLIPS:
            recording, row = replay(args.model.resolve(), takes[take_id].controls, jack, args.buffer)
            row["max_abs_vs_python"], reset = compare(live, recording, args.buffer)
            row["frames_before_start"] = -(-(int(DELAY * SR) - reset) // HOP)  # 87 = bell in phase
            row["finite"] = bool(np.isfinite(recording).all())
            stem = f"{name}_take{take_id}"
            for role in ("1_original", "2_model_3ch"):
                shutil.copyfile(args.reference / f"{stem}_{role}.wav", args.out / f"{stem}_{role}.wav")
            # Cut on the input clock: replay start plus the fixed nn.ar latency.
            first = int(DELAY * SR) + row["latency_samples"] + int(start * SR)
            clip = recording[first:first + int((end - start) * SR), 0].copy()
            ramp = np.linspace(0, 1, SR // 100, dtype=np.float32)  # as the existing clips
            clip[:len(ramp)] *= ramp
            clip[-len(ramp):] *= ramp[::-1]
            sf.write(args.out / f"{stem}_4_model_3ch_live.wav", clip, SR, subtype="FLOAT")
            row["clip_rms"] = float(np.sqrt(np.mean(clip.astype(np.float64) ** 2)))
            report[stem] = row
            print(stem, json.dumps(row), flush=True)
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    worst = max(r["max_abs_vs_python"] for r in report.values())
    (args.out / "README.txt").write_text(f"""\
Each clip: 1 original, 2 model 3ch (offline render), 4 model 3ch live.
Same names, order and windows as ../selection (3_model_2ch is only there).

4 = the exported 3ch model running in real time in SuperCollider (scsynth, nn.ar, 48 kHz,
buffer {args.buffer}) on a dummy sound card, driven by the recorded controls of the take.
The fixed nn.ar delay ({2 * args.buffer - BLOCK_SC} samples) is removed so that the clips line up.
2 and 4 use the same weights but a different noise sequence and tone phase.
Largest sample difference between scsynth and the same model in Python: {worst:.2g}.

Levels unchanged; 10 ms fades at the cuts. Synthetic development data, not held-out.
Not played through real hardware and not driven by the real sensors.

01 gong (take 038, 7-12 s): gong at about 1.4 s.
02 gong and dropout (023, 3-9 s): silence about 1.2-2.0 s; gong at 2.25 s.
03 false gong (037, 6.5-11 s): no gong in this clip (the false one is in the 2ch model).
04 movement (021, 0-5 s): bell tone and softness.
05 sustained hold (033, 12-17 s).
06 silence (019, 4-8 s): silence about 1.7-2.2 s.
""")


if __name__ == "__main__":
    main()
