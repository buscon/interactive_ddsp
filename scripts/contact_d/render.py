#!/usr/bin/env python3
"""Offline render of matched target/model development audio, plots and provenance.

WAVs are mono 48 kHz FLOAT with no gain or normalization. Gates are evaluated by
evaluate.py and shown with the output; failed gates are flagged prominently.
"""
import json
from pathlib import Path
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evaluate as ev  # noqa: E402

CAVEAT = ("Synthetic development data (validation takes used for checkpoint selection). "
          "Offline render, not live. Not held-out and not perceptual evidence.")


def git_info(root):
    def git(*args):
        return subprocess.run(["git", "-C", str(root), *args], capture_output=True,
                              text=True, check=True).stdout.strip()
    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}


def write_wav(path, audio):
    audio = np.asarray(audio, np.float32)
    sf.write(path, audio, ev.SR, subtype="FLOAT")
    finite = bool(np.isfinite(audio).all())
    return {"file": path.name, "gain": 1.0, "samples": len(audio),
            "rms": float(np.sqrt(np.mean(np.square(audio, dtype=np.float64)))) if finite else None,
            "rms_dbfs": ev.rms_db(audio) if finite else None,
            "peak": float(np.max(np.abs(audio))) if finite else None,
            "samples_above_full_scale": int(np.sum(np.abs(audio) > 1))}


def plot(path, take, prediction, names, title, start=0, frames=None):
    frames = len(take.controls) if frames is None else frames
    cut = slice(start * ev.FRAME, (start + frames) * ev.FRAME)
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    time = (start + np.arange(frames)) / 100
    for i, name in enumerate(names):
        top.plot(time, take.controls[start:start + frames, i], label=name, drawstyle="steps-post")
    for label, audio in (("target", take.audio), ("model", prediction)):
        env = ev.envelope_db(audio[cut], floor=1e-5)
        bottom.plot(start / 100 + np.arange(len(env)) * 0.02, env, label=label)
    bottom.axhline(-60, color="grey", linestyle=":")
    bottom.set(xlabel="time (s)", ylabel="20 ms RMS (dBFS)")
    top.set_title(title)
    top.legend()
    bottom.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def render(out, result, names, commit):
    """Write everything into the new directory `out`."""
    report, predictions, val = result["report"], result["predictions"], result["val"]
    failed = [k for k, v in report["gates"].items() if not v["pass"]]
    status = "ALL GATES PASSED" if not failed else "GATES FAILED - NOT A PASSING CANDIDATE: " + ", ".join(failed)
    out.mkdir(parents=True)
    files = []
    by_id = {t.take_id: (t, p) for t, p in zip(val, predictions)}
    for take_id, (take, prediction) in by_id.items():
        for role, audio in (("target", take.audio), ("model", prediction)):
            files.append(write_wav(out / f"{take_id}_{role}.wav", audio))
        plot(out / f"{take_id}.png", take, prediction, names, f"{take_id} | {status}")
    for item in report["listening_excerpts"]:
        if item["take_id"] is None:
            continue
        take, prediction = by_id[item["take_id"]]
        start, frames = item["start_frame"], item["frames"]
        stem = f"excerpt_{item['category']}_{item['take_id']}"
        cut = slice(start * ev.FRAME, (start + frames) * ev.FRAME)
        for role, audio in (("target", take.audio), ("model", prediction)):
            files.append(write_wav(out / f"{stem}_{role}.wav", audio[cut]))
        plot(out / f"{stem}.png", take, prediction, names, f"{stem} | {status}", start, frames)
    provenance = {"status": status, "caveat": CAVEAT, "render_git": commit, "variant": report["variant"],
                  "control_names": list(names), "checkpoint": report["checkpoint"], "offline": True,
                  "live": False, "audio_format": "mono 48 kHz FLOAT, unnormalized, gain 1.0",
                  "files": files, "evaluation": report}
    (out / "provenance.json").write_text(json.dumps(ev.jsonable(provenance), indent=2, allow_nan=False))
    banner = "" if not failed else "!" * 72 + "\n"
    (out / ("README.txt" if not failed else "GATES_FAILED.txt")).write_text(f"{banner}{status}\n{banner}{CAVEAT}\n")
    return status, failed


def main(argv=None):
    args = ev.parser(__doc__).parse_args(argv)
    out = ev.check_out(args.out, args.d1, args.d2)
    commit = git_info(HERE.parents[1])
    result = ev.run(args.checkpoint, args.d1, args.d2, args.device)
    names = ev.importlib.import_module("data").CONTROL_NAMES[result["report"]["variant"]]
    status, failed = render(out, result, names, commit)
    print(status, file=sys.stderr if failed else sys.stdout)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
