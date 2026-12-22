#!/usr/bin/env python3
"""Listening set for both voices, the shared sound and their mix (INTERFACE_VOICES.md section 8).

WAVs are stereo 48 kHz FLOAT without normalization. Scenario windows come from
controls only. Offline render of synthetic development data.
"""
import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evaluate as ev  # noqa: E402
import render as shared_render  # noqa: E402
import voice_data as vd  # noqa: E402
import voice_evaluate as vev  # noqa: E402

STREAMS = ("voice0", "voice1", "shared", "all")
SCENARIOS = {"gong_strikes": "01_gong", "pause_dropout": "02_dropout", "movement": "03_movement",
             "sustained_hold": "04_sustained"}
ZONE_SCENARIO = "05_zone_change"
MASTER, VOICE_GAIN, VOICE_LEVEL, SHARED_GAIN = 0.4875, 0.67, 0.72, 0.55  # danceMixer defaults
SHARED_NAMES = ("proximity", "valid", "gong")
CAVEAT = (vev.SCOPE + " all = 0.4875 * (0.67 * 0.72 * (voice0 + voice1) + 0.55 * shared), danceMixer "
          "default gains without its limiter. /uwb/strike bell and gong are not included.")


def mix(voice0, voice1, shared):
    return (MASTER * (VOICE_GAIN * VOICE_LEVEL * (voice0 + voice1) + SHARED_GAIN * shared)).astype(np.float32)


def zone_window(voices, chosen):
    """05_zone_change from voice controls; `voices` is (voice0 takes, voice1 takes)."""
    best = None
    ordered = [sorted(takes, key=lambda t: t.take_id) for takes in voices]
    for pair in zip(*ordered):
        take_id, changes = pair[0].take_id, 0
        ev.require(pair[1].take_id == take_id, "voices cover different takes")
        for take in pair:
            zone = vev.dominant_zone(take.controls)  # -1 while inactive
            changes = changes + ((zone[1:] != zone[:-1]) & (zone[1:] >= 0) & (zone[:-1] >= 0))
        for start in range(0, len(pair[0].controls) - ev.EXCERPT_FRAMES + 1, ev.EXCERPT_STEP):
            if any(e["take_id"] == take_id and abs(e["start_frame"] - start) < ev.EXCERPT_FRAMES
                   for e in chosen if e["take_id"] is not None):
                continue
            value = int(np.sum(changes[start:start + ev.EXCERPT_FRAMES - 1]))  # pairs inside the window
            if value > 0 and (best is None or value > best[0]):
                best = (value, take_id, start)
    return {"category": "zone_change", "take_id": best and best[1], "start_frame": best and best[2],
            "frames": ev.EXCERPT_FRAMES, "rule_value": best and best[0]}


def scenarios(excerpts, voices):
    """The five windows in fixed order, each with its folder prefix."""
    named = [{**item, "name": SCENARIOS[item["category"]]} for item in excerpts]
    ev.require([s["name"] for s in named] == list(SCENARIOS.values()), "unexpected excerpt categories")
    return named + [{**zone_window(voices, excerpts), "name": ZONE_SCENARIO}]


def plot(path, controls, audio, title, start, frames):
    """One row per stream: controls (left) and 20 ms envelopes of both channels (right)."""
    fig, axes = plt.subplots(len(STREAMS), 2, figsize=(16, 11), sharex=True)
    time = np.arange(frames) / 100  # position within the file
    for (left, right), stream in zip(axes, STREAMS):
        for names, values in controls[stream]:
            for i, name in enumerate(names):
                left.plot(time, values[start:start + frames, i], label=name, drawstyle="steps-post", lw=0.8)
        left.set_title(f"{stream} controls")
        left.legend(fontsize=6, ncol=4)
        for role, colour in (("original", "black"), ("model", "tab:red")):
            for channel, style in enumerate(("-", "--")):
                env = ev.envelope_db(audio[stream][role][channel], floor=1e-5)
                right.plot(np.arange(len(env)) * 0.02, env, style, color=colour, lw=0.8,
                           label=f"{role} {'LR'[channel]}")
        right.set_title(f"{stream} 20 ms RMS (dBFS)")
        right.legend(fontsize=6, ncol=4)
    for axis in axes[-1]:
        axis.set_xlabel("time in file (s)")
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


def write_folder(folder, out, audio, controls, title, start, frames):
    """All streams of one window; `audio[stream][role]` covers the full take."""
    folder.mkdir(parents=True)
    cut = slice(start * ev.FRAME, (start + frames) * ev.FRAME)
    clipped = {s: {r: a[:, cut] for r, a in roles.items()} for s, roles in audio.items()}
    files = []
    for stream in STREAMS:
        for role in ("original", "model"):
            path = folder / f"{stream}_{role}.wav"
            meta = shared_render.write_wav(path, clipped[stream][role].T)
            meta["samples"] = clipped[stream][role].shape[1]
            files.append({**meta, "file": str(path.relative_to(out))})
    plot(folder / "plot.png", controls, clipped, title, start, frames)
    return files


def render(out, voices, shared, commit, shared_names=SHARED_NAMES):
    """Write the listening set. `voices` = [result of voice 0, result of voice 1]."""
    takes = [v["val"] for v in voices] + [shared["val"]]
    ids = [t.take_id for t in takes[0]]
    ev.require(all([t.take_id for t in other] == ids for other in takes[1:]), "streams cover different takes")
    status = {f"voice{v}": vev.verdict(r["report"]) for v, r in enumerate(voices)}
    failed = [k for k, v in shared["report"]["gates"].items() if not v["pass"]]
    status["shared"] = "ALL GATES PASSED" if not failed else "GATES FAILED: " + ", ".join(failed)
    passed = all(v == "ALL GATES PASSED" for v in status.values())
    status["all"] = "mix of the three streams; " + ("all passed" if passed else "contains a stream that did not pass")
    title = " | ".join(f"{k}: {'passed' if v == 'ALL GATES PASSED' else 'NOT PASSED'}"
                       for k, v in status.items() if k != "all")
    windows = scenarios(shared["report"]["listening_excerpts"], takes[:2])

    out.mkdir(parents=True)
    audio, controls = {}, {}
    for i, take_id in enumerate(ids):
        roles = {f"voice{v}": {"original": takes[v][i].audio, "model": voices[v]["predictions"][i]}
                 for v in (0, 1)}
        stereo = lambda x: np.stack((x, x))
        roles["shared"] = {"original": stereo(takes[2][i].audio), "model": stereo(shared["predictions"][i])}
        roles["all"] = {r: mix(*(roles[s][r] for s in STREAMS[:3])) for r in ("original", "model")}
        audio[take_id] = roles
        rows = {f"voice{v}": [(vd.CONTROL_NAMES, takes[v][i].controls)] for v in (0, 1)}
        rows["shared"] = [(shared_names, takes[2][i].controls)]
        rows["all"] = [(("voice0 active",), takes[0][i].controls[:, vev.ACTIVE:vev.ACTIVE + 1]),
                       (("voice1 active",), takes[1][i].controls[:, vev.ACTIVE:vev.ACTIVE + 1]),
                       (("shared valid",), takes[2][i].controls[:, 1:2])]
        controls[take_id] = rows

    files = []
    for take_id in ids:
        short = take_id[-3:]
        files += write_folder(out / "full" / f"take{short}", out, audio[take_id], controls[take_id],
                              f"take {short} | {title}", 0, len(takes[0][ids.index(take_id)].controls))
    for item in windows:
        if item["take_id"] is None:
            continue
        take_id, short = item["take_id"], item["take_id"][-3:]
        files += write_folder(out / f"{item['name']}_take{short}", out, audio[take_id], controls[take_id],
                              f"{item['name']} take {short} | {title}", item["start_frame"], item["frames"])

    reports = {f"voice{v}": r["report"] for v, r in enumerate(voices)}
    reports["shared"] = shared["report"]
    provenance = {"passed": passed, "status": status, "caveat": CAVEAT, "render_git": commit,
                  "grey_box_priors": vev.PRIORS, "offline": True, "live": False,
                  "audio_format": "stereo 48 kHz FLOAT, unnormalized; solo streams unscaled",
                  "mix_gains": {"master": MASTER, "voice": VOICE_GAIN, "voice_level": VOICE_LEVEL,
                                "shared": SHARED_GAIN},
                  "checkpoints": {k: r["checkpoint"] for k, r in reports.items()},
                  "scenarios": windows, "files": files, "evaluation": reports}
    (out / "provenance.json").write_text(json.dumps(ev.jsonable(provenance), indent=2, allow_nan=False))
    lines = [f"{k}: {v}" for k, v in status.items()]
    lines += [f"{w['name']}: " + ("absent" if w["take_id"] is None else
                                  f"take {w['take_id'][-3:]}, from {w['start_frame'] / 100:g} s of the take")
              for w in windows]
    for v in (0, 1):
        for name, zone in reports[f"voice{v}"].get("zones", {}).items():
            if zone["sparsely_tested"] or zone["beats_baseline"] is False:
                lines.append(f"voice{v} zone {name}: val fraction {zone['val_frame_fraction']:.2f}, "
                             f"beats baseline: {zone['beats_baseline']}")
    lines.append(CAVEAT)
    lines.append("Priors fixed, not learned: " + "; ".join(vev.PRIORS["fixed"]) + ".")
    (out / "README.txt").write_text("\n".join(lines) + "\n")
    if not passed:
        banner = "!" * 72
        (out / "GATES_FAILED.txt").write_text(
            "\n".join([banner, "NOT A PASSING CANDIDATE", *lines[:4], banner, CAVEAT]) + "\n")
    return status, passed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("voice0-checkpoint", "voice1-checkpoint", "shared-checkpoint", "d1", "d2", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                        choices=("cpu", "cuda"))
    args = parser.parse_args(argv)
    out = ev.check_out(args.out, args.d1, args.d2)
    commit = shared_render.git_info(HERE.parents[1])
    voices = []
    for voice, path in enumerate((args.voice0_checkpoint, args.voice1_checkpoint)):
        result = vev.run(path, args.d1, args.d2, args.device)
        ev.require(result["report"]["voice"] == voice, f"checkpoint for voice {voice} holds another voice")
        voices.append(result)
    shared = ev.run(args.shared_checkpoint, args.d1, args.d2, args.device)
    ev.require(shared["report"]["variant"] == "3ch", "the shared checkpoint must be the 3ch model")
    status, passed = render(out, voices, shared, commit)
    for stream, text in status.items():
        print(f"{stream}: {text}", file=sys.stdout if passed else sys.stderr)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
