#!/usr/bin/env python3
"""Pass/fail measurements for a whisperingCanopy model on train or val takes.

"aligned" renders start with the recorded oscillator and LFO phases of
``phases.json``; "phase 0" renders start at phase 0, as the exported model does.

Measures (mono mix, limiter delay removed, first 0.5 s of a take skipped):

* loudness: RMS in dB of 20 ms windows every 4 ms, on frames where the reference
  is above -70 dB. ``r`` is Pearson's correlation, ``abs_err`` the median
  absolute difference, ``bias`` the median difference (model - reference).
* hold: raw sensor constant within 0.001 and above 0.05, gate and root constant,
  for at least 5 s; the first second is dropped.
* level movement of a hold: standard deviation in dB of the level in 100 ms
  windows every 20 ms.
* ring pitch movement of a hold: standard deviation in cents of the frequency of
  the 1.5 x root ring voice around its value without LFOs, in 250 ms windows
  (energy-weighted phase steps of the continuous layer, demodulated with a 40 ms
  Hann window). Only holds with mapped proximity above 0.2.
* The movement ratios are medians over all holds of model / recording.
* live check (``--patch``): the phase-0 model against an offline scsynth render of
  the original patch, also started from phase 0, with the take's recorded root,
  proximity, timer and gate. No audio server is started.

Without ``--checkpoint`` the oracle (no network) is measured. The exit code is 1
if a limit is missed. Test takes are never opened.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from polyddsp.data_v7 import (  # noqa: E402
    SR, attach_oscillators, list_takes, load_take, read_phases, rising_edges)
from polyddsp.model.multivoice import CONTROL_DELAY, FRAME_HOP, N_TOUCH_SLOTS  # noqa: E402
from polyddsp.train_multivoice import (  # noqa: E402
    PREROLL_S, LOUDNESS_FLOOR_DB, build_model, load_config, loudness_db, render_take,
    touch_onsets)

LIMITS = {"mix_r_mean": (0.95, None), "live_r_mean": (0.95, None),
          "abs_err_db_mean": (None, 1.5), "bias_db_mean": (-1.0, 1.0),
          "level_movement_ratio": (0.7, 1.4), "ring_pitch_movement_ratio": (0.8, 1.25),
          "onset_missed": (None, 0), "onset_abs_err_ms": (None, 2.0)}
ONSET_COUNT_VAL = 12
SOUND = "whisperingCanopy"


def loudness_match(model, reference):
    skip = int(PREROLL_S * SR)
    a, b = [loudness_db(torch.as_tensor(np.asarray(x[skip:], np.float32)))
            for x in (model, reference)]
    keep = b > LOUDNESS_FLOOR_DB
    a, b = a[keep], b[keep]
    return {"r": float(torch.corrcoef(torch.stack([a, b]))[0, 1]),
            "abs_err": float((a - b).abs().median()), "bias": float((a - b).median())}


def holds(take, min_s=5.0, drop_s=1.0):
    """Sample ranges (start, stop) of the holds of a take."""
    s, g, r = [take[k][::FRAME_HOP] for k in ("sensor", "gate", "root_hz")]
    out, a = [], 0
    for i in range(1, len(s) + 1):
        if (i < len(s) and abs(s[i] - s[a]) <= 0.001 and g[i] == g[a]
                and abs(r[i] - r[a]) < 1e-3):
            continue
        if (i - a) * FRAME_HOP >= min_s * SR and s[a] > 0.05:
            out.append((a * FRAME_HOP + int(drop_s * SR), (i - 1) * FRAME_HOP))
        a = i
    return out


def level_movement(x):
    power = np.lib.stride_tricks.sliding_window_view(np.square(x, dtype=np.float64), 4800)
    return float(np.std(10 * np.log10(power[::960].mean(axis=1) + 1e-12)))


def ring_pitch_movement(continuous, take, start, stop):
    p = take["proximity"][start:stop].astype(np.float64)
    t = take["timer"][start:stop].astype(np.float64)
    hz = (1.5 * take["root_hz"][start:stop].astype(np.float64)
          * (1 + 0.1 * np.clip((p - 0.2) / 0.75, 0, 1))
          * 1.5 ** np.clip((t - 1) / 39, 0, 1))
    y = continuous[start:stop] * np.exp(-2j * np.pi * np.cumsum(hz) / SR)
    window, hop = np.hanning(1920), 96
    z = np.array([window @ y[i:i + 1920] for i in range(0, len(y) - 1920, hop)])
    step = z[1:] * z[:-1].conj()
    k = SR // 4 // hop
    n = len(step) // k
    deviation = np.angle(step[:n * k].reshape(n, k).sum(axis=1)) * SR / hop / (2 * np.pi)
    centre = np.minimum(960 + (np.arange(n) * k + k // 2) * hop, len(hz) - 1)
    return float(np.std(1200 * np.log2(1 + deviation / hz[centre])))


def patch_functions(path):
    """sclang source of an Event with the patch's unchanged ``source`` and
    ``touchSource`` functions."""
    text = Path(path).read_text()
    head, body = text.split(f"SentireSoundEnvironment(\\{SOUND},")
    return f"{head}({body[:body.index('mapping:')].rstrip().rstrip(',')});\n)"


def render_patch(patch, take, folder, timeout=600):
    """(mix, continuous, touch) of the original patch from phase 0, offline."""
    import soundfile as sf
    folder = Path(folder)
    n = len(take["gate"])
    controls = np.zeros((n, 3 + N_TOUCH_SLOTS), np.float32)
    for i, key in enumerate(("root_hz", "proximity", "timer")):
        controls[:, i] = take[key]
    gate = np.concatenate([np.zeros(CONTROL_DELAY, np.float32), take["gate"]])[:n] > 0.5
    edges = rising_edges(gate).tolist()
    for i, (a, b) in enumerate(zip(edges, edges[1:] + [n])):       # one slot per touch
        controls[a:b, 3 + i % N_TOUCH_SLOTS] = gate[a:b]
    sf.write(str(folder / "controls.wav"), controls, SR, subtype="FLOAT")
    (folder / "patch.scd").write_text(patch_functions(patch))
    width = controls.shape[1]
    (folder / "score.scd").write_text(f"""(
var parts = "{folder}/patch.scd".load, dir = "{folder}";
SynthDef(\\feed, {{ Out.ar(16, PlayBuf.ar({width}, 0)) }}).writeDefFile(dir);
SynthDef(\\cont, {{ RandSeed.ir(1, 1234); Out.ar(0, parts[\\source].value) }}).writeDefFile(dir);
SynthDef(\\touch, {{ var sig;
    RandSeed.ir(1, 5678);
    sig = {N_TOUCH_SLOTS}.collect {{ |i| var x = parts[\\touchSource].value(In.ar(19 + i));
        if (x.rank > 1) {{ x.sum }} {{ x }} }}.sum;
    Out.ar(2, sig) }}).writeDefFile(dir);
Score([
    [0.0, ["/d_load", dir ++ "/feed.scsyndef"]], [0.0, ["/d_load", dir ++ "/cont.scsyndef"]],
    [0.0, ["/d_load", dir ++ "/touch.scsyndef"]],
    [0.0, ["/b_allocRead", 0, dir ++ "/controls.wav"]],
    [0.0, [\\s_new, \\feed, 1000, 1, 0]],
    [0.0, [\\s_new, \\cont, 1001, 1, 0]],
    [0.0, [\\n_mapa, 1001, \\freq, 16, \\proximity, 17, \\timer, 18]],
    [0.0, [\\s_new, \\touch, 1002, 1, 0]], [0.0, [\\n_mapa, 1002, \\freq, 16]],
    [{n / SR}, [\\c_set, 0, 0]]
]).write(dir ++ "/score.osc");
"SCORE_WRITTEN".postln; 0.exit;
)""")
    env = {k: v for k, v in os.environ.items() if k not in ("DISPLAY", "WAYLAND_DISPLAY")}
    env["QT_QPA_PLATFORM"] = "offscreen"
    run = subprocess.run(["sclang", str(folder / "score.scd")], env=env, text=True, timeout=timeout,
                         capture_output=True, stdin=subprocess.DEVNULL)
    if "SCORE_WRITTEN" not in run.stdout or "ERROR" in run.stdout:
        raise RuntimeError("sclang failed:\n" + run.stdout[-3000:])
    out = folder / "patch.wav"
    run = subprocess.run(["scsynth", "-N", str(folder / "score.osc"), "_", str(out), str(SR),
                          "WAV", "float", "-o", "4", "-i", "0", "-m", "65536"],
                         env=env, text=True, timeout=timeout, capture_output=True)
    if run.returncode or "FAILURE" in run.stdout or not out.is_file():
        raise RuntimeError("scsynth failed:\n" + run.stdout[-3000:])
    x = sf.read(str(out), dtype="float32", always_2d=True)[0]
    delay = 1920                                      # the patch's limiter
    cont = 0.5 * x[delay:, :2].sum(axis=1)
    touch = 0.5 * x[:len(cont), 2:4].sum(axis=1)
    return cont + touch, cont, touch


def measure(model, take, device, *, oracle=False, patch=None):
    render = lambda aligned: {k: v.cpu().numpy() for k, v in render_take(
        model, take, device, oracle=oracle, aligned=aligned).items()}
    torch.manual_seed(0)
    pred = render(True)
    torch.manual_seed(0)
    live = render(False)
    n = len(pred["mix"])
    row = {"take": Path(take["path"]).stem, "aligned": loudness_match(pred["mix"], take["mix"][:n]),
           "phase0_vs_recording": loudness_match(live["mix"], take["mix"][:n]),
           "onsets": touch_onsets(take["gate"][:n], pred["touch"], take["touch"][:n],
                                  skip=int(PREROLL_S * SR)), "holds": []}
    for a, b in holds(take):
        b = min(b, n)
        h = {"start_s": a / SR, "seconds": (b - a) / SR, "touch": bool(take["gate"][a] > 0.5),
             "proximity": float(take["proximity"][a]),
             "level_db": [level_movement(x[a:b]) for x in (pred["mix"], take["mix"])]}
        if h["proximity"] > 0.2:
            h["ring_cents"] = [ring_pitch_movement(x, take, a, b)
                               for x in (pred["continuous"], take["continuous"])]
        row["holds"].append(h)
    if patch:
        with tempfile.TemporaryDirectory() as tmp:
            reference = render_patch(patch, take, tmp)[0]
        m = min(n, len(reference))
        row["live"] = loudness_match(live["mix"][:m], reference[:m])
    return row


def summarize(rows, split):
    mean = lambda part, key: float(np.mean([r[part][key] for r in rows]))
    ratios = lambda key: [h[key][0] / h[key][1] for r in rows for h in r["holds"] if key in h]
    onsets = [o["err_ms"] for r in rows for o in r["onsets"]]
    timed = [abs(v) for v in onsets if v is not None]
    out = {"mix_r_mean": mean("aligned", "r"), "abs_err_db_mean": mean("aligned", "abs_err"),
           "bias_db_mean": mean("aligned", "bias"),
           "phase0_vs_recording_r_mean": mean("phase0_vs_recording", "r"),
           "onset_count": len(onsets), "onset_missed": len(onsets) - len(timed),
           "onset_abs_err_ms": float(np.median(timed)),
           "level_movement_ratio": float(np.median(ratios("level_db"))),
           "ring_pitch_movement_ratio": float(np.median(ratios("ring_cents")))}
    if "live" in rows[0]:
        out["live_r_mean"] = mean("live", "r")
    failed = [k for k, (lo, hi) in LIMITS.items() if k in out and not (
        (lo is None or out[k] >= lo) and (hi is None or out[k] <= hi))]
    if split == "val" and out["onset_count"] != ONSET_COUNT_VAL:
        failed.append("onset_count")
    out["failed"] = failed
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", default=None, help="default: the oracle")
    p.add_argument("--config", required=True)
    p.add_argument("--data-root", required=True)
    p.add_argument("--split", choices=("train", "val"), default="val")
    p.add_argument("--patch", default=None, help="original 01_canopy.scd for the live check")
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", required=True, help="new .json file for the numbers")
    args = p.parse_args(argv)
    if Path(args.out).exists():
        sys.exit(f"{args.out} already exists")
    cfg = load_config(args.config)
    if cfg["model"].get("envelope_name") != SOUND:
        sys.exit(f"these measures are for {SOUND} only")
    phases = read_phases(args.data_root, SOUND)
    if phases is None:
        sys.exit(f"no phases.json in {args.data_root}")
    model = build_model(cfg["model"]).eval()
    if args.checkpoint:
        model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    clock = build_model(cfg["model"])
    model.to(args.device)
    rows = []
    for aiff, sidecar, _ in list_takes(args.data_root, args.split):
        take = load_take(aiff, sidecar, skip_s=0.0, sound=SOUND, delays=cfg["delays"],
                         phases=phases[aiff.stem])
        attach_oscillators(take, clock)
        r = measure(model, take, args.device, oracle=not args.checkpoint, patch=args.patch)
        rows.append(r)
        print(f"{r['take']}: aligned r {r['aligned']['r']:.4f} |err| {r['aligned']['abs_err']:.2f} dB "
              f"bias {r['aligned']['bias']:+.2f} dB; phase 0 vs recording r "
              f"{r['phase0_vs_recording']['r']:.3f}"
              + (f"; live check r {r['live']['r']:.4f}" if "live" in r else ""), flush=True)
        for h in r["holds"]:
            print(f"    hold {h['start_s']:5.1f} s +{h['seconds']:4.1f} s "
                  f"{'touch' if h['touch'] else 'near '} p {h['proximity']:.2f} level "
                  f"{h['level_db'][0]:.2f}/{h['level_db'][1]:.2f} dB"
                  + (f", ring {h['ring_cents'][0]:.1f}/{h['ring_cents'][1]:.1f} cents"
                     if "ring_cents" in h else ""), flush=True)
    summary = summarize(rows, args.split)
    Path(args.out).write_text(json.dumps({"summary": summary, "limits": LIMITS, "takes": rows},
                                         indent=1))
    print(json.dumps(summary, indent=1))
    return 1 if summary["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
