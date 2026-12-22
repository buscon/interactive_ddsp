#!/usr/bin/env python3
"""Participant voice evaluation: stereo score, gates, baseline, interventions, JSON report.

Definitions and thresholds are fixed in docs/contact_d/preregistration_voices.md.
Synthetic development metrics; they do not establish perceptual fidelity.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # sibling modules
import evaluate as ev  # noqa: E402
import voice_data as vd  # noqa: E402
from voice_model import VoiceModel  # noqa: E402

SCHEMA = "contact_d_voice_ckpt_v1"
ZONES = vd.CONTROL_NAMES[:4]
ACTIVE = vd.CONTROL_NAMES.index("active")
STFT_SIZES = (256, 1024, 4096)
# Additions to evaluate.THRESHOLDS, fixed in the voice preregistration.
THRESHOLDS = {
    **ev.THRESHOLDS,
    "min_pause_frames": 50,          # 20 ms channel frames after activation, pooled
    "max_stereo_mae_db": 3.0,        # inter-channel level difference, pooled 20 ms frames
    "max_stereo_bias_db": 1.5,       # per take, on >= min_takes_better of 12
    "sparse_zone_fraction": 0.10,
}
PRIORS = {
    "fixed": ["root per voice (130.81 / 261.63 Hz)", "eight scale degrees selected by x",
              "partial ratios of the four instruments", "pitch glide time",
              "LFO rates and which instrument each acts on", "control-memory time constants",
              "rest x/y before the first motion message"],
    "source": "uwb_synth 811bca4 dance_voices.scd and structural choices",
    "learned": ["partial balance and phase", "levels", "envelopes", "filters", "tremolo depth",
                "stereo image", "2 s reverb impulse response and amount"],
    "note": "Grey box: correct pitch, partials and modulation rates are built in, not evidence of learning.",
}
SCOPE = ("Synthetic simulated development data; the validation takes also select the checkpoint, "
         "so results are not held-out. Offline, not live, not perceptual.")


def predict(model, controls, device="cpu", chunks=None):
    """Stereo audio [2, samples] for [T, 8] controls; streamed when chunk sizes are given."""
    c = torch.from_numpy(np.ascontiguousarray(controls, np.float32))[None].to(device)
    noise = ev.eval_noise(c.shape[1]).to(device)
    out, state, start, i = [], None, 0, 0
    with torch.no_grad():
        while start < c.shape[1]:
            end = c.shape[1] if chunks is None else min(start + chunks[i % len(chunks)], c.shape[1])
            audio, state = model(c[:, start:end], noise[:, start * ev.FRAME:end * ev.FRAME], state)
            out.append(audio[0].cpu().numpy())
            start, i = end, i + 1
    return np.concatenate(out, axis=-1)


def voice_score(prediction, target):
    """Mean over the two channels of evaluate.take_score."""
    return float(np.mean([ev.take_score(p, t) for p, t in zip(prediction, target)]))


def selection_score(predictions, targets):
    """float32 [N, 2, samples]; mean of per-take scores; lower is better."""
    predictions, targets = np.asarray(predictions), np.asarray(targets)
    ev.require(predictions.ndim == 3 and predictions.shape == targets.shape and predictions.shape[1] == 2
               and len(targets) > 0, "expected equal [N, 2, samples] arrays")
    return float(np.mean([voice_score(p, t) for p, t in zip(predictions, targets)]))


def gate(passed, testable=True, **details):
    status = "not_testable" if not testable else "pass" if passed else "fail"
    return {"pass": status == "pass", "status": status, **details}


def required_takes(count):
    return int(np.ceil(THRESHOLDS["min_takes_better"] / len(ev.VAL_IDS) * count - 1e-9))


def first_active_sample(take):
    active = np.flatnonzero(take.controls[:, ACTIVE] == 1)
    return int(active[0]) * ev.FRAME if active.size else take.audio.shape[-1]


def level_gate(predictions, takes):
    """Both channels of every take. A silent target channel requires a quiet output."""
    floor, rows = THRESHOLDS["silence_floor_dbfs"], []
    for p, take in zip(predictions, takes):
        for channel in (0, 1):
            finite = bool(np.isfinite(p[channel]).all())
            level = ev.rms_db(p[channel]) if finite else None
            target = ev.rms_db(take.audio[channel])
            need = max(floor, target - THRESHOLDS["max_level_drop_db"])
            if not finite:
                ok = False
            elif target <= floor:
                ok = level <= floor
            else:
                ok = level > floor and level >= need
            rows.append({"take_id": take.take_id, "channel": channel, "rms_dbfs": level,
                         "target_rms_dbfs": target, "required_dbfs": need, "pass": bool(ok)})
    return gate(all(r["pass"] for r in rows), takes=rows)


def start_silence_gate(predictions, takes):
    """Exact zero before the first activation. Structural check, not pause behaviour."""
    rows = []
    for p, take in zip(predictions, takes):
        n = first_active_sample(take)
        if n:
            rows.append({"take_id": take.take_id, "samples": n,
                         "peak": float(np.max(np.abs(p[:, :n])))})
    return gate(all(r["peak"] == 0 for r in rows), bool(rows), takes=rows)


def pause_gate(predictions, takes):
    """Pooled 20 ms frames of both channels, counted only after the first activation."""
    size = ev.SR // 50
    target, model = [], []
    for p, take in zip(predictions, takes):
        start = -(-first_active_sample(take) // size)
        for channel in (0, 1):
            target.append(ev.envelope_db(take.audio[channel])[start:])
            model.append(ev.envelope_db(p[channel])[start:])
    target, model = np.concatenate(target), np.concatenate(model)
    tp = target <= THRESHOLDS["pause_dbfs"]
    mp = model <= THRESHOLDS["pause_dbfs"]
    recall = float((tp & mp).sum() / tp.sum()) if tp.any() else None
    false = float((~tp & mp).sum() / (~tp).sum()) if (~tp).any() else None
    testable = int(tp.sum()) >= THRESHOLDS["min_pause_frames"]
    passed = bool(testable and np.isfinite(model).all() and recall >= THRESHOLDS["min_pause_recall"]
                  and (false is None or false <= THRESHOLDS["max_false_pause"]))
    return gate(passed, testable, target_pause_frames=int(tp.sum()), pause_recall=recall,
                false_pause_fraction=false)


def stereo_gate(predictions, takes):
    """Level difference left minus right on 20 ms frames where the target is audible."""
    rows, errors, mono = [], [], []
    for p, take in zip(predictions, takes):
        t = take.audio
        audible = np.maximum(ev.envelope_db(t[0]), ev.envelope_db(t[1])) > THRESHOLDS["pause_dbfs"]
        if not audible.any():
            continue
        difference = lambda x: (ev.envelope_db(x[0], floor=1e-4) - ev.envelope_db(x[1], floor=1e-4))[audible]
        wanted = difference(t)
        error = difference(p) - wanted if np.isfinite(p).all() else np.full_like(wanted, np.inf)
        errors.append(np.abs(error))
        mono.append(np.abs(wanted))
        rows.append({"take_id": take.take_id, "mae_db": float(np.mean(np.abs(error))),
                     "bias_db": float(abs(np.mean(error))), "mono_bias_db": float(abs(np.mean(wanted))),
                     "target_lr_correlation": correlation(t), "model_lr_correlation": correlation(p)})
    if not rows:
        return gate(False, False, takes=rows)

    def rule(mae, key):
        good = sum(r[key] <= THRESHOLDS["max_stereo_bias_db"] for r in rows)
        return mae <= THRESHOLDS["max_stereo_mae_db"] and good >= required_takes(len(rows))

    mae, mono_mae = float(np.mean(np.concatenate(errors))), float(np.mean(np.concatenate(mono)))
    # If a centred mono output would also pass, passing says nothing about the image.
    testable = not rule(mono_mae, "mono_bias_db")
    return gate(rule(mae, "bias_db"), testable, mae_db=mae, mono_output_mae_db=mono_mae, takes=rows)


def correlation(x):
    if not np.isfinite(x).all() or np.std(x[0]) == 0 or np.std(x[1]) == 0:
        return None
    return float(np.corrcoef(x[0], x[1])[0, 1])


def streaming_gate(model, takes, offline, device):
    """Max |streamed - offline| on CPU, and also on `device` when that is not the CPU."""
    worst = {}
    try:
        for dev in dict.fromkeys(("cpu", device)):
            model.to(dev)
            diffs = []
            for take, audio in zip(takes, offline):
                reference = audio if dev == device else predict(model, take.controls, dev)
                streamed = predict(model, take.controls, dev, ev.STREAM_CHUNKS)
                diffs.append(np.max(np.abs(streamed - reference)) if streamed.shape == reference.shape else np.inf)
            worst[dev] = float(np.max(diffs))
    finally:
        model.to(device)
    return gate(all(v <= THRESHOLDS["streaming_max_abs_diff"] for v in worst.values()),
                max_abs_diff=worst, chunk_frames=list(ev.STREAM_CHUNKS))


def interventions(train, val):
    """name -> list of modified controls, one per val take."""
    mean = np.mean(np.concatenate([t.controls for t in train]), axis=0, dtype=np.float64)
    mean[ACTIVE] = float(mean[ACTIVE] >= 0.5)
    fixed = mean.astype(np.float32)
    return {
        "time_shifted": [np.roll(t.controls, ev.SHIFT_FRAMES, axis=0) for t in val],
        "fixed": [np.tile(fixed, (len(t.controls), 1)) for t in val],
        "donor": [val[ev.donor_index(val, i)].controls for i in range(len(val))],
    }


def mean_spectrum_baseline(train, length):
    """evaluate.mean_spectrum_baseline, fitted separately to each channel."""
    return np.stack([ev.mean_spectrum_baseline([SimpleNamespace(audio=t.audio[c]) for t in train], length)
                     for c in (0, 1)])


def dominant_zone(controls):
    """Per frame: argmax of the zone weights while active, else -1."""
    weights = controls[:, :4]
    return np.where((controls[:, ACTIVE] == 1) & (weights.max(1) > 0), weights.argmax(1), -1)


def zone_scores(predictions, takes):
    """Score per dominant zone, pooled over takes and channels (reported, not gated)."""
    spectral = np.zeros((4, len(STFT_SIZES)))
    spectral_count = np.zeros((4, len(STFT_SIZES)))
    envelope, envelope_count = np.zeros(4), np.zeros(4)
    size = ev.SR // 50
    for p, take in zip(predictions, takes):
        zone = dominant_zone(take.controls)
        for channel in (0, 1):
            a = np.ascontiguousarray(p[channel], np.float32)
            b = np.ascontiguousarray(take.audio[channel], np.float32)
            for i, n in enumerate(STFT_SIZES):
                error = np.abs(ev._spectrum(a, n) - ev._spectrum(b, n)).mean(1)
                where = zone[(np.arange(len(error)) * (n // 4) + n // 2) // ev.FRAME]
                for z in range(4):
                    spectral[z, i] += error[where == z].sum()
                    spectral_count[z, i] += (where == z).sum()
            error = np.abs(ev.envelope_db(a, floor=1e-4) - ev.envelope_db(b, floor=1e-4))
            where = zone[(np.arange(len(error)) * size + size // 2) // ev.FRAME]
            for z in range(4):
                envelope[z] += error[where == z].sum()
                envelope_count[z] += (where == z).sum()
    return [float(np.mean(spectral[z] / spectral_count[z]) + envelope[z] / envelope_count[z] / 20)
            if spectral_count[z].all() and envelope_count[z] else None for z in range(4)]


def zone_fractions(takes):
    zone = np.concatenate([dominant_zone(t.controls) for t in takes])
    return [float(np.mean(zone == z)) for z in range(4)]


def zone_report(predictions, baselines, train, val):
    model, baseline = zone_scores(predictions, val), zone_scores(baselines, val)
    fractions, train_fractions = zone_fractions(val), zone_fractions(train)
    return {name: {"val_frame_fraction": fractions[z], "train_frame_fraction": train_fractions[z],
                   "model_score": model[z], "baseline_score": baseline[z],
                   "sparsely_tested": fractions[z] < THRESHOLDS["sparse_zone_fraction"],
                   "beats_baseline": None if model[z] is None else bool(model[z] < baseline[z])}
            for z, name in enumerate(ZONES)}


def evaluate_model(model, train, val, voice, device="cpu"):
    """Return (report, predictions [N, 2, samples]). `val` sorted by take_id."""
    model.to(device).eval()
    predictions = np.stack([predict(model, t.controls, device) for t in val])
    scores = [voice_score(p, t.audio) for p, t in zip(predictions, val)]
    per_take = [{"take_id": t.take_id, "score": s, "never_active": first_active_sample(t) == t.audio.shape[-1],
                 "channel_scores": [ev.take_score(p[c], t.audio[c]) for c in (0, 1)],
                 "dominant_zone_fractions": dict(zip(ZONES, zone_fractions([t])))}
                for p, t, s in zip(predictions, val, scores)]
    gates = {"finite_non_silent": level_gate(predictions, val),
             "silent_before_activation": start_silence_gate(predictions, val),
             "pause": pause_gate(predictions, val),
             "stereo_image": stereo_gate(predictions, val)}
    control = {}
    for name, controls in interventions(train, val).items():
        other = [voice_score(predict(model, c, device), t.audio) for c, t in zip(controls, val)]
        control[name] = ev.compare_scores(scores, other, THRESHOLDS["control_min_relative_gain"])
    gates["control_responsiveness"] = gate(all(r["pass"] for r in control.values()), interventions=control)
    gates["streaming_equals_offline"] = streaming_gate(model, val, predictions, device)
    baseline = mean_spectrum_baseline(train, val[0].audio.shape[-1])
    compared = ev.compare_scores(scores, [voice_score(baseline, t.audio) for t in val],
                                 THRESHOLDS["baseline_min_relative_gain"])
    gates["beats_mean_spectrum_baseline"] = gate(compared.pop("pass"), **compared)
    report = {"schema": "contact_d_voice_eval_v1", "voice": voice, "device": device, "evidence_scope": SCOPE,
              "grey_box_priors": PRIORS, "passed": all(g["pass"] for g in gates.values()),
              "failed_gates": [k for k, g in gates.items() if g["status"] == "fail"],
              "not_testable_gates": [k for k, g in gates.items() if g["status"] == "not_testable"],
              "gates": gates, "selection_score": float(np.mean(scores)), "per_take": per_take,
              "zones": zone_report(predictions, [baseline] * len(val), train, val), "thresholds": THRESHOLDS}
    return report, predictions


def load_checkpoint(path):
    blob = Path(path).read_bytes()
    ckpt = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)
    ev.require(isinstance(ckpt, dict) and ckpt.get("schema") == SCHEMA, "unsupported checkpoint")
    ev.require(ckpt["voice"] in (0, 1) and ckpt["model_config"]["voice"] == ckpt["voice"]
               and list(ckpt["control_names"]) == list(vd.CONTROL_NAMES), "checkpoint voice/control mismatch")
    model = VoiceModel(**ckpt["model_config"])
    model.load_state_dict(ckpt["state_dict"])
    return model, ckpt, hashlib.sha256(blob).hexdigest()


def run(checkpoint, d1, d2, device="cpu"):
    """Load checkpoint and development data, evaluate; returns a dict of results."""
    model, ckpt, sha = load_checkpoint(checkpoint)
    train = vd.load_voice(d1, d2, ckpt["voice"], "train")
    val = vd.load_voice(d1, d2, ckpt["voice"], "val")
    ids = [t.take_id for t in val]
    ev.require(ids == list(ev.VAL_IDS) and len(train) == ev.N_TRAIN, "unexpected development split")
    ev.require(sorted(ckpt["val_take_ids"]) == ids
               and sorted(ckpt["train_take_ids"]) == [t.take_id for t in train], "checkpoint split mismatch")
    report, predictions = evaluate_model(model, train, val, ckpt["voice"], device)
    report["checkpoint"] = {"sha256": sha, "git_commit": ckpt["git_commit"], "step": ckpt["step"],
                            "seed": ckpt["seed"], "selection_score": ckpt["selection_score"],
                            "model_config": ckpt["model_config"]}
    return {"report": ev.jsonable(report), "predictions": predictions, "val": val}


def verdict(report):
    if report["passed"]:
        return "ALL GATES PASSED"
    parts = []
    if report["failed_gates"]:
        parts.append("GATES FAILED: " + ", ".join(report["failed_gates"]))
    if report["not_testable_gates"]:
        parts.append("NOT TESTABLE (counts as not passed): " + ", ".join(report["not_testable_gates"]))
    return "; ".join(parts)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "d1", "d2", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                        choices=("cpu", "cuda"))
    args = parser.parse_args(argv)
    out = ev.check_out(args.out, args.d1, args.d2)
    report = run(args.checkpoint, args.d1, args.d2, args.device)["report"]
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(verdict(report))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
