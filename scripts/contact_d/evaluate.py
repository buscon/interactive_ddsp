#!/usr/bin/env python3
"""Contact D evaluation: score, gates, baselines, interventions, JSON report.

Definitions and thresholds are fixed in docs/contact_d/preregistration.md.
Synthetic development metrics; they do not establish perceptual fidelity.
"""
import argparse
import hashlib
import importlib
import io
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # sibling data.py / model.py

SR, FRAME, SAMPLES, FRAMES = 48000, 480, 960000, 2000
VAL_IDS = tuple(f"contactD_curve_{i:03}" for i in (19, 20, 21, 22, 23, 24, 33, 34, 37, 38, 53, 54))
N_TRAIN = 36
THRESHOLDS = {
    "silence_floor_dbfs": -60.0,   # per take: model RMS >= max(floor, target RMS - drop)
    "max_level_drop_db": 12.0,
    "pause_dbfs": -60.0,           # 20 ms frame is paused at or below this
    "min_pause_recall": 0.5,
    "max_false_pause": 0.10,
    "control_min_relative_gain": 0.05,
    "baseline_min_relative_gain": 0.10,
    "min_takes_better": 10,        # of 12
    "streaming_max_abs_diff": 1e-5,
    "bass_max_swapped": 0.02,      # windows with 82 Hz (audible) above 69 Hz, unlike the target
    "bass_audible_db": -50.0,      # peak amplitude, full-scale sine = 0 dB
    "bass_max_median_error_db": 3.0,
    "bass_min_windows": 20,        # a note audible in fewer target windows is reported only
}
# Note levels (Deviation 2): the fundamentals of model.DEFAULTS["notes"].
NOTES = (37, 40, 44, 47, 49, 52, 59)
NOTE_WINDOW, NOTE_HOP, NOTE_FLOOR = 36000, 12000, 1e-3
NOTE_WEIGHT = 0.1
SHIFT_FRAMES = 500
STREAM_CHUNKS = (1, 3, 10, 50, 137)
EXCERPT_FRAMES, EXCERPT_STEP = 500, 100
# Fixed numbers of the earlier 2ch pilot, take 019 only (evaluation-019.json, 2026-12-21).
PILOT_2CH = {
    "take_id": "contactD_curve_019",
    "source_sha256": "ab1e4a05d7a6185c37fde0a5b2bdb35c42708f72d27ec753c4eefb5daf4c445c",
    "corr_20ms": 0.9170161632972018, "corr_50ms": 0.9206030737191591,
    "mae_db_20ms": 4.29952026063214, "mae_db_50ms": 4.021522441892537,
    "both_paused_fraction_20ms": 0.0, "range_db_50ms": 30.345907888280763,
    "highpass_1250_dbfs": -78.39502766309978,
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def rms_db(x, floor=1e-8):
    return float(20 * np.log10(max(float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))), floor)))


def envelope_db(x, ms=20, floor=1e-8):
    size = SR * ms // 1000
    frames = np.asarray(x, np.float64)[:len(x) // size * size].reshape(-1, size)
    return 20 * np.log10(np.maximum(np.sqrt(np.mean(frames ** 2, axis=1)), floor))


def _spectrum(x, n):
    frames = np.lib.stride_tricks.sliding_window_view(x, n)[::n // 4]
    window = np.hanning(n).astype(np.float32)
    out = np.empty((len(frames), n // 2 + 1), np.float32)
    for i in range(0, len(frames), 2048):
        out[i:i + 2048] = np.abs(np.fft.rfft(frames[i:i + 2048] * window, axis=1))
    return np.log(np.maximum(out / window.sum(), 1e-5))


def take_score(prediction, target):
    """Multi-resolution log-magnitude L1 plus 20 ms envelope dB MAE / 20."""
    p, t = np.asarray(prediction, np.float32), np.asarray(target, np.float32)
    if not (np.isfinite(p).all() and np.isfinite(t).all()):
        return float("inf")
    spectral = np.mean([np.mean(np.abs(_spectrum(p, n) - _spectrum(t, n))) for n in (256, 1024, 4096)])
    envelope = np.mean(np.abs(envelope_db(p, floor=1e-4) - envelope_db(t, floor=1e-4)))
    return float(spectral + envelope / 20)


def selection_score(predictions: np.ndarray, targets: np.ndarray) -> float:
    """float32 [N, samples]; mean of per-take scores; lower is better."""
    predictions, targets = np.asarray(predictions), np.asarray(targets)
    require(predictions.ndim == 2 and predictions.shape == targets.shape and len(targets) > 0,
            "expected equal [N, samples] arrays")
    if not (np.isfinite(predictions).all() and np.isfinite(targets).all()):
        return float("inf")
    return float(np.mean([take_score(p, t) for p, t in zip(predictions, targets)]))


def note_levels(x):
    """Level in dB of each note fundamental: float32 [B, samples] -> [B, windows, notes].

    0.75 s Hann windows every 0.25 s; long enough to separate notes 13 Hz apart.
    Differentiable; train.py uses it as a loss.
    """
    hz = 440 * 2 ** ((torch.tensor(NOTES, dtype=torch.float64) - 69) / 12)
    window = torch.hann_window(NOTE_WINDOW, periodic=False, dtype=torch.float64)
    angle = 2 * torch.pi * torch.arange(NOTE_WINDOW, dtype=torch.float64)[:, None] * hz / SR
    basis = torch.cat((angle.cos(), angle.sin()), 1) * window[:, None] * 2 / window.sum()
    parts = x.unfold(-1, NOTE_WINDOW, NOTE_HOP) @ basis.to(x.device, x.dtype)
    power = parts.unflatten(-1, (2, len(NOTES))).square().sum(-2)
    return 10 * torch.log10(power + NOTE_FLOOR ** 2)


def note_error(prediction, target):
    """Mean absolute note level difference in dB for [B, samples] tensors."""
    return (note_levels(prediction) - note_levels(target)).abs().mean()


def eval_noise(frames):
    g = torch.Generator().manual_seed(0)
    return torch.rand((1, frames * FRAME), generator=g, dtype=torch.float32) * 2.0 - 1.0


def predict(model, controls, device="cpu", chunks=None):
    """Audio for [T, C] controls; offline, or streamed when chunk sizes are given."""
    c = torch.from_numpy(np.ascontiguousarray(controls, np.float32))[None].to(device)
    noise = eval_noise(c.shape[1]).to(device)
    with torch.no_grad():
        if chunks is None:
            return model(c, noise)[0][0].cpu().numpy()
        out, state, start, i = [], None, 0, 0
        while start < c.shape[1]:
            end = min(start + chunks[i % len(chunks)], c.shape[1])
            audio, state = model(c[:, start:end], noise[:, start * FRAME:end * FRAME], state)
            out.append(audio[0].cpu().numpy())
            start, i = end, i + 1
    return np.concatenate(out)


def mean_spectrum_baseline(train, length):
    """Stationary noise with the mean train power spectrum and level (train takes only)."""
    n = 4096
    window = np.hanning(n)
    power, square = np.zeros(n // 2 + 1), 0.0
    for take in train:
        x = np.asarray(take.audio, np.float64)
        frames = np.lib.stride_tricks.sliding_window_view(x, n)[::n // 2]
        power += np.mean(np.abs(np.fft.rfft(frames * window, axis=1)) ** 2, axis=0)
        square += np.mean(x * x)
    noise = eval_noise(length // FRAME)[0].numpy().astype(np.float64)
    gain = np.interp(np.fft.rfftfreq(len(noise)), np.fft.rfftfreq(n), np.sqrt(power / len(train)))
    y = np.fft.irfft(np.fft.rfft(noise) * gain, n=len(noise))
    scale = np.sqrt(square / len(train)) / max(float(np.sqrt(np.mean(y * y))), 1e-12)
    return (y * scale).astype(np.float32)


def donor_index(takes, i):
    """First following take (cyclic, sorted order) from a different family."""
    for step in range(1, len(takes)):
        j = (i + step) % len(takes)
        if takes[j].family != takes[i].family:
            return j
    raise ValueError("no donor take from a different family")


def interventions(train, val):
    """name -> list of modified controls, one per val take."""
    mean = np.mean(np.concatenate([t.controls for t in train]), axis=0, dtype=np.float64)
    fixed = np.array([mean[0], float(mean[1] >= 0.5)] + [0.0] * (len(mean) - 2), np.float32)
    out = {
        "time_shifted": [np.roll(t.controls, SHIFT_FRAMES, axis=0) for t in val],
        "fixed": [np.broadcast_to(fixed, t.controls.shape).copy() for t in val],
        "donor": [val[donor_index(val, i)].controls for i in range(len(val))],
    }
    if val[0].controls.shape[1] == 3:  # informative only, not gated
        out["gong_removed"] = [t.controls * np.array([1, 1, 0], np.float32) for t in val]
    return out


def compare_scores(aligned, other, min_gain):
    """Is `aligned` measurably better than `other` (per-take score lists)?"""
    a, b = float(np.mean(aligned)), float(np.mean(other))
    better = int(sum(x < y for x, y in zip(aligned, other)))
    gain = (b - a) / b if np.isfinite(a) and np.isfinite(b) and b > 0 else float("-inf")
    need = int(np.ceil(THRESHOLDS["min_takes_better"] / len(VAL_IDS) * len(aligned) - 1e-9))
    return {"pass": bool(gain >= min_gain and better >= need), "aligned_score": a, "other_score": b,
            "relative_gain": gain, "takes_better": better, "takes_required": need}


def level_gate(predictions, takes):
    rows = []
    for p, take in zip(predictions, takes):
        finite = bool(np.isfinite(p).all())
        level = rms_db(p) if finite else None
        need = max(THRESHOLDS["silence_floor_dbfs"], rms_db(take.audio) - THRESHOLDS["max_level_drop_db"])
        rows.append({"take_id": take.take_id, "finite": finite, "rms_dbfs": level, "required_dbfs": need,
                     "pass": bool(finite and level > THRESHOLDS["silence_floor_dbfs"] and level >= need)})
    return {"pass": all(r["pass"] for r in rows), "takes": rows}


def pause_gate(predictions, takes):
    """Pooled 20 ms frames over all takes."""
    target = np.concatenate([envelope_db(t.audio) for t in takes])
    model = np.concatenate([envelope_db(p) for p in predictions])
    tp = target <= THRESHOLDS["pause_dbfs"]
    mp = model <= THRESHOLDS["pause_dbfs"]
    both = tp & mp
    recall = float(both.sum() / tp.sum()) if tp.any() else None
    false = float((~tp & mp).sum() / (~tp).sum()) if (~tp).any() else None
    passed = bool(both.any() and recall >= THRESHOLDS["min_pause_recall"]
                  and (false is None or false <= THRESHOLDS["max_false_pause"])
                  and np.isfinite(model).all())
    return {"pass": passed, "target_pause_fraction": float(tp.mean()),
            "both_paused_fraction": float(both.mean()), "pause_recall": recall, "false_pause_fraction": false,
            "model_level_on_both_paused_dbfs": float(model[both].mean()) if both.any() else None,
            "target_level_on_both_paused_dbfs": float(target[both].mean()) if both.any() else None}


def bass_gate(predictions, takes):
    """Right note at the right level, pooled over all takes, from 0.5 s on."""
    def levels(arrays):
        audio = torch.from_numpy(np.stack(arrays).astype(np.float32))[:, SR // 2:]
        return torch.cat([note_levels(a[None])[0] for a in audio]).numpy()

    model, target = levels(predictions), levels([t.audio for t in takes])
    audible = THRESHOLDS["bass_audible_db"]
    above = (model[:, 1] > model[:, 0]) & ~(target[:, 1] > target[:, 0])
    swapped = float(np.mean(above & (model[:, 1] > audible)))
    notes = []
    for i, note in enumerate(NOTES):
        heard, either = target[:, i] > audible, np.maximum(model[:, i], target[:, i]) > audible
        error = np.abs(model[:, i] - target[:, i])
        clipped = np.abs(np.maximum(model[:, i], audible) - np.maximum(target[:, i], audible))
        median = float(np.median(error[heard])) if heard.any() else None
        gated = bool(heard.sum() >= THRESHOLDS["bass_min_windows"])
        notes.append({"note": note, "windows": int(heard.sum()), "median_error_db": median, "gated": gated,
                      "median_error_either_audible_db": float(np.median(clipped[either])) if either.any() else None,
                      "pass": not gated or bool(median <= THRESHOLDS["bass_max_median_error_db"])})
    passed = (np.isfinite(model).all() and swapped <= THRESHOLDS["bass_max_swapped"]
              and all(n["pass"] for n in notes))
    return {"pass": bool(passed), "swapped_fraction": swapped, "swapped_fraction_any_level": float(np.mean(above)),
            "target_82_above_69_fraction": float(np.mean(target[:, 1] > target[:, 0])), "notes": notes}


def streaming_gate(model, takes, offline, device):
    """Max |streamed - offline| on CPU, and also on `device` when that is not the CPU."""
    worst = {}
    try:
        for dev in dict.fromkeys(("cpu", device)):
            model.to(dev)
            diffs = []
            for take, audio in zip(takes, offline):
                reference = audio if dev == device else predict(model, take.controls, dev)
                streamed = predict(model, take.controls, dev, STREAM_CHUNKS)
                diffs.append(np.max(np.abs(streamed - reference)) if streamed.shape == reference.shape else np.inf)
            worst[dev] = float(np.max(diffs))
    finally:
        model.to(device)
    passed = all(v <= THRESHOLDS["streaming_max_abs_diff"] for v in worst.values())
    return {"pass": bool(passed), "max_abs_diff": worst, "chunk_frames": list(STREAM_CHUNKS)}


def take_metrics(prediction, take):
    row = {"take_id": take.take_id, "score": take_score(prediction, take.audio)}
    if not np.isfinite(prediction).all():
        return row
    for ms in (20, 50):
        a, b = envelope_db(take.audio, ms), envelope_db(prediction, ms)
        varies = np.std(a) > 1e-10 and np.std(b) > 1e-10
        row[f"corr_{ms}ms"] = float(np.corrcoef(a, b)[0, 1]) if varies else None
        row[f"mae_db_{ms}ms"] = float(np.mean(np.abs(a - b)))
        row[f"range_db_{ms}ms"] = float(np.ptp(b))
        row[f"both_paused_fraction_{ms}ms"] = float(np.mean((a <= -60) & (b <= -60)))
        row[f"constant_mean_baseline_mae_db_{ms}ms"] = float(np.mean(np.abs(a - a.mean())))
    spectrum = np.fft.rfft(np.asarray(prediction, np.float64))
    spectrum[np.fft.rfftfreq(len(prediction), 1 / SR) < 1250] = 0
    row["highpass_1250_dbfs"] = rms_db(np.fft.irfft(spectrum, n=len(prediction)))
    return row


def pilot_comparison(variant, per_take):
    """Descriptive single-take comparison; only the 2ch variant has a counterpart."""
    row = next((r for r in per_take if r["take_id"] == PILOT_2CH["take_id"]), None)
    if variant != "2ch" or row is None:
        return None
    return {"note": "one take, descriptive only, no significance claim", "pilot_sha256": PILOT_2CH["source_sha256"],
            "values": {k: {"pilot": v, "candidate": row.get(k)} for k, v in PILOT_2CH.items()
                       if k not in ("take_id", "source_sha256")}}


def excerpts(takes):
    """Fixed listening windows chosen from 3ch controls only (never from audio)."""
    def movement(c):
        valid = c[:, 1] > 0.5
        return float(np.sum(np.abs(np.diff(c[:, 0])) * (valid[1:] & valid[:-1])))

    rules = [("gong_strikes", lambda c: float(np.sum(c[:, 2]))),
             ("pause_dropout", lambda c: float(np.mean(c[:, 1] < 0.5))),
             ("movement", movement),
             ("sustained_hold", lambda c: 1.0 / (1e-6 + float(np.std(c[:, 0]))) if np.all(c[:, 1] > 0.5) else 0.0)]
    chosen = []
    for name, rule in rules:
        best = None
        for take in sorted(takes, key=lambda t: t.take_id):
            for start in range(0, len(take.controls) - EXCERPT_FRAMES + 1, EXCERPT_STEP):
                if any(e["take_id"] == take.take_id and abs(e["start_frame"] - start) < EXCERPT_FRAMES
                       for e in chosen if e["take_id"] is not None):
                    continue
                value = rule(take.controls[start:start + EXCERPT_FRAMES])
                if value > 0 and (best is None or value > best[0]):
                    best = (value, take.take_id, start)
        chosen.append({"category": name, "take_id": best and best[1], "start_frame": best and best[2],
                       "frames": EXCERPT_FRAMES, "rule_value": best and best[0]})
    return chosen


def evaluate_model(model, train, val, variant, device="cpu"):
    """Return (report, predictions [N, samples]). `val` sorted by take_id."""
    model.to(device).eval()
    predictions = np.stack([predict(model, t.controls, device) for t in val])
    per_take = [take_metrics(p, t) for p, t in zip(predictions, val)]
    scores = [r["score"] for r in per_take]
    gates = {"finite_non_silent": level_gate(predictions, val), "pause": pause_gate(predictions, val)}
    control, ungated = {}, {}
    for name, controls in interventions(train, val).items():
        other = [take_score(predict(model, c, device), t.audio) for c, t in zip(controls, val)]
        result = compare_scores(scores, other, THRESHOLDS["control_min_relative_gain"])
        (ungated if name == "gong_removed" else control)[name] = result
    gates["control_responsiveness"] = {"pass": all(r["pass"] for r in control.values()), "interventions": control}
    gates["bass_notes"] = bass_gate(predictions, val)
    gates["streaming_equals_offline"] = streaming_gate(model, val, predictions, device)
    baseline = mean_spectrum_baseline(train, len(val[0].audio))
    gates["beats_mean_spectrum_baseline"] = compare_scores(
        scores, [take_score(baseline, t.audio) for t in val], THRESHOLDS["baseline_min_relative_gain"])
    report = {"schema": "contact_d_eval_v1", "variant": variant, "device": device,
              "evidence_scope": "synthetic development data, offline; not live, not perceptual, not held-out",
              "passed": all(g["pass"] for g in gates.values()), "gates": gates,
              "selection_score": float(np.mean(scores)), "per_take": per_take, "informative": ungated,
              "pilot_comparison": pilot_comparison(variant, per_take), "thresholds": THRESHOLDS}
    return report, predictions


def jsonable(value):
    """Non-finite floats become null so reports stay strict JSON."""
    if isinstance(value, dict):
        return {k: jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value.item() if isinstance(value, np.generic) else value


def check_out(out, *roots):
    """Refuse existing paths and paths inside a Git checkout or dataset root."""
    out = Path(out)
    require(not out.exists() and not out.is_symlink(), f"output already exists: {out}")
    real = out.resolve()
    for root in (HERE.parents[1], *roots):
        require(not real.is_relative_to(Path(root).resolve()), f"output inside repository or dataset: {out}")
    require(not any((p / ".git").exists() for p in real.parents), f"output inside a Git checkout: {out}")
    return real


def load_checkpoint(path):
    blob = Path(path).read_bytes()
    ckpt = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)
    require(isinstance(ckpt, dict) and ckpt.get("schema") == "contact_d_ckpt_v1", "unsupported checkpoint")
    data = importlib.import_module("data")
    require(ckpt["variant"] in data.CONTROL_NAMES
            and list(ckpt["control_names"]) == list(data.CONTROL_NAMES[ckpt["variant"]]),
            "checkpoint variant/control mismatch")
    model = importlib.import_module("model").ContactModel(**ckpt["model_config"])
    model.load_state_dict(ckpt["state_dict"])
    return model, ckpt, hashlib.sha256(blob).hexdigest()


def run(checkpoint, d1, d2, device="cpu"):
    """Load checkpoint and development data, evaluate; returns a dict of results."""
    model, ckpt, sha = load_checkpoint(checkpoint)
    data = importlib.import_module("data")
    variant = ckpt["variant"]
    train = data.load_dev(d1, d2, variant, "train")
    val = data.load_dev(d1, d2, variant, "val")
    ids = [t.take_id for t in val]
    require(ids == list(VAL_IDS) and len(train) == N_TRAIN, "unexpected development split")
    require(sorted(ckpt["val_take_ids"]) == ids
            and sorted(ckpt["train_take_ids"]) == [t.take_id for t in train], "checkpoint split mismatch")
    report, predictions = evaluate_model(model, train, val, variant, device)
    report["listening_excerpts"] = excerpts(val if variant == "3ch" else data.load_dev(d1, d2, "3ch", "val"))
    report["checkpoint"] = {"sha256": sha, "git_commit": ckpt["git_commit"], "step": ckpt["step"],
                            "seed": ckpt["seed"], "selection_score": ckpt["selection_score"],
                            "training_score": ckpt.get("training_score")}
    return {"report": jsonable(report), "predictions": predictions, "val": val}


def parser(description):
    p = argparse.ArgumentParser(description=description)
    for name in ("checkpoint", "d1", "d2", "out"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    return p


def main(argv=None):
    args = parser(__doc__).parse_args(argv)
    out = check_out(args.out, args.d1, args.d2)
    report = run(args.checkpoint, args.d1, args.d2, args.device)["report"]
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    failed = [k for k, v in report["gates"].items() if not v["pass"]]
    print("ALL GATES PASSED" if not failed else "GATES FAILED: " + ", ".join(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
