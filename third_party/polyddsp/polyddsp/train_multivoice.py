"""Training loop and validation for the multi-voice Sentire DDSP.

Training: random 5 s crops of the v7 train takes, each rendered with the
history preceding it; the first 0.5 s of every crop is rendered but not scored.
Multi-scale spectral loss (linear + log) on mix, continuous and touch stems.

Validation every ``val_every`` steps renders each val take from its start and
scores it with the same code as the oracle baseline (no network: decoder
amplitude 1, Fourier partial weights, no noise, same delays).

Files written to ``--out-dir``:

* ``train_log.csv``    one row per step
* ``val_log.csv``      one row per validation
* ``oracle.json``      oracle metrics on the val takes
* ``ckpt_NNNNNN.pt``   state_dict every ``ckpt_every`` steps; ``best.pt`` (lowest
  validation loss), ``last.pt``
* ``val_renders/``     wav files; ``*_matched.wav`` are scaled to the recording's RMS

If the data folder has a ``phases.json`` (whisperingCanopy), crops and val takes
start with the recording's oscillator and LFO phases; the phases are fixed data.

Stops on any non-finite value, or when validation loss rises 3 checks in a row.
Test takes and the held-out recording are never read.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from polyddsp.data_v7 import (
    SR, attach_oscillators, history_state, list_takes, load_take, read_phases,
    rising_edges)
from polyddsp.model.multivoice import (
    FRAME_HOP, STEMS, FrontendState, SentireMultiVoiceDDSP, stem_losses)

FFT_SIZES = [8192, 4096, 2048, 1024, 512, 256, 128, 64]
WINDOW_S = 5.0
PREROLL_S = 0.5                 # not scored, in crops and in val takes
CONTROLS = ("root_hz", "sensor", "gate")
MAX_VAL_RISES = 3
ONSET_THRESHOLD = 1e-4
ISOLATED_S = 3.7                # perc tail (3.51 s) plus filter ring-out
LOUDNESS_FLOOR_DB = -70.0       # quieter target frames are not scored

TRAIN_FIELDS = ["step", "loss", "loss_mix", "loss_continuous", "loss_touch",
                "grad_norm", "lr", "seconds"]
VAL_FIELDS = ["step", "val_loss", "val_mix", "val_continuous", "val_touch",
              "loudness_corr", "loudness_err_db", "onset_err_ms",
              "onset_abs_err_ms", "onset_count", "onset_missed",
              "pre_onset_db", "pre_onset_db_recorded", "train_loss",
              "val_train_ratio", "best"]


def load_config(path):
    import yaml
    return yaml.safe_load(Path(path).read_text())


def build_model(model_cfg):
    return SentireMultiVoiceDDSP(**model_cfg)


def loss_settings(cfg):
    """(fft_sizes, stem_weights) of a config."""
    spectral = cfg.get("loss", {}).get("spectral", {})
    w = spectral.get("weights", {})
    weights = {"mix": w.get("mix", 1.0),
               "continuous": w.get("continuous_stem", 1.0),
               "touch": w.get("touch_stem", 1.0)}
    return spectral.get("fft_sizes", FFT_SIZES), weights


def load_takes(cfg, split, data_root=None):
    """The takes of one split; val takes are loaded from their first sample."""
    root = data_root or cfg["data_root"]
    if not Path(root).is_dir():
        raise FileNotFoundError(f"data folder {root} not found; give --data-root")
    kw = {"sound": cfg["model"].get("envelope_name", "forestPad"),
          "delays": cfg.get("delays")}
    if split == "val":
        kw["skip_s"] = 0.0
    phases = read_phases(root, kw["sound"])
    if phases is None:
        if kw["sound"] == "whisperingCanopy":
            print(f"WARNING: no phases.json in {root}: the model's LFOs will not be in "
                  "step with the recording", flush=True)
        return [load_take(a, j, **kw) for a, j, _ in list_takes(root, split=split)]
    model, takes = build_model(cfg["model"]), []
    for a, j, _ in list_takes(root, split=split):
        if a.stem not in phases:
            raise ValueError(f"no entry for {a.stem} in {root}/phases.json")
        take = load_take(a, j, phases=phases[a.stem], **kw)
        attach_oscillators(take, model)
        takes.append(take)
    return takes


def make_batch(takes, batch_size, envelope, *, window_s=WINDOW_S, sr=SR,
               device="cpu", rng=random):
    """Returns (controls dict, targets dict, FrontendState), all (B, ...). For
    takes with oscillator tracks the controls also hold ``osc``, see ``render_crops``."""
    n = int(window_s * sr) // FRAME_HOP * FRAME_HOP
    usable = [t for t in takes if len(t["mix"]) >= n]
    if not usable:
        raise ValueError(f"no take is at least {window_s} s long")
    crops, states, osc = [], [], []
    for _ in range(batch_size):
        take = rng.choice(usable)
        start = rng.randint(0, (len(take["mix"]) - n) // FRAME_HOP) * FRAME_HOP
        crops.append({k: take[k][start:start + n] for k in CONTROLS + STEMS})
        states.append(history_state(take, start, envelope))
        if "osc" in take:
            osc.append([x[start // FRAME_HOP] for x in take["osc"]])
    batch = {k: torch.from_numpy(np.stack([c[k] for c in crops])).to(device)
             for k in CONTROLS + STEMS}
    state = FrontendState(*[torch.cat(parts).to(device) for parts in zip(*states)])
    controls = {k: batch[k] for k in CONTROLS}
    if osc:
        controls["osc"] = [torch.stack(parts).to(device) for parts in zip(*osc)]
    return controls, {k: batch[k] for k in STEMS}, state


def render_crops(model, x, state, *, oracle=False):
    """(mix, continuous, touch) of a batch from ``make_batch``."""
    controls = [x[k] for k in CONTROLS]
    if "osc" not in x:
        return model(*controls, state, oracle=oracle)
    return model.stream(*controls, model.aligned_state(state, *x["osc"]), None, oracle)[:3]


# ---------------------------------------------------------------------------
# Evaluation (model and oracle share all of it)
# ---------------------------------------------------------------------------

@torch.no_grad()
def render_take(model, take, device, *, oracle=False, chunk_s=10.0, aligned=True):
    """Render a whole take from its first sample, in chunks with carried state.
    Returns {stem: (n,) tensor}. ``aligned``: start with the recorded phases if the
    take has them; otherwise all oscillators start at phase 0, as in live use."""
    n = len(take["gate"]) // FRAME_HOP * FRAME_HOP
    chunk = int(chunk_s * SR) // FRAME_HOP * FRAME_HOP
    x = {k: torch.from_numpy(take[k][:n]).to(device).unsqueeze(0) for k in CONTROLS}
    state = model.initial_stream_state(1, torch.device(device))
    if aligned and "osc" in take:
        state = model.aligned_state(
            state.frontend, *[v[:1].to(device) for v in take["osc"]])
    parts = []
    for i in range(0, n, chunk):
        *audio, state = model.stream(
            *[x[k][:, i:i + chunk] for k in CONTROLS], state, None, oracle)
        parts.append(audio)
    return {k: torch.cat([p[j] for p in parts], dim=1)[0] for j, k in enumerate(STEMS)}


def loudness_db(x, win=960, hop=FRAME_HOP):
    """RMS in dB at 250 frames per second (20 ms window)."""
    power = x.unfold(0, win, hop).pow(2).mean(dim=-1)
    return 10.0 * torch.log10(power + 1e-12)


def _first_above(x, threshold=ONSET_THRESHOLD):
    hit = np.flatnonzero(np.abs(x) > threshold)
    return int(hit[0]) if len(hit) else None


def _db(x):
    return float(10 * np.log10(np.mean(np.square(x, dtype=np.float64)) + 1e-12))


def touch_onsets(gate, pred, target, *, skip=0):
    """Onset timing of touches that start in silence (no tail still ringing).
    Returns a list of dicts; ``err_ms`` is None if the model stayed silent."""
    before = int(0.004 * SR)
    search = int(0.1 * SR)
    out, previous = [], None
    for e in rising_edges(gate):
        isolated = previous is None or e - previous > ISOLATED_S * SR
        previous = e
        if not isolated or e < max(skip, before) or e + search > len(target):
            continue
        t = _first_above(target[e - before:e + search])
        if t is None or t < before:        # silent, or not silent before the edge
            continue
        onset = e - before + t
        p = _first_above(pred[e - before:e + search])
        out.append({
            "err_ms": None if p is None else (p - t) * 1000.0 / SR,
            "pre_db": _db(pred[onset - before:onset]),
            "pre_db_recorded": _db(target[onset - before:onset])})
    return out


def _write_wav(path, audio):
    import soundfile as sf
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.clip(audio, -1.0, 1.0), SR, subtype="PCM_16")


@torch.no_grad()
def evaluate(model, takes, *, device, fft_sizes, stem_weights, oracle=False,
             render_dir=None, recorded_dir=None, on_render=None):
    """Metrics averaged over ``takes`` (loaded with ``skip_s=0``).
    ``on_render(take, {stem: numpy array})`` receives the audio that was scored."""
    was_training = model.training
    model.eval()
    skip = int(PREROLL_S * SR)
    losses = {k: [] for k in STEMS}
    corr, err, onsets = [], [], []
    for take in takes:
        dev = torch.device(device)
        with torch.random.fork_rng(devices=[] if dev.type != "cuda" else [
                torch.cuda.current_device() if dev.index is None else dev.index]):
            torch.manual_seed(0)                      # same noise every check
            pred = render_take(model, take, device, oracle=oracle)
        n = len(pred["mix"])
        tgt = {k: torch.from_numpy(take[k][:n]).to(device) for k in STEMS}
        per = stem_losses([pred[k][None] for k in STEMS],
                          {k: v[None] for k, v in tgt.items()},
                          fft_sizes=fft_sizes, skip=skip)
        for k in STEMS:
            losses[k].append(float(per[k]))
        a, b = loudness_db(pred["mix"][skip:]), loudness_db(tgt["mix"][skip:])
        keep = b > LOUDNESS_FLOOR_DB
        a, b = a[keep], b[keep]
        corr.append(float(torch.corrcoef(torch.stack([a, b]))[0, 1]))
        err.append(float((a - b).abs().median()))
        pred_np = {k: v.cpu().numpy() for k, v in pred.items()}
        if on_render is not None:
            on_render(take, pred_np)
        onsets += touch_onsets(take["gate"][:n], pred_np["touch"], take["touch"][:n],
                               skip=skip)
        if render_dir is not None:
            name = Path(take["path"]).stem
            rec = take["mix_recorded"][:n]
            if recorded_dir is not None and not (recorded_dir / f"{name}_recorded.wav").exists():
                _write_wav(recorded_dir / f"{name}_recorded.wav", rec)
            mix = pred_np["mix"]
            gain = math.sqrt(float(np.mean(rec[skip:] ** 2)) /
                             (float(np.mean(mix[skip:] ** 2)) + 1e-20))
            tag = "oracle" if oracle else "model"
            _write_wav(render_dir / f"{name}_{tag}.wav", mix)
            _write_wav(render_dir / f"{name}_{tag}_matched.wav", mix * min(gain, 1000.0))
    model.train(was_training)

    timed = [o["err_ms"] for o in onsets if o["err_ms"] is not None]
    mean = lambda v: float(np.mean(v))
    median = lambda v: float(np.median(v)) if v else float("nan")
    out = {f"val_{k}": mean(losses[k]) for k in STEMS}
    out["val_loss"] = sum(stem_weights.get(k, 1.0) * out[f"val_{k}"] for k in STEMS)
    out.update({
        "loudness_corr": mean(corr), "loudness_err_db": mean(err),
        "onset_err_ms": median(timed),
        "onset_abs_err_ms": median([abs(v) for v in timed]),
        "onset_count": len(onsets), "onset_missed": len(onsets) - len(timed),
        "pre_onset_db": median([o["pre_db"] for o in onsets]),
        "pre_onset_db_recorded": median([o["pre_db_recorded"] for o in onsets])})
    return out


def save_checkpoint(model, path):
    """state_dict only, CPU tensors (loads with torch 2.3.1)."""
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, path)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(cfg_path, *, steps, out_dir, batch_size=4, device=None, seed=0,
          val_every=None, ckpt_every=None, data_root=None):
    cfg = load_config(cfg_path)
    random.seed(seed)
    torch.manual_seed(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    val_every = val_every or cfg.get("val_every", 1000)
    ckpt_every = ckpt_every or cfg.get("ckpt_every", 1000)
    warmup = cfg.get("warmup_steps", 500)
    base_lr = float(cfg.get("lr", 3e-4))
    preroll = int(PREROLL_S * SR)
    fft_sizes, stem_weights = loss_settings(cfg)

    out_dir = Path(out_dir)
    if (out_dir / "train_log.csv").exists():
        raise FileExistsError(f"{out_dir} already holds a run; choose a new --out-dir")
    out_dir.mkdir(parents=True, exist_ok=True)
    renders = out_dir / "val_renders"

    takes = load_takes(cfg, "train", data_root)
    val_takes = load_takes(cfg, "val", data_root)
    if not takes or not val_takes:
        raise RuntimeError(f"need train and val takes in {data_root or cfg['data_root']}")
    print(f"{len(takes)} train takes, {len(val_takes)} val takes", flush=True)

    model = build_model(cfg["model"])
    envelope = build_model(cfg["model"]).envelope      # CPU copy for history
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=base_lr)
    eval_kw = dict(device=device, fft_sizes=fft_sizes, stem_weights=stem_weights)

    oracle = evaluate(model, val_takes, oracle=True, render_dir=renders / "oracle",
                      recorded_dir=renders, **eval_kw)
    (out_dir / "oracle.json").write_text(json.dumps(oracle, indent=2))
    print("oracle " + _summary(oracle), flush=True)

    train_file = open(out_dir / "train_log.csv", "w", newline="")
    val_file = open(out_dir / "val_log.csv", "w", newline="")
    train_log = csv.DictWriter(train_file, TRAIN_FIELDS)
    val_log = csv.DictWriter(val_file, VAL_FIELDS)
    train_log.writeheader()
    val_log.writeheader()
    train_file.flush()
    val_file.flush()

    best, previous, rises, since_check = math.inf, math.inf, 0, []
    history, checks = [], []
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    for step in range(1, steps + 1):
        t0 = time.perf_counter()
        lr = base_lr * min(1.0, step / warmup) if warmup else base_lr
        for group in opt.param_groups:
            group["lr"] = lr
        x, tgt, state = make_batch(takes, batch_size, envelope, device=device)
        opt.zero_grad()
        pred = render_crops(model, x, state)
        per = stem_losses(pred, tgt, fft_sizes=fft_sizes, skip=preroll)
        loss = sum(stem_weights[k] * per[k] for k in STEMS)
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step}")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), cfg.get("grad_clip", 3.0), error_if_nonfinite=True)
        opt.step()
        value = float(loss.detach())
        row = {"step": step, "loss": value, "grad_norm": float(norm), "lr": lr,
               **{f"loss_{k}": float(per[k].detach()) for k in STEMS},
               "seconds": time.perf_counter() - t0}
        train_log.writerow(row)
        train_file.flush()
        history.append(row)
        since_check.append(value)
        if step == 1 or step % 50 == 0:
            print(f"step {step} loss {value:.4f} grad {float(norm):.2f} "
                  f"lr {lr:.2e} {row['seconds']:.3f}s", flush=True)

        if step % ckpt_every == 0:
            save_checkpoint(model, out_dir / f"ckpt_{step:06d}.pt")
        if step % val_every and step != steps:
            continue

        m = evaluate(model, val_takes, render_dir=renders / f"step_{step:06d}",
                     recorded_dir=renders, **eval_kw)
        if not all(math.isfinite(m[k]) for k in ("val_loss", "loudness_corr",
                                                  "loudness_err_db")):
            raise RuntimeError(f"non-finite validation at step {step}: {m}")
        m["step"] = step
        m["train_loss"] = float(np.mean(since_check[-100:]))     # recent steps only
        m["val_train_ratio"] = m["val_loss"] / m["train_loss"]
        m["best"] = int(m["val_loss"] < best)
        since_check = []
        if m["best"]:
            best = m["val_loss"]
            save_checkpoint(model, out_dir / "best.pt")
        val_log.writerow(m)
        val_file.flush()
        checks.append(m)
        rises = rises + 1 if m["val_loss"] > previous else 0
        previous = m["val_loss"]
        print(f"val step {step} " + _summary(m) +
              f" val/train {m['val_train_ratio']:.2f}"
              f" (oracle {oracle['val_loss']:.3f})", flush=True)
        if rises >= MAX_VAL_RISES:
            print(f"STOP: validation loss rose {rises} checks in a row", flush=True)
            break

    save_checkpoint(model, out_dir / "last.pt")
    train_file.close()
    val_file.close()
    if device.startswith("cuda"):
        print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB "
              f"(reserved {torch.cuda.max_memory_reserved() / 2**30:.2f} GiB)")
    return history, checks, oracle


def _summary(m):
    return (f"loss {m['val_loss']:.3f} (mix {m['val_mix']:.3f} cont "
            f"{m['val_continuous']:.3f} touch {m['val_touch']:.3f}) loudness r "
            f"{m['loudness_corr']:.3f} err {m['loudness_err_db']:.2f} dB, onset "
            f"{m['onset_err_ms']:+.3f} ms (abs {m['onset_abs_err_ms']:.3f}, n "
            f"{m['onset_count']}, missed {m['onset_missed']}) pre-onset "
            f"{m['pre_onset_db']:.1f} dB (rec {m['pre_onset_db_recorded']:.1f})")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/multivoice/forestPad.yaml")
    p.add_argument("--data-root", default=None,
                   help="recording folder; overrides data_root of the config")
    p.add_argument("--device", default=None, help="default: cuda if available")
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--val-every", type=int, default=None)
    p.add_argument("--ckpt-every", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    train(args.config, steps=args.steps, batch_size=args.batch_size,
          out_dir=args.out_dir, val_every=args.val_every,
          ckpt_every=args.ckpt_every, seed=args.seed,
          data_root=args.data_root, device=args.device)


if __name__ == "__main__":
    main()
