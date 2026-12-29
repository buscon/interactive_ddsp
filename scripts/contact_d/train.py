#!/usr/bin/env python3
"""Contact D bounded trainer (docs/contact_d/INTERFACE.md, section 6).

Fits on whole 20 s train takes with state=None (take start), so no warm-up is
needed. The loss is the preregistered score of evaluate.py made differentiable:
log-magnitude STFT L1 (256, 1024, 4096) plus 20 ms RMS envelope dB L1 / 20, with
the same floors applied softly so that a too-quiet output keeps a gradient, plus
the weighted note level error (preregistration.md, Deviation 2).
best.pt is the minimum over the val takes of the training score: selection_score
plus the same weighted note level error.
"""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # before CUDA starts

import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # sibling data.py / model.py / evaluate.py
import data  # noqa: E402
import evaluate as ev  # noqa: E402
from model import ContactModel  # noqa: E402

SEED = 0
MAX_STEPS, MAX_HOURS = 50000, 6.0
CONFIG = HERE.parents[1] / "configs/contact_d.yaml"
KEYS = ("max_steps", "max_hours", "batch_size", "lr", "lr_final", "grad_clip",
        "val_every", "overfit_steps", "model")
STFT_SIZES = (256, 1024, 4096)
STFT_FLOOR, ENVELOPE_FLOOR = 1e-5, 1e-4  # evaluate.take_score
LOG_FIELDS = ("step", "loss", "spectral", "envelope_db", "grad_norm", "lr", "elapsed_s", "val_score",
              "note_db", "val_note_db", "val_training_score")


def load_config(path):
    config = yaml.safe_load(Path(path).read_text())
    if not isinstance(config, dict) or set(config) != set(KEYS):
        raise ValueError(f"config must have exactly the keys {', '.join(KEYS)}")
    for key in ("max_steps", "batch_size", "val_every", "overfit_steps"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    for key in ("max_hours", "lr", "lr_final", "grad_clip"):
        if type(config[key]) not in (int, float) or not 0 < config[key] < math.inf:
            raise ValueError(f"{key} must be a positive number")
    if max(config["max_steps"], config["overfit_steps"]) > MAX_STEPS or config["max_hours"] > MAX_HOURS:
        raise ValueError(f"bounds: at most {MAX_STEPS} steps and {MAX_HOURS} h")
    if not isinstance(config["model"], dict):
        raise ValueError("model must be a mapping")
    return config


def loss_terms(prediction, target):
    """(spectral, envelope dB MAE) for [B, samples]; score = spectral + envelope / 20."""
    spectral = 0.0
    for n in STFT_SIZES:
        window = torch.hann_window(n, periodic=False, device=prediction.device)  # np.hanning

        def log_magnitude(x):
            spectrum = torch.view_as_real(torch.fft.rfft(x.unfold(-1, n, n // 4) * window))
            power = spectrum.square().sum(-1) / window.sum() ** 2
            return 0.5 * torch.log(power + STFT_FLOOR ** 2)

        spectral = spectral + (log_magnitude(prediction) - log_magnitude(target)).abs().mean()
    size = data.SAMPLE_RATE // 50

    def envelope(x):
        frames = x[:, :x.shape[1] // size * size].reshape(x.shape[0], -1, size)
        return 10 * torch.log10(frames.square().mean(-1) + ENVELOPE_FLOOR ** 2)

    return spectral / len(STFT_SIZES), (envelope(prediction) - envelope(target)).abs().mean()


def seed_everything():
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def batches(count, size, generator):
    """Endless batches of take indices, reshuffled every epoch; the last one may be short."""
    while True:
        order = torch.randperm(count, generator=generator).tolist()
        for i in range(0, count, size):
            yield order[i:i + size]


def validate(model, val, device):
    """(selection_score, note level error in dB)"""
    model.eval()
    predictions = np.stack([ev.predict(model, t.controls, device) for t in val])
    targets = np.stack([t.audio for t in val])
    note = ev.note_error(torch.from_numpy(predictions), torch.from_numpy(targets)).item()
    return ev.selection_score(predictions, targets), note


def git(*args):
    return subprocess.run(["git", "-C", str(HERE), *args], check=True,
                          capture_output=True, text=True).stdout.strip()


def save(path, payload):
    torch.save(payload, f"{path}.tmp")
    os.replace(f"{path}.tmp", path)


def fit(train, val, variant, out, config, device="cpu", overfit=False, start=None):
    """Train into the existing empty directory `out`; returns the run record.

    `overfit` repeats one fixed batch with fixed noise and writes no checkpoint.
    """
    start = time.monotonic() if start is None else start
    out = Path(out)
    seed_everything()
    model = ContactModel(len(data.CONTROL_NAMES[variant]), **config["model"]).to(device)
    controls = torch.from_numpy(np.stack([t.controls for t in train])).to(device)
    audio = torch.from_numpy(np.stack([t.audio for t in train])).to(device)
    max_steps = config["overfit_steps"] if overfit else config["max_steps"]
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
    ratio = config["lr_final"] / config["lr"]
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda i: ratio + (1 - ratio) * 0.5 * (1 + math.cos(math.pi * min(i / max_steps, 1))))
    order = torch.Generator().manual_seed(SEED)
    noise_source = torch.Generator().manual_seed(SEED + 1)  # not the seed-0 eval noise
    sampler = batches(len(train), config["batch_size"], order)
    fixed = None
    if overfit:
        index = next(sampler)
        fixed = index, torch.rand((len(index), audio.shape[1]), generator=noise_source) * 2 - 1

    record = dict(schema="contact_d_run_v1", variant=variant, mode="overfit_one_batch" if overfit else "train",
                  config=config, model_config=model.config, seed=SEED, device=device,
                  torch_version=torch.__version__, git_commit=git("rev-parse", "HEAD"),
                  git_dirty=bool(git("status", "--porcelain", "--untracked-files=no")),
                  train_take_ids=[t.take_id for t in train], val_take_ids=[t.take_id for t in val],
                  note_weight=ev.NOTE_WEIGHT, stop_reason="running", step=0, best_step=None,
                  best_score=None, best_training_score=None, best_note_db=None)

    def write_record():
        (out / "run.json").write_text(json.dumps(ev.jsonable(record), indent=2, allow_nan=False))

    def checkpoint(step, score, total):
        return dict(schema="contact_d_ckpt_v1", variant=variant,
                    control_names=list(data.CONTROL_NAMES[variant]), model_config=model.config,
                    state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()},
                    step=step, seed=SEED, git_commit=record["git_commit"], selection_score=score,
                    training_score=total,
                    train_take_ids=record["train_take_ids"], val_take_ids=record["val_take_ids"])

    write_record()
    step, losses, notes, margin = 0, [], [], 0.0
    try:
        with open(out / "train_log.csv", "x", newline="") as stream:
            log = csv.DictWriter(stream, LOG_FIELDS)
            log.writeheader()
            stop = None
            while stop is None:
                began = time.monotonic()
                index, noise = fixed or (next(sampler), None)
                if noise is None:
                    noise = torch.rand((len(index), audio.shape[1]), generator=noise_source) * 2 - 1
                model.train()  # validation leaves eval mode; cuDNN backward needs train
                optimizer.zero_grad(set_to_none=True)
                prediction, _ = model(controls[index], noise.to(device))
                spectral, envelope = loss_terms(prediction, audio[index])
                note = ev.note_error(prediction, audio[index])
                loss = spectral + envelope / 20 + ev.NOTE_WEIGHT * note / 20
                value = loss.item()
                if not math.isfinite(value):
                    record["stop_reason"] = "nonfinite_loss"
                    raise FloatingPointError(f"non-finite loss at step {step + 1}")
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config["grad_clip"]).item()
                if not math.isfinite(norm):
                    record["stop_reason"] = "nonfinite_gradient"
                    raise FloatingPointError(f"non-finite gradient at step {step + 1}")
                lr = optimizer.param_groups[0]["lr"]
                optimizer.step()
                schedule.step()
                step += 1
                losses.append(value)
                notes.append(note.item())
                now = time.monotonic()
                # Leave room for one more step and the closing validation.
                if step >= max_steps:
                    stop = "max_steps"
                elif now - start + (now - began) + margin >= config["max_hours"] * 3600:
                    stop = "max_wall_clock"
                score = val_note = total = None
                if not overfit and (stop or step % config["val_every"] == 0 or step == 1):
                    began = time.monotonic()
                    score, val_note = validate(model, val, device)
                    total = score + ev.NOTE_WEIGHT * val_note / 20
                    margin = 2 * (time.monotonic() - began)
                    if not math.isfinite(total):
                        record["stop_reason"] = "nonfinite_validation"
                        raise FloatingPointError(f"non-finite validation output at step {step}")
                    save(out / "last.pt", checkpoint(step, score, total))
                    if record["best_training_score"] is None or total < record["best_training_score"]:
                        record.update(best_step=step, best_score=score, best_training_score=total,
                                      best_note_db=val_note)
                        save(out / "best.pt", checkpoint(step, score, total))
                    record["step"] = step
                    write_record()
                    print(f"step {step} loss {value:.4f} val {score:.4f} note {val_note:.2f} dB", flush=True)
                log.writerow(dict(step=step, loss=value, spectral=spectral.item(),
                                  envelope_db=envelope.item(), grad_norm=norm, lr=lr,
                                  elapsed_s=round(time.monotonic() - start, 3), val_score=score,
                                  note_db=notes[-1], val_note_db=val_note, val_training_score=total))
                stream.flush()
        record["stop_reason"] = stop
        if overfit:
            record.update(initial_loss=losses[0], final_loss=losses[-1],
                          loss_decreased=losses[-1] < losses[0],
                          initial_note_db=notes[0], final_note_db=notes[-1])
    except BaseException as error:
        if record["stop_reason"] == "running":
            record["stop_reason"] = f"error: {type(error).__name__}"
        raise
    finally:
        record.update(step=step, elapsed_s=time.monotonic() - start)
        write_record()
    return record


def main(argv=None):
    start = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("d1", "d2", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--variant", required=True, choices=tuple(data.CONTROL_NAMES))
    parser.add_argument("--config", default=CONFIG, type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                        choices=("cpu", "cuda"))
    parser.add_argument("--overfit-one-batch", action="store_true")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    out = ev.check_out(args.out, args.d1, args.d2)
    train = data.load_dev(args.d1, args.d2, args.variant, "train")
    val = [] if args.overfit_one_batch else data.load_dev(args.d1, args.d2, args.variant, "val")
    out.mkdir(parents=True)
    try:
        record = fit(train, val, args.variant, out, config, args.device, args.overfit_one_batch, start)
    except FloatingPointError as error:
        print(f"ABORT: {error}", file=sys.stderr)
        return 2
    if args.overfit_one_batch:
        print(f"overfit one batch: loss {record['initial_loss']:.4f} -> {record['final_loss']:.4f} "
              f"in {record['step']} steps; note error {record['initial_note_db']:.2f} -> "
              f"{record['final_note_db']:.2f} dB")
        return 0 if record["loss_decreased"] else 1
    print(f"stopped: {record['stop_reason']} at step {record['step']}; "
          f"best {record['best_training_score']:.4f} at step {record['best_step']} "
          f"(selection score {record['best_score']:.4f}, note error {record['best_note_db']:.2f} dB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
