#!/usr/bin/env python3
"""Bounded trainer for one participant voice (docs/contact_d/preregistration_voices.md).

Fits on whole 20 s train takes with state=None (take start). The loss is the one
of train.py, applied to each stereo channel. best.pt is the minimum of
voice_evaluate.selection_score over the val takes. No fitted normalization.
"""
import argparse
import csv
import math
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # sibling modules
import train as shared  # noqa: E402  (sets CUBLAS_WORKSPACE_CONFIG before CUDA starts)
import numpy as np  # noqa: E402
import torch  # noqa: E402

import evaluate as ev  # noqa: E402
import voice_data as vd  # noqa: E402
import voice_evaluate as vev  # noqa: E402
from voice_model import VoiceModel  # noqa: E402

SEED = shared.SEED
CONFIG = HERE.parents[1] / "configs/contact_d_voices.yaml"


def validate(model, val, device):
    model.eval()
    predictions = np.stack([vev.predict(model, t.controls, device) for t in val])
    return vev.selection_score(predictions, np.stack([t.audio for t in val]))


def fit(train, val, voice, out, config, device="cpu", overfit=False, start=None):
    """Train into the existing empty directory `out`; returns the run record.

    `overfit` repeats one fixed batch and writes no checkpoint.
    """
    start = time.monotonic() if start is None else start
    out = Path(out)
    shared.seed_everything()
    model = VoiceModel(voice, **config["model"]).to(device)
    controls = torch.from_numpy(np.stack([t.controls for t in train])).to(device)
    audio = torch.from_numpy(np.stack([t.audio for t in train])).to(device)
    max_steps = config["overfit_steps"] if overfit else config["max_steps"]
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
    ratio = config["lr_final"] / config["lr"]
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda i: ratio + (1 - ratio) * 0.5 * (1 + math.cos(math.pi * min(i / max_steps, 1))))
    sampler = shared.batches(len(train), config["batch_size"], torch.Generator().manual_seed(SEED))
    fixed = next(sampler) if overfit else None
    noise = ev.eval_noise(controls.shape[1]).to(device)  # unused by the model, contract input

    record = dict(schema="contact_d_voice_run_v1", voice=voice, mode="overfit_one_batch" if overfit else "train",
                  config=config, model_config=model.config, seed=SEED, device=device,
                  torch_version=torch.__version__, git_commit=shared.git("rev-parse", "HEAD"),
                  git_dirty=bool(shared.git("status", "--porcelain", "--untracked-files=no")),
                  train_take_ids=[t.take_id for t in train], val_take_ids=[t.take_id for t in val],
                  stop_reason="running", step=0, best_step=None, best_score=None)

    def write_record():
        (out / "run.json").write_text(json.dumps(ev.jsonable(record), indent=2, allow_nan=False))

    def checkpoint(step, score):
        return dict(schema=vev.SCHEMA, voice=voice, control_names=list(vd.CONTROL_NAMES),
                    model_config=model.config,
                    state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()},
                    step=step, seed=SEED, git_commit=record["git_commit"], selection_score=score,
                    train_take_ids=record["train_take_ids"], val_take_ids=record["val_take_ids"])

    write_record()
    step, losses, margin = 0, [], 0.0
    try:
        with open(out / "train_log.csv", "x", newline="") as stream:
            log = csv.DictWriter(stream, shared.LOG_FIELDS)
            log.writeheader()
            stop = None
            while stop is None:
                began = time.monotonic()
                index = fixed or next(sampler)
                model.train()
                optimizer.zero_grad(set_to_none=True)
                prediction, _ = model(controls[index], noise.expand(len(index), -1))
                # Both channels count equally: flatten [B, 2, S] to [2B, S].
                spectral, envelope = shared.loss_terms(prediction.flatten(0, 1), audio[index].flatten(0, 1))
                loss = spectral + envelope / 20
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
                now = time.monotonic()
                # Leave room for one more step and the closing validation.
                if step >= max_steps:
                    stop = "max_steps"
                elif now - start + (now - began) + margin >= config["max_hours"] * 3600:
                    stop = "max_wall_clock"
                score = None
                if not overfit and (stop or step % config["val_every"] == 0 or step == 1):
                    began = time.monotonic()
                    score = validate(model, val, device)
                    margin = 2 * (time.monotonic() - began)
                    if not math.isfinite(score):
                        record["stop_reason"] = "nonfinite_validation"
                        raise FloatingPointError(f"non-finite validation output at step {step}")
                    shared.save(out / "last.pt", checkpoint(step, score))
                    if record["best_score"] is None or score < record["best_score"]:
                        record.update(best_step=step, best_score=score)
                        shared.save(out / "best.pt", checkpoint(step, score))
                    record["step"] = step
                    write_record()
                    print(f"step {step} loss {value:.4f} val {score:.4f}", flush=True)
                log.writerow(dict(step=step, loss=value, spectral=spectral.item(),
                                  envelope_db=envelope.item(), grad_norm=norm, lr=lr,
                                  elapsed_s=round(time.monotonic() - start, 3), val_score=score))
                stream.flush()
        record["stop_reason"] = stop
        if overfit:
            record.update(initial_loss=losses[0], final_loss=losses[-1],
                          loss_decreased=losses[-1] < losses[0])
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
    parser.add_argument("--voice", required=True, type=int, choices=(0, 1))
    parser.add_argument("--config", default=CONFIG, type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                        choices=("cpu", "cuda"))
    parser.add_argument("--overfit-one-batch", action="store_true")
    args = parser.parse_args(argv)
    config = shared.load_config(args.config)
    out = ev.check_out(args.out, args.d1, args.d2)
    train = vd.load_voice(args.d1, args.d2, args.voice, "train")
    val = [] if args.overfit_one_batch else vd.load_voice(args.d1, args.d2, args.voice, "val")
    out.mkdir(parents=True)
    try:
        record = fit(train, val, args.voice, out, config, args.device, args.overfit_one_batch, start)
    except FloatingPointError as error:
        print(f"ABORT: {error}", file=sys.stderr)
        return 2
    if args.overfit_one_batch:
        print(f"overfit one batch: loss {record['initial_loss']:.4f} -> {record['final_loss']:.4f} "
              f"in {record['step']} steps")
        return 0 if record["loss_decreased"] else 1
    print(f"stopped: {record['stop_reason']} at step {record['step']}; "
          f"best {record['best_score']:.4f} at step {record['best_step']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
