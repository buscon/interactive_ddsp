import csv
from dataclasses import dataclass
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

SCRIPT = Path(__file__).parents[2] / "scripts/contact_d/train.py"
spec = importlib.util.spec_from_file_location("contact_train", SCRIPT)
tr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tr)

T = 100
SMALL = dict(hidden=16, noise_bands=17)


@pytest.fixture(autouse=True)
def restore_determinism():
    yield
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.deterministic = False


@dataclass(frozen=True)
class Take:
    take_id: str
    controls: np.ndarray
    audio: np.ndarray


def take(i):
    """Tone while tracked, digital silence otherwise."""
    controls = np.zeros((T, 2), np.float32)
    controls[:T // 2, 0], controls[:T // 2, 1] = 0.5, 1
    audio = 0.2 * np.sin(2 * np.pi * 440 * np.arange(T * 480) / 48000)
    audio[T // 2 * 480:] = 0
    return Take(f"fake{i:02}", controls, audio.astype(np.float32))


def config(**changes):
    return {**tr.load_config(tr.CONFIG), "batch_size": 2, "max_steps": 4, "val_every": 2,
            "overfit_steps": 15, "lr": 0.01, "model": SMALL, **changes}


def run(tmp_path, monkeypatch, *extra, **changes):
    splits = {"train": [take(i) for i in range(3)], "val": [take(i) for i in range(3, 5)]}
    monkeypatch.setattr(tr.data, "load_dev", lambda d1, d2, variant, split: splits[split])
    path, out = tmp_path / "config.yaml", tmp_path / "out"
    path.write_text(yaml.safe_dump(config(**changes)))
    code = tr.main(["--d1", str(tmp_path / "d1"), "--d2", str(tmp_path / "d2"), "--variant", "2ch",
                    "--out", str(out), "--config", str(path), "--device", "cpu", *extra])
    return code, out


def rows(out):
    with open(out / "train_log.csv") as stream:
        return list(csv.DictReader(stream))


def test_loss_matches_score_and_keeps_gradient_in_silence():
    rng = np.random.default_rng(0)
    target = take(0).audio
    prediction = (target + 0.01 * rng.standard_normal(len(target))).astype(np.float32)
    spectral, envelope = tr.loss_terms(torch.from_numpy(prediction)[None], torch.from_numpy(target)[None])
    assert float(spectral + envelope / 20) == pytest.approx(tr.ev.take_score(prediction, target), rel=0.05)
    quiet = torch.full((1, len(target)), 1e-7, requires_grad=True)  # below both floors
    spectral, envelope = tr.loss_terms(quiet, torch.from_numpy(target)[None])
    (spectral + envelope / 20).backward()
    assert torch.isfinite(quiet.grad).all() and quiet.grad.abs().sum() > 0


def test_note_error_sees_a_wrong_bass_note():
    t = torch.arange(96000, dtype=torch.float64) / 48000
    low, high = (0.05 * torch.sin(2 * torch.pi * hz * t).float()[None] for hz in (69.2957, 82.4069))
    levels = tr.ev.note_levels(low)
    assert levels[..., 0].numpy() == pytest.approx(-26.02, abs=0.05) and (levels[..., 1:] < -59).all()
    assert tr.ev.note_error(low, low) == 0
    spectral, envelope = tr.loss_terms(high, low)
    assert tr.ev.NOTE_WEIGHT * tr.ev.note_error(high, low) / 20 > spectral + envelope / 20
    quiet = torch.full((1, 96000), 1e-7, requires_grad=True)
    tr.ev.note_error(quiet, low).backward()
    assert torch.isfinite(quiet.grad).all() and quiet.grad.abs().sum() > 0


def test_train_outputs_and_checkpoints(tmp_path, monkeypatch):
    code, out = run(tmp_path, monkeypatch)
    assert code == 0
    record = json.loads((out / "run.json").read_text())
    assert record["stop_reason"] == "max_steps" and record["step"] == 4 and len(record["git_commit"]) == 40
    assert record["train_take_ids"] == ["fake00", "fake01", "fake02"]
    log = rows(out)
    assert [r["step"] for r in log] == ["1", "2", "3", "4"]
    scores = {int(r["step"]): float(r["val_score"]) for r in log if r["val_score"]}
    assert sorted(scores) == [1, 2, 4]
    totals = {int(r["step"]): float(r["val_training_score"]) for r in log if r["val_score"]}
    assert record["best_training_score"] == min(totals.values()) == totals[record["best_step"]]
    assert record["best_score"] == scores[record["best_step"]]
    for name, step in (("best.pt", record["best_step"]), ("last.pt", 4)):
        model, ckpt, _ = tr.ev.load_checkpoint(out / name)  # weights_only
        assert ckpt["step"] == step and ckpt["selection_score"] == scores[step]
        assert ckpt["training_score"] == totals[step]
        assert ckpt["val_take_ids"] == ["fake03", "fake04"] and ckpt["control_names"] == ["proximity", "valid"]
        # the stored score is reproducible from the stored weights
        score, note = tr.validate(model, [take(3), take(4)], "cpu")
        assert score == pytest.approx(scores[step], abs=1e-6)
        assert score + tr.ev.NOTE_WEIGHT * note / 20 == pytest.approx(totals[step], abs=1e-6)


def test_wall_clock_bound(tmp_path, monkeypatch):
    code, out = run(tmp_path, monkeypatch, max_hours=1e-9)
    record = json.loads((out / "run.json").read_text())
    assert code == 0 and record["stop_reason"] == "max_wall_clock" and record["step"] == 1
    assert (out / "best.pt").exists() and (out / "last.pt").exists()


def test_overfit_one_batch(tmp_path, monkeypatch, capsys):
    code, out = run(tmp_path, monkeypatch, "--overfit-one-batch")
    record = json.loads((out / "run.json").read_text())
    assert code == 0 and record["final_loss"] < record["initial_loss"] and record["step"] == 15
    assert "overfit one batch: loss" in capsys.readouterr().out
    assert not list(out.glob("*.pt"))


def test_nonfinite_loss_aborts(tmp_path, monkeypatch):
    nan = torch.tensor(float("nan"))
    monkeypatch.setattr(tr, "loss_terms", lambda p, t: (p.sum() * nan, nan))
    code, out = run(tmp_path, monkeypatch)
    assert code != 0 and json.loads((out / "run.json").read_text())["stop_reason"] == "nonfinite_loss"
    assert not list(out.glob("*.pt"))


def test_refuses_bad_out_and_bounds(tmp_path, monkeypatch):
    (tmp_path / "out").mkdir()
    with pytest.raises(ValueError, match="exists"):
        run(tmp_path, monkeypatch)
    for root in (SCRIPT.parents[2] / "never_created", tmp_path / "d1" / "x"):
        with pytest.raises(ValueError, match="inside"):
            tr.main(["--d1", str(tmp_path / "d1"), "--d2", str(tmp_path / "d2"),
                     "--variant", "2ch", "--out", str(root)])
    for bad in ({"max_steps": 50001}, {"max_hours": 6.1}, {"extra": 1}):
        path = tmp_path / "bad.yaml"
        path.write_text(yaml.safe_dump(config(**bad)))
        with pytest.raises(ValueError):
            tr.load_config(path)
