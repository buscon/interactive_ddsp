import csv
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

ROOT = Path(__file__).parents[2]
spec = importlib.util.spec_from_file_location("contact_voice_train", ROOT / "scripts/contact_d/voice_train.py")
vt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vt)

T = 50
SMALL = dict(hidden=16, harmonics=8, reverb_samples=960)


@pytest.fixture(autouse=True)
def restore_determinism():
    yield
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.deterministic = False


def take(i):
    """Stereo tone on the voice root, silent before activation."""
    controls = np.zeros((T, 8), np.float32)
    controls[:, 0] = 1
    controls[5:, 4] = 1
    controls[:, 5], controls[:, 6], controls[:, 7] = 0.1, 0.5, 0.2
    tone = 0.2 * np.sin(2 * np.pi * 130.81 * np.arange(T * 480) / 48000)
    tone[:5 * 480] = 0
    audio = np.stack((tone, 0.5 * tone)).astype(np.float32)
    return vt.vd.VoiceTake(f"fake{i:02}", "D1", f"f{i}", "train", 0, controls, audio)


def config(**changes):
    return {**vt.shared.load_config(vt.CONFIG), "batch_size": 2, "max_steps": 4, "val_every": 2,
            "overfit_steps": 15, "lr": 0.01, "model": SMALL, **changes}


def run(tmp_path, monkeypatch, *extra, **changes):
    splits = {"train": [take(i) for i in range(3)], "val": [take(i) for i in range(3, 5)]}
    monkeypatch.setattr(vt.vd, "load_voice", lambda d1, d2, voice, split: splits[split])
    path, out = tmp_path / "config.yaml", tmp_path / "out"
    path.write_text(yaml.safe_dump(config(**changes)))
    code = vt.main(["--d1", str(tmp_path / "d1"), "--d2", str(tmp_path / "d2"), "--voice", "0",
                    "--out", str(out), "--config", str(path), "--device", "cpu", *extra])
    return code, out


def test_committed_config_is_within_bounds():
    loaded = vt.shared.load_config(vt.CONFIG)
    assert loaded["max_steps"] <= 50000 and loaded["max_hours"] <= 6 and loaded["model"] == {}


def test_train_outputs_checkpoints_and_is_deterministic(tmp_path, monkeypatch):
    code, out = run(tmp_path, monkeypatch)
    assert code == 0
    record = json.loads((out / "run.json").read_text())
    assert record["stop_reason"] == "max_steps" and record["step"] == 4 and record["voice"] == 0
    with open(out / "train_log.csv") as stream:
        log = list(csv.DictReader(stream))
    scores = {int(r["step"]): float(r["val_score"]) for r in log if r["val_score"]}
    assert sorted(scores) == [1, 2, 4] and record["best_score"] == min(scores.values())
    for name, step in (("best.pt", record["best_step"]), ("last.pt", 4)):
        model, ckpt, _ = vt.vev.load_checkpoint(out / name)  # weights_only
        assert ckpt["step"] == step and ckpt["selection_score"] == scores[step]
        assert ckpt["val_take_ids"] == ["fake03", "fake04"]
        assert vt.validate(model, [take(3), take(4)], "cpu") == pytest.approx(scores[step], abs=1e-6)
    (tmp_path / "again").mkdir()
    again = run(tmp_path / "again", monkeypatch)[1]
    weights = [torch.load(p / "last.pt", weights_only=True)["state_dict"] for p in (out, again)]
    assert all(torch.equal(weights[0][k], weights[1][k]) for k in weights[0])


def test_overfit_one_batch(tmp_path, monkeypatch):
    code, out = run(tmp_path, monkeypatch, "--overfit-one-batch")
    record = json.loads((out / "run.json").read_text())
    assert code == 0 and record["final_loss"] < record["initial_loss"] and record["step"] == 15
    assert not list(out.glob("*.pt"))


def test_wall_clock_bound(tmp_path, monkeypatch):
    code, out = run(tmp_path, monkeypatch, max_hours=1e-9)
    record = json.loads((out / "run.json").read_text())
    assert code == 0 and record["stop_reason"] == "max_wall_clock" and record["step"] == 1
    assert (out / "best.pt").exists()


def test_nonfinite_loss_aborts(tmp_path, monkeypatch):
    nan = torch.tensor(float("nan"))
    monkeypatch.setattr(vt.shared, "loss_terms", lambda p, t: (p.sum() * nan, nan))
    code, out = run(tmp_path, monkeypatch)
    assert code != 0 and json.loads((out / "run.json").read_text())["stop_reason"] == "nonfinite_loss"
    assert not list(out.glob("*.pt"))


def test_refuses_bad_out_and_bounds(tmp_path, monkeypatch):
    (tmp_path / "out").mkdir()
    with pytest.raises(ValueError, match="exists"):
        run(tmp_path, monkeypatch)
    for root in (ROOT / "never_created", tmp_path / "d1" / "x"):
        with pytest.raises(ValueError, match="inside"):
            vt.main(["--d1", str(tmp_path / "d1"), "--d2", str(tmp_path / "d2"),
                     "--voice", "0", "--out", str(root)])
    for bad in ({"max_steps": 50001}, {"max_hours": 6.1}):
        (tmp_path / "bad.yaml").write_text(yaml.safe_dump(config(**bad)))
        with pytest.raises(ValueError):
            vt.shared.load_config(tmp_path / "bad.yaml")
