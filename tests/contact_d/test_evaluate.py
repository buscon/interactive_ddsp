from dataclasses import dataclass
import importlib.util
import json
from pathlib import Path
import sys
import types

import numpy as np
import pytest
import torch

SCRIPT = Path(__file__).parents[2] / "scripts/contact_d/evaluate.py"
spec = importlib.util.spec_from_file_location("contact_evaluate", SCRIPT)
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

T = 600
N = T * 480


@dataclass(frozen=True)
class Take:
    take_id: str
    package: str
    family: str
    split: str
    controls: np.ndarray
    audio: np.ndarray


class Model(torch.nn.Module):
    """Noise scaled by proximity * valid: causal and stateless."""

    def __init__(self, n_controls=2, gain=0.5):
        super().__init__()
        self.gain = torch.nn.Parameter(torch.tensor(float(gain)))

    def forward(self, controls, noise, state=None):
        amp = (controls[..., 0] * controls[..., 1]).repeat_interleave(480, dim=1)
        return self.gain * amp * noise, {}


def take(i, channels=3, split="val", ident=None):
    rng = np.random.default_rng(i)
    controls = np.zeros((T, channels), np.float32)
    controls[:, 0] = np.repeat(rng.uniform(0.05, 1, T // 50), 50)
    controls[:, 1] = 1
    start = 50 * (i % 8)
    controls[start:start + 100, 1] = 0
    if channels == 3:
        controls[(i * 37) % T, 2] = 1
    audio = Model()(torch.from_numpy(controls)[None], ev.eval_noise(T))[0][0].detach().numpy()
    return Take(ident or f"take{i:03}", "d1", f"f{i}", split, controls, audio)


@pytest.fixture(scope="module")
def data():
    return [take(i, split="train") for i in range(20, 23)], [take(i) for i in range(4)]


def test_score(data):
    audio = np.stack([t.audio for t in data[1][:2]])
    assert ev.selection_score(audio, audio) == 0
    assert ev.selection_score(audio * 0.5, audio) > 0
    bad = audio.copy()
    bad[0, 0] = np.nan
    assert ev.selection_score(bad, audio) == float("inf")
    assert ev.take_score(bad[0], audio[0]) == float("inf")
    with pytest.raises(ValueError):
        ev.selection_score(audio[0], audio[0])


def test_good_model_passes_and_silent_fails(data):
    train, val = data
    report, predictions = ev.evaluate_model(Model(3), train, val, "3ch")
    assert report["passed"], report["gates"]
    assert predictions.shape == (4, N) and report["selection_score"] == pytest.approx(0, abs=1e-6)
    assert "gong_removed" in report["informative"] and report["pilot_comparison"] is None
    silent, _ = ev.evaluate_model(Model(3, gain=0), train, val, "3ch")
    failed = {k for k, v in silent["gates"].items() if not v["pass"]}
    assert {"finite_non_silent", "pause", "control_responsiveness", "beats_mean_spectrum_baseline"} <= failed
    nan, _ = ev.evaluate_model(Model(3, gain=float("nan")), train, val, "3ch")
    assert not any(g["pass"] for g in nan["gates"].values())
    json.dumps(ev.jsonable(nan), allow_nan=False)


def test_bass_gate():
    t = np.arange(N) / 48000
    hz = 440 * 2 ** ((np.array(ev.NOTES) - 69) / 12)
    tones = 0.03 * np.sin(2 * np.pi * hz[:, None] * t)
    controls = np.zeros((T, 3), np.float32)

    def gate(audio):
        return ev.bass_gate([audio.astype(np.float32)], [Take("a", "d1", "f", "val", controls, target)])

    target = tones[[0, 2]].sum(0).astype(np.float32)
    assert gate(target)["pass"] and gate(target)["swapped_fraction"] == 0
    wrong = gate(tones[[1, 2]].sum(0))
    assert not wrong["pass"] and wrong["swapped_fraction"] == 1 and wrong["notes"][2]["pass"]
    assert not gate(tones[0] + tones[2] * 0.5)["pass"]  # one note 6 dB too quiet
    assert not gate(target * np.nan)["pass"]


def test_streaming_mismatch_detected(data):
    class Chunky(Model):
        def forward(self, controls, noise, state=None):
            return super().forward(controls, noise)[0] * (1 if controls.shape[1] == T else 0.5), {}

    val = data[1][:1]
    offline = [ev.predict(Chunky(3), val[0].controls)]
    assert not ev.streaming_gate(Chunky(3), val, offline, "cpu")["pass"]


def test_pause_needs_target_pauses():
    audio = np.full(48000, 0.1, np.float32)
    t = Take("a", "d1", "f", "val", np.zeros((100, 2), np.float32), audio)
    result = ev.pause_gate([audio], [t])
    assert not result["pass"] and result["pause_recall"] is None


def test_interventions_and_donor(data):
    train, val = data
    out = ev.interventions(train, val)
    np.testing.assert_array_equal(out["time_shifted"][0], np.roll(val[0].controls, 500, axis=0))
    assert np.ptp(out["fixed"][0], axis=0).max() == 0 and out["fixed"][0][0, 2] == 0
    assert out["donor"][3] is val[0].controls
    with pytest.raises(ValueError):
        ev.donor_index([val[0], val[0]], 0)


def test_excerpts_use_controls_only(data):
    val = data[1]
    first = ev.excerpts(val)
    swapped = [Take(t.take_id, t.package, t.family, t.split, t.controls, -t.audio * 3) for t in val]
    assert first == ev.excerpts(swapped)
    assert [e["category"] for e in first] == ["gong_strikes", "pause_dropout", "movement", "sustained_hold"]
    still = np.tile(np.float32([0, 1, 0]), (T, 1))
    found = ev.excerpts([Take("z", "d1", "f", "val", still, val[0].audio)])
    assert [e["take_id"] for e in found] == [None, None, None, "z"]  # absent, not substituted


def test_pilot_comparison():
    rows = [{"take_id": "contactD_curve_019", "corr_20ms": 0.5}]
    assert ev.pilot_comparison("2ch", rows)["values"]["corr_20ms"]["candidate"] == 0.5
    assert ev.pilot_comparison("3ch", rows) is None


def test_check_out(tmp_path):
    assert ev.check_out(tmp_path / "new") == tmp_path / "new"
    (tmp_path / "repo/.git").mkdir(parents=True)
    for bad, roots in ((tmp_path, ()), (SCRIPT.parent / "new", ()),
                       (tmp_path / "ds/x", (tmp_path / "ds",)), (tmp_path / "repo/x", ())):
        with pytest.raises(ValueError):
            ev.check_out(bad, *roots)


def stubs(monkeypatch, channels=2):
    """Contract-shaped data/model modules with the real split identities."""
    def load_dev(d1, d2, variant, split):
        c = len(data.CONTROL_NAMES[variant])
        if split == "val":
            return [take(i, c, ident=name) for i, name in enumerate(ev.VAL_IDS)]
        return [take(20 + i % 3, c, "train", f"train{i:02}") for i in range(ev.N_TRAIN)]

    data = types.SimpleNamespace(CONTROL_NAMES={"2ch": ("proximity", "valid"),
                                                "3ch": ("proximity", "valid", "gong")}, load_dev=load_dev)
    monkeypatch.setitem(sys.modules, "data", data)
    monkeypatch.setitem(sys.modules, "model", types.SimpleNamespace(ContactModel=Model))
    return data


def checkpoint(path, **changes):
    ckpt = dict(schema="contact_d_ckpt_v1", variant="2ch", control_names=["proximity", "valid"],
                model_config={"n_controls": 2}, state_dict=Model().state_dict(), step=1, seed=0,
                git_commit="0" * 40, selection_score=0.1, val_take_ids=list(ev.VAL_IDS),
                train_take_ids=[f"train{i:02}" for i in range(ev.N_TRAIN)])
    torch.save({**ckpt, **changes}, path)
    return path


def args(tmp_path, ckpt, out):
    return ["--checkpoint", str(ckpt), "--d1", str(tmp_path / "d1"), "--d2", str(tmp_path / "d2"),
            "--out", str(out)]


def test_cli(tmp_path, monkeypatch, capsys):
    stubs(monkeypatch)
    ckpt = checkpoint(tmp_path / "best.pt")
    out = tmp_path / "out/report.json"
    code = ev.main(args(tmp_path, ckpt, out))
    report = json.loads(out.read_text())
    assert code == (0 if report["passed"] else 1)
    assert report["pilot_comparison"] and len(report["listening_excerpts"]) == 4
    assert len(report["checkpoint"]["sha256"]) == 64
    assert "GATES" in capsys.readouterr().out
    with pytest.raises(ValueError):
        ev.main(args(tmp_path, ckpt, out))


@pytest.mark.parametrize("change", [{"schema": "x"}, {"control_names": ["valid"]}, {"val_take_ids": []}])
def test_bad_checkpoint(tmp_path, monkeypatch, change):
    stubs(monkeypatch)
    ckpt = checkpoint(tmp_path / "best.pt", **change)
    with pytest.raises(ValueError):
        ev.run(ckpt, tmp_path, tmp_path)
