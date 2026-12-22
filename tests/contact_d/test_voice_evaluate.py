import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

SCRIPTS = Path(__file__).parents[2] / "scripts/contact_d"
spec = importlib.util.spec_from_file_location("contact_voice_evaluate", SCRIPTS / "voice_evaluate.py")
vev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vev)
ev, vd = vev.ev, vev.vd

T = 600
N = T * 480


class Model(torch.nn.Module):
    """Stereo noise: level from the zone, pan from x. Causal and stateless.

    `fault` selects one defect.
    """

    def __init__(self, fault=None):
        super().__init__()
        self.fault = fault
        self.gain = torch.nn.Parameter(torch.tensor(0.0 if fault == "silent" else 1.0))

    def forward(self, controls, noise, state=None):
        level = (controls[..., :4] * torch.tensor([0.05, 0.1, 0.2, 0.4])).sum(-1)
        x = controls[..., 5]
        if self.fault == "mono":
            x = torch.full_like(x, 0.5)
        if self.fault == "deaf":  # ignores zone and position
            level, x = torch.full_like(level, 0.15), torch.full_like(x, 0.5)
        level = level * controls[..., 4]
        if self.fault == "never_pauses":
            level = level + 0.05 * (1 - controls[..., 4]) * (torch.arange(controls.shape[1]) > 100)
        audio = torch.stack((level * (1 - x), level * x), 1).repeat_interleave(480, dim=2)
        audio = self.gain * audio * noise[:, None]
        if self.fault == "leaks":
            audio = audio + 1e-6
        if self.fault == "chunky" and controls.shape[1] != T:
            audio = audio * 0.5
        return audio, {}


def take(i, split="val", ident=None, pause=True, frames=T):
    rng = np.random.default_rng(i)
    controls = np.zeros((frames, 8), np.float32)
    blocks = frames // 50 or 1
    size = frames // blocks
    zone = np.repeat(rng.permutation(np.arange(blocks) % 4), size)
    controls[np.arange(len(zone)), zone] = 1
    controls[:, 4] = 1
    controls[:min(20, frames // 10), 4] = 0  # inactive at take start
    if pause:
        controls[frames // 2:frames // 2 + frames // 10, 4] = 0
    controls[:len(zone), 5] = np.repeat(rng.choice([0.1, 0.2, 0.8, 0.9], blocks), size)
    controls[:, 6], controls[:, 7] = 0.5, 0.2
    audio = Model()(torch.from_numpy(controls)[None], ev.eval_noise(frames))[0][0].detach().numpy()
    return vd.VoiceTake(ident or f"take{i:03}", "D1", f"f{i}", split, 0, controls, audio)


@pytest.fixture(scope="module")
def data():
    return [take(i, split="train") for i in range(20, 23)], [take(i) for i in range(4)]


def evaluate(data, fault=None):
    return vev.evaluate_model(Model(fault), *data, 0)


def statuses(report):
    return {k: g["status"] for k, g in report["gates"].items()}


def test_good_model_passes_every_gate(data):
    report, predictions = evaluate(data)
    assert report["passed"], statuses(report)
    assert predictions.shape == (4, 2, N) and report["selection_score"] == pytest.approx(0, abs=1e-6)
    assert vev.verdict(report) == "ALL GATES PASSED"
    zone = report["zones"]["reed"]
    assert zone["model_score"] == pytest.approx(0, abs=1e-6) and zone["beats_baseline"]
    assert sum(z["val_frame_fraction"] for z in report["zones"].values()) < 1  # inactive frames have no zone


@pytest.mark.parametrize("fault, gates", [
    ("silent", {"finite_non_silent", "control_responsiveness", "beats_mean_spectrum_baseline"}),
    ("mono", {"stereo_image"}),
    ("deaf", {"control_responsiveness"}),
    ("never_pauses", {"pause"}),
    ("leaks", {"silent_before_activation"}),
    ("chunky", {"streaming_equals_offline"}),
])
def test_bad_model_fails_its_gate(data, fault, gates):
    report, _ = evaluate(data, fault)
    assert gates <= set(report["failed_gates"]), statuses(report)
    assert not report["passed"] and "GATES FAILED" in vev.verdict(report)
    json.dumps(ev.jsonable(report), allow_nan=False)


def test_nonfinite_model_passes_nothing(data):
    model = Model()
    model.gain.data.fill_(float("nan"))
    report, _ = vev.evaluate_model(model, *data, 0)
    assert not any(g["pass"] for g in report["gates"].values())
    json.dumps(ev.jsonable(report), allow_nan=False)


def test_one_collapsed_channel_fails_the_level_gate(data):
    val = data[1]
    predictions = np.stack([t.audio for t in val])
    assert vev.level_gate(predictions, val)["pass"]
    predictions[:, 1] = 0
    assert vev.level_gate(predictions, val)["status"] == "fail"
    assert vev.voice_score(predictions[0], val[0].audio) > 0


def test_untestable_gates_are_not_passed():
    val = [take(i, pause=False) for i in range(2)]
    perfect = [t.audio for t in val]
    pause = vev.pause_gate(perfect, val)  # start silence alone does not count
    assert pause["status"] == "not_testable" and not pause["pass"] and pause["target_pause_frames"] == 0
    centred = [vd.VoiceTake(t.take_id, t.package, t.family, t.split, 0, t.controls,
                            np.stack((t.audio[0], t.audio[0]))) for t in val]
    stereo = vev.stereo_gate([t.audio for t in centred], centred)
    assert stereo["status"] == "not_testable" and stereo["mono_output_mae_db"] == 0
    active = [vd.VoiceTake("a", "D1", "f", "val", 0, np.ones((T, 8), np.float32), val[0].audio)]
    assert vev.start_silence_gate(perfect[:1], active)["status"] == "not_testable"


def test_interventions(data):
    train, val = data
    out = vev.interventions(train, val)
    np.testing.assert_array_equal(out["time_shifted"][0], np.roll(val[0].controls, 500, axis=0))
    assert np.ptp(out["fixed"][0], axis=0).max() == 0 and out["fixed"][0][0, 4] == 1
    assert out["donor"][3] is val[0].controls


def real_splits(monkeypatch):
    """Contract-shaped loader with the real split identities and tiny takes."""
    def load_voice(d1, d2, voice, split):
        if split == "val":
            return [take(i, ident=name, frames=50) for i, name in enumerate(ev.VAL_IDS)]
        return [take(20 + i % 3, "train", f"train{i:02}", frames=50) for i in range(ev.N_TRAIN)]

    monkeypatch.setattr(vd, "load_voice", load_voice)


SMALL = dict(hidden=16, harmonics=8, reverb_samples=960)


def checkpoint(path, speaker=0, **changes):
    torch.manual_seed(speaker)
    model = vev.VoiceModel(speaker, **SMALL)
    ckpt = dict(schema=vev.SCHEMA, voice=speaker, control_names=list(vd.CONTROL_NAMES),
                model_config=model.config, state_dict=model.state_dict(), step=1, seed=0,
                git_commit="0" * 40, selection_score=0.1, val_take_ids=list(ev.VAL_IDS),
                train_take_ids=[f"train{i:02}" for i in range(ev.N_TRAIN)])
    torch.save({**ckpt, **changes}, path)
    return path


def test_cli_with_the_real_model(tmp_path, monkeypatch, capsys):
    real_splits(monkeypatch)
    ckpt = checkpoint(tmp_path / "best.pt")
    out = tmp_path / "out/report.json"
    argv = ["--checkpoint", str(ckpt), "--d1", str(tmp_path / "d1"), "--d2", str(tmp_path / "d2"),
            "--out", str(out), "--device", "cpu"]
    assert vev.main(argv) == 1  # untrained
    report = json.loads(out.read_text())
    assert report["gates"]["streaming_equals_offline"]["status"] == "pass"
    assert report["gates"]["silent_before_activation"]["status"] == "pass"
    assert len(report["checkpoint"]["sha256"]) == 64 and report["grey_box_priors"]["fixed"]
    assert "GATES" in capsys.readouterr().out
    with pytest.raises(ValueError):
        vev.main(argv)


@pytest.mark.parametrize("change", [{"schema": "x"}, {"voice": 1}, {"val_take_ids": []},
                                    {"control_names": ["x"]}])
def test_bad_checkpoint(tmp_path, monkeypatch, change):
    real_splits(monkeypatch)
    ckpt = checkpoint(tmp_path / "best.pt", **change)
    with pytest.raises(ValueError):
        vev.run(ckpt, tmp_path, tmp_path)


def test_runs_directly():
    import subprocess
    for script in ("voice_train.py", "voice_evaluate.py", "voice_render.py"):
        done = subprocess.run([sys.executable, "-B", str(SCRIPTS / script), "--help"], capture_output=True)
        assert done.returncode == 0, done.stderr
