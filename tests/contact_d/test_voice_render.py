import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

ROOT = Path(__file__).parents[2]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


vr = load("contact_voice_render", ROOT / "scripts/contact_d/voice_render.py")
helpers = load("contact_voice_eval_helpers", Path(__file__).parent / "test_voice_evaluate.py")
ev, vd = vr.ev, vr.vd
IDS = ("contactD_curve_019", "contactD_curve_020")


def shared_result(passed=True):
    val = []
    for i, ident in enumerate(IDS):
        controls = np.zeros((helpers.T, 3), np.float32)
        controls[:, 0] = np.linspace(0, 1, helpers.T) ** (i + 1)
        controls[:, 1] = 1
        controls[10 * (i + 1), 2] = 1
        audio = np.random.default_rng(i).uniform(-0.1, 0.1, helpers.N).astype(np.float32)
        val.append(ev.importlib.import_module("data").Take(ident, "D1", f"f{i}", "val", controls, audio))
    report = {"variant": "3ch", "checkpoint": {"sha256": "c" * 64}, "gates": {"pause": {"pass": passed}},
              "listening_excerpts": ev.excerpts(val)}
    return {"report": report, "predictions": np.stack([t.audio * 0.5 for t in val]), "val": val}


def voice_result(voice, fault=None):
    val = [helpers.take(2 * voice + i, ident=ident) for i, ident in enumerate(IDS)]
    report, predictions = vr.vev.evaluate_model(helpers.Model(fault), val, val, voice)
    report["checkpoint"] = {"sha256": str(voice) * 64}
    return {"report": report, "predictions": predictions, "val": val}


@pytest.mark.parametrize("fault", [None, "mono"])
def test_render_layout(tmp_path, fault):
    voices, shared = [voice_result(0), voice_result(1, fault)], shared_result()
    out = tmp_path / "set"
    status, passed = vr.render(out, voices, shared, {"commit": "c", "dirty": False})
    assert passed is (fault is None) and (out / "GATES_FAILED.txt").exists() is (fault is not None)
    provenance = json.loads((out / "provenance.json").read_text())
    folders = sorted(p.name for p in out.iterdir() if p.is_dir())
    expected = sorted(f"{w['name']}_take{w['take_id'][-3:]}" for w in provenance["scenarios"] if w["take_id"])
    assert folders == sorted(expected + ["full"])
    assert [w["name"] for w in provenance["scenarios"]] == [
        "01_gong", "02_dropout", "03_movement", "04_sustained", "05_zone_change"]
    assert sorted(p.name for p in (out / "full").iterdir()) == ["take019", "take020"]
    names = {f"{s}_{r}.wav" for s in vr.STREAMS for r in ("original", "model")}
    for folder in [out / "full" / "take019", *(out / f for f in folders if f != "full")]:
        assert {p.name for p in folder.iterdir()} == names | {"plot.png"}
        for name in names:
            info = sf.info(folder / name)
            frames = helpers.N if folder.parent.name == "full" else 500 * 480
            assert (info.samplerate, info.channels, info.subtype, info.frames) == (48000, 2, "FLOAT", frames)

    read = lambda s, r: sf.read(out / "full/take019" / f"{s}_{r}.wav", dtype="float32")[0].T
    np.testing.assert_array_equal(read("voice0", "original"), voices[0]["val"][0].audio)  # unscaled
    np.testing.assert_array_equal(read("voice1", "model"), voices[1]["predictions"][0])
    np.testing.assert_array_equal(read("shared", "model")[0], read("shared", "model")[1])
    for role in ("original", "model"):
        want = 0.4875 * (0.67 * 0.72 * (read("voice0", role) + read("voice1", role)) + 0.55 * read("shared", role))
        np.testing.assert_allclose(read("all", role), want, atol=1e-7)

    assert provenance["status"] == status and provenance["checkpoints"]["voice1"]["sha256"] == "1" * 64
    assert provenance["grey_box_priors"]["fixed"] and "not live" in provenance["caveat"]
    assert len(provenance["files"]) == 8 * (2 + len(expected))
    assert all(f["gain"] == 1.0 and f["peak"] is not None and f["rms"] is not None for f in provenance["files"])
    readme = (out / "README.txt").read_text()
    assert all(f"{s}: " in readme for s in vr.STREAMS)
    if fault:
        assert "stereo_image" in status["voice1"] and "stereo_image" in readme


def test_failed_shared_stream_marks_the_set(tmp_path):
    status, passed = vr.render(tmp_path / "set", [voice_result(0), voice_result(1)], shared_result(False),
                               {"commit": "c", "dirty": False})
    assert not passed and status["shared"] == "GATES FAILED: pause"
    assert (tmp_path / "set/GATES_FAILED.txt").exists()


def controls(changes):
    """Zone alternates between reed and pad at the given frames."""
    c = np.zeros((2000, 8), np.float32)
    zone = np.cumsum(np.isin(np.arange(2000), changes)) % 2
    c[np.arange(2000), zone] = 1
    c[:, 4] = 1
    return c


def fake(ident, c):
    return vd.VoiceTake(ident, "D1", "f", "val", 0, c, np.zeros((2, 1), np.float32))


def test_zone_window_uses_controls_only():
    voice0 = [fake("b", controls([1200, 1210])), fake("a", controls([]))]
    voice1 = [fake("a", controls([300])), fake("b", controls([1220]))]
    found = vr.zone_window((voice0, voice1), [])
    assert (found["take_id"], found["start_frame"], found["rule_value"]) == ("b", 800, 3)  # earliest of ties
    taken = [{"take_id": "b", "start_frame": 1000}]
    found = vr.zone_window((voice0, voice1), taken)
    assert (found["take_id"], found["start_frame"], found["rule_value"]) == ("a", 0, 1)  # overlap excluded
    inactive = controls([700])
    inactive[699, 4] = 0  # a change next to an inactive frame does not count
    absent = vr.zone_window(([fake("a", inactive)], [fake("a", controls([]))]), [])
    assert absent["take_id"] is None and absent["rule_value"] is None


def test_main(tmp_path, monkeypatch):
    helpers.real_splits(monkeypatch)
    monkeypatch.setattr(vr.vd, "load_voice", helpers.vd.load_voice)
    paths = [helpers.checkpoint(tmp_path / f"voice{v}.pt", v) for v in (0, 1)]

    def fake_shared(checkpoint, d1, d2, device):
        val = [ev.importlib.import_module("data").Take(
            ident, "D1", "f", "val", np.ones((50, 3), np.float32), np.zeros(50 * 480, np.float32))
            for ident in ev.VAL_IDS]
        report = {"variant": "3ch", "checkpoint": {}, "gates": {}, "listening_excerpts": [
            {"category": c, "take_id": None, "start_frame": None} for c in vr.SCENARIOS]}
        return {"report": report, "predictions": np.zeros((12, 50 * 480), np.float32), "val": val}

    monkeypatch.setattr(vr.ev, "run", fake_shared)

    def argv(out, first=0, second=1):
        return ["--voice0-checkpoint", str(paths[first]), "--voice1-checkpoint", str(paths[second]),
                "--shared-checkpoint", str(tmp_path / "shared.pt"), "--d1", str(tmp_path / "d1"),
                "--d2", str(tmp_path / "d2"), "--out", str(out), "--device", "cpu"]

    assert vr.main(argv(tmp_path / "set")) == 1  # untrained models
    provenance = json.loads((tmp_path / "set/provenance.json").read_text())
    assert len(provenance["render_git"]["commit"]) == 40 and len(list((tmp_path / "set/full").iterdir())) == 12
    for bad in (argv(tmp_path / "set"), argv(tmp_path / "swapped", 1, 0), argv(ROOT / "nope")):
        with pytest.raises(ValueError):
            vr.main(bad)
