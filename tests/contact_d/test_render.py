import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import soundfile as sf

ROOT = Path(__file__).parents[2]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


render = load("contact_render", ROOT / "scripts/contact_d/render.py")
ev = render.ev
helpers = load("contact_eval_helpers", Path(__file__).parent / "test_evaluate.py")


def result(passed, finite=True):
    val = [helpers.take(i) for i in range(2)]
    predictions = np.stack([t.audio * 3 for t in val])
    if not finite:
        predictions[0, 0] = np.nan
    report = {"variant": "3ch", "checkpoint": {"sha256": "a" * 64},
              "gates": {"pause": {"pass": passed}},
              "listening_excerpts": ev.excerpts(val[:1]) + [{"category": "none", "take_id": None}]}
    return {"report": report, "predictions": predictions, "val": val}


@pytest.mark.parametrize("passed", [True, False])
def test_render(tmp_path, passed):
    out = tmp_path / "render"
    data = result(passed, finite=passed)
    status, failed = render.render(out, data, ("proximity", "valid", "gong"), {"commit": "c", "dirty": False})
    assert failed == ([] if passed else ["pause"])
    assert (out / "GATES_FAILED.txt").exists() is (not passed)
    for take in data["val"]:
        for role in ("target", "model"):
            info = sf.info(out / f"{take.take_id}_{role}.wav")
            assert (info.samplerate, info.channels, info.subtype) == (48000, 1, "FLOAT")
        assert (out / f"{take.take_id}.png").stat().st_size > 0
    audio = sf.read(out / "take001_model.wav", dtype="float32")[0]
    np.testing.assert_array_equal(audio, data["predictions"][1])  # unnormalized
    provenance = json.loads((out / "provenance.json").read_text())
    assert provenance["status"] == status and provenance["checkpoint"]["sha256"] == "a" * 64
    assert "not live" in provenance["caveat"] and all(f["gain"] == 1.0 for f in provenance["files"])
    assert list(out.glob("excerpt_*.wav"))


def test_main(tmp_path, monkeypatch, capsys):
    helpers.stubs(monkeypatch)
    monkeypatch.setattr(render.ev, "VAL_IDS", helpers.ev.VAL_IDS)
    ckpt = helpers.checkpoint(tmp_path / "best.pt")
    argv = helpers.args(tmp_path, ckpt, tmp_path / "render")
    code = render.main(argv)
    provenance = json.loads((tmp_path / "render/provenance.json").read_text())
    assert code == (0 if provenance["evaluation"]["passed"] else 1)
    assert len(provenance["render_git"]["commit"]) == 40 and provenance["control_names"] == ["proximity", "valid"]
    with pytest.raises(ValueError):
        render.main(argv)
    with pytest.raises(ValueError):
        render.main(helpers.args(tmp_path, ckpt, ROOT / "nope"))


def test_runs_directly():
    import subprocess
    for script in ("evaluate.py", "render.py"):
        done = subprocess.run([sys.executable, "-B", str(ROOT / "scripts/contact_d" / script), "--help"],
                              capture_output=True)
        assert done.returncode == 0, done.stderr
