"""The commands of the beginner guide, run end to end with a tiny model."""
import subprocess
import sys
from pathlib import Path

import pytest
import soundfile as sf
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]


def run(*args, ok=True):
    done = subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, capture_output=True, text=True)
    assert (done.returncode == 0) is ok, done.stdout + done.stderr
    return done.stdout + done.stderr


def test_example_to_audio(tmp_path):
    material, data = tmp_path / "material", tmp_path / "data"
    run("make_example_material.py", material)
    run("make_dataset.py", material, data)
    assert "already exists" in run("make_dataset.py", material, data, ok=False)
    config = yaml.safe_load((data / "config.yaml").read_text())
    config["model"].update(hidden_size=16, n_harmonic=8, n_bands=9)
    # past the 100-step warm-up, where the learning rate changes
    config["train"].update(steps=102, lr_decay_steps=110, eval_every=101, save_every=100, batch=2)
    (data / "config.yaml").write_text(yaml.safe_dump(config))
    run("train_paired_ddsp.py", "--config", data / "config.yaml", "--name", "t", "--root", tmp_path / "runs")
    for checkpoint in (tmp_path / "runs" / "t").rglob("*.pt"):
        torch.load(checkpoint, map_location="cpu", weights_only=True)
    run("render_paired.py", tmp_path / "runs" / "t" / "best.pt", tmp_path / "listen")
    original, rate = sf.read(tmp_path / "listen" / "example_005_1_original.wav")
    model, _ = sf.read(tmp_path / "listen" / "example_005_2_model.wav")
    assert rate == 48000 and len(model) == len(original) == 20 * 48000


@pytest.mark.parametrize("name", ["rain.wav", "rain_001.wav"])
def test_bad_material_is_refused(tmp_path, name):
    (tmp_path / name).touch()
    message = run("make_dataset.py", tmp_path, tmp_path / "out", ok=False)
    assert "rain" in message and not (tmp_path / "out").exists()


@pytest.mark.parametrize("rows, expected", [
    ("0,0.5\n20,127\n", "between 0 and 1"),
    ("0,0.5\n5,0.5\n", "seconds from the start"),
    ("100,0.5\n120,0.5\n", "seconds from the start"),
])
def test_bad_controls_are_refused_and_leave_no_folder(tmp_path, rows, expected):
    for take in ("rain_001", "rain_002"):
        sf.write(tmp_path / f"{take}.wav", [0.0] * 48000 * 20, 48000)
        (tmp_path / f"{take}.csv").write_text("\ufefftime,distance\n" + rows)
    assert expected in run("make_dataset.py", tmp_path, tmp_path / "out", ok=False)
    assert not (tmp_path / "out").exists()


def test_each_sound_keeps_a_validation_take(tmp_path):
    for take in ("rain_2", "rain_10", "wind_1", "wind_2"):
        sf.write(tmp_path / f"{take}.wav", [0.0] * 48000 * 10, 48000)
        (tmp_path / f"{take}.csv").write_text("time,distance\n0,0.5\n10,0.5\n")
    text = run("make_dataset.py", tmp_path, tmp_path / "out", "--val", "rain_2")
    assert "val   rain_2 " in text and "val   wind_2 " in text and "train rain_10 " in text
