import builtins
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import wave

import numpy as np
import pytest

SCRIPT = Path(__file__).parents[2] / "scripts/contact_d/data.py"
spec = importlib.util.spec_from_file_location("contact_d_data", SCRIPT)
data = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = data  # dataclass needs the module registered
spec.loader.exec_module(data)

SEALED = [f"contactD_curve_{n:03}" for n in range(25, 31)]
FIRST = "contactD_curve_001"


def wav_bytes(samples, rate=48000):
    stream = io.BytesIO()
    with wave.open(stream, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(np.asarray(samples, dtype="<i2").tobytes())
    return stream.getvalue()


AUDIO = np.zeros(960000, dtype=np.int16)
AUDIO[:3] = (-32768, 16384, 32767)
AUDIO_WAV = wav_bytes(AUDIO)
AUDIO_HEAD = AUDIO_WAV[:50]  # header plus the three nonzero samples


def write_sparse_audio(path):
    """Same bytes as AUDIO_WAV; the zero tail is a hole, so fixtures stay small."""
    with open(path, "wb") as stream:
        stream.write(AUDIO_HEAD)
        stream.truncate(len(AUDIO_WAV))


def write_controls(folder, **override):
    controls = np.zeros((2000, 9), dtype=np.float32)
    controls[:, 0] = 2.5
    controls[:, 2] = 1
    controls[:5, 0] = -1
    controls[:5, 2] = 0
    arrays = dict(controls=controls, valid_mask=np.ones((2000, 9), dtype=bool),
                  channel_names=np.array(data.CHANNELS))
    arrays.update(override)
    np.savez(folder / "aligned_controls.npz", **arrays)


def write_events(folder, samples=(578400, 481), onset=None):
    if onset is None:
        onset = np.zeros(2000, dtype=np.uint8)
        onset[[2, 1205]] = 1
    np.savez(folder / "events.npz", gong_onset=onset,
             gong_samples=np.array(samples, dtype=np.int64))


def make_package(root, package, sealed_files=True):
    records = []
    for split, takes in data.SPLITS[package].items():
        for take in sorted(takes):
            records.append(dict(take=take, split=split, family=f"{package}_{split}"))
            folder = root / "ddsp" / take
            folder.mkdir(parents=True)
            write_controls(folder)
            write_events(folder)
            write_sparse_audio(folder / "audio.wav")
    if package == "D1":
        for take in SEALED:
            records.append(dict(take=take, split="test", family="D1_train"))
            if sealed_files:
                (root / "ddsp" / take).mkdir()
                (root / "ddsp" / take / "audio.wav").write_bytes(b"sealed")
    (root / "manifest.json").write_text(json.dumps(records))


@pytest.fixture(scope="module")
def clean(tmp_path_factory):
    base = tmp_path_factory.mktemp("clean")
    d1, d2 = base / "d1", base / "d2"
    make_package(d1, "D1")
    make_package(d2, "D2")
    return d1, d2


@pytest.fixture
def roots(tmp_path):
    d1, d2 = tmp_path / "d1", tmp_path / "d2"
    make_package(d1, "D1")
    make_package(d2, "D2")
    return d1, d2


def edit_manifest(root, change):
    records = json.loads((root / "manifest.json").read_text())
    change(records)
    (root / "manifest.json").write_text(json.dumps(records))


@pytest.mark.parametrize("split,count", [("train", 36), ("val", 12)])
def test_load_counts_order_and_values(clean, split, count):
    takes = data.load_dev(*clean, "3ch", split)
    assert len(takes) == count
    assert [t.take_id for t in takes] == sorted(t.take_id for t in takes)
    assert all(t.split == split and t.family == f"{t.package}_{split}" for t in takes)
    take = takes[0]
    assert take.controls.shape == (2000, 3) and take.controls.dtype == np.float32
    assert take.audio.shape == (960000,) and take.audio.dtype == np.float32
    assert take.audio[:3].tolist() == [-1.0, 0.5, 32767 / 32768]
    assert take.controls[0].tolist() == [0, 0, 0]
    assert take.controls[10].tolist() == [0.75, 1, 0]
    assert np.flatnonzero(take.controls[:, 2]).tolist() == [2, 1205]


def test_two_channel_variant(clean):
    takes = data.load_dev(*clean, "2ch", "val")
    assert takes[0].controls.shape == (2000, len(data.CONTROL_NAMES["2ch"]))


@pytest.mark.parametrize("variant,split", [("3ch", "test"), ("3ch", "all"), ("4ch", "val")])
def test_bad_arguments(clean, variant, split):
    with pytest.raises(ValueError):
        data.load_dev(*clean, variant, split)


def test_sealed_paths_never_touched(clean, monkeypatch):
    seen = []

    def spy(original):
        def wrapper(path=".", *args, **kwargs):
            seen.append(str(path))
            assert not any(take in str(path) for take in SEALED)
            return original(path, *args, **kwargs)
        return wrapper

    for owner, name in ((os, "open"), (os, "stat"), (os, "lstat"), (os, "listdir"),
                        (os, "scandir"), (io, "open"), (builtins, "open")):
        monkeypatch.setattr(owner, name, spy(getattr(owner, name)))
    for split in ("train", "val"):
        data.load_dev(*clean, "3ch", split)
    assert FIRST in seen and "contactD_curve_054" in seen
    assert "raw" not in seen


def test_sealed_take_refused(clean):
    for take in SEALED:
        with pytest.raises(ValueError, match="sealed") as error:
            data._read_take(clean[0], take, "audio.wav")
        assert take not in str(error.value)


@pytest.mark.parametrize("change", [
    lambda r: r[0].update(split="val"),
    lambda r: r[0].update(split="test"),
    lambda r: r.pop(0),
    lambda r: r.append(dict(r[0])),
    lambda r: r[0].update(take="contactD_curve_099"),
    lambda r: r[-1].update(split="train"),
    lambda r: r[0].pop("family"),
])
def test_manifest_must_match_table(roots, change):
    edit_manifest(roots[0], change)
    with pytest.raises(ValueError, match="split table") as error:
        data.load_dev(*roots, "3ch", "val")
    assert not any(take in str(error.value) for take in SEALED)


@pytest.mark.parametrize("package", [0, 1])
def test_family_leak_raises(roots, package):
    edit_manifest(roots[package], lambda r: r[0].update(family="D1_val"))
    with pytest.raises(ValueError, match="family"):
        data.load_dev(*roots, "3ch", "train")


def controls_with(column, value):
    controls = np.zeros((2000, 9), dtype=np.float32)
    controls[:, 2] = 1
    controls[7, column] = value
    return controls


def uncovered(column):
    mask = np.ones((2000, 9), dtype=bool)
    mask[3, column] = False
    return mask


@pytest.mark.parametrize("override", [
    dict(controls=controls_with(0, 10.5)),
    dict(controls=controls_with(0, -0.5)),
    dict(controls=controls_with(0, np.nan)),
    dict(controls=controls_with(2, 0.5)),
    dict(controls=np.zeros((1999, 9), dtype=np.float32)),
    dict(valid_mask=uncovered(0)),
    dict(valid_mask=uncovered(2)),
    dict(channel_names=np.array(data.CHANNELS[::-1])),
])
def test_bad_controls_raise(clean, tmp_path, override):
    folder = tmp_path / "ddsp" / FIRST
    folder.mkdir(parents=True)
    write_controls(folder, **override)
    with pytest.raises(ValueError, match=FIRST):
        data._controls(tmp_path, FIRST, "2ch")


@pytest.mark.parametrize("samples,onset_frames", [
    ((960000,), ()),
    ((959999,), ()),
    ((-1,), (0,)),
    ((480, 479), (1,)),
    ((480,), (2,)),
    ((), (1,)),
    ((480,), ()),
])
def test_bad_gong_raises(tmp_path, samples, onset_frames):
    folder = tmp_path / "ddsp" / FIRST
    folder.mkdir(parents=True)
    onset = np.zeros(2000, dtype=np.uint8)
    onset[list(onset_frames)] = 1
    write_events(folder, samples, onset)
    with pytest.raises(ValueError, match=FIRST):
        data._gong(tmp_path, FIRST)


@pytest.mark.parametrize("onset", [np.full(2000, 2, dtype=np.uint8), np.zeros(2000),
                                   np.zeros(10, dtype=np.uint8)])
def test_bad_gong_array_raises(tmp_path, onset):
    folder = tmp_path / "ddsp" / FIRST
    folder.mkdir(parents=True)
    write_events(folder, (), onset)
    with pytest.raises(ValueError, match=FIRST):
        data._gong(tmp_path, FIRST)


@pytest.mark.parametrize("payload", [wav_bytes(AUDIO[:-1]), wav_bytes(AUDIO, 44100),
                                     AUDIO_WAV[:-2]])
def test_bad_audio_raises(tmp_path, payload):
    folder = tmp_path / "ddsp" / FIRST
    folder.mkdir(parents=True)
    (folder / "audio.wav").write_bytes(payload)
    with pytest.raises(ValueError, match=FIRST):
        data._audio(tmp_path, FIRST)


def test_symlinked_file_rejected(tmp_path):
    folder = tmp_path / "ddsp" / FIRST
    folder.mkdir(parents=True)
    (tmp_path / "real.wav").write_bytes(AUDIO_WAV)
    (folder / "audio.wav").symlink_to(tmp_path / "real.wav")
    with pytest.raises(OSError):
        data._audio(tmp_path, FIRST)
