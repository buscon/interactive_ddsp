import builtins
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import sys
import wave

import numpy as np
import pytest

SCRIPT = Path(__file__).parents[2] / "scripts/contact_d/voice_data.py"
spec = importlib.util.spec_from_file_location("contact_d_voice_data", SCRIPT)
vd = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = vd  # dataclass needs the module registered
spec.loader.exec_module(vd)

SEALED = [f"contactD_curve_{n:03}" for n in range(25, 31)]
FIRST = "contactD_curve_001"


def take_id(n):
    return f"contactD_curve_{n:03}"


SMALL = {"D1": {"train": (1,), "val": (19,)}, "D2": {"train": (31,), "val": (33,)}}


@pytest.fixture
def small_splits(monkeypatch):
    """Shrink the shared split table (same dict data._manifest reads) to four takes."""
    for package, splits in SMALL.items():
        monkeypatch.setitem(vd.SPLITS, package,
                            {s: frozenset(map(take_id, n)) for s, n in splits.items()})


def pcm24(values):
    return b"".join(int(v).to_bytes(3, "little", signed=True) for v in values)


def stems_header(frames=960 + 960000, channels=6, width=3, rate=48000):
    stream = io.BytesIO()
    with wave.open(stream, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(width)
        w.setframerate(rate)
        w.setnframes(frames)
        w.writeframesraw(b"")
    header = bytearray(stream.getvalue()[:44])
    size = frames * channels * width
    header[4:8] = (36 + size).to_bytes(4, "little")
    header[40:44] = size.to_bytes(4, "little")
    return bytes(header), size


# voice 0 sounds 3 samples after tick 2 starts, voice 1 is silent
EVENT_SAMPLE = 960 + 2 * 2400 + 3
EVENT = (-8388608, 8388607, 0, 0, 0, 0)


def write_stems(path, events=((EVENT_SAMPLE, EVENT),), **header_args):
    """Sparse file: only the header and the event frames are stored."""
    header, size = stems_header(**header_args)
    with open(path, "wb") as stream:
        stream.write(header)
        stream.truncate(44 + size)
        for sample, values in events:
            stream.seek(44 + sample * 18)
            stream.write(pcm24(values))


ACTIVE = [0.5, 1.0000005, 0.0, 0.25, 1.0, 0.1, 1.0000005, 5.0]


def default_ticks():
    idle = [0.0] * 5
    return [{"sequence": i, "voices": [ACTIVE if i >= 2 else idle, idle]} for i in range(400)]


def write_ticks(path, ticks):
    path.write_text("".join(json.dumps(t) + "\n" for t in ticks))


def reseal(root):
    """Rewrite SHA256SUMS for the dev raw files, plus bogus sealed entries."""
    lines = []
    for folder in sorted((root / "raw").iterdir()):
        if folder.name in SEALED:
            lines.append(f"{'0' * 64}  raw/{folder.name}/stems.wav")
            continue
        for path in sorted(folder.iterdir()):
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            lines.append(f"{digest}  raw/{folder.name}/{path.name}")
    (root / "SHA256SUMS").write_text("\n".join(lines) + "\n")


def make_package(root, package):
    records = []
    for split, numbers in SMALL[package].items():
        for n in numbers:
            take = take_id(n)
            records.append(dict(take=take, split=split, family=f"{package}_{split}"))
            folder = root / "raw" / take
            folder.mkdir(parents=True)
            write_stems(folder / "stems.wav")
            (folder / "stems.wav.sync.csv").write_text("sequence,sample_frame\n0,960\n1,3360\n")
            write_ticks(folder / "ticks.jsonl", default_ticks())
    if package == "D1":
        for take in SEALED:
            records.append(dict(take=take, split="test", family="D1_train"))
            (root / "raw" / take).mkdir()
            (root / "raw" / take / "stems.wav").write_bytes(b"sealed")
    (root / "manifest.json").write_text(json.dumps(records))
    reseal(root)


@pytest.fixture(scope="module")
def clean(tmp_path_factory):
    base = tmp_path_factory.mktemp("clean")
    make_package(base / "d1", "D1")
    make_package(base / "d2", "D2")
    return base


@pytest.fixture
def roots(clean, tmp_path, small_splits):
    """Writable copy whose big stems are sparse again."""
    for package in ("d1", "d2"):
        shutil.copytree(clean / package, tmp_path / package,
                        ignore=shutil.ignore_patterns("stems.wav"))
        for folder in (tmp_path / package / "raw").iterdir():
            if folder.name in SEALED:
                (folder / "stems.wav").write_bytes(b"sealed")
            else:
                write_stems(folder / "stems.wav")
    return tmp_path / "d1", tmp_path / "d2"


def first_take(d1):
    return d1 / "raw" / FIRST


def load(roots, voice=0, split="train"):
    return vd.load_voice(*roots, voice, split)


def test_controls_audio_and_order(roots):
    takes = load(roots)
    assert [t.take_id for t in takes] == [take_id(1), take_id(31)]
    assert [(t.package, t.family, t.split, t.voice) for t in takes] == [
        ("D1", "D1_train", "train", 0), ("D2", "D2_train", "train", 0)]
    controls, audio = takes[0].controls, takes[0].audio
    assert controls.shape == (2000, 8) and controls.dtype == np.float32
    assert audio.shape == (2, 960000) and audio.dtype == np.float32
    assert not controls[:10].any()
    expected = np.float32([0.5, 1, 0, 0.25, 1, 0.1, 1, 1])
    np.testing.assert_array_equal(controls[10:], np.tile(expected, (1990, 1)))
    sample = EVENT_SAMPLE - 960
    assert audio[0, sample] == -1.0
    assert audio[1, sample] == np.float32(8388607 / 2 ** 23)
    assert np.count_nonzero(audio) == 2


def test_second_voice_channels_and_five_values(roots):
    d1 = roots[0]
    write_stems(first_take(d1) / "stems.wav",
                events=((960, (0, 0, 1, -2, 7, 7)), (960 + 959999, (0, 0, 3, 4, 0, 0))))
    ticks = default_ticks()
    ticks[7]["voices"][1] = [1, 0, 0, 0, 1]
    ticks[8]["voices"][1] = [0, 0, 0, 0, 1, 0.5, 0.5, 1.25]
    write_ticks(first_take(d1) / "ticks.jsonl", ticks)
    reseal(d1)
    take = load(roots, voice=1)[0]
    scale = 2 ** 23
    assert take.audio[:, 0].tolist() == [1 / scale, -2 / scale]
    assert take.audio[:, -1].tolist() == [3 / scale, 4 / scale]
    assert take.controls[35].tolist() == [1, 0, 0, 0, 1, 0, 0, 0]
    assert take.controls[40].tolist() == [0, 0, 0, 0, 1, 0.5, 0.5, 0.5]


@pytest.mark.parametrize("column,value", [
    (0, -0.1), (1, 1.00001), (2, float("nan")), (4, 0.5), (4, 2), (5, float("inf")),
    (6, -1), (7, -0.001), (7, float("inf")), (3, "1"), (4, True)])
def test_bad_tick_value_aborts(roots, column, value):
    ticks = default_ticks()
    voice = list(ACTIVE)
    voice[column] = value
    ticks[5]["voices"][1] = voice  # the other voice is validated too
    write_ticks(first_take(roots[0]) / "ticks.jsonl", ticks)
    reseal(roots[0])
    with pytest.raises(ValueError):
        load(roots, voice=0)


@pytest.mark.parametrize("change", [
    lambda t: t.pop(),
    lambda t: t.reverse(),
    lambda t: t[3]["voices"].pop(),
    lambda t: t[3]["voices"].__setitem__(0, [0] * 6),
    lambda t: t[3].__setitem__("voices", None)])
def test_bad_tick_structure_aborts(roots, change):
    ticks = default_ticks()
    change(ticks)
    write_ticks(first_take(roots[0]) / "ticks.jsonl", ticks)
    reseal(roots[0])
    with pytest.raises(ValueError):
        load(roots)


@pytest.mark.parametrize("text", [
    "sequence,sample_frame\n0,961\n", "sequence,frame\n0,960\n", "sequence,sample_frame\n"])
def test_bad_marker_aborts(roots, text):
    (first_take(roots[0]) / "stems.wav.sync.csv").write_text(text)
    reseal(roots[0])
    with pytest.raises(ValueError, match="marker"):
        load(roots)


@pytest.mark.parametrize("args", [
    dict(channels=2), dict(width=2), dict(rate=44100), dict(frames=960 + 959999)])
def test_bad_stems_abort(roots, args):
    write_stems(first_take(roots[0]) / "stems.wav", events=(), **args)
    reseal(roots[0])
    with pytest.raises(ValueError, match="stems.wav"):
        load(roots)


def test_truncated_stems_abort(roots):
    path = first_take(roots[0]) / "stems.wav"
    os.truncate(path, path.stat().st_size - 18)
    reseal(roots[0])
    with pytest.raises(ValueError, match="truncated"):
        load(roots)


@pytest.mark.parametrize("name", vd.RAW_FILES)
def test_checksum_mismatch_aborts(roots, name):
    with open(first_take(roots[0]) / name, "r+b") as stream:
        stream.seek(-1, os.SEEK_END)
        stream.write(b"\x01")
    with pytest.raises(ValueError, match="differs from SHA256SUMS"):
        load(roots)


@pytest.mark.parametrize("keep", [0, 2])
def test_missing_or_duplicate_checksum_aborts(roots, keep):
    path = roots[0] / "SHA256SUMS"
    target = f"raw/{FIRST}/ticks.jsonl"
    lines = path.read_text().splitlines()
    hit = [line for line in lines if line.endswith(target)]
    path.write_text("\n".join([x for x in lines if x not in hit] + hit * keep))
    with pytest.raises(ValueError, match="exactly one"):
        load(roots)


@pytest.mark.parametrize("voice,split", [(2, "train"), (-1, "val"), (0, "test")])
def test_bad_arguments(voice, split):
    with pytest.raises(ValueError):
        vd.load_voice("/nonexistent", "/nonexistent", voice, split)


def test_family_in_both_splits_aborts(roots):
    path = roots[1] / "manifest.json"
    path.write_text(path.read_text().replace("D2_val", "D1_train"))
    with pytest.raises(ValueError, match="family"):
        load(roots)


def test_sealed_take_refused_before_any_read(monkeypatch):
    monkeypatch.setattr(vd, "safe_read", lambda *a: pytest.fail("read"))
    with pytest.raises(ValueError, match="sealed"):
        vd._raw("/nonexistent", SEALED[0], "stems.wav", {})


def test_sealed_takes_are_never_touched(roots, monkeypatch):
    touched = []

    def spy(function):
        def wrapper(path=".", *args, **kwargs):
            touched.append(str(path))
            return function(path, *args, **kwargs)
        return wrapper

    for owner, name in ((os, "open"), (os, "stat"), (os, "lstat"), (os, "listdir"),
                        (os, "scandir"), (builtins, "open"), (io, "open")):
        monkeypatch.setattr(owner, name, spy(getattr(owner, name)))
    for voice in (0, 1):
        for split in ("train", "val"):
            vd.alignment_report(load(roots, voice, split))
    assert "stems.wav" in touched
    assert not [p for p in touched if any(take in p for take in SEALED)]


def make_take(active_tick=None, sample=None):
    controls = np.zeros((2000, 8), dtype=np.float32)
    audio = np.zeros((2, 960000), dtype=np.float32)
    if active_tick is not None:
        controls[5 * active_tick:, 4] = 1
    if sample is not None:
        audio[1, sample] = 0.1
    return vd.VoiceTake(FIRST, "D1", "f", "train", 1, controls, audio)


@pytest.mark.parametrize("tick,sample,offset,ok", [
    (3, 7200, 0, True), (3, 7216, 16, True), (3, 7217, 17, False), (3, 7199, -1, False),
    (3, None, None, False), (None, 5, None, False), (None, None, None, True)])
def test_alignment_report(tick, sample, offset, ok):
    (row,) = vd.alignment_report([make_take(tick, sample)])
    assert row == dict(take_id=FIRST, package="D1", voice=1, first_active_tick=tick,
                       first_audible_sample=sample, offset=offset,
                       never_active=tick is None, ok=ok)


def test_full_split_table_is_the_contract():
    for package, sizes in (("D1", (18, 6)), ("D2", (18, 6))):
        assert tuple(len(vd.SPLITS[package][s]) for s in ("train", "val")) == sizes
    assert not vd.SEALED & {t for p in vd.SPLITS.values() for s in p.values() for t in s}
