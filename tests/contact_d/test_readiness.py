"""Synthetic-only tests. The fixture uses the real field names, scaled down to 8 ticks."""
import csv
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import wave

import numpy as np
import pytest

SCRIPT = Path(__file__).parents[2] / "scripts/contact_d/readiness.py"
spec = importlib.util.spec_from_file_location("readiness", SCRIPT)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)

REAL_GEOMETRY = (audit.RATE, audit.BLOCK, audit.PERIOD, audit.N_TICKS,
                 audit.MARKER, audit.LIMITER, audit.AUDIO_START)
audit.N_TICKS = N = 8  # private module instance; keeps fixtures small
FRAMES, SAMPLES = N * 5, N * 2400
SEALED = [f"contactD_curve_{i:03d}" for i in range(25, 31)]
CHANNELS = ["distance_m", "smooth_m", "valid", "gate", "pitch_hz",
            "close_hold", "tension", "armed", "gong_decay"]
T1, T2 = "contactD_curve_001", "contactD_curve_002"  # T1 has a gong, T2 has none
P1, P2 = "contactD_curve_031", "contactD_curve_032"  # first D2 pair


def sha(data):
    return hashlib.sha256(data).hexdigest()


def wav_bytes(channels, width, frames):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setparams((channels, width, 48000, 0, "NONE", "NONE"))
        out.writeframes(frames)
    return buffer.getvalue()


def shared_signal(seed):
    total = audio_total = 1440 + SAMPLES
    x = ((np.arange(audio_total) * 7919 + seed * 1009) % 100001) - 50000
    x[1440:1444] = [(1 << 23) - 2, -(1 << 23) + 1, 384, -384]  # clipping and rounding
    return x.astype(np.int32)[:total]


def stems_bytes(x, right=None):
    pcm = np.zeros((len(x), 6, 3), dtype=np.uint8)
    for channel, signal in ((4, x), (5, x if right is None else right)):
        for byte in range(3):
            pcm[:, channel, byte] = (signal >> (8 * byte)) & 255
    return wav_bytes(6, 3, pcm.tobytes())


def write_take(root, take, split, family, scenario, seed, gong):
    ddsp, raw = root / "ddsp" / take, root / "raw" / take
    ddsp.mkdir(parents=True)
    raw.mkdir(parents=True)
    # tick 0 invalid; a gong take is inside (0.70 is inside) for 1-3 and leaves at 4-5.
    distance = [-1.0] + ([0.5, 0.7, 0.7] if gong else [1.0] * 3) + [1.0] * (N - 4)
    valid = [False] + [True] * (N - 1)
    gong_ticks = [5] if gong else []
    samples = [i * 2400 for i in gong_ticks]
    rows = [[d, d, float(v), float(v), 329.62756, 0.0, 0.0, 0.0, 0.0]
            for d, v in zip(distance, valid)]
    text = "timestamp," + ",".join(CHANNELS) + "\n"
    text += "".join(f"{i / 20}," + ",".join(str(np.float32(v)) for v in row) + "\n"
                    for i, row in enumerate(rows))
    (ddsp / "controls.csv").write_text(text)
    np.savez(ddsp / "aligned_controls.npz",
             controls=np.repeat(np.array(rows, np.float32), 5, axis=0),
             valid_mask=np.ones((FRAMES, 9), dtype=bool),
             frame_times_s=np.arange(FRAMES) * 480 / 48000,
             channel_names=np.array(CHANNELS),
             audio_sample_bounds=np.array([0, SAMPLES], np.int64))
    onset = np.zeros(FRAMES, dtype=np.uint8)
    onset[[s // 480 for s in samples]] = 1
    np.savez(ddsp / "events.npz", gong_samples=np.array(samples, np.int64), gong_onset=onset)
    x = shared_signal(seed)
    (raw / "stems.wav").write_bytes(stems_bytes(x))
    mono = np.rint(x[1440:] / 256).clip(-32768, 32767).astype("<i2")
    (ddsp / "audio.wav").write_bytes(wav_bytes(1, 2, mono.tobytes()))
    (raw / "ticks.jsonl").write_text("".join(
        json.dumps({"sequence": i, "valid": valid[i], "gong": i in gong_ticks}) + "\n"
        for i in range(N)))
    (raw / "stems.wav.sync.csv").write_text(
        "sequence,sample_frame\n" + "".join(f"{i},{960 + i * 2400}\n" for i in range(N)))
    (ddsp / "take.json").write_text(json.dumps({"take_id": take}))
    validation = {"raw_frames": 1440 + SAMPLES, "ticks": N, "first_marker": 960,
                  "end_frame": 960 + SAMPLES, "limiter_latency": 480, "audio_start": 1440,
                  "audio_end": 1440 + SAMPLES, "gong_samples": samples, "gongs": len(samples),
                  "n_frames": FRAMES, "invalid_frames": 5}
    contact = dict(validation, events_sha256=sha((ddsp / "events.npz").read_bytes()),
                   raw_sha256={n: sha((raw / n).read_bytes())
                               for n in ("ticks.jsonl", "stems.wav", "stems.wav.sync.csv")})
    manifest = {
        "take_id": take, "split": split,
        "dataset_role": "portable_paired_take_aligned_v1_not_sentire_trainer_ready",
        "sample_rate_hz": 48000, "frame_rate_hz": 100, "block_size_samples": 480,
        "frame_sampling_convention": "frame_start_zoh", "n_frames": FRAMES,
        "audio_sample_bounds": [0, SAMPLES], "raw_audio_samples": SAMPLES,
        "channels": [{"name": c} for c in CHANNELS], "contact": contact,
        "source_provenance": {
            "manifest_filename": "take.json",
            "manifest_sha256": sha((ddsp / "take.json").read_bytes()),
            "audio_sha256": sha((ddsp / "audio.wav").read_bytes()),
            "controls_sha256": sha((ddsp / "controls.csv").read_bytes())}}
    (ddsp / "alignment_manifest.json").write_text(json.dumps(manifest))
    return {"take": take, "split": split, "family": family, "scenario_name": scenario,
            "seed": seed, "sample_rate": 48000, "start_sample": 960,
            "control_end_exclusive": 960 + SAMPLES, "gongs": len(samples),
            "gong_ticks": gong_ticks, "gong_frames": [s + 960 for s in samples],
            "validation": validation}


def build(root, d1):
    records = []
    if d1:
        for i in range(1, 25):
            split = "train" if i <= 18 else "val"
            records.append(write_take(root, f"contactD_curve_{i:03d}", split,
                                      f"{split}_{i % 3}", f"s{i}", i, gong=i % 4 == 1))
        for i, take in enumerate(SEALED):
            records.append({"take": take, "split": "test", "family": f"held_{i % 2}"})
            for tree in ("raw", "ddsp"):
                (root / tree / take).mkdir(parents=True)
                (root / tree / take / "payload").write_bytes(b"SEALED " + take.encode())
    else:
        for i in range(31, 55):
            k = (i - 31) // 2
            split = "val" if k in (1, 3) else "train"
            records.append(write_take(root, f"contactD_curve_{i:03d}", split, f"pair{k:02d}",
                                      f"pair{k:02d}_{i % 2}", 65000 + k, gong=i % 4 == 0))
    (root / "manifest.json").write_text(json.dumps(records))
    events = "take,render_utc,split,t_s,target_sample,raw_gong_sample,raw_shared_sample\n"
    for r in records:
        for s in r.get("validation", {}).get("gong_samples", []):
            events += f"{r['take']},now,{r['split']},{s / 48000},{s},{s + 960},{s + 1440}\n"
    if d1:
        events += f"{SEALED[0]},now,test,not,a,number,row\n"  # dropped on load
    (root / "events.csv").write_text(events)
    package = ["manifest.json", "events.csv"]
    if not d1:
        (root / "pair_checks.csv").write_text("take,split,scenario\n" + "".join(
            f"{r['take']},{r['split']},{r['scenario_name']}\n" for r in records))
        package.append("pair_checks.csv")
    names = package + sorted(str(p.relative_to(root)) for tree in ("raw", "ddsp")
                             for p in (root / tree).glob("*/*"))
    (root / "SHA256SUMS").write_text(
        "".join(f"{sha((root / n).read_bytes())}  {n}\n" for n in names))


class Package:
    """Journals every change so one session-wide fixture can be restored."""

    def __init__(self, root):
        self.root, self.saved = root, {}

    def path(self, name):
        path = self.root / name
        if name not in self.saved:
            self.saved[name] = path.read_bytes() if path.is_file() else None
        return path

    def restore(self):
        for name, data in self.saved.items():
            path = self.root / name
            if path.is_symlink() or path.is_file():
                path.unlink()
            if data is not None:
                path.write_bytes(data)
        self.saved = {}

    def write(self, name, data, rehash=True):
        self.path(name).write_bytes(data)
        if rehash:
            self.sum_line(name, sha(data))

    def sum_line(self, name, digest):
        sums = self.path("SHA256SUMS")
        lines = [line for line in sums.read_text().splitlines() if not line.endswith("  " + name)]
        if digest:
            lines.append(f"{digest}  {name}")
        sums.write_text("\n".join(lines) + "\n")

    def text(self, name, old, new, rehash=True):
        content = (self.root / name).read_text()
        assert old in content, (name, old)
        self.write(name, content.replace(old, new, 1).encode(), rehash)

    def json(self, name, mutate):
        doc = json.loads((self.root / name).read_text())
        mutate(doc)
        self.write(name, json.dumps(doc).encode())

    def manifest(self, take, mutate):
        self.json("manifest.json", lambda rows: mutate(next(r for r in rows if r["take"] == take)))

    def aligned(self, take, mutate):
        self.json(f"ddsp/{take}/alignment_manifest.json", mutate)

    def npz(self, take, name, mutate, digest_key=None):
        rel = f"ddsp/{take}/{name}"
        with np.load(self.root / rel) as archive:
            arrays = {k: archive[k] for k in archive.files}
        mutate(arrays)
        buffer = io.BytesIO()
        np.savez(buffer, **arrays)
        self.write(rel, buffer.getvalue())
        if digest_key:
            self.aligned(take, lambda d: d["contact"].update({digest_key: sha(buffer.getvalue())}))

    def raw(self, take, name, data, manifest=True, sums=True):
        self.write(f"raw/{take}/{name}", data, rehash=sums)
        if manifest:
            self.aligned(take, lambda d: d["contact"]["raw_sha256"].update({name: sha(data)}))

    def raw_text(self, take, name, old, new, **kwargs):
        content = (self.root / f"raw/{take}/{name}").read_text()
        assert old in content, (name, old)
        self.raw(take, name, content.replace(old, new, 1).encode(), **kwargs)

    def provenance(self, take, name, key, data):
        self.write(f"ddsp/{take}/{name}", data)
        self.aligned(take, lambda d: d["source_provenance"].update({key: sha(data)}))

    def controls(self, take, tick, channel, value):
        """Change one reading consistently in controls.csv and aligned_controls.npz."""
        rows = list(csv.reader(io.StringIO((self.root / f"ddsp/{take}/controls.csv").read_text())))
        rows[tick + 1][1 + CHANNELS.index(channel)] = str(value)
        self.provenance(take, "controls.csv", "controls_sha256",
                        "".join(",".join(r) + "\n" for r in rows).encode())
        self.npz(take, "aligned_controls.npz", lambda a: a["controls"].__setitem__(
            (slice(tick * 5, tick * 5 + 5), CHANNELS.index(channel)), value))


@pytest.fixture(scope="session")
def built(tmp_path_factory):
    base = tmp_path_factory.mktemp("packages")
    build(base / "d1", True)
    build(base / "d2", False)
    return base


@pytest.fixture
def pkgs(built):
    packages = Package(built / "d1"), Package(built / "d2")
    yield packages
    for package in packages:
        package.restore()


def run(pkgs):
    return audit.run(pkgs[0].root, pkgs[1].root)


def gate_of(result, package, name):
    if package is None:
        return result["checks"][name]
    return result["packages"][package]["checks"][name]


def test_real_geometry_and_inventory():
    assert REAL_GEOMETRY == (48000, 480, 2400, 400, 960, 480, 1440)
    assert sorted(audit.SEALED) == SEALED
    assert sorted(audit.D1_DEV) == [f"contactD_curve_{i:03d}" for i in range(1, 25)]
    assert sorted(audit.D2_DEV) == [f"contactD_curve_{i:03d}" for i in range(31, 55)]


def test_positive_fixture_is_ready_and_reports_role(pkgs):
    result = run(pkgs)
    everything = [c for p in result["packages"].values() for c in p["checks"].values()]
    assert [c for c in everything + list(result["checks"].values()) if c["status"] != "PASS"] == []
    assert result["status"] == "READY_FOR_DEV"
    assert result["training_readiness"] == "NOT_CLAIMED"
    assert result["packages"]["D1"]["skipped_test_entries"] == 12
    assert result["packages"]["D1"]["dataset_role"] == [
        "portable_paired_take_aligned_v1_not_sentire_trainer_ready"]
    assert "caveats" not in result and "matched_pairs" not in result["packages"]["D1"]["checks"]


def test_sealed_never_opened_listed_or_hashed(pkgs, monkeypatch):
    original_open, original_hash = os.open, hashlib.sha256
    opened = []

    def open_spy(path, *args, **kwargs):
        opened.append(str(path))
        assert not any(take in str(path) for take in SEALED), str(path)
        return original_open(path, *args, **kwargs)

    def hash_spy(data=b""):
        assert not data.startswith(b"SEALED ")
        return original_hash(data)

    def forbidden(*args, **kwargs):
        raise AssertionError("no directory listing")

    monkeypatch.setattr(os, "open", open_spy)
    monkeypatch.setattr(os, "listdir", forbidden)
    monkeypatch.setattr(os, "scandir", forbidden)
    monkeypatch.setattr(audit.hashlib, "sha256", hash_spy)
    assert run(pkgs)["status"] == "READY_FOR_DEV"
    assert opened


@pytest.mark.parametrize("take", SEALED)
def test_safe_read_refuses_sealed_components(pkgs, take, tmp_path):
    for relative in (f"ddsp/{take}/payload", f"raw/{take}/payload", f"ddsp/x_{take}"):
        with pytest.raises(ValueError, match="sealed"):
            audit.safe_read(pkgs[0].root, relative)
    with pytest.raises(ValueError, match="sealed"):
        audit.safe_read(tmp_path / take, "x")


def _rows(mutate):
    return lambda d1, d2: d1.json("manifest.json", mutate)


@pytest.mark.parametrize("mutate,fragment", [
    (lambda rows: rows.__setitem__(0, 5), "list of records"),
    (lambda rows: rows.pop(), "fixed inventory"),
    (lambda rows: rows.append(dict(rows[0])), "fixed inventory"),
    (lambda rows: rows[0].update(take="contactD_curve_099"), "fixed inventory"),
    (lambda rows: rows[0].update(take=SEALED[0]), "fixed inventory"),
    (lambda rows: (rows[0].update(split="test"), rows[24].update(split="train")), "sealed set"),
    (lambda rows: rows[0].update(split="dev"), "train or val"),
    (lambda rows: [r.update(split="train") for r in rows[:24]], "nonempty"),
])
def test_bad_inventory_stops_before_any_payload(pkgs, monkeypatch, mutate, fragment):
    pkgs[0].json("manifest.json", mutate)
    read, original = [], audit.safe_read

    def spy(root, relative):
        read.append(relative)
        return original(root, relative)

    monkeypatch.setattr(audit, "safe_read", spy)
    result = run(pkgs)
    split = gate_of(result, "D1", "split")
    assert split["status"] == "FAIL" and fragment in split["detail"]
    assert read == ["manifest.json", "manifest.json"]
    for package, names in (("D1", audit.D1_GATES), ("D2", audit.D2_GATES)):
        for name in names[1:]:
            assert gate_of(result, package, name)["status"] == "UNVERIFIABLE", name
    assert gate_of(result, None, "test_family_disjoint")["status"] == "UNVERIFIABLE"
    assert result["status"] == "NOT_READY"


def contact_set(key, value):
    return lambda d1, d2: d1.aligned(T1, lambda d: d["contact"].update({key: value}))


def validation_set(key, value):
    return lambda d1, d2: d1.manifest(T1, lambda r: r["validation"].update({key: value}))


def record_set(key, value, take=T1):
    return lambda d1, d2: d1.manifest(take, lambda r: r.update({key: value}))


def manifest_set(key, value):
    return lambda d1, d2: d1.aligned(T1, lambda d: d.update({key: value}))


def provenance_set(key, value):
    return lambda d1, d2: d1.aligned(T1, lambda d: d["source_provenance"].update({key: value}))


def controls_npz(key, mutate):
    return lambda d1, d2: d1.npz(T1, "aligned_controls.npz",
                                 lambda a: a.__setitem__(key, mutate(a[key])))


def events_npz(key, value):
    return lambda d1, d2: d1.npz(T1, "events.npz", lambda a: a.__setitem__(key, value),
                                 digest_key="events_sha256")


def controls_csv(old, new):
    def tamper(d1, d2):
        data = (d1.root / f"ddsp/{T1}/controls.csv").read_text()
        assert old in data
        d1.provenance(T1, "controls.csv", "controls_sha256", data.replace(old, new, 1).encode())
    return tamper


def patched(index, value):
    def mutate(array):
        array = array.copy()
        array[index] = value
        return array
    return mutate


def reading(*changes):
    return lambda d1, d2: [d1.controls(T1, *change) for change in changes]


def csv_field(column, value):
    def tamper(d1, d2):
        lines = (d1.root / "events.csv").read_text().splitlines()
        fields = lines[1].split(",")
        fields[column] = value
        lines[1] = ",".join(fields)
        d1.write("events.csv", ("\n".join(lines) + "\n").encode())
    return tamper


def pair(mutate_records=None, csv_change=None):
    def tamper(d1, d2):
        if mutate_records:
            d2.json("manifest.json", mutate_records)
        if csv_change:
            d2.text("pair_checks.csv", *csv_change)
    return tamper


def straddle(d1, d2):
    d2.manifest(P1, lambda r: r.update(split="val"))
    d2.text("pair_checks.csv", f"{P1},train", f"{P1},val")


def new_audio(channels=1, frames=SAMPLES, flip=False):
    def tamper(d1, d2):
        data = bytearray((d1.root / f"ddsp/{T1}/audio.wav").read_bytes()[44:])
        if flip:
            data[100] ^= 1
        data = bytes(data[:frames * 2]) * channels
        d1.provenance(T1, "audio.wav", "audio_sha256", wav_bytes(channels, 2, data))
    return tamper


def new_stems(make):
    return lambda d1, d2: d1.raw(T1, "stems.wav", make(shared_signal(1)))


def sum_tamper(name, digest):
    return lambda d1, d2: d1.sum_line(name, digest)


def symlink(name):
    def tamper(d1, d2):
        path = d1.path(name)
        path.unlink()
        path.symlink_to("/etc/passwd")
    return tamper


AL, CO, EV, PR, AU, MP = "alignment", "controls", "events", "event_provenance", "audio", \
    "matched_pairs"
GEOMETRY = ("first_marker", "end_frame", "limiter_latency", "audio_start", "audio_end",
            "n_frames", "ticks")
TAMPERS = [
    *[(AL, contact_set(k, 0), f"contact.{k}=0") for k in GEOMETRY],
    *[(AL, validation_set(k, 0), f"validation.{k}=0") for k in GEOMETRY],
    (AL, contact_set("audio_start", 2880), "contact.audio_start=2880, expected 1440"),
    (AL, manifest_set("take_id", T2), "take_id="),
    (AL, manifest_set("split", "val"), "split='val'"),
    (AL, record_set("sample_rate", 44100), "record.sample_rate=44100"),
    (AL, record_set("start_sample", 961), "record.start_sample=961, expected 960"),
    (AL, record_set("control_end_exclusive", 1), "record.control_end_exclusive=1"),
    *[(AL, manifest_set(k, 1), f"{k}=1") for k in (
        "sample_rate_hz", "frame_rate_hz", "block_size_samples", "n_frames",
        "audio_sample_bounds", "raw_audio_samples", "frame_sampling_convention")],
    (AL, provenance_set("manifest_filename", "x"), "manifest_filename"),
    *[(AL, provenance_set(k, "0" * 64), f"source_provenance.{k} mismatch")
      for k in ("audio_sha256", "controls_sha256", "manifest_sha256")],

    (CO, controls_npz("channel_names", lambda a: a[::-1]), "npz channel_names"),
    (CO, lambda d1, d2: d1.aligned(T1, lambda d: d["channels"].reverse()), "manifest channels"),
    (CO, controls_npz("controls", lambda a: a[:-1]), "array shape"),
    (CO, controls_npz("valid_mask", patched((0, 0), False)), "state coverage"),
    (CO, controls_npz("frame_times_s", lambda a: a + 0.01), "frame-start grid"),
    (CO, controls_npz("audio_sample_bounds", lambda a: a + 1), "npz audio_sample_bounds"),
    (CO, controls_npz("controls", patched((2, 0), np.inf)), "non-finite"),
    (CO, controls_csv("distance_m,smooth_m", "smooth_m,distance_m"), "header"),
    (CO, controls_csv("\n0.0,", "\n0.0,0.0,"), "complete rows"),
    (CO, controls_csv("\n0.05,", "\n0.06,"), "20 Hz grid"),
    (CO, controls_npz("controls", patched((4, 0), 9.0)), "frame-start ZOH"),
    (CO, reading((6, "valid", 2.0), (6, "gate", 2.0)), "not boolean"),
    (CO, reading((6, "gate", 0.0)), "valid and gate disagree"),
    (CO, reading((6, "distance_m", -1.0)), "distance_m<0"),
    (CO, contact_set("invalid_frames", 0), "contact.invalid_frames=0"),
    (CO, validation_set("invalid_frames", 0), "validation.invalid_frames=0"),

    (EV, events_npz("gong_samples", np.array([12000.0])), "integer array"),
    (EV, events_npz("gong_samples", np.array([-1])), "negative gong"),
    (EV, events_npz("gong_samples", np.array([SAMPLES - 1])), "after the last frame start"),
    (EV, events_npz("gong_onset", np.zeros(FRAMES, np.uint8)), "impulse grid"),
    (EV, contact_set("events_sha256", "0" * 64), "contact.events_sha256"),
    (EV, contact_set("gong_samples", [1]), "contact.gong_samples"),
    (EV, validation_set("gong_samples", [1]), "validation.gong_samples"),
    (EV, contact_set("gongs", 2), "contact.gongs"),
    (EV, record_set("gongs", 2), "record.gongs"),
    (EV, validation_set("gongs", 2), "validation.gongs"),
    (EV, record_set("gong_frames", [13440]), "record.gong_frames=[13440]"),
    (EV, lambda d1, d2: d1.text("events.csv", f"{T1},", "other,"), "row count"),
    (EV, csv_field(2, "val"), "events.csv split"),
    (EV, csv_field(3, "9.0"), "events.csv t_s"),
    (EV, csv_field(4, "1"), "events.csv target_sample=1"),
    (EV, csv_field(5, "1"), "events.csv raw_gong_sample=1"),
    (EV, csv_field(6, "12960"), "events.csv raw_shared_sample=12960, expected 13440"),

    *[(PR, lambda d1, d2, n=n: d1.raw(T1, n, b"x", manifest=False), f"{n} differs from contact")
      for n in ("ticks.jsonl", "stems.wav.sync.csv")],
    *[(PR, lambda d1, d2, n=n: d1.raw_text(T1, n, "1", "1 ", sums=False),
       f"{n} differs from SHA256SUMS") for n in ("ticks.jsonl", "stems.wav.sync.csv")],
    (PR, lambda d1, d2: d1.raw_text(T1, "stems.wav.sync.csv", "sample_frame", "frame"), "header"),
    (PR, lambda d1, d2: d1.raw_text(T1, "ticks.jsonl", '"sequence": 7', '"sequence": 8'),
     "ticks.jsonl is not 8 contiguous"),
    (PR, lambda d1, d2: d1.raw_text(T1, "stems.wav.sync.csv", "\n7,", "\n8,"),
     "sync.csv is not 8 contiguous"),
    (PR, lambda d1, d2: d1.raw_text(T1, "stems.wav.sync.csv", "0,960", "0,961"), "first marker"),
    (PR, lambda d1, d2: d1.raw_text(T1, "ticks.jsonl", "true", "false"), "ticks valid"),
    (PR, record_set("gong_ticks", [4]), "gong_ticks"),
    (PR, lambda d1, d2: d1.raw_text(T1, "stems.wav.sync.csv", "5,12960", "5,12961"),
     "sync frames of gong ticks"),
    (PR, reading((2, "distance_m", 1.0)), "replay differs"),

    (AU, lambda d1, d2: d1.raw(T1, "stems.wav", b"x", manifest=False),
     "stems.wav differs from contact"),
    (AU, lambda d1, d2: d1.raw(T1, "stems.wav", b"x", sums=False),
     "stems.wav differs from SHA256SUMS"),
    (AU, new_stems(lambda x: wav_bytes(1, 2, b"\0\0")), "six-channel PCM24"),
    (AU, new_stems(lambda x: stems_bytes(x[:-1])), "too short"),
    (AU, new_stems(lambda x: stems_bytes(x, x + 1)), "channels differ"),
    (AU, new_audio(channels=2), "mono PCM16"),
    (AU, new_audio(frames=SAMPLES - 1), "frames"),
    (AU, new_audio(flip=True), "differs from the raw shared stem"),

    (MP, pair(lambda rows: rows[2].update(family="pair00")), "exactly two takes"),
    (MP, straddle, "straddles splits"),
    (MP, pair(lambda rows: rows[0].update(seed=1)), "different seeds"),
    (MP, pair(lambda rows: rows[0].update(scenario_name=rows[1]["scenario_name"])), "repeats"),
    (MP, pair(csv_change=(P1, SEALED[0])), "takes differ"),
    (MP, pair(csv_change=("pair00_1", "other")), "scenario differs"),
    (MP, pair(csv_change=(f"{P1},train", f"{P1},val")), "split differs"),

    ("checksums", sum_tamper("events.csv", "0" * 64), "checksum mismatch: events.csv"),
    ("checksums", sum_tamper("manifest.json", "0" * 64), "checksum mismatch: manifest.json"),
    ("checksums", sum_tamper(f"raw/{T1}/stems.wav", "0" * 64), "checksum mismatch: raw/"),
    ("checksums", lambda d1, d2: d1.path("SHA256SUMS").write_text("garbage\n"), "malformed"),
    ("checksums", sum_tamper(f"ddsp/{T1}/../x", "0" * 64), "unsafe checksum path"),
    ("checksums", lambda d1, d2: d1.text(
        "SHA256SUMS", "  events.csv\n", f"  events.csv\n{'0' * 64}  events.csv\n", rehash=False),
     "duplicate checksum path"),
    ("checksums", sum_tamper(f"ddsp/{T1}/{SEALED[0]}", "0" * 64), "sealed identity"),
    ("checksums", symlink(f"ddsp/{T1}/take.json"), "symlink rejected"),
    ("checksum_completeness", sum_tamper(f"ddsp/{T1}/audio.wav", None), "audio.wav"),
    *[("checksum_completeness", sum_tamper(f"raw/{T1}/{n}", None), n)
      for n in ("ticks.jsonl", "stems.wav", "stems.wav.sync.csv")],
    ("checksum_completeness", sum_tamper("events.csv", None), "events.csv"),
    ("checksum_completeness", sum_tamper("manifest.json", None), "manifest.json"),
]


@pytest.mark.parametrize("name,tamper,fragment", TAMPERS,
                         ids=[f"{i}-{t[0]}" for i, t in enumerate(TAMPERS)])
def test_each_check_is_load_bearing(pkgs, name, tamper, fragment):
    tamper(*pkgs)
    result = run(pkgs)
    got = gate_of(result, "D2" if name == MP else "D1", name)
    assert got["status"] == "FAIL", got
    assert fragment in got["detail"], got
    assert result["status"] == "NOT_READY"


def test_d2_pair_checksum_is_required(pkgs):
    pkgs[1].sum_line("pair_checks.csv", None)
    got = gate_of(run(pkgs), "D2", "checksum_completeness")
    assert got["status"] == "FAIL" and "pair_checks.csv" in got["detail"]


@pytest.mark.parametrize("package,take,family,name,status", [
    (1, P1, "val_0", "development_family_grouping", "FAIL"),
    (0, SEALED[0], "train_0", "test_family_disjoint", "FAIL"),
    (0, SEALED[0], "pair01", "test_family_disjoint", "FAIL"),
    (0, SEALED[0], None, "test_family_disjoint", "UNVERIFIABLE"),
    (0, T1, " train_1 ", "development_family_grouping", "UNVERIFIABLE"),
])
def test_family_gates(pkgs, package, take, family, name, status):
    pkgs[package].manifest(take, lambda r: r.update(family=family))
    result = run(pkgs)
    assert result["checks"][name]["status"] == status
    assert result["status"] == "NOT_READY"


@pytest.mark.parametrize("tamper,package,name", [
    (lambda d1, d2: d1.path(f"ddsp/{T1}/alignment_manifest.json").unlink(), "D1", AL),
    (lambda d1, d2: d1.aligned(T1, lambda d: d["contact"].pop("raw_sha256")), "D1", PR),
    (lambda d1, d2: d1.path("events.csv").unlink(), "D1", EV),
    (lambda d1, d2: d1.path("events.csv").unlink(), "D1", "checksums"),
    (lambda d1, d2: d1.path("SHA256SUMS").unlink(), "D1", "checksums"),
    (lambda d1, d2: d2.path("pair_checks.csv").unlink(), "D2", MP),
])
def test_absent_evidence_is_unverifiable(pkgs, tamper, package, name):
    tamper(*pkgs)
    result = run(pkgs)
    assert gate_of(result, package, name)["status"] == "UNVERIFIABLE"
    assert result["status"] == "NOT_READY"


def test_late_gong_is_fail_not_index_error(pkgs):
    events_npz("gong_samples", np.array([SAMPLES - 1]))(*pkgs)
    assert gate_of(run(pkgs), "D1", EV)["status"] == "FAIL"


def test_absent_gate_and_empty_aggregate_are_unverifiable():
    assert audit.aggregate([])["status"] == "UNVERIFIABLE"
    assert audit.collect({}, ["audio"])["audio"]["status"] == "UNVERIFIABLE"


@pytest.mark.parametrize("readings,fires", [
    ([0.7, 0.7, 0.7, 0.71, 0.71], [4]),
    ([0.5, 0.5, 1.0, 1.0, 1.0], []),                     # two inside never arm
    ([0.5, 0.5, 0.5, 1.0, 0.5, 1.0], []),                # one outside resets
    ([0.5, 0.5, -1.0, 0.5, 1.0, 1.0], []),               # invalid resets arming
    ([0.5, 0.5, 0.5, 1.0, -1.0, 1.0, 1.0], []),          # invalid disarms
    ([0.5] * 3 + [1.0] * 2 + [0.5] * 3 + [1.0] * 2, [4, 9]),
])
def test_replay_rule(readings, fires):
    assert audit.replay_gongs(readings, [d >= 0 for d in readings]) == fires


def test_reader_rejects_unsafe_paths(tmp_path):
    (tmp_path / "file").write_bytes(b"x")
    os.link(tmp_path / "file", tmp_path / "hard")
    with pytest.raises(ValueError, match="singly-linked"):
        audit.safe_read(tmp_path, "hard")
    for bad in ("../escape", "/etc/passwd", "a//b"):
        with pytest.raises(ValueError, match="unsafe"):
            audit.safe_read(tmp_path, bad)
    with pytest.raises(ValueError, match="forbidden"):
        audit.safe_read(tmp_path / "v9", "x")


@pytest.mark.parametrize("name", ["manifest.json", "SHA256SUMS"])
def test_metadata_symlink_fails(pkgs, name):
    symlink(name)(*pkgs)
    gate = "split" if name == "manifest.json" else "checksums"
    assert gate_of(run(pkgs), "D1", gate)["status"] == "FAIL"


def test_cli_exit_codes_and_no_writes(pkgs, monkeypatch, tmp_path):
    argv = ["readiness.py", "--d1", str(pkgs[0].root), "--d2", str(pkgs[1].root)]
    monkeypatch.setattr(sys, "argv", argv)
    assert audit.main() == 0
    before = {p: p.stat().st_mtime_ns for p in pkgs[0].root.parent.rglob("*")}
    # A subprocess keeps the real 400-tick geometry, so the small fixture is not ready.
    process = subprocess.run([sys.executable, "-B", str(SCRIPT), *argv[1:]],
                             capture_output=True, text=True)
    assert process.returncode == 1
    assert json.loads(process.stdout)["status"] == "NOT_READY"
    assert before == {p: p.stat().st_mtime_ns for p in pkgs[0].root.parent.rglob("*")}


def test_source_hygiene():
    source = SCRIPT.read_text()
    for banned in ("listdir", "scandir", "glob", "allow_pickle=True", "/home/"):
        assert banned not in source
    assert source.count("np.load(") == 1 and "np.load(io.BytesIO" in source
