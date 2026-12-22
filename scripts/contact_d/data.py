"""Dev-only Contact D loader (docs/contact_d/INTERFACE.md, sections 1-4)."""
from dataclasses import dataclass
import io
import json
from pathlib import Path
import sys
import wave

import numpy as np

sys.path.append(str(Path(__file__).resolve().parent))
from readiness import safe_read  # noqa: E402

CONTROL_NAMES = {"2ch": ("proximity", "valid"), "3ch": ("proximity", "valid", "gong")}
SAMPLE_RATE, HOP, FRAMES = 48000, 480, 2000
SAMPLES = FRAMES * HOP
CHANNELS = ("distance_m", "smooth_m", "valid", "gate", "pitch_hz", "close_hold",
            "tension", "armed", "gong_decay")


def _ids(numbers):
    return frozenset(f"contactD_curve_{n:03}" for n in numbers)


SEALED = _ids(range(25, 31))  # D1 test takes: never open, list, glob, hash or print
_D2_VAL = (33, 34, 37, 38, 53, 54)
SPLITS = {
    "D1": {"train": _ids(range(1, 19)), "val": _ids(range(19, 25))},
    "D2": {"train": _ids(n for n in range(31, 55) if n not in _D2_VAL),
           "val": _ids(_D2_VAL)},
}


@dataclass(frozen=True)
class Take:
    take_id: str
    package: str
    family: str
    split: str             # "train" | "val"
    controls: np.ndarray   # float32 [2000, C]
    audio: np.ndarray      # float32 [960000]


def _manifest(root, package):
    """Return {take_id: (split, family)} for dev takes, checked against the table."""
    expected = {take: split for split, takes in SPLITS[package].items() for take in takes}
    found = {}
    for row in json.loads(safe_read(root, "manifest.json")):
        take, split = row.get("take"), row.get("split")
        if package == "D1" and take in SEALED and split == "test":
            continue
        family = row.get("family")
        if (take not in expected or take in found or split != expected[take]
                or not isinstance(family, str) or not family):
            raise ValueError(f"{package} manifest does not match the split table")
        found[take] = (split, family)
    if found.keys() != expected.keys():
        raise ValueError(f"{package} manifest does not match the split table")
    return found


def _read_take(root, take, name):
    if take in SEALED:
        raise ValueError("sealed take refused")
    return safe_read(root, f"ddsp/{take}/{name}")


def _npz(root, take, name):
    return np.load(io.BytesIO(_read_take(root, take, name)), allow_pickle=False)


def _controls(root, take, variant):
    with _npz(root, take, "aligned_controls.npz") as z:
        names, raw, mask = z["channel_names"], z["controls"], z["valid_mask"]
    shape = (FRAMES, len(CHANNELS))
    if tuple(names.tolist()) != CHANNELS or raw.shape != shape or mask.shape != shape:
        raise ValueError(f"{take}: unexpected control layout")
    if mask.dtype != bool or not mask[:, [0, 2]].all():
        raise ValueError(f"{take}: distance_m/valid not covered on all frames")
    distance, valid = raw[:, 0], raw[:, 2]
    if not np.isin(valid, (0, 1)).all():
        raise ValueError(f"{take}: valid must be 0 or 1")
    tracked = valid == 1
    if not ((distance[tracked] >= 0) & (distance[tracked] <= 10)).all():
        raise ValueError(f"{take}: distance_m outside [0, 10] on valid frames")
    columns = [np.where(tracked, 1 - distance / 10, 0), valid]
    if variant == "3ch":
        columns.append(_gong(root, take))
    return np.stack(columns, axis=1).astype(np.float32)


def _gong(root, take):
    with _npz(root, take, "events.npz") as z:
        onset, samples = z["gong_onset"], z["gong_samples"]
    if onset.dtype != np.uint8 or onset.shape != (FRAMES,) or not (onset <= 1).all():
        raise ValueError(f"{take}: gong_onset must be uint8 0/1 with {FRAMES} frames")
    if samples.ndim != 1 or samples.dtype.kind not in "iu":
        raise ValueError(f"{take}: gong_samples must be a 1-D integer array")
    frames = [-(-int(s) // HOP) for s in samples]  # ceil
    if any(int(s) < 0 for s in samples) or any(f >= FRAMES for f in frames):
        raise ValueError(f"{take}: gong outside the take")
    if len(set(frames)) != len(frames) or sorted(frames) != np.flatnonzero(onset).tolist():
        raise ValueError(f"{take}: gong_onset does not match gong_samples")
    return onset


def _audio(root, take):
    with wave.open(io.BytesIO(_read_take(root, take, "audio.wav"))) as w:
        header = (w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes())
        data = w.readframes(SAMPLES)
    if header != (1, 2, SAMPLE_RATE, SAMPLES) or len(data) != 2 * SAMPLES:
        raise ValueError(f"{take}: audio must be mono 48 kHz PCM16, {SAMPLES} samples")
    return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768


def load_dev(d1_root, d2_root, variant: str, split: str) -> list[Take]:
    """Load one development split from both packages, sorted by take_id."""
    if variant not in CONTROL_NAMES:
        raise ValueError("variant must be '2ch' or '3ch'")
    if split not in ("train", "val"):
        raise ValueError("split must be 'train' or 'val'")
    roots = {"D1": d1_root, "D2": d2_root}
    labels = {package: _manifest(root, package) for package, root in roots.items()}
    families = {name: {f for rows in labels.values() for s, f in rows.values() if s == name}
                for name in ("train", "val")}
    if families["train"] & families["val"]:
        raise ValueError("family present in both train and val")
    wanted = sorted((take, package) for package in roots for take in SPLITS[package][split])
    return [Take(take, package, labels[package][take][1], split,
                 _controls(roots[package], take, variant), _audio(roots[package], take))
            for take, package in wanted]
