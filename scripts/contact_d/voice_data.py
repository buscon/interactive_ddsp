"""Dev-only participant voice loader (docs/contact_d/INTERFACE_VOICES.md, sections 2-4)."""
from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path
import sys
import wave

import numpy as np

sys.path.append(str(Path(__file__).resolve().parent))
from data import SEALED, SPLITS, _manifest  # noqa: E402
from readiness import SUM, safe_read  # noqa: E402

CONTROL_NAMES = ("reed", "pad", "pulse", "glass", "active", "x", "y", "speed")
SAMPLE_RATE, HOP, FRAMES = 48000, 480, 2000
SAMPLES = FRAMES * HOP
MARKER = 960  # no limiter shift: voices do not pass through the limiter
TICKS, FRAMES_PER_TICK, TICK_SAMPLES = 400, 5, 2400
MAX_SPEED = 2.5
UNIT_MAX = 1 + 1e-6
RAW_FILES = ("stems.wav", "stems.wav.sync.csv", "ticks.jsonl")


@dataclass(frozen=True)
class VoiceTake:
    take_id: str
    package: str
    family: str
    split: str             # "train" | "val"
    voice: int             # 0 | 1
    controls: np.ndarray   # float32 [2000, 8]
    audio: np.ndarray      # float32 [2, 960000]


def _checksums(root):
    """SHA256SUMS as {name: [digests]}; only names that are asked for are ever opened."""
    sums = {}
    for line in safe_read(root, "SHA256SUMS").decode("utf-8").splitlines():
        match = SUM.fullmatch(line)
        if match:
            sums.setdefault(match[2], []).append(match[1].lower())
    return sums


def _raw(root, take, name, sums):
    if take in SEALED:
        raise ValueError("sealed take refused")
    relative = f"raw/{take}/{name}"
    listed = sums.get(relative, [])
    if len(listed) != 1:
        raise ValueError(f"{take}: {name} needs exactly one SHA256SUMS entry")
    content = safe_read(root, relative)
    if hashlib.sha256(content).hexdigest() != listed[0]:
        raise ValueError(f"{take}: {name} differs from SHA256SUMS")
    return content


def _tick_row(take, values):
    """One voice's raw tick values as the eight model controls."""
    if (not isinstance(values, list) or len(values) not in (5, 8)
            or not all(type(v) in (int, float) for v in values)):
        raise ValueError(f"{take}: a voice needs 5 or 8 numeric values")
    row = np.zeros(8, dtype=np.float64)
    row[:len(values)] = values
    unit = row[[0, 1, 2, 3, 5, 6]]
    if not (np.isfinite(row).all() and (unit >= 0).all() and (unit <= UNIT_MAX).all()):
        raise ValueError(f"{take}: zone weight or position out of range")
    if row[4] not in (0, 1):
        raise ValueError(f"{take}: active must be 0 or 1")
    if row[7] < 0:
        raise ValueError(f"{take}: speed must be >= 0")
    row[:7] = np.minimum(row[:7], 1)
    row[7] = min(row[7], MAX_SPEED) / MAX_SPEED
    return row


def _controls(take, content, voice):
    ticks = [json.loads(line) for line in content.decode("utf-8").splitlines()]
    if [t["sequence"] for t in ticks] != list(range(TICKS)):
        raise ValueError(f"{take}: ticks.jsonl needs sequences 0..{TICKS - 1}")
    rows = []
    for tick in ticks:
        voices = tick["voices"]
        if not isinstance(voices, list) or len(voices) != 2:
            raise ValueError(f"{take}: every tick needs two voices")
        rows.append([_tick_row(take, values) for values in voices][voice])
    return np.repeat(np.array(rows, dtype=np.float32), FRAMES_PER_TICK, axis=0)


def _check_marker(take, content):
    rows = content.decode("utf-8").splitlines()[:2]
    if rows != ["sequence,sample_frame", f"0,{MARKER}"]:
        raise ValueError(f"{take}: first sync marker must be {MARKER}")


def _audio(take, content, voice):
    with wave.open(io.BytesIO(content)) as w:
        header = (w.getnchannels(), w.getsampwidth(), w.getframerate())
        if header != (6, 3, SAMPLE_RATE) or w.getnframes() < MARKER + SAMPLES:
            raise ValueError(f"{take}: stems.wav must be long enough 6-channel PCM24 48 kHz")
        w.setpos(MARKER)
        data = w.readframes(SAMPLES)
    if len(data) != 18 * SAMPLES:
        raise ValueError(f"{take}: stems.wav is truncated")
    pair = np.frombuffer(data, np.uint8).reshape(SAMPLES, 6, 3)[:, 2 * voice:2 * voice + 2]
    # int24 little-endian into the top three bytes of int32, then / 2^31 == int24 / 2^23
    wide = np.zeros((SAMPLES, 2, 4), dtype=np.uint8)
    wide[..., 1:] = pair
    return (wide.view("<i4")[..., 0].T / 2 ** 31).astype(np.float32)


def load_voice(d1_root, d2_root, voice: int, split: str) -> list[VoiceTake]:
    """Load one voice of one development split from both packages, sorted by take_id."""
    if voice not in (0, 1):
        raise ValueError("voice must be 0 or 1")
    if split not in ("train", "val"):
        raise ValueError("split must be 'train' or 'val'")
    roots = {"D1": d1_root, "D2": d2_root}
    labels = {package: _manifest(root, package) for package, root in roots.items()}
    families = {name: {f for rows in labels.values() for s, f in rows.values() if s == name}
                for name in ("train", "val")}
    if families["train"] & families["val"]:
        raise ValueError("family present in both train and val")
    sums = {package: _checksums(root) for package, root in roots.items()}
    takes = []
    for take, package in sorted((t, p) for p in roots for t in SPLITS[p][split]):
        stems, sync, ticks = (_raw(roots[package], take, name, sums[package])
                              for name in RAW_FILES)
        _check_marker(take, sync)
        takes.append(VoiceTake(take, package, labels[package][take][1], split, int(voice),
                               _controls(take, ticks, voice), _audio(take, stems, voice)))
    return takes


def alignment_report(takes_with_raw) -> list[dict]:
    """Per take: first non-zero target sample against 2400 * first active tick.

    ok: offset within [0, 16]; a never-active voice needs an all-zero target.
    """
    report = []
    for take in takes_with_raw:
        active = np.flatnonzero(take.controls[:, CONTROL_NAMES.index("active")] == 1)
        audible = np.flatnonzero((take.audio != 0).any(axis=0))
        tick = int(active[0]) // FRAMES_PER_TICK if active.size else None
        first = int(audible[0]) if audible.size else None
        offset = None if tick is None or first is None else first - TICK_SAMPLES * tick
        ok = first is None if tick is None else offset is not None and 0 <= offset <= 16
        report.append(dict(take_id=take.take_id, package=take.package, voice=take.voice,
                           first_active_tick=tick, first_audible_sample=first,
                           offset=offset, never_active=tick is None, ok=ok))
    return report
