"""The five test gestures that every version is rendered with."""
from pathlib import Path

import numpy as np
import soundfile as sf

from seawaves.common.config import SR

SCENARIOS = ("01_far", "02_near", "03_approach_withdraw", "04_touch_only", "05_combined")
STEMS = ("mix", "background", "waves")

# name: (length, sensor points [(s, value)], touches [(start s, length s)]).
# Between two points the sensor moves along a raised cosine, like a hand.
# A bank wave lasts 4 to 10 s.
_SPEC = {
    "01_far": (20, [(0, 0)], []),
    "02_near": (20, [(0, 1)], []),
    # rest, 8 s approach, hold, 8 s withdraw, rest
    "03_approach_withdraw": (30, [(4, 0), (12, 1), (17, 1), (25, 0)], []),
    # tap, long hold, medium touch; each wave can end before the next touch
    "04_touch_only": (30, [], [(1.0, 0.2), (11.0, 3.0), (19.5, 1.0)]),
    # approach 4-12 s; a single touch; a tap retriggered 2 s later, while its
    # wave is still playing; a last touch whose wave overlaps the withdrawal
    "05_combined": (60, [(4, 0), (12, 1), (46, 1), (54, 0)],
                    [(16.0, 1.0), (29.0, 0.3), (31.0, 0.5), (43.0, 2.0)]),
}


def controls(name: str):
    """(sensor, gate), float32 at 48 kHz. Sensor is 1 wherever gate is 1."""
    seconds, points, touches = _SPEC[name]
    n = seconds * SR
    gate = np.zeros(n, dtype=np.float32)
    for start, length in touches:
        a = int(round(start * SR))
        gate[a:a + int(round(length * SR))] = 1.0
    if not points:
        return gate.copy(), gate
    t = np.arange(n) / SR
    sensor = np.full(n, points[0][1], dtype=np.float64)
    for (t0, v0), (t1, v1) in zip(points, points[1:]):
        x = np.clip((t - t0) / (t1 - t0), 0.0, 1.0)
        sensor += (v1 - v0) * (0.5 - 0.5 * np.cos(np.pi * x))
    sensor = np.clip(sensor, 0.0, 1.0).astype(np.float32)
    sensor[gate > 0.5] = 1.0
    return sensor, gate


def write_control_wav(name: str, path) -> None:
    """2-channel float32 wav ``[sensor, gate]`` at 48 kHz."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.stack(controls(name), axis=1), SR, subtype="FLOAT")
