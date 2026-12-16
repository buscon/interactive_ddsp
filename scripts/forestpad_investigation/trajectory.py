"""Offline checks for newly designed synthetic forestPad controls only."""

from collections.abc import Mapping

import numpy as np


ROOT_HZ, RAW_SENSOR, TOUCH_GATE, MAPPED_PROXIMITY = 10, 8, 9, 11
SAMPLE_RATE = 48_000
MIN_HOLD = 20 * SAMPLE_RATE


def validate_synthetic(
    channels: Mapping[int, np.ndarray], *, sample_rate: int
) -> list[tuple[int, int]]:
    """Return all [start, stop) touches if coupling and minimum hold pass.

    Supply synchronized, zero-based control tracks only. This does not
    simulate the detector, certify the sweep or construct model inputs.
    """
    if sample_rate != SAMPLE_RATE:
        raise ValueError(f"expected {SAMPLE_RATE} Hz")

    length = None
    for channel in (ROOT_HZ, RAW_SENSOR, TOUCH_GATE, MAPPED_PROXIMITY):
        if channel not in channels:
            raise ValueError(f"missing channel {channel}")
        track = channels[channel]
        if not isinstance(track, np.ndarray) or track.ndim != 1 or not track.size:
            raise ValueError(f"channel {channel}: expected a nonempty vector")
        if length is not None and track.size != length:
            raise ValueError(f"channel {channel}: inconsistent sample count")
        length = track.size
        if track.dtype.kind not in "iufb" or not np.isfinite(track).all():
            raise ValueError(f"channel {channel}: expected finite real samples")

    proximity = channels[MAPPED_PROXIMITY]
    if np.shares_memory(channels[RAW_SENSOR], proximity):
        raise ValueError("raw sensor and mapped proximity must be distinct tracks")

    active = channels[TOUCH_GATE] >= 0.5
    # Unity is exactly representable; synthetic plateaus need no rounding slack.
    mismatch = active & (proximity != 1)
    if mismatch.any():
        raise ValueError(f"mapped proximity must equal 1 at touch sample {mismatch.argmax()}")

    edges = np.flatnonzero(np.diff(active, prepend=False, append=False))
    runs = list(zip(edges[::2].tolist(), edges[1::2].tolist()))
    if not any(stop - start >= MIN_HOLD for start, stop in runs):
        raise ValueError(f"need at least {MIN_HOLD} consecutive active samples")
    return runs
