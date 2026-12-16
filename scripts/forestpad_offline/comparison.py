"""Pure sample-domain helpers for synthetic forestPad comparisons at 48 kHz."""

import numpy as np


RATE = 48_000
MIN_HOLD = 20 * RATE
HISTORICAL_INPUT_CHANNELS = (10, 8, 9)  # root Hz, raw sensor, gate
MAPPED_DIAGNOSTIC_CHANNEL = 11
CONTINUOUS_ADVANCE = 960


def _vector(values):
    a = np.asarray(values)
    if (a.ndim != 1 or not a.size or a.dtype.kind not in "biuf"
            or not np.isfinite(a).all()):
        raise ValueError("expected a nonempty finite real vector")
    return a


def _pair(first, second):
    a, b = _vector(first), _vector(second)
    if a.size != b.size:
        raise ValueError("unequal array lengths")
    return a, b


def _index(value):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError("expected an integer sample index")
    return int(value)


def _bounds(crop, length):
    if not isinstance(crop, slice) or (crop.step is not None and _index(crop.step) != 1):
        raise ValueError("expected a contiguous slice")
    start, stop = _index(crop.start), _index(crop.stop)
    if not 0 <= start < stop <= length:
        raise ValueError("empty or out-of-range crop")
    return start, stop


def _binary(gate):
    if not np.all((gate == 0) | (gate == 1)):
        raise ValueError("expected a binary gate")


def validate_new_controls(mapped, gate):
    """Check new mapped proximity and binary gate only; root and raw sensor are unchecked."""
    p, g = _pair(mapped, gate)
    _binary(g)
    if np.any((p < 0) | (p > 1)) or np.any((g == 1) & (p != 1)):
        raise ValueError("mapped proximity must be in [0,1] and exactly 1 during touch")


def synthetic_controls(*, extended=False):
    """Return root Hz, mapped proximity and gate, with a 10 s or 20 s final hold."""
    if type(extended) is not bool:
        raise ValueError("extended must be boolean")
    n = (30 if extended else 20) * RATE
    gate = np.zeros(n, dtype=np.uint8)
    for second in (1, 2, 3):
        gate[second * RATE:second * RATE + RATE // 4] = 1
    gate[10 * RATE:] = 1
    mapped = gate.astype(np.float32)
    mapped[5 * RATE:10 * RATE] = np.linspace(0, 1, 5 * RATE)
    validate_new_controls(mapped, gate)
    return np.full(n, 220, dtype=np.float32), mapped, gate


def touch_runs(gate):
    """All active [start, stop) runs, including ones touching either array edge."""
    g = _vector(gate)
    _binary(g)
    edges = np.flatnonzero(np.diff(g.astype(np.int8), prepend=0, append=0))
    return tuple(zip(edges[::2].tolist(), edges[1::2].tolist()))


def marker_lag(reference, observed):
    """Observed minus reference impulse index; ignore amplitude and sign, not an identity check."""
    ref, obs = _pair(reference, observed)
    if np.count_nonzero(ref) != 1 or np.count_nonzero(obs) != 1:
        raise ValueError("expected exactly one nonzero marker per array")
    return int(np.flatnonzero(obs)[0]) - int(np.flatnonzero(ref)[0])


def common_crop(length, *lags):
    """Reference interval valid for every source[t + lag] of equal length."""
    n = _index(length)
    offsets = (0, *map(_index, lags))
    crop = slice(-min(offsets), n - max(offsets))
    _bounds(crop, n)
    return crop


def aligned_view(values, crop, lag=0):
    """Read an explicit reference crop from a shifted source without padding."""
    a = _vector(values)
    start, stop = _bounds(crop, len(a))
    offset = _index(lag)
    source = slice(start + offset, stop + offset)
    _bounds(source, len(a))
    return a[source]


def extended_windows(mapped, gate, crop):
    """Return crop-local analysis slices based on the uncropped unique longest hold."""
    validate_new_controls(mapped, gate)
    start, stop = _bounds(crop, len(gate))
    runs = touch_runs(gate)
    longest = max((b - a for a, b in runs), default=0)
    if longest < MIN_HOLD:
        raise ValueError("need at least 960000 consecutive active samples")
    holds = [a for a, b in runs if b - a == longest]
    if len(holds) != 1:
        raise ValueError("ambiguous longest hold")
    onset = holds[0] - start
    windows = tuple(slice(onset + sec * RATE, onset + (sec + 2) * RATE)
                    for sec in (1, 7, 17))
    for window in windows:
        _bounds(window, stop - start)
    return windows


def reconstruct(continuous, transient, *, advance_continuous=False):
    """Sum stems on valid support only; the transient stays at reference time."""
    cont, trans = _pair(continuous, transient)
    if type(advance_continuous) is not bool:
        raise ValueError("advance_continuous must be boolean")
    advance = CONTINUOUS_ADVANCE if advance_continuous else 0
    crop = common_crop(len(cont), advance)
    with np.errstate(over="ignore", invalid="ignore"):
        mix = np.add(cont[advance:], trans[crop], dtype=np.float64)
    if not np.isfinite(mix).all():
        raise ValueError("stem reconstruction produced a nonfinite sum")
    return mix
