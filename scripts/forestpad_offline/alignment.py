"""Integer alignment of two mono arrays on a common sample grid."""

from dataclasses import dataclass
from math import ceil, isfinite
from numbers import Integral, Real

import numpy as np


@dataclass(frozen=True)
class Alignment:
    lag_samples: int
    score: float
    overlap: int
    margin: float


def _mono(values):
    a = np.asarray(values)
    if a.ndim != 1 or not a.size or a.dtype.kind not in "iuf":
        raise ValueError("expected a nonempty one-dimensional real numeric array")
    a = a.astype(np.float64, copy=False)
    if not np.isfinite(a).all():
        raise ValueError("samples must be finite in float64")
    return a


def _unit(a):
    # Scale before centering to avoid overflow and underflow in the norm.
    scale = np.max(np.abs(a))
    if not scale:
        return None
    z = a / scale
    z -= z.mean()
    norm = np.sqrt(np.sum(z * z))
    if norm <= 32 * np.finfo(float).eps * np.sqrt(a.size):
        return None
    return z / norm


def estimate_lag(reference, observed, *, max_lag: int, min_overlap: int = 32,
                 min_fraction: float = .5, min_score: float = .6,
                 min_margin: float = .05, boundary_guard: int = 1) -> Alignment:
    """Compare reference[i] with observed[i+k]; positive k means observed is later.

    Rank by absolute overlap Pearson correlation, returning the signed score.
    Raise ValueError on invalid inputs or an unreliable peak.
    """
    for name, value, minimum in (("max_lag", max_lag, 1),
                                 ("min_overlap", min_overlap, 3),
                                 ("boundary_guard", boundary_guard, 1)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    for name, value in (("min_fraction", min_fraction), ("min_score", min_score),
                        ("min_margin", min_margin)):
        if (isinstance(value, bool) or not isinstance(value, Real)
                or not 0 <= value <= 1 or not isfinite(value)):
            raise ValueError(f"{name} must be finite and in [0, 1]")

    x, y = _mono(reference), _mono(observed)
    shorter = min(len(x), len(y))
    required = max(int(min_overlap), ceil(float(min_fraction) * shorter))
    if shorter < required:
        raise ValueError("insufficient overlap support")
    lo = max(-int(max_lag), required - len(x))
    hi = min(int(max_lag), len(y) - required)
    candidates = []
    for k in range(lo, hi + 1):
        i, j = max(0, -k), max(0, k)
        n = min(len(x) - i, len(y) - j)
        a, b = _unit(x[i:i+n]), _unit(y[j:j+n])
        if a is None or b is None:
            continue
        score = float(np.clip(np.sum(a * b), -1, 1))
        candidates.append((k, score, n))

    if len(candidates) < 3:
        raise ValueError("insufficient nonconstant support for an interior peak")
    # Constant windows can further narrow the effective search interval.
    left, right = candidates[0][0], candidates[-1][0]
    candidates.sort(key=lambda c: abs(c[1]), reverse=True)
    lag, score, overlap = candidates[0]
    margin = abs(score) - abs(candidates[1][1])
    if abs(score) < min_score:
        raise ValueError("weak correlation peak")
    if margin <= 1e-12 or margin < min_margin:
        raise ValueError("ambiguous correlation peak")
    if min(lag - left, right - lag) < boundary_guard:
        raise ValueError("peak at or near search boundary")
    return Alignment(lag, score, overlap, margin)
