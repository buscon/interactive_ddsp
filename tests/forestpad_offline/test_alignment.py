import math

import numpy as np
import pytest

from scripts.forestpad_offline.alignment import estimate_lag


@pytest.mark.parametrize("rate", [8000, 44100, 48000])
@pytest.mark.parametrize("direction", [-1, 1])
@pytest.mark.parametrize("gain", [-2, 2])
def test_delay(rate, direction, gain):
    x = np.random.default_rng(42).normal(size=1024)
    delay = round(0.003 * rate)
    y = np.pad(gain * x + 7, (delay, 0))
    a, b = (x, y) if direction > 0 else (y, x)
    result = estimate_lag(a, b, max_lag=delay + 5)
    assert result.lag_samples == direction * delay
    assert result.score == pytest.approx(math.copysign(1, gain))
    assert result.overlap == len(x)


def scalar_score(x, y, lag):
    pairs = [(float(v), float(y[i + lag])) for i, v in enumerate(x)
             if 0 <= i + lag < len(y)]
    mx, my = (sum(col) / len(pairs) for col in zip(*pairs))
    xx = sum((a - mx)**2 for a, _ in pairs)
    yy = sum((b - my)**2 for _, b in pairs)
    return sum((a - mx)*(b - my) for a, b in pairs) / math.sqrt(xx * yy)


def test_scalar_oracle():
    rng = np.random.default_rng(72)
    x = rng.normal(size=131)
    y = -x[7:] + rng.normal(size=124) * 0.4
    scores = {k: scalar_score(x, y, k) for k in range(-19, 20)}
    best, second = sorted(scores, key=lambda k: abs(scores[k]), reverse=True)[:2]
    result = estimate_lag(x, y, max_lag=19)
    assert result.lag_samples == best
    assert result.score == pytest.approx(scores[best])
    assert result.margin == pytest.approx(abs(scores[best]) - abs(scores[second]))


@pytest.mark.parametrize("bad", [
    [], 1, [[1, 2]], np.ones((100, 1)), [1j], ["1"], [True],
    [np.nan], [np.inf], [-np.inf], np.zeros(100), np.full(100, 0.1),
    1 + np.arange(100) * 1e-17,
])
def test_bad_input(bad):
    x = np.arange(100)
    for pair in [(x, bad), (bad, x)]:
        with pytest.raises(ValueError):
            estimate_lag(*pair, max_lag=5)


@pytest.mark.parametrize("options", [
    {"max_lag": 0}, {"max_lag": True}, {"max_lag": 2.5},
    {"min_overlap": 2}, {"min_overlap": 8.5}, {"min_fraction": 1.1},
    {"min_score": -0.1}, {"min_score": np.nan}, {"min_margin": np.inf},
    {"min_margin": True}, {"boundary_guard": -1},
])
def test_bad_options(options):
    x = np.arange(100)
    with pytest.raises(ValueError):
        estimate_lag(x, x, **{"max_lag": 5, **options})


@pytest.mark.parametrize("swap", [False, True])
def test_search_edges(swap):
    x = np.random.default_rng(7).normal(size=100)
    y = np.roll(x, 10)
    pair = (y, x) if swap else (x, y)
    for options in [dict(max_lag=10), dict(max_lag=11, boundary_guard=2),
                    dict(max_lag=20, min_overlap=90), dict(max_lag=20, min_fraction=.9)]:
        with pytest.raises(ValueError, match="boundary"):
            estimate_lag(*pair, **options)
    assert abs(estimate_lag(*pair, max_lag=11).lag_samples) == 10
    with pytest.raises(ValueError, match="support"):
        estimate_lag(*pair, max_lag=20, min_overlap=101)


def test_opposite_polarity_tie_and_near_tie():
    x = np.tile([1., -1.], 100)
    with pytest.raises(ValueError, match="ambiguous"):
        estimate_lag(x, x, max_lag=1, min_margin=0)
    x += np.random.default_rng(4).normal(size=len(x)) * .05
    with pytest.raises(ValueError, match="ambiguous"):
        estimate_lag(x, x, max_lag=4, min_margin=.01)
    assert estimate_lag(x, x, max_lag=4, min_margin=.001).lag_samples == 0


def test_weak_peak():
    rng = np.random.default_rng(4)
    x = rng.normal(size=1024)
    y = x + 2 * rng.normal(size=len(x))
    with pytest.raises(ValueError, match="weak"):
        estimate_lag(x, y, max_lag=10, min_score=.7)
    assert estimate_lag(x, y, max_lag=10, min_score=.3).lag_samples == 0


def test_scale_and_constant_subwindows():
    x = np.zeros(128)
    x[:3] = [1, -2, 1]
    assert estimate_lag(x * 1e300, x * 1e-300, max_lag=8).lag_samples == 0
