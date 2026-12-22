"""In-memory synthetic controls only."""

import numpy as np
import pytest

from scripts.forestpad_investigation.trajectory import validate_synthetic


N = 960_000


def controls(size=N):
    return {
        8: np.full(size, 0.7, dtype=np.float32),
        9: np.ones(size, dtype=np.float32),
        10: np.full(size, 220, dtype=np.float32),
        11: np.ones(size, dtype=np.float32),
    }


def test_exact_hold_spans_both_array_boundaries():
    data = controls()
    data[9][:] = 0.5
    assert validate_synthetic(data, sample_rate=48000) == [(0, N)]


def test_three_touches_with_proximity_only_gaps_and_release():
    data = controls(N + 7)
    data[9][[0, 2, 4, -1]] = 0
    data[11][-1] = 0.4
    assert validate_synthetic(data, sample_rate=48000) == [
        (1, 2), (3, 4), (5, N + 6)
    ]


@pytest.mark.parametrize("gap", [0, N // 2, N - 1])
def test_one_sample_below_threshold_breaks_hold(gap):
    data = controls()
    data[9][gap] = np.nextafter(np.float32(0.5), np.float32(0))
    with pytest.raises(ValueError, match="960000"):
        validate_synthetic(data, sample_rate=48000)


def test_cannot_sum_two_short_holds():
    data = controls(N + 1)
    data[9][N // 2] = 0
    with pytest.raises(ValueError, match="960000"):
        validate_synthetic(data, sample_rate=48000)


@pytest.mark.parametrize("index", [0, 2, N + 1])
def test_mapped_proximity_required_even_on_short_touch_and_edges(index):
    data = controls(N + 2)
    data[9][1] = 0
    data[8][:] = 1
    data[11][index] = np.nextafter(np.float32(1), np.float32(0))
    with pytest.raises(ValueError, match=f"proximity.*sample {index}$"):
        validate_synthetic(data, sample_rate=48000)


@pytest.mark.parametrize("channel", [8, 9, 10, 11])
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_even_outside_touch(channel, bad):
    data = controls(N + 1)
    data[9][0] = 0
    data[channel][0] = bad
    with pytest.raises(ValueError, match=f"channel {channel}.*finite"):
        validate_synthetic(data, sample_rate=48000)


def test_missing_sensor_no_fallback_to_proximity():
    data = controls()
    del data[8]
    with pytest.raises(ValueError, match="channel 8"):
        validate_synthetic(data, sample_rate=48000)


def test_alias_is_not_a_distinct_sensor():
    data = controls()
    data[8] = data[11].view()
    with pytest.raises(ValueError, match="distinct"):
        validate_synthetic(data, sample_rate=48000)


def test_proximity_alone_is_not_a_hold():
    data = controls()
    data[9][:] = 0
    with pytest.raises(ValueError, match="960000"):
        validate_synthetic(data, sample_rate=48000)


@pytest.mark.parametrize("bad", [np.ones((N, 1)), np.ones(N - 1), np.array([])])
def test_incompatible_shape(bad):
    data = controls()
    data[11] = bad
    with pytest.raises(ValueError, match="channel 11"):
        validate_synthetic(data, sample_rate=48000)


def test_wrong_rate():
    with pytest.raises(ValueError, match="48000"):
        validate_synthetic(controls(), sample_rate=44100)
