import numpy as np
import pytest

from scripts.forestpad_offline import comparison as c


S = 48_000


def test_standard_is_not_extended():
    hz, prox, gate = c.synthetic_controls()
    assert len(hz) == len(prox) == len(gate) == 20 * S
    assert len(c.touch_runs(gate[:5*S])) == 3
    assert not gate[5*S:10*S].any()
    assert prox[5*S] == 0 and prox[10*S-1] == 1
    assert np.all(np.diff(prox[5*S:10*S]) > 0)
    assert c.touch_runs(gate)[-1] == (10*S, 20*S)
    assert np.all(prox[gate == 1] == 1)
    with pytest.raises(ValueError):
        c.extended_windows(prox, gate, slice(0, len(hz)))


def test_exact_coupling_and_edges():
    gate = [1, 0, 0, 1, 1]
    assert c.touch_runs(gate) == ((0, 1), (3, 5))
    c.validate_new_controls([1, .6, 1, 1, 1], gate)
    with pytest.raises(ValueError):
        c.validate_new_controls([1, .6, 1, 1, np.nextafter(1., 0.)], gate)
    assert c.HISTORICAL_INPUT_CHANNELS == (10, 8, 9)
    assert c.MAPPED_DIAGNOSTIC_CHANNEL == 11


@pytest.mark.parametrize("p,g", [([0], [1]), ([1], [.99]), ([np.nan], [0]),
                                 ([1], [np.inf]), ([1], []), ([1], [0, 1]),
                                 ([1.01], [0]), ([[1]], [1])])
def test_invalid_controls(p, g):
    with pytest.raises(ValueError):
        c.validate_new_controls(p, g)


def test_extended_common_support_exact_then_one_sample_short():
    _, p, g = c.synthetic_controls(extended=True)
    assert c.touch_runs(g)[-1] == (10*S, 10*S + 960_000)
    crop = c.common_crop(len(g), -11*S, S)
    assert crop == slice(11*S, 29*S)
    assert c.extended_windows(p, g, crop) == (
        slice(0, 2*S), slice(6*S, 8*S), slice(16*S, 18*S))
    for bad in [slice(11*S+1, 29*S), slice(11*S, 29*S-1),
                slice(-1, len(g)), slice(0, len(g)+1), slice(0, len(g), 2)]:
        with pytest.raises(ValueError):
            c.extended_windows(p, g, bad)
    for gate in (g[:-1], np.ones(959_999)):
        with pytest.raises(ValueError):
            c.extended_windows(np.ones_like(gate), gate, slice(0, len(gate)))
    g[20*S] = 0
    with pytest.raises(ValueError):
        c.extended_windows(p, g, slice(0, len(g)))


def test_equal_long_holds_are_ambiguous():
    gate = np.ones(1_920_001, dtype=np.uint8)
    gate[960_000] = 0
    with pytest.raises(ValueError, match="ambiguous"):
        c.extended_windows(np.ones_like(gate), gate, slice(0, len(gate)))


@pytest.mark.parametrize("lag", [-256, 0, 64])
def test_marker_sign_and_common_alignment(lag):
    ref = np.zeros(2000)
    obs = ref.copy()
    ref[500] = obs[500+lag] = 1
    assert c.marker_lag(ref, obs) == lag
    stem = np.arange(len(ref))
    mix = c.reconstruct(stem, ref, advance_continuous=True)
    crop = c.common_crop(len(ref), lag, 960)
    aligned = c.aligned_view(obs, crop, lag)
    np.testing.assert_array_equal(aligned, ref[crop])
    np.testing.assert_array_equal(mix[crop], stem[crop.start+960:] + aligned)


def test_reconstruct_rejects_overflow_from_finite_stems():
    with np.errstate(all="raise"), pytest.raises(ValueError, match="nonfinite"):
        c.reconstruct([0, 1e308], [1, 1e308])


def test_reconstruct_accepts_largest_finite_sum():
    limit = np.finfo(np.float64).max
    with np.errstate(all="raise"):
        result = c.reconstruct([limit / 2], [limit / 2])
    assert result[0] == limit


def test_no_wrap_or_implicit_offset():
    continuous = np.arange(963)
    transient = np.zeros(963)
    transient[0], transient[-1] = 100, 200
    np.testing.assert_array_equal(c.reconstruct(continuous, transient), continuous + transient)
    np.testing.assert_array_equal(c.reconstruct(continuous, transient, advance_continuous=True),
                                  [1060, 961, 962])


@pytest.mark.parametrize("bad", [[0, 0], [1, 1], [1, np.nan], [1], [1, .1]])
def test_invalid_marker(bad):
    with pytest.raises(ValueError):
        c.marker_lag([0, 1], bad)


@pytest.mark.parametrize("args", [(4, -2, 2), (4, 4), (0, 0), (4, True), (4, 1.5)])
def test_bad_crop(args):
    with pytest.raises(ValueError):
        c.common_crop(*args)


def test_fail_closed():
    with pytest.raises(ValueError):
        c.aligned_view([1, 2], slice(0, 2), -1)
    with pytest.raises(ValueError):
        c.aligned_view([1, 2], slice(0, 2), 1)
    with pytest.raises(ValueError):
        c.reconstruct([1], [1, 2])
    with pytest.raises(ValueError):
        c.reconstruct([np.inf], [1])
    with pytest.raises(ValueError):
        c.reconstruct(np.ones(960), np.ones(960), advance_continuous=True)
    with pytest.raises(ValueError):
        c.reconstruct([1], [1], advance_continuous=64)
