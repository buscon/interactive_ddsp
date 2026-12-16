"""Executable design examples using generated markers and controls only."""

import unittest

import numpy as np


RATE = 48_000
LIMIT = 1_200
ADVANCE = 960


def marker_delay(source, downstream):
    indices = [np.flatnonzero(x) for x in (source, downstream)]
    if any(len(i) != 1 for i in indices):
        raise ValueError("ambiguous marker")
    delay = int(indices[1][0]) - int(indices[0][0])
    if abs(delay) >= LIMIT:
        raise ValueError("delay at or beyond bound")
    return delay


def synthetic_runs(channels):
    root, raw, gate, mapped = (channels[k] for k in (10, 8, 9, 11))
    for x in (root, raw, gate, mapped):
        if x.ndim != 1 or x.shape != gate.shape or not np.isfinite(x).all():
            raise ValueError("invalid trace")
    if (root <= 0).any() or any(((x < 0) | (x > 1)).any() for x in (raw, mapped)):
        raise ValueError("control range")
    if not ((gate == 0) | (gate == 1)).all():
        raise ValueError("nonbinary gate")
    active = gate >= 0.5
    if (mapped[active] != 1).any():
        raise ValueError("uncoupled")
    edges = np.flatnonzero(np.diff(active, prepend=False, append=False))
    return list(zip(edges[::2], edges[1::2]))


class ComparisonFixtures(unittest.TestCase):
    def test_signed_markers_and_search_limits(self):
        source = np.zeros(4000)
        source[1500] = 1
        for d in (-1201, -1200, -1199, -960, 0, 64, 256, 960, 1199, 1200, 1201):
            downstream = np.zeros_like(source)
            downstream[1500 + d] = 1
            with self.subTest(delay=d):
                if abs(d) <= 1199:
                    self.assertEqual(marker_delay(source, downstream), d)
                else:
                    with self.assertRaises(ValueError):
                        marker_delay(source, downstream)
        downstream[1501] = 1
        with self.assertRaises(ValueError):
            marker_delay(source, downstream)

    def test_only_continuous_markers_advance_without_wrap(self):
        continuous, touch = np.zeros((2, 3000))
        continuous[[959, 960, 1960, 2999]] = [8, 1, 2, 3]
        touch[[1000, 2040]] = [4, 16]
        result = continuous[ADVANCE:] + touch[:-ADVANCE]
        expected = np.zeros(2040)
        expected[[0, 1000, 2039]] = [1, 6, 3]
        np.testing.assert_array_equal(result, expected)

    def test_hold_minimum_and_single_sample_break(self):
        gate = np.zeros(960_002, dtype=np.uint8)
        channels = {8: gate.copy(), 9: gate, 10: np.full_like(gate, 220),
                    11: np.ones_like(gate)}
        for length, accepted in ((480_000, False), (959_999, False), (960_000, True)):
            gate[1:1 + length] = 1
            runs = synthetic_runs(channels)
            self.assertEqual(runs, [(1, length + 1)])
            self.assertEqual(any(b - a >= 20 * RATE for a, b in runs), accepted)
        gate[480_000] = 0
        self.assertEqual(synthetic_runs(channels), [(1, 480_000), (480_001, 960_001)])

    def test_exact_coupling_including_edges_and_inactive_proximity(self):
        channels = {8: np.full(6, 0.9), 9: np.array([1., 0, 1, 1, 1, 0]),
                    10: np.full(6, 220.), 11: np.array([1., 0.8, 1, 1, 1, 1])}
        self.assertEqual(synthetic_runs(channels), [(0, 1), (2, 5)])
        for i in (0, 2, 3, 4):
            mapped = channels[11].copy()
            mapped[i] = np.nextafter(1., 0.)
            with self.assertRaisesRegex(ValueError, "uncoupled"):
                synthetic_runs({**channels, 11: mapped})
        for key in channels:
            for bad in (np.nan, np.inf, -np.inf):
                trace = channels[key].copy()
                trace[1] = bad
                with self.assertRaisesRegex(ValueError, "invalid trace"):
                    synthetic_runs({**channels, key: trace})
        channels[9][2] = 0.5
        with self.assertRaisesRegex(ValueError, "nonbinary"):
            synthetic_runs(channels)
