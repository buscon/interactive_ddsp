"""Self-check of the control scripts: python3 -m pytest scripts/similarity/forestpad"""
import numpy as np

import render


def test_levels_gate_and_holds():
    s = render.scenario("levels", [210.0] * 5, 210.0)
    sensor, root = s.arrays()
    inputs, ctl = render.controls(sensor, root, 64)
    gate = inputs[2]
    assert len(s.holds) == 24 and s.n == 24 * 11 * render.SR
    for h in s.holds:
        a, b = int(h["start_s"] * render.SR), int(h["end_s"] * render.SR)
        assert b - a == 6 * render.SR and np.all(sensor[a:b] == np.float32(h["value"]))
        assert np.all(gate[a:b] == float(h["value"] > 0.98)), h  # 0.98 itself is off
    assert [h["value"] for h in s.holds if h["value"] > 0.98] == [0.981, 1.0]
    rev = render.scenario("levels", [210.0] * 5, 210.0, reverse=True)
    assert [h["value"] for h in rev.holds] == [h["value"] for h in s.holds][::-1]


def test_touch_hold_times_and_lags():
    notes = [210.0, 250.0, 280.0, 310.0, 375.0]
    s = render.scenario("touch", notes, 210.0)
    sensor, root = s.arrays()
    for gate_lag in (64, 128):
        inputs, ctl = render.controls(sensor, root, gate_lag)
        gate = inputs[2]
        on = np.flatnonzero(np.diff(gate) > 0) + 1
        off = np.flatnonzero(np.diff(gate) < 0) + 1
        assert list(on) == [e["sample"] + gate_lag for e in s.events]
        assert [(b - a) / render.SR for a, b in zip(on, off)] == [0.2, 1, 3, 6] + [1] * 5
        assert np.flatnonzero(ctl[:, 2])[0] == on[0] + 64  # touch synth trigger
        changes = np.flatnonzero(np.diff(inputs[0])) + 1
        assert set(changes) <= set(on + 64) and len(changes) >= 4


def test_scenario_lengths():
    for name, seconds in (("long_touch", 51), ("gesture", 60)):
        assert render.scenario(name, [1.0] * 5, 1.0).n == seconds * render.SR
    sweep = render.scenario("sweep", [1.0] * 5, 1.0)
    assert not sweep.events and sweep.arrays()[0].max() <= np.float32(0.98)
