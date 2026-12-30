"""Voice programmes use only inputs the room can produce. Needs the live-plot worktree (render.SRC)."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "similarity" / "contact"))
import render  # noqa: E402

ZONES = render.VOICE[:4]

SRC_AVAILABLE = render.SRC.exists()
requires_src = pytest.mark.skipif(not SRC_AVAILABLE, reason=f"production checkout {render.SRC} is absent")


@pytest.fixture(scope="module")
def room():
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(render.SRC))
    from positions import Room
    return Room(json.loads((render.SRC / "room.json").read_text()))


@pytest.fixture(scope="module")
def scen():
    return render.voice_scenarios()


def programmes(scen):
    yield from ((name, s["x"]) for name, s in scen.items())
    yield "reversed", scen["levels"]["reversed"]


@requires_src
def test_rows_are_what_the_room_produces(room, scen):
    for name, rows in programmes(scen):
        on = rows[:, 4] > 0
        assert set(np.unique(rows[:, 4])) <= {0, 1} and not rows[~on].any(), name
        for i in np.flatnonzero(on):
            _, _, _, _, _, x, y, speed = rows[i]
            pos = (x * room.width, y * room.depth)
            np.testing.assert_allclose(rows[i, :4], room.weights(*pos), atol=1e-9, err_msg=f"{name} {i}")
            if i and on[i - 1]:
                before = (rows[i - 1, 5] * room.width, rows[i - 1, 6] * room.depth)
                assert speed == pytest.approx(math.dist(before, pos) * 20, abs=1e-9), (name, i)
            else:
                assert speed == 0, (name, i)


@requires_src
def test_drive_smooths_like_the_tracker(room):
    """drive() must smooth positions and compute speed like TagTrack, not pass raw fixes through.

    The expected smoothed position and speed are calculated independently here, without
    importing TagTrack, so bypassing the tracker in drive() fails this test.
    """
    points = [(0.1 + 0.05 * i, 0.2 + 0.03 * i) for i in range(10)]
    rows = render.drive(points)
    alpha = -math.expm1(-0.05 / room.smoothing_s)
    expected_pos = None
    for i, (px, py) in enumerate(points):
        raw = np.array([px * room.width, py * room.depth])
        if expected_pos is None:
            expected_pos = raw  # first tracked fix: position was None, no smoothing
            expected_speed = 0.0
        else:
            new_pos = expected_pos + alpha * (raw - expected_pos)
            expected_speed = float(np.linalg.norm(new_pos - expected_pos) / 0.05)
            expected_pos = new_pos
        np.testing.assert_allclose(
            [rows[i, 5] * room.width, rows[i, 6] * room.depth],
            expected_pos, atol=1e-9, err_msg=f"tick {i} position")
        assert rows[i, 7] == pytest.approx(expected_speed, abs=1e-9), f"tick {i} speed"
        np.testing.assert_allclose(
            rows[i, :4], room.weights(*expected_pos), atol=1e-9, err_msg=f"tick {i} weights")


@requires_src
def test_drive_one_tick_dropout(room):
    """A one-tick dropout keeps its zero row; the track resets before priming the next onset."""
    rows = render.drive([(0.1875, 0.25), None, (0.2, 0.25)])
    assert rows[0, 4] == 1.0, "first tick should be active"
    assert not rows[1].any(), "dropout tick must be all zeros"
    assert rows[2, 4] == 1.0, "tick after dropout should be active again"


@requires_src
def test_original_and_clone_get_the_same_rows(scen):
    for name, rows in programmes(scen):
        sc = render.sc_rows("voice0", rows)
        clone = render.clone_input("voice0", rows, [])[0].numpy()[:, ::render.TICK].T
        for row, line, c in zip(rows, sc, clone):
            if row[4] > 0:
                np.testing.assert_array_equal(line, row)
            else:
                assert len(line) == 5 and not any(line) and not c.any(), name
        want = rows.astype(np.float32)
        want[:, 7] = np.clip(want[:, 7], 0, 2.5) / 2.5
        np.testing.assert_array_equal(clone, want)


@requires_src
def test_coverage(scen):
    rows = np.concatenate([r for _, r in programmes(scen)])
    rows = rows[rows[:, 4] > 0]
    sounding = rows[:, :4] > 0.05
    for k in range(4):
        assert (rows[:, k] > 0.999).any(), ZONES[k]
    for pair in ((0, 1), (0, 2), (1, 3), (2, 3)):
        assert ((sounding.sum(1) == 2) & sounding[:, pair].all(1)).any(), pair
    assert (sounding.sum(1) == 4).any()
    assert set((rows[:, 5] * 8).astype(int)) == set(range(8))


@requires_src
def test_durations(scen):
    assert {n: len(s["x"]) / 20 for n, s in scen.items()} == dict(levels=256, sweep=103, touch=14.5, gesture=60)
    on = scen["touch"]["x"][:, 4] > 0
    assert on.sum() == 90 and np.flatnonzero(np.diff(on.astype(int)) == 1).tolist() == [19, 89, 169]
    on = scen["gesture"]["x"][:, 4] > 0
    assert np.flatnonzero(~on).tolist() == [*range(40), *range(860, 920)]


@requires_src
@pytest.mark.parametrize("reverse", [False, True])
def test_holds(scen, reverse):
    rows = scen["levels"]["reversed" if reverse else "x"]
    holds = scen["levels"]["holds"]
    labels = [h["label"] for h in holds]
    assert len(holds) == 32 and len(set(labels)) == 32
    for i, hold in enumerate(holds):
        label = holds[31 - i]["label"] if reverse else hold["label"]
        zones, x, y = label.split()
        x, y = float(x[2:]), float(y[2:])
        assert (x * 8) % 1 and hold["value"] == float(hold["label"].split()[1][2:])
        a, b = int(hold["start_s"] * 20), int(hold["end_s"] * 20)
        assert (a, b) == (160 * i + 80, 160 * i + 160)
        assert not rows[a - 80:a - 60].any() and (rows[a - 60:b, 4] == 1).all(), label
        np.testing.assert_allclose(rows[a:b] - rows[a], 0, atol=1e-9)
        np.testing.assert_allclose(rows[a, 5:], (x, y, 0), atol=1e-9)
        assert zones == "+".join(n for n, w in zip(ZONES, rows[a, :4]) if w > 0), label
    kinds = [len(h["label"].split()[0].split("+")) for h in holds]
    assert kinds == [1] * 16 + [2] * 12 + [4] * 4


def test_existing_pair_directory_is_refused(tmp_path):
    (tmp_path / "voice1").mkdir()
    with pytest.raises(SystemExit, match="voice1"):
        render.reserve_pair_dirs(tmp_path, ["voice0", "voice1"])
    # voice0 was reserved then rolled back; voice1 still exists
    assert not (tmp_path / "voice0").exists()
    assert (tmp_path / "voice1").exists()
    render.reserve_pair_dirs(tmp_path, ["voice0"])
    assert (tmp_path / "voice0").exists()
