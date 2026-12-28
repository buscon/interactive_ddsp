"""Interaction regressions for the separately versioned sea controller."""
import pytest
import torch

from seawaves.common.controls import SeaControlMapper, to_frames
from seawaves.common.controls_v2 import SeaControlMapperV2


@pytest.fixture
def bank():
    t = torch.arange(10000, dtype=torch.float32)
    background = (-32.0 + 4.0 * torch.cos(t * (2 * torch.pi / 500)))[:, None]
    waves = torch.full((3, 1500, 4), -36.0)
    return {"background": background.repeat(1, 4), "waves": waves,
            "wave_len": torch.tensor([750, 1250, 1500])}


def run(mapper, sensor, gate, seed=17, chunk=None):
    state = mapper.initial_state(sensor.shape[0], seed)
    backgrounds, waves = [], []
    chunk = chunk or sensor.shape[1]
    for i in range(0, sensor.shape[1], chunk):
        bg, wave, state = mapper(sensor[:, i:i+chunk], gate[:, i:i+chunk], state)
        backgrounds.append(bg)
        waves.append(wave)
    return torch.cat(backgrounds, 1), torch.cat(waves, 1), state


def test_near_background_preserves_original_trajectory(bank):
    n = 6500
    sensor = torch.ones(1, n)
    gate = torch.zeros_like(sensor)
    old, _, _ = run(SeaControlMapper(bank), sensor, gate)
    new, _, _ = run(SeaControlMapperV2(bank), sensor, gate)
    torch.testing.assert_close(new, old, rtol=0, atol=1e-4)


def test_touch_enforces_full_proximity_and_strengthens_wave(bank):
    gate = torch.zeros(1, 2500)
    gate[:, 125:200] = 1
    zero = torch.zeros_like(gate)
    enforced = torch.maximum(zero, gate)
    mapper = SeaControlMapperV2(bank)
    a = run(mapper, zero, gate)
    b = run(mapper, enforced, gate)
    for x, y in zip(a, b):
        torch.testing.assert_close(x, y, rtol=0, atol=0)
    original = SeaControlMapper(bank)
    torch.testing.assert_close(mapper.mapper.wave_gain - original.wave_gain,
                               torch.full_like(original.wave_gain, 2.0))


def test_fractional_trajectory_and_chunk_equivalence(bank):
    sensor = torch.full((1, 4100), .5)
    gate = torch.zeros_like(sensor)
    mapper = SeaControlMapperV2(bank)
    one = run(mapper, sensor, gate)
    pieces = run(mapper, sensor, gate, chunk=37)
    for x, y in zip(one, pieces):
        torch.testing.assert_close(x, y, rtol=0, atol=1e-4)
    assert float(one[2][0, -2] + one[2][0, -1]) == pytest.approx(4100 * .75)


def test_refractory_and_held_touch(bank):
    gate = torch.zeros(1, 500)
    gate[:, 0:2] = 1
    gate[:, 124] = 1
    gate[:, 126:400] = 1
    _, _, state = run(SeaControlMapperV2(bank), torch.zeros_like(gate), gate)
    assert int(state[0, 5]) == 2
    assert int(state[0, 4]) == 126


def test_v2_scripts_and_rejects_nonfinite_sensor(bank):
    mapper = torch.jit.script(SeaControlMapperV2(bank))
    sensor = torch.tensor([[float("nan"), float("inf"), -2., 2.]])
    gate = torch.zeros_like(sensor)
    bg, wave, state = mapper(sensor, gate, mapper.initial_state(1, 1))
    assert torch.isfinite(bg).all() and torch.isfinite(wave).all()
    assert torch.isfinite(state).all()


@pytest.mark.parametrize("offset", [0, 95, 191])
def test_single_sample_tap_survives_frame_reduction(bank, offset):
    gate = torch.zeros(1, 192 * 3)
    gate[0, 192 + offset] = 1
    sensor, frames = to_frames(torch.zeros_like(gate), gate)
    bg, wave, state = SeaControlMapperV2(bank)(
        sensor, frames, SeaControlMapperV2(bank).initial_state(1, 7))
    assert int(state[0, 5]) == 1
    assert int(state[0, 4]) == 1
    assert float(wave[0, 1].max()) > -120


def test_periodic_fixture_has_more_swell_events_near(bank):
    from scipy.signal import find_peaks
    mapper = SeaControlMapperV2(bank)
    n = 4000
    gate = torch.zeros(1, n)
    far, _, _ = run(mapper, torch.full((1, n), .2), gate)
    near, _, _ = run(mapper, torch.ones(1, n), gate)
    # Gain is a constant offset per plateau, irrelevant to peak prominence.
    far_events = find_peaks(far[0, :, 0].numpy(), prominence=3, distance=200)[0]
    near_events = find_peaks(near[0, :, 0].numpy(), prominence=3, distance=200)[0]
    assert len(near_events) > len(far_events)


def test_long_start_preserves_fractional_source_position(bank):
    mapper = torch.jit.script(SeaControlMapperV2(bank))
    state = mapper.initial_state(1, 1)
    start = 900_000_000  # 1000 hours at 250 fps
    state[0, 1] = start
    state[0, 2] = .5
    state[0, -2] = start // 2
    state[0, -1] = .25
    sensor = torch.full((1, 10), .5)
    _, _, state = mapper(sensor, torch.zeros_like(sensor), state)
    assert float(state[0, -2] + state[0, -1]) == pytest.approx(start // 2 + .25 + 7.5, abs=1e-8)
    assert int(state[0, 1]) == start + 10


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_finite_tap_survives_nonfinite_in_same_frame(bad):
    gate = torch.zeros(1, 192)
    gate[0, 50] = 1
    gate[0, 100] = bad
    _, reduced = to_frames(torch.zeros_like(gate), gate)
    assert reduced.item() == 1


def test_long_run_nonbinary_speed_chunk_invariance(bank):
    torch.manual_seed(7)
    bank["background"] = torch.randn(10000, 4) * 10 - 32
    mapper = torch.jit.script(SeaControlMapperV2(bank))
    state = mapper.initial_state(1, 17)
    state[0, 1] = 900_000_000
    state[0, 2] = .371
    state[0, -2] = 600_000_000
    state[0, -1] = .123456789
    sensor = torch.full((1, 1024), .371, dtype=torch.float64)
    gate = torch.zeros_like(sensor)
    whole, _, s1 = mapper(sensor, gate, state)
    pieces = []
    s2 = state.clone()
    for i in range(sensor.shape[1]):
        b, _, s2 = mapper(sensor[:, i:i+1], gate[:, i:i+1], s2)
        pieces.append(b)
    torch.testing.assert_close(torch.cat(pieces, 1), whole, rtol=0, atol=1e-4)
    torch.testing.assert_close(s1, s2, rtol=0, atol=1e-9)


def test_fractional_power_interpolation_independently(bank):
    mapper = SeaControlMapperV2(bank)
    state = mapper.initial_state(1, 17)
    state[0, 1] = 100
    state[0, 2] = .5
    state[0, -2] = 40
    state[0, -1] = .25
    bg, _, state = mapper(torch.full((1, 1), .5), torch.zeros(1, 1), state)
    power = mapper.mapper.background_power(17, 40, 2)
    expected = 10 * torch.log10(power[0] * .75 + power[1] * .25)
    expected += mapper.mapper.proximity_db(torch.tensor([.5], dtype=torch.float64))[0]
    torch.testing.assert_close(bg[0, 0].double(), expected, rtol=0, atol=1e-5)
    assert state[0, -2].item() == 41 and state[0, -1].item() == 0


def test_scripted_irregular_chunks_with_changing_controls_and_touches(bank):
    mapper = torch.jit.script(SeaControlMapperV2(bank))
    sensor = torch.linspace(0, 1, 1800).reshape(1, -1)
    gate = torch.zeros_like(sensor)
    gate[0, 123:145] = 1
    gate[0, 501] = .5
    gate[0, 626] = .5001
    gate[0, 1000:1300] = 1
    whole = run(mapper, sensor, gate)
    split = run(mapper, sensor, gate, chunk=37)
    for a, b in zip(whole, split):
        torch.testing.assert_close(a, b, rtol=0, atol=1e-4)
    assert int(whole[2][0, 5]) == 3


def test_long_nonbinary_chunks_cross_integer_position(bank):
    torch.manual_seed(9)
    bank["background"] = torch.randn(10000, 4) * 10 - 32
    mapper = torch.jit.script(SeaControlMapperV2(bank))
    sensor = torch.full((1, 16384), .2, dtype=torch.float64)
    gate = torch.zeros_like(sensor)
    one = run(mapper, sensor, gate)
    many = run(mapper, sensor, gate, chunk=32)
    torch.testing.assert_close(one[0], many[0], atol=1e-4, rtol=0)
    torch.testing.assert_close(one[2], many[2], atol=1e-9, rtol=0)
    assert 0 <= float(one[2][0, -1]) < 1


def test_two_batches_irregular_controls_and_gate_thresholds(bank):
    mapper = torch.jit.script(SeaControlMapperV2(bank))
    n = 1200
    sensor = torch.stack((torch.linspace(0, 1, n), torch.linspace(1, 0, n)))
    gate = torch.zeros_like(sensor)
    gate[0, 31] = .499999
    gate[0, 87] = .5
    gate[0, 124] = .500001
    gate[1, 124:500] = 1
    whole = run(mapper, sensor, gate)
    split = run(mapper, sensor, gate, chunk=31)
    for a, b in zip(whole, split):
        torch.testing.assert_close(a, b, atol=1e-4, rtol=0)
    assert torch.equal(whole[2][:, 5], torch.tensor([1., 1.], dtype=torch.float64))


def test_v1_state_cannot_be_used_as_v2_state(bank):
    old = SeaControlMapper(bank).initial_state(1, 1)
    m = torch.jit.script(SeaControlMapperV2(bank))
    with pytest.raises(Exception, match="state width"):
        m(torch.zeros(1, 1), torch.zeros(1, 1), old)


def test_half_tick_float64_control_boundary_is_bounded(bank):
    # Float64-only adversarial controls can differ at half a fixed-point tick
    # due to the shared vectorised smoother; test the physical position error,
    # not the adjacent integer/fraction representation.
    mapper = torch.jit.script(SeaControlMapperV2(bank))
    sensor = torch.full((1, 4096), .5 + 2.0**-32, dtype=torch.float64)
    gate = torch.zeros_like(sensor)
    whole, split = run(mapper, sensor, gate), run(mapper, sensor, gate, chunk=32)
    p = lambda state: state[0, -2] + state[0, -1]
    assert abs(float(p(whole[2]) - p(split[2]))) < 1e-5
