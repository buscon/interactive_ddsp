import pytest
import torch


def fixture_bank():
    return {
        "background": torch.full((80, 4), -36.0),
        "waves": torch.full((2, 300, 4), -30.0),
        "wave_len": torch.tensor([300, 300]),
    }


def test_immediate_event_and_one_second_decay():
    from seawaves.common.controls_wild import WildMapper

    mapper = torch.jit.script(WildMapper(fixture_bank()))
    gate = torch.zeros(1, 251)
    gate[0, 0] = 1
    _, wave, state = mapper(torch.ones_like(gate), gate, mapper.initial_state(1, 7))
    power = (10 ** (wave.double() / 10)).sum(-1)[0]
    assert power[0] > power[100] > power[200] > power[249]
    assert power[250] < power[0] * 1e-8
    assert int(state[0, 5]) == 1


def test_timbre_tilt_preserves_background_power():
    from seawaves.common.controls_wild import WildMapper

    mapper = WildMapper(fixture_bank())
    power = torch.tensor([[1., 2., 3., 4.]], dtype=torch.float64)
    a = mapper.tilt_background(power, torch.tensor([.1], dtype=torch.float64))
    b = mapper.tilt_background(power, torch.tensor([.5], dtype=torch.float64))
    torch.testing.assert_close(a.sum(-1), b.sum(-1))
    assert b[0, 3] / b[0, 0] > 4 * (a[0, 3] / a[0, 0])


def test_long_hold_partition_and_voice_cap():
    from seawaves.common.controls_wild import WildMapper

    mapper = torch.jit.script(WildMapper(fixture_bank()))
    state = mapper.initial_state(1, 123)
    for i in range(0, 10001, 256):
        size = min(256, 10001 - i)
        _, wave, state = mapper(torch.ones(1, size), torch.ones(1, size), state)
        assert torch.isfinite(wave).all()
        assert int(state[0, 5]) <= 47
    assert int(state[0, 5]) == 47
    assert int(state[0, 15]) == 7500
    assert int(state[0, 16]) == 45000


def test_mapper_partition_and_long_position():
    from seawaves.common.controls_wild import WildMapper

    mapper = torch.jit.script(WildMapper(fixture_bank()))
    initial = mapper.initial_state(1, 23)
    initial[0, 1] = 900000000
    initial[0, 2] = .371
    initial[0, 13] = 600000000
    initial[0, 14] = .123
    sensor = torch.linspace(.1, .5, 800).reshape(1, -1)
    gate = torch.zeros_like(sensor)
    gate[:, 3:10] = 1
    gate[:, 300:700] = 1
    bg, wave, final = mapper(sensor, gate, initial)
    state = initial
    bs, ws = [], []
    for i in range(0, 800, 37):
        a, b, state = mapper(sensor[:, i:i+37], gate[:, i:i+37], state)
        bs.append(a)
        ws.append(b)
    torch.testing.assert_close(bg, torch.cat(bs, 1), atol=0, rtol=0)
    torch.testing.assert_close(wave, torch.cat(ws, 1), atol=0, rtol=0)
    torch.testing.assert_close(state, final, atol=0, rtol=0)


def test_short_and_padded_wave_uses_valid_crest():
    from seawaves.common.controls_wild import WildMapper

    bank = fixture_bank()
    bank["waves"] = torch.full((1, 50, 4), -120.)
    bank["waves"][0, :3] = torch.tensor([[-10., -20., -30., -40.],
                                         [-20., -10., -30., -40.],
                                         [-30., -10., -20., -40.]])
    bank["waves"][0, 3:] = 50.
    bank["wave_len"] = torch.tensor([3])
    mapper = WildMapper(bank)
    expected = 10 ** (bank["waves"][0, 0].double() / 10.)
    expected /= expected.sum()
    torch.testing.assert_close(mapper.shapes[0, 0], expected)


def test_captured_intensity_brightens_and_increases_onset():
    from seawaves.common.controls_wild import WildMapper

    mapper = WildMapper(fixture_bank())
    power = []
    for intensity in (0., .5, 1.):
        state = mapper.initial_state(1, 7)
        state[0, 1] = 100
        state[0, 7] = 100
        state[0, 8] = 0
        state[0, 9] = intensity
        _, wave, _ = mapper(torch.ones(1, 1), torch.zeros(1, 1), state)
        power.append(10 ** (wave[0, 0].double() / 10.))
    for a, b in zip(power, power[1:]):
        assert b.sum() > a.sum()
        assert b[3] / b[0] > a[3] / a[0]


def test_hold_roughness_modulates_power_without_reducing_onset():
    from seawaves.common.controls_wild import WildMapper

    mapper = WildMapper(fixture_bank())
    powers = []
    for intensity in (0., 1.):
        state = mapper.initial_state(1, 7)
        state[0, 1] = 100
        state[0, 7] = 100
        state[0, 8] = 0
        state[0, 9] = intensity
        _, wave, _ = mapper(torch.ones(1, 20), torch.zeros(1, 20), state)
        powers.append((10 ** (wave[0].double() / 10.)).sum(-1))
    ratio = powers[1] / powers[0]
    assert abs(float(ratio[0]) - 10 ** .3) < 1e-5
    assert float(ratio.max() - ratio.min()) > .3
    assert float(powers[1].mean()) > float(powers[0].mean())


def test_early_event_power_exceeds_v2_in_synthetic_bank():
    from seawaves.common.controls_v2 import SeaControlMapperV2
    from seawaves.common.controls_wild import WildMapper

    bank = fixture_bank()
    gate = torch.zeros(1, 50)
    gate[:, 0] = 1
    sensor = torch.ones_like(gate)
    old, new = SeaControlMapperV2(bank), WildMapper(bank)
    _, a, _ = old(sensor, gate, old.initial_state(1, 7))
    _, b, _ = new(sensor, gate, new.initial_state(1, 7))
    old_power = (10 ** (a[0, :20].double() / 10)).sum(-1).mean()
    new_power = (10 ** (b[0, :20].double() / 10)).sum(-1).mean()
    assert new_power > old_power


def test_half_tick_smoothing_is_callback_invariant():
    from seawaves.common.controls_wild import WildMapper

    m = torch.jit.script(WildMapper(fixture_bank()))
    initial = m.initial_state(1, 7)
    initial[0, 1] = 100
    initial[0, 2] = .37123456789
    # A speed that straddles a 2**-32 rounding boundary.
    target = (2 * ((3000000000.5 / 4294967296.) - .5))
    control = torch.full((1, 96), target, dtype=torch.float64)
    gate = torch.zeros_like(control)
    whole, _, expected = m(control, gate, initial)
    state = initial
    outputs = []
    for i in range(control.shape[1]):
        bg, _, state = m(control[:, i:i+1], gate[:, i:i+1], state)
        outputs.append(bg)
    torch.testing.assert_close(torch.cat(outputs, 1), whole, rtol=0, atol=0)
    torch.testing.assert_close(state, expected, rtol=0, atol=0)


def test_wave_choices_are_repeatable_and_not_consecutive():
    from seawaves.common.controls_wild import WildMapper

    m = torch.jit.script(WildMapper(fixture_bank()))
    choices = []
    for _ in range(2):
        state = m.initial_state(1, 77)
        sequence = []
        prior = 0
        for i in range(3000):
            _, _, state = m(torch.ones(1, 1), torch.ones(1, 1), state)
            if int(state[0, 5]) != prior:
                sequence.append(int(state[0, 6]))
                prior += 1
        choices.append(sequence)
    assert choices[0] == choices[1]
    assert len(choices[0]) > 5
    assert all(a != b for a, b in zip(choices[0], choices[0][1:]))


def test_internal_gate_threshold_is_strict():
    from seawaves.common.controls_wild import WildMapper

    m = WildMapper(fixture_bank())
    state = m.initial_state(1, 7)
    _, _, state = m(torch.zeros(1, 1), torch.full((1, 1), .5), state)
    assert int(state[0, 5]) == 0
    _, _, state = m(torch.zeros(1, 1), torch.full((1, 1), .5001), state)
    assert int(state[0, 5]) == 1


def test_mapper_uses_supplied_design_without_reopening(monkeypatch):
    from seawaves.common import controls
    from seawaves.common.config import load_design
    from seawaves.common.controls_wild import WildMapper

    design = load_design()
    monkeypatch.setattr(controls, "load_design", lambda: (_ for _ in ()).throw(
        AssertionError("design reopened")))
    WildMapper(fixture_bank(), design)


def test_background_adapter_matches_v2():
    from seawaves.common.controls import SeaControlMapper
    from seawaves.common.controls_wild import WildMapper

    bank = fixture_bank()
    bank["background"] = torch.arange(400, dtype=torch.float32).reshape(100, 4) / 20 - 40
    old = SeaControlMapper(bank)
    new = WildMapper(bank).base
    for pos in (0, 40, 100, 1000, 900000000):
        torch.testing.assert_close(new.background_power(17, pos, 200),
                                   old.background_power(17, pos, 200), rtol=0, atol=0)
    values = torch.linspace(0, 1, 21, dtype=torch.float64)
    torch.testing.assert_close(new.proximity_db(values), old.proximity_db(values), rtol=0, atol=0)


@pytest.mark.parametrize("value", [.1, .49999997])
@pytest.mark.parametrize("frames", [1, 10000])
def test_scripted_background_ticks_match_independent_integer_oracle(value, frames):
    from seawaves.common.controls_wild import WildMapper

    mapper = torch.jit.script(WildMapper(fixture_bank()))
    state = mapper.initial_state(1, 7)
    sample = torch.tensor(value, dtype=torch.float32)
    ticks_per_frame = round((.5 + .5 * float(sample)) * 4294967296)
    for start in range(0, frames, 256):
        size = min(256, frames - start)
        control = sample.expand(1, size)
        _, _, state = mapper(control, torch.zeros_like(control), state)
    whole, remainder = divmod(ticks_per_frame * frames, 4294967296)
    assert int(state[0, 13]) == whole
    assert 0. <= float(state[0, 14]) < 1.
    assert float(state[0, 14]) * 4294967296 == remainder


def test_scripted_onset_intensity_keeps_float64_precision():
    from seawaves.common.controls_wild import WildMapper

    mapper = torch.jit.script(WildMapper(fixture_bank()))
    state = mapper.initial_state(1, 7)
    _, _, state = mapper(torch.ones(1, 563), torch.ones(1, 563), state)
    slot = 7 if int(state[0, 7]) == 562 else 10
    assert int(state[0, slot]) == 562
    assert float(state[0, slot + 2]) == 562 / 7500


@pytest.mark.parametrize(("peak", "crest"), [(0, 0), (30, 30), (59, 59)])
def test_distinct_early_middle_and_final_crests(peak, crest):
    from seawaves.common.controls_wild import WildMapper

    wave = torch.full((1, 80, 4), -40.)
    wave[:, 60:] = 50.  # invalid padding must not affect crest selection
    if peak == 30:
        wave[0, 20] = torch.tensor([0., -10., -20., -30.])
        wave[0, 39] = torch.tensor([0., -10., -20., -30.])
        wave[0, 30] = torch.tensor([-10., -10., -40., -40.])
    else:
        wave[0, peak] = torch.tensor([0., -10., -20., -30.])
    mapper = WildMapper({"background": torch.full((80, 4), -36.),
                         "waves": wave, "wave_len": torch.tensor([60])})
    expected = torch.pow(10., wave[0, crest].double() / 10.)
    expected /= expected.sum()
    torch.testing.assert_close(mapper.shapes[0, 0], expected, atol=1e-12, rtol=0)


def test_exact_cosine_squared_decay_power_checkpoints():
    import math
    from seawaves.common.controls_wild import WildMapper

    mapper = torch.jit.script(WildMapper(fixture_bank()))
    gate = torch.zeros(1, 251)
    gate[0, 0] = 1
    _, wave, _ = mapper(torch.ones_like(gate), gate, mapper.initial_state(1, 7))
    power = torch.pow(10., wave[0].double() / 10.).sum(-1)
    for age in (0, 50, 125, 200, 240):
        assert float(power[age] / power[0]) == pytest.approx(
            math.cos(math.pi * age / 500.) ** 4, rel=2e-6)
    assert float(power[250] / power[0]) < 1e-8


def test_output_offset_is_exactly_minus_4_db_on_both_outputs():
    from seawaves.common.controls_wild import WildMapper

    mapper = WildMapper(fixture_bank())
    gate = torch.zeros(1, 1)
    gate[0, 0] = 1
    state = mapper.initial_state(1, 7)
    background, wave, _ = mapper(torch.ones(1, 1), gate, state)
    # Proximity 1 has no tilt; the first frame reads the bank at position 0.
    power = mapper.base.background_power(7, 0, 2)[0]
    near = mapper.base.proximity_db(torch.ones(1, dtype=torch.float64))[0]
    expected = 10. * torch.log10(power * torch.pow(10., near / 10.)) - 4.
    torch.testing.assert_close(background[0, 0], expected.float(), atol=1e-5, rtol=0)
    onset = (10 ** (wave[0, 0].double() / 10.)).sum()
    assert float(onset) == pytest.approx(mapper.near_power * 10 ** (1.1 - .4), rel=2e-6)


def test_output_offset_follows_the_power_floor():
    from seawaves.common.controls_wild import WildMapper

    bank = fixture_bank()
    bank["background"] = torch.full_like(bank["background"], -300.)
    mapper = WildMapper(bank)
    background, wave, _ = mapper(torch.ones(1, 3), torch.zeros(1, 3),
                                 mapper.initial_state(1, 7))
    floor = torch.full_like(background, -124.)
    torch.testing.assert_close(background, floor, atol=1e-5, rtol=0)
    torch.testing.assert_close(wave, floor, atol=1e-5, rtol=0)


@pytest.mark.parametrize("intensity", [.5, 1.])
def test_roughness_ramps_in_over_25_frames(intensity):
    import math
    from seawaves.common.controls_wild import WildMapper

    mapper = WildMapper(fixture_bank())
    state = mapper.initial_state(1, 7)
    state[0, 1] = 100
    state[0, 7] = 100
    state[0, 8] = 0
    state[0, 9] = intensity
    _, wave, _ = mapper(torch.ones(1, 60), torch.zeros(1, 60), state)
    power = (10 ** (wave[0].double() / 10.)).sum(-1)
    crest = mapper.near_power * 10 ** ((11. + 3. * intensity - 4.) / 10.)
    for age in (0, 1, 8, 12, 24, 25, 26, 50):
        c = (.6 * math.cos(2 * math.pi * 31 * age / 250)
             + .4 * math.cos(2 * math.pi * 47 * age / 250))
        amplitude = (math.cos(math.pi * age / 500) ** 2
                     * (1 - .15 * intensity * (1 - c) * min(age / 25, 1)))
        assert float(power[age]) == pytest.approx(crest * amplitude ** 2, rel=3e-6)
