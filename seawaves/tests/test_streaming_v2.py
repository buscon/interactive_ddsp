"""Streaming lifecycle regressions for the separate V2 exporter."""
import pytest
import torch

from seawaves.common.config import HOP
from seawaves.export.nnar_v2 import SeaWavesNNARV2


def model():
    g = torch.Generator().manual_seed(7)
    bank = {
        "background": torch.randn(10000, 4, generator=g) * 2 - 32,
        "waves": torch.full((3, 1500, 4), -30.0),
        "wave_len": torch.tensor([1500, 1200, 900]),
    }
    return SeaWavesNNARV2(bank, [1.0] * 96, 1.5).eval()


def frames(n, sensor=0.0, gate=0.0):
    x = torch.zeros(1, 3, n * HOP)
    x[:, 0] = 123
    x[:, 1] = sensor
    x[:, 2] = gate
    return x


def run(m, x, sizes):
    out = []
    i = k = 0
    with torch.inference_mode():
        while i < x.shape[-1]:
            n = sizes[k % len(sizes)]
            out.append(m(x[:, :, i:i+n]))
            i += n
            k += 1
    return torch.cat(out, -1)


def test_cold_silence_is_exact_and_scriptable():
    m = torch.jit.script(model())
    assert torch.count_nonzero(run(m, frames(80), [193, 512])) == 0


def test_retirement_at_callback_end_and_silence_does_not_rebuild_tails():
    m = model()
    run(m, frames(1, gate=1), [HOP])
    run(m, frames(50), [50 * HOP])
    assert torch.count_nonzero(m.tails) == 0
    assert torch.all(m.map_state[0, 7:7 + 3 * m.mapper.mapper.slots] == -1)
    run(m, frames(10), [10 * HOP])
    assert torch.count_nonzero(m.tails) == 0


@pytest.mark.parametrize("offset", [0, 95, 191])
def test_single_sample_tap_after_silence_is_registered(offset):
    m = model()
    x = frames(10)
    x[0, 2, 4 * HOP + offset] = 1
    run(m, x, [191, 193, 512])
    assert int(m.map_state[0, 5]) == 1
    assert float(m.envelope_state[0, 2]) == 1


def test_irregular_partitions_match_multiple_retirements():
    x = frames(180)
    x[0, 2, 2 * HOP] = 1
    x[0, 1, 65 * HOP:70 * HOP] = .7
    x[0, 2, 125 * HOP] = 1
    a, b = torch.jit.script(model()), torch.jit.script(model())
    ya = run(a, x, [x.shape[-1]])
    yb = run(b, x, [1, 191, 192, 193, 512, 1024])
    torch.testing.assert_close(ya, yb, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(a.map_state, b.map_state, rtol=0, atol=1e-8)


def test_reset_in_completed_silence_does_not_resurrect_tails():
    m = torch.jit.script(model())
    run(m, torch.cat([frames(1, gate=1), frames(70)], -1), [1024])
    m.set_reset(1.0)
    y = run(m, frames(5), [192])
    assert torch.count_nonzero(y) == 0


def test_interrupted_release_retains_voice_but_completion_retires_it():
    m = model()
    run(m, frames(1, gate=1), [HOP])
    run(m, frames(49), [49 * HOP])
    assert torch.any(m.map_state[0, 7:7 + 3 * m.mapper.mapper.slots] != -1)
    run(m, frames(1, sensor=.5), [HOP])
    assert torch.any(m.map_state[0, 7:7 + 3 * m.mapper.mapper.slots] != -1)
    run(m, frames(50), [50 * HOP])
    assert torch.all(m.map_state[0, 7:7 + 3 * m.mapper.mapper.slots] == -1)


def test_fresh_touch_after_retirement_bypasses_old_refractory_period():
    m = model()
    x = torch.cat([frames(1, gate=1), frames(50), frames(1, gate=1)], -1)
    run(m, x, [x.shape[-1]])
    assert int(m.map_state[0, 5]) == 2
    assert torch.any(m.map_state[0, 7:7 + 3 * m.mapper.mapper.slots] != -1)


def test_script_save_load_and_inference_reset(tmp_path):
    p = tmp_path / "v2.ts"
    torch.jit.script(model()).save(str(p))
    m = torch.jit.load(str(p))
    run(m, frames(1, gate=1), [HOP])
    assert m.set_reset(1.0) == 0
    run(m, frames(60), [193, 512])
    assert torch.count_nonzero(m.tails) == 0


def test_dry_run_restores_all_audio_state():
    m = model()
    state = (m.map_state.clone(), m.envelope_state.clone(), m.tails.clone(), m.quiet.clone())
    m.dry_run(4 * HOP)
    for before, after in zip(state, (m.map_state, m.envelope_state, m.tails, m.quiet)):
        assert torch.equal(before, after)


def test_release_is_exactly_silent_after_deadline_with_fifo_latency():
    m = model()
    x = torch.cat([frames(1, gate=1), frames(70)], -1)
    y = run(m, x, [191, 512, 1024])
    assert torch.count_nonzero(y) > 0
    assert torch.count_nonzero(y[..., 52 * HOP:]) == 0


def test_proximity_reentry_matches_explicitly_retired_reference():
    a, b = model(), model()
    prefix = torch.cat([frames(1, gate=1), frames(60)], -1)
    run(a, prefix, [prefix.shape[-1]])
    run(b, prefix, [191, 512])
    # Independently impose the retirement contract on a reference instance.
    b.map_state = b.map_state.clone()
    b.map_state[:, 3] = 0
    b.map_state[:, 4] = -1
    b.map_state[:, 7:7 + 3 * b.mapper.mapper.slots] = -1
    b.tails = b.synth.initial_tail(2)
    b.quiet = torch.full_like(b.quiet, b.never)
    ya = run(a, frames(8, sensor=.6), [8 * HOP])
    yb = run(b, frames(8, sensor=.6), [193, 512])
    torch.testing.assert_close(ya, yb, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("length", range(1, HOP + 1))
def test_reset_fade_all_fifo_lengths(length):
    m = model()
    due = torch.linspace(-.9, .8, length)
    m.out_fifo = due.clone()
    m.clear()
    w = torch.cos(torch.arange(HOP) * (torch.pi / (2 * (HOP - 1)))).square()
    w[-1] = 0
    expected = torch.cat((due, due[-1:].expand(HOP - length))) * w
    torch.testing.assert_close(m.out_fifo, expected, rtol=1e-6, atol=1e-7)
    assert m.out_fifo.shape == (HOP,)
    assert m.out_fifo[-1] == 0
    assert m.out_fifo.abs().max() <= due.abs().max()


@pytest.mark.parametrize("value", [-1.0, 0.0, 1.0])
def test_reset_single_sample_and_repeated_reset(value):
    m = model()
    m.out_fifo = torch.tensor([value])
    m.clear()
    assert m.out_fifo[0] == value
    assert m.out_fifo[-1] == 0
    if value == 0:
        assert torch.count_nonzero(m.out_fifo) == 0
    m.clear()
    assert m.out_fifo.shape == (HOP,)
    assert m.out_fifo[-1] == 0
    assert torch.isfinite(m.out_fifo).all()


def test_reset_does_not_extend_fifo_ending_in_zero():
    m = model()
    m.out_fifo = torch.tensor([1., -1., 0.])
    m.clear()
    assert torch.count_nonzero(m.out_fifo[2:]) == 0


@pytest.mark.parametrize("phase", [64, 128, 191])
@pytest.mark.parametrize("stage", ["attack", "release"])
def test_scripted_reset_at_fifo_alignments(phase, stage):
    m = torch.jit.script(model())
    if stage == "attack":
        run(m, frames(1), [HOP])
        run(m, frames(1, sensor=.5), [HOP])
        assert 0 < float(m.envelope_state[0, 0]) < 1
        assert float(m.envelope_state[0, 3]) == 0
        x = frames(1, sensor=.5)
    else:
        run(m, frames(2, gate=1), [HOP])
        run(m, frames(1), [HOP])
        assert float(m.envelope_state[0, 3]) > 0
        x = frames(1)
    run(m, x[..., :phase], [phase])
    m.set_reset(1.)
    assert m.out_fifo.shape == (HOP,)
    assert m.out_fifo[-1] == 0
    assert torch.isfinite(m.out_fifo).all()


def test_retirement_preserves_independently_advanced_mapper_fields():
    m = model()
    run(m, torch.cat([frames(1, gate=1), frames(49)], -1), [1024])
    before = m.map_state.clone()
    zeros = torch.zeros(1, 1)
    _, _, expected = m.mapper(zeros, zeros, before)
    run(m, frames(1), [HOP])
    for field in [0, 1, 2, 5, 6, -2, -1]:
        torch.testing.assert_close(m.map_state[:, field], expected[:, field], rtol=0, atol=0)
    assert m.map_state[0, 3] == 0
    assert m.map_state[0, 4] == -1


def test_valid_tap_survives_nonfinite_neighbors():
    m = torch.jit.script(model())
    x = frames(5)
    x[0, 1, HOP + 2] = float("nan")
    x[0, 2, HOP + 3] = float("inf")
    x[0, 2, HOP + 95] = 1
    run(m, x, [191, 193])
    assert int(m.map_state[0, 5]) == 1
    assert torch.isfinite(m.map_state).all()
