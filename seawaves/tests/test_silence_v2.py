"""Finite mixed-output fade; the synthesis remains active beneath the fade."""
import torch

from seawaves.common.silence_v2 import SeaSilenceEnvelope


def render(module, controls, chunks, touch=None):
    state = module.initial_state(controls.shape[0])
    if touch is None:
        touch = torch.zeros_like(controls)
    pieces = []
    start = 0
    for size in chunks:
        part, state = module(controls[:, start:start + size],
                             touch[:, start:start + size], state)
        pieces.append(part)
        start += size
    assert start == controls.shape[1]
    return torch.cat(pieces, 1), state


def test_cold_zero_and_full_near():
    m = SeaSilenceEnvelope()
    zero, _ = render(m, torch.zeros(1, 100), [100])
    near, _ = render(m, torch.ones(1, 100), [100])
    assert torch.count_nonzero(zero) == 0
    assert torch.all(near == 1)


def test_finite_release_and_reentry_are_smooth():
    controls = torch.cat((torch.ones(1, 30), torch.zeros(1, 70),
                          torch.ones(1, 70)), 1)
    m = SeaSilenceEnvelope()
    gain, _ = render(m, controls, [170])
    assert torch.count_nonzero(gain[:, 80 * 192:100 * 192]) == 0
    assert gain[0, -1] == 1
    assert torch.max(torch.abs(torch.diff(gain, dim=1))) <= 1 / (50 * 192) + 1e-6


def test_interrupt_and_irregular_frame_chunks_match_scripted():
    controls = torch.tensor([[0.] * 7 + [1.] * 29 + [0.] * 21 +
                             [1.] * 17 + [0.] * 54])
    a, sa = render(SeaSilenceEnvelope(), controls, [128])
    b, sb = render(torch.jit.script(SeaSilenceEnvelope()), controls,
                   [1, 7, 29, 1, 37, 53])
    torch.testing.assert_close(a, b, atol=0, rtol=0)
    torch.testing.assert_close(sa, sb, atol=0, rtol=0)
    assert a.max() > 0
    assert torch.count_nonzero(a[:, -192:]) == 0


def test_tiny_positive_and_nonfinite_controls():
    controls = torch.tensor([[0., .01, .01, float("nan"), float("inf")]])
    out, state = render(SeaSilenceEnvelope(), controls, [5])
    assert out[:, 192:576].max() > 0
    assert torch.isfinite(out).all() and torch.isfinite(state).all()


def test_short_touch_after_silence_opens_and_releases_for_full_duration():
    controls = torch.zeros(1, 80)
    touch = torch.zeros_like(controls)
    touch[:, 10] = 1
    out, _ = render(SeaSilenceEnvelope(), controls, [4, 7, 17, 52], touch)
    assert out[0, 11 * 192 - 1] == 1
    assert out[0, 30 * 192] > .5
    assert torch.count_nonzero(out[:, 61 * 192:]) == 0


def test_subthreshold_touch_stays_silent():
    controls = torch.zeros(1, 60)
    touch = torch.full_like(controls, .5)
    out, _ = render(SeaSilenceEnvelope(), controls, [60], touch)
    assert torch.count_nonzero(out) == 0
