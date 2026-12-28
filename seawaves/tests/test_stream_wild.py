import torch
import pytest

from seawaves.tests.test_mapper_wild import fixture_bank


def new_model():
    from seawaves.export.nnar_wild import SeaWavesWild
    return SeaWavesWild(fixture_bank(), [1.] * 96, 1.7575876641916413).eval()


def run(model, x, sizes):
    out = []
    with torch.inference_mode():
        i = k = 0
        while i < x.shape[-1]:
            n = sizes[k % len(sizes)]
            out.append(model(x[..., i:i+n]))
            i += n
            k += 1
    return torch.cat(out, -1)


def test_streaming_partition_and_latency():
    x = torch.zeros(1, 3, 192 * 12)
    x[:, 0] = 123
    x[:, 2, 192 * 2 + 191] = 1
    a = torch.jit.script(new_model())
    b = torch.jit.script(new_model())
    y = run(a, x, [len(x[0, 0])])
    z = run(b, x, [1, 191, 192, 193, 512, 1024])
    torch.testing.assert_close(y, z, atol=1e-6, rtol=1e-5)
    assert torch.count_nonzero(y[..., :192 * 3]) == 0
    assert torch.count_nonzero(y[..., 192 * 3:]) > 0
    assert torch.isfinite(y).all()


@pytest.mark.parametrize("offset", [0, 1, 191])
def test_touch_opens_master_immediately_after_silence(offset):
    m = torch.jit.script(new_model())
    x = torch.zeros(1, 3, 192 * 10)
    x[:, 0] = 1
    x[0, 2, 192 * 4 + offset] = 1
    y = run(m, x, [193, 512])
    assert int(m.map_state[0, 5]) == 1
    assert float(m.envelope_state[0, 2]) == 1.
    assert torch.count_nonzero(y[..., 192 * 5:]) > 0


def test_diagnostic_stems_equal_public_mix():
    x = torch.zeros(1, 3, 192 * 8)
    x[:, 0] = 3
    x[:, 1] = .3
    x[:, 2, 384:576] = 1
    a = torch.jit.script(new_model())
    b = torch.jit.script(new_model())
    with torch.inference_mode():
        mix = a(x)
        stems = b.forward_stems(x)
    assert stems.shape == (1, 2, x.shape[-1])
    torch.testing.assert_close(mix, stems.sum(1, keepdim=True).clamp(-1, 1))


def test_synthetic_hold_headroom_and_runtime():
    m = torch.jit.script(new_model())
    peak = 0.
    for i in range(0, 10001, 256):
        n = min(256, 10001 - i)
        x = torch.ones(1, 3, n * 192)
        x[:, 0] = 123
        with torch.inference_mode():
            stems = m.forward_stems(x)
        signal = stems.sum(1)
        assert torch.isfinite(signal).all()
        peak = max(peak, float(signal.abs().max()))
    assert peak <= 10 ** (-1 / 20), f"preclamp peak {peak}"
    assert int(m.map_state[0, 5]) == 47


def test_reset_dry_run_and_reentry():
    m = torch.jit.script(new_model())
    state = [m.map_state.clone(), m.envelope_state.clone(), m.tails.clone(), m.quiet.clone()]
    m.dry_run(4 * 192)
    for before, after in zip(state, [m.map_state, m.envelope_state, m.tails, m.quiet]):
        assert torch.equal(before, after)
    x = torch.zeros(1, 3, 192 * 54)
    x[:, 0] = 123
    x[:, 2, 0] = 1
    x[:, 2, 192 * 52] = 1
    run(m, x, [191, 512])
    assert int(m.map_state[0, 5]) == 1
    x = torch.zeros(1, 3, 192 * 76)
    x[:, 0] = 123
    x[:, 2, 192 * 73] = 1
    run(m, x, [191, 512])
    assert int(m.map_state[0, 5]) == 2
    m.set_reset(1.)
    y = torch.zeros(1, 3, 192 * 4)
    y[:, 0] = 123
    assert torch.isfinite(run(m, y, [193])).all()


def test_real_threshold_and_counterfactual_gate():
    # The physical wrapper makes the gate; independent controls are diagnostics.
    mapped = torch.tensor([.1, .5, .98, .980001, 1.])
    assert (mapped > .98).tolist() == [False, False, False, True, True]
    m = new_model()
    x = torch.zeros(1, 3, 384)
    x[:, 0] = 1
    x[:, 1] = .1
    x[:, 2] = 1  # counterfactual, cannot occur under the real wrapper rule
    run(m, x, [192])
    assert int(m.map_state[0, 5]) == 1


@pytest.mark.parametrize("seed", [1, 123, 16777215])
@pytest.mark.parametrize("offset", [0, 1, 191])
def test_synthetic_onset_transient_is_finite_and_under_target(seed, offset):
    x = torch.zeros(1, 3, 192 * 12)
    x[:, 0] = seed
    x[:, 2, 192 * 3 + offset] = 1
    model = torch.jit.script(new_model())
    with torch.inference_mode():
        stems = model.forward_stems(x)
    signal = stems.sum(1)[0]
    onset = signal[192 * 4:192 * 8]
    assert torch.isfinite(onset).all()
    assert float(signal.abs().max()) <= 10 ** (-1 / 20)
    first_difference = torch.diff(signal, prepend=torch.zeros(1))
    high_frequency_proxy = torch.mean(torch.diff(onset).square())
    assert torch.isfinite(first_difference).all()
    assert 0 < float(high_frequency_proxy)


def test_rendered_timbre_contrast_at_matched_constant_background():
    from seawaves.common.bands import band_levels

    spectra = []
    for proximity in (.1, .5):
        x = torch.zeros(1, 3, 192 * 400)
        x[:, 0] = 123
        x[:, 1] = proximity
        y = run(torch.jit.script(new_model()), x, [192 * 128])
        levels = band_levels(y[0])[0, -100:].mean(0)
        spectra.append(levels - levels[0])
    assert float((spectra[1][3] - spectra[0][3])) > 3.


def test_master_first_touch_partial_release_and_proximity_opening():
    from seawaves.export.nnar_wild import WildEnvelope

    envelope = torch.jit.script(WildEnvelope())
    state = envelope.initial_state(1)
    silent, state = envelope(torch.zeros(1, 4), torch.zeros(1, 4), state)
    assert torch.count_nonzero(silent) == 0
    opened, state = envelope(torch.zeros(1, 1), torch.ones(1, 1), state)
    assert torch.all(opened == 1)
    _, state = envelope(torch.zeros(1, 25), torch.zeros(1, 25), state)
    reopened, state = envelope(torch.zeros(1, 1), torch.ones(1, 1), state)
    assert torch.all(reopened == 1)
    _, state = envelope(torch.zeros(1, 50), torch.zeros(1, 50), state)
    bg, state = envelope(torch.ones(1, 1), torch.zeros(1, 1), state)
    assert 0 < float(bg[0, 0]) < float(bg[0, -1]) < 1


def test_oversized_unseeded_warmup_is_bounded_and_restores_state(monkeypatch):
    m = new_model()
    before = [m.map_state.clone(), m.envelope_state.clone(), m.tails.clone(), m.quiet.clone()]
    sizes = []
    original = m.synth.forward

    def observe(mags, noise, tail):
        sizes.append(mags.shape[1])
        return original(mags, noise, tail)

    monkeypatch.setattr(m.synth, "forward", observe)
    with torch.inference_mode():
        y = m(torch.zeros(1, 3, 513 * 192))
    assert torch.count_nonzero(y) == 0
    assert sizes and max(sizes) <= 256
    for a, b in zip(before, [m.map_state, m.envelope_state, m.tails, m.quiet]):
        assert torch.equal(a, b)
    sizes.clear()
    m.dry_run(513 * 192)
    assert sizes and max(sizes) <= 256
    for a, b in zip(before, [m.map_state, m.envelope_state, m.tails, m.quiet]):
        assert torch.equal(a, b)


def test_rendered_wave_has_finite_fir_tail_then_stops():
    m = torch.jit.script(new_model())
    x = torch.zeros(1, 3, 280 * 192)
    x[:, 0] = 123
    x[:, 1] = 1.
    x[:, 2] = 1.
    with torch.inference_mode():
        wave = m.forward_stems(x)[0, 1]
    # Frame 250 is the first with zero new event input; FIFO adds one hop.
    tail = wave[251 * 192:271 * 192]
    assert torch.isfinite(tail).all()
    assert torch.count_nonzero(tail) > 0
    assert torch.count_nonzero(wave[271 * 192:]) == 0


def test_synthetic_transient_metrics_for_onset_reentry_and_reset():
    m = torch.jit.script(new_model())
    prefix = torch.zeros(1, 3, 140 * 192)
    prefix[:, 0] = 123
    prefix[:, 1, :80 * 192] = .5
    prefix[:, 2, 80 * 192] = 1.
    # 25 frames of master release followed by a counterfactual held touch.
    prefix[:, 2, 106 * 192] = 1.
    y = run(m, prefix, [512, 1024])[0, 0]
    m.set_reset(1.)
    suffix = torch.zeros(1, 3, 4 * 192)
    suffix[:, 0] = 123
    reset_y = run(m, suffix, [193])[0, 0]
    windows = {
        "steady": (y[55 * 192:75 * 192], y[55 * 192 - 1]),
        "onset": (y[81 * 192:85 * 192], y[81 * 192 - 1]),
        "partial_release_reentry": (y[107 * 192:111 * 192], y[107 * 192 - 1]),
        "reset": (reset_y[:192], y[-1]),
    }
    metrics = {}
    for name, (window, before) in windows.items():
        window = window.double()
        delta = torch.diff(torch.cat([before.double().view(1), window]))
        taper = torch.hann_window(window.numel(), dtype=window.dtype)
        spectrum = torch.fft.rfft(window * taper)
        frequency = torch.fft.rfftfreq(window.numel(), 1 / 48000.)
        high = 2 * spectrum[frequency >= 4000].abs().square().sum() / (
            window.numel() * taper.square().sum())
        metrics[name] = (float(delta.abs().max()), float(delta.square().mean()), float(high))
        assert torch.isfinite(delta).all() and torch.isfinite(high) and float(high) > 0
    print("synthetic transient (max diff, mean squared diff, 4kHz+ Hann power):", metrics)
