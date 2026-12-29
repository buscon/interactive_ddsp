import importlib.util
import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

SCRIPT = Path(__file__).parents[2] / "scripts/contact_d/model.py"
spec = importlib.util.spec_from_file_location("contact_model", SCRIPT)
cm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cm)

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="no GPU"))]


def make(n_controls, device="cpu", gain=1.0):
    torch.manual_seed(0)
    model = cm.ContactModel(n_controls)
    with torch.no_grad():  # louder and more control dependent than the initial state
        model.decoder[-1].weight.mul_(gain)
    return model.to(device).eval()


def inputs(n_controls, frames=400, batch=2, device="cpu"):
    """20 Hz held random walk with dropouts, contact, and two strikes."""
    g = torch.Generator().manual_seed(1)
    steps = -(-frames // 5)
    prox = (0.8 + 0.06 * torch.randn(batch, steps, generator=g).cumsum(1)).clamp(0, 1)
    valid = (torch.rand(batch, steps, generator=g) > 0.15).float()
    held = torch.stack((prox * valid, valid), -1).repeat_interleave(5, 1)[:, :frames]
    gong = torch.zeros(batch, frames, 1)
    gong[:, [frames // 7, frames // 2]] = 1
    controls = torch.cat((held, gong), -1)[..., :n_controls]
    noise = torch.rand(batch, frames * 480, generator=g) * 2 - 1
    return controls.to(device), noise.to(device)


def stream(model, controls, noise, sizes):
    out, state, k, i = [], None, 0, 0
    while k < controls.shape[1]:
        n = min(sizes[i % len(sizes)], controls.shape[1] - k)
        audio, state = model(controls[:, k:k + n], noise[:, k * 480:(k + n) * 480], state)
        out.append(audio)
        k, i = k + n, i + 1
    return torch.cat(out, 1), state


@pytest.mark.parametrize("n_controls", [2, 3])
def test_shapes_and_state(n_controls):
    controls, noise = inputs(n_controls, 7)
    audio, state = make(n_controls)(controls, noise)
    assert audio.shape == (2, 7 * 480) and audio.dtype == torch.float32
    assert torch.isfinite(audio).all()
    assert all(isinstance(k, str) and isinstance(v, torch.Tensor) and v.shape[0] == 2
               for k, v in state.items())


@pytest.mark.parametrize("n_controls", [2, 3])
def test_rejects_bad_input(n_controls):
    model = make(n_controls)
    controls, noise = inputs(n_controls, 4)
    for bad in [(controls[..., :1], noise), (controls, noise[:, 1:]),
                (controls[:, :0], noise[:, :0])]:
        with pytest.raises(ValueError):
            model(*bad)
    with pytest.raises(ValueError):
        cm.ContactModel(4)
    with pytest.raises(TypeError):
        cm.ContactModel(3, hiden=1)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("n_controls", [2, 3])
@pytest.mark.parametrize("sizes", [[1], [7], [64], [1, 3, 50, 12]])
def test_chunked_equals_offline(device, n_controls, sizes):
    model = make(n_controls, device, gain=8.0)
    controls, noise = inputs(n_controls, device=device)
    with torch.no_grad():
        full, end = model(controls, noise)
        chunked, chunk_end = stream(model, controls, noise, sizes)
    assert full.abs().max() > 0.05
    assert (full - chunked).abs().max() <= 1e-5
    assert end.keys() == chunk_end.keys()
    for key in end.keys() - {"pulse"}:
        assert torch.allclose(end[key].double(), chunk_end[key].double(), atol=1e-4), key
    wrapped = (end["pulse"] - chunk_end["pulse"] + 0.5).remainder(1) - 0.5
    assert wrapped.abs().max() < 1e-5


@pytest.mark.parametrize("device", DEVICES)
def test_full_take_streaming(device):
    model = make(3, device, gain=8.0)
    controls, noise = inputs(3, 2000, 1, device)
    with torch.no_grad():
        full, _ = model(controls, noise)
        chunked, _ = stream(model, controls, noise, [97])
    assert (full - chunked).abs().max() <= 1e-5


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("n_controls", [2, 3])
@pytest.mark.parametrize("seed", [0, 1])
def test_streaming_with_rounding_amplifying_gru(device, n_controls, seed):
    """Large GRU weights amplify rounding, as the trained 3ch model did after a gong.

    With a float32 recurrence on CUDA some of these cases drift far above the
    tolerance (up to 0.6); ordinary initial weights do not show the problem.
    """
    torch.manual_seed(seed)
    model = cm.ContactModel(n_controls)
    with torch.no_grad():
        model.decoder[-1].weight.mul_(8)
        model.gru.weight_hh_l0.mul_(6)
        model.gru.weight_ih_l0.mul_(6)
    model.to(device).eval()
    controls, noise = inputs(n_controls, 2000, 1, device)
    with torch.no_grad():
        full, end = model(controls, noise)
        for sizes in ([1, 3, 10, 50, 137], [97]):
            chunked, chunk_end = stream(model, controls, noise, sizes)
            assert (full - chunked).abs().max() <= 1e-5
            assert torch.allclose(end["hidden"], chunk_end["hidden"], rtol=0, atol=1e-6)


def test_float64_recurrence_keeps_float32_weights_and_matches_gru():
    model = make(3)
    controls, noise = inputs(3, 20)
    with torch.no_grad():
        _, state = model(controls, noise)
        assert state["hidden"].dtype == torch.float64
        assert all(p.dtype == torch.float32 for p in model.parameters())
        x = torch.cat((controls, torch.zeros(2, 20, len(model.zone_edges))), -1)
        encoded, out, hidden = model.recurrent(x, torch.zeros(2, model.config["hidden"]))
        expected, expected_hidden = model.gru(model.encoder(x))
        # A float32 state from before the change is accepted.
        old = dict(state, hidden=state["hidden"].float())
        assert torch.allclose(model(controls, noise, old)[0],
                              model(controls, noise, state)[0], atol=1e-5)
    assert torch.allclose(encoded, model.encoder(x), atol=1e-6)
    assert torch.allclose(out, expected, atol=1e-5)
    assert torch.allclose(hidden.float(), expected_hidden[0], atol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_recurrence_is_torchscript_compatible(device, tmp_path):
    class Recurrence(torch.nn.Module):
        recurrent = cm.ContactModel.recurrent

        def __init__(self, model):
            super().__init__()
            self.encoder, self.gru = model.encoder, model.gru

        def forward(self, x, hidden):
            return self.recurrent(x, hidden)

    module = Recurrence(make(3, device)).eval()
    x = torch.rand(1, 30, 3 + len(cm.DEFAULTS["zones"]), device=device)
    hidden = torch.zeros(1, cm.DEFAULTS["hidden"], dtype=torch.float64, device=device)
    torch.jit.script(module).save(str(tmp_path / "r.ts"))
    with torch.no_grad():
        for a, b in zip(torch.jit.load(str(tmp_path / "r.ts"))(x, hidden), module(x, hidden)):
            assert torch.allclose(a, b)


@pytest.mark.parametrize("n_controls", [2, 3])
def test_causal(n_controls):
    model = make(n_controls)
    controls, noise = inputs(n_controls, 100)
    changed, changed_noise = controls.clone(), noise.clone()
    changed[:, 60:, 0] = 0.95
    changed[:, 60:, 1] = 1
    if n_controls == 3:
        changed[:, 60, 2] = 1
    changed_noise[:, 60 * 480:] *= -1
    with torch.no_grad():
        a = model(controls, noise)[0]
        b = model(changed, changed_noise)[0]
        c = model(changed, noise)[0]
    assert torch.equal(a[:, :60 * 480], b[:, :60 * 480])
    assert torch.equal(a[:, :60 * 480], c[:, :60 * 480])
    assert not torch.allclose(a[:, 60 * 480:61 * 480], c[:, 60 * 480:61 * 480])


@pytest.mark.parametrize("n_controls", [2, 3])
def test_inputs_and_state_not_mutated_or_aliased(n_controls):
    model = make(n_controls)
    controls, noise = inputs(n_controls, 30)
    with torch.no_grad():
        _, state = model(controls, noise)
        before = {k: v.clone() for k, v in state.items()}
        copies = controls.clone(), noise.clone()
        first, new = model(controls, noise, state)
        again, _ = model(controls, noise, state)
        assert torch.equal(first, again)
        assert torch.equal(controls, copies[0]) and torch.equal(noise, copies[1])
        assert new is not state
        for value in new.values():  # overwriting the result must not reach the inputs
            value.zero_()
        controls_ok = torch.equal(controls, copies[0]) and torch.equal(noise, copies[1])
    assert controls_ok
    assert all(torch.equal(state[k], before[k]) for k in before)


@pytest.mark.parametrize("n_controls", [2, 3])
def test_checkpoint_round_trip(n_controls, tmp_path):
    torch.manual_seed(0)
    model = cm.ContactModel(n_controls, hidden=32, decays_s=(0.1, 3.0)).eval()
    assert model.config["n_controls"] == n_controls and model.config["hidden"] == 32
    assert json.loads(json.dumps(model.config)) == model.config
    torch.save(dict(model_config=model.config, state_dict=model.state_dict()), tmp_path / "c.pt")
    saved = torch.load(tmp_path / "c.pt", weights_only=True)
    loaded = cm.ContactModel(**saved["model_config"]).eval()
    loaded.load_state_dict(saved["state_dict"], strict=True)
    assert loaded.config == model.config
    controls, noise = inputs(n_controls, 20)
    with torch.no_grad():
        assert torch.equal(model(controls, noise)[0], loaded(controls, noise)[0])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("n_controls", [2, 3])
def test_gradients_finite_and_reach_every_parameter(device, n_controls):
    model = make(n_controls, device).train()
    controls, noise = inputs(n_controls, 200, device=device)
    audio, state = model(controls, noise)
    more, _ = model(controls, noise, {k: v.detach() for k, v in state.items()})
    spectrum = torch.stft(torch.cat((audio, more)), 1024, return_complex=True,
                          window=torch.hann_window(1024, device=device))
    (spectrum.abs() + 1e-5).log().abs().mean().backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
        assert p.grad.abs().sum() > 0, name


def test_gong_impulse_persists_for_seconds():
    model = make(3)
    frames = 800
    controls = torch.zeros(1, frames, 3)
    struck = controls.clone()
    struck[0, 50, 2] = 1
    noise = torch.zeros(1, frames * 480)
    with torch.no_grad():
        difference = model(struck, noise)[0] - model(controls, noise)[0]
        state = model(struck, noise)[1]
    rms = difference.reshape(frames, 480).square().mean(1).sqrt()
    assert rms[:50].max() == 0
    assert rms[50:60].max() > 1e-4
    assert rms[550:].mean() > 1e-4  # more than five seconds after the strike
    slow = model.config["decays_s"][-1]
    expected = torch.tensor(-(frames - 51) / 100 / slow).exp()
    assert torch.isclose(state["decay"][0, -1], expected, rtol=1e-3)


def test_leaky_matches_recursion():
    g = torch.Generator().manual_seed(0)
    x, y0 = torch.rand(2, 60, 3, generator=g), torch.rand(2, 3, generator=g)
    decay = torch.tensor([0.1, 0.9, 1.0])
    y, expected = y0, []
    for k in range(60):
        y = decay * y + x[:, k]
        expected.append(y)
    assert torch.allclose(cm.leaky(x, decay, y0), torch.stack(expected, 1), rtol=1e-5)


def test_tracking_hold_median_and_pulse_rate():
    model = make(2)

    def track(prox, valid):
        controls = torch.tensor([prox, valid], dtype=torch.float32).T.repeat_interleave(5, 0)[None]
        return model.track(controls, model.initial_state(1, "cpu"))

    held, _, cycles, _ = track([0, 0.9, 0.5, 0.9, 0, 0, 0.7, 0.2], [0, 1, 1, 1, 0, 0, 1, 1])
    # rest, first, outlier rejected, first, dropout held, restarted median
    expected = [0.36, 0.9, 0.9, 0.9, 0.9, 0.9, 0.7, 0.7]
    assert torch.allclose(held[0, ::5], torch.tensor(expected))
    for prox, hz in [(0.5, 1.15), (1.0, 50.0)]:
        cycles = track([prox] * 20, [1] * 20)[2]
        assert cycles[0, -1].item() * 100 == pytest.approx(hz, rel=1e-3)


def test_bell_pulses_have_expected_rate_and_carrier():
    model = make(2)
    frames = 200
    ones = torch.ones(1, frames, model.n_bell)
    levels = ones * torch.tensor([1.0] + [0.0] * (model.n_bell - 1))
    frame = torch.arange(frames, dtype=torch.float64)[None, :, None]
    phase = (frame * model.block_cycles).remainder(1).mul(2 * torch.pi).float()
    cycles = torch.full((1, frames, 1), 0.05)  # 5 Hz
    start = (frame * 0.05).remainder(1).float()
    with torch.no_grad():
        audio = model.bell_pulses(levels, levels, phase, start, cycles).flatten()
    peak = torch.fft.rfft(audio * torch.hann_window(len(audio))).abs().argmax() * 0.5
    assert peak.item() == pytest.approx(329.63, abs=0.5)
    envelope = audio.reshape(-1, 480).square().mean(1)
    spectrum = torch.fft.rfft(envelope - envelope.mean()).abs()
    assert spectrum.argmax().item() * 0.5 == pytest.approx(5.0)


def test_noise_filter_matches_direct_convolution():
    model = make(2)
    g = torch.Generator().manual_seed(0)
    band = torch.rand(1, 1, model.config["noise_bands"], generator=g)
    bands, noise = band.expand(1, 6, -1), torch.rand(1, 6 * 480, generator=g) * 2 - 1
    out, _ = model.filtered_noise(bands, bands, noise, torch.zeros(1, model.taps - 1))
    taps = torch.fft.irfft(band[0, 0]).roll(model.taps // 2) * model.window
    padded = torch.nn.functional.pad(noise, (model.taps - 1, 0))
    direct = torch.nn.functional.conv1d(padded[None], taps.flip(0)[None, None])
    assert torch.allclose(out.flatten(), direct.flatten(), atol=1e-5)


def test_note_phases_are_optional_and_set_only_the_fundamentals():
    default = cm.ContactModel(3)
    old_config = {k: v for k, v in default.config.items() if k != "note_phases"}  # earlier checkpoints
    assert torch.equal(cm.ContactModel(**old_config).start_cycles, default.start_cycles)
    phases = [0.1, 0.2, 0.3, 0.4, 0.45, 0.55, None]
    model = cm.ContactModel(3, note_phases=phases)
    changed = (model.start_cycles != default.start_cycles).nonzero().flatten()
    hz = model.block_cycles[changed] * cm.SAMPLE_RATE / cm.BLOCK
    expected = [cm.midi_hz(n) for n in cm.DEFAULTS["notes"][:6]]
    assert sorted(hz.tolist()) == pytest.approx(expected, abs=0.01)
    assert sorted(model.start_cycles[changed].tolist()) == pytest.approx(phases[:6])
    assert set(model.state_dict()) == set(default.state_dict())
    with pytest.raises(ValueError):
        cm.ContactModel(3, note_phases=[0.1])
