import importlib.util
import io
import json
import math
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

SCRIPT = Path(__file__).parents[2] / "scripts/contact_d/voice_model.py"
spec = importlib.util.spec_from_file_location("contact_voice_model", SCRIPT)
vm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vm)

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="no GPU"))]


def make(device="cpu", voice=0, weights="initial", **config):
    torch.manual_seed(0)
    model = vm.VoiceModel(voice, **config)
    with torch.no_grad():
        if weights == "large":  # steep, saturating control dependence
            for layer in (0, 2, 4):
                model.net[layer].weight.mul_(6.0)
        elif weights == "perturbed":  # every parameter moved, as training does
            for p in model.parameters():
                p.add_(0.3 * p.abs().mean().clamp(min=0.1) * torch.randn_like(p))
    return model.to(device).eval()


def inputs(frames=400, batch=2, device="cpu"):
    """20 Hz ticks: zone crossfades, pauses, random-walk motion that starts late."""
    g = torch.Generator().manual_seed(1)
    steps = -(-frames // 5)
    zones = (torch.randn(batch, steps, 4, generator=g).cumsum(1) * 0.6).softmax(-1)
    active = (torch.rand(batch, -(-steps // 10), 1, generator=g) > 0.25).float()
    active[:, 0] = 1
    active = active.repeat_interleave(10, 1)[:, :steps]
    motion = (0.5 + 0.08 * torch.randn(batch, steps, 3, generator=g).cumsum(1)).clamp(0, 1)
    motion[:, :3] = 0
    controls = torch.cat((zones * active, active, motion), -1).repeat_interleave(5, 1)[:, :frames]
    noise = torch.rand(batch, frames * 480, generator=g) * 2 - 1
    return controls.to(device), noise.to(device)


def stream(model, controls, noise, sizes):
    out, state, k, i = [], None, 0, 0
    while k < controls.shape[1]:
        n = min(sizes[i % len(sizes)], controls.shape[1] - k)
        audio, state = model(controls[:, k:k + n], noise[:, k * 480:(k + n) * 480], state)
        out.append(audio)
        k, i = k + n, i + 1
    return torch.cat(out, -1), state


@pytest.mark.parametrize("voice", [0, 1])
def test_shapes_and_state(voice):
    controls, noise = inputs(7)
    audio, state = make(voice=voice)(controls, noise)
    assert audio.shape == (2, 2, 7 * 480) and audio.dtype == torch.float32
    assert torch.isfinite(audio).all()
    assert all(isinstance(k, str) and isinstance(v, torch.Tensor) and v.shape[0] == 2
               for k, v in state.items())


def test_rejects_bad_input():
    model = make()
    controls, noise = inputs(4)
    for bad in [(controls[..., :7], noise), (controls, noise[:, 1:]),
                (controls, noise[:1]), (controls[:, :0], noise[:, :0])]:
        with pytest.raises(ValueError):
            model(*bad)
    with pytest.raises(ValueError):
        vm.VoiceModel(2)
    with pytest.raises(TypeError):
        vm.VoiceModel(0, hiden=1)
    with pytest.raises(ValueError):
        vm.VoiceModel(1, harmonics=100)  # above Nyquist


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("weights", ["initial", "large", "perturbed"])
@pytest.mark.parametrize("sizes", [[1], [7], [64], [1, 3, 50, 12]])
def test_chunked_equals_offline(device, weights, sizes):
    model = make(device, weights=weights)
    controls, noise = inputs(device=device)
    with torch.no_grad():
        full, end = model(controls, noise)
        chunked, chunk_end = stream(model, controls, noise, sizes)
    assert full.abs().max() > 0.01
    assert (full - chunked).abs().max() <= 1e-5
    assert end.keys() == chunk_end.keys()
    for key in end:
        difference = end[key].double() - chunk_end[key].double()
        if key in ("phase", "lfo"):
            difference = (difference + 0.5).remainder(1) - 0.5
        assert difference.abs().max() < (1e-9 if end[key].dtype == torch.float64 else 1e-5), key


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("voice", [0, 1])
def test_full_take_streaming(device, voice):
    model = make(device, voice, weights="large")
    controls, noise = inputs(2000, 1, device)
    with torch.no_grad():
        full, _ = model(controls, noise)
        chunked, _ = stream(model, controls, noise, [97])
    assert (full - chunked).abs().max() <= 1e-5


@pytest.mark.parametrize("device", DEVICES)
def test_causal(device):
    model = make(device)
    controls, noise = inputs(100, device=device)
    changed = controls.clone()
    changed[:, 60:] = torch.tensor([0.0, 0, 1, 0, 1, 0.9, 0.9, 1], device=device)
    with torch.no_grad():
        a, b = model(controls, noise)[0], model(changed, noise)[0]
    # Not bit-equal: the offline FFT spreads rounding error over the whole take.
    assert (a - b)[..., :60 * 480].abs().max() < 1e-6
    assert (a - b)[..., 60 * 480:61 * 480].abs().max() > 1e-3


def test_inputs_and_state_not_mutated_or_aliased():
    model = make()
    controls, noise = inputs(30)
    with torch.no_grad():
        _, state = model(controls, noise)
        before = {k: v.clone() for k, v in state.items()}
        copies = controls.clone(), noise.clone()
        first, new = model(controls, noise, state)
        again, _ = model(controls, noise, state)
        assert torch.equal(first, again)
        assert new is not state
        for value in new.values():  # overwriting the result must not reach the inputs
            value.zero_()
        assert torch.equal(controls, copies[0]) and torch.equal(noise, copies[1])
        assert all(torch.equal(state[k], before[k]) for k in before)
        assert torch.equal(first, model(controls, noise, state)[0])


@pytest.mark.parametrize("voice", [0, 1])
def test_checkpoint_round_trip(voice, tmp_path):
    torch.manual_seed(0)
    model = vm.VoiceModel(voice, hidden=32, reverb_samples=4800, taus_s=(0.03, 2.0)).eval()
    assert model.config["voice"] == voice and model.config["hidden"] == 32
    assert json.loads(json.dumps(model.config)) == model.config
    torch.save(dict(model_config=model.config, state_dict=model.state_dict()), tmp_path / "c.pt")
    saved = torch.load(tmp_path / "c.pt", weights_only=True)
    loaded = vm.VoiceModel(**saved["model_config"]).eval()
    loaded.load_state_dict(saved["state_dict"], strict=True)
    assert loaded.config == model.config
    controls, noise = inputs(20)
    with torch.no_grad():
        assert torch.equal(model(controls, noise)[0], loaded(controls, noise)[0])


@pytest.mark.parametrize("device", DEVICES)
def test_gradients_finite_and_reach_every_parameter(device):
    model = make(device).train()
    controls, noise = inputs(200, device=device)
    deterministic = torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True)  # as train.py does
        audio, state = model(controls, noise)
        more, _ = model(controls, noise, {k: v.detach() for k, v in state.items()})
        x = torch.cat((audio, more)).flatten(0, 1).unfold(-1, 1024, 256)
        (torch.fft.rfft(x).abs() + 1e-5).log().abs().mean().backward()
    finally:
        torch.use_deterministic_algorithms(deterministic)
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
        assert p.grad.abs().sum() > 0, name


def test_silent_until_active():
    model = make()
    controls, noise = inputs(120)
    controls[:, :, 4] = 0
    with torch.no_grad():
        assert model(controls, noise)[0].abs().max() == 0
        controls[:, 60:, 4] = 1
        audio = model(controls, noise)[0]
    assert audio[..., :60 * 480].abs().max() == 0
    assert audio[..., 60 * 480:61 * 480].abs().max() > 1e-4


def spectrum_peak(x):
    n = 8 * len(x)
    return torch.fft.rfft(x * torch.hann_window(len(x)), n=n).abs().argmax().item() * 48000 / n


@pytest.mark.parametrize("voice,root", [(0, 130.81), (1, 261.63)])
def test_x_selects_the_scale_degree(voice, root):
    model = make(voice=voice)
    only = torch.zeros(1, 100, 2 * model.n_partials)
    only[..., 1] = 1  # second multiple of half the pitch
    rest = model.initial_state(1, torch.device("cpu"))
    for x, semitone in [(0.0, 0), (0.13, 2), (0.5, 7), (1.0, 12)]:
        degrees = torch.full((1, 100), x, dtype=torch.float64)
        end, phases, _ = model.pitch(degrees, rest["semitone"], rest["phase"])
        assert end[0, -1, 0].item() == pytest.approx(semitone, abs=1e-6)
        audio = model.oscillators(only, only, phases).flatten()[24000:]
        assert spectrum_peak(audio) == pytest.approx(root * 2 ** (semitone / 12), abs=0.3)


def test_glide_phase_is_the_integral_of_frequency():
    model = make()
    x = torch.cat((torch.zeros(1, 10), torch.ones(1, 10)), 1).double()
    rest = model.initial_state(1, torch.device("cpu"))
    end, phases, last = model.pitch(x, rest["semitone"], rest["phase"])
    s, theta, r = 7.0, 0.0, 0.001 ** (1 / (0.12 * 48000))
    for n in range(20 * 480):
        assert n % 97 or abs((phases[0, n // 480, n % 480, 0].item() - theta + 0.5) % 1 - 0.5) < 1e-9
        theta += 0.5 * 130.81 * 2 ** (s / 12) / 48000
        s = (s - (0 if n < 4800 else 12)) * r + (0 if n < 4800 else 12)
    assert end[0, -1, 0].item() == pytest.approx(s, abs=1e-9)
    assert abs((last[0, 0].item() - theta + 0.5) % 1 - 0.5) < 1e-9


def test_missing_motion_holds_the_last_position():
    model = make()
    controls = torch.zeros(1, 4, 8, dtype=torch.float64)
    controls[0, 1, 5:] = torch.tensor([0.0, 0.2, 0.0])
    controls[0, 2, 5:] = torch.tensor([0.9, 0.0, 0.1])
    held = model.hold_motion(controls, model.rest_xy.repeat(1, 1))
    assert torch.equal(held[0], torch.tensor([[0.5, 0.5], [0, 0.2], [0.9, 0], [0.9, 0]]).double())


def test_reverb_matches_direct_convolution_and_rings_for_seconds():
    model = make()
    dry = torch.zeros(1, 480 * 250)
    dry[0, 100] = 1
    with torch.no_grad():
        wet, _ = model.reverberate(dry, torch.zeros(1, model.taps - 1))
        response = model.impulse_response().float()
    assert torch.allclose(wet[0, :, 100:100 + model.taps], response, atol=1e-7)
    assert wet[0, :, 48000:72000].square().mean().sqrt() > 1e-6
    assert wet[..., :100].abs().max() < 1e-9
    assert not torch.allclose(wet[0, 0], wet[0, 1], atol=1e-4)  # decorrelated channels


def test_leaky_matches_recursion():
    g = torch.Generator().manual_seed(0)
    x, y0 = torch.rand(2, 60, 3, generator=g), torch.rand(2, 3, generator=g)
    decay = torch.tensor([0.1, 0.9, 1.0])
    y, expected = y0, []
    for k in range(60):
        y = decay * y + x[:, k]
        expected.append(y)
    assert torch.allclose(vm.leaky(x, decay, y0), torch.stack(expected, 1), rtol=1e-5)


def test_fft_size():
    for n in (1, 5, 96479, 1055999, 2 ** 20):
        size = vm.fft_size(n)
        assert n <= size and (n < 4 or size < 2 * n)


@pytest.mark.parametrize("device", DEVICES)
def test_torchscript_save_load_matches(device):
    model = make(device)
    buffer = io.BytesIO()
    torch.jit.save(torch.jit.script(model), buffer)
    buffer.seek(0)
    scripted = torch.jit.load(buffer, map_location=device)
    controls, noise = inputs(60, device=device)
    with torch.no_grad():
        expected = model(controls, noise)[0]
        assert (scripted(controls, noise)[0] - expected).abs().max() <= 1e-5
        assert (stream(scripted, controls, noise, [1, 9])[0] - expected).abs().max() <= 1e-5


def synthetic_target(controls):
    """Independent of the model: lagged zone levels on different spectra, panned by x,
    with a sparse exponential echo."""
    batch, frames, _ = controls.shape
    t = torch.arange(frames * 480, device=controls.device) / 48000
    f = 130.81 * 2 ** (7 / 12)
    spectra = [[1 / k ** 2 for k in range(1, 9)], [1.0, 0.4], [1 / k for k in range(1, 13)], [0.0, 1.0, 0.5]]
    level = torch.zeros(batch, 4, device=controls.device)
    levels = []
    for k in range(frames):
        level = level + 0.3 * (controls[:, k, :4] * controls[:, k, 4:5] - level)
        levels.append(level)
    levels = torch.stack(levels, 1).repeat_interleave(480, 1)
    dry = 0
    for i, spectrum in enumerate(spectra):
        wave = sum(a * torch.sin(2 * math.pi * f * (k + 1) * t) for k, a in enumerate(spectrum))
        dry = dry + 0.12 * levels[..., i] * wave
    x = controls[..., 5].repeat_interleave(480, 1)
    out = torch.stack((dry * (1 - 0.8 * x), dry * (0.2 + 0.8 * x)), 1)
    echo = out.clone()
    for i in range(1, 8):
        echo[..., i * 2400:] += 0.25 * 0.7 ** i * out.flip(1)[..., :-i * 2400]
    return echo


def spectral_loss(prediction, target):
    total = 0.0
    for n in (256, 1024, 4096):
        window = torch.hann_window(n, device=target.device)

        def log_magnitude(x):
            spectrum = torch.fft.rfft(x.unfold(-1, n, n // 4) * window) / window.sum()
            return 0.5 * (torch.view_as_real(spectrum).square().sum(-1) + 1e-10).log()

        total = total + (log_magnitude(prediction) - log_magnitude(target)).abs().mean() / 3
    return total


def test_short_overfit():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    controls, noise = inputs(200, 2, device)
    controls[..., 5] = controls[..., 5].clamp(0.5, 0.62)  # one scale degree
    target = synthetic_target(controls)
    model = make(device, reverb_samples=24000).train()
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-3)
    losses = []
    for _ in range(150):
        optimizer.zero_grad()
        loss = spectral_loss(model(controls, noise)[0], target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(loss.item())
    print(f"overfit: {losses[0]:.3f} -> {losses[-1]:.3f}")
    assert losses[-1] < 0.5 * losses[0]
    with torch.no_grad():  # still exact after training
        full = model(controls, noise)[0]
        assert (full - stream(model, controls, noise, [1, 13])[0]).abs().max() <= 1e-5
