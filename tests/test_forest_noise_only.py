import importlib.util
import subprocess

import numpy as np
import torch

from engine_ddsp.sensor_ddsp import SensorDDSP
from scripts.export_sentire_nn import SentireNN


def _model(noise_only=False, n_bands=17, hidden=16):
    return SensorDDSP(
        [110.0] * 6, n_sounds=6, hidden_size=hidden, n_harmonic=8,
        n_bands=n_bands, block_size=480, sampling_rate=48000,
        sound_emb_dim=4, tilt_init=True, noise_only=noise_only,
    )


def _inputs(frames=4):
    torch.manual_seed(19)
    sensor = torch.rand(1, frames, 1)
    touch = torch.rand(1, frames, 3)
    ids = torch.tensor([2])
    return sensor, touch, ids


def test_default_is_bit_identical_to_d493f2c(tmp_path):
    root = __file__.split("/tests/")[0]
    source = subprocess.check_output(
        ["git", "-C", root, "show", "d493f2c:engine_ddsp/sensor_ddsp.py"], text=True
    )
    module_file = tmp_path / "sensor_ddsp_old.py"
    module_file.write_text(source)
    # Relative imports in the historical module need its original package context.
    spec = importlib.util.spec_from_file_location("engine_ddsp.sensor_ddsp_old", module_file)
    old_module = importlib.util.module_from_spec(spec)
    old_module.__package__ = "engine_ddsp"
    spec.loader.exec_module(old_module)
    for bands, sounds in ((17, 5), (65, 4), (129, 6)):
        torch.manual_seed(101)
        old = old_module.SensorDDSP([110.0] * sounds, n_sounds=sounds,
                                    hidden_size=16, n_harmonic=8, n_bands=bands,
                                    sound_emb_dim=4, block_size=480)
        torch.manual_seed(101)
        new = SensorDDSP([110.0] * sounds, n_sounds=sounds, hidden_size=16,
                         n_harmonic=8, n_bands=bands, sound_emb_dim=4,
                         block_size=480, noise_only=False)
        new.load_state_dict(old.state_dict())
        sensor, touch, ids = _inputs(3)
        torch.manual_seed(202)
        y_old = old(sensor, touch, ids, note=torch.zeros(1, 3, 1))
        torch.manual_seed(202)
        y_new = new(sensor, touch, ids, note=torch.zeros(1, 3, 1))
        assert torch.equal(y_old, y_new)


def test_noise_only_ignores_harmonic_and_f0_weights_and_is_audible():
    model = _model(noise_only=True).eval()
    sensor, touch, ids = _inputs()
    note = torch.zeros(1, sensor.shape[1], 1)
    torch.manual_seed(4)
    y = model(sensor, touch, ids, note=note)
    with torch.no_grad():
        model.harmonic_head.weight.add_(100)
        model.harmonic_head.bias.sub_(100)
        model.f0_head.weight.mul_(-99)
        model.f0_head.bias.add_(100)
    torch.manual_seed(4)
    y_changed = model(sensor, touch, ids, note=note)
    assert torch.equal(y, y_changed)
    assert torch.isfinite(y).all()
    assert y.abs().max() > 1e-5


def test_129_noise_bands_all_receive_gradient():
    model = _model(noise_only=True, n_bands=129)
    sensor, touch, ids = _inputs(2)
    torch.manual_seed(3)
    y = model(sensor, touch, ids, note=torch.zeros(1, 2, 1))
    y.square().mean().backward()
    grad = model.noise_head.bias.grad
    assert torch.isfinite(grad).all()
    assert torch.all(grad != 0)


def test_noise_only_sentire_step_block_matches_training_forward():
    torch.manual_seed(44)
    ref = _model(noise_only=True, n_bands=129)
    ref.eval()
    reverb_t = ref.reverb.t
    reverb_ir = (
        ref.reverb.noise.detach()
        * torch.exp(-torch.nn.functional.softplus(-ref.reverb.decay.detach()) * reverb_t * 500.0)
        * torch.sigmoid(ref.reverb.wet.detach())
    ).squeeze(0).squeeze(-1)
    reverb_ir[0] = 1.0
    # Use the same weights in the flattened streaming implementation.
    stream = SentireNN(
        n_sounds=6, hidden_size=16, n_harmonic=8, n_bands=129,
        sampling_rate=48000, block_size=480, in_ratio=64, sound_emb_dim=4,
        max_f0_octaves=1.0, f0_base=ref.f0_base,
        lfo_rate_base=ref.lfo_rate_base, lfo_depth_mul_base=ref.lfo_depth_mul_base,
        lfo_depth_add_base=ref.lfo_depth_add_base, attack_lag_s=ref.attack_lag_s,
        touch_mode=1, noise_history=False, hold_controls=True, noise_only=True,
        use_reverb=True, reverb_ir=reverb_ir,
    )
    sd = stream.state_dict()
    mappings = {
        "mlp_sensor_0": "mlp_sensor.0", "mlp_sensor_1": "mlp_sensor.1",
        "mlp_sensor_3": "mlp_sensor.3", "mlp_sensor_4": "mlp_sensor.4",
        "mlp_touch_0": "mlp_touch.0", "mlp_touch_1": "mlp_touch.1",
        "mlp_touch_3": "mlp_touch.3", "mlp_touch_4": "mlp_touch.4",
        "out_mlp_0": "out_mlp.0", "out_mlp_1": "out_mlp.1",
        "out_mlp_3": "out_mlp.3", "out_mlp_4": "out_mlp.4",
    }
    for out, src in mappings.items():
        for suffix in ("weight", "bias"):
            sd[f"{out}.{suffix}"] = ref.state_dict()[f"{src}.{suffix}"]
    for name in ("sound_emb", "lfo_rate_emb", "lfo_depth_mul_emb", "lfo_depth_add_emb",
                 "gru", "harmonic_head", "noise_head", "f0_head", "fast_head"):
        for suffix in ("weight", "bias", "weight_ih_l0", "weight_hh_l0",
                       "bias_ih_l0", "bias_hh_l0"):
            key = f"{name}.{suffix}"
            if key in ref.state_dict() and key in sd:
                sd[key] = ref.state_dict()[key]
    stream.load_state_dict(sd)
    stream = torch.jit.script(stream)

    frames = 50
    sensor = np.full(frames, 0.5, dtype=np.float32)
    t = sensor * 30.0
    touch = np.stack([np.log1p(t), np.exp(-t / 0.5), np.clip(t, 0, 40)], axis=-1).astype(np.float32)
    with torch.no_grad():
        torch.manual_seed(12)
        y_ref = ref(torch.from_numpy(sensor).view(1, -1, 1),
                    torch.from_numpy(touch).view(1, -1, 3), torch.tensor([2]),
                    note=torch.zeros(1, frames, 1)).reshape(-1)
        torch.manual_seed(12)
        stream.reset_state()
        y_stream = torch.cat([
            torch.atanh(stream.step_block(float(v), 2, 0.0, False).clamp(-0.999999, 0.999999))
            for v in sensor
        ])
    assert (y_ref - y_stream).abs().max().item() <= 1e-4
