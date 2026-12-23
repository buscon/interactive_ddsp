"""Tests of the nn.ar export. Everything runs on files that were saved and loaded
again. They need the environment of requirements-multivoice-export.txt.

The weights are random. To test a trained model too, set NNAR_CHECKPOINT and
NNAR_CONFIG (or run scripts/check_nnar_parity.py on it, which checks more).
"""
import os
import sys
from pathlib import Path

import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

if tuple(int(v) for v in torch.__version__.split(".")[:2]) > (2, 3):
    pytest.skip("the export needs PyTorch 2.3 (requirements-multivoice-export.txt)",
                allow_module_level=True)

import check_nnar_parity as parity  # noqa: E402
import export_nnar  # noqa: E402
import multivoice_make_example  # noqa: E402
from polyddsp import train_multivoice  # noqa: E402
from polyddsp.export.nnar import (  # noqa: E402
    PreallocatedNoise, export, export_checkpoint, load_model, nonoise_path)
from polyddsp.model.multivoice import (  # noqa: E402
    CONTROL_DELAY, FRAME_HOP, CausalFilteredNoise)

SOUNDS = ("forestPad", "harmonicSwarm", "mossAndMist", "whisperingCanopy")
SMALL = {"gru_hidden": 16, "mlp_hidden": 16, "mlp_layers": 1}


def config_path(sound):
    return ROOT / "configs" / "multivoice" / f"{sound}.yaml"


def small_config(folder, sound, **model):
    cfg = yaml.safe_load(config_path(sound).read_text())
    cfg["model"].update(SMALL, **model)
    path = Path(folder) / f"{sound}.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def random_checkpoint(folder, config):
    """Random weights, with the noise raised to a level that is easy to measure."""
    torch.manual_seed(0)
    model = load_model(None, yaml.safe_load(Path(config).read_text())["model"])
    with torch.no_grad():
        model.decoder.head.bias[1 + model.n_harmonics:] += 4.0
    path = Path(folder) / "model.pt"
    train_multivoice.save_checkpoint(model, path)
    return path


@pytest.fixture(scope="module", params=SOUNDS)
def exported(request, tmp_path_factory):
    folder = tmp_path_factory.mktemp(request.param)
    config = small_config(folder, request.param)
    checkpoint = random_checkpoint(folder, config)
    ts = folder / "model.ts"
    export_nnar.main(["--checkpoint", str(checkpoint), "--config", str(config),
                      "--out", str(ts)])
    return checkpoint, config, ts


@pytest.fixture(scope="module")
def forest(tmp_path_factory):
    """The forestPad export: (file with noise, file without)."""
    folder = tmp_path_factory.mktemp("forest")
    config = small_config(folder, "forestPad")
    ts = folder / "model.ts"
    export_checkpoint(random_checkpoint(folder, config),
                      yaml.safe_load(config.read_text())["model"], ts)
    return ts, nonoise_path(ts)


def load(path):
    return torch.jit.load(str(path)).eval()


def test_parity_with_python(exported):
    checkpoint, config, ts = exported
    report = parity.check(checkpoint, config, ts, seconds=6.0,
                          blocks=(37, 64, 192, 1024, "mixed"), noise_runs=4)
    assert report["passed"], report["failures"]


def test_interface(exported):
    _, config, ts = exported
    m = load(ts)
    assert m.sr == 48000
    assert m.get_methods() == ["forward"]
    assert m.get_attributes() == ["reset"]
    assert m.forward_params.tolist() == [3, 1, 1, 1]
    assert m.get_reset() == 0.0
    assert m.latency_samples == FRAME_HOP == 192
    assert m.sound == config.stem
    assert m(torch.zeros(1, 3, 7)).shape == (1, 1, 7)


class TestNoiseSetting:
    """harmonicSwarm is trained without noise. Its checkpoint also loads into a
    model with noise, so only the config can tell."""

    def test_checkpoint_does_not_reveal_the_setting(self, tmp_path):
        config = small_config(tmp_path, "harmonicSwarm")
        checkpoint = random_checkpoint(tmp_path, config)
        cfg = yaml.safe_load(config.read_text())["model"]
        assert load_model(checkpoint, cfg).use_noise is False
        assert load_model(checkpoint, cfg, use_noise=True).use_noise is True

    @pytest.mark.parametrize("sound", SOUNDS)
    def test_published_configs(self, sound, tmp_path):
        cfg = yaml.safe_load(config_path(sound).read_text())["model"]
        cfg.update(SMALL)
        written = export_checkpoint(None, cfg, tmp_path / "m.ts")
        has_noise = sound != "harmonicSwarm"
        assert load(written[0]).use_noise is has_noise
        assert load(written[0]).model.use_noise is has_noise
        assert len(written) == (2 if has_noise else 1)

    @pytest.mark.parametrize("use_noise", (True, False))
    def test_file_follows_the_config(self, tmp_path, use_noise):
        config = small_config(tmp_path, "harmonicSwarm", use_noise=use_noise)
        checkpoint, ts = random_checkpoint(tmp_path, config), tmp_path / "m.ts"
        export_nnar.main(["--checkpoint", str(checkpoint), "--config", str(config),
                          "--out", str(ts)])
        x = parity.make_controls(1.0)
        runs = []
        for seed in (1, 2):
            torch.manual_seed(seed)
            runs.append(parity.run_ts(load(ts), x, 512))
        assert torch.equal(*runs) is not use_noise

    def test_parity_check_catches_the_wrong_setting(self, tmp_path):
        right = small_config(tmp_path, "harmonicSwarm")
        checkpoint = random_checkpoint(tmp_path, right)
        cfg = yaml.safe_load(right.read_text())["model"]
        ts = tmp_path / "wrong.ts"
        export(load_model(checkpoint, cfg, use_noise=True), ts)
        report = parity.check(checkpoint, right, ts, seconds=1.0, blocks=(512,))
        assert not report["passed"]
        assert report["noise_off_max_abs_error"] > parity.TOL


def test_parity_check_catches_other_weights(tmp_path):
    config = small_config(tmp_path, "harmonicSwarm")
    checkpoint = random_checkpoint(tmp_path, config)
    state = torch.load(checkpoint, weights_only=True)
    state["decoder.head.bias"][0] += 0.05
    torch.save(state, tmp_path / "other.pt")
    ts = tmp_path / "m.ts"
    export_checkpoint(tmp_path / "other.pt", yaml.safe_load(config.read_text())["model"], ts)
    assert not parity.check(checkpoint, config, ts, seconds=1.0, blocks=(512,))["passed"]


def test_never_overwrites(tmp_path):
    cfg = yaml.safe_load(small_config(tmp_path, "forestPad").read_text())["model"]
    nonoise_path(tmp_path / "m.ts").write_text("keep")
    with pytest.raises(FileExistsError):
        export_checkpoint(None, cfg, tmp_path / "m.ts")
    assert not (tmp_path / "m.ts").exists()
    assert nonoise_path(tmp_path / "m.ts").read_text() == "keep"


def test_wrong_sound_is_refused(tmp_path):
    checkpoint = random_checkpoint(tmp_path, small_config(tmp_path, "harmonicSwarm"))
    other = yaml.safe_load(small_config(tmp_path, "forestPad").read_text())["model"]
    with pytest.raises(RuntimeError):
        export_checkpoint(checkpoint, other, tmp_path / "m.ts")


@pytest.mark.parametrize("block", (1, 37, 64, 500, 2048))
def test_sample_count_starts_at_the_first_sample(forest, block):
    """After ``fed`` samples exactly ``fed % 192`` are waiting, also after a
    reset, so a sample keeps its index modulo 64 through the wrapper."""
    m = load(forest[1])
    x = parity.make_controls(0.25).unsqueeze(0)
    for _ in range(2):
        fed = 0
        for i in range(0, 6000, block):
            fed += m(x[:, :, i:i + block]).shape[2]
            assert torch.equal(m.in_fifo, x[0, :, fed - fed % FRAME_HOP:fed])
            assert m.out_fifo.shape[0] == FRAME_HOP - fed % FRAME_HOP
        m.set_reset(1.0)


@pytest.mark.parametrize("block", (64, 192, 512, 2048))
@pytest.mark.parametrize("side", ("first", "last"))
def test_one_sample_touches_on_block_boundaries_count_once(forest, block, side):
    # more than a frame apart, so that no touch leaves the 5 slots between reads
    step = block * max(1, -(-4096 // block))
    positions = [k * step - (side == "last") for k in range(1, 13)]
    n = positions[-1] + 8192
    x = torch.stack([torch.full((n,), 210.0), torch.full((n,), 0.5), torch.zeros(n)])
    x[2, positions] = 1.0
    m = load(forest[1])
    seen, fed = set(), 0
    for part in torch.split(x, block, dim=1):
        m(part.unsqueeze(0))
        fed += part.shape[1]
        done = fed // FRAME_HOP * FRAME_HOP
        slots = [done + int(e) for e in m.s_edge_pos[0] if int(e) > -(1 << 39)]
        assert len(slots) == len(set(slots)), "one touch occupies two slots"
        seen.update(slots)
    assert sorted(seen) == [p + CONTROL_DELAY for p in positions]


@pytest.mark.parametrize("variant", (0, 1), ids=("noise", "nonoise"))
def test_reset_equals_a_fresh_instance(forest, variant):
    used, fresh = load(forest[variant]), load(forest[variant])
    for part in torch.split(parity.make_controls(1.3, seed=7)[:, :60001], 500, dim=1):
        used(part.unsqueeze(0))                       # leaves an incomplete frame
    before = used.s_gru.clone()
    used.set_reset(0.0)                               # does nothing
    assert torch.equal(used.s_gru, before) and before.any()
    used.set_reset(1.0)
    for (name, a), (_, b) in zip(used.named_buffers(), fresh.named_buffers()):
        assert torch.equal(a, b), name
    out = []
    for m in (used, fresh):
        torch.manual_seed(11)
        out.append(torch.cat([m(p.unsqueeze(0))[0, 0] for p in torch.split(
            parity.make_controls(1.0, seed=3), 512, dim=1)]))
    assert torch.equal(*out) and out[0].any()


def test_reset_returns_canopy_to_phase_zero(tmp_path):
    config = small_config(tmp_path, "whisperingCanopy")
    export_checkpoint(random_checkpoint(tmp_path, config),
                      yaml.safe_load(config.read_text())["model"], tmp_path / "m.ts")
    m, x = load(nonoise_path(tmp_path / "m.ts")), parity.make_controls(1.0, seed=3)
    assert m.s_aux.shape == (1, 20)
    assert not m.s_aux.any() and not m.s_phase.any()
    first = parity.run_ts(m, x, 500)
    assert m.s_aux.any() and m.s_phase.any()
    m.set_reset(1.0)
    assert not m.s_aux.any() and not m.s_phase.any()
    assert torch.equal(parity.run_ts(m, x, 500), first) and first.any()


def test_bad_input_values_do_not_stay_in_the_state(forest):
    m = load(forest[1])
    bad = parity.make_controls(0.5)[:, :512].clone()
    bad[:, 10], bad[:, 11] = float("nan"), float("inf")
    assert torch.isfinite(m(bad.unsqueeze(0))).all()
    assert torch.isfinite(m(parity.make_controls(0.5).unsqueeze(0))).all()


def test_preallocated_noise_equals_the_models_noise():
    mags, tail = torch.randn(14, 5, 129), torch.randn(14, 320) * 0.01
    torch.manual_seed(5)
    a = CausalFilteredNoise(frame_hop=FRAME_HOP, n_bands=129)(mags, tail)
    torch.manual_seed(5)
    b = PreallocatedNoise(FRAME_HOP, 129)(mags, tail)
    for old, new in zip(a, b):
        assert torch.allclose(old, new, atol=1e-7, rtol=0)


def test_example_train_export_parity(tmp_path):
    """The whole path for someone without any recordings."""
    data, run = tmp_path / "data", tmp_path / "run"
    multivoice_make_example.main([str(data), "--seconds", "6"])
    config = small_config(tmp_path, "forestPad")
    train_multivoice.main(["--config", str(config), "--data-root", str(data),
                           "--out-dir", str(run), "--device", "cpu", "--steps", "2",
                           "--batch-size", "1", "--val-every", "2"])
    args = ["--checkpoint", str(run / "best.pt"), "--config", str(config)]
    export_nnar.main(args + ["--out", str(tmp_path / "model.ts")])
    assert parity.main(args + ["--ts", str(tmp_path / "model.ts"), "--data-root",
                               str(data), "--seconds", "6",
                               "--report", str(tmp_path / "report.json")]) == 0


@pytest.mark.skipif(not (os.environ.get("NNAR_CHECKPOINT") and os.environ.get("NNAR_CONFIG")),
                    reason="no trained model given (NNAR_CHECKPOINT, NNAR_CONFIG)")
def test_trained_model():
    assert parity.main(["--checkpoint", os.environ["NNAR_CHECKPOINT"],
                        "--config", os.environ["NNAR_CONFIG"]]) == 0
