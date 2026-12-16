"""Exploratory moss ablations: synthetic controls and synthetic weights only."""
import itertools
import subprocess
import sys
import tarfile

import pytest
import torch

from polyddsp.model.multivoice import SentireMultiVoiceDDSP


FLAGS = ("pitch_drift", "noise_flutter", "slow_breathing")
CONFIGS = list(itertools.product((False, True), repeat=3))


def model(config=(False, False, False), **kw):
    torch.manual_seed(42)
    return SentireMultiVoiceDDSP(
        envelope_name="mossAndMist", gru_hidden=8, mlp_hidden=8,
        mlp_layers=1, **dict(zip(FLAGS, config)), **kw).eval()


def controls(n=192 * 12):
    root = torch.full((1, n), 220.0)
    sensor = torch.full((1, n), 0.8)
    gate = torch.zeros(1, n)
    gate[:, 192:192 * 8] = 1
    return root, sensor, gate


@pytest.mark.parametrize("config", CONFIGS)
def test_state_dict_crossload_and_streaming(config):
    m = model(config, use_noise=False)
    base = model(use_noise=False)
    m.load_state_dict(base.state_dict(), strict=True)
    base.load_state_dict(m.state_dict(), strict=True)
    x = controls()
    with torch.no_grad():
        expected = m(*x)
        state = m.initial_stream_state(1, torch.device("cpu"))
        chunks = []
        for start, end in ((0, 384), (384, 1344), (1344, 2304)):
            *out, state = m.stream(*(v[:, start:end] for v in x), state)
            chunks.append(out)
        for i in range(3):
            torch.testing.assert_close(torch.cat([v[i] for v in chunks], 1),
                                       expected[i], rtol=2e-4, atol=2e-5)


@pytest.mark.parametrize("config", CONFIGS)
def test_factorial_touch_and_flutter_oracle_isolation(config):
    m = model(config)
    baseline = model((config[0], False, config[2]))
    x = controls()
    with torch.no_grad():
        torch.manual_seed(99)
        out = m(*x)
        torch.manual_seed(99)
        ref = baseline(*x)
        torch.testing.assert_close(out[2], ref[2], rtol=0, atol=0)
        if config[1]:
            assert not torch.equal(out[1], ref[1])
        a = m(*x, oracle=True)
        b = baseline(*x, oracle=True)
        for u, v in zip(a, b):
            torch.testing.assert_close(u, v, rtol=0, atol=0)
        touch = model(use_noise=False)(*x, oracle=True)[2]
        torch.testing.assert_close(a[2], touch, rtol=0, atol=0)


@pytest.mark.parametrize("config", CONFIGS)
def test_each_factor_isolated(config):
    x = controls()
    with torch.no_grad():
        m = model(config)
        torch.manual_seed(99)
        actual = m(*x)
        for i in range(3):
            other = list(config)
            other[i] = not other[i]
            torch.manual_seed(99)
            changed = model(tuple(other))
            # Model construction seeds weights; reseed noise separately.
            torch.manual_seed(99)
            reference = changed(*x)
            torch.testing.assert_close(actual[2], reference[2], rtol=0, atol=0)
            assert not torch.equal(actual[1], reference[1])
        a = model(config, use_noise=False)(*x)
        other = (config[0], not config[1], config[2])
        b = model(other, use_noise=False)(*x)
        for u, v in zip(a, b):
            torch.testing.assert_close(u, v, rtol=0, atol=0)


def test_guards():
    for name in ("forestPad", "whisperingCanopy", "harmonicSwarm"):
        for flag in FLAGS:
            with pytest.raises(ValueError):
                SentireMultiVoiceDDSP(envelope_name=name, **{flag: True})
    with pytest.raises(ValueError):
        model((True, False, False))(*controls(), movement=torch.ones(1, 4, 2304))


def test_controls_bounds():
    m = model((True, True, True))
    p = torch.linspace(0, 1, 101).unsqueeze(0)
    timer = torch.linspace(0, 40, 101).unsqueeze(0)
    _, _, depth, rate = m.sound(p, timer, p, p, p)
    assert torch.isfinite(depth).all() and torch.isfinite(rate).all()
    assert depth[..., :5].max() <= 0.15
    assert depth[..., 5:8].max() <= 0.18
    assert depth[..., 8].max() <= 0.175
    assert torch.equal(rate[0, 0], m.sound.ablation_rates)
    assert (1 - depth[..., 5:8].sum(-1)).clamp(0.35, 1.65).min() >= 0.35
    assert (1 - depth[..., 8]).clamp(min=0.25).min() >= 0.25


@pytest.mark.parametrize("config", [CONFIGS[0], CONFIGS[-1]])
def test_script_save_reload(config, tmp_path):
    m = model(config, use_noise=False)
    scripted = torch.jit.script(m)
    path = str(tmp_path / "model.pt")
    scripted.save(path)
    loaded = torch.jit.load(path)
    for a, b in zip(m(*controls()), loaded(*controls())):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_baseline_actual_implementation(tmp_path):
    """Run the actual base revision in a separate interpreter, not a mock."""
    archive = tmp_path / "base.tar"
    with archive.open("wb") as f:
        subprocess.run(["git", "archive", "6c772803"], check=True, stdout=f)
    base = tmp_path / "base"
    base.mkdir()
    with tarfile.open(archive) as f:
        f.extractall(base, filter="data")
    script = """
import torch, sys
from polyddsp.model.multivoice import SentireMultiVoiceDDSP
out = {}
for name in ('forestPad', 'whisperingCanopy', 'mossAndMist', 'harmonicSwarm'):
 for use_noise in (False, True):
  torch.manual_seed(42)
  m = SentireMultiVoiceDDSP(envelope_name=name, gru_hidden=8, mlp_hidden=8, mlp_layers=1, use_noise=use_noise).eval()
  n=2304
  root=torch.full((1,n),220.); sensor=torch.full((1,n),.8); gate=torch.zeros(1,n); gate[:,192:1536]=1
  for oracle in (False, True):
   torch.manual_seed(99)
   with torch.no_grad(): out[(name,use_noise,oracle)] = m(root,sensor,gate,oracle=oracle)
torch.save(out,sys.argv[1])
"""
    out = tmp_path / "baseline.pt"
    subprocess.run([sys.executable, "-c", script, str(out)], cwd=base, check=True)
    expected = torch.load(out, weights_only=True)
    for name in ("forestPad", "whisperingCanopy", "mossAndMist", "harmonicSwarm"):
        for use_noise in (False, True):
            torch.manual_seed(42)
            m = SentireMultiVoiceDDSP(envelope_name=name, gru_hidden=8, mlp_hidden=8,
                                     mlp_layers=1, use_noise=use_noise).eval()
            for oracle in (False, True):
                torch.manual_seed(99)
                with torch.no_grad():
                    actual = m(*controls(), oracle=oracle)
                for a, b in zip(actual, expected[(name, use_noise, oracle)]):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)
