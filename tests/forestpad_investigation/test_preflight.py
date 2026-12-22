"""Synthetic CPU fixtures only."""
import hashlib
import io
import sys
from types import ModuleType

import pytest
import torch
from torch import nn

from scripts.forestpad_investigation import preflight as p


@pytest.fixture
def pair(tmp_path, monkeypatch):
    # Some builds ship extra globals. Empty the registry only for synthetic
    # fixtures and restore it automatically without adding any allowlist entries.
    if torch.serialization.get_safe_globals():
        monkeypatch.setattr(torch._weights_only_unpickler, "_marked_safe_globals_set", set())
    state = dict(nn.Linear(2, 1).state_dict())
    hashes = {}
    for name in p.CHECKPOINTS:
        buf = io.BytesIO()
        torch.save(state, buf)
        (tmp_path / name).write_bytes(buf.getvalue())
        hashes[name] = hashlib.sha256(buf.getvalue()).hexdigest()
    monkeypatch.setattr(p, "CHECKPOINTS", hashes)
    return tmp_path


def test_pair(pair, monkeypatch):
    calls = []
    load = torch.load

    def spy(stream, **kwargs):
        calls.append(kwargs)
        return load(stream, **kwargs)

    monkeypatch.setattr(torch, "load", spy)
    assert p.check_pair(pair, lambda: nn.Linear(2, 1)) == 2
    assert calls == [{"weights_only": True, "map_location": "cpu"}] * 2


def test_different_pair(pair, monkeypatch):
    name = "best.pt"
    torch.save({"weight": torch.zeros(1, 2)}, pair / name)
    monkeypatch.setitem(p.CHECKPOINTS, name, hashlib.sha256((pair / name).read_bytes()).hexdigest())
    with pytest.raises(ValueError, match="keys"):
        p.check_pair(pair, lambda: pytest.fail("model created before pair comparison"))


def test_both_hashes_before_load(pair, monkeypatch):
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("early load"))
    (pair / "ckpt_014000.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        p.check_pair(pair, nn.Identity)


def test_no_retry(pair, monkeypatch):
    def unsupported(*args, **kwargs):
        assert kwargs["weights_only"] is True
        raise TypeError("unsupported")

    monkeypatch.setattr(torch, "load", unsupported)
    with pytest.raises(TypeError, match="unsupported"):
        p.check_pair(pair, nn.Identity)


def test_globals(pair, monkeypatch):
    monkeypatch.setattr(torch.serialization, "get_safe_globals", lambda: [int])
    with pytest.raises(ValueError, match="globals"):
        p.check_pair(pair, nn.Identity)


@pytest.mark.parametrize("bad", [
    {}, [], {1: torch.zeros(1)}, {"x": 1}, {"state_dict": {}},
    {"x": nn.Parameter(torch.ones(1))}, {"x": torch.zeros(1).to_sparse()},
    {"x": torch.empty(1, device="meta")},
])
def test_invalid_mapping(bad):
    with pytest.raises(ValueError):
        p.validate(bad)


@pytest.mark.parametrize("bad", [
    {"y": torch.zeros(1)}, {"x": torch.zeros(())}, {"x": torch.zeros(1).double()},
    {"x": torch.tensor([-0.0])},
])
def test_difference(bad):
    with pytest.raises(ValueError):
        p.compare({"x": torch.zeros(1)}, bad)


def test_nan_payload():
    bits = torch.tensor(0x7fc00001, dtype=torch.int32)
    state = {"x": bits.view(torch.float32)}
    p.compare(state, {"x": state["x"].clone()})
    with pytest.raises(ValueError, match="bytes"):
        p.compare(state, {"x": (bits + 1).view(torch.float32)})


@pytest.mark.parametrize("method", ["load_state_dict", "_load_from_state_dict", "state_dict"])
def test_nested_override(method):
    custom = type("Custom", (nn.Linear,), {method: lambda *a: None})
    with pytest.raises(ValueError, match="override"):
        p.strict_load(nn.Sequential(custom(2, 1)), {})


def test_hook():
    model = nn.Sequential(nn.Linear(2, 1))
    model[0].register_load_state_dict_post_hook(lambda *args: None)
    with pytest.raises(ValueError, match="hook"):
        p.strict_load(model, {})


def test_after_load(monkeypatch):
    original = nn.Module.load_state_dict

    def corrupt(self, state, *, strict):
        assert strict
        result = original(self, state, strict=strict)
        with torch.no_grad():
            self.bias.add_(1)
        return result

    monkeypatch.setattr(nn.Module, "load_state_dict", corrupt)
    with pytest.raises(ValueError, match="bytes"):
        p.strict_load(nn.Linear(2, 1), nn.Linear(2, 1).state_dict())


def test_source_rejected_before_execution(tmp_path):
    (tmp_path / "polyddsp").mkdir()
    (tmp_path / "polyddsp/__init__.py").write_text("raise AssertionError")
    with pytest.raises(ValueError, match="SHA-256"):
        p.historical_factory(tmp_path)


def test_import_collision(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "polyddsp", ModuleType("polyddsp"))
    with pytest.raises(ValueError, match="preloaded"):
        p.historical_factory(tmp_path)


@pytest.mark.parametrize("failure", [None, "config", "defaults"])
def test_pinned_import(tmp_path, monkeypatch, failure):
    config = dict(p.MODEL)
    if failure == "config":
        config["sr"] = 44100
    data = p.yaml.safe_dump({"name": "forestPad", "model": config}).encode()
    monkeypatch.setattr(p, "CONFIG", "config.yaml")
    monkeypatch.setattr(p, "CONFIG_HASH", hashlib.sha256(data).hexdigest())
    (tmp_path / p.CONFIG).write_bytes(data)
    code = f"""
class SentireMultiVoiceDDSP:
    def __init__(self, envelope_name='forestPad', use_noise={failure != 'defaults'}, **cfg):
        self.cfg = cfg
""".encode()
    path = "polyddsp/model/multivoice.py"
    (tmp_path / path).parent.mkdir(parents=True)
    (tmp_path / path).write_bytes(code)
    monkeypatch.setattr(p, "SOURCE", {path: hashlib.sha256(code).hexdigest()})
    monkeypatch.setattr(sys, "modules", sys.modules.copy())
    if failure:
        with pytest.raises(ValueError, match=failure):
            p.historical_factory(tmp_path)
    else:
        assert p.historical_factory(tmp_path)().cfg == p.MODEL
