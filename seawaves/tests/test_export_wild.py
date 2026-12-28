import os
import fcntl
import hashlib
import io
import json
import subprocess
import threading
from pathlib import Path

import pytest
import torch

from seawaves.tests.test_mapper_wild import fixture_bank
from seawaves.export.nnar_wild import SeaWavesWild


class SerializedFault(SeaWavesWild):
    """Synthetic scripted faults; only used with temporary fixture exports."""

    def __init__(self, bank, template, gain, design, fault):
        super().__init__(bank, template, gain, design)
        self.fault = fault

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fresh_seed_only = (int(self.playing) == 0 and int(self.dry_left) == 3 and int(self.resets) == 0
                           and bool(torch.any(x[:, 0] >= .5))
                           and not bool(torch.any(x[:, 1:])))
        warmed_seed_only = (int(self.playing) == 0 and int(self.dry_left) == 0 and int(self.resets) == 0
                            and bool(torch.any(x[:, 0] >= .5))
                            and not bool(torch.any(x[:, 1:])))
        fresh_no_seed_long = (int(self.playing) == 0 and int(self.dry_left) == 3 and int(self.resets) == 0
                              and x.shape[2] >= 576 and not bool(torch.any(x)))
        y = self.forward_stems(x).sum(dim=1, keepdim=True).clamp(-1., 1.)
        if self.fault == "touch_shape" and bool(torch.any(x[:, 2] > .5)):
            return y[..., :193]
        if self.fault == "reset_shape" and int(self.resets) > 0:
            return y[..., :192]
        if self.fault == "fresh_seed" and fresh_seed_only:
            return torch.ones_like(y) * .1
        if self.fault == "warmed_seed" and warmed_seed_only:
            return torch.ones_like(y) * .1
        if self.fault == "fresh_no_seed" and fresh_no_seed_long:
            return torch.ones_like(y) * .1
        return y


def fixture_export(tmp_path, monkeypatch):
    from seawaves.common.config import load_design
    from seawaves.export import build_wild

    parent = tmp_path / "candidates"
    parent.mkdir()
    repo = tmp_path / "repo"
    (repo / "seawaves").mkdir(parents=True)
    (repo / "seawaves/design.json").write_text(json.dumps(load_design()))
    (repo / "seawaves/ATTRIBUTION.md").write_text("fixture attribution\n")
    torch.save(fixture_bank(), tmp_path / "bank.pt")
    (tmp_path / "stats.json").write_text(json.dumps({"template": [1.] * 96}))
    inputs = {path: hashlib.sha256(path.read_bytes()).hexdigest()
              for path in (tmp_path / "bank.pt", tmp_path / "stats.json",
                           repo / "seawaves/design.json")}
    monkeypatch.setattr(build_wild, "ROOT", tmp_path)
    monkeypatch.setattr(build_wild, "REPO", repo)
    monkeypatch.setattr(build_wild, "PARENT", parent)
    monkeypatch.setattr(build_wild, "INPUTS", inputs)
    monkeypatch.setattr(build_wild, "PROTECTED", [parent / "v2"])
    monkeypatch.setattr(build_wild, "source_state", lambda folder: {"commit": "fixture"})
    return build_wild, parent


def test_exclusive_destination_and_protected_paths(tmp_path, monkeypatch):
    from seawaves.export import build_wild

    parent = tmp_path / "candidates"
    parent.mkdir()
    protected = parent / "v2"
    protected.mkdir()
    monkeypatch.setattr(build_wild, "PARENT", parent)
    monkeypatch.setattr(build_wild, "PROTECTED", [protected])
    alias = tmp_path / "alias"
    alias.symlink_to(protected, target_is_directory=True)
    for path in (protected, protected / "nested", alias / "new", parent / ".." / "outside"):
        with pytest.raises((ValueError, FileExistsError)):
            build_wild._check_path(path)
    assert not (protected / "nested").exists()
    fd = build_wild._open_dir(parent)
    try:
        child = build_wild._reserve(parent / "new", fd)
        os.close(child)
        with pytest.raises(FileExistsError):
            build_wild._reserve(parent / "new", fd)
    finally:
        os.close(fd)


def test_symlink_parent_is_rejected(tmp_path, monkeypatch):
    from seawaves.export import build_wild

    parent = tmp_path / "real"
    parent.mkdir()
    monkeypatch.setattr(build_wild, "PARENT", parent)
    monkeypatch.setattr(build_wild, "PROTECTED", [])
    alias = tmp_path / "alias"
    alias.symlink_to(parent, target_is_directory=True)
    with pytest.raises(ValueError):
        build_wild._check_path(alias / "new")
    assert not (parent / "new").exists()


def test_synthetic_export_and_input_drift(tmp_path, monkeypatch):
    build_wild, parent = fixture_export(tmp_path, monkeypatch)
    build_wild.export(parent / "new", trusted_writer=True)
    model = torch.jit.load(str(parent / "new" / "seaWaves_wild.ts"))
    assert model.latency_samples == 192
    with pytest.raises(FileExistsError):
        build_wild.export(parent / "new", trusted_writer=True)
    (tmp_path / "stats.json").write_text("{}")
    with pytest.raises(RuntimeError, match="hash mismatch"):
        build_wild.export(parent / "drift", trusted_writer=True)
    assert not (parent / "drift").exists()


@pytest.mark.parametrize("fault", ["touch_shape", "reset_shape", "fresh_seed",
                                   "warmed_seed", "fresh_no_seed"])
def test_serialized_shape_and_fresh_seed_faults_rejected_before_reservation(tmp_path, monkeypatch, fault):
    from seawaves.common.config import load_design

    build_wild, parent = fixture_export(tmp_path, monkeypatch)
    sample = torch.jit.script(SerializedFault(fixture_bank(), [1.] * 96,
                                              1.7575876641916413, load_design(), fault))
    blob = io.BytesIO()
    torch.jit.save(sample, blob)
    model = torch.jit.load(io.BytesIO(blob.getvalue()))
    x = torch.zeros(1, 3, 576 if fault != "touch_shape" else 1536)
    if fault != "fresh_no_seed":
        x[:, 0] = 1.
    if fault == "touch_shape":
        x[:, 2] = 1.
    if fault == "reset_shape":
        model.set_reset(1.)
    with torch.inference_mode():
        if fault == "warmed_seed":
            for _ in range(3):
                model(torch.zeros(1, 3, 192))
        y = model(x)
    if fault == "touch_shape":
        assert y.shape == (1, 1, 193) and int(torch.nonzero(y[0, 0])[0]) == 192
    elif fault == "reset_shape":
        assert y.shape == (1, 1, 192)
    else:
        assert y.shape == (1, 1, 576) and torch.count_nonzero(y) == 576

    monkeypatch.setattr(build_wild, "SeaWavesWild",
                        lambda bank, template, gain, design:
                        SerializedFault(bank, template, gain, design, fault))
    destination = parent / "invalid_serialized"
    with pytest.raises(RuntimeError, match="model validation failed"):
        build_wild.export(destination, trusted_writer=True)
    assert not destination.exists()


@pytest.mark.parametrize("mutation", ["reset", "latency", "playing"])
def test_corrupt_serialized_state_rejected_before_reservation(tmp_path, monkeypatch, mutation):
    build_wild, parent = fixture_export(tmp_path, monkeypatch)
    original_save = torch.jit.save

    def save_corrupt(model, destination, *args, **kwargs):
        if mutation == "reset":
            model.set_reset(1.)
        elif mutation == "latency":
            model.out_fifo = torch.zeros(2, 193)
        else:
            model.playing = torch.ones_like(model.playing)
            model.envelope_state = torch.tensor([[1., 1., 0., 0.]], dtype=torch.float64)
        return original_save(model, destination, *args, **kwargs)

    monkeypatch.setattr(torch.jit, "save", save_corrupt)
    destination = parent / "invalid"
    with pytest.raises(RuntimeError, match="validation"):
        build_wild.export(destination, trusted_writer=True)
    assert not destination.exists()


@pytest.mark.parametrize("fault", ["seed_only", "delayed", "reset_tail"])
def test_behavioral_validation_rejects_faults_with_pristine_state(tmp_path, monkeypatch, fault):
    build_wild, parent = fixture_export(tmp_path, monkeypatch)
    original_load = torch.jit.load

    class FaultyOutput:
        def __init__(self, model):
            self.model = model
            self.reset = False

        def __getattr__(self, name):
            return getattr(self.model, name)

        def eval(self):
            self.model.eval()
            return self

        def set_reset(self, value):
            self.reset = True
            return self.model.set_reset(value)

        def __call__(self, x):
            y = self.model(x)
            if fault == "seed_only" and float(x[0, 0, 0]) == 1 and not torch.any(x[:, 1:]):
                y[..., -1] = .25
            elif fault == "delayed" and torch.any(x[:, 2]):
                y = torch.cat([torch.zeros_like(y[..., :1]), y[..., :-1]], dim=-1)
            elif fault == "reset_tail" and self.reset:
                y[..., -1] = .25
            return y

    monkeypatch.setattr(torch.jit, "load", lambda *args, **kwargs: FaultyOutput(original_load(*args, **kwargs)))
    destination = parent / "invalid_behavior"
    with pytest.raises(RuntimeError, match="model validation failed"):
        build_wild.export(destination, trusted_writer=True)
    assert not destination.exists()


def test_invalid_bank_is_rejected():
    from seawaves.export.build_wild import validate_bank

    bank = fixture_bank()
    bank["wave_len"][0] = 99999
    with pytest.raises(ValueError):
        validate_bank(bank, torch.ones(96))
    bank = fixture_bank()
    bank["waves"][0, 0, 0] = float("nan")
    with pytest.raises(ValueError):
        validate_bank(bank, torch.ones(96))


def test_reservation_rejects_symlink_and_existing_file(tmp_path, monkeypatch):
    from seawaves.export import build_wild

    parent = tmp_path / "candidates"
    parent.mkdir()
    monkeypatch.setattr(build_wild, "PARENT", parent)
    monkeypatch.setattr(build_wild, "PROTECTED", [])
    (parent / "file").write_text("unchanged")
    (parent / "link").symlink_to(parent / "missing")
    fd = build_wild._open_dir(parent)
    try:
        for path in (parent / "file", parent / "link"):
            with pytest.raises(FileExistsError):
                build_wild._reserve(path, fd)
    finally:
        os.close(fd)
    assert (parent / "file").read_text() == "unchanged"
    assert (parent / "link").is_symlink()


def test_failure_preserves_incomplete_output(tmp_path, monkeypatch):
    build_wild, parent = fixture_export(tmp_path, monkeypatch)
    verify = build_wild._verified_inputs
    calls = []

    def fail_after_write():
        calls.append(1)
        if len(calls) == 3:
            raise RuntimeError("simulated drift")
        return verify()

    monkeypatch.setattr(build_wild, "_verified_inputs", fail_after_write)
    with pytest.raises(RuntimeError, match="simulated drift"):
        build_wild.export(parent / "failed", trusted_writer=True)
    assert (parent / "failed" / "seaWaves_wild.ts").exists()
    assert not (parent / "failed" / "manifest.json").exists()


@pytest.mark.parametrize("path", [
    "/home/marcello/data/seawaves_ddsp/candidates/v2-20261224/new",
    "/home/marcello/sentire-seawaves-v2/new",
    "/home/marcello/data/seawaves_ddsp/models/new",
    "/home/marcello/data/seawaves_ddsp/candidates/../models/new",
])
def test_real_protected_names_rejected_before_io(path, monkeypatch):
    from seawaves.export import build_wild

    def forbidden():
        raise AssertionError("must not read inputs for rejected destination")

    monkeypatch.setattr(build_wild, "_verified_inputs", forbidden)
    with pytest.raises(ValueError):
        build_wild.export(Path(path), trusted_writer=True)


@pytest.mark.xfail(strict=True, reason="uncooperative same-UID writer violates trusted-writer precondition")
def test_swapped_directory_after_mkdir_is_not_accepted(tmp_path, monkeypatch):
    from seawaves.export import build_wild

    parent = tmp_path / "candidates"
    parent.mkdir()
    foreign = parent / "foreign"
    foreign.mkdir(mode=0o700)
    (foreign / "sentinel").write_text("unchanged")
    monkeypatch.setattr(build_wild, "PARENT", parent)
    monkeypatch.setattr(build_wild, "PROTECTED", [])
    original_mkdir = os.mkdir

    def swapped(path, mode=0o777, *, dir_fd=None):
        original_mkdir(path, mode, dir_fd=dir_fd)
        if path == "new" and dir_fd is not None:
            os.rename("new", "displaced", src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
            os.rename("foreign", "new", src_dir_fd=dir_fd, dst_dir_fd=dir_fd)

    fd = build_wild._open_dir(parent)
    monkeypatch.setattr(os, "mkdir", swapped)
    try:
        with pytest.raises((ValueError, RuntimeError, FileExistsError)):
            child = build_wild._reserve(parent / "new", fd)
            os.close(child)
    finally:
        os.close(fd)
    assert (parent / "new" / "sentinel").read_text() == "unchanged"


def test_export_requires_explicit_trusted_writer_opt_in(tmp_path):
    from seawaves.export import build_wild

    with pytest.raises(ValueError, match="trusted.writer"):
        build_wild.export(tmp_path / "out")
    with pytest.raises(ValueError, match="trusted.writer"):
        build_wild.export(tmp_path / "out", trusted_writer="false")


def test_verified_bytes_are_the_bytes_parsed(tmp_path, monkeypatch):
    from seawaves.export import build_wild

    path = tmp_path / "input"
    path.write_bytes(b"verified")
    monkeypatch.setattr(build_wild, "INPUTS", {path: hashlib.sha256(b"verified").hexdigest()})
    result = build_wild._verified_inputs()
    assert result[path] == b"verified"


def test_acl_effective_mask_and_untrusted_grants():
    from seawaves.export.build_wild import _check_acl_text

    basic = "user::rwx\ngroup::r-x\nother::r-x\n"
    _check_acl_text(basic, os.geteuid(), os.getegid())
    # A writable named user masked to r-x is not an effective writer.
    _check_acl_text(basic + "user:99999:rwx\nmask::r-x\n", os.geteuid(), os.getegid())
    with pytest.raises(PermissionError):
        _check_acl_text(basic + "user:99999:rwx\nmask::rwx\n", os.geteuid(), os.getegid())
    with pytest.raises(PermissionError):
        _check_acl_text(basic + "default:user::rwx\ndefault:group::rwx\n"
                        "default:other::rwx\ndefault:mask::rwx\n",
                        os.geteuid(), os.getegid())
    with pytest.raises(PermissionError):
        _check_acl_text(basic + "default:user::rwx\ndefault:group::rwx\n"
                        "default:other::r-x\ndefault:mask::rwx\n",
                        os.geteuid(), os.getegid(), 99999)


def test_untrusted_ancestor_acl_stops_before_creation(tmp_path, monkeypatch):
    build_wild, parent = fixture_export(tmp_path, monkeypatch)
    real_run = build_wild.subprocess.run

    def fake_run(args, **kwargs):
        result = real_run(args, **kwargs)
        if os.path.realpath(args[-1].replace("/proc/self/fd/", "/proc/%d/fd/" % os.getpid())) == str(tmp_path):
            return subprocess.CompletedProcess(args, 0,
                "user::rwx\ngroup::r-x\nother::rwx\n", "")
        return result

    monkeypatch.setattr(build_wild.subprocess, "run", fake_run)
    with pytest.raises(PermissionError, match="world-writable"):
        build_wild.export(parent / "new", trusted_writer=True)
    assert not (parent / "new").exists()


def test_missing_acl_tool_fails_closed(tmp_path, monkeypatch):
    build_wild, parent = fixture_export(tmp_path, monkeypatch)

    def missing(*args, **kwargs):
        raise FileNotFoundError("getfacl")

    monkeypatch.setattr(build_wild.subprocess, "run", missing)
    with pytest.raises(PermissionError, match="cannot assess"):
        build_wild.export(parent / "new", trusted_writer=True)
    assert not (parent / "new").exists()


def test_cooperating_exporters_serialize(tmp_path, monkeypatch):
    build_wild, parent = fixture_export(tmp_path, monkeypatch)
    barrier = threading.Barrier(2)
    results = []
    locked = []
    verify = build_wild._verified_inputs

    def inspect_lock():
        fd = os.open(parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            with pytest.raises(BlockingIOError):
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            locked.append(True)
        finally:
            os.close(fd)
        return verify()

    monkeypatch.setattr(build_wild, "_verified_inputs", inspect_lock)

    def attempt():
        barrier.wait()
        try:
            build_wild.export(parent / "same", trusted_writer=True)
            results.append("ok")
        except FileExistsError:
            results.append("exists")

    threads = [threading.Thread(target=attempt) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(results) == ["exists", "ok"]
    assert locked


def test_persistent_replacement_detected_without_deleting_it(tmp_path, monkeypatch):
    build_wild, parent = fixture_export(tmp_path, monkeypatch)
    original = build_wild._verified_inputs
    calls = []

    def replace_after_write():
        calls.append(1)
        if len(calls) == 3:
            (parent / "out").rename(parent / "displaced")
            (parent / "out").mkdir()
            (parent / "out" / "sentinel").write_text("keep")
        return original()

    monkeypatch.setattr(build_wild, "_verified_inputs", replace_after_write)
    with pytest.raises(RuntimeError, match="destination changed"):
        build_wild.export(parent / "out", trusted_writer=True)
    assert (parent / "out" / "sentinel").read_text() == "keep"
    assert (parent / "displaced" / "seaWaves_wild.ts").exists()
    assert not (parent / "displaced" / "manifest.json").exists()


def test_changed_bank_after_hash_uses_snapshot_then_aborts(tmp_path, monkeypatch):
    build_wild, parent = fixture_export(tmp_path, monkeypatch)
    original_verify = build_wild._verified_inputs
    original_load = torch.load
    calls = []

    def replace_after_hash():
        result = original_verify()
        calls.append(1)
        if len(calls) == 1:
            (tmp_path / "bank.pt").write_bytes(b"changed")
        return result

    def check_bytes(source, *args, **kwargs):
        assert hasattr(source, "getvalue")
        assert source.getvalue() != b"changed"
        return original_load(source, *args, **kwargs)

    monkeypatch.setattr(build_wild, "_verified_inputs", replace_after_hash)
    monkeypatch.setattr(torch, "load", check_bytes)
    with pytest.raises(RuntimeError, match="hash mismatch"):
        build_wild.export(parent / "out", trusted_writer=True)
    assert not (parent / "out").exists()


def test_persistent_parent_replacement_detected_without_cleanup(tmp_path, monkeypatch):
    build_wild, parent = fixture_export(tmp_path, monkeypatch)
    original = build_wild._verified_inputs
    calls = []

    def replace_parent():
        calls.append(1)
        if len(calls) == 3:
            parent.rename(tmp_path / "moved")
            parent.mkdir()
            (parent / "sentinel").write_text("keep")
        return original()

    monkeypatch.setattr(build_wild, "_verified_inputs", replace_parent)
    with pytest.raises(RuntimeError, match="parent path changed"):
        build_wild.export(parent / "out", trusted_writer=True)
    assert (parent / "sentinel").read_text() == "keep"
    assert (tmp_path / "moved" / "out" / "seaWaves_wild.ts").exists()
