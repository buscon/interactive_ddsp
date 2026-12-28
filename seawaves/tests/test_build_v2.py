"""The safe builder of the V2 candidate (seawaves/export/build_v2.py).

Synthetic bank only. ``HOME`` and ``SEAWAVES_DATA`` point into ``tmp_path``, so
the protected folders are stand-ins and the real ones are never written.
"""
import hashlib
import json
import os
import subprocess
import threading
from pathlib import Path

import pytest
import torch

from seawaves.common.config import HOP, SR
from seawaves.export import build_v2
from seawaves.export.build import listening_gain_db
from seawaves.export.nnar import SeaWavesNNAR
from seawaves.export.nnar_v2 import SeaWavesNNARV2

NAMES = ("seaWaves_v2.ts", "ATTRIBUTION.md", "manifest.json")


def synthetic_bank() -> dict:
    g = torch.Generator().manual_seed(7)
    return {"background": torch.randn(10000, 4, generator=g) * 2 - 32,
            "waves": torch.full((3, 1500, 4), -30.0),
            "wave_len": torch.tensor([1500, 1200, 900])}


def sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def original_bytes(tmp_path_factory):
    path = tmp_path_factory.mktemp("original") / "seaWaves.ts"
    torch.jit.script(SeaWavesNNAR(synthetic_bank(), [1.0] * 96, 1.5).eval()).save(str(path))
    return path.read_bytes()


class Env:
    def __init__(self, root: Path, original: bytes):
        self.home = root / "home"
        self.data = root / "data"
        self.work = root / "work"
        self.original = self.home / "data/seawaves_ddsp/models/seaWaves.ts"
        for folder in (self.original.parent, self.data / "models", self.work,
                       self.home / "sentire-seawaves", self.home / "sentire-models"):
            folder.mkdir(parents=True)
        self.original.write_bytes(original)
        self.original_sha = sha(self.original)
        torch.save(synthetic_bank(), self.data / "bank.pt")
        (self.data / "stats.json").write_text(json.dumps({"template": [1.0] * 96}))

    def run(self, out, **kw):
        kw.setdefault("original_sha256", self.original_sha)
        build_v2.main(["--output-dir", str(out)], **kw)


@pytest.fixture
def env(tmp_path, monkeypatch, original_bytes):
    e = Env(tmp_path, original_bytes)
    monkeypatch.setenv("HOME", str(e.home))
    monkeypatch.setenv("SEAWAVES_DATA", str(e.data))
    return e


def snapshot(root: Path):
    return sorted((str(p.relative_to(root)), p.is_symlink(),
                   sha(p) if p.is_file() and not p.is_symlink() else "")
                  for p in root.rglob("*"))


# -- the command line and the destination ------------------------------------------
def test_output_dir_is_mandatory(env, capsys):
    before = snapshot(env.home.parent)
    with pytest.raises(SystemExit) as error:
        build_v2.main([])
    assert error.value.code != 0
    assert "--output-dir" in capsys.readouterr().err
    assert snapshot(env.home.parent) == before


def test_default_protected_original():
    assert build_v2.ORIGINAL == "~/data/seawaves_ddsp/models/seaWaves.ts"
    assert build_v2.ORIGINAL_SHA256 == (
        "31cc8782263479990d5ad604e91f58615c235141b94971f4d841f2b5fa09874a")


@pytest.mark.parametrize("contents", (None, "keep"))
def test_existing_destination_is_rejected(env, contents):
    out = env.work / "out"
    out.mkdir()
    if contents:
        (out / "notes.txt").write_text(contents)
    before = snapshot(env.work)
    with pytest.raises((SystemExit, FileExistsError)):
        env.run(out)
    assert snapshot(env.work) == before


def test_existing_file_and_dangling_symlink_are_rejected(env):
    (env.work / "file").write_text("x")
    (env.work / "dangling").symlink_to(env.work / "nowhere")
    before = snapshot(env.work)
    for name in ("file", "dangling"):
        with pytest.raises((SystemExit, FileExistsError)):
            env.run(env.work / name)
    assert snapshot(env.work) == before


def protected_cases(env):
    models = env.data / "models"
    home_models = env.original.parent
    sentire = env.home / "sentire-seawaves"
    shared = env.home / "sentire-models"
    cases = []
    for name, protected in (("env", models), ("home", home_models), ("sentire", sentire),
                            ("shared", shared)):
        alias = env.work / f"alias-{name}"
        alias.symlink_to(protected)
        (protected / "sub").mkdir()
        deep = env.work / f"deep-{name}"
        deep.symlink_to(protected / "sub")
        cases += [protected, protected / "new", protected / "a/b/c", alias, alias / "new",
                  alias / "a/b", env.work / "x/.." / alias.name / "new",
                  deep / "../new", protected.parent / "other/.." / protected.name / "new"]
    return cases


def test_protected_destinations_and_aliases(env):
    cases = protected_cases(env)
    before = snapshot(env.home.parent)
    for out in cases:
        with pytest.raises(SystemExit, match="protected"):
            env.run(out)
        assert snapshot(env.home.parent) == before, out      # no parent was made


def test_protected_folder_that_does_not_exist_yet(env):
    (env.home / "sentire-seawaves").rmdir()
    for out in (env.home / "sentire-seawaves", env.home / "sentire-seawaves/a/b"):
        with pytest.raises(SystemExit, match="protected"):
            env.run(out)
    assert not (env.home / "sentire-seawaves").exists()


def test_protected_when_the_data_root_is_a_symlink(env, monkeypatch):
    link = env.work / "data-link"
    link.symlink_to(env.data)
    monkeypatch.setenv("SEAWAVES_DATA", str(link))
    with pytest.raises(SystemExit, match="protected"):
        env.run(env.data / "models/new")
    assert not (env.data / "models/new").exists()


def test_concurrent_reservation(env, monkeypatch):
    out = env.work / "out"
    barrier = threading.Barrier(2, timeout=60)
    reserve = build_v2.reserve_output_dir

    def together(folder):
        barrier.wait()
        reserve(folder)

    monkeypatch.setattr(build_v2, "reserve_output_dir", together)
    results = []

    def attempt():
        try:
            env.run(out)
            results.append(None)
        except BaseException as error:
            results.append(error)

    threads = [threading.Thread(target=attempt) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results.count(None) == 1
    assert [type(r) for r in results if r is not None] == [FileExistsError]
    assert sorted(p.name for p in out.iterdir()) == sorted(NAMES + ("SHA256SUMS",))


def test_folder_taken_by_another_after_the_check(env, monkeypatch):
    out = env.work / "out"
    reserve = build_v2.reserve_output_dir

    def late(folder):
        folder.mkdir()
        (folder / "seaWaves_v2.ts").write_text("theirs")
        reserve(folder)

    monkeypatch.setattr(build_v2, "reserve_output_dir", late)
    with pytest.raises(FileExistsError):
        env.run(out)
    assert (out / "seaWaves_v2.ts").read_text() == "theirs"


def test_unsupported_torch(env, monkeypatch):
    monkeypatch.setattr(torch, "__version__", "2.4.0")
    with pytest.raises(SystemExit, match="too new"):
        env.run(env.work / "parent/out")
    assert not (env.work / "parent").exists()


# -- the protected original --------------------------------------------------------
@pytest.mark.parametrize("damage", ("changed", "missing"))
def test_original_is_checked_before(env, damage):
    if damage == "changed":
        env.original.write_bytes(b"other")
    else:
        env.original.unlink()
    with pytest.raises(SystemExit, match="original"):
        env.run(env.work / "parent/out")
    assert not (env.work / "parent").exists()


def test_original_is_checked_after(env, monkeypatch):
    validate = build_v2.validate

    def then_damage(*args):
        validate(*args)
        env.original.write_bytes(b"changed during the build")

    monkeypatch.setattr(build_v2, "validate", then_damage)
    with pytest.raises(SystemExit, match="original"):
        env.run(env.work / "out")
    assert not (env.work / "out").exists()


def test_original_is_checked_after_a_failure(env, monkeypatch, capsys):
    def damage_and_fail(*args):
        env.original.write_bytes(b"changed")
        raise RuntimeError("boom")

    monkeypatch.setattr(build_v2, "validate", damage_and_fail)
    with pytest.raises(SystemExit, match="original"):
        env.run(env.work / "out")
    assert not (env.work / "out").exists()


def test_inputs_must_not_change_during_the_build(env, monkeypatch):
    validate = build_v2.validate

    def then_change(*args):
        validate(*args)
        (env.data / "stats.json").write_text(json.dumps({"template": [2.0] * 96}))

    monkeypatch.setattr(build_v2, "validate", then_change)
    with pytest.raises(RuntimeError, match="changed"):
        env.run(env.work / "out")
    assert not (env.work / "out").exists()


# -- failures and cleanup ----------------------------------------------------------
def test_failed_serialization(env, monkeypatch):
    def fail(module, f, *a, **kw):
        f.write(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(torch.jit, "save", fail)
    with pytest.raises(OSError, match="disk full"):
        env.run(env.work / "out")
    assert not (env.work / "out").exists()


def test_failed_attribution_copy(env, monkeypatch):
    monkeypatch.setattr(build_v2, "ATTRIBUTION", env.work / "no-such-file")
    with pytest.raises(FileNotFoundError):
        env.run(env.work / "out")
    assert not (env.work / "out").exists()


def test_unrelated_files_survive_cleanup(env, monkeypatch):
    out = env.work / "out"

    def fail(*args):
        (out / "unrelated.txt").write_text("keep")
        (out / "unrelated_dir").mkdir()
        (out / "unrelated_dir/file").write_text("keep too")
        # somebody replaces one of our files: it is theirs now
        (out / "new").write_text("replacement")
        os.replace(out / "new", out / "seaWaves_v2.ts")
        raise RuntimeError("boom")

    monkeypatch.setattr(build_v2, "validate", fail)
    with pytest.raises(RuntimeError, match="boom"):
        env.run(out)
    assert sorted(p.name for p in out.iterdir()) == [
        "seaWaves_v2.ts", "unrelated.txt", "unrelated_dir"]
    assert (out / "unrelated_dir/file").read_text() == "keep too"
    assert (out / "seaWaves_v2.ts").read_text() == "replacement"


class Envelope(torch.nn.Module):
    """A faulty envelope around the real one."""

    def __init__(self, inner, fault: str):
        super().__init__()
        self.inner = inner
        self.never_closes: bool = fault == "never closes"
        self.late: int = 100 if fault == "late" else 0
        self.nan: bool = fault == "nan"

    @torch.jit.export
    def initial_state(self, batch: int) -> torch.Tensor:
        return self.inner.initial_state(batch)

    def forward(self, sensor: torch.Tensor, gate: torch.Tensor, state: torch.Tensor):
        gain, state = self.inner(sensor, gate, state)
        if self.never_closes:
            gain = torch.ones_like(gain)
        if self.late > 0:
            gain = gain.clone()
            gain[:, :self.late] = 0.0
        if self.nan and bool((gate > 0).any()):
            gain = gain.clone()
            gain[:, 5] = float("nan")    # one sample, inside a frame
        return gain, state


class Hum(SeaWavesNNARV2):
    """Not silent while it waits for a seed."""

    def frames(self, x: torch.Tensor) -> torch.Tensor:
        return torch.full((x.shape[1],), 1e-6, device=x.device)


def reject(env, monkeypatch, change, message):
    build_model = build_v2.build_model

    def wrong(*args):
        return change(build_model(*args))

    monkeypatch.setattr(build_v2, "build_model", wrong)
    with pytest.raises(RuntimeError, match=f"validation of .*failed: {message}"):
        env.run(env.work / "out")
    assert not (env.work / "out").exists()


@pytest.mark.parametrize("name,value,message", (
    ("latency_samples", 0, "ABI"), ("sr", 44100, "ABI"), ("_attributes", ["other"], "ABI"),
    ("reset_value", 1.0, "reset is set"),
    ("playing", torch.tensor(1), "initial playing"),
    ("resets", torch.tensor(1), "initial resets"),
    ("dry_left", torch.tensor(0), "initial dry_left"),
    ("quiet", torch.tensor(0), "initial quiet"),
    ("in_fifo", torch.zeros(3, 1), "input FIFO"),
    ("out_fifo", torch.zeros(HOP + 1), "shape of out_fifo"),
    ("out_fifo", torch.ones(HOP), "out_fifo is not silent"),
    ("tails", "ones", "tails is not silent"),
    ("envelope_state", "ones", "envelope_state is not silent")))
def test_validation_rejects_wrong_state(env, monkeypatch, name, value, message):
    def change(model):
        setattr(model, name, torch.ones_like(getattr(model, name))
                if isinstance(value, str) else value)
        return model

    reject(env, monkeypatch, change, message)


@pytest.mark.parametrize("fault,message", (
    ("never closes", "zero input"), ("late", "latency"), ("nan", "latency")))
def test_validation_rejects_a_wrong_envelope(env, monkeypatch, fault, message):
    def change(model):
        model.envelope = Envelope(model.envelope, fault)
        return model.eval()

    reject(env, monkeypatch, change, message)


def test_validation_rejects_sound_for_zero_input(env, monkeypatch):
    def change(model):
        model.__class__ = Hum
        return model

    reject(env, monkeypatch, change, "zero input")


def test_validation_rejects_a_wrong_gain(env, monkeypatch):
    build_model = build_v2.build_model
    monkeypatch.setattr(build_v2, "build_model", lambda gain_db: build_model(gain_db + 0.01))
    with pytest.raises(RuntimeError, match="failed: gain"):
        env.run(env.work / "out")
    assert not (env.work / "out").exists()


def test_validation_checks_the_rate_even_if_the_original_agrees(env, tmp_path):
    model = build_v2.build_model(1.5)
    model.sr = 44100
    path = tmp_path / "both.ts"
    torch.jit.script(model).save(str(path))
    with pytest.raises(RuntimeError, match="failed: sample rate"):
        build_v2.validate(path, path, 1.5)


# -- files and folders made by others during the build -----------------------------
def test_never_writes_over_a_file(env, monkeypatch):
    out = env.work / "out"
    reserve = build_v2.reserve_output_dir

    def then_plant(folder):
        reserve(folder)
        (folder / "seaWaves_v2.ts").write_text("theirs")

    monkeypatch.setattr(build_v2, "reserve_output_dir", then_plant)
    with pytest.raises(FileExistsError):
        env.run(out)
    assert (out / "seaWaves_v2.ts").read_text() == "theirs"


def test_destination_is_checked_again_after_reservation(env, monkeypatch):
    parent = env.work / "parent"
    parent.mkdir()
    reserve = build_v2.reserve_output_dir

    def swapped(folder):
        parent.rmdir()
        parent.symlink_to(env.data / "models")
        reserve(folder)

    monkeypatch.setattr(build_v2, "reserve_output_dir", swapped)
    with pytest.raises(SystemExit, match="protected"):
        env.run(parent / "out")
    assert list((env.data / "models").iterdir()) == []


# -- the source must not change during the build -----------------------------------
@pytest.fixture
def repo(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    root.mkdir()

    def git(*args):
        subprocess.run(["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t",
                        "-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null", *args],
                       check=True, capture_output=True)

    git("init", "-q")
    (root / "code.py").write_text("a = 1\n")
    git("add", "code.py")
    git("commit", "-q", "-m", "one")
    monkeypatch.setattr(build_v2, "REPO", root)
    return root, git


@pytest.mark.parametrize("change", ("commit", "new file", "edit", "edit of a dirty file"))
def test_source_must_not_change(env, repo, monkeypatch, change):
    root, git = repo
    if change == "edit of a dirty file":
        (root / "code.py").write_text("a = 2\n")
    validate = build_v2.validate

    def then_change(*args):
        validate(*args)
        if change == "commit":
            git("commit", "-q", "--allow-empty", "-m", "two")
        elif change == "new file":
            (root / "new.py").write_text("")
        else:
            (root / "code.py").write_text("a = 3\n")

    monkeypatch.setattr(build_v2, "validate", then_change)
    with pytest.raises(RuntimeError, match="source changed"):
        env.run(env.work / "out")
    assert not (env.work / "out").exists()


def test_output_inside_the_repository(env, repo):
    root, _ = repo
    env.run(root / "new/out")
    manifest = json.loads((root / "new/out/manifest.json").read_text())
    assert manifest["working_tree_status"] == []


# -- a good build ------------------------------------------------------------------
@pytest.fixture
def built(env):
    out = env.work / "new/parent/out"
    old = os.umask(0o022)
    try:
        env.run(out)
    finally:
        os.umask(old)
    return env, out


def test_files_and_permissions(built):
    env, out = built
    assert sorted(p.name for p in out.iterdir()) == sorted(NAMES + ("SHA256SUMS",))
    assert out.stat().st_mode & 0o777 == 0o700
    assert all(p.stat().st_mode & 0o077 == 0 for p in out.iterdir())
    assert (out / "ATTRIBUTION.md").read_bytes() == (
        Path(build_v2.__file__).parent.parent / "ATTRIBUTION.md").read_bytes()
    assert sha(env.original) == env.original_sha


def test_checksums(built):
    _, out = built
    lines = (out / "SHA256SUMS").read_text().splitlines()
    assert lines == [f"{sha(out / n)}  {n}" for n in NAMES]


def test_manifest(built):
    env, out = built
    m = json.loads((out / "manifest.json").read_text())
    package = Path(build_v2.__file__).resolve().parents[1]
    assert len(m["source_commit"]) == 40
    assert isinstance(m["working_tree_status"], list)
    assert m["torch_version"] == torch.__version__
    assert m["bank_sha256"] == sha(env.data / "bank.pt")
    assert m["stats_sha256"] == sha(env.data / "stats.json")
    assert m["design_sha256"] == sha(package / "design.json")
    assert m["gain_db"] == listening_gain_db()
    assert m["candidate_sha256"] == sha(out / "seaWaves_v2.ts")
    assert m["original_sha256"] == env.original_sha


def test_saved_artifact(built):
    env, out = built
    m = torch.jit.load(str(out / "seaWaves_v2.ts")).eval()
    old = torch.jit.load(str(env.original)).eval()
    assert m.get_methods() == old.get_methods() == ["forward"]
    assert m.get_attributes() == old.get_attributes() == ["reset"]
    assert m.forward_params.tolist() == old.forward_params.tolist() == [3, 1, 1, 1]
    assert m.reset_params.tolist() == old.reset_params.tolist() == [2]
    assert m.sr == SR and m.latency_samples == m.hop == HOP
    assert m.get_reset() == 0.0
    assert int(m.playing) == int(m.resets) == 0
    assert torch.count_nonzero(m.out_fifo) == 0 and m.in_fifo.shape == (3, 0)
    assert torch.count_nonzero(m.tails) == 0
    with torch.inference_mode():
        assert torch.count_nonzero(m(torch.zeros(1, 3, 48000))) == 0
        x = torch.zeros(1, 3, 4096)
        x[0, 0], x[0, 2] = 5.0, 1.0
        y = m(x)[0, 0]
    assert torch.count_nonzero(y[:HOP]) == 0 and torch.count_nonzero(y[HOP:2 * HOP]) > 0
