"""Tests of scripts/ddsp_tool.py. They need no torch and start no real step."""
import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import ddsp_tool  # noqa: E402


@pytest.fixture
def calls(monkeypatch):
    """Record the commands instead of running them; fake both interpreters."""
    seen = []
    monkeypatch.setattr(ddsp_tool, "run", lambda command, **kw: seen.append(
        ([str(c) for c in command], kw)))
    monkeypatch.setattr(ddsp_tool, "interpreter",
                        lambda kind, flag=None: Path(f"/venv-{kind}/python"))
    return seen


def trained_run(tmp_path, sound="forestPad"):
    run = tmp_path / "run"
    run.mkdir()
    (run / ddsp_tool.RUN_INFO).write_text(json.dumps({"sound": sound}))
    (run / "best.pt").write_bytes(b"weights")
    (run / f"{sound}.ts").write_bytes(b"model")
    return run


def test_sounds_are_the_four_sentire_names():
    patch = (ROOT / "sc" / "sentire" / "06_ddsp_models.scd").read_text()
    assert len(ddsp_tool.sounds()) == 4
    for sound in ddsp_tool.sounds():
        assert f'"{sound}.ts"' in patch


class TestInterpreter:
    def venv(self, folder):
        (folder / "bin").mkdir(parents=True)
        (folder / "bin" / "python").write_text("")
        return folder

    def test_flag_beats_variable(self, tmp_path, monkeypatch):
        a, b = self.venv(tmp_path / "a"), self.venv(tmp_path / "b")
        monkeypatch.setenv("DDSP_TRAIN_PYTHON", str(b))
        assert ddsp_tool.interpreter("train", str(a)) == a / "bin" / "python"
        assert ddsp_tool.interpreter("train") == b / "bin" / "python"

    def test_missing_names_the_fix(self, tmp_path, monkeypatch):
        monkeypatch.setenv("DDSP_EXPORT_PYTHON", str(tmp_path / "nowhere"))
        with pytest.raises(ddsp_tool.ToolError, match="--export-python"):
            ddsp_tool.interpreter("export")

    def test_version_rules(self):
        def problems(kind, torch):
            return ddsp_tool.environment_problems(kind, {"missing": [], "torch": torch})
        assert not problems("export", "2.3.1+cpu")
        assert problems("export", "2.15.0+cu132")
        assert not problems("train", "2.15.0+cu132")
        assert problems("train", "2.3.1+cpu")


class TestCommands:
    def test_train_and_marker(self, tmp_path, calls):
        (tmp_path / "data").mkdir()
        assert ddsp_tool.main(["train", "--sound", "mossAndMist", "--data",
                               str(tmp_path / "data"), "--out", str(tmp_path / "r"),
                               "--steps", "5", "--batch-size", "2"]) == 0
        command, _ = calls[0]
        assert command[:3] == ["/venv-train/python", "-m", "polyddsp.train_multivoice"]
        assert command[command.index("--steps") + 1] == "5"
        assert command[command.index("--batch-size") + 1] == "2"
        assert command[command.index("--config") + 1].endswith("mossAndMist.yaml")
        assert json.loads((tmp_path / "r" / ddsp_tool.RUN_INFO).read_text()) == {
            "sound": "mossAndMist"}

    def test_train_keeps_an_old_run(self, tmp_path, calls):
        (tmp_path / "data").mkdir()
        run = trained_run(tmp_path, "mossAndMist")
        (run / "train_log.csv").write_text("")
        assert ddsp_tool.main(["train", "--data", str(tmp_path / "data"),
                               "--out", str(run)]) == 1
        assert not calls
        assert "mossAndMist" in (run / ddsp_tool.RUN_INFO).read_text()

    def test_export_takes_sound_from_the_run(self, tmp_path, calls):
        run = trained_run(tmp_path, "harmonicSwarm")
        assert ddsp_tool.main(["export", "--run", str(run)]) == 0
        command, _ = calls[0]
        assert command[0] == "/venv-export/python"
        assert command[command.index("--out") + 1] == str(run / "harmonicSwarm.ts")

    def test_wrong_sound_is_refused(self, tmp_path, calls, capsys):
        run = trained_run(tmp_path, "harmonicSwarm")
        assert ddsp_tool.main(["export", "--run", str(run),
                               "--sound", "forestPad"]) == 1
        assert not calls and "harmonicSwarm" in capsys.readouterr().err

    def test_verify_threads_and_timeout(self, tmp_path, calls):
        run = trained_run(tmp_path)
        assert ddsp_tool.main(["verify", "--run", str(run)]) == 0
        _, kw = calls[0]
        assert kw["timeout"] == ddsp_tool.VERIFY_TIMEOUT_S
        assert kw["env"] is None            # the defaults of run() apply
        assert ddsp_tool.main(["verify", "--run", str(run), "--threads", "4"]) == 0
        assert calls[1][1]["env"] == {"OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"}

    def test_thread_defaults_keep_the_users_values(self, monkeypatch):
        monkeypatch.setenv("OMP_NUM_THREADS", "3")
        monkeypatch.delenv("MKL_NUM_THREADS", raising=False)
        check = ("import os, sys; sys.exit(0 if (os.environ['OMP_NUM_THREADS'], "
                 "os.environ['MKL_NUM_THREADS']) == ('3', '1') else 1)")
        ddsp_tool.run([sys.executable, "-c", check])

    def test_timeout_is_a_failure(self):
        with pytest.raises(ddsp_tool.ToolError, match="nothing is verified"):
            ddsp_tool.run([sys.executable, "-c", "import time; time.sleep(30)"],
                          timeout=0.2)

    def test_failed_step_is_a_failure(self):
        with pytest.raises(ddsp_tool.ToolError, match="exit code 3"):
            ddsp_tool.run([sys.executable, "-c", "raise SystemExit(3)"])


class TestInstall:
    def model(self, tmp_path, content, name="forestPad.ts"):
        path = tmp_path / name
        path.write_bytes(content)
        return path

    def sums(self, dest):
        return (dest / ddsp_tool.SUMS).read_text().splitlines()

    def line(self, content, name):
        return f"{hashlib.sha256(content).hexdigest()}  {name}"

    def test_install_keeps_other_entries(self, tmp_path):
        dest = tmp_path / "models"
        dest.mkdir()
        other = self.line(b"other", "uwb.ts")
        (dest / ddsp_tool.SUMS).write_text(other + "\n")
        source = self.model(tmp_path, b"one", "any_name.ts")
        target, status = ddsp_tool.install_model(source, "forestPad", dest)
        assert (target.name, status) == ("forestPad.ts", "installed")
        assert target.read_bytes() == b"one"
        assert self.sums(dest) == [other, self.line(b"one", "forestPad.ts")]

    def test_never_overwrites_without_force(self, tmp_path):
        dest = tmp_path / "models"
        ddsp_tool.install_model(self.model(tmp_path, b"one"), "forestPad", dest)
        before = self.sums(dest)
        new = self.model(tmp_path, b"two")
        with pytest.raises(ddsp_tool.ToolError, match="--force"):
            ddsp_tool.install_model(new, "forestPad", dest)
        assert (dest / "forestPad.ts").read_bytes() == b"one"
        assert self.sums(dest) == before
        assert ddsp_tool.install_model(new, "forestPad", dest, force=True)[1] == "replaced"
        assert self.sums(dest) == [self.line(b"two", "forestPad.ts")]
        assert ddsp_tool.install_model(new, "forestPad", dest)[1] == "unchanged"
        assert sorted(p.name for p in dest.iterdir()) == ["SHA256SUMS", "forestPad.ts"]

    def test_noise_free_copy_is_refused(self, tmp_path):
        source = self.model(tmp_path, b"x", "forestPad_nonoise.ts")
        with pytest.raises(ddsp_tool.ToolError, match="noise-free"):
            ddsp_tool.install_model(source, "forestPad", tmp_path / "models")

    def test_command(self, tmp_path):
        run = trained_run(tmp_path)
        assert ddsp_tool.main(["install", "--run", str(run),
                               "--dest", str(tmp_path / "models")]) == 0
        assert (tmp_path / "models" / "forestPad.ts").read_bytes() == b"model"
