"""Tests for .claude/hooks/guard.py (run alone: python3 -m pytest tests/test_claude_hooks.py)."""
import importlib.util
import json
import pathlib
import subprocess
import sys

import pytest

GUARD = pathlib.Path(__file__).resolve().parents[1] / ".claude" / "hooks" / "guard.py"
spec = importlib.util.spec_from_file_location("guard", GUARD)
guard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guard)

BLOCKED = [
    "git push https://github.com/TeeJayBaker/PolyDDSP.git HEAD:main",
    "git push --force https://github.com/buscon/interactive_ddsp.git HEAD:feat",
    "git push -f origin feat",
    "git push origin feat",
    "git push https://github.com/buscon/interactive_ddsp.git HEAD:refs/heads/main",
    "git add runs/take.wav",
    "git add a.pth b.txt",
    "git add model.scd",
    "jack_control start",
    "pkill jackd",
    "jackd -d alsa",
    "cat captures/take_007.json",
    "ls out/830737",
    "play moss_longtouch_13ch.aiff",
    "ffplay capture_13ch.aiff",
]

ALLOWED = [
    "git push https://github.com/buscon/interactive_ddsp.git HEAD:refs/heads/publish/x",
    "AUDITED_PUSH=1 git push https://github.com/buscon/interactive_ddsp.git HEAD:refs/heads/main",
    "git add docs/PROMPTING_GUIDE.md",
    "git status --short",
    "jack_lsp",
    "play listening/baseline_model.wav",
    "cat captures/take_008.json",
    "python3 -m pytest tests/sustained_touch",
]


@pytest.mark.parametrize("cmd", BLOCKED)
def test_blocked(cmd):
    assert guard.check(cmd, ".") is not None, cmd


@pytest.mark.parametrize("cmd", ALLOWED)
def test_allowed(cmd):
    assert guard.check(cmd, ".") is None, cmd


def run(payload):
    return subprocess.run([sys.executable, str(GUARD)], input=json.dumps(payload),
                          capture_output=True, text=True)


def test_exit_codes():
    r = run({"tool_name": "Bash", "tool_input": {"command": "jack_control stop"}})
    assert r.returncode == 2 and "BLOCKED" in r.stderr
    assert run({"tool_name": "Bash", "tool_input": {"command": "ls"}}).returncode == 0
    assert run({"tool_name": "Read", "tool_input": {}}).returncode == 0


def test_commit_blocks_staged_binary(tmp_path):
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    (tmp_path / "x.wav").write_bytes(b"RIFF")
    (tmp_path / "ok.md").write_text("x")
    subprocess.run(["git", "add", "-f", "x.wav", "ok.md"], cwd=tmp_path, check=True)
    assert guard.check("git commit -m x", str(tmp_path)) is not None
    subprocess.run(["git", "rm", "-q", "--cached", "x.wav"], cwd=tmp_path, check=True)
    assert guard.check("git commit -m x", str(tmp_path)) is None
