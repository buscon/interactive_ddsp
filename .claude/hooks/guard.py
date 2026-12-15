#!/usr/bin/env python3
"""PreToolUse guard for Bash commands in interactive_ddsp.

Reads the Claude Code hook JSON on stdin. Exit code 2 blocks the command and
shows the message on stderr; exit code 0 allows it. Only destructive or
irreversible actions are blocked. Filename checks are heuristics.
"""
import json
import re
import subprocess
import sys

FORBIDDEN_EXT = (".wav", ".aif", ".aiff", ".flac", ".mp3", ".pt", ".pth",
                 ".ckpt", ".scd", ".png")
HELDOUT = r"(?:take[_-]?(?:007|014|020)\b|(?<!\d)830737(?!\d))"
PLAYERS = r"\b(?:play|aplay|paplay|pw-play|pw-cat|ffplay|mpv|vlc|cvlc|sox)\b"


def staged_forbidden(cwd):
    try:
        out = subprocess.run(["git", "diff", "--cached", "--name-only"], cwd=cwd,
                             capture_output=True, text=True, timeout=10).stdout
    except Exception:
        return []
    return [f for f in out.splitlines()
            if f.lower().endswith(FORBIDDEN_EXT)
            and not f.startswith(("docs/", "archive/"))]


def check(cmd, cwd="."):
    if re.search(r"\bgit\b.*\bpush\b", cmd):
        if re.search(r"TeeJayBaker", cmd, re.I):
            return "Never push to TeeJayBaker/PolyDDSP; publish via third_party/polyddsp."
        if re.search(r"\s(--force\b|--force-with-lease\b|-f\b)", cmd) or \
                re.search(r"\s\+\S+", cmd.split("push", 1)[1]):
            return "Force pushes are not allowed."
        if re.search(r"\bpush\b(?:\s+-\S+)*\s+origin\b", cmd):
            return ("`origin` is a local path. Push to "
                    "https://github.com/buscon/interactive_ddsp.git explicitly.")
        if re.search(r"(?::|\s)(?:refs/heads/)?main\b", cmd.split("push", 1)[1]) \
                and "AUDITED_PUSH=1" not in cmd:
            return ("Pushing main requires an audited outgoing range: prefix the "
                    "command with AUDITED_PUSH=1 once the audit has passed.")
    if re.search(r"\bgit\b.*\badd\b", cmd):
        for tok in cmd.split():
            if tok.lower().rstrip("'\"").endswith(FORBIDDEN_EXT):
                return f"Do not stage audio, plots, checkpoints or .scd files: {tok}"
    if re.search(r"\bgit\b.*\bcommit\b", cmd):
        bad = staged_forbidden(cwd)
        if bad:
            return "Staged files must not be audio/plots/checkpoints/.scd: " + ", ".join(bad[:5])
    if re.search(r"\bjack_control\s+(start|stop|exit|ds|dps|eps|sm|dp)\b", cmd) or \
            re.search(r"\b(?:pkill|killall|kill)\b.*\bjackd?\b", cmd) or \
            re.match(r"\s*(?:\S+=\S+\s+)*jackd\b", cmd):
        return "Do not start, stop or reconfigure shared JACK without authorisation."
    if re.search(HELDOUT, cmd):
        return "Held-out takes (007, 014, 020, 830737) stay unopened unless authorised."
    if re.search(PLAYERS, cmd) and re.search(r"13ch|multichannel", cmd, re.I):
        return "Never play raw multichannel control captures."
    return None


def main():
    try:
        data = json.load(sys.stdin)
    except Exception:
        return 0
    if data.get("tool_name") != "Bash":
        return 0
    cmd = (data.get("tool_input") or {}).get("command", "")
    msg = check(cmd, data.get("cwd") or ".")
    if msg:
        print("BLOCKED by .claude/hooks/guard.py: " + msg, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
