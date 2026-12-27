#!/usr/bin/env python3
"""One command line for the path from data to a model in Sentire.

    check, example, train, render, export, verify, install

This file uses only the standard library, so any Python 3 can start it. Each step
runs one of the existing scripts with the Python of the right virtual
environment: the training one (new PyTorch) or the export one (PyTorch 2.3, the
newest that nn.ar can read). Name them with --train-python / --export-python or
the environment variables DDSP_TRAIN_PYTHON / DDSP_EXPORT_PYTHON; both accept a
python executable or a virtual environment folder. The defaults are .venv and
.venv-export in the polyddsp folder. See docs/TOOL.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
CONFIGS = ROOT / "configs" / "multivoice"
ENVS = {"train": ("DDSP_TRAIN_PYTHON", ".venv"),
        "export": ("DDSP_EXPORT_PYTHON", ".venv-export")}
RUN_INFO = "tool_run.json"          # written into a run folder: which sound it is
SUMS = "SHA256SUMS"
VERIFY_TIMEOUT_S = 3600             # a full check takes minutes; see docs/TOOL.md
# Every step gets these unless the user has set them: PyTorch threads that wait on
# busy cores are very slow.
THREAD_DEFAULTS = {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}

PROBE = """\
import json, sys
out = {"python": "%d.%d" % sys.version_info[:2], "missing": []}
for name in ("torch", "numpy", "soundfile", "yaml"):
    try:
        module = __import__(name)
    except Exception:
        out["missing"].append(name)
        continue
    if name == "torch":
        out["torch"] = module.__version__
        out["cuda"] = module.cuda.is_available()
print(json.dumps(out))
"""


class ToolError(Exception):
    pass


def sounds():
    return sorted(p.stem for p in CONFIGS.glob("*.yaml"))


def absolute(path):
    """Absolute, but symlinks are kept: a venv's python is a symlink."""
    return Path(os.path.abspath(os.path.expanduser(str(path))))


def interpreter(kind, flag=None):
    """The python of the ``train`` or ``export`` environment."""
    variable, default = ENVS[kind]
    value = flag or os.environ.get(variable)
    path = absolute(value) if value else ROOT / default
    if path.is_dir():
        path = path / "bin" / "python"
    if not path.is_file():
        raise ToolError(
            f"no {kind} environment: {path} does not exist. Create it (docs/TOOL.md) "
            f"or set --{kind}-python or {variable}.")
    return path


def probe(python):
    """What the environment holds, as a dict."""
    done = subprocess.run([str(python), "-c", PROBE], capture_output=True, text=True,
                          timeout=120)
    if done.returncode:
        raise ToolError(f"{python} does not run: {done.stderr.strip()}")
    return json.loads(done.stdout.strip().splitlines()[-1])


def environment_problems(kind, info):
    problems = [f"package {name} is missing" for name in info["missing"]]
    if "torch" in info:
        old = tuple(int(v) for v in info["torch"].split("+")[0].split(".")[:2]) <= (2, 3)
        if kind == "export" and not old:
            problems.append(f"torch {info['torch']} is too new for nn.ar (needs <= 2.3)")
        if kind == "train" and old:
            problems.append(f"torch {info['torch']} is older than the trainer's pin")
    return problems


def run(command, *, timeout=None, env=None):
    """Run a step in the polyddsp folder; its output goes to the terminal."""
    command = [str(c) for c in command]
    environ = {**THREAD_DEFAULTS, **os.environ, **(env or {})}
    print("+ " + " ".join(command), flush=True)
    try:
        code = subprocess.run(command, cwd=ROOT, timeout=timeout,
                              env=environ).returncode
    except subprocess.TimeoutExpired:
        raise ToolError(f"stopped after {timeout:.0f} s (--timeout); not finished, "
                        "so nothing is verified")
    if code:
        raise ToolError(f"the step failed (exit code {code})")


def optional(args, *names):
    """['--name', value] for every given option."""
    out = []
    for name in names:
        value = getattr(args, name)
        if value is not None:
            out += ["--" + name.replace("_", "-"), value]
    return out


def sound_of(args, run_dir=None):
    """The sound, from --sound or from the run folder; the two must agree."""
    recorded = None
    if run_dir is not None and (run_dir / RUN_INFO).is_file():
        recorded = json.loads((run_dir / RUN_INFO).read_text())["sound"]
    if args.sound and recorded and args.sound != recorded:
        raise ToolError(f"{run_dir} was trained as {recorded}, not {args.sound}")
    sound = args.sound or recorded
    if sound is None:
        raise ToolError("give --sound (the run folder does not name one)")
    if sound not in sounds():
        raise ToolError(f"unknown sound {sound!r}; one of {', '.join(sounds())}")
    return sound


def config_of(sound):
    return CONFIGS / f"{sound}.yaml"


def existing(path, what):
    if not path.exists():
        raise ToolError(f"{what} not found: {path}")
    return path


def checkpoint_of(args, run_dir):
    path = absolute(args.checkpoint) if args.checkpoint else run_dir / "best.pt"
    return existing(path, "checkpoint")


# -- subcommands -------------------------------------------------------------

def cmd_check(args):
    ready = True
    print(f"polyddsp folder: {ROOT}")
    print(f"sounds: {', '.join(sounds())}")
    for kind, flag in (("train", args.train_python), ("export", args.export_python)):
        try:
            python = interpreter(kind, flag)
            info = probe(python)
        except ToolError as e:
            print(f"MISSING  {e}")
            ready = False
            continue
        problems = environment_problems(kind, info)
        ready = ready and not problems
        print(f"{'MISSING' if problems else 'ok'}  {kind}: {python} "
              f"(Python {info['python']}, torch {info.get('torch', 'none')})")
        for problem in problems:
            print(f"         {problem}")
        if kind == "train" and "torch" in info:
            print("         GPU: " + ("found" if info["cuda"] else
                                      "none, training runs on the CPU (slow)"))
    sclang = shutil.which("sclang")
    print(f"optional  SuperCollider (sclang): {sclang or 'not found'}")
    print("optional  nn.ar: not checked here, it is installed inside SuperCollider")
    print("ready" if ready else "not ready")
    return 0 if ready else 1


def cmd_example(args):
    run([interpreter("train", args.train_python), SCRIPTS / "multivoice_make_example.py",
         absolute(args.out), "--sound", sound_of(args), *optional(args, "seconds", "seed")])


def cmd_train(args):
    sound = sound_of(args)
    python = interpreter("train", args.train_python)
    data = existing(absolute(args.data), "data folder")
    out = absolute(args.out)
    if (out / "train_log.csv").exists():
        raise ToolError(f"{out} already holds a run; choose a new --out")
    out.mkdir(parents=True, exist_ok=True)
    (out / RUN_INFO).write_text(json.dumps({"sound": sound}) + "\n")
    run([python, "-m", "polyddsp.train_multivoice", "--config", config_of(sound),
         "--data-root", data, "--out-dir", out,
         *optional(args, "steps", "batch_size", "device", "seed", "val_every",
                   "ckpt_every")])


def cmd_render(args):
    run_dir = absolute(args.run)
    sound = sound_of(args, run_dir)
    run([interpreter("train", args.train_python), SCRIPTS / "multivoice_render.py",
         "--checkpoint", checkpoint_of(args, run_dir), "--config", config_of(sound),
         "--data-root", existing(absolute(args.data), "data folder"),
         "--out-dir", absolute(args.out), *optional(args, "device")])


def cmd_export(args):
    run_dir = absolute(args.run)
    sound = sound_of(args, run_dir)
    out = absolute(args.out) if args.out else run_dir / f"{sound}.ts"
    run([interpreter("export", args.export_python), SCRIPTS / "export_nnar.py",
         "--checkpoint", checkpoint_of(args, run_dir), "--config", config_of(sound),
         "--out", out])


def cmd_verify(args):
    run_dir = absolute(args.run)
    sound = sound_of(args, run_dir)
    ts = absolute(args.ts) if args.ts else run_dir / f"{sound}.ts"
    command = [interpreter("export", args.export_python),
               SCRIPTS / "check_nnar_parity.py",
               "--checkpoint", checkpoint_of(args, run_dir), "--config", config_of(sound),
               "--ts", existing(ts, "exported model")]
    if args.data:
        command += ["--data-root", existing(absolute(args.data), "data folder")]
    if args.report:
        command += ["--report", absolute(args.report)]
    command += optional(args, "seconds")
    env = None
    if args.threads is not None:
        env = dict.fromkeys(THREAD_DEFAULTS, str(args.threads))
    run(command, timeout=args.timeout, env=env)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def replace_file(target, write):
    """Write ``target`` through a temporary file, so it is never half written."""
    handle, temporary = tempfile.mkstemp(dir=target.parent, prefix=".ddsp_tool_")
    os.close(handle)
    try:
        write(Path(temporary))
        os.chmod(temporary, 0o644)
        os.replace(temporary, target)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def install_model(source, sound, dest, force=False):
    """Copy ``source`` to ``dest/<sound>.ts`` and record it in ``SHA256SUMS``.
    Returns (target, "installed" | "replaced" | "unchanged")."""
    source, dest = Path(source), Path(dest)
    existing(source, "exported model")
    if source.stem.endswith("_nonoise"):
        raise ToolError(f"{source.name} is the noise-free test copy, not the model")
    dest.mkdir(parents=True, exist_ok=True)
    target = dest / f"{sound}.ts"           # the names 06_ddsp_models.scd loads
    digest = sha256(source)
    status = "installed"
    if target.exists():
        if sha256(target) == digest:
            status = "unchanged"
        elif force:
            status = "replaced"
        else:
            raise ToolError(f"{target} holds a different model; "
                            "add --force to replace it")
    if status != "unchanged":
        replace_file(target, lambda tmp: shutil.copyfile(source, tmp))

    sums = dest / SUMS                      # other entries are kept as they are
    lines = sums.read_text().splitlines() if sums.exists() else []
    lines = [line for line in lines
             if line.split(maxsplit=1)[1:] not in ([target.name], ["*" + target.name])]
    lines.append(f"{digest}  {target.name}")
    replace_file(sums, lambda tmp: tmp.write_text("\n".join(lines) + "\n"))
    return target, status


def cmd_install(args):
    if args.ts:
        sound = sound_of(args, absolute(args.run) if args.run else None)
        source = absolute(args.ts)
    elif args.run:
        sound = sound_of(args, absolute(args.run))
        source = absolute(args.run) / f"{sound}.ts"
    else:
        raise ToolError("give --run or --ts")
    target, status = install_model(source, sound, absolute(args.dest), args.force)
    print(f"{status}: {target}")


def parser():
    common = argparse.ArgumentParser(add_help=False)
    for kind, (variable, default) in ENVS.items():
        common.add_argument(f"--{kind}-python", default=argparse.SUPPRESS,
                            help=f"python or venv folder (or {variable}; "
                                 f"default {default})")
    p = argparse.ArgumentParser(description=__doc__, parents=[common],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = p.add_subparsers(dest="command", required=True)

    def add(name, function, help):
        c = commands.add_parser(name, parents=[common], help=help, description=help)
        c.set_defaults(function=function)
        return c

    def sound(c, **kw):
        c.add_argument("--sound", help=f"one of {', '.join(sounds())}", **kw)

    def trained(c):
        c.add_argument("--run", required=True, help="folder written by train")
        sound(c)
        c.add_argument("--checkpoint", help="default: <run>/best.pt")

    add("check", cmd_check, "say what is present and what is missing")

    c = add("example", cmd_example, "write an artificial dataset")
    c.add_argument("--out", required=True, help="new data folder")
    sound(c, default="forestPad")
    c.add_argument("--seconds", type=float, help="length of each take")
    c.add_argument("--seed", type=int)

    c = add("train", cmd_train, "train a model")
    sound(c, default="forestPad")
    c.add_argument("--data", required=True, help="data folder")
    c.add_argument("--out", required=True, help="new run folder")
    c.add_argument("--device", help="default: cuda if available")
    for name in ("steps", "batch-size", "seed", "val-every", "ckpt-every"):
        c.add_argument("--" + name, type=int)

    c = add("render", cmd_render, "score the val takes and write listening files")
    trained(c)
    c.add_argument("--data", required=True, help="data folder")
    c.add_argument("--out", required=True, help="folder for the wav files")
    c.add_argument("--device", help="default: cuda if available")

    c = add("export", cmd_export, "write the .ts file for nn.ar")
    trained(c)
    c.add_argument("--out", help="default: <run>/<sound>.ts")

    c = add("verify", cmd_verify, "check the .ts file against the Python model")
    trained(c)
    c.add_argument("--ts", help="default: <run>/<sound>.ts")
    c.add_argument("--data", help="data folder: also use its val controls")
    c.add_argument("--seconds", type=float, help="length of the made-up controls")
    c.add_argument("--report", help="write the numbers to this new .json")
    c.add_argument("--threads", type=int,
                   help="CPU threads (default: OMP_NUM_THREADS, or 1)")
    c.add_argument("--timeout", type=float, default=VERIFY_TIMEOUT_S,
                   help="seconds before giving up (default %(default)s)")

    c = add("install", cmd_install, "copy the model to the folder Sentire reads")
    c.add_argument("--run", help="folder written by train and export")
    c.add_argument("--ts", help="exported file (instead of <run>/<sound>.ts)")
    sound(c)
    c.add_argument("--dest", required=True,
                   help="model folder, for example ~/sentire-models")
    c.add_argument("--force", action="store_true",
                   help="replace a different model of the same name")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    for kind in ENVS:
        setattr(args, f"{kind}_python", getattr(args, f"{kind}_python", None))
    try:
        return args.function(args) or 0
    except ToolError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
