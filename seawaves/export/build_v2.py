"""Build the nn.ar file of the V2 sea-waves candidate.

    CUDA_VISIBLE_DEVICES= ~/data/seawaves_ddsp/venv-export/bin/python \\
        -m seawaves.export.build_v2 --output-dir DIR

Writes ``seaWaves_v2.ts``, ``ATTRIBUTION.md``, ``manifest.json`` and
``SHA256SUMS`` to the new folder ``DIR``. There is no default folder. The model
folders, ``~/sentire-seawaves`` and ``~/sentire-models`` are refused, the approved
model is checked before and after, and the source must not change meanwhile. Must run with torch 2.3 or older (nn.ar: libtorch 2.3.0).
"""
import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import torch

from seawaves.baseline_b.render import load_stats
from seawaves.common.config import HOP, SR, data_root
from seawaves.common.controls import load_bank
from seawaves.export.build import LISTENING_SET, listening_gain_db, reserve_output_dir
from seawaves.export.nnar_v2 import DRY_RUNS, N_INPUTS, NEVER, SeaWavesNNARV2

NAME = "seaWaves_v2.ts"
MANIFEST = "manifest.json"
PACKAGE = Path(__file__).resolve().parent.parent
REPO = PACKAGE.parent
ATTRIBUTION = PACKAGE / "ATTRIBUTION.md"
ORIGINAL = "~/data/seawaves_ddsp/models/seaWaves.ts"
ORIGINAL_SHA256 = "31cc8782263479990d5ad604e91f58615c235141b94971f4d841f2b5fa09874a"
PROTECTED = ("~/data/seawaves_ddsp/models", "~/sentire-seawaves", "~/sentire-models")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# -- destination and original ----------------------------------------------------
def check_destination(folder: Path) -> Path:
    """The real path of ``folder``. Exits if it is, or is inside, a protected
    folder, through whatever symlinks or ``..``. Creates nothing."""
    real = Path(os.path.realpath(folder))
    for name in (data_root() / "models", *(Path(p).expanduser() for p in PROTECTED)):
        protected = Path(os.path.realpath(name))
        # samefile also finds other names of an existing folder (bind mounts)
        if any(p == protected or (p.exists() and protected.exists() and p.samefile(protected))
               for p in (real, *real.parents)):
            sys.exit(f"{folder} is in the protected folder {protected}")
    return real


def check_original(path: Path, expected: str) -> None:
    try:
        found = sha256(path)
    except OSError as error:
        sys.exit(f"cannot read the protected original {path}: {error}")
    if found != expected:
        sys.exit(f"PROTECTED original {path} has SHA-256 {found}, expected {expected}")


# -- what goes into the manifest ---------------------------------------------------
def source_state(folder: Path) -> dict:
    """Commit and uncommitted changes of the source, leaving out the output ``folder``."""
    def git(*args) -> bytes:
        return subprocess.run(["git", "--no-optional-locks", "-C", str(REPO), *args],
                              check=True, capture_output=True).stdout

    paths = []
    root = Path(os.path.realpath(REPO))
    if root in folder.parents:
        paths = [f":(top,exclude,literal){folder.relative_to(root).as_posix()}"]
    status = git("status", "--porcelain", "--untracked-files=all", "--", ".", *paths)
    # the status does not show a further edit of a changed or untracked file
    changes = hashlib.sha256(git("diff", "HEAD", "--binary", "--no-ext-diff",
                                 "--no-textconv", "--", ".", *paths))
    untracked = git("ls-files", "-z", "--others", "--exclude-standard", "--",
                    PACKAGE.name, *paths)
    for name in filter(None, untracked.split(b"\0")):
        changes.update(name + b"\0" + sha256(REPO / os.fsdecode(name)).encode())
    return {"source_commit": git("rev-parse", "HEAD").decode().strip(),
            "working_tree_status": status.decode(errors="replace").splitlines(),
            "source_changes_sha256": changes.hexdigest()}


def input_hashes() -> dict:
    return {"bank_sha256": sha256(data_root() / "bank.pt"),
            "stats_sha256": sha256(data_root() / "stats.json"),
            "design_sha256": sha256(PACKAGE / "design.json")}


# -- model ------------------------------------------------------------------------
def build_model(gain_db: float) -> SeaWavesNNARV2:
    return SeaWavesNNARV2(load_bank(), load_stats()["template"], gain_db).eval()


def abi(model) -> dict:
    """What nn.ar reads."""
    return {"methods": list(model.get_methods()),
            "attributes": list(model.get_attributes()),
            "forward_params": model.forward_params.tolist(),
            "reset_params": model.reset_params.tolist(),
            "sr": model.sr, "hop": model.hop, "latency_samples": model.latency_samples}


def validate(path: Path, original: Path, gain_db: float) -> None:
    """Reload the saved file and check it. Raises ``RuntimeError``."""
    def check(ok, what):
        if not ok:
            raise RuntimeError(f"validation of {path} failed: {what}")

    model = torch.jit.load(str(path), map_location="cpu").eval()
    found = abi(model)
    wanted = abi(torch.jit.load(str(original), map_location="cpu"))
    check(found == wanted, f"ABI {found} differs from the original {wanted}")
    check(found["sr"] == SR and found["hop"] == found["latency_samples"] == HOP,
          "sample rate or latency")
    check(math.isclose(model.gain, 10.0 ** (gain_db / 20.0), rel_tol=1e-9), "gain")

    check(model.get_reset() == 0.0, "reset is set")
    for name, value in (("playing", 0), ("resets", 0), ("dry_left", DRY_RUNS),
                        ("quiet", NEVER)):
        check(int(getattr(model, name)) == value, f"initial {name}")
    check(tuple(model.in_fifo.shape) == (N_INPUTS, 0), "input FIFO is not empty")
    for name, size in (("out_fifo", HOP), ("tails", None), ("envelope_state", None)):
        state = getattr(model, name)
        check(size is None or state.shape == (size,), f"shape of {name}")
        check(torch.count_nonzero(state) == 0, f"{name} is not silent")

    with torch.inference_mode():
        # no seed, then a seed without proximity or touch
        for seed in (0.0, 1.0):
            for n in (1, HOP - 1, HOP + 1, 1024, SR):
                x = torch.zeros(1, N_INPUTS, n)
                x[0, 0] = seed
                y = model(x)
                check(y.shape == (1, 1, n) and torch.count_nonzero(y) == 0,
                      "zero input does not give exact zero output")
    # a touch from the first sample is heard after exactly one hop
    model = torch.jit.load(str(path), map_location="cpu").eval()
    x = torch.zeros(1, N_INPUTS, 8 * HOP)
    x[0, 0], x[0, 2] = 1.0, 1.0
    with torch.inference_mode():
        y = model(x)[0, 0]
    heard = torch.nonzero(y).flatten()
    check(bool(torch.isfinite(y).all()) and heard.numel() > 0 and int(heard[0]) == HOP,
          "latency is not 192 samples")


# -- writing ------------------------------------------------------------------------
def export(folder: Path, original: Path, original_sha256: str) -> str:
    """Fill the new folder ``folder``; on failure remove what was written here."""
    source = source_state(folder)
    hashes = input_hashes()
    gain_db = listening_gain_db()
    reserve_output_dir(folder)
    created = {}            # name -> (device, inode) of the files made by this run
    handle = None

    def create(name):
        # relative to the reserved folder, and never over an existing file
        fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=handle)
        info = os.fstat(fd)
        created[name] = (info.st_dev, info.st_ino)
        return os.fdopen(fd, "wb")

    try:
        check_destination(folder)       # a parent may have been swapped meanwhile
        handle = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        os.fchmod(handle, 0o700)
        # A file handle keeps the TorchScript archive name independent of the path.
        with create(NAME) as f:
            torch.jit.save(torch.jit.script(build_model(gain_db)), f)
        validate(folder / NAME, original, gain_db)
        with create("ATTRIBUTION.md") as f:
            f.write(ATTRIBUTION.read_bytes())
        manifest = {**source, "torch_version": torch.__version__, **hashes,
                    "listening_set": LISTENING_SET, "gain_db": gain_db,
                    "candidate": NAME, "candidate_sha256": sha256(folder / NAME),
                    "original": str(original), "original_sha256": original_sha256}
        with create(MANIFEST) as f:
            f.write((json.dumps(manifest, indent=2) + "\n").encode())
        sums = "".join(f"{sha256(folder / n)}  {n}\n"
                       for n in (NAME, "ATTRIBUTION.md", MANIFEST))
        with create("SHA256SUMS") as f:
            f.write(sums.encode())
        if input_hashes() != hashes:
            raise RuntimeError("bank, stats or design.json changed during the build")
        if source_state(folder) != source:
            raise RuntimeError("the source changed during the build (commit or working tree)")
        check_original(original, original_sha256)
        return sums
    except BaseException:
        for name, identity in reversed(list(created.items())):
            try:
                info = os.stat(name, dir_fd=handle, follow_symlinks=False)
                if (info.st_dev, info.st_ino) == identity:
                    os.unlink(name, dir_fd=handle)
            except OSError as cleanup_error:
                print(f"could not remove incomplete export {folder / name}: {cleanup_error}",
                      file=sys.stderr)
        try:
            folder.rmdir()  # never remove unrelated files
        except OSError:
            pass
        check_original(original, original_sha256)   # louder than the first error
        raise
    finally:
        if handle is not None:
            os.close(handle)


def main(argv=None, *, original=None, original_sha256=ORIGINAL_SHA256) -> None:
    """``original`` and ``original_sha256`` are for tests only."""
    p = argparse.ArgumentParser(prog="python -m seawaves.export.build_v2", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output-dir", type=Path, required=True,
                   help="new directory for the candidate (there is no default)")
    args = p.parse_args(argv)
    folder = check_destination(args.output_dir)
    if os.path.lexists(args.output_dir) or os.path.lexists(folder):
        sys.exit(f"{args.output_dir} already exists")
    if tuple(int(v) for v in torch.__version__.split(".")[:2]) > (2, 3):
        sys.exit(f"torch {torch.__version__} is too new for nn.ar (libtorch 2.3.0)")
    original = Path(original or ORIGINAL).expanduser()
    check_original(original, original_sha256)
    sums = export(folder, original, original_sha256)
    print(f"{folder / NAME}: {(folder / NAME).stat().st_size} bytes\n{sums}", end="")


if __name__ == "__main__":
    main()
