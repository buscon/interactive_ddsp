"""Export the reviewed wild derivative to a new direct child of candidates."""
import argparse
import fcntl
import hashlib
import io
import json
import math
import os
import subprocess
from pathlib import Path

import torch

from seawaves.export.build_v2 import source_state
from seawaves.export.nnar_wild import DRY_RUNS, NEVER, SeaWavesWild

ROOT = Path("/home/marcello/data/seawaves_ddsp")
PARENT = ROOT / "candidates"
REPO = Path(__file__).resolve().parents[2]
INPUTS = {
    ROOT / "bank.pt": "e731dcaa50672a61ad874fc81ddc4b3feeb60744cedb5d09ad6c464e78ee4e10",
    ROOT / "stats.json": "229da30e1345ad710038e1398c12a304fdbfb82c7e2b54d280fddc9eed1937f4",
    REPO / "seawaves/design.json": "ef966db15d41a88514bf1c670ead24fd8350fcab818965120e9fa99619f2b995",
    ROOT / "candidates/v2-20261224/seaWaves_v2.ts": "9b036ba60bfe0cf0f6aec9c423769d6e84743fc700a27c48fbced73da0d614fb",
    ROOT / "models/seaWaves.ts": "31cc8782263479990d5ad604e91f58615c235141b94971f4d841f2b5fa09874a",
}
PROTECTED = [ROOT / "models", ROOT / "candidates/v2-20261224",
             Path("/home/marcello/sentire-seawaves-v2"),
             Path("/home/marcello/sentire-seawaves"),
             Path("/home/marcello/sentire-models"), REPO]


def _check_acl_text(text, uid, gid, owning_gid=None):
    """Reject unresolved or writable ACL grantees outside the approved IDs."""
    if owning_gid is None:
        owning_gid = gid
    entries = {}
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.split(":")
        default = parts[0] == "default"
        if default:
            parts = parts[1:]
        if len(parts) != 3 or parts[0] not in ("user", "group", "mask", "other"):
            raise PermissionError("unrecognized ACL entry")
        kind, qualifier, perms = parts
        if (len(perms) != 3 or perms[0] not in "r-" or perms[1] not in "w-"
                or perms[2] not in "x-" or (kind in ("mask", "other") and qualifier)):
            raise PermissionError("unrecognized ACL permissions")
        key = (default, kind, qualifier)
        if key in entries:
            raise PermissionError("duplicate ACL entry")
        entries[key] = perms
    for default in (False, True):
        subset = {k: v for k, v in entries.items() if k[0] == default}
        if default and not subset:
            continue
        for kind in ("user", "group", "other"):
            if (default, kind, "") not in entries:
                raise PermissionError("incomplete ACL")
        if any(k[2] for k in subset) and (default, "mask", "") not in entries:
            raise PermissionError("extended ACL has no mask")
        mask = entries.get((default, "mask", ""), "rwx")
        for (_, kind, qualifier), perms in subset.items():
            if kind == "mask":
                if qualifier:
                    raise PermissionError("unrecognized ACL mask")
                continue
            writable = "w" in perms and (kind == "other" or
                (kind == "user" and not qualifier) or "w" in mask)
            if not writable:
                continue
            if kind == "other":
                raise PermissionError("world-writable ACL")
            if kind == "user" and qualifier and (not qualifier.isdigit() or int(qualifier) not in (0, uid)):
                raise PermissionError("untrusted ACL user")
            if kind == "group" and qualifier and (not qualifier.isdigit() or int(qualifier) != gid):
                raise PermissionError("untrusted ACL group")
            if kind == "group" and not qualifier and owning_gid != gid:
                raise PermissionError("untrusted owning group ACL")


def _check_directory(fd):
    info = os.fstat(fd)
    if info.st_uid not in (0, os.geteuid()):
        raise PermissionError("untrusted directory owner")
    if info.st_gid != os.getegid() and info.st_mode & 0o020:
        raise PermissionError("untrusted owning group")
    try:
        result = subprocess.run(["/usr/bin/getfacl", "-ncp", f"/proc/self/fd/{fd}"],
                                pass_fds=(fd,), text=True, capture_output=True, check=True)
    except (OSError, subprocess.SubprocessError) as error:
        raise PermissionError("cannot assess directory ACL") from error
    _check_acl_text(result.stdout, os.geteuid(), os.getegid(), info.st_gid)


def _identity(fd):
    stat = os.fstat(fd)
    return (stat.st_dev, stat.st_ino)


def _open_chain(path):
    """Open and inspect each directory component, recording identities."""
    fd = os.open("/", os.O_RDONLY | os.O_DIRECTORY)
    try:
        _check_directory(fd)
        identities = [_identity(fd)]
        for component in path.parts[1:]:
            next_fd = os.open(component, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            os.close(fd)
            fd = next_fd
            _check_directory(fd)
            identities.append(_identity(fd))
        return fd, identities
    except BaseException:
        os.close(fd)
        raise


def _open_dir(path):
    fd, _ = _open_chain(path)
    return fd


def _check_path(folder):
    folder, parent, protected = Path(folder), PARENT, PROTECTED
    if not folder.is_absolute() or not parent.is_absolute() or ".." in folder.parts:
        raise ValueError("destination must be an absolute path without traversal")
    real = Path(os.path.realpath(folder))
    for root in protected:
        root = Path(os.path.realpath(root))
        if real == root or root in real.parents:
            raise ValueError("protected destination")
    if folder.parent != parent or Path(os.path.realpath(parent)) != parent:
        raise ValueError("destination must be a direct child of the pinned parent")


def _rewalk(expected):
    fd, actual = _open_chain(PARENT)
    os.close(fd)
    if actual != expected:
        raise RuntimeError("parent path changed during export")


def _reserve(folder, parent_fd):
    os.mkdir(folder.name, 0o700, dir_fd=parent_fd)
    try:
        stat = os.stat(folder.name, dir_fd=parent_fd, follow_symlinks=False)
        child = os.open(folder.name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent_fd)
        try:
            if _identity(child) != (stat.st_dev, stat.st_ino):
                raise RuntimeError("destination changed during reservation")
            if stat.st_uid != os.geteuid() or stat.st_mode & 0o077:
                raise PermissionError("destination is not private")
            _check_directory(child)
            return child
        except BaseException:
            os.close(child)
            raise
    except BaseException as error:
        raise RuntimeError(f"reservation failed; possible incomplete output at {folder}: {error}") from error


def _verified_inputs():
    result = {}
    for path, digest in INPUTS.items():
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise RuntimeError("protected input hash mismatch")
        result[path] = data
    return result


def validate_bank(bank, template):
    template = torch.as_tensor(template)
    if (template.shape != (96,) or not bool(torch.isfinite(template).all())
            or bool((template < 0).any()) or not bool((template > 0).any())):
        raise ValueError("invalid template")
    bg, waves, lengths = (torch.as_tensor(bank[n]) for n in ("background", "waves", "wave_len"))
    if (bg.ndim != 2 or bg.shape[0] == 0 or bg.shape[1] != 4
            or waves.ndim != 3 or waves.shape[0] == 0 or waves.shape[1] == 0
            or waves.shape[2] != 4 or lengths.shape != (waves.shape[0],)):
        raise ValueError("invalid bank dimensions")
    if not all(bool(torch.isfinite(t).all()) for t in (bg, waves, lengths)):
        raise ValueError("nonfinite bank")
    if bool((lengths < 1).any()) or bool((lengths > waves.shape[1]).any()) or bool((lengths != lengths.long()).any()):
        raise ValueError("invalid wave lengths")


def validate_serialized(data, gain_db):
    """Validate a serialized model without changing the saved bytes."""
    def require(condition, message):
        if not condition:
            raise RuntimeError(f"model validation failed: {message}")

    def load():
        return torch.jit.load(io.BytesIO(data), map_location="cpu").eval()

    model = load()
    require(list(model.forward_params.tolist()) == [3, 1, 1, 1]
            and list(model.reset_params.tolist()) == [2]
            and list(model.get_methods()) == ["forward"]
            and list(model.get_attributes()) == ["reset"]
            and model.sr == 48000 and model.hop == model.latency_samples == 192,
            "ABI")
    require(math.isclose(model.gain, 10. ** (gain_db / 20.), rel_tol=1e-9), "gain")
    require(model.get_reset() == 0., "reset value is not pristine")
    for name, value in (("playing", 0), ("resets", 0), ("dry_left", DRY_RUNS), ("quiet", NEVER)):
        require(int(getattr(model, name)) == value, f"initial {name}")
    require(tuple(model.in_fifo.shape) == (3, 0), "input FIFO")
    require(tuple(model.out_fifo.shape) == (2, 192), "output FIFO")
    require(torch.equal(model.map_state, model.mapper.initial_state(1, 0)), "mapper state")
    require(torch.equal(model.envelope_state, model.envelope.initial_state(1)), "envelope state")
    require(torch.equal(model.tails, model.synth.initial_tail(2)), "filter tails")
    require(torch.count_nonzero(model.out_fifo) == 0, "output FIFO not silent")
    with torch.inference_mode():
        for seed in (0., 1.):
            for n in (1, 191, 193, 576, 1024, 48000):
                fresh = load()
                x = torch.zeros(1, 3, n)
                x[:, 0] = seed
                y = fresh(x)
                require(y.shape == (1, 1, n) and bool(torch.isfinite(y).all())
                        and torch.count_nonzero(y) == 0, "fresh seed-only silence")
        # Also retain the original sequence, including accumulated warmup.
        for seed in (0., 1.):
            for n in (1, 191, 193, 1024, 48000):
                x = torch.zeros(1, 3, n)
                x[:, 0] = seed
                y = model(x)
                require(y.shape == (1, 1, n) and bool(torch.isfinite(y).all())
                        and torch.count_nonzero(y) == 0, "seed-only silence")

    model = load()
    x = torch.zeros(1, 3, 8 * 192)
    x[:, 0] = 1.
    x[:, 2] = 1.
    with torch.inference_mode():
        y = model(x)
    require(y.shape == (1, 1, x.shape[2]), "touch output shape")
    heard = torch.nonzero(y[0, 0]).flatten()
    require(bool(torch.isfinite(y).all()) and heard.numel() > 0 and int(heard[0]) == 192,
            "latency is not exactly 192 samples")
    require(model.set_reset(1.) == 0, "reset failed")
    silent = torch.zeros(1, 3, 3 * 192)
    silent[:, 0] = 1.
    with torch.inference_mode():
        y = model(silent)
    require(y.shape == (1, 1, silent.shape[2]), "reset output shape")
    require(bool(torch.isfinite(y).all()) and torch.count_nonzero(y[..., 192:]) == 0,
            "output after reset fade is not silent")


def export(folder, *, trusted_writer=False):
    """Build only in the independently pinned production candidates directory."""
    if trusted_writer is not True:
        raise ValueError("trusted-writer opt-in is required")
    folder = Path(folder)
    _check_path(folder)
    if tuple(int(x) for x in torch.__version__.split(".")[:2]) > (2, 3):
        raise RuntimeError("Torch version exceeds nn.ar libtorch 2.3")
    parent, chain = _open_chain(PARENT)
    try:
        fcntl.flock(parent, fcntl.LOCK_EX)
        _rewalk(chain)
        try:
            os.stat(folder.name, dir_fd=parent, follow_symlinks=False)
        except FileNotFoundError:
            pass
        else:
            raise FileExistsError(folder)
        inputs = _verified_inputs()
        source = source_state(folder)
        bank = torch.load(io.BytesIO(inputs[ROOT / "bank.pt"]), map_location="cpu", weights_only=True)
        template = torch.as_tensor(json.loads(inputs[ROOT / "stats.json"])["template"])
        design = json.loads(inputs[REPO / "seawaves/design.json"])
        validate_bank(bank, template)
        model = torch.jit.script(SeaWavesWild(bank, template, 1.7575876641916413, design).eval())
        encoded = io.BytesIO()
        torch.jit.save(model, encoded)
        data = encoded.getvalue()
        validate_serialized(data, 1.7575876641916413)
        if _verified_inputs() != inputs or source_state(folder) != source:
            raise RuntimeError("input or source drift")
        _rewalk(chain)
        child = _reserve(folder, parent)
        try:
            child_id = _identity(child)
            created = {}

            def write(name, content):
                fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                             0o600, dir_fd=child)
                stat = os.fstat(fd)
                created[name] = (stat.st_dev, stat.st_ino)
                with os.fdopen(fd, "wb") as f:
                    if stat.st_mode & 0o077:
                        raise PermissionError("output file is not private")
                    f.write(content)

            def verify_paths():
                _rewalk(chain)
                info = os.stat(folder.name, dir_fd=parent, follow_symlinks=False)
                if (info.st_dev, info.st_ino) != child_id:
                    raise RuntimeError("destination changed during export")
                for name, identity in created.items():
                    info = os.stat(name, dir_fd=child, follow_symlinks=False)
                    if (info.st_dev, info.st_ino) != identity:
                        raise RuntimeError(f"output changed during export: {name}")

            write("seaWaves_wild.ts", data)
            write("ATTRIBUTION.md", (REPO / "seawaves/ATTRIBUTION.md").read_bytes()
                  + b"\nThis model is a separate V2-derived wild-wave derivative.\n")
            if _verified_inputs() != inputs or source_state(folder) != source:
                raise RuntimeError("input or source drift")
            verify_paths()
            manifest = {"inputs": {str(p): hashlib.sha256(b).hexdigest() for p, b in inputs.items()},
                        "source": source, "gain_db": 1.7575876641916413,
                        "candidate_sha256": hashlib.sha256(data).hexdigest(),
                        "torch_version": torch.__version__, "derivative": "V2 wild waves",
                        "trusted_writer_precondition": True}
            write("manifest.json", (json.dumps(manifest, indent=2) + "\n").encode())
            verify_paths()
        except BaseException as error:
            raise RuntimeError(f"export failed; attempted destination {folder}; "
                               f"incomplete output was not removed: {error}") from error
        finally:
            os.close(child)
    finally:
        os.close(parent)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--trusted-writer", action="store_true",
                        help="assert no other writer, including same-UID processes, interferes")
    args = parser.parse_args()
    export(args.output_dir, trusted_writer=args.trusted_writer)
