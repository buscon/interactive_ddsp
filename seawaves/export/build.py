"""Build the nn.ar file of version B.

    CUDA_VISIBLE_DEVICES= ~/data/seawaves_ddsp/venv-export/bin/python -m seawaves.export.build

Writes ``seaWaves.ts``, ``ATTRIBUTION.md`` and ``SHA256SUMS`` to
``data_root()/models``. Must run with torch 2.3 or older: nn.ar reads the file
with its own libtorch 2.3.0. The output gain is the one version B had in the
listening set ``--set``.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

from seawaves.baseline_b.render import VERSION, load_stats
from seawaves.common.config import data_root
from seawaves.common.controls import load_bank
from seawaves.export.nnar import SeaWavesNNAR

NAME = "seaWaves.ts"
LISTENING_SET = "phase1_v3"


def listening_gain_db(name: str = LISTENING_SET) -> float:
    path = data_root() / "listening" / name / "key.json"
    if not path.exists() and name == LISTENING_SET:
        metadata = json.loads(Path(__file__).with_name("baseline_gain.json").read_text())
        if metadata["listening_set"] != name or metadata["version"] != VERSION:
            raise ValueError("baseline gain metadata does not match the requested version")
        return float(metadata["gain_db"])
    key = json.loads(path.read_text())
    return float(key["gain_db"][VERSION])


def build(gain_db: float) -> SeaWavesNNAR:
    return SeaWavesNNAR(load_bank(), load_stats()["template"], gain_db).eval()


def reserve_output_dir(folder: Path) -> None:
    """Atomically claim a previously nonexistent, private output directory."""
    folder.parent.mkdir(parents=True, exist_ok=True)
    folder.mkdir(mode=0o700, exist_ok=False)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--set", default=LISTENING_SET, dest="listening_set")
    p.add_argument("--output-dir", type=Path, default=None,
                   help="new directory for output (default: SEAWAVES_DATA/models)")
    args = p.parse_args(argv)
    if tuple(int(v) for v in torch.__version__.split(".")[:2]) > (2, 3):
        sys.exit(f"torch {torch.__version__} is too new for nn.ar (libtorch 2.3.0)")
    gain_db = listening_gain_db(args.listening_set)
    folder = args.output_dir or (data_root() / "models")
    reserve_output_dir(folder)
    created = []
    try:
        # A file handle keeps the TorchScript archive name independent of the path.
        with (folder / NAME).open("xb") as f:
            created.append(folder / NAME)
            torch.jit.save(torch.jit.script(build(gain_db)), f)
        with (folder / "ATTRIBUTION.md").open("xb") as f:
            created.append(folder / "ATTRIBUTION.md")
            f.write((Path(__file__).resolve().parent.parent / "ATTRIBUTION.md").read_bytes())
        sums = "".join(f"{hashlib.sha256((folder / n).read_bytes()).hexdigest()}  {n}\n"
                       for n in (NAME, "ATTRIBUTION.md"))
        with (folder / "SHA256SUMS").open("x") as f:
            created.append(folder / "SHA256SUMS")
            f.write(sums)
    except BaseException:
        for path in reversed(created):
            try:
                path.unlink(missing_ok=True)
            except OSError as cleanup_error:
                print(f"could not remove incomplete export {path}: {cleanup_error}",
                      file=sys.stderr)
        try:
            folder.rmdir()  # never remove unrelated files
        except OSError:
            pass
        raise
    print(f"{folder / NAME}: {(folder / NAME).stat().st_size} bytes, "
          f"gain {gain_db:.4f} dB\n{sums}", end="")


if __name__ == "__main__":
    main()
