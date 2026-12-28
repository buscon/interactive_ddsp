"""Fixed numbers, folders and design values (see seawaves/SPEC.md)."""
import json
import os
from pathlib import Path

SR = 48000
HOP = 192                                       # samples per control frame
FPS = SR / HOP                                  # 250 frames/s
BAND_EDGES_HZ = (40.0, 200.0, 1000.0, 4000.0, 24000.0)
N_COND = 4                                      # conditioning bands
N_CTRL = 96                                     # synth control bands
SOURCE_STEMS = ("Beach.1", "Beach.2", "Beach.3", "Beach.4", "Beach.5", "Beach.7")
VAL_STEM = "Beach.6"


def data_root() -> Path:
    """Folder for banks, renders and checkpoints (never in git)."""
    return Path(os.environ.get("SEAWAVES_DATA", "~/data/seawaves_ddsp")).expanduser()


def raw_path(stem: str) -> Path:
    """Path of a recording. Raises for anything but the source and validation
    recordings, so that the held-out one cannot be opened by accident."""
    if stem not in SOURCE_STEMS and stem != VAL_STEM:
        raise ValueError(f"{stem!r} is not a recording this project may open")
    root = Path(os.environ.get("SEAWAVES_RAW", "~/data/seawaves_rave/extracted"))
    return root.expanduser() / f"{stem}.flac"


def load_design() -> dict:
    """The designed (not measured) values in seawaves/design.json."""
    path = Path(__file__).resolve().parent.parent / "design.json"
    return json.loads(path.read_text())
