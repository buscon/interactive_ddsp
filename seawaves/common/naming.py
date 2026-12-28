"""File names shared by all versions."""
from pathlib import Path


def render_path(root, version: str, scenario: str, stem: str) -> Path:
    return Path(root) / version / f"{scenario}__{stem}.wav"
