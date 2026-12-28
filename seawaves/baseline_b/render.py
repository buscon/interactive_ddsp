"""Render version B.

``python -m seawaves.baseline_b.render --mode reconstruction|interactive [--seed N]``

The synth controls are the only thing that is particular to B: four band levels
per frame and the fixed template give the 96 mags (``LevelsToMags``). Levels,
synth, mapper and scenarios are the shared ones.

Timing: level frame k drives noise frame k, the same convention as
``analyse``. No output is shifted and nothing is read ahead of that frame. The
synth filters are minimum phase, so there is no delay to remove. What remains is
the 80 ms smoothing that is part of the conditioning itself.

Levels: every file is in the units of the bank (``gain_db`` applied). Nothing is
normalised here; the listening sets apply one gain per version.
"""
import argparse
import json
import os

import numpy as np
import soundfile as sf
import torch

from seawaves.common.audio import highpass, load_mono
from seawaves.common.bands import band_levels
from seawaves.common.config import HOP, SR, VAL_STEM, data_root, raw_path
from seawaves.common.controls import SeaControlMapper, load_bank, to_frames
from seawaves.common.naming import render_path
from seawaves.common.scenarios import SCENARIOS, controls
from seawaves.common.synth import TAIL, LevelsToMags, SeaNoiseSynth

VERSION = "B_noise"
RECON_VERSION = "B_noise_recon"
REALISM = "00_realism"
REALISM_S = 30
CHUNK = 2000                    # frames (8 s) synthesised at a time
SILENT_DB = -119.9              # the mapper reports "no wave" as -120 dB

# independent noise sequences for one seed
NOISE_BACKGROUND, NOISE_WAVES, NOISE_RECON = 0, 1, 2


def noise(seed: int, stream: int, n: int) -> torch.Tensor:
    """(1, n) uniform noise in [-1, 1), repeatable for (seed, stream)."""
    u = np.random.default_rng([seed, stream]).random(n, dtype=np.float32)
    u *= 2.0
    u -= 1.0
    return torch.from_numpy(u)[None]


class Voice:
    """Band levels and noise -> audio, with the dataset template."""

    def __init__(self, template):
        self.to_mags = LevelsToMags(torch.tensor(template, dtype=torch.float32))
        self.synth = SeaNoiseSynth()

    @torch.no_grad()
    def __call__(self, levels_db: torch.Tensor, excitation: torch.Tensor,
                 chunk: int = CHUNK) -> np.ndarray:
        """levels (1, T, 4) dB, noise (1, T*HOP) -> float32 audio (T*HOP,)."""
        T = levels_db.shape[1]
        out = np.empty(T * HOP, dtype=np.float32)
        tail = self.synth.initial_tail(1)
        for a in range(0, T, chunk):
            b = min(a + chunk, T)
            y, tail = self.synth(self.to_mags(levels_db[:, a:b]),
                                 excitation[:, a * HOP:b * HOP], tail)
            out[a * HOP:b * HOP] = y[0].numpy()
        return out


def silent_samples(wave_db: torch.Tensor) -> np.ndarray:
    """(T*HOP,) True where no wave plays and the filter ringing of the last one
    is over. There the waves stem is exact silence, as it is in the recordings
    version; otherwise the faint floor noise would tell the two apart."""
    playing = (wave_db[0] > SILENT_DB).any(dim=1).numpy()
    ringing = -(-TAIL // HOP)                           # whole frames, rounded up
    active = np.convolve(playing, np.ones(ringing + 1))[:len(playing)] > 0
    return np.repeat(~active, HOP)


def load_stats() -> dict:
    return json.loads((data_root() / "stats.json").read_text())


def write(path, x: np.ndarray) -> None:
    """Mono float32 wav, written whole or not at all."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    sf.write(str(tmp), x, SR, subtype="FLOAT", format="WAV")
    os.replace(tmp, path)


def reference_audio(gain_db: float) -> np.ndarray:
    """The validation recording with the shared high-pass and dataset gain."""
    x = highpass(load_mono(raw_path(VAL_STEM)))
    return x * np.float32(10.0 ** (gain_db / 20.0))


def reconstruct(seed: int) -> None:
    stats = load_stats()
    reference = reference_audio(stats["gain_db"])
    n = len(reference)
    T = -(-n // HOP)                                    # whole frames
    padded = torch.from_numpy(np.pad(reference, (0, T * HOP - n)))[None]
    with torch.no_grad():
        levels = band_levels(padded)
    audio = Voice(stats["template"])(levels, noise(seed, NOISE_RECON, T * HOP))[:n]
    folder = data_root() / "renders" / RECON_VERSION
    write(folder / "reference.wav", reference)
    write(folder / f"seed{seed}.wav", audio)


def play(mapper: SeaControlMapper, voice: Voice, sensor: np.ndarray,
         gate: np.ndarray, seed: int) -> dict:
    """48 kHz controls -> {stem: audio}. ``mix`` is the sum of the two stems."""
    n = len(gate)
    T = -(-n // HOP)
    pad = (0, T * HOP - n)
    s, g = to_frames(torch.from_numpy(np.pad(sensor, pad, mode="edge"))[None],
                     torch.from_numpy(np.pad(gate, pad, mode="edge"))[None])
    with torch.no_grad():
        background_db, wave_db, _ = mapper(s, g, mapper.initial_state(1, seed))
    background = voice(background_db, noise(seed, NOISE_BACKGROUND, T * HOP))[:n]
    waves = voice(wave_db, noise(seed, NOISE_WAVES, T * HOP))
    waves[silent_samples(wave_db)] = 0.0
    waves = waves[:n]
    return {"mix": background + waves, "background": background, "waves": waves}


def interactive(seed: int) -> None:
    mapper = SeaControlMapper(load_bank())
    voice = Voice(load_stats()["template"])
    root = data_root() / "renders"
    for name in SCENARIOS:
        sensor, gate = controls(name)
        for stem, x in play(mapper, voice, sensor, gate, seed).items():
            write(render_path(root, VERSION, name, stem), x)
    n = REALISM_S * SR
    stems = play(mapper, voice, np.ones(n, dtype=np.float32),
                 np.zeros(n, dtype=np.float32), seed)
    write(render_path(root, VERSION, REALISM, "mix"), stems["mix"])


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Render version B (shaped noise).")
    parser.add_argument("--mode", required=True,
                        choices=("reconstruction", "interactive"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if args.seed < 0:
        parser.error("--seed must not be negative")
    (reconstruct if args.mode == "reconstruction" else interactive)(args.seed)


if __name__ == "__main__":
    main()
