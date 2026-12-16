"""The four Sentire sounds. Keys are the ``envelope_name`` of the model config."""
from polyddsp.model.sounds.base import SoundSpec
from polyddsp.model.sounds.forest_pad import ForestPad
from polyddsp.model.sounds.harmonic_swarm import HarmonicSwarm
from polyddsp.model.sounds.moss_and_mist import MossAndMist
from polyddsp.model.sounds.whispering_canopy import WhisperingCanopy

SOUNDS = {
    "forestPad": ForestPad,
    "whisperingCanopy": WhisperingCanopy,
    "mossAndMist": MossAndMist,
    "harmonicSwarm": HarmonicSwarm,
}


def make_sound(name: str) -> SoundSpec:
    if name not in SOUNDS:
        raise KeyError(f"unknown sound {name!r}; one of {sorted(SOUNDS)}")
    return SOUNDS[name]()
