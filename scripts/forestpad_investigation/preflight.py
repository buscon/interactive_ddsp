"""One-shot CPU compatibility check. Requires external isolation; see 02-preflight.md."""
import argparse
from collections import OrderedDict
from functools import partial
import hashlib
import inspect
import io
from pathlib import Path
import sys
from types import ModuleType

import torch
import yaml


CHECKPOINTS = {
    "best.pt": "dab3f490f90e85e908265f4f2daa7017bb228a635c3feaf04edac433f65bf9d8",
    "ckpt_014000.pt": "9167bab2fe93c42787693f9db915a4b8e63b0822945b4162466aa3d12a5b35d6",
}
# Import closure in dependency order, from ced920c27a216a8ec467f98122bf6563a33102dd.
SOURCE = {
    "polyddsp/__init__.py": "c16c17eaa9a54b1ed3c9209fada53e418a2841e37929ffe9590eb9f8278716e8",
    "polyddsp/model/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "polyddsp/losses.py": "cd09bae863f9f380f70cdd1d4f906a375941678ff5afc01ed87b03a35c268dbe",
    "polyddsp/model/decoder.py": "0fa9a164289c7c3429c11eaaa7df638b2d63d7133c294dc0edf378f7cd71e088",
    "polyddsp/model/noise.py": "739294c3dc62e7feb14128197fe1c7dee77744b1f63ead08a30ab78dc984c387",
    "polyddsp/model/sentire_envelope.py": "93d92292292da74139e7f8533ee4fbb319016bcddc992eb04d8b10499ad34a16",
    "polyddsp/model/multivoice.py": "c884bd89a7977dd739cf58f2079033168512f248deb2f2bf89083bf458fb1c06",
}
CONFIG = "configs/multivoice/forestPad.yaml"
CONFIG_HASH = "546685396cc0fa18b4e1ee3dfbdaaa9e81a0a36480c388ea82b0e00d9b0c7b01"
MODEL = dict(sr=48000, frame_hop=192, n_voices=14, n_continuous=8, n_harmonics=8,
             noise_bands=129, voice_embedding_dim=8, z_dim=16, gru_hidden=256,
             mlp_hidden=256, mlp_layers=3)


def verified(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch: {path}")
    return data


def historical_factory(root):
    if any(name.split(".")[0] == "polyddsp" for name in sys.modules):
        raise ValueError("preloaded polyddsp")
    sources = {path: verified(root / path, digest) for path, digest in SOURCE.items()}
    config = yaml.safe_load(verified(root / CONFIG, CONFIG_HASH))
    if config["name"] != "forestPad" or config["model"] != MODEL:
        raise ValueError("unexpected historical config")

    # Execute only the verified bytes, never search the supplied tree or use its pyc.
    for path, data in sources.items():
        name = path.removesuffix(".py").removesuffix("/__init__").replace("/", ".")
        module = ModuleType(name)
        module.__file__ = str(root / path)
        if path.endswith("/__init__.py"):
            module.__path__ = []
        sys.modules[name] = module
        exec(compile(data, module.__file__, "exec"), module.__dict__)

    target = "polyddsp.model.multivoice"
    cls = sys.modules[target].SentireMultiVoiceDDSP
    params = inspect.signature(cls).parameters
    if (cls.__module__ != target or params["envelope_name"].default != "forestPad"
            or params["use_noise"].default is not True):
        raise ValueError("unexpected model import or defaults")
    return partial(cls, **MODEL)


def validate(state):
    if type(state) not in (dict, OrderedDict) or not state:
        raise ValueError("expected nonempty state dict")
    for key, tensor in state.items():
        if (type(key) is not str or type(tensor) is not torch.Tensor
                or tensor.device.type != "cpu" or tensor.layout != torch.strided
                or tensor.is_nested or tensor.is_quantized or tensor.is_conj()
                or tensor.is_neg()):
            raise ValueError("expected string keys and plain strided CPU tensors")


def compare(left, right, *, values=True):
    validate(left)
    validate(right)
    if left.keys() != right.keys():
        raise ValueError("state keys differ")
    for key, a in left.items():
        b = right[key]
        if (a.shape, a.dtype, a.layout) != (b.shape, b.dtype, b.layout):
            raise ValueError(f"shape/dtype/layout mismatch: {key}")
        if values and not torch.equal(a.contiguous().reshape(-1).view(torch.uint8),
                                      b.contiguous().reshape(-1).view(torch.uint8)):
            raise ValueError(f"tensor bytes differ: {key}")


def strict_load(model, state):
    for module in model.modules():
        for method in ("load_state_dict", "_load_from_state_dict", "state_dict",
                       "_save_to_state_dict", "get_extra_state", "set_extra_state"):
            if (method in vars(module)
                    or getattr(type(module), method) is not getattr(torch.nn.Module, method)):
                raise ValueError(f"state method override: {method}")
        if (module._load_state_dict_pre_hooks or module._load_state_dict_post_hooks
                or module._state_dict_pre_hooks or module._state_dict_hooks):
            raise ValueError("state hook registered")
    compare(model.state_dict(), state, values=False)
    # Discard any mapping attributes (e.g. _metadata); keep reference data independent.
    result = model.load_state_dict({k: v.clone() for k, v in state.items()}, strict=True)
    if result.missing_keys or result.unexpected_keys:
        raise ValueError("strict load reported incompatible keys")
    compare(model.state_dict(), state)


def check_pair(run, factory):
    blobs = [verified(run / name, digest) for name, digest in CHECKPOINTS.items()]
    states = []
    for blob in blobs:
        if torch.serialization.get_safe_globals():
            raise ValueError("nonempty safe globals")
        state = torch.load(io.BytesIO(blob), weights_only=True, map_location="cpu")
        validate(state)
        states.append(state)
    compare(*states)
    for state in states:
        strict_load(factory(), state)
    return len(states[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    if not sys.flags.isolated or torch.version.cuda or torch.version.hip:
        parser.error("requires python -I and CPU-only PyTorch")
    with torch.device("cpu"):
        count = check_pair(args.run, historical_factory(args.source))
    print(f"Strict CPU loads and bitwise comparisons passed: {count} tensors each")


if __name__ == "__main__":
    main()
