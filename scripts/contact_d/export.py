#!/usr/bin/env python3
"""Export a 3-channel Contact D checkpoint as TorchScript for nn.ar (nn~ ABI).

`ContactModel` itself is traced for one 480-sample frame (weights and DSP code are
not re-implemented) and wrapped in a small scripted adapter, `LiveContact`:

- `forward`: [1, 3, N] audio-rate inputs `proximity, valid, gong` -> [1, 1, N], any N.
- Frame k starts at sample 480k after a reset. It uses proximity and valid at that
  sample, and gong = 1 if a rising edge through 0.5 occurred after the previous frame
  start, up to and including that sample. A pulse at sample s therefore sounds from
  frame ceil(s / 480), as in INTERFACE.md section 3; one sample is enough, and a
  held gate still strikes only once.
- The frame is rendered when its first sample arrives, so the adapter itself adds no
  latency. nn.ar's own buffering does (docs/contact_d/live.md).
- Attribute `reset` (int): every time it is set, the next buffer starts a new take.
- Noise is a hash of the sample number (`frame_noise`), not the global torch RNG:
  reproducible, independent of buffer size, and restarted by a reset.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import warnings

import torch
from torch import nn

sys.path.append(str(Path(__file__).resolve().parent))
from model import BLOCK, SAMPLE_RATE, ContactModel  # noqa: E402

STATE = ("frame", "recent", "held", "smooth", "pulse", "hidden", "decay", "levels", "noise")


def frame_noise(frame: torch.Tensor, seed: int) -> torch.Tensor:
    """Uniform noise in [-1, 1) for frames `[T]` (int64): float32 `[1, T*480]` (splitmix64)."""
    z = (frame[:, None] * 480 + torch.arange(480) + 1).flatten()
    z = (z + seed * 4294967296) * -7046029254386353131
    z = (z ^ ((z >> 30) & 0x3FFFFFFFF)) * -4658895280553007687
    z = (z ^ ((z >> 27) & 0x1FFFFFFFFF)) * -7723592293110705685
    z = z ^ ((z >> 31) & 0x1FFFFFFFF)
    return ((z & 0xFFFFFF).float() / 8388608.0 - 1.0)[None]


class Step(nn.Module):
    """One frame of `ContactModel` with the state as a flat tensor list (for tracing)."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, controls, noise, *state):
        audio, new = self.model(controls, noise, dict(zip(STATE, state)))
        return (audio, *(new[k] for k in STATE))


class LiveContact(nn.Module):
    def __init__(self, model, seed: int = 0):
        super().__init__()
        if model.config["n_controls"] != 3:
            raise ValueError("only the 3-channel model can be exported")
        model = model.cpu().eval().requires_grad_(False)
        state = model.initial_state(1, torch.device("cpu"))
        if tuple(state) != STATE:
            raise ValueError(f"model state changed: {tuple(state)}")
        example = (torch.zeros(1, 1, 3), torch.zeros(1, BLOCK), *state.values())
        with warnings.catch_warnings():  # shape checks and constants are fixed for one frame
            warnings.simplefilter("ignore")
            self.step = torch.jit.trace(Step(model), example)
        for name, value in state.items():
            self.register_buffer("s_" + name, value.clone())
            self.register_buffer("i_" + name, value.clone())
        self.register_buffer("audio", torch.zeros(BLOCK))
        self.register_buffer("forward_params", torch.tensor([3, 1, 1, 1]))
        self.register_buffer("reset_params", torch.tensor([1]))  # one int
        self.sr: int = SAMPLE_RATE
        self.seed: int = seed
        self.reset_value: int = 0
        self.reset_pending: bool = False
        self.position: int = BLOCK    # samples of `audio` already played
        self.gong_high: bool = False  # last gong sample seen
        self.strike: bool = False     # edge waiting for the next frame start

    @torch.jit.export
    def get_methods(self):
        return ["forward"]

    @torch.jit.export
    def get_attributes(self):
        return ["reset"]

    @torch.jit.export
    def get_reset(self) -> int:
        return self.reset_value

    @torch.jit.export
    def set_reset(self, value: int) -> int:
        self.reset_value = value
        self.reset_pending = True
        return 0

    def restart(self):
        # New tensors, never in-place: nn.ar runs forward in inference mode.
        self.s_frame, self.s_recent = self.i_frame.clone(), self.i_recent.clone()
        self.s_held, self.s_smooth = self.i_held.clone(), self.i_smooth.clone()
        self.s_pulse, self.s_hidden = self.i_pulse.clone(), self.i_hidden.clone()
        self.s_decay, self.s_levels = self.i_decay.clone(), self.i_levels.clone()
        self.s_noise = self.i_noise.clone()
        self.position = 480
        self.gong_high = False
        self.strike = False
        self.reset_pending = False

    def render(self, proximity: float, valid: bool, strike: bool):
        ok = 1.0 if valid else 0.0
        controls = torch.tensor([[[proximity * ok, ok, 1.0 if strike else 0.0]]],
                                dtype=torch.float32)
        (audio, self.s_frame, self.s_recent, self.s_held, self.s_smooth, self.s_pulse,
         self.s_hidden, self.s_decay, self.s_levels, self.s_noise) = self.step(
            controls, frame_noise(self.s_frame, self.seed),
            self.s_frame, self.s_recent, self.s_held, self.s_smooth, self.s_pulse,
            self.s_hidden, self.s_decay, self.s_levels, self.s_noise)
        self.audio = audio[0]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 3 or x.shape[0] != 1 or x.shape[1] != 3:
            raise ValueError("expected [1, 3, N]: one voice, inputs proximity, valid, gong")
        if self.reset_pending:
            self.restart()
        n = x.shape[2]
        # A NaN would stay in the recurrent state for ever.
        x = torch.nan_to_num(x[0], 0.0, 1.0, 0.0).clamp(0.0, 1.0)
        high = x[2] > 0.5
        edges: list[int] = torch.nonzero(
            high[1:] & ~high[:-1]).flatten().add(1).tolist()
        if n > 0:
            if bool(high[0]) and not self.gong_high:
                edges = [0] + edges
            self.gong_high = bool(high[n - 1])
        out: list[torch.Tensor] = []
        i, e = 0, 0
        while i < n:
            if self.position == 480:
                while e < len(edges) and edges[e] <= i:
                    self.strike = True
                    e += 1
                self.render(float(x[0, i]), bool(x[1, i] > 0.5), self.strike)
                self.strike = False
                self.position = 0
            count = min(n - i, 480 - self.position)
            out.append(self.audio[self.position:self.position + count])
            i += count
            self.position += count
        if e < len(edges):
            self.strike = True
        return torch.cat(out)[None, None]


def load_model(path):
    """Return (model, checkpoint metadata, sha256)."""
    data = Path(path).read_bytes()
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("schema") != "contact_d_ckpt_v1" or checkpoint.get("variant") != "3ch":
        raise ValueError("need a contact_d_ckpt_v1 checkpoint of variant 3ch")
    if list(checkpoint["control_names"]) != ["proximity", "valid", "gong"]:
        raise ValueError("unexpected control order")
    model = ContactModel(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["state_dict"])
    return model, checkpoint, hashlib.sha256(data).hexdigest()


def as_signals(controls):
    """Control frames `[T, 3]` -> sample-and-hold inputs `[1, 3, T*480]` (gong: one sample)."""
    x = controls.repeat_interleave(BLOCK, 0).T.clone()
    x[2] = 0
    x[2, ::BLOCK] = controls[:, 2]
    return x[None]


def eager(model, controls, seed=0):
    """Offline `ContactModel` output `[T*480]` with the noise of the export."""
    with torch.no_grad():
        return model(controls[None], frame_noise(torch.arange(len(controls)), seed))[0][0]


def stream(live, x, sizes):
    """Feed `x [1, 3, N]` in buffers of the given sizes (cycled), as a host would."""
    out, i, k = [], 0, 0
    with torch.inference_mode():
        while i < x.shape[2]:
            n = sizes[k % len(sizes)]
            out.append(live(x[:, :, i:i + n])[0, 0])
            i, k = i + n, k + 1
    return torch.cat(out)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="new .ts file, outside the repository")
    p.add_argument("--seed", type=int, default=0, help="noise seed")
    args = p.parse_args(argv)
    out = args.out.resolve()
    if out.is_relative_to(Path(__file__).resolve().parents[2]):
        p.error("--out must be outside the repository")
    if out.suffix != ".ts" or out.exists() or out.with_suffix(".json").exists():
        p.error("--out must be a .ts file that does not exist yet")
    model, checkpoint, digest = load_model(args.checkpoint)
    live = torch.jit.script(LiveContact(model, args.seed))
    out.parent.mkdir(parents=True, exist_ok=True)
    live.save(str(out))
    info = dict(schema="contact_d_nnar_v1", checkpoint_sha256=digest, step=checkpoint["step"],
                train_git_commit=checkpoint["git_commit"], noise_seed=args.seed,
                torch=torch.__version__, sample_rate=SAMPLE_RATE, frame=BLOCK,
                inputs=checkpoint["control_names"], attributes=["reset"],
                ts_sha256=hashlib.sha256(out.read_bytes()).hexdigest())
    out.with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
