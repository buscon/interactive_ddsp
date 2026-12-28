"""Repeatable white noise computed from (seed, stream, sample index).

There is no generator state, so the noise does not depend on the block size and
playback can start anywhere. All products stay below 2**63, so Python,
TorchScript and every libtorch give the same numbers.
"""
import torch

BACKGROUND, WAVES = 1, 2        # streams


def mix_int(x: int) -> int:
    """32-bit integer hash (a bijection on 0..2**32-1)."""
    x = ((x ^ (x >> 16)) * 73244475) & 4294967295
    x = ((x ^ (x >> 16)) * 73244475) & 4294967295
    return x ^ (x >> 16)


def mix(x: torch.Tensor) -> torch.Tensor:
    """:func:`mix_int` for int64 tensors holding 32-bit values."""
    x = ((x ^ (x >> 16)) * 73244475) & 4294967295
    x = ((x ^ (x >> 16)) * 73244475) & 4294967295
    return x ^ (x >> 16)


def hash_noise(seed: int, stream: int, start: int, n: int,
               device: torch.device) -> torch.Tensor:
    """(n,) float32 uniform noise in [-1, 1) for samples start..start+n-1."""
    a = mix_int((mix_int(seed & 4294967295) + stream * 40503) & 4294967295)
    b = mix_int(a ^ 1779033703)
    i = torch.arange(n, dtype=torch.long, device=device) + start
    # two rounds with different keys: with one round, two seeds would give the
    # same samples in another order
    x = mix((i & 4294967295) ^ a)
    x = mix((x + (i >> 32) * 2654435 + b) & 4294967295)
    return (x >> 8).float() * (1.0 / 8388608.0) - 1.0       # 24 bits: exact in float32
