"""The noise overlap-add must be as accurate on a GPU as on the CPU.

``conv_transpose1d`` with an identity kernel is wrong by about 1e-4 with cuDNN
for the training batch (4 crops x 8 voices), which buries quiet targets under a
false noise floor in the training loss.
"""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from polyddsp.model.multivoice import CausalFilteredNoise  # noqa: E402


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_noise_on_gpu_matches_cpu(monkeypatch):
    B, T, hop, bands = 32, 1000, 192, 129
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(B, T, bands, generator=g) + 3.0      # clearly audible
    uniform = torch.rand(B, T, hop, generator=g)
    tail = torch.zeros(B, 2 * (bands - 1) * 2 - hop)
    # the same random numbers on both devices
    monkeypatch.setattr(torch, "rand", lambda *a, device=None, **k: uniform.to(device))
    synth = CausalFilteredNoise(frame_hop=hop, n_bands=bands)
    cpu = synth(logits, tail)
    gpu = synth.cuda()(logits.cuda(), tail.cuda())
    assert cpu[0].abs().max() > 0.1
    for a, b in zip(cpu, gpu):
        assert float((a - b.cpu()).abs().max()) < 2e-6
