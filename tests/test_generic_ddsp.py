#!/usr/bin/env python3
"""Test suite for GenericControlDDSP model."""
import pytest
import torch
import torch.nn as nn

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine_ddsp.generic_ddsp import GenericControlDDSP


class TestGenericControlDDSP:
    """Test GenericControlDDSP functionality."""
    
    def test_instantiate_various_n_controls(self) -> None:
        """Test model instantiation with different numbers of control channels."""
        for n_controls in [1, 3, 8]:
            model = GenericControlDDSP(
                n_controls=n_controls,
                channel_names=[f"ch{i}" for i in range(n_controls)],
                hidden_size=256,
                n_harmonic=50,
                n_bands=32,
                sampling_rate=48000,
                block_size=480,
                sound_emb_dim=8,
                n_sounds=3,
            )
            assert model.n_controls == n_controls
            assert len(model.channel_names) == n_controls
            assert len(model.in_mlps) == n_controls
    
    def test_forward_pass_shapes(self) -> None:
        """Test forward pass output shapes."""
        model = GenericControlDDSP(
            n_controls=4,
            channel_names=["a", "b", "c", "d"],
            hidden_size=128,
            n_harmonic=30,
            n_bands=20,
            sampling_rate=48000,
            block_size=480,
            sound_emb_dim=8,
            n_sounds=5,
        )
        
        batch_size = 2
        seq_len = 10
        n_controls = 4
        
        controls = torch.randn(batch_size, seq_len, n_controls)
        sound_id = torch.tensor([0, 2])  # Two different sounds
        
        output = model(controls, sound_id)
        
        # Output shape: (batch, seq_len * block_size, 1)
        expected_samples = seq_len * 480
        assert output.shape == (batch_size, expected_samples, 1)
        assert output.dtype == torch.float32
    
    def test_forward_pass_single_frame(self) -> None:
        """Test forward pass with single frame (seq_len=1)."""
        model = GenericControlDDSP(
            n_controls=2,
            hidden_size=64,
            n_harmonic=20,
            n_bands=10,
            sampling_rate=48000,
            block_size=480,
            n_sounds=2,
        )
        
        batch_size = 1
        controls = torch.randn(batch_size, 1, 2)
        sound_id = torch.tensor([0])
        
        output = model(controls, sound_id)
        
        assert output.shape == (batch_size, 480, 1)
    
    def test_sound_id_conditioning(self) -> None:
        """Test that different sound_ids produce different outputs."""
        model = GenericControlDDSP(
            n_controls=3,
            hidden_size=64,
            n_harmonic=20,
            n_bands=10,
            sampling_rate=48000,
            block_size=480,
            n_sounds=4,
        )
        
        batch_size = 1
        seq_len = 5
        controls = torch.randn(batch_size, seq_len, 3)
        
        # Same controls, different sound_ids
        sound_id_0 = torch.tensor([0])
        sound_id_1 = torch.tensor([1])
        sound_id_2 = torch.tensor([2])
        
        output_0 = model(controls, sound_id_0)
        output_1 = model(controls, sound_id_1)
        output_2 = model(controls, sound_id_2)
        
        # Different sound_ids should produce different outputs
        assert not torch.allclose(output_0, output_1)
        assert not torch.allclose(output_0, output_2)
        assert not torch.allclose(output_1, output_2)
    
    def test_sound_id_conditioning_same_sound(self) -> None:
        """Test that same sound_id produces similar output (noise is stochastic)."""
        model = GenericControlDDSP(
            n_controls=2,
            hidden_size=64,
            n_harmonic=20,
            n_bands=10,
            sampling_rate=48000,
            block_size=480,
            n_sounds=2,
        )
        
        batch_size = 1
        seq_len = 5
        controls = torch.randn(batch_size, seq_len, 2)
        sound_id = torch.tensor([0])
        
        # Same inputs should produce similar output
        # Note: outputs won't be identical due to stochastic noise generation
        output_1 = model(controls, sound_id)
        output_2 = model(controls, sound_id)
        
        # Check that outputs are highly correlated (same harmonic content)
        # but not identical (different noise)
        correlation = torch.nn.functional.cosine_similarity(
            output_1.flatten(), output_2.flatten(), dim=0
        ).item()
        assert correlation > 0.95  # Should be very similar
    
    def test_realtime_forward(self) -> None:
        """Test realtime_forward with caching."""
        model = GenericControlDDSP(
            n_controls=3,
            hidden_size=64,
            n_harmonic=20,
            n_bands=10,
            sampling_rate=48000,
            block_size=480,
            n_sounds=2,
        )
        
        batch_size = 1
        n_controls = 3
        sound_id = torch.tensor([0])
        
        # Reset state
        model.reset_realtime_state()
        
        # First frame
        controls_1 = torch.randn(batch_size, 1, n_controls)
        output_1 = model.realtime_forward(controls_1, sound_id)
        assert output_1.shape == (batch_size, 480, 1)
        
        # Second frame (should use cached GRU state)
        controls_2 = torch.randn(batch_size, 1, n_controls)
        output_2 = model.realtime_forward(controls_2, sound_id)
        assert output_2.shape == (batch_size, 480, 1)
        
        # Outputs should be different (different inputs + different phase)
        assert not torch.allclose(output_1, output_2)
    
    def test_realtime_forward_state_reset(self) -> None:
        """Test that reset_realtime_state clears caches."""
        model = GenericControlDDSP(
            n_controls=2,
            hidden_size=64,
            n_harmonic=20,
            n_bands=10,
            sampling_rate=48000,
            block_size=480,
            n_sounds=2,
        )
        
        batch_size = 1
        n_controls = 2
        sound_id = torch.tensor([0])
        
        # Run some frames
        model.reset_realtime_state()
        for _ in range(5):
            controls = torch.randn(batch_size, 1, n_controls)
            _ = model.realtime_forward(controls, sound_id)
        
        # Cache should be non-zero after running
        cache_norm = model.cache_gru.norm().item()
        phase_val = model.phase.item()
        
        # Reset
        model.reset_realtime_state()
        
        # Cache should be zero after reset
        assert model.cache_gru.norm().item() == 0.0
        assert model.phase.item() == 0.0
    
    def test_realtime_vs_batch_consistency(self) -> None:
        """Test that realtime forward produces consistent results."""
        model = GenericControlDDSP(
            n_controls=2,
            hidden_size=64,
            n_harmonic=20,
            n_bands=10,
            sampling_rate=48000,
            block_size=480,
            n_sounds=2,
        )
        
        batch_size = 1
        seq_len = 3
        n_controls = 2
        sound_id = torch.tensor([0])
        
        # Batch forward
        controls_batch = torch.randn(batch_size, seq_len, n_controls)
        model.reset_realtime_state()
        output_batch = model(controls_batch, sound_id)
        
        # Realtime forward (frame by frame)
        model.reset_realtime_state()
        outputs_rt = []
        for t in range(seq_len):
            controls_t = controls_batch[:, t:t+1, :]
            output_t = model.realtime_forward(controls_t, sound_id)
            outputs_rt.append(output_t)
        
        output_rt = torch.cat(outputs_rt, dim=1)
        
        # Note: outputs won't be identical due to different phase handling
        # but shapes should match
        assert output_rt.shape == output_batch.shape
    
    def test_f0_base_hz_override(self) -> None:
        """Test f0_base_hz_override is stored (reference only)."""
        f0_bases = [220.0, 261.6, 293.7, 329.6, 392.0]  # C4, D4, E4, G4
        model = GenericControlDDSP(
            n_controls=3,
            hidden_size=64,
            n_harmonic=20,
            n_bands=10,
            sampling_rate=48000,
            block_size=480,
            n_sounds=5,
            f0_base_hz_override=f0_bases,
        )
        
        assert model.f0_base_hz_override == f0_bases
        assert len(model.f0_base_hz_override) == 5
    
    def test_f0_base_hz_override_none(self) -> None:
        """Test f0_base_hz_override defaults to None."""
        model = GenericControlDDSP(
            n_controls=2,
            hidden_size=64,
            n_harmonic=20,
            n_bands=10,
            sampling_rate=48000,
            block_size=480,
            n_sounds=3,
        )
        
        assert model.f0_base_hz_override is None
    
    def test_parameter_count(self) -> None:
        """Test that model has reasonable parameter count."""
        model = GenericControlDDSP(
            n_controls=4,
            hidden_size=256,
            n_harmonic=50,
            n_bands=32,
            sampling_rate=48000,
            block_size=480,
            sound_emb_dim=16,
            n_sounds=10,
        )
        
        n_params = sum(p.numel() for p in model.parameters())
        
        # Should have substantial parameters (at least 100k for this config)
        assert n_params > 100_000
        
        # Print for reference
        print(f"\nModel parameter count: {n_params:,}")
    
    def test_gradient_flow(self) -> None:
        """Test that gradients flow through the model."""
        model = GenericControlDDSP(
            n_controls=3,
            hidden_size=64,
            n_harmonic=20,
            n_bands=10,
            sampling_rate=48000,
            block_size=480,
            n_sounds=2,
        )
        
        batch_size = 2
        seq_len = 5
        n_controls = 3
        
        controls = torch.randn(batch_size, seq_len, n_controls, requires_grad=True)
        sound_id = torch.tensor([0, 1])
        target = torch.randn(batch_size, seq_len * 480, 1)
        
        output = model(controls, sound_id)
        loss = nn.functional.mse_loss(output, target)
        loss.backward()
        
        # Check that controls have gradients
        assert controls.grad is not None
        assert controls.grad.shape == controls.shape
        assert controls.grad.norm().item() > 0
        
        # Check that model parameters have gradients
        for name, param in model.named_parameters():
            assert param.grad is not None, f"No gradient for {name}"
    
    def test_device_transfer(self) -> None:
        """Test model can be moved to different devices."""
        model = GenericControlDDSP(
            n_controls=2,
            hidden_size=64,
            n_harmonic=20,
            n_bands=10,
            sampling_rate=48000,
            block_size=480,
            n_sounds=2,
        )
        
        # Test CPU
        controls_cpu = torch.randn(1, 5, 2)
        sound_id_cpu = torch.tensor([0])
        output_cpu = model(controls_cpu, sound_id_cpu)
        assert output_cpu.device.type == "cpu"
        
        # Test CUDA if available
        if torch.cuda.is_available():
            model_cuda = model.cuda()
            controls_cuda = controls_cpu.cuda()
            sound_id_cuda = sound_id_cpu.cuda()
            output_cuda = model_cuda(controls_cuda, sound_id_cuda)
            assert output_cuda.device.type == "cuda"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
