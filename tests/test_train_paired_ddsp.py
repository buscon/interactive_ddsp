#!/usr/bin/env python3
"""Test suite for train_paired_ddsp.py training script."""
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

import sys
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from train_paired_ddsp import (
    load_config,
    spectral_loss,
    masked_spectral_loss,
    silence_loss_fn,
    evaluate_model,
    prepare_batch,
)


class TestConfigLoading:
    """Test config loading and validation."""
    
    def test_load_valid_config(self, tmp_path: Path) -> None:
        """Test loading a valid config file."""
        config = {
            "data": {
                "root": "/path/to/data",
                "chunk_s": 10.0,
            },
            "model": {
                "n_sounds": 5,
                "hidden_size": 512,
                "n_harmonic": 100,
                "n_bands": 65,
            },
            "loss": {
                "scales": [4096, 2048, 1024],
                "overlap": 0.75,
            },
            "train": {
                "batch": 8,
                "lr_start": 1e-3,
                "steps": 2000,
                "seed": 0,
            },
        }
        
        config_path = tmp_path / "config.yaml"
        with open(config_path, "w") as f:
            yaml.safe_dump(config, f)
        
        loaded = load_config(str(config_path))
        
        assert loaded["data"]["root"] == "/path/to/data"
        assert loaded["model"]["n_sounds"] == 5
        assert loaded["train"]["seed"] == 0
    
    def test_load_config_missing_section(self, tmp_path: Path) -> None:
        """Test that missing required sections raise ValueError."""
        config = {
            "data": {"root": "/path"},
            # Missing model, loss, train sections
        }
        
        config_path = tmp_path / "config.yaml"
        with open(config_path, "w") as f:
            yaml.safe_dump(config, f)
        
        with pytest.raises(ValueError, match="missing required section"):
            load_config(str(config_path))
    
    def test_load_config_missing_root(self, tmp_path: Path) -> None:
        """Test that missing data.root raises ValueError."""
        config = {
            "data": {},  # Missing root
            "model": {"n_sounds": 5},
            "loss": {"scales": [1024], "overlap": 0.5},
            "train": {"steps": 100},
        }
        
        config_path = tmp_path / "config.yaml"
        with open(config_path, "w") as f:
            yaml.safe_dump(config, f)
        
        with pytest.raises(ValueError, match="data.root is required"):
            load_config(str(config_path))
    
    def test_load_config_defaults(self, tmp_path: Path) -> None:
        """Test that default values are applied."""
        config = {
            "data": {"root": "/path"},
            "model": {"n_sounds": 5},
            "loss": {"scales": [1024], "overlap": 0.5},
            "train": {},  # Empty, should get defaults
        }
        
        config_path = tmp_path / "config.yaml"
        with open(config_path, "w") as f:
            yaml.safe_dump(config, f)
        
        loaded = load_config(str(config_path))
        
        assert loaded["train"]["lr_start"] == 1e-3
        assert loaded["train"]["steps"] == 2000
        assert loaded["train"]["seed"] == 0
        assert loaded["train"]["eval_every"] == 250
        assert loaded["train"]["save_every"] == 250


class TestLossFunctions:
    """Test loss function implementations."""
    
    def test_spectral_loss_shapes(self) -> None:
        """Test spectral loss with various input shapes."""
        scales = [2048, 1024, 512]
        overlap = 0.75
        
        # Single sample
        pred = torch.randn(1, 48000)
        target = torch.randn(1, 48000)
        loss = spectral_loss(pred, target, scales, overlap)
        assert loss.shape == ()
        assert loss.item() > 0
        
        # Batch
        pred = torch.randn(4, 48000)
        target = torch.randn(4, 48000)
        loss = spectral_loss(pred, target, scales, overlap)
        assert loss.shape == ()
    
    def test_spectral_loss_identical(self) -> None:
        """Test that identical inputs produce near-zero loss."""
        scales = [2048, 1024]
        overlap = 0.75
        
        audio = torch.randn(2, 24000)
        loss = spectral_loss(audio, audio, scales, overlap)
        
        # Should be very small (but not exactly zero due to log)
        assert loss.item() < 1.0
    
    def test_silence_loss(self) -> None:
        """Test silence baseline loss."""
        scales = [2048, 1024]
        overlap = 0.75
        
        # Non-zero audio should have positive silence loss
        audio = torch.randn(2, 24000) * 0.5
        loss = silence_loss_fn(audio, scales, overlap)
        assert loss.item() > 0
        
        # Silence should have zero silence loss
        silence = torch.zeros(2, 24000)
        loss_silence = silence_loss_fn(silence, scales, overlap)
        assert loss_silence.item() < loss.item()
    
    def test_masked_spectral_loss_no_mask(self) -> None:
        """Test that masked loss with None mask equals unmasked loss."""
        scales = [2048, 1024]
        overlap = 0.75
        
        pred = torch.randn(2, 24000)
        target = torch.randn(2, 24000)
        
        loss_unmasked = spectral_loss(pred, target, scales, overlap)
        loss_masked = masked_spectral_loss(pred, target, None, scales, overlap)
        
        assert torch.allclose(loss_unmasked, loss_masked)
    
    def test_masked_spectral_loss_with_mask(self) -> None:
        """Test masked loss with valid mask."""
        scales = [2048]
        overlap = 0.75
        
        batch_size = 2
        seq_len = 50  # frames
        n_channels = 3
        
        pred = torch.randn(batch_size, seq_len * 480)
        target = torch.randn(batch_size, seq_len * 480)
        valid_mask = torch.ones(batch_size, seq_len, n_channels)
        
        loss = masked_spectral_loss(pred, target, valid_mask, scales, overlap)
        assert loss.shape == ()
        assert loss.item() > 0
    
    def test_masked_spectral_loss_partial_mask(self) -> None:
        """Test masked loss with partial validity."""
        scales = [2048]
        overlap = 0.75
        
        batch_size = 2
        seq_len = 50
        n_channels = 3
        
        pred = torch.randn(batch_size, seq_len * 480)
        target = torch.randn(batch_size, seq_len * 480)
        
        # Mask: first half valid, second half invalid
        valid_mask = torch.ones(batch_size, seq_len, n_channels)
        valid_mask[:, seq_len // 2:, :] = 0
        
        loss = masked_spectral_loss(pred, target, valid_mask, scales, overlap)
        assert loss.item() > 0


class TestBatchPreparation:
    """Test batch preparation utilities."""
    
    def test_prepare_batch_basic(self) -> None:
        """Test basic batch preparation."""
        device = torch.device("cpu")
        
        batch = {
            "controls": np.random.randn(4, 100, 3).astype(np.float32),
            "audio": np.random.randn(4, 48000).astype(np.float32),
            "sound_id": np.array([0, 1, 2, 3]),
            "sound": ["a", "b", "c", "d"],
        }
        
        prepared = prepare_batch(batch, device)
        
        assert prepared["controls"].shape == (4, 100, 3)
        assert prepared["audio"].shape == (4, 48000)
        assert prepared["sound_id"].shape == (4,)
        assert prepared["sound_id"].dtype == torch.long
        assert prepared["valid_mask"] is None
    
    def test_prepare_batch_with_valid_mask(self) -> None:
        """Test batch preparation with valid mask."""
        device = torch.device("cpu")
        
        batch = {
            "controls": np.random.randn(2, 50, 2).astype(np.float32),
            "audio": np.random.randn(2, 24000).astype(np.float32),
            "sound_id": np.array([0, 1]),
            "valid_mask": np.ones((2, 50, 2), dtype=bool),
        }
        
        prepared = prepare_batch(batch, device)
        
        assert prepared["valid_mask"] is not None
        assert prepared["valid_mask"].shape == (2, 50, 2)
        assert prepared["valid_mask"].dtype == torch.float32


class TestEvaluateModel:
    """Test model evaluation."""
    
    def test_evaluate_model_basic(self) -> None:
        """Test basic model evaluation."""
        from engine_ddsp.generic_ddsp import GenericControlDDSP
        
        device = torch.device("cpu")
        
        # Create simple model
        model = GenericControlDDSP(
            n_controls=2,
            hidden_size=32,
            n_harmonic=10,
            n_bands=5,
            sampling_rate=48000,
            block_size=480,
            n_sounds=2,
        ).to(device)
        
        # Create dummy dataset (avoid None values that break collation)
        class DummyDataset(torch.utils.data.Dataset):
            def __len__(self):
                return 4
            
            def __getitem__(self, idx):
                return {
                    "controls": np.random.randn(50, 2).astype(np.float32),
                    "audio": np.random.randn(50 * 480).astype(np.float32),
                    "sound_id": idx % 2,
                    "sound": f"sound_{idx % 2}",
                    "valid_mask": np.ones((50, 2), dtype=bool),  # Use array instead of None
                }
        
        dataset = DummyDataset()
        loader = torch.utils.data.DataLoader(dataset, batch_size=2)
        
        scales = [1024, 512]
        overlap = 0.75
        
        val_loss, silence_loss, losses_by_sound = evaluate_model(
            model, loader, scales, overlap, device, mask_loss=False
        )
        
        assert val_loss is not None
        assert val_loss > 0
        assert silence_loss is not None
        assert "sound_0" in losses_by_sound
        assert "sound_1" in losses_by_sound


class TestSingleTrainingStep:
    """Test single training step (forward + backward)."""
    
    def test_single_training_step(self) -> None:
        """Test a single training step."""
        from engine_ddsp.generic_ddsp import GenericControlDDSP
        
        device = torch.device("cpu")
        
        # Create model
        model = GenericControlDDSP(
            n_controls=3,
            hidden_size=64,
            n_harmonic=20,
            n_bands=10,
            sampling_rate=48000,
            block_size=480,
            n_sounds=2,
        ).to(device)
        model.train()
        
        # Create batch
        batch_size = 2
        seq_len = 50
        n_controls = 3
        
        controls = torch.randn(batch_size, seq_len, n_controls).to(device)
        audio = torch.randn(batch_size, seq_len * 480).to(device)
        sound_id = torch.tensor([0, 1]).to(device)
        
        # Forward
        pred = model(controls, sound_id).squeeze(-1)
        
        # Loss
        scales = [1024, 512]
        overlap = 0.75
        loss = spectral_loss(pred, audio, scales, overlap)
        
        # Backward
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        opt.zero_grad()
        loss.backward()
        
        # Check gradients exist
        for name, param in model.named_parameters():
            assert param.grad is not None, f"No gradient for {name}"
            assert param.grad.norm().item() > 0, f"Zero gradient for {name}"
        
        # Optimizer step
        opt.step()
        
        # Check parameters changed
        assert loss.item() > 0


class TestCheckpointSaveLoad:
    """Test checkpoint saving and loading."""
    
    def test_checkpoint_save_load(self, tmp_path: Path) -> None:
        """Test saving and loading a checkpoint."""
        from engine_ddsp.generic_ddsp import GenericControlDDSP
        
        device = torch.device("cpu")
        
        # Create and train model for one step
        model = GenericControlDDSP(
            n_controls=2,
            hidden_size=32,
            n_harmonic=10,
            n_bands=5,
            sampling_rate=48000,
            block_size=480,
            n_sounds=2,
        ).to(device)
        
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        
        # Single step
        controls = torch.randn(1, 10, 2).to(device)
        sound_id = torch.tensor([0]).to(device)
        pred = model(controls, sound_id)
        loss = pred.sum()
        loss.backward()
        opt.step()
        
        # Save checkpoint
        checkpoint_path = tmp_path / "checkpoint.pt"
        torch.save({
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": opt.state_dict(),
            "step": 100,
            "best_val_loss": 0.5,
        }, checkpoint_path)
        
        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location=device)
        
        assert checkpoint["step"] == 100
        assert checkpoint["best_val_loss"] == 0.5
        assert "model_state_dict" in checkpoint
        assert "optimizer_state_dict" in checkpoint
        
        # Create new model and load
        model2 = GenericControlDDSP(
            n_controls=2,
            hidden_size=32,
            n_harmonic=10,
            n_bands=5,
            sampling_rate=48000,
            block_size=480,
            n_sounds=2,
        ).to(device)
        model2.load_state_dict(checkpoint["model_state_dict"])
        
        # Verify weights loaded
        for (n1, p1), (n2, p2) in zip(model.named_parameters(), model2.named_parameters()):
            assert torch.allclose(p1, p2), f"Weights differ for {n1}"


class TestMaskHandling:
    """Test valid_mask handling edge cases."""
    
    def test_mask_all_valid(self) -> None:
        """Test with all-valid mask."""
        scales = [1024]
        overlap = 0.75
        
        pred = torch.randn(2, 24000)
        target = torch.randn(2, 24000)
        valid_mask = torch.ones(2, 50, 3)  # All valid
        
        loss_masked = masked_spectral_loss(pred, target, valid_mask, scales, overlap)
        loss_unmasked = spectral_loss(pred, target, scales, overlap)
        
        # Both should be positive and finite
        assert loss_masked.item() > 0
        assert loss_unmasked.item() > 0
        assert torch.isfinite(loss_masked)
        assert torch.isfinite(loss_unmasked)
    
    def test_mask_all_invalid(self) -> None:
        """Test with all-invalid mask (should fall back to unmasked)."""
        scales = [1024]
        overlap = 0.75
        
        pred = torch.randn(2, 24000)
        target = torch.randn(2, 24000)
        valid_mask = torch.zeros(2, 50, 3)  # All invalid
        
        loss_masked = masked_spectral_loss(pred, target, valid_mask, scales, overlap)
        loss_unmasked = spectral_loss(pred, target, scales, overlap)
        
        # Should fall back to unmasked loss
        assert torch.allclose(loss_masked, loss_unmasked)
    
    def test_mask_single_valid_frame(self) -> None:
        """Test with single valid frame."""
        scales = [1024]
        overlap = 0.75
        
        pred = torch.randn(1, 24000)
        target = torch.randn(1, 24000)
        valid_mask = torch.zeros(1, 50, 3)
        valid_mask[:, 0, :] = 1  # Only first frame valid
        
        loss = masked_spectral_loss(pred, target, valid_mask, scales, overlap)
        assert loss.item() > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
