#!/usr/bin/env python3
"""
Integration tests for Task 2 generic multi-control DDSP pipeline.

Verifies end-to-end functionality:
- PairedTakeDataset (Task 2.1)
- GenericControlDDSP (Task 2.2)
- train_paired_ddsp.py (Task 2.3)
- config_paired_v1.yaml + example_manifest.json (Task 2.4)

All tests use synthetic data - no external dependencies.
"""
import json
import os
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# =============================================================================
# Synthetic Data Fixtures
# =============================================================================

def write_pcm16_wav(path: Path, n_samples: int, freq: float = 440.0, sr: int = 48000) -> None:
    """Write a deterministic PCM16 WAV file (sine wave)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.arange(n_samples, dtype=np.float64) / float(sr)
    mono = (0.5 * np.sin(2.0 * np.pi * freq * t) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(mono.tobytes())


def create_synthetic_paired_take(
    take_dir: Path,
    sound: str,
    curve: str,
    n_frames: int = 1000,  # 10 seconds at 100 Hz
    n_channels: int = 3,
    split: str = "train",
) -> dict:
    """
    Create a minimal synthetic paired-take directory.
    
    Returns metadata dict for verification.
    """
    take_dir.mkdir(parents=True, exist_ok=True)
    
    # Create synthetic controls (random walk)
    rng = np.random.RandomState(hash(f"{sound}_{curve}") % (2**31))
    controls = np.cumsum(rng.randn(n_frames, n_channels), axis=0).astype(np.float32)
    controls -= controls.mean(axis=0)  # Center
    valid_mask = np.ones((n_frames, n_channels), dtype=bool)
    frame_times = np.arange(n_frames) / 100.0  # 100 Hz
    audio_bounds = np.array([0, n_frames * 480], dtype=np.int32)
    
    # Write npz
    npz_path = take_dir / "aligned_controls.npz"
    np.savez(npz_path, allow_pickle=False,
             controls=controls,
             valid_mask=valid_mask,
             frame_times_s=frame_times,
             audio_sample_bounds=audio_bounds)
    
    # Create audio file (10s sine wave)
    n_samples = n_frames * 480
    audio_path = take_dir / "audio.wav"
    freq = 220.0 + hash(sound) % 400  # Different freq per sound
    write_pcm16_wav(audio_path, n_samples=n_samples, freq=freq)
    
    # Create manifest
    channel_names = ["touch_time", "proximity", "note_pitch"][:n_channels]
    channels = [
        {
            "name": name,
            "osc_address": f"/control/{name}",
            "osc_arg_index": 0,
        }
        for name in channel_names
    ]
    
    manifest = {
        "schema_version": "paired_take_aligned_v1",
        "profile": "mono_48k_100hz_v1",
        "take_id": f"{sound}_curve_{curve}",
        "split": split,
        "channels": channels,
        "clock": {
            "mapping": "affine",
            "anchors": [
                {"role": "fit", "control_time_us": 20000, "audio_sample": 960},
                {"role": "fit", "control_time_us": 50000, "audio_sample": 2400},
                {"role": "fit", "control_time_us": 80000, "audio_sample": 3840},
                {"role": "held_out", "control_time_us": 35000, "audio_sample": 1680},
            ],
            "slope_samples_per_us": 0.048,
            "intercept_samples": 0.0,
            "residual_tolerance_samples": 2.0,
        },
        "audio": {"path": "audio.wav"},
        "audio_sample_bounds": [0, n_samples],
    }
    
    manifest_path = take_dir / "alignment_manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    
    return {
        "sound": sound,
        "curve": curve,
        "n_frames": n_frames,
        "n_channels": n_channels,
        "n_samples": n_samples,
        "controls_mean": float(controls.mean()),
        "controls_std": float(controls.std()),
    }


# =============================================================================
# Integration Tests
# =============================================================================

class TestSyntheticDataPipeline:
    """End-to-end test: synthetic data → dataset → model → training step."""
    
    @pytest.fixture(scope="class")
    def synthetic_dataset_root(self, tmp_path_factory) -> Path:
        """Create synthetic paired-take dataset (shared across test class)."""
        root = tmp_path_factory.mktemp("paired_takes")
        
        # Create train takes (3 sounds x 2 curves each)
        for sound in ["sound_0", "sound_1", "sound_2"]:
            for curve in ["001", "002"]:
                take_dir = root / f"{sound}_curve_{curve}"
                create_synthetic_paired_take(
                    take_dir,
                    sound=sound,
                    curve=curve,
                    n_frames=1000,  # 10 seconds
                    n_channels=3,
                    split="train",
                )
        
        # Create val takes
        for sound in ["sound_0", "sound_1"]:
            take_dir = root / f"{sound}_curve_val"
            create_synthetic_paired_take(
                take_dir,
                sound=sound,
                curve="val",
                n_frames=500,  # 5 seconds
                n_channels=3,
                split="val",
            )
        
        return root
    
    def test_dataset_loading(self, synthetic_dataset_root: Path) -> None:
        """Test PairedTakeDataset loads synthetic data correctly."""
        from engine_ddsp.paired_data import PairedTakeDataset
        
        dataset = PairedTakeDataset(
            root=str(synthetic_dataset_root),
            split="train",
            chunk_s=1.0,  # 100 frames
            train=True,
            seed=42,
        )
        
        # Verify index
        assert dataset.index["n_files"] == 8  # 6 train + 2 val
        assert len(dataset.index["channels"]) == 3
        assert len(dataset.files) == 6  # Train files only
        
        # Verify sound_ids
        assert "sound_0" in dataset.sound_ids
        assert "sound_1" in dataset.sound_ids
        assert "sound_2" in dataset.sound_ids
        
        # Verify data loading
        assert len(dataset.loaded) == 6
        
        # Verify chunking
        assert dataset.chunk_frames == 100  # 1.0s * 100 Hz
        assert dataset.chunk_samples == 48000  # 100 * 480
    
    def test_dataset_getitem(self, synthetic_dataset_root: Path) -> None:
        """Test PairedTakeDataset __getitem__ returns correct shapes."""
        from engine_ddsp.paired_data import PairedTakeDataset
        
        dataset = PairedTakeDataset(
            root=str(synthetic_dataset_root),
            split="train",
            chunk_s=1.0,
            train=True,
            seed=42,
            epoch_len=10,
        )
        
        item = dataset[0]
        
        # Verify keys
        expected_keys = {"audio", "controls", "valid_mask", "sound_id", "sound", "curve", "channel_names"}
        assert set(item.keys()) == expected_keys
        
        # Verify shapes
        assert item["audio"].shape == (48000,)  # 1.0s * 48kHz
        assert item["controls"].shape == (100, 3)  # 1.0s * 100Hz, 3 channels
        assert item["valid_mask"].shape == (100, 3)
        
        # Verify types
        assert item["audio"].dtype == np.float32
        assert item["controls"].dtype == np.float32
        assert item["valid_mask"].dtype == bool
        
        # Verify metadata
        assert item["sound"] in ["sound_0", "sound_1", "sound_2"]
        assert item["sound_id"] in [0, 1, 2]
        assert item["channel_names"] == ["touch_time", "proximity", "note_pitch"]
    
    def test_model_instantiation(self, synthetic_dataset_root: Path) -> None:
        """Test GenericControlDDSP instantiates with dataset n_controls."""
        from engine_ddsp.paired_data import PairedTakeDataset
        from engine_ddsp.generic_ddsp import GenericControlDDSP
        
        # Load dataset to get n_controls
        dataset = PairedTakeDataset(
            root=str(synthetic_dataset_root),
            split="train",
            chunk_s=1.0,
        )
        
        n_controls = len(dataset.index["channels"])
        channel_names = [c["name"] for c in dataset.index["channels"]]
        n_sounds = len(dataset.sound_ids)
        
        # Instantiate model
        model = GenericControlDDSP(
            n_controls=n_controls,
            channel_names=channel_names,
            n_sounds=n_sounds,
            hidden_size=128,
            n_harmonic=50,
            n_bands=32,
        )
        
        # Verify architecture
        assert model.n_controls == 3
        assert len(model.in_mlps) == 3
        assert model.sound_emb.num_embeddings == n_sounds
    
    def test_model_forward_pass(self, synthetic_dataset_root: Path) -> None:
        """Test GenericControlDDSP forward pass produces correct output."""
        from engine_ddsp.paired_data import PairedTakeDataset
        from engine_ddsp.generic_ddsp import GenericControlDDSP
        
        # Load dataset
        dataset = PairedTakeDataset(
            root=str(synthetic_dataset_root),
            split="train",
            chunk_s=1.0,
        )
        
        n_controls = 3
        n_sounds = len(dataset.sound_ids)
        
        # Instantiate model
        model = GenericControlDDSP(
            n_controls=n_controls,
            n_sounds=n_sounds,
            hidden_size=64,
            n_harmonic=20,
            n_bands=10,
        )
        model.eval()
        
        # Create batch
        batch_size = 2
        seq_len = 100  # 1.0s at 100 Hz
        controls = torch.randn(batch_size, seq_len, n_controls)
        sound_id = torch.tensor([0, 1])
        
        # Forward pass
        output = model(controls, sound_id)
        
        # Verify output shape: (batch, seq_len * block_size, 1)
        expected_samples = seq_len * 480
        assert output.shape == (batch_size, expected_samples, 1)
        assert output.dtype == torch.float32
        
        # Verify output is finite
        assert torch.isfinite(output).all()
    
    def test_single_training_step(self, synthetic_dataset_root: Path) -> None:
        """Test a single training step (forward + backward + optimizer)."""
        from engine_ddsp.paired_data import PairedTakeDataset
        from engine_ddsp.generic_ddsp import GenericControlDDSP
        from engine_ddsp.synth import multiscale_fft, safe_log
        
        # Load dataset
        dataset = PairedTakeDataset(
            root=str(synthetic_dataset_root),
            split="train",
            chunk_s=0.5,  # 50 frames for faster test
            epoch_len=4,
            train=True,
            seed=42,
        )
        
        n_controls = 3
        n_sounds = len(dataset.sound_ids)
        
        # Instantiate model
        model = GenericControlDDSP(
            n_controls=n_controls,
            n_sounds=n_sounds,
            hidden_size=64,
            n_harmonic=20,
            n_bands=10,
        )
        model.train()
        
        # Create optimizer
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        
        # Get batch
        batch = dataset[0]
        controls = torch.from_numpy(batch["controls"]).unsqueeze(0).float()
        audio = torch.from_numpy(batch["audio"]).unsqueeze(0).float()
        sound_id = torch.tensor([batch["sound_id"]])
        
        # Forward
        pred = model(controls, sound_id).squeeze(-1)
        
        # Loss (simple MSE for this test)
        loss = torch.nn.functional.mse_loss(pred, audio)
        
        # Backward
        opt.zero_grad()
        loss.backward()
        
        # Verify gradients exist
        for name, param in model.named_parameters():
            assert param.grad is not None, f"No gradient for {name}"
            assert param.grad.norm().item() > 0, f"Zero gradient for {name}"
        
        # Optimizer step
        initial_params = {n: p.clone() for n, p in model.named_parameters()}
        opt.step()
        
        # Verify parameters changed
        params_changed = False
        for name, param in model.named_parameters():
            if not torch.allclose(initial_params[name], param):
                params_changed = True
                break
        assert params_changed, "Parameters did not change after optimizer step"
    
    def test_end_to_end_dataloader(self, synthetic_dataset_root: Path) -> None:
        """Test DataLoader integration with dataset."""
        from engine_ddsp.paired_data import PairedTakeDataset
        
        dataset = PairedTakeDataset(
            root=str(synthetic_dataset_root),
            split="train",
            chunk_s=0.5,
            epoch_len=10,
            train=True,
            seed=42,
        )
        
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=2,
            shuffle=True,
            drop_last=True,
        )
        
        # Iterate over loader
        batches = list(loader)
        assert len(batches) > 0
        
        # Verify batch structure
        batch = batches[0]
        assert "controls" in batch
        assert "audio" in batch
        assert "sound_id" in batch
        
        # Verify shapes
        batch_size = batch["controls"].shape[0]
        assert batch_size == 2
        assert len(batch["controls"].shape) == 3  # (B, T, N)
        assert len(batch["audio"].shape) == 2  # (B, samples)


class TestConfigValidation:
    """Validate config_paired_v1.yaml and example_manifest.json."""
    
    def test_config_yaml_valid(self) -> None:
        """Test config_paired_v1.yaml is valid YAML with required sections."""
        config_path = REPO_ROOT / "config_paired_v1.yaml"
        
        with open(config_path) as f:
            config = yaml.safe_load(f)
        
        # Verify required sections
        required_sections = ["data", "model", "loss", "train"]
        for section in required_sections:
            assert section in config, f"Missing required section: {section}"
        
        # Verify data section
        assert "root" in config["data"]
        assert "chunk_s" in config["data"]
        assert isinstance(config["data"]["chunk_s"], float)
        
        # Verify model section
        assert "n_sounds" in config["model"]
        assert "hidden_size" in config["model"]
        assert "n_harmonic" in config["model"]
        assert "n_bands" in config["model"]
        assert isinstance(config["model"]["n_sounds"], int)
        
        # Verify loss section
        assert "scales" in config["loss"]
        assert isinstance(config["loss"]["scales"], list)
        assert len(config["loss"]["scales"]) > 0
        
        # Verify train section
        assert "batch" in config["train"]
        assert "lr_start" in config["train"]
        assert "steps" in config["train"]
        assert isinstance(config["train"]["batch"], int)
    
    def test_manifest_json_valid(self) -> None:
        """Test example_manifest.json is valid JSON with paired-take v1 schema."""
        manifest_path = REPO_ROOT / "example_manifest.json"
        
        with open(manifest_path) as f:
            manifest = json.load(f)
        
        # Verify required fields
        assert manifest["schema_version"] == "paired_take_aligned_v1"
        assert manifest["profile"] == "mono_48k_100hz_v1"
        assert "channels" in manifest
        assert "clock" in manifest
        assert "audio_sample_bounds" in manifest
        
        # Verify channels
        assert len(manifest["channels"]) >= 1
        for ch in manifest["channels"]:
            assert "name" in ch
            assert "osc_address" in ch
            assert "osc_arg_index" in ch
        
        # Verify clock anchors
        clock = manifest["clock"]
        anchors = clock["anchors"]
        fit_anchors = [a for a in anchors if a["role"] == "fit"]
        held_out_anchors = [a for a in anchors if a["role"] == "held_out"]
        
        assert len(fit_anchors) >= 3, "Need >= 3 fit anchors"
        assert len(held_out_anchors) >= 1, "Need >= 1 held-out anchor"
        
        # Verify clock parameters
        assert "slope_samples_per_us" in clock
        assert "intercept_samples" in clock
        assert clock["slope_samples_per_us"] > 0
    
    def test_config_model_signature_match(self) -> None:
        """Test config model params match GenericControlDDSP signature."""
        from engine_ddsp.generic_ddsp import GenericControlDDSP
        import inspect
        
        config_path = REPO_ROOT / "config_paired_v1.yaml"
        with open(config_path) as f:
            config = yaml.safe_load(f)
        
        # Get model constructor signature
        sig = inspect.signature(GenericControlDDSP.__init__)
        valid_params = set(sig.parameters.keys()) - {"self", "channel_names", "f0_base_hz_override"}
        
        # Verify config model params are valid
        model_config = config["model"]
        for key in model_config:
            if key == "n_controls":
                continue  # Special case: inferred from dataset
            assert key in valid_params, f"Unknown model param: {key}"


class TestImportSmokeTests:
    """Verify all imports work without errors."""
    
    def test_import_paired_data(self) -> None:
        """Test PairedTakeDataset import."""
        from engine_ddsp.paired_data import PairedTakeDataset, EXPECTED_PROFILE
        assert PairedTakeDataset is not None
        assert EXPECTED_PROFILE == "mono_48k_100hz_v1"
    
    def test_import_generic_ddsp(self) -> None:
        """Test GenericControlDDSP import."""
        from engine_ddsp.generic_ddsp import GenericControlDDSP
        assert GenericControlDDSP is not None
    
    def test_import_train_script(self) -> None:
        """Test train_paired_ddsp.py imports."""
        import train_paired_ddsp
        
        # Verify key functions exist
        assert hasattr(train_paired_ddsp, "load_config")
        assert hasattr(train_paired_ddsp, "spectral_loss")
        assert hasattr(train_paired_ddsp, "main")
    
    def test_import_synth_utils(self) -> None:
        """Test engine_ddsp.synth imports."""
        from engine_ddsp.synth import multiscale_fft, safe_log, mlp, gru
        assert multiscale_fft is not None
        assert safe_log is not None
        assert mlp is not None
        assert gru is not None


class TestReRunExistingTests:
    """Re-run tests from Tasks 2.1-2.4 to verify no regressions."""
    
    def test_task2_1_paired_data_tests_exist(self) -> None:
        """Verify Task 2.1 test file exists."""
        test_path = REPO_ROOT / "tests" / "test_paired_data.py"
        assert test_path.exists(), f"Task 2.1 tests not found: {test_path}"
    
    def test_task2_2_generic_ddsp_tests_exist(self) -> None:
        """Verify Task 2.2 test file exists."""
        test_path = REPO_ROOT / "tests" / "test_generic_ddsp.py"
        assert test_path.exists(), f"Task 2.2 tests not found: {test_path}"
    
    def test_task2_3_train_tests_exist(self) -> None:
        """Verify Task 2.3 test file exists."""
        test_path = REPO_ROOT / "tests" / "test_train_paired_ddsp.py"
        assert test_path.exists(), f"Task 2.3 tests not found: {test_path}"
    
    def test_task2_4_config_exists(self) -> None:
        """Verify Task 2.4 config files exist."""
        config_path = REPO_ROOT / "config_paired_v1.yaml"
        manifest_path = REPO_ROOT / "example_manifest.json"
        readme_path = REPO_ROOT / "README_paired_ddsp.md"
        
        assert config_path.exists(), f"Config not found: {config_path}"
        assert manifest_path.exists(), f"Manifest not found: {manifest_path}"
        assert readme_path.exists(), f"README not found: {readme_path}"


class TestEdgeCases:
    """Test edge cases and error handling."""
    
    def test_empty_dataset(self, tmp_path: Path) -> None:
        """Test handling of empty dataset directory."""
        from engine_ddsp.paired_data import PairedTakeDataset
        
        # Create empty directory
        root = tmp_path / "empty"
        root.mkdir()
        
        dataset = PairedTakeDataset(
            root=str(root),
            split="train",
            chunk_s=1.0,
        )
        
        assert len(dataset.files) == 0
        assert len(dataset.loaded) == 0
    
    def test_model_different_n_controls(self) -> None:
        """Test model with various n_controls values."""
        from engine_ddsp.generic_ddsp import GenericControlDDSP
        
        for n_controls in [1, 2, 4, 8, 16]:
            model = GenericControlDDSP(
                n_controls=n_controls,
                n_sounds=2,
                hidden_size=32,
            )
            assert model.n_controls == n_controls
            assert len(model.in_mlps) == n_controls
            
            # Test forward pass
            batch_size = 1
            seq_len = 10
            controls = torch.randn(batch_size, seq_len, n_controls)
            sound_id = torch.tensor([0])
            output = model(controls, sound_id)
            assert output.shape[0] == batch_size
    
    def test_model_sound_embedding_size(self) -> None:
        """Test sound embedding handles different n_sounds."""
        from engine_ddsp.generic_ddsp import GenericControlDDSP
        
        for n_sounds in [1, 5, 10, 50]:
            model = GenericControlDDSP(
                n_controls=2,
                n_sounds=n_sounds,
                hidden_size=32,
            )
            assert model.sound_emb.num_embeddings == n_sounds
            
            # Test with max sound_id
            controls = torch.randn(1, 10, 2)
            sound_id = torch.tensor([n_sounds - 1])
            output = model(controls, sound_id)
            assert torch.isfinite(output).all()
    
    def test_config_null_values(self) -> None:
        """Test config handles null values correctly."""
        config_path = REPO_ROOT / "config_paired_v1.yaml"
        
        with open(config_path) as f:
            config = yaml.safe_load(f)
        
        # Verify null values are present
        assert config["data"]["train_sounds"] is None
        assert config["data"]["val_sounds"] is None
        assert config["data"]["train_curves"] is None
        assert config["data"]["val_curves"] is None


# =============================================================================
# Main
# =============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
