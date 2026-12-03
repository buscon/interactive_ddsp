#!/usr/bin/env python3
"""Test suite for PairedTakeDataset."""
import json
import os
import shutil
import tempfile
import wave
from pathlib import Path

import numpy as np
import pytest

import sys
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine_ddsp.paired_data import PairedTakeDataset, EXPECTED_PROFILE


def write_pcm16_wav(path: Path, n_samples: int, sr: int = 48000, n_channels: int = 1, seed: int = 42) -> None:
    """Write a deterministic PCM16 WAV file with pseudo-random content."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # Use deterministic pseudo-random noise instead of periodic sine wave
    rng = np.random.RandomState(seed)
    mono = (rng.randn(n_samples) * 0.25 * 32767.0).astype(np.int16)
    if n_channels == 1:
        interleaved = mono
    else:
        interleaved = np.repeat(mono[:, None], n_channels, axis=1).reshape(-1)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(n_channels)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(interleaved.tobytes())


def write_aligned_take(
    take_dir: Path,
    sound: str,
    curve: str,
    n_frames: int,
    n_channels: int,
    split: str = "train",
    profile: str = EXPECTED_PROFILE,
    audio_seed: int | None = None,
) -> None:
    """Write a minimal paired-take aligned directory."""
    take_dir.mkdir(parents=True, exist_ok=True)
    
    # Create controls data
    controls = np.random.randn(n_frames, n_channels).astype(np.float32)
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
    
    # Create audio file with deterministic seed based on sound/curve
    n_samples = n_frames * 480
    audio_path = take_dir / "audio.wav"
    if audio_seed is None:
        # Derive seed from sound and curve names for reproducibility
        audio_seed = hash(f"{sound}_{curve}") % (2**31)
    write_pcm16_wav(audio_path, n_samples=n_samples, sr=48000, n_channels=1, seed=audio_seed)
    
    # Create manifest
    channels = [
        {
            "name": f"ch{i}",
            "osc_address": f"/control/ch{i}",
            "osc_arg_index": i,
        }
        for i in range(n_channels)
    ]
    
    manifest = {
        "schema_version": "paired_take_aligned_v1",
        "profile": profile,
        "take_id": f"{sound}_curve_{curve}",
        "split": split,
        "curve_id": curve,
        "channels": channels,
        "clock": {"mode": "shared_clock", "offset_s": 0.0},
        "audio": {"path": "audio.wav"},
        "audio_sample_bounds": [0, n_samples],
    }
    
    manifest_path = take_dir / "alignment_manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)


class TestPairedTakeDataset:
    """Test PairedTakeDataset functionality."""
    
    @pytest.fixture
    def synthetic_dataset_root(self, tmp_path: Path) -> Path:
        """Create a synthetic paired-take dataset."""
        root = tmp_path / "paired_takes"
        root.mkdir()
        
        # Create train takes
        for i in range(3):
            sound = f"sound_{i % 2}"  # sound_0, sound_1, sound_0
            curve = f"curve_{i}"
            take_dir = root / f"{sound}_curve_{curve}"
            write_aligned_take(
                take_dir,
                sound=sound,
                curve=curve,
                n_frames=500,  # 5 seconds at 100 Hz
                n_channels=2,
                split="train",
            )
        
        # Create val takes
        for i in range(2):
            sound = f"sound_{i}"
            curve = f"curve_val_{i}"
            take_dir = root / f"{sound}_curve_{curve}"
            write_aligned_take(
                take_dir,
                sound=sound,
                curve=curve,
                n_frames=300,  # 3 seconds
                n_channels=2,
                split="val",
            )
        
        return root
    
    def test_index_building(self, synthetic_dataset_root: Path) -> None:
        """Test that index.json is built correctly."""
        dataset = PairedTakeDataset(
            root=str(synthetic_dataset_root),
            split="train",
            chunk_s=1.0,
        )
        
        index = dataset.index
        assert index["n_files"] == 5  # 3 train + 2 val
        assert "sound_0" in index["sound_ids"]
        assert "sound_1" in index["sound_ids"]
        assert len(index["channels"]) == 2
        assert len(index["files"]) == 5
        
        # Check index.json was cached
        index_path = synthetic_dataset_root / "index.json"
        assert index_path.exists()
    
    def test_len_train(self, synthetic_dataset_root: Path) -> None:
        """Test __len__ in train mode."""
        dataset = PairedTakeDataset(
            root=str(synthetic_dataset_root),
            split="train",
            chunk_s=1.0,
            epoch_len=100,
            train=True,
        )
        assert len(dataset) == 100
    
    def test_len_val(self, synthetic_dataset_root: Path) -> None:
        """Test __len__ in val mode."""
        dataset = PairedTakeDataset(
            root=str(synthetic_dataset_root),
            split="val",
            chunk_s=1.0,
            train=False,
        )
        # Each val file has 300 frames, chunk_s=1.0 -> 100 frames per chunk
        # 300 / 100 = 3 chunks per file, 2 files = 6 chunks
        assert len(dataset) == 6
    
    def test_getitem_train(self, synthetic_dataset_root: Path) -> None:
        """Test __getitem__ in train mode."""
        dataset = PairedTakeDataset(
            root=str(synthetic_dataset_root),
            split="train",
            chunk_s=1.0,
            epoch_len=10,
            train=True,
            seed=42,
        )
        
        item = dataset[0]
        
        # Check keys
        assert set(item.keys()) == {
            "audio", "controls", "valid_mask",
            "sound_id", "sound", "curve", "channel_names",
        }
        
        # Check shapes
        assert item["audio"].shape == (48000,)  # 1.0s * 48kHz
        assert item["controls"].shape == (100, 2)  # 1.0s * 100Hz, 2 channels
        assert item["valid_mask"].shape == (100, 2)
        
        # Check types
        assert item["audio"].dtype == np.float32
        assert item["controls"].dtype == np.float32
        assert item["valid_mask"].dtype == bool
        
        # Check sound_id is valid
        assert item["sound_id"] in [0, 1]
        assert item["sound"] in ["sound_0", "sound_1"]
        assert item["curve"].startswith("curve_")
        
        # Check channel names
        assert item["channel_names"] == ["ch0", "ch1"]
    
    def test_getitem_val(self, synthetic_dataset_root: Path) -> None:
        """Test __getitem__ in val mode (deterministic)."""
        dataset = PairedTakeDataset(
            root=str(synthetic_dataset_root),
            split="val",
            chunk_s=1.0,
            train=False,
            seed=42,
        )
        
        # Get first chunk from first file
        item0 = dataset[0]
        # Get second chunk from first file
        item1 = dataset[1]
        
        # Chunks should be different (different offsets)
        assert not np.array_equal(item0["audio"], item1["audio"])
        assert not np.array_equal(item0["controls"], item1["controls"])
    
    def test_sound_filter(self, synthetic_dataset_root: Path) -> None:
        """Test filtering by sound names."""
        dataset = PairedTakeDataset(
            root=str(synthetic_dataset_root),
            split="train",
            chunk_s=1.0,
            sounds=["sound_0"],
            train=True,
        )
        
        # All items should be from sound_0
        for i in range(len(dataset)):
            item = dataset[i]
            assert item["sound"] == "sound_0"
            assert item["sound_id"] == dataset.sound_ids["sound_0"]
    
    def test_curve_filter(self, synthetic_dataset_root: Path) -> None:
        """Test filtering by curve IDs."""
        dataset = PairedTakeDataset(
            root=str(synthetic_dataset_root),
            split="train",
            chunk_s=1.0,
            curves=["curve_0"],
            train=True,
        )
        
        # All items should be from curve_0
        for i in range(len(dataset)):
            item = dataset[i]
            assert item["curve"] == "curve_0"
    
    def test_chunk_duration(self, synthetic_dataset_root: Path) -> None:
        """Test different chunk durations."""
        # 0.5s chunks
        dataset_half = PairedTakeDataset(
            root=str(synthetic_dataset_root),
            split="val",
            chunk_s=0.5,
            train=False,
        )
        assert dataset_half.chunk_frames == 50
        assert dataset_half.chunk_samples == 24000
        
        item = dataset_half[0]
        assert item["audio"].shape == (24000,)
        assert item["controls"].shape == (50, 2)
        
        # 2.0s chunks
        dataset_double = PairedTakeDataset(
            root=str(synthetic_dataset_root),
            split="val",
            chunk_s=2.0,
            train=False,
        )
        assert dataset_double.chunk_frames == 200
        assert dataset_double.chunk_samples == 96000
        
        item = dataset_double[0]
        assert item["audio"].shape == (96000,)
        assert item["controls"].shape == (200, 2)
    
    def test_profile_mismatch_error(self, tmp_path: Path) -> None:
        """Test that profile mismatch raises ValueError."""
        root = tmp_path / "bad_profile"
        root.mkdir()
        
        take_dir = root / "sound_curve_test"
        write_aligned_take(
            take_dir,
            sound="sound",
            curve="test",
            n_frames=100,
            n_channels=1,
            profile="wrong_profile",
        )
        
        with pytest.raises(ValueError, match="Profile mismatch"):
            PairedTakeDataset(
                root=str(root),
                split="train",
                chunk_s=1.0,
            )
    
    def test_missing_manifest_error(self, tmp_path: Path) -> None:
        """Test that missing manifest is handled."""
        root = tmp_path / "no_manifest"
        root.mkdir()
        
        # Create directory without manifest
        take_dir = root / "sound_curve_test"
        take_dir.mkdir()
        
        # Just create npz, no manifest
        controls = np.random.randn(100, 1).astype(np.float32)
        valid_mask = np.ones((100, 1), dtype=bool)
        np.savez(take_dir / "aligned_controls.npz",
                 allow_pickle=False,
                 controls=controls,
                 valid_mask=valid_mask)
        
        # Should skip this directory, not crash
        dataset = PairedTakeDataset(
            root=str(root),
            split="train",
            chunk_s=1.0,
        )
        assert len(dataset.files) == 0
    
    def test_channel_count_mismatch_error(self, tmp_path: Path) -> None:
        """Test that channel count mismatch raises ValueError."""
        root = tmp_path / "channel_mismatch"
        root.mkdir()
        
        take_dir = root / "sound_curve_test"
        take_dir.mkdir()
        
        # Write npz with 3 channels
        controls = np.random.randn(100, 3).astype(np.float32)
        valid_mask = np.ones((100, 3), dtype=bool)
        frame_times = np.arange(100) / 100.0
        audio_bounds = np.array([0, 100 * 480], dtype=np.int32)
        np.savez(take_dir / "aligned_controls.npz",
                 allow_pickle=False,
                 controls=controls,
                 valid_mask=valid_mask,
                 frame_times_s=frame_times,
                 audio_sample_bounds=audio_bounds)
        
        # Write manifest with 2 channels
        n_samples = 100 * 480
        write_pcm16_wav(take_dir / "audio.wav", n_samples=n_samples)
        
        manifest = {
            "schema_version": "paired_take_aligned_v1",
            "profile": EXPECTED_PROFILE,
            "take_id": "sound_curve_test",
            "split": "train",
            "curve_id": "test",
            "channels": [
                {"name": "ch0", "osc_address": "/ch0", "osc_arg_index": 0},
                {"name": "ch1", "osc_address": "/ch1", "osc_arg_index": 1},
            ],
            "clock": {"mode": "shared_clock", "offset_s": 0.0},
            "audio": {"path": "audio.wav"},
            "audio_sample_bounds": [0, n_samples],
        }
        
        with open(take_dir / "alignment_manifest.json", "w") as f:
            json.dump(manifest, f)
        
        with pytest.raises(ValueError, match="Channel count mismatch"):
            PairedTakeDataset(
                root=str(root),
                split="train",
                chunk_s=1.0,
            )
    
    def test_audio_not_found_error(self, tmp_path: Path) -> None:
        """Test that missing audio file raises ValueError."""
        root = tmp_path / "no_audio"
        root.mkdir()
        
        take_dir = root / "snd_curve_test"  # Avoid 'sound' in name which might trigger split inference
        write_aligned_take(
            take_dir,
            sound="snd",
            curve="test",
            n_frames=100,
            n_channels=1,
            split="train",
        )
        
        # Remove index cache if it exists
        index_path = root / "index.json"
        if index_path.exists():
            os.remove(index_path)
        
        # Remove audio file
        os.remove(take_dir / "audio.wav")
        
        with pytest.raises(ValueError, match="Audio file not found"):
            PairedTakeDataset(
                root=str(root),
                split="train",
                chunk_s=1.0,
            )
    
    def test_reproducibility(self, synthetic_dataset_root: Path) -> None:
        """Test that same seed produces same results."""
        dataset1 = PairedTakeDataset(
            root=str(synthetic_dataset_root),
            split="train",
            chunk_s=1.0,
            epoch_len=10,
            train=True,
            seed=12345,
        )
        
        dataset2 = PairedTakeDataset(
            root=str(synthetic_dataset_root),
            split="train",
            chunk_s=1.0,
            epoch_len=10,
            train=True,
            seed=12345,
        )
        
        # Same seed should produce same sequence
        for i in range(10):
            item1 = dataset1[i]
            item2 = dataset2[i]
            assert np.array_equal(item1["audio"], item2["audio"])
            assert np.array_equal(item1["controls"], item2["controls"])
            assert item1["sound"] == item2["sound"]
            assert item1["curve"] == item2["curve"]
    
    def test_partial_chunk_padding(self, tmp_path: Path) -> None:
        """Test that partial trailing chunks are padded."""
        root = tmp_path / "partial"
        root.mkdir()
        
        # Create a file with 150 frames (not evenly divisible by 100)
        take_dir = root / "sound_curve_test"
        write_aligned_take(
            take_dir,
            sound="sound",
            curve="test",
            n_frames=150,  # 1.5 seconds
            n_channels=1,
            split="val",
        )
        
        dataset = PairedTakeDataset(
            root=str(root),
            split="val",
            chunk_s=1.0,  # 100 frames
            train=False,
        )
        
        # Should have 1 full chunk (150 - 100 = 50 remaining, not enough for another)
        assert len(dataset) == 1
        
        item = dataset[0]
        assert item["audio"].shape == (48000,)  # Padded to full chunk
        assert item["controls"].shape == (100, 1)  # Padded to full chunk


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
