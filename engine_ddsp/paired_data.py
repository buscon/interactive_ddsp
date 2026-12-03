"""
PairedTakeDataset for generic multi-control DDSP training.

Reads Task 1 paired-take aligned format:
- aligned_controls.npz: (n_frames, n_channels) control matrix + valid_mask
- alignment_manifest.json: metadata including profile, channels, clock, audio_sample_bounds
"""
import json
import os
import random
import wave
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


EXPECTED_PROFILE = "mono_48k_100hz_v1"


class PairedTakeDataset(Dataset):
    """
    PyTorch Dataset for paired-take aligned data.
    
    Data format (per take directory):
    - aligned_controls.npz: controls (n_frames, n_channels), valid_mask (n_frames, n_channels),
                            frame_times_s (n_frames,), audio_sample_bounds (2,)
    - alignment_manifest.json: schema_version, profile, channels, clock, audio_sample_bounds, etc.
    - audio.wav: mono 48kHz PCM WAV (referenced by manifest)
    
    Chunking:
    - chunk_s seconds -> F = int(chunk_s * 100) frames (100 Hz control grid)
    - audio chunk: audio[480*offset : 480*(offset+F)]
    - controls chunk: controls[offset:offset+F]
    """
    
    def __init__(
        self,
        root: str,
        split: str,
        chunk_s: float = 10.0,
        sounds: list | None = None,
        curves: list | None = None,
        epoch_len: int | None = None,
        seed: int = 0,
        train: bool = True,
    ):
        """
        Args:
            root: path to directory containing paired-take subdirs
            split: "train" or "val"
            chunk_s: chunk duration in seconds (default 10.0)
            sounds: list of sound names to include, or None for all
            curves: list of curve IDs to include, or None for all
            epoch_len: number of items per epoch (default: n_files * 20 for train)
            seed: random seed for shuffling
            train: True for random chunks, False for deterministic non-overlapping
        """
        self.root = root
        self.split = split
        self.chunk_s = chunk_s
        self.train = train
        self.sounds = sounds
        self.curves = curves
        
        # Build or load index
        self.index = self._build_index(root)
        
        # Filter files by split
        self.files = [f for f in self.index["files"] if f.get("split") == split]
        
        # Apply sound/curve filters
        if sounds is not None:
            self.files = [f for f in self.files if f["sound"] in sounds]
        
        if curves is not None:
            self.files = [f for f in self.files if f["curve"] in curves]
        
        # Build sound_id mapping
        self.sound_ids = self.index["sound_ids"]  # {"sound_name": id_int, ...}
        
        # Load all selected files into RAM
        self._load_files()
        
        # Setup chunking parameters
        self.chunk_frames = int(chunk_s * 100)  # 100 Hz frame rate
        self.chunk_samples = self.chunk_frames * 480  # 48kHz audio
        
        # Setup epoch length
        if epoch_len is None:
            if train:
                self.epoch_len = len(self.files) * 20
            else:
                # Deterministic: cover each file with non-overlapping chunks
                self.epoch_len = sum(self._count_chunks(f) for f in self.files)
        else:
            self.epoch_len = epoch_len
        
        self.rng = random.Random(seed)
        
        # Print dataset summary
        print(f"PairedTakeDataset: {root}")
        print(f"Files: {len(self.files)}, split={split}")
        print(f"Channels: {[c['osc_address'] for c in self.index['channels']]}")
        sounds_used = sorted(set(f["sound"] for f in self.files))
        print(f"Sounds: {sounds_used}")
        curves_used = sorted(set(f["curve"] for f in self.files))
        print(f"Curves: {curves_used}")
        total_chunks = sum(self._count_chunks(f) for f in self.files)
        print(f"Total chunks available: {total_chunks}")
    
    def _build_index(self, root: str) -> dict:
        """
        Scan root for paired-take subdirs and build index.
        Caches to root/index.json.
        """
        root_path = Path(root)
        index_path = root_path / "index.json"
        
        # Try to load cached index
        if index_path.exists():
            with open(index_path) as f:
                index = json.load(f)
            # Verify cache is still valid (check file count matches)
            subdirs = [d for d in root_path.iterdir() if d.is_dir()]
            if index.get("n_files") == len(subdirs):
                return index
        
        # Build fresh index
        sound_id_counter = 0
        sound_ids = {}  # {"sound_name": id_int}
        channels_map = {}  # {osc_address: {osc_address, arg_index, name}}
        files = []
        
        for subdir in sorted(root_path.iterdir()):
            if not subdir.is_dir():
                continue
            
            manifest_path = subdir / "alignment_manifest.json"
            npz_path = subdir / "aligned_controls.npz"
            
            # Check required files exist
            if not manifest_path.exists():
                print(f"Skipping {subdir.name}: no alignment_manifest.json")
                continue
            if not npz_path.exists():
                print(f"Skipping {subdir.name}: no aligned_controls.npz")
                continue
            
            # Read manifest
            with open(manifest_path) as f:
                manifest = json.load(f)
            
            # Provenance guard: verify profile
            profile = manifest.get("profile", "")
            if profile != EXPECTED_PROFILE:
                raise ValueError(
                    f"Profile mismatch in {subdir.name}: expected {EXPECTED_PROFILE}, got {profile}"
                )
            
            # Extract metadata
            # sound/curve from directory name or manifest
            # Convention: dirname = "{sound}_curve_{curve}" or use manifest fields
            name_parts = subdir.name.split("_curve_")
            if len(name_parts) == 2:
                sound = name_parts[0]
                curve = name_parts[1]
            else:
                # Fallback: use take_id or dirname
                sound = manifest.get("take_id", subdir.name)
                curve = manifest.get("curve_id", "default")
            
            # Get split from manifest (preferred) or infer from dirname
            if "split" in manifest:
                split = manifest["split"]
            elif "val" in subdir.name.lower() or "test" in subdir.name.lower():
                split = "val"
            else:
                split = "train"
            
            # Read npz to get frame count
            npz = np.load(npz_path, allow_pickle=False)
            controls = npz["controls"]
            n_frames = controls.shape[0]
            n_channels = controls.shape[1]
            
            # Verify channel count matches manifest
            manifest_channels = manifest.get("channels", [])
            if len(manifest_channels) != n_channels:
                raise ValueError(
                    f"Channel count mismatch in {subdir.name}: "
                    f"manifest has {len(manifest_channels)}, npz has {n_channels}"
                )
            
            # Build sound_id mapping
            if sound not in sound_ids:
                sound_ids[sound] = sound_id_counter
                sound_id_counter += 1
            
            # Build channel index (use first file's channels as reference)
            if not channels_map:
                for i, ch in enumerate(manifest_channels):
                    osc_addr = ch.get("osc_address", f"ch{i}")
                    channels_map[osc_addr] = {
                        "osc_address": osc_addr,
                        "arg_index": ch.get("osc_arg_index", i),
                        "name": ch.get("name", osc_addr),
                    }
            
            # Add file entry
            files.append({
                "path": str(npz_path),
                "sound": sound,
                "curve": curve,
                "split": split,
                "n_frames": n_frames,
                "manifest_path": str(manifest_path),
            })
        
        # Build channels list (ordered)
        channels_list = sorted(channels_map.values(), key=lambda c: c["arg_index"])
        
        index = {
            "source_dir": str(root_path.resolve()),
            "n_files": len(files),
            "sound_ids": sound_ids,
            "channels": channels_list,
            "files": files,
        }
        
        # Cache to disk
        with open(index_path, "w") as f:
            json.dump(index, f, indent=2)
        
        return index
    
    def _load_files(self):
        """Load all selected .npz files and audio into RAM."""
        self.loaded = []
        for f in self.files:
            npz_path = f["path"]
            manifest_path = f["manifest_path"]
            
            # Load controls
            npz = np.load(npz_path, allow_pickle=False)
            controls = npz["controls"].astype(np.float32)
            valid_mask = npz["valid_mask"].astype(bool) if "valid_mask" in npz else None
            
            # Load audio from manifest
            with open(manifest_path) as mf:
                manifest = json.load(mf)
            
            # Audio path is relative to manifest directory
            manifest_dir = Path(manifest_path).parent
            audio_rel = manifest.get("audio", {}).get("path", "audio.wav")
            audio_path = manifest_dir / audio_rel
            
            if not audio_path.exists():
                raise ValueError(f"Audio file not found: {audio_path}")
            
            # Verify audio profile
            with wave.open(str(audio_path), "rb") as wf:
                sr = wf.getframerate()
                channels = wf.getnchannels()
                if sr != 48000:
                    raise ValueError(
                        f"Audio sample rate mismatch in {f['sound']}: expected 48000, got {sr}"
                    )
                if channels != 1:
                    raise ValueError(
                        f"Audio channels mismatch in {f['sound']}: expected mono, got {channels}"
                    )
                n_samples = wf.getnframes()
                # Read audio
                wf_reopen = wave.open(str(audio_path), "rb")
                raw = wf_reopen.readframes(n_samples)
                wf_reopen.close()
            
            # Parse PCM16
            audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            
            sound_id = self.sound_ids[f["sound"]]
            
            self.loaded.append({
                "audio": audio,
                "controls": controls,
                "valid_mask": valid_mask,
                "sound_id": sound_id,
                "sound": f["sound"],
                "curve": f["curve"],
                "n_frames": f["n_frames"],
                "n_samples": n_samples,
            })
    
    def _count_chunks(self, file_entry: dict) -> int:
        """Count how many non-overlapping chunks fit in a file."""
        n_frames = file_entry["n_frames"]
        if n_frames < self.chunk_frames:
            return 0
        return (n_frames - self.chunk_frames) // self.chunk_frames + 1
    
    def __len__(self) -> int:
        return self.epoch_len
    
    def __getitem__(self, idx: int) -> dict:
        """
        Get a chunk.
        train=True: random file + random offset
        train=False: deterministic, non-overlapping chunks
        """
        if self.train:
            # Random file
            file_idx = self.rng.randrange(len(self.loaded))
            file_data = self.loaded[file_idx]
            # Random offset
            max_offset = file_data["n_frames"] - self.chunk_frames
            if max_offset <= 0:
                offset = 0
            else:
                offset = self.rng.randint(0, max_offset)
        else:
            # Deterministic: iterate over files and chunks
            cum = 0
            file_idx = 0
            offset = 0
            for i, f in enumerate(self.loaded):
                n_chunks = self._count_chunks(f)
                if cum + n_chunks > idx:
                    file_idx = i
                    chunk_idx = idx - cum
                    offset = chunk_idx * self.chunk_frames
                    max_offset = f["n_frames"] - self.chunk_frames
                    if offset > max_offset:
                        offset = max_offset
                    break
                cum += n_chunks
            else:
                # Wrap around if idx exceeds total chunks
                total = cum
                if total > 0:
                    wrapped_idx = idx % total
                    return self.__getitem__(wrapped_idx)
                file_idx = 0
                offset = 0
        
        file_data = self.loaded[file_idx]
        offset = int(offset)
        end_frame = offset + self.chunk_frames
        end_sample = end_frame * 480
        
        # Extract chunks
        audio = file_data["audio"]
        controls = file_data["controls"]
        valid_mask = file_data["valid_mask"]
        
        audio_chunk = audio[480 * offset : 480 * end_frame]
        controls_chunk = controls[offset:end_frame]
        valid_mask_chunk = valid_mask[offset:end_frame] if valid_mask is not None else None
        
        # Pad if needed (partial trailing chunks)
        if len(audio_chunk) < self.chunk_samples:
            pad_samples = self.chunk_samples - len(audio_chunk)
            audio_chunk = np.pad(audio_chunk, (0, pad_samples), mode="constant")
            pad_frames = pad_samples // 480
            controls_chunk = np.pad(controls_chunk, (0, pad_frames, 0, 0), mode="constant")
            if valid_mask_chunk is not None:
                valid_mask_chunk = np.pad(valid_mask_chunk, (0, pad_frames), mode="constant")
        
        # Get channel names from index
        channel_names = [c["name"] for c in self.index["channels"]]
        
        return {
            "audio": audio_chunk.astype(np.float32),
            "controls": controls_chunk.astype(np.float32),
            "valid_mask": valid_mask_chunk if valid_mask_chunk is None else valid_mask_chunk.astype(bool),
            "sound_id": file_data["sound_id"],
            "sound": file_data["sound"],
            "curve": file_data["curve"],
            "channel_names": channel_names,
        }
