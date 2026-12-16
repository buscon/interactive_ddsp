# Generic Multi-Control DDSP

Training pipeline for DDSP models with N arbitrary control channels from paired-take aligned data.

---

## 🤝 For Collaborators

**Start here:**
- **[DDSP Pipeline Handover](docs/DDSP_PIPELINE_HANDOVER.md)** — Complete usage guide with quick start
- **[Handover Summary](HANDOVER_SUMMARY.md)** — One-page quick reference
- **[Release Notes](docs/COLLAB_PIPELINE_RELEASE.md)** — v1.0-collab what's ready
- **[Paired-Take v1 Spec](docs/paired_take_v1.md)** — Data format specification
- **[RAVE Findings](docs/RAVE_FINDINGS_2026-12-08.md)** — Why DDSP over RAVE for field recordings

**Quick Start:** See the [Quick Start](#quick-start) section below for step-by-step instructions.

---

## Overview

This pipeline trains a differentiable digital signal processing (DDSP) model that synthesizes audio from N control channels (e.g., touch time, proximity, pitch) extracted from paired sensor/audio recordings.

**Key features:**
- Generic architecture: accepts any number of control channels (not hardcoded to f0/rpm/torque)
- Paired-take v1 format: portable aligned data with clock verification
- Sound conditioning: embedding-based conditioning for multiple sounds
- Multi-scale spectral loss: reconstruction across multiple FFT resolutions
- Masked training: optional exclusion of invalid frames from alignment

---

## Project Structure

```
.
├── engine_ddsp/          # Core modules
│   ├── generic_ddsp.py   # Model architecture
│   ├── paired_data.py    # Dataset loader
│   ├── paired_take.py    # Alignment validator
│   └── synth.py          # Synthesis utilities
├── train_paired_ddsp.py  # Training script
├── prepare_paired_take.py # Data alignment CLI
├── config_paired_v1.yaml # Training configuration
├── example_manifest.json # Example alignment manifest
├── sc/                   # SuperCollider code for data recording
├── tests/                # Unit and integration tests
├── docs/                 # Documentation
└── archive/              # Legacy code and data (v5-v9)
```

---

## Quick Start

### 1. Prepare Paired-Take Data

Use Task 1's `prepare_paired_take.py` to align raw recordings:

```bash
python3 prepare_paired_take.py \
  --manifest /path/to/take.yaml \
  --out /path/to/paired-takes/sound_0_curve_001
```

Each output directory contains:
- `aligned_controls.npz` — control matrix and validity mask
- `alignment_manifest.json` — metadata and channel definitions

The aligner does not write audio. Copy the matching mono 48 kHz PCM
recording into the directory as `audio.wav` before training.

### 2. Configure Training

Edit `config_paired_v1.yaml`:

```yaml
data:
  root: /path/to/paired-takes
  chunk_s: 10.0

model:
  n_sounds: 5
  hidden_size: 512
  n_harmonic: 100
  n_bands: 65

train:
  batch: 8
  lr_start: 1.0e-3
  steps: 2000
```

### 3. Train

```bash
python3 train_paired_ddsp.py \
  --config config_paired_v1.yaml \
  --name my_first_run \
  --root runs/paired_ddsp \
  --steps 4000 \
  --batch 8
```

### 4. Monitor

```bash
tensorboard --logdir runs/paired_ddsp/my_first_run
```

---

## Configuration Reference

### Data Section

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `root` | str | — | Directory containing paired-take subdirs |
| `chunk_s` | float | 10.0 | Chunk duration in seconds |
| `train_sounds` | list\|null | null | Sound names for training (null = all) |
| `val_sounds` | list\|null | null | Sound names for validation |
| `train_curves` | list\|null | null | Curve IDs for training |
| `val_curves` | list\|null | null | Curve IDs for validation |

### Model Section

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `n_sounds` | int | 5 | Number of sound embeddings |
| `hidden_size` | int | 512 | MLP/GRU hidden dimension |
| `n_harmonic` | int | 100 | Number of harmonic partials |
| `n_bands` | int | 65 | Noise filter bands |
| `sampling_rate` | int | 48000 | Audio sample rate (Hz) |
| `block_size` | int | 480 | Synthesis block size (samples) |
| `sound_emb_dim` | int | 16 | Sound embedding dimension |
| `n_controls` | int\|null | null | Control channels (auto-detected) |

### Loss Section

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `scales` | list[int] | [4096, 2048, ...] | FFT sizes for multiscale loss |
| `overlap` | float | 0.75 | STFT overlap (0-1) |

### Train Section

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `batch` | int | 8 | Batch size |
| `lr_start` | float | 1e-3 | Initial learning rate |
| `lr_end` | float | 1e-4 | Final learning rate (cosine decay) |
| `steps` | int | 2000 | Total training steps |
| `seed` | int | 0 | Random seed |
| `eval_every` | int | 250 | Evaluation frequency |
| `save_every` | int | 250 | Checkpoint frequency |
| `max_grad_norm` | float | 5.0 | Gradient clipping threshold |

---

## Manifest Schema

The `alignment_manifest.json` follows the paired-take v1 format:

```json
{
  "schema_version": "paired_take_aligned_v1",
  "profile": "mono_48k_100hz_v1",
  "take_id": "sound_0_curve_001",
  "split": "train",
  
  "channels": [
    {
      "name": "touch_time",
      "osc_address": "/touch/time",
      "osc_arg_index": 0
    }
  ],
  
  "clock": {
    "mapping": "affine",
    "anchors": [...],
    "slope_samples_per_us": 0.048,
    "intercept_samples": 0.0
  },
  
  "audio_sample_bounds": {"start": 0, "end": 48000},
  "validity": {"per_channel": {...}}
}
```

**Required fields:**
- `schema_version`: Must be `paired_take_aligned_v1`
- `profile`: Must be `mono_48k_100hz_v1`
- `channels`: List of control channel definitions
- `clock`: Timing relationship between control and audio
- `audio_sample_bounds`: Valid audio sample range

See `example_manifest.json` for a complete example.

---

## CLI Options

```
usage: train_paired_ddsp.py [-h] [--config CONFIG] [--name NAME] 
                            [--root ROOT] [--steps STEPS] [--batch BATCH]
                            [--lr LR] [--eval_every EVAL_EVERY] 
                            [--seed SEED] [--resume RESUME]

optional arguments:
  --config CONFIG       Config YAML path (default: config_paired_v1.yaml)
  --name NAME           Run name (default: paired_ddsp)
  --root ROOT           Runs directory (default: runs/paired_ddsp)
  --steps STEPS         Override training steps
  --batch BATCH         Override batch size
  --lr LR               Override learning rate
  --eval_every N        Override eval frequency
  --seed N              Override random seed
  --resume PATH         Resume from checkpoint
  --no_mask_loss        Disable masked loss
```

---

## Output Files

After training, the run directory contains:

| File | Description |
|------|-------------|
| `config.yaml` | Config copy with metadata |
| `events.out.tfevents.*` | TensorBoard logs |
| `train_log.csv` | Step-by-step metrics |
| `log.json` | Final summary |
| `checkpoint_XXXXXX.pt` | Periodic checkpoints |
| `best.pt` | Best validation loss |
| `final.pt` | Final model state |

**Checkpoint format:**
```python
{
  "model_state_dict": {...},
  "optimizer_state_dict": {...},
  "step": 2000,
  "best_val_loss": 0.456,
  "config": {...}
}
```

---

## Architecture

```
controls (B, T, N) ─┬─► [MLP] ─┐
                    ├─► [MLP] ─┤
                    ├─► [MLP] ─┼─► concat ─► [GRU] ─► [MLP] ─┬─► [Linear] ─► harmonics
sound_id (B,) ─────► [Embed] ─┘                              ├─► [Linear] ─► noise
                                                              └─► [Reverb] ─► output
```

- **Per-channel MLPs**: Each control channel encoded separately (1 → hidden_size)
- **Sound embedding**: Learned embedding for each sound identity
- **GRU**: Processes concatenated controls + sound embedding
- **Output MLP**: Projects to harmonic amplitudes and noise bands
- **Harmonic synth**: Additive synthesis with pseudo-f0 from control activation
- **Noise synth**: FFT convolution with learned FIR filters
- **Reverb**: Learned impulse response for spatial resonance

---

## Troubleshooting

### "Profile mismatch" error
Ensure your `alignment_manifest.json` has `"profile": "mono_48k_100hz_v1"`.

### "Channel count mismatch" error
The number of channels in the manifest must match the npz file. Re-run `prepare_paired_take.py`.

### NaN/Inf loss
- Reduce learning rate (`--lr 1e-4`)
- Check for invalid audio files (silence, clipping)
- Verify control values are normalized

### OOM (out of memory)
- Reduce batch size (`--batch 4`)
- Reduce chunk duration (`chunk_s: 5.0`)
- Use gradient accumulation

---

## Related Files

| File | Description |
|------|-------------|
| `train_paired_ddsp.py` | Training script (Task 2.3) |
| `engine_ddsp/generic_ddsp.py` | Model architecture (Task 2.2) |
| `engine_ddsp/paired_data.py` | Dataset loader (Task 2.1) |
| `engine_ddsp/paired_take.py` | Alignment validator (Task 1) |
| `prepare_paired_take.py` | Data alignment CLI (Task 1) |
| `config_paired_v1.yaml` | Training configuration |
| `example_manifest.json` | Example alignment manifest |

---

## Repository Organization

- **`engine_ddsp/`** — Core Python modules for the paired-DDSP pipeline
- **`sc/`** — SuperCollider code for sensor data recording and testing
- **`tests/`** — Unit and integration tests
- **`docs/`** — Documentation (current and archived)
- **`archive/`** — Legacy code, configs, and data from v5-v9 experiments

See [`docs/README.md`](docs/README.md) for documentation index and [`archive/README.md`](archive/README.md) for archived materials.

## License

This project is licensed under the GNU General Public License v3.0 (see [`LICENSE`](LICENSE)). The vendored `third_party/polyddsp` component keeps its own MIT license in `third_party/polyddsp/LICENSE`.
