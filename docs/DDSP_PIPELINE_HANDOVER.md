# DDSP Pipeline Handover Guide

**Version:** v1.0-collab  
**Date:** 2026-12-08  
**Status:** Ready for collaborator use

---

## Table of Contents

1. [Quick Start](#quick-start)
2. [Architecture Overview](#architecture-overview)
3. [Data Requirements](#data-requirements)
4. [Training Guidelines](#training-guidelines)
5. [Evaluation](#evaluation)
6. [Troubleshooting](#troubleshooting)
7. [API Reference](#api-reference)

---

## Quick Start

### Prerequisites

```bash
# Python 3.10+ required
python3 --version

# Create virtual environment (recommended)
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Step 1: Prepare Your Data

Record a paired take with:
- **Audio:** mono 48kHz WAV file
- **Control data:** CSV with timestamps and channel values
- **Manifest:** YAML file describing the recording

Example manifest (`take.yaml`):
```yaml
audio:
  path: /path/to/recording.wav
  samplerate: 48000
  channels: 1

controls:
  - name: touch_time
    path: /path/to/controls.csv
    column: time
    unit: s
  - name: proximity
    path: /path/to/controls.csv
    column: proximity
    unit: m

clock:
  strategy: shared_offset  # or 'anchors' with 3+ sync points
  offset_samples: 0
```

### Step 2: Validate and Align

```bash
python3 prepare_paired_take.py \
  --manifest take.yaml \
  --out paired-takes/sound_001
```

This produces:
- `aligned_controls.npz` — control matrix and validity mask
- `alignment_manifest.json` — verified metadata
- `audio.wav` — trimmed audio file

### Step 3: Configure Training

Edit `config_paired_v1.yaml`:

```yaml
data:
  root: paired-takes/
  chunk_s: 10.0      # Training chunk duration
  overlap_s: 2.0     # Chunk overlap

model:
  n_sounds: 1        # Number of unique sounds
  hidden_size: 512
  n_harmonic: 100    # Harmonics in additive synth
  n_bands: 65        # Noise bands

train:
  batch: 8
  lr_start: 1.0e-3
  steps: 2000        # Minimum; increase for production
  save_every: 200
```

### Step 4: Train

```bash
python3 train_paired_ddsp.py \
  --config config_paired_v1.yaml \
  --name my_first_run \
  --root runs/paired_ddsp
```

### Step 5: Monitor Training

```bash
# View training logs
tail -f runs/paired_ddsp/my_first_run/train_log.csv

# Check checkpoints
ls runs/paired_ddsp/my_first_run/checkpoints/
```

### Step 6: Generate Audio

```bash
python3 generate.py \
  --checkpoint runs/paired_ddsp/my_first_run/checkpoints/step_2000.ckpt \
  --controls paired-takes/sound_001/aligned_controls.npz \
  --out output.wav
```

---

## Architecture Overview

### Model Structure

```
┌─────────────────┐
│ Control Input   │  N channels (touch, proximity, etc.)
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Embedding Layer │  Sound conditioning (if multi-sound)
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│     DDSP        │  Harmonic + Noise synthesis
│   Generator     │
└────────┬────────┘
         │
         ├──────────────┬──────────────┐
         ▼              ▼              ▼
   ┌─────────┐   ┌──────────┐   ┌─────────┐
   │Harmonic │   │  Noise   │   │ Loudness│
   │  Filter │   │  Filter  │   │ Envelope│
   └────┬────┘   └────┬─────┘   └────┬────┘
        │             │              │
        └─────────────┴──────────────┘
                      │
                      ▼
               ┌─────────────┐
               │   Mix &     │
               │   Output    │
               └─────────────┘
```

### Key Components

| Component | File | Description |
|-----------|------|-------------|
| `GenericControlDDSP` | `engine_ddsp/generic_ddsp.py` | Main model architecture |
| `PairedTakeDataset` | `engine_ddsp/paired_data.py` | Data loading and chunking |
| `PairedTakeValidator` | `engine_ddsp/paired_take.py` | Manifest validation and alignment |
| `MultiScaleSTFTLoss` | `engine_ddsp/synth.py` | Spectral reconstruction loss |

---

## Data Requirements

### Minimum Requirements

| Requirement | Value | Notes |
|-------------|-------|-------|
| **Audio duration** | 10+ minutes | Per sound for reasonable quality |
| **Sample rate** | 48 kHz | Fixed requirement |
| **Channels** | Mono | Required; stereo not supported |
| **Control rate** | Any | Interpolated to audio rate |
| **Sync anchors** | 3+ points | Or shared clock offset |

### Recommended

| Requirement | Value | Notes |
|-------------|-------|-------|
| **Audio duration** | 30–60 minutes | Better generalization |
| **Multiple takes** | 5+ | Held-out evaluation |
| **Control variety** | Full range | Cover entire performance space |
| **Dynamic range** | Varied | Include soft and loud passages |

### Format Specification

See [paired_take_v1.md](paired_take_v1.md) for the complete format specification.

---

## Training Guidelines

### Training Duration

| Steps | Quality | Use Case |
|-------|---------|----------|
| 500 | Debug | Pipeline validation |
| 2,000 | Basic | Proof of concept |
| 10,000 | Good | Evaluation ready |
| 50,000+ | Production | Publication quality |

### Learning Rate Schedule

Default schedule (cosine decay):
- Start: `1e-3`
- End: `1e-5`
- Warmup: 500 steps

### Batch Size

| GPU Memory | Batch Size |
|------------|------------|
| 8 GB | 4 |
| 16 GB | 8 |
| 24 GB | 16 |
| 40+ GB | 32 |

### Checkpoint Strategy

- Save every 200 steps
- Keep last 5 checkpoints
- Best checkpoint selected by validation loss

---

## Evaluation

### Reconstruction Quality

Generate reconstruction of held-out take:

```bash
python3 generate.py \
  --checkpoint runs/paired_ddsp/my_run/checkpoints/best.ckpt \
  --controls paired-takes/eval_take_001/aligned_controls.npz \
  --out reconstruction.wav
```

Compare `reconstruction.wav` to original `audio.wav`:
- Spectral similarity (STFT distance)
- Temporal alignment (onset timing)
- Perceptual quality (listening test)

### Metrics

| Metric | Target | Description |
|--------|--------|-------------|
| STFT distance | < 0.5 | Log-scale spectral distance |
| Onset accuracy | < 50 ms | Timing error on transients |
| Spectral flatness | Match | High-frequency content preservation |

---

## Troubleshooting

### Common Issues

#### "Invalid manifest: clock strategy unknown"

**Cause:** Missing or invalid clock declaration in manifest

**Fix:** Add explicit clock strategy:
```yaml
clock:
  strategy: shared_offset  # or 'anchors'
  offset_samples: 0
```

#### "Control channel has no valid frames"

**Cause:** All control values are NaN or outside valid range

**Fix:** Check control CSV for:
- Missing values
- Invalid timestamps
- Out-of-range values

#### "Training loss is NaN"

**Cause:** Numerical instability in synthesis

**Fix:**
1. Reduce learning rate (`lr_start: 1e-4`)
2. Check audio for clipping
3. Verify control normalization

#### "Reconstruction is silent"

**Cause:** Model not learning; often data issue

**Fix:**
1. Verify audio is not silent
2. Check control values are non-zero
3. Try overfitting on single chunk first

#### "CUDA out of memory"

**Cause:** Batch size too large

**Fix:**
1. Reduce batch size
2. Reduce chunk duration
3. Use gradient accumulation

### Getting Help

1. Check logs: `runs/paired_ddsp/<name>/train_log.csv`
2. Review manifest: `paired-takes/<take>/alignment_manifest.json`
3. Run validation: `python3 prepare_paired_take.py --manifest take.yaml --dry-run`

---

## API Reference

### `prepare_paired_take.py`

```bash
python3 prepare_paired_take.py \
  --manifest PATH          # Required: input manifest
  --out DIR                # Required: output directory
  --dry-run                # Validate only, no output
  --verbose                # Detailed logging
```

### `train_paired_ddsp.py`

```bash
python3 train_paired_ddsp.py \
  --config PATH            # Required: config YAML
  --name NAME              # Required: run name
  --root DIR               # Output root (default: runs/paired_ddsp)
  --resume PATH            # Resume from checkpoint
  --steps INT              # Override training steps
  --batch INT              # Override batch size
```

### `generate.py`

```bash
python3 generate.py \
  --checkpoint PATH        # Required: model checkpoint
  --controls PATH          # Required: aligned controls NPZ
  --out PATH               # Required: output WAV
  --sound INT              # Sound index (multi-sound models)
  --chunk-size INT         # Generate in chunks (memory)
```

---

## Next Steps

After successful handover:

1. **Record pilot data** (2–5 minutes per sound)
2. **Send manifest for review** before full recording
3. **Align and train** on pilot data
4. **Evaluate** on held-out takes
5. **Iterate** based on results

---

## References

- Engel, J. et al. "DDSP: Differentiable Digital Signal Processing" (ICLR 2020)
- [DDSP GitHub](https://github.com/magenta/ddsp)
- [Paired-take v1 specification](paired_take_v1.md)
