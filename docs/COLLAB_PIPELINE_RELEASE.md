# Collab Pipeline Release — Generic Multi-Control DDSP

**Release:** `v1.0-collab`  
**Date:** 2026-12-03  
**Branch:** `main` @ `a3ea991`  
**Tests:** 79 passing

---

## Overview

This release implements a complete **generic multi-control DDSP pipeline** for collaborator use. The system accepts arbitrary OSC/control data paired with audio, trains a differentiable DSP model, and produces audio reconstructions conditioned on control inputs.

**Key capabilities:**
-任意 OSC/control channels (not hardcoded — defined per dataset via manifest)
- Automatic clock alignment between control events and audio
- Generic DDSP model with N control channels (harmonic + noise synthesis)
- Full training pipeline with multiscale FFT reconstruction loss
- Validated on synthetic data (79 tests pass)

---

## Quick Start (For Collaborators)

### 1. Prepare Your Data

**Required inputs:**
- Audio: mono 48kHz PCM WAV file
- Control data: CSV with OSC timestamps and values (milliseconds or microseconds)
- Clock anchors: ≥3 timestamps where control and audio are synchronized

**Directory structure:**
```
my-take/
├── raw/
│   └── audio.wav           # Mono 48kHz PCM WAV
├── controls/
│   └── touch_time.csv      # Control CSV (time, value columns)
└── paired_take.json        # Manifest (see template below)
```

### 2. Write Manifest

Copy `example_manifest.json` and edit:

```json
{
  "format": "paired-take",
  "version": 1,
  "profile": {
    "name": "mono_48k_100hz_v1",
    "sample_rate_hz": 48000,
    "audio_channels": 1,
    "control_rate_hz": 100
  },
  "audio": {
    "path": "raw/audio.wav",
    "sample_rate_hz": 48000,
    "channels": 1
  },
  "controls": {
    "path": "controls/touch_time.csv",
    "format": "sparse_event_csv"
  },
  "channels": [
    {
      "name": "touch_time",
      "osc_address": "/touch/time",
      "arg_index": 0
    }
  ],
  "clock": {
    "mapping": "affine",
    "anchors": [
      {"role": "fit", "control_time_us": 20000, "audio_sample": 960},
      {"role": "fit", "control_time_us": 50000, "audio_sample": 2400},
      {"role": "fit", "control_time_us": 80000, "audio_sample": 3840},
      {"role": "held_out", "control_time_us": 35000, "audio_sample": 1680}
    ],
    "residual_tolerance_samples": 2.0
  }
}
```

### 3. Validate & Align

```bash
python3 prepare_paired_take.py --manifest my-take/paired_take.json --out aligned/
```

**Output:**
- `aligned/aligned_controls.npz` — control matrix (n_frames, n_channels)
- `aligned/alignment_manifest.json` — validated manifest with provenance

### 4. Train Model

```bash
python3 train_paired_ddsp.py \
  --config config_paired_v1.yaml \
  --name my_run \
  --root aligned/ \
  --steps 2000 \
  --batch 8
```

**Output:**
- `runs/paired_ddsp/my_run/` — checkpoints, TensorBoard logs, metrics

### 5. Monitor Training

```bash
tensorboard --logdir runs/paired_ddsp/my_run/
```

---

## File Reference

| File | Purpose |
|------|---------|
| `docs/paired_take_v1.md` | **Full format specification** — schema, clock rules, policies |
| `README_paired_ddsp.md` | **Usage guide** — detailed config options, troubleshooting |
| `engine_ddsp/paired_take.py` | Validator/aligner (Task 1) |
| `engine_ddsp/paired_data.py` | PyTorch Dataset (Task 2.1) |
| `engine_ddsp/generic_ddsp.py` | DDSP model (Task 2.2) |
| `train_paired_ddsp.py` | Training script (Task 2.3) |
| `config_paired_v1.yaml` | Default training config |
| `example_manifest.json` | Manifest template |

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                   GenericControlDDSP                         │
│                                                              │
│  controls (B,T,N) ──→ Per-channel MLPs ──┐                   │
│  sound_id (B,) ────→ Embedding ──────────┼──→ Concat ──→ GRU │
│                                            │                  │
│  ──→ Output MLP ──→ Harmonic + Noise ──→ Audio (B,T*480,1)  │
└─────────────────────────────────────────────────────────────┘
```

**Model parameters (default config):**
- `hidden_size`: 512
- `n_harmonic`: 100
- `n_bands`: 65
- `sound_emb_dim`: 16
- **Total:** ~2.5M parameters

---

## Test Results

```
79 tests passed, 0 failures (6.64s)
```

| Component | Tests | Status |
|-----------|-------|--------|
| Paired-take validator (Task 1) | 13 | ✅ |
| PairedTakeDataset (Task 2.1) | 14 | ✅ |
| GenericControlDDSP (Task 2.2) | 13 | ✅ |
| Training script (Task 2.3) | 18 | ✅ |
| Integration (Task 2.5) | 21 | ✅ |

---

## Known Limitations (v1)

| Limitation | Workaround |
|------------|------------|
| Mono audio only | Stereo support planned for v2 |
| 48kHz sample rate fixed | Resample audio before preparing takes |
| 100Hz control grid fixed | Interpolate controls to 100Hz before alignment |
| PCM WAV only (no IEEE-float) | Export as 16/24-bit PCM from DAW |
| No real-time inference yet | Task 3: SuperCollider/Sentire integration |

---

## Citation

If you use this pipeline in research:

```bibtex
@software{interactive_ddsp_collab_2026,
  title = {Generic Multi-Control DDSP Pipeline},
  author = {Interactive DDSP Project},
  year = {2026},
  url = {https://github.com/buscon/interactive_ddsp},
  version = {v1.0-collab}
}
```

---

## Support

- **Format questions:** See `docs/paired_take_v1.md`
- **Training issues:** See `README_paired_ddsp.md` (Troubleshooting section)
- **Bug reports:** GitHub Issues

---

## Changelog

### v1.0-collab (2026-12-03)

**Task 1 — Paired-take format:**
- `paired_take_v1` schema (JSON manifest + NPZ controls)
- Clock alignment (affine/offset mapping with held-out verification)
- ZOH frame sampling at 100Hz
- Validation CLI (`prepare_paired_take.py`)

**Task 2 — Generic DDSP:**
- `PairedTakeDataset` — PyTorch Dataset for paired-take format
- `GenericControlDDSP` — N-channel control model (harmonic + noise)
- `train_paired_ddsp.py` — training script with multiscale FFT loss
- Config + documentation (`config_paired_v1.yaml`, `README_paired_ddsp.md`)
- Integration tests (79 tests pass)

**Merged to main:** `a3ea991`

---

## Next Steps (Task 3)

Task 3 will implement **real-time inference for SuperCollider/Sentire**:
- Streaming forward pass (`realtime_forward()` already in model)
- OSC input handling in SuperCollider
- Audio output routing to Sentire mixer
- Low-latency optimization (<10ms total)

See Task 3 planning for timeline.
