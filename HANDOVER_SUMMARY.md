# Collaborator Handover Summary

**Date:** 2026-12-08  
**Repository:** `interactive_ddsp`  
**Branch:** `main` @ `66fc033`

---

## What You're Receiving

A complete **DDSP (Differentiable Digital Signal Processing) pipeline** for learning sonification mappings from control data to audio. The system is:

✅ **Validated** — 79+ synthetic tests passing  
✅ **Documented** — Full format specification and usage guide  
✅ **Ready** — Can accept your instrument data immediately

---

## Core Documentation

| Document | Purpose |
|----------|---------|
| **[DDSP_PIPELINE_HANDOVER.md](docs/DDSP_PIPELINE_HANDOVER.md)** | **Start here** — Complete usage guide, quick start, architecture, troubleshooting |
| **[paired_take_v1.md](docs/paired_take_v1.md)** | Format specification for raw manifests and alignment |
| **[COLLAB_PIPELINE_RELEASE.md](docs/COLLAB_PIPELINE_RELEASE.md)** | v1.0-collab release notes — what's ready for use |

---

## Key Files

| Path | Purpose |
|------|---------|
| `engine_ddsp/paired_take.py` | Manifest validator and clock aligner |
| `engine_ddsp/paired_data.py` | PyTorch Dataset for aligned takes |
| `engine_ddsp/generic_ddsp.py` | GenericControlDDSP model (N control channels) |
| `prepare_paired_take.py` | CLI: validate and align a raw take |
| `train_paired_ddsp.py` | CLI: train DDSP model |
| `config_paired_v1.yaml` | Default training configuration |
| `example_manifest.json` | Manifest template |

---

## Your Next Steps

### 1. Record a Pilot Take (2–5 minutes)

- **Audio:** mono 48kHz PCM WAV
- **Controls:** CSV with timestamps and values
- **Clock relationship:** shared offset OR 3+ synchronization anchors

### 2. Send Us the Raw Manifest for Review

Before recording your full dataset, send the manifest so we can verify:
- Clock alignment strategy is sound
- Control channels are properly declared
- Timestamps and sample rates are consistent

### 3. Align and Train

Once the pilot is approved:
```bash
python3 prepare_paired_take.py --manifest your-take.yaml --out aligned/
python3 train_paired_ddsp.py --config config_paired_v1.yaml --data-root aligned/ --name your-run
```

### 4. Evaluate

Test on held-out performances (never seen during training) to assess generalization.

---

## What the Pipeline Does

```
Control Data (OSC) → Clock Alignment → Neural Network → Harmonic + Noise Synthesis → Audio
```

The model learns to predict synthesizer parameters from your control inputs, enabling:
- **Audio reconstruction** from control data alone
- **Novel performance generation** using learned mappings

---

## Repository Structure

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

## Support

For questions or issues:
1. Check the [DDSP Pipeline Handover](docs/DDSP_PIPELINE_HANDOVER.md) guide
2. Review the [paired-take v1 spec](docs/paired_take_v1.md) for format details
3. Contact the project maintainers with your manifest for review

---

## Notes on RAVE Investigation

A parallel investigation explored RAVE as an alternative approach. The findings are documented in [docs/archive/](docs/archive/) — the key conclusion is that RAVE requires substantially more training data (8–80 hours) than was available for this project (~20 minutes), making DDSP the more suitable choice for field recording datasets.
