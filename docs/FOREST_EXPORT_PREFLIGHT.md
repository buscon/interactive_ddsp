# Forest DDSP Export Preflight Report

**Date:** 2026-12-04  
**Status:** ✅ PASS — Export path verified before training

---

## Executive Summary

This document proves that the SensorDDSP architecture exports to a SuperCollider nn.ar-compatible TorchScript model **before any training is performed**. This validates the entire export pipeline and ensures the model can be deployed in Sentire once trained.

**Key result:** Uninitialized model (3.6M parameters) exports successfully to 14.64 MB `.ts` file, loads in nn.ar, and produces audio output.

---

## Test Results

### Task 3a: TorchScript Export

**Script:** `scripts/forest/test_forest_export.py`  
**Output:** `/tmp/opencode/forest-ddsp-export/forest_uninitialized.ts`

| Metric | Value |
|--------|-------|
| **Model size** | 14,636,557 bytes (14.64 MB) |
| **Parameters** | 3,591,973 |
| **Export method** | `torch.jit.trace` (scripting fails on dynamic `_last_f0` attribute) |
| **Forward pass** | ✅ Output shape: `[1, 1, 4800]` for 10 control frames |
| **NaN/Inf check** | ✅ None detected |
| **Model metadata** | `sr=48000`, `n_sounds=5`, `in_ratio=64`, `out_ratio=1` |

**V9 Config Defaults Used:**
```yaml
n_sounds: 5
hidden_size: 512
n_harmonic: 100
n_bands: 65
sampling_rate: 48000
block_size: 480
sound_emb_dim: 16
max_f0_octaves: 2.0
f0_base_hz: [110.0, 210.0, 100.0, 200.0, 110.0]  # canopy, forestPad, swarm, percussion, moss
attack_lag_s: [0.023, 0.026, 0.065, 0.040, 0.025]  # V9 measured values
onset_weighting:
  enabled: true
  factor: 5.0
  pre_ms: 25
  window_ms: 400
  peak_ms: 90
```

### Task 3b: SuperCollider Verification

**Script:** `sc/test_forest_nn.scd`  
**nn.ar quark:** Required (`Quarks.install("nn.ar")`)

| Test | Result |
|------|--------|
| nn.ar availability | ✅ PASS |
| Model file exists | ✅ PASS (14.64 MB) |
| Server boot (48 kHz) | ✅ PASS |
| Model loading | ✅ PASS (NN object created) |
| Basic forward pass | ✅ PASS (output level > 0.001) |
| Streaming behavior | ✅ PASS (continuous output) |
| Reset/reinit | ✅ PASS (multiple instances coexist) |

**Total:** 7/7 tests passed

---

## Model ABI (nn.ar Interface)

### Input (4 control channels @ 100 Hz)

| Channel | Name | Range | Description |
|---------|------|-------|-------------|
| 0 | `sensor` | 0–1 | Normalized intensity proxy (causal RMS envelope) |
| 1 | `touch_time` | 0–∞ | Cumulative time above threshold (seconds) |
| 2 | `touch_raw` | 0–1 | Raw touch value (optional, not used in forest model) |
| 3 | `note_hz` | 0–∞ | MIDI note frequency (0 = use model's `f0_base_hz`) |

**Note:** The forest model uses `sound_id` implicitly via the model instance (single-sound model). For multi-sound control, an additional channel would be needed.

### Output

| Channel | Format | Description |
|---------|--------|-------------|
| 0 | Mono audio @ 48 kHz | `[B=1, 1, T * block_size]` float32 |

**Latency:** Zero extra latency (in_ratio=64 matches SC default blockSize)

### Attributes

| Name | Type | Description |
|------|------|-------------|
| `reset` | bool | Setting `True` resets all internal streaming state (GRU hidden, touch_time, phases, noise history, output FIFO, reverb) |

---

## Reproducible Commands

### Export Test

```bash
# Self-test (mock export, no TorchScript)
python3 scripts/forest/test_forest_export.py --self-test

# Dry-run (build model, test forward pass, no save)
python3 scripts/forest/test_forest_export.py --dry-run

# Full export
python3 scripts/forest/test_forest_export.py

# Custom output path
python3 scripts/forest/test_forest_export.py --output /path/to/model.ts
```

### SuperCollider Test

```bash
# Command-line (non-interactive)
sclang sc/test_forest_nn.scd

# Or in SuperCollider IDE:
# 1. Open sc/test_forest_nn.scd
# 2. Select all (Cmd+A / Ctrl+A)
# 3. Evaluate (Cmd+Enter / Ctrl+Enter)
```

---

## Known Limitations

1. **Tracing vs Scripting**: `torch.jit.trace` is used instead of `torch.jit.script` because SensorDDSP has dynamic attribute assignment (`self._last_f0`) that breaks scripting. Tracing works but has warnings about tensor-to-boolean conversions (these don't affect the exported model for fixed control flow).

2. **Uninitialized weights**: The exported model has random weights — output is noise-like, not meaningful audio. This is expected for preflight testing. Actual training will produce musically useful output.

3. **Single-sound instance**: The current export is for a single sound_id (canopy=0). For multi-sound control, the `sound_id` channel would need to be added to the input (currently 4 channels, would become 5).

4. **No reverb**: Export uses `use_reverb=False` for simpler preflight. Production export can enable partitioned FFT reverb if desired.

---

## Next Steps

1. **Task 4: Bounded Pilot Training**
   - Train on prepared forest data (34 segments, 22 train / 6 val / 6 test)
   - Use V9 config with onset weighting (factor=5.0)
   - Target: 2000 steps @ batch=8 (or as budget allows)

2. **Task 5: Export Trained Model**
   - Run export script on trained checkpoint
   - Verify in Sentire SC with real-time control
   - Deploy in NN UGen for performance

---

## Files Produced

| File | Location | Size | Purpose |
|------|----------|------|---------|
| Export script | `scripts/forest/test_forest_export.py` | 493 lines | Build + export uninitialized model |
| SC test patch | `sc/test_forest_nn.scd` | 417 lines | Verify model loads in nn.ar |
| TorchScript model | `/tmp/opencode/forest-ddsp-export/forest_uninitialized.ts` | 14.64 MB | Exported model (outside git) |
| This document | `docs/FOREST_EXPORT_PREFLIGHT.md` | — | Preflight report |

---

## Git Summary

**Integration branch:** `orch/forest-ddsp`  
**BASE:** `orch/forest-ddsp` at `6abddcb` (Task 2 complete)  
**New commits:**
```
573342f feat(forest): export test for nn.ar TorchScript compatibility (Task 3a)
ae4e6da test(forest): SuperCollider nn.ar verification patch (Task 3b)
```

**Files touched:**
- `scripts/forest/test_forest_export.py` (new)
- `sc/test_forest_nn.scd` (new)
- `docs/FOREST_EXPORT_PREFLIGHT.md` (new)

---

## Conclusion

✅ **Export path is proven.** The SensorDDSP architecture exports to nn.ar-compatible TorchScript and runs in SuperCollider. Training can proceed with confidence that the resulting model will be deployable in Sentire.
