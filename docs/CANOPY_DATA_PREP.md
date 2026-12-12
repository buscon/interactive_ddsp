# whisperingCanopy v7 Data Preparation Audit

**Date:** 2026-12-12
**Branch:** `orch/mv-4-canopy-audit`
**Base:** `orch/multivoice-integration` @ `6eb2de1`
**Auditor:** subagent (Task 4)

---

## Executive Summary

| Component | Status | Notes |
|-----------|--------|-------|
| v7 recorder | ✅ READY | `orch/multivoice-ddsp-w/3-record-v7` @ `8a779a8` |
| Existing canopy recordings | ⚠️ INCOMPLETE | Master-only (2ch), not full v7 13-channel format |
| Required data spec | ✅ DEFINED | V=8, H=4, vibrato ±20 Hz @ 31 Hz |
| Training pipeline | ✅ READY | Generic multi-control DDSP on `orch/multivoice-ddsp` |
| **Canopy training** | ❌ **BLOCKED** | Missing full 13-channel v7 recordings |

**Primary blocker:** Existing canopy recordings are 2-channel stereo master only. The v7 training pipeline requires 13-channel recordings with pre-effects stems, touch layer, and sensor data.

---

## 1. Current State

### 1.1 Branches & Worktrees

| Branch | Commit | Status |
|--------|--------|--------|
| `orch/multivoice-ddsp-w/3-record-v7` | `8a779a8` | v7 13-channel recorder ready |
| `orch/multivoice-ddsp` | `15dca5b` | Generic DDSP training pipeline |
| `orch/next/5-canopy-recording` | `4232b52` | Canopy recording planning |
| `orch/mv-4-canopy-audit` | `6eb2de1` | This audit worktree |

### 1.2 Existing Recordings

**Location:** `~/sentire/Recordings/Dataset_20261120_110047/`

| Sound | Files | Format | Channels |
|-------|-------|--------|----------|
| 01_canopy | 20 curves | AIFF, 48 kHz, PCM_16 | **2 (stereo master)** |
| 02_forestPad | 20 curves | AIFF, 48 kHz, PCM_16 | 2 (stereo master) |
| 03_harmonicSwarm | 20 curves | AIFF, 48 kHz, PCM_16 | 2 (stereo master) |
| 04_modularPercussions | 20 curves | AIFF, 48 kHz, PCM_16 | 2 (stereo master) |
| 05_moss_and_mist | 20 curves | AIFF, 48 kHz, PCM_16 | 2 (stereo master) |

**Total:** 100 files × ~50 MB each ≈ 5 GB

**Supporting files present:**
- `manifest.csv` — file metadata
- `events.csv` — timeline events
- `proximity_curves/*.csv` — sensor curves (100 Hz)
- `dataset_info.txt` — recording configuration

**What's missing:** These recordings are **master-only** (2-channel stereo). They lack:
- Pre-effects audio (continuous + touch stems before effects chain)
- Isolated touch layer stem
- Sensor channel (0..1)
- Touch gate (binary 0/1)
- Root frequency (Hz)
- Mapped proximity
- Timer channel

### 1.3 v7 Recorder Status

**Branch:** `orch/multivoice-ddsp-w/3-record-v7`
**Commit:** `8a779a8` — "feat(multivoice): v7 13-channel dataset recorder"

**Files:**
- `sc/record_dataset_v7.scd` — SuperCollider recorder (848 lines)
- `sc/verify_dataset_v7.py` — Dataset verification script (186 lines)

**Output format (13 channels):**

| Ch | Signal | Description |
|----|--------|-------------|
| 0,1 | Master L/R | Final output after effects |
| 2,3 | Sound Env L/R | Pre-effects (continuous + touch) |
| 4,5 | Continuous L/R | Continuous layer only |
| 6,7 | Touch L/R | Touch layer only |
| 8 | Sensor | Raw sensor 0..1 |
| 9 | Touch gate | Binary trigger 0/1 |
| 10 | Root freq | Frequency in Hz |
| 11 | Mapped proximity | Envelope output |
| 12 | Timer | Seconds in touch |

**Recording parameters:**
- 20 proximity curves × 60 s each
- 48 kHz sample rate, float32 AIFF
- Settle 4 s + Lead 1 s + Curve 60 s + Tail 5 s = 66 s per file
- Per-file size: ~165 MB (13 ch × 48 kHz × float32 × 66 s)
- Total for one sound: ~3.3 GB

---

## 2. Required Data for Canopy v7

### 2.1 Model Specification

| Parameter | Value | Notes |
|-----------|-------|-------|
| Voices (V) | 8 | 5 continuous + 3 touch |
| Harmonics (H) | 4 | Per voice |
| Total partials | 32 | V × H |
| Vibrato depth | ±20 Hz | Frequency modulation |
| Vibrato rate | up to 31 Hz | Maximum modulation speed |
| Sample rate | 48 kHz | Native training rate |
| Frame hop | 192 samples | 4 ms at 48 kHz |

### 2.2 Required Data Channels

For canopy v7 training, the following must be present in recordings:

| Channel | Source | Usage |
|---------|--------|-------|
| **Pre-effects audio** | ch2-3 (sound env) or ch4-7 (stems) | Training target (reconstruction) |
| **Touch stem** | ch6-7 (touch L/R) | Separate stem loss |
| **Continuous stem** | ch4-5 (continuous L/R) | Separate stem loss |
| **Master** | ch0-1 | Reference (post-effects) |
| **Sensor** | ch8 | Model input (proximity 0..1) |
| **Touch gate** | ch9 | Onset detection, touch_time derivation |
| **Root frequency** | ch10 | note_hz input |
| **Mapped proximity** | ch11 | Envelope verification |
| **Timer** | ch12 | Touch duration tracking |

### 2.3 Data Format Requirements

**Per-take structure:**
```
<sound>_<curve>.aiff          # 13-channel, 48 kHz, float32
<sound>_<curve>.json          # Sidecar metadata
proximity_curves/curve_NNN.csv # Sensor curve (100 Hz)
```

**Sidecar fields (required):**
- `channels` — channel map description
- `split` — train/val/test assignment
- `rangeScale` — normalization parameters
- `curve_hash` — SHA256 of sensor curve
- `sound_file` — patch filename
- `sound_file_sha256` — patch hash for reproducibility

**Dataset metadata:**
- `manifest.csv` — one row per file
- `events.csv` — recording timeline
- `dataset_info.txt` — configuration
- `splits.json` — train/val/test curve assignments

---

## 3. Gaps Identified

### 3.1 Critical Gaps (Blocking)

| Gap | Impact | Resolution |
|-----|--------|------------|
| **No 13-channel canopy recordings** | Cannot train v7 model | Re-record canopy with v7 recorder |
| **Existing recordings are master-only** | No stems for separate loss terms | v7 re-recording required |
| **No pre-effects audio** | Cannot verify stem reconstruction | v7 re-recording required |
| **No isolated touch layer** | Cannot compute touch stem loss | v7 re-recording required |

### 3.2 Secondary Gaps (Non-blocking)

| Gap | Impact | Resolution |
|-----|--------|------------|
| **No canopy-specific v7 config** | Minor inconvenience | Copy moss/forestPad config, adjust sound name |
| **No canopy v7 verification script** | Cannot auto-verify dataset | Extend `verify_dataset_v7.py` with canopy checks |
| **Vibrato parameters not documented** | Training config unclear | Document in canopy-specific config |

### 3.3 What Exists and Can Be Reused

| Asset | Status | Reusable for canopy? |
|-------|--------|---------------------|
| v7 recorder (`record_dataset_v7.scd`) | ✅ Ready | Yes, configure for canopy |
| v7 verifier (`verify_dataset_v7.py`) | ✅ Ready | Yes, works for all sounds |
| Proximity curves (20 curves) | ✅ Ready | Yes, same curves for all sounds |
| Curve seeds & splits | ✅ Ready | Yes, val=[4,11,17], test=[7,14,20] |
| Training pipeline (`train_paired_ddsp.py`) | ✅ Ready | Yes, generic multi-control |
| Data loader (`engine_ddsp/paired_data.py`) | ✅ Ready | Yes, paired-take v1 format |

---

## 4. Blockers

### 4.1 Primary Blocker

**Missing 13-channel canopy recordings**

The existing canopy recordings (`Dataset_20261120_110047/01_canopy_*.aiff`) are:
- 2-channel stereo (not 13-channel)
- PCM_16 (not float32)
- Master only (no stems, no sensor data)

**Action required:** Re-record canopy using the v7 13-channel recorder.

### 4.2 Secondary Blockers

**None identified.** The v7 recorder, verification scripts, and training pipeline are all ready.

---

## 5. Next Steps

### 5.1 Immediate Actions (to unblock canopy training)

| Step | Action | Owner | Files |
|------|--------|-------|-------|
| 1 | Create canopy v7 recording config | — | `configs/canopy_v7_recording.yaml` |
| 2 | Verify canopy patch loads without NaN | — | `~/sentire/Sounds/01_canopy.scd` |
| 3 | Record canopy with v7 recorder (20 curves) | — | `~/sentire/Recordings/Dataset_v7_13ch_canopy_*/` |
| 4 | Verify dataset with `verify_dataset_v7.py` | — | Exit code 0 = pass |
| 5 | Prepare paired-take aligned data | — | `prepare_paired_take.py` |
| 6 | Train canopy v7 model | — | `train_paired_ddsp.py` |

### 5.2 Recording Procedure

```bash
# 1. Verify patch loads (SuperCollider)
# Load ~/sentire/Sounds/01_canopy.scd
# Select \whisperingCanopy environment
# Verify no NaN, no crash, audible output

# 2. Run v7 recorder (from interactive_ddsp root)
SC_JACK_DEFAULT_OUTPUTS=none:none SC_JACK_DEFAULT_INPUTS=none:none \
  QT_QPA_PLATFORM=offscreen PIPEWIRE_QUANTUM=128/48000 \
  timeout 2400 pw-jack sclang sc/record_dataset_v7.scd

# Configure for canopy-only:
#   sounds: [["01_canopy", \whisperingCanopy]]
#   nCurves: 20
#   curveDur: 60

# 3. Expected output:
# ~/sentire/Recordings/Dataset_v7_13ch_<date>/
#   ├── 01_canopy_proximity_curve_001.aiff  (13 ch, ~165 MB)
#   ├── 01_canopy_proximity_curve_001.json
#   ├── ... (20 files total)
#   ├── proximity_curves/
#   ├── manifest.csv
#   ├── events.csv
#   └── dataset_info.txt

# 4. Verify dataset
python sc/verify_dataset_v7.py ~/sentire/Recordings/Dataset_v7_13ch_<date>/
# Exit code 0 = all checks pass
```

### 5.3 Estimated Timeline

| Task | Duration |
|------|----------|
| Patch verification | 5 min |
| Recording (20 curves × 66 s + overhead) | ~25 min |
| Dataset verification | 2 min |
| Paired-take alignment | 5 min |
| **Total** | **~40 min** |

---

## 6. Verification Checklist

### Pre-Recording

- [ ] Canopy patch loads without NaN or crash
- [ ] Sentire booted at 48 kHz, latency 0.4 s
- [ ] v7 recorder configured for canopy-only
- [ ] Output directory has ~4 GB free space

### Post-Recording

- [ ] 20 `.aiff` files present (13 channels each)
- [ ] 20 `.json` sidecars present
- [ ] `manifest.csv` has 20 entries
- [ ] `verify_dataset_v7.py` exits with code 0
- [ ] No silent takes (peak > 0.001 on ch0-3)
- [ ] Patch SHA recorded in sidecars

### Pre-Training

- [ ] Paired-take alignment complete
- [ ] `aligned_controls.npz` created for each take
- [ ] Training config specifies V=8, H=4, vibrato params
- [ ] Held-out curves excluded from training

---

## 7. Git Diff Summary

```
$ git status --short
?? docs/CANOPY_DATA_PREP.md
```

**Only this audit document added.** No modifications to existing files.

---

## Appendix: Command Reference

### Check existing recordings
```bash
# Channel count of existing canopy files
python3 -c "import soundfile as sf; info = sf.info('~/sentire/Recordings/Dataset_20261120_110047/01_canopy_proximity_curve_001_master.aiff'); print(f'{info.channels} ch, {info.samplerate} Hz, {info.subtype}')"
# Output: 2 ch, 48000 Hz, PCM_16
```

### Verify v7 dataset
```bash
python sc/verify_dataset_v7.py ~/sentire/Recordings/Dataset_v7_13ch_canopy_*/
# Checks: 13 channels, stem sum residual, gate/timer/root consistency, peak levels
```

### List v7 recorder branch
```bash
cd /tmp/opencode/mv-canopy
git ls-tree -r orch/multivoice-ddsp-w/3-record-v7 --name-only | grep -E "sc/.*v7"
# Output: sc/record_dataset_v7.scd, sc/verify_dataset_v7.py
```

---

**Status:** AUDIT COMPLETE — canopy v7 training blocked by missing 13-channel recordings. Re-recording with v7 recorder is the critical path.
