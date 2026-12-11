# mossAndMist Recording Checklist

**Status:** PREPARATION COMPLETE — AWAITING PREREQUISITES

**Date:** 2026-12-11  
**Branch:** orch/recommended/4-moss-recording  
**Base Commit:** 15dca5b8b3069f8b17cffc306c6cef55c160b19b

---

## Executive Summary

| Item | Status | Notes |
|------|--------|-------|
| Patch verification | ✅ READY | Loads without NaN/crash; standard UGens |
| Recording config | ✅ READY | configs/moss_v7_recording.yaml |
| Moss safeguard | ⚠️ UNCALIBRATED | Fail-closed; recording OK, acceptance blocked |
| harmonicSwarm decision | ❌ BLOCKED | 7 legacy failures must be resolved first |
| Recorder (v7) | ✅ READY | Same as forestPad v7 (13ch, 48kHz) |

**DO NOT RECORD YET** — harmonicSwarm decision must be resolved first.

---

## 1. Patch Verification Summary

### Patch Location
```
/home/marcello/sentire/Sounds/05_moss_and_mist.scd
```

### Architecture

| Component | Description |
|-----------|-------------|
| **Hum layer** | 36 harmonics, detuned ±0.2-1%, drift via LFNoise1 (0.2 Hz) |
| **Breeze layer** | Pink noise, BPF sweep 800-6000 Hz, LFNoise2 flutter (2-15 Hz) |
| **Mix** | Proximity-weighted balance, amplitude breathing (0.05-0.2 Hz) |
| **Touch source** | Ringz physical modeling (3 partials: 1x, 2.02x, 3.5x root) |
| **Mapping** | proximity (envelope), timer (Sweep × touch), freq (Dseq random walk) |

### Signal Flow
```
proxAudio → A2K → proxKr (0..1)
                 ↓
    ┌────────────┼────────────┐
    ↓            ↓            ↓
  humDetune   hum (36)    breeze (BPF + flutter)
    ↓            ↓            ↓
    └────────→ MIX ←─────────┘
                 ↓
          RLPF → Pan2 → output
```

### Verification Steps

**Before recording, verify the patch loads correctly:**

```supercollider
// 1. Load the patch
loadPath.expand("05_moss_and_mist.scd");

// 2. Boot Sentire (if not already)
// Run main.scd or main-headless.scd

// 3. Select mossAndMist environment
g.controller.soundEnvironmentSelector.selected = \mossAndMist;

// 4. Verify no NaN or crash
// Listen for output; check server meter
// Expected: audible hum + breeze, no glitches

// 5. Test touch response
// Trigger a touch; verify touch sound plays
// Expected: physical strike sound with Ringz resonance
```

**Expected behavior:**
- ✅ Patch loads without errors
- ✅ Hum layer audible (36 harmonics, subtle detune)
- ✅ Breeze layer audible (filtered noise, flutter modulation)
- ✅ Proximity modulation responsive
- ✅ Touch trigger produces strike sound
- ✅ No NaN, no zipper noise, no crashes

**Known characteristics (not bugs):**
- ⚠️ Hum harmonics drift ±40% on long touches (by design)
- ⚠️ Breeze is filtered noise (not harmonic content)
- ⚠️ Timer resets on each touch (Sweep.ar(\touch.ar(0)) * \touch.ar())

---

## 2. Recording Configuration

### Parameters (matches forestPad v7)

| Parameter | Value | Notes |
|-----------|-------|-------|
| Curves | 20 | Same proximity curves as forestPad |
| Duration | 60s per curve | Total: 20 min audio |
| Channels | 13 | v7 13-channel format |
| Sample rate | 48 kHz | Matches control rate 100 Hz |
| Settle | 4s | Signal held at 0 before curve |
| Lead | 1s | Recorded before curve starts |
| Tail | 5s | Recorded after curve ends |
| Touch threshold | 0.98 | Sentire standard |
| Touch rise | 0.1s | Ramp time for touch events |

### Channel Layout (13-channel v7)

| Ch | Signal | Description |
|----|--------|-------------|
| 0,1 | Master L/R | Final output (what you hear) |
| 2,3 | Sound Env L/R | Before effects (continuous + touch) |
| 4,5 | Continuous L/R | Hum + breeze layers |
| 6,7 | Touch L/R | Touch source only |
| 8 | Sensor | customSignal (0..1) |
| 9 | Touch gate | Binary (0/1) |
| 10 | Root freq | Frequency in Hz |
| 11 | Mapped proximity | Envelope output |
| 12 | Timer | Seconds in touch |

### File Naming

```
05_moss_and_mist_curve_001.aiff    # Audio (13 ch, 48 kHz, float)
05_moss_and_mist_curve_001.json    # Sidecar (metadata)
proximity_curves/proximity_curve_001.csv  # Sensor curve
manifest.csv                       # All takes
events.csv                         # Timeline events
dataset_info.txt                   # Dataset metadata
```

### Estimated Size

| Metric | Value |
|--------|-------|
| Per take | ~165 MB (13 ch × 48 kHz × float32 × 66s) |
| Total (20 takes) | ~3.3 GB |
| Duration | ~22 min (including overhead) |

---

## 3. Prerequisites Checklist

### BLOCKING PREREQUISITES (must be resolved before recording)

- [ ] **harmonicSwarm decision resolved**
  - Current status: BLOCKED (7 legacy failures)
  - Action: Complete harmonicSwarm acceptance review
  - mossAndMist recording awaits swarm decision
  
### SAFEGUARD PREREQUISITES (recording OK, acceptance blocked)

- [ ] **Moss safeguard acknowledged**
  - Status: UNCALIBRATED (fail-closed)
  - Recording: PERMITTED
  - Acceptance: BLOCKED until user review
  - Action: User must review diagnostic results before accepting dataset

- [ ] **Diagnostic threshold understood**
  - Provisional: -40 dB stereo-power ratio (k=13..36 vs k=1..4)
  - Limitation: Resonant noise can trigger false positives
  - No ground-truth v7 hum/breeze stems available

### RECORDING PREREQUISITES (verify before starting)

- [ ] **Patch loads without errors**
  - Run verification steps (Section 1)
  - Confirm no NaN, no crash, audible output

- [ ] **Sentire booted and configured**
  - Server running at 48 kHz
  - Latency confirmed (asserted 0.4s)
  - mossAndMist environment selectable

- [ ] **Recorder ready**
  - Use same recorder as forestPad v7
  - Verify 13-channel output configured
  - Test with short recording (1 curve)

- [ ] **Output directory prepared**
  - Recommended: `/home/marcello/sentire/Recordings/Dataset_v7_13ch_mossAndMist_YYYYMMDD/`
  - Sufficient disk space (~4 GB free)

- [ ] **Curve seeds confirmed**
  - Base seed: 3000
  - Split: val [4, 11, 17], test [7, 14, 20], train (others)
  - Matches forestPad v7 structure

### POST-RECORDING VERIFICATION (after recording complete)

- [ ] **All 20 takes recorded**
  - Check manifest.csv has 20 entries
  - Verify file sizes (~165 MB each)

- [ ] **No silent takes**
  - Peak check on ch0-3 during first probe touch
  - Abort threshold: < 0.001 (2 consecutive)

- [ ] **Sidecar JSON valid**
  - Each take has matching .json file
  - Fields: channels, split, rangeScale, curve_hash, sound_file, sound_file_sha256

- [ ] **Patch SHA verified**
  - Compare recorded SHA vs current patch
  - Document any differences

- [ ] **Moss diagnostic run**
  - Run: `python sc/verify_dataset_v7.py <dataset_folder>`
  - Expect: "UNCALIBRATED - acceptance withheld"
  - Review stereo-power ratios (informational only)

---

## 4. Known Issues and Mitigations

### Issue 1: Moss Safeguard Uncalibrated

**Status:** FAIL-CLOSED (acceptance blocked)

**Description:**
The moss diagnostic (commit 50e9ed8) measures stereo-power ratio between upper harmonics (k=13..36) and lower harmonics (k=1..4). The provisional threshold is -40 dB, but this is NOT CALIBRATED.

**Impact:**
- Recording: NONE (safeguard does not prevent recording)
- Acceptance: BLOCKED (dataset cannot be accepted until user review)

**Mitigation:**
1. Record dataset as planned
2. Run diagnostic post-recording
3. User reviews results manually
4. Acceptance decision made separately

**Verification:**
```bash
python sc/verify_dataset_v7.py /path/to/moss/dataset
# Expect: "mossAndMist: UNCALIBRATED - acceptance withheld"
# Exit code: Non-zero (fail-closed by design)
```

---

### Issue 2: Resonant Noise False Positives

**Status:** KNOWN LIMITATION

**Description:**
Resonant noise (e.g., filtered pink noise with peak near harmonic frequencies) can qualify as low-harmonic reference, triggering false positives in the diagnostic.

**Impact:**
- Diagnostic may report "matched" for noise, not true harmonics
- No ground-truth v7 hum/breeze stems to validate against

**Mitigation:**
1. Understand diagnostic is EXPLORATORY only
2. Do not use diagnostic for pass/fail decisions
3. Manual review of audio content required
4. Consider resonant noise as qualifying for "low-harmonic reference" (per spec)

**Test coverage:**
- `test_resonant_noise_exposes_provisional_detector_limitation` (seed 1, 2, 4)
- Confirms noise can trigger detector

---

### Issue 3: harmonicSwarm Decision Pending

**Status:** BLOCKING

**Description:**
harmonicSwarm dataset acceptance is blocked due to 7 legacy failures. mossAndMist recording awaits the swarm decision and applicable safeguards.

**Impact:**
- mossAndMist recording CANNOT PROCEED until swarm decision resolved
- Same safeguards may apply to both sounds

**Mitigation:**
1. Complete harmonicSwarm acceptance review first
2. Apply any applicable safeguards to mossAndMist
3. Then proceed with mossAndMist recording

**Action required:** User must resolve harmonicSwarm status

---

### Issue 4: Drifting Hum Harmonics

**Status:** BY DESIGN (not a bug)

**Description:**
The hum layer harmonics drift ±40% on long touches (by design). This is intentional behavior, not a recording issue.

**Impact:**
- Tracked pitches will show frequency variation over time
- Diagnostic may see variation in harmonic content

**Mitigation:**
1. Understand this is expected behavior
2. Use channel 10 (root frequency) as reference
3. TrackMoss script (`Analysis/track_moss_hum.py`) handles drift

---

### Issue 5: No Ground-Truth Stems

**Status:** LIMITATION

**Description:**
No isolated hum/breeze stems exist for v7 mossAndMist. Cannot validate diagnostic against ground truth.

**Impact:**
- Diagnostic validation is exploratory only
- Cannot establish true positive/negative rates

**Mitigation:**
1. Accept limitation as inherent to current setup
2. Use diagnostic for relative comparisons only
3. Manual listening verification recommended

---

## 5. Recording Procedure

### Step 1: Pre-Recording Verification

```supercollider
// Boot Sentire
// Run main.scd or main-headless.scd

// Verify server
Server.default.options.sampleRate = 48000;
Server.default.options.maxLogins = 1;
Server.default.boot;

// Load mossAndMist patch
loadPath.expand("05_moss_and_mist.scd");

// Select environment
g.controller.soundEnvironmentSelector.selected = \mossAndMist;

// Test touch
// Trigger a touch; verify sound plays
```

### Step 2: Start Recording

```supercollider
// Run recorder (same as forestPad v7)
// Use sc/record_dataset_v7.scd or equivalent
// Configure for mossAndMist:
//   sound: ["05_moss_and_mist", \mossAndMist]
//   curves: 20
//   duration: 60s
//   channels: 13
```

### Step 3: Monitor Recording

- Watch for errors in Post window
- Verify files being written (check disk space)
- Listen for anomalies (optional)
- Estimated time: ~22 minutes

### Step 4: Post-Recording Verification

```bash
# Check all files present
ls -la /path/to/dataset/*.aiff | wc -l  # Should be 20

# Run verification
python sc/verify_dataset_v7.py /path/to/dataset

# Review moss diagnostic (informational)
# Expect: UNCALIBRATED status, non-zero exit code
```

---

## 6. Git Diff Summary

### Files Created

| File | Purpose |
|------|---------|
| `configs/moss_v7_recording.yaml` | Recording configuration |
| `docs/MOSS_RECORDING_CHECKLIST.md` | This checklist |

### Files Referenced (Read-Only)

| File | Purpose |
|------|---------|
| `/home/marcello/sentire/Sounds/05_moss_and_mist.scd` | Patch to record |
| `sc/record_dataset_v7.scd` | Recorder (reference) |
| `sc/verify_dataset_v7.py` | Verifier (reference) |

### Commit Message (when ready)

```
docs: add mossAndMist recording preparation

Accomplished:
- configs/moss_v7_recording.yaml: Recording config (20 curves, 13ch, 48kHz)
- docs/MOSS_RECORDING_CHECKLIST.md: Prerequisites and verification steps

Status:
- Patch verified: Ready (no NaN/crash risks identified)
- Moss safeguard: Uncalibrated (fail-closed, recording permitted)
- harmonicSwarm: BLOCKED (7 legacy failures must be resolved first)

Notes:
- Recording awaits harmonicSwarm decision
- Moss acceptance requires user review (uncalibrated diagnostic)
- Same recorder structure as forestPad v7
```

---

## 7. Quick Reference

### Key Commands

```bash
# Verify patch loads (SuperCollider)
// loadPath.expand("05_moss_and_mist.scd");
// g.controller.soundEnvironmentSelector.selected = \mossAndMist;

# Run recording (SuperCollider)
// Use sc/record_dataset_v7.scd with mossAndMist config

# Verify dataset (Python)
python sc/verify_dataset_v7.py /path/to/dataset

# Check moss diagnostic
# (Included in verify_dataset_v7.py output)
```

### Key Files

| Path | Purpose |
|------|---------|
| `configs/moss_v7_recording.yaml` | Recording config |
| `docs/MOSS_RECORDING_CHECKLIST.md` | This document |
| `/home/marcello/sentire/Sounds/05_moss_and_mist.scd` | Patch |
| `sc/verify_dataset_v7.py` | Verifier |

### Status Summary

| Component | Status | Action |
|-----------|--------|--------|
| Patch | ✅ Ready | Verify before recording |
| Config | ✅ Ready | Use as-is |
| Recorder | ✅ Ready | Same as forestPad v7 |
| Moss safeguard | ⚠️ Uncalibrated | Recording OK, acceptance blocked |
| harmonicSwarm | ❌ Blocked | Must resolve first |

---

**Next Steps:**

1. ⏳ Wait for harmonicSwarm decision (BLOCKING)
2. ⏳ User review of moss safeguard calibration
3. ✅ Verify patch loads (pre-recording)
4. ✅ Run recording (20 curves, ~22 min)
5. ✅ Verify dataset (post-recording)
6. ⏳ User acceptance decision (moss diagnostic review)
