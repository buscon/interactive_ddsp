# forestPad Calibration Protocol

**Branch:** `orch/forestpad-phase2-w/2-calibration`  
**Document type:** Calibration specification (design only, not execution authorization)  
**Runtime PASS status:** DISABLED pending independently reviewed calibration  
**Date:** 14 December 2026  

---

## Executive Summary

This document specifies the calibration criteria required to enable runtime PASS verdicts for forestPad stability testing. It distinguishes:

1. **Independently checkable observed facts** — concrete values from the listening milestone archive
2. **Unknowns requiring calibration** — semantics not yet established
3. **Tentative future methods** — proposed validation approaches requiring separate high-level review

**Critical constraint:** This document describes calibration *design only*. Execution of live JACK/audio tests requires a separately reviewed plan and explicit user authorization. Never play five-channel captures directly (channel 0 contains unscaled f0 control up to 220 Hz, not normalized audio).

---

## 1. Provenance and Source References

### 1.1 Listening Milestone Archive

**Location:** `/home/marcello/Documents/polyddsp-runs/forestpad-milestone-20261214/`

| File | SHA-256 | Purpose |
|------|---------|---------|
| `listening/forestpad_generated_mono.wav` | `e9331a2c7f00c2f0ca4efa78db06b786ca96f784f4d1d63c27416ff8ba6c9723` | Accepted model audio (mono) |
| `listening/forestpad_timeline.png` | `063ea1e7764509729fed37e6891e2b31ef9b0b530b59f40cdbbbe4eb2f4664d8` | Waveform + control visualization |
| `listening/forestpad_controls_sonified_stereo.wav` | `fbb4e0d37c440f3eaf4055b14102746f17cde5f09b4bd22f87235c5c29b9e345` | Synthetic control reference only |
| `run/capture.wav` | `9c960127a3ea07f5c275adea04eee890421224582806dd23dd2ab75ea2545d70` | Five-channel raw capture (DO NOT PLAY) |
| `run/report.json` | See §1.2 | Harness verdict and metadata |
| `run/meta.json` | `{"probe_completed": true, ...}` | Probe completion status |
| `run/progress.txt` | 8 lines | Boot/recording timeline |

**Source:** Handoff document `/home/marcello/Documents/interactive_ddsp/docs/FORESTPAD_HANDOFF_20261214.md` §4.

### 1.2 Model

| Path | SHA-256 |
|------|---------|
| `/home/marcello/Documents/polyddsp-runs/export/forestPad.ts` | `2d61e6704596a864a5505173cbfb8fdbdbd8afc5c410d31cbf199125ec3bdcf0` |

**Source:** `FORESTPAD_HANDOFF_20261214.md` §4; `report.json` field `model_sha256`.

### 1.3 Run Configuration (Observed)

From `run/report.json`:

```json
{
  "mode": "continuous",
  "port": 45808,
  "jack_server": "default",
  "jack_client_name": "forestpad_91c3090224",
  "nn_buffer": 1024,
  "nn_warmup": 4,
  "jack_configuration": {
    "server": "default",
    "sample_rate": 48000,
    "period_frames": 256
  }
}
```

### 1.4 Capture Metadata (Observed)

From `run/report.json` field `checks`:

```json
{
  "frames": 865024,
  "channels": 5,
  "sample_rate": 48000,
  "format": "WAV",
  "subtype": "FLOAT",
  "duration_s": 18.021333333333335,
  "all_samples_finite": true,
  "max_abs_sample": 220.0
}
```

**Note:** `max_abs_sample: 220.0` confirms channel 0 contains f0 in Hz (unscaled), not normalized audio.

### 1.5 Control Coupling Verification (Observed)

From `listening/manifest.json`:

```json
{
  "coupling_max_gate_minus_proximity": 0.0,
  "generated_peak": 0.3874260187149048
}
```

**Interpretation:** Sample-wise verification found `max(touch_gate - proximity) = 0`, satisfying the control semantics rule that active touch requires proximity = 1.

**Source:** `FORESTPAD_CONTROL_SEMANTICS.md` — "For generated or recorded test controls, verify sample-wise that `proximity >= touch_gate - 1e-6`."

### 1.6 Process Timeline (Observed)

From `run/progress.txt`:

```
starting
booted
model_loaded
recording
heartbeat elapsed=5
heartbeat elapsed=10
heartbeat elapsed=15
capture_closed wall=18.032519406
```

**Wall-clock vs frame duration:** 18.032519406 s (wall) vs 18.021333 s (frames at 48 kHz). Difference ≈ 11 ms unaccounted.

### 1.7 Monitoring Statistics (Observed)

From `run/report.json` field `monitoring`:

```json
{
  "snapshots": 272,
  "scans": 329,
  "sclang_identified_s": 0.000918,
  "scsynth_identified_s": 0.6063,
  "quiet_s": 0.254677,
  "close_verified": true,
  "observed_exit_code": 0,
  "reaped_exit_code": 0
}
```

**Interpretation:** Observer polled 329 times over ~18 s ≈ 18 Hz scan rate. 272 successful port snapshots.

### 1.8 Memory RSS (Observed)

From `run/report.json`:

```json
{
  "scsynth_rss_kib_max": 296772,
  "scsynth_rss_samples": 272
}
```

**Observed peak:** 296,772 KiB ≈ 290 MiB. Sampled 272 times (once per successful snapshot).

---

## 2. Unknowns Requiring Calibration

### 2.1 DiskOut Boundaries

**Current status:** UNRESOLVED  
**Source:** `report.json` field `unresolved` — "DiskOut frame multiple and final partial-buffer/tail behavior"  
**Source:** `scripts/forestpad_stability/verify_wav.py` line 14 — same text in `UNRESOLVED` tuple

**What is unknown:**
- Exact DiskOut buffer size used (probe allocates 65536 frames, §1.4)
- Whether final partial buffer is flushed
- How trailing silence or truncated frames are handled
- Relationship between `DiskOut.ar(bufnum, In.ar(busnum, 5))` and actual file length

**Probe code reference:** `scripts/forestpad_stability/stability_probe.scd` lines 183-187:
```supercollider
diskBuf = Buffer.alloc(server, 65536, 5);
...
diskBuf.write(probePath, "wav", "float", 0, 0, true);
```

**Calibration requirement:** Independent verification that 865,024 frames matches expected DiskOut behavior for 18.021333 s at 48 kHz with 65,536-frame circular buffer.

**Offline calculation:**
```
865024 frames / 48000 Hz = 18.021333... s ✓
65536 / 48000 = 1.365333... s per buffer cycle
18.021333 / 1.365333 ≈ 13.2 cycles
```

**Red flag:** If DiskOut wraps mid-write without proper flush, final ~0.2 cycles (~275 ms) could be corrupted or truncated.

---

### 2.2 Marker Alignment and Shape

**Current status:** UNRESOLVED  
**Source:** `report.json` field `unresolved` — "Impulse.kr/K2A marker timing, shape, and detection threshold"  
**Source:** `verify_wav.py` line 15 — "marker onset/count/spacing semantics"

**What is unknown:**
- Exact sample positions of marker impulses
- Whether `Impulse.kr(1/60)` (cycle mode) or `LFPulse.kr(0.05, 0.5, 0.5)` (continuous mode) aligns with audio frame boundaries
- K2A conversion delay (one control cycle = 256 frames at block size 256)
- Detection threshold for marker presence in channel 4

**Probe code reference:** `stability_probe.scd` lines 64-82:
```supercollider
markkr = Impulse.kr(markerRate);  // markerRate = 1/60 in continuous mode
...
marka = K2A.ar(markkr);
...
output = NN(\fp, \forward).ar([f0a, sensa, gatea], ...);
Out.ar(busIndex, [output, f0a, sensa, gatea, marka]);
```

**Channel layout (5 channels):**
- Channel 0: f0_Hz (0-220, unscaled)
- Channel 1: proximity (0.2-0.9 in listening run)
- Channel 2: touch_gate (0 or 1)
- Channel 3: NN.ar output (audio, peak 0.387 in listening run)
- Channel 4: marker (Impulse.kr via K2A)

**Calibration requirement:** Sample-accurate marker detection algorithm with known false-positive rate.

---

### 2.3 Initial vs Steady Latency

**Current status:** UNRESOLVED  
**Source:** `report.json` field `unresolved` — "model-specific RMS, leading latency, gap semantics, and gate response thresholds"

**What is unknown:**
- NN warmup = 4 (configured) but actual samples discarded
- Buffering delay from `NN.ar(..., bufferSize: 1024, warmup: 4)`
- Control-to-audio latency (f0/proximity/touch change → audio response)
- Whether first 4 × 1024 = 4096 frames are valid audio or silence

**Probe code reference:** `stability_probe.scd` lines 17-18:
```supercollider
bufSize = ("FP_STAB_BUFSIZE".getenv ? "1024").asInteger;
warmup = ("FP_STAB_WARMUP".getenv ? "4").asInteger;
```

**Offline calculation:**
```
NN buffer: 1024 frames = 21.333 ms at 48 kHz
Warmup: 4 buffers = 4096 frames = 85.333 ms
Block size: 256 frames = 5.333 ms
Minimum control-to-audio latency: ≥ 1 block = 5.333 ms
```

**Calibration requirement:** Measure step response (touch_gate 0→1) and quantify steady-state vs transient latency.

---

### 2.4 Control Coupling and Missing Touch

**Current status:** VERIFIED for listening run, requires ongoing validation  
**Source:** `FORESTPAD_CONTROL_SEMANTICS.md` — "proximity >= touch_gate - 1e-6"  
**Source:** `listening/manifest.json` — `coupling_max_gate_minus_proximity: 0.0`

**What is known (listening run):**
- Sample-wise check: `max(touch_gate - proximity) = 0.0` ✓
- Proximity = 1 wherever touch_gate ≥ 0.999999 (411,907 frames)

**What requires validation:**
- Physical TouchOSC/Sentire streams (not yet validated against rule)
- Whether synthetic fixture `proximity = max(proximity_sweep, touch_gate)` matches real controller behavior
- Edge cases: touch release, proximity fade, sensor noise

**Source:** `FORESTPAD_HANDOFF_20261214.md` §3 — earlier scratch capture had "proximity zero during touch" (physically unrealistic, not generalized).

**Calibration requirement:** Automated coupling check for all future captures; flag any `touch_gate > proximity + 1e-6`.

---

### 2.5 RMS/Peak/Gap/Dropout and Release

**Current status:** UNRESOLVED  
**Source:** `report.json` field `unresolved` — "model-specific RMS, leading latency, gap semantics, and gate response thresholds"

**What is known (listening run):**
- Generated peak: 0.387426 (channel 3, from `listening/manifest.json`)
- Proximity range: 0.2 to 0.9 (sweep, from `stability_probe.scd` line 66)
- Touch pattern: LFPulse at 0.05 Hz, 50% duty (lines 68-70)

**What is unknown:**
- RMS amplitude expectations for given proximity/touch inputs
- Acceptable dropout duration (audio gaps during continuous touch)
- Release tail behavior (touch 1→0 → decay time)
- Gap semantics: is silence between pulses expected or a defect?

**Probe code reference:** `stability_probe.scd` lines 65-70:
```supercollider
senskr = Line.kr(0.2, 0.9, (duration - 30).max(5));  // proximity sweep
gatekr = if(cycleMode) {
    Line.kr(0, 1, 0.2) >= 0.5
} {
    LFPulse.kr(0.05, 0.5, 0.5)  // 20-second period, 50% duty = 10s on, 10s off
};
```

**Offline calculation (listening run, 18 s continuous mode):**
```
LFPulse.kr(0.05, 0.5, 0.5):
  Period: 1/0.05 = 20 s
  Phase: 0.5 (starts at midpoint)
  Width: 0.5 (50% duty)
Expected: touch high for ~10 s, low for ~10 s
Actual run: 18 s, so ~8-9 s touch, ~9-10 s silence
```

**Calibration requirement:** Define RMS/peak thresholds per proximity value; specify acceptable dropout duration and release envelope.

---

### 2.6 RSS Baselines and Trend

**Current status:** OBSERVED only, no thresholds  
**Source:** `report.json` — `scsynth_rss_kib_max: 296772`, `scsynth_rss_samples: 272`  
**Source:** `verify_wav.py` line 45 — "memory RSS is observed only; no leak threshold or synth-count baseline is implemented"

**What is known (listening run):**
- Peak RSS: 296,772 KiB ≈ 290 MiB
- Samples: 272 (one per successful snapshot)
- Duration: 18.021333 s

**What is unknown:**
- Acceptable RSS growth rate (KiB/s)
- Baseline RSS at t=0 vs t=end
- Memory leak detection threshold
- Synth count baseline (not implemented)

**Offline calculation:**
```
If RSS linear growth from 0 to 290 MiB over 18 s:
  Growth rate: 290 / 18 ≈ 16 MiB/s (UNACCEPTABLE if real)
More likely: initial allocation + small growth
Need: t=0 RSS, t=end RSS, slope
```

**Calibration requirement:** Establish baseline RSS for 10-minute test; define leak threshold (e.g., >1 MiB/min growth = FAIL).

---

### 2.7 Clock Drift/Uncertainty

**Current status:** UNRESOLVED  
**Source:** `report.json` field `unresolved` — "continuous capture clock/frame drift acceptance"  
**Source:** `verify_wav.py` line 16 — "capture clock drift acceptance"

**What is known (listening run):**
- Wall-clock duration: 18.032519406 s (`progress.txt`)
- Frame duration: 18.021333 s (`report.json`)
- Difference: 11.186 ms (0.062% drift)

**What is unknown:**
- Acceptable drift threshold (ms per minute)
- Source of drift: JACK sample clock vs system clock vs SC scheduler
- Whether 11 ms over 18 s is normal or indicates a problem

**Offline calculation:**
```
Drift rate: 11.186 ms / 18.021333 s = 0.62 ms/s = 37 ms/min
Projected 10-minute drift: 370 ms (6.2 s at 60 BPM)
```

**Calibration requirement:** Define maximum acceptable drift (e.g., <10 ms/min for musical applications).

---

### 2.8 Observer/Routing Limits

**Current status:** BEST-EFFORT ONLY  
**Source:** `report.json` field `monitoring.observation` — "best effort; transient routes cannot be excluded"  
**Source:** `jack_observer.py` docstring — "Graph queries are not atomic and are supplemented by callbacks and repeated checks"

**What is known:**
- Observer polls at ~18 Hz (329 scans / 18 s)
- 272 successful snapshots (57 failed or skipped)
- Uses `jack_get_ports()` and `jack_port_get_all_connections()`

**What is unknown:**
- False-negative rate for transient routing changes
- Minimum connection duration detectable
- Whether 57 missed snapshots indicate observer lag or no change

**Source:** `jack_observer.py` lines 204-221 — snapshot checks port existence, type, direction, connections.

**Calibration requirement:** Document observer limitations explicitly; do not claim "no routing changes" without quantifying detection limits.

---

### 2.9 Physical Controller Validation

**Current status:** NOT VALIDATED  
**Source:** `FORESTPAD_HANDOFF_20261214.md` §8 — "Separately validate real physical controller/TouchOSC/Sentire streams against touch-implies-proximity"

**What is unknown:**
- Whether real TouchOSC/sensor streams satisfy `proximity >= touch_gate`
- Sensor noise characteristics
- Latency from physical touch to OSC message to SC control
- Whether synthetic fixture matches real controller behavior

**Calibration requirement:** Record real controller streams; verify coupling rule sample-wise; document any violations.

---

## 3. Tentative Future Methods (Design Only)

**WARNING:** The following are proposed validation approaches. Execution requires separately reviewed plan and explicit user authorization. Do not run live JACK/audio tests based on this document alone.

### 3.1 200-Cycle Test Design

**Proposed configuration:**
- Mode: `cycle` (LFPulse replaced with single touch per cycle)
- Cycles: 200
- Expected duration: ~200 × (touch + gap) seconds
- Marker: One impulse per cycle for alignment verification

**Calibration checks:**
1. Count markers in channel 4; expect 200 ± tolerance
2. Measure inter-onset intervals; expect consistent spacing
3. Verify coupling rule for all touch events
4. Track RSS growth over test duration

**Red flags:**
- Marker count ≠ 200
- Coupling violation (touch without proximity)
- RSS growth > threshold
- Non-finite samples

### 3.2 Ten-Minute Continuous Test Design

**Proposed configuration:**
- Mode: `continuous` (LFPulse at 0.05 Hz)
- Duration: 600 s
- Expected frames: 600 × 48000 = 28,800,000

**Calibration checks:**
1. Frame count matches expected (± drift tolerance)
2. All samples finite
3. Peak amplitude within expected range
4. RSS growth rate < threshold
5. No ERROR/WARNING in sclang log
6. Marker rate matches 1/60 Hz (± drift)

**Red flags:**
- Frame count mismatch > tolerance
- Any NaN/Inf samples
- Log errors or keyword warnings
- Server crash (nonzero exit code)
- Coupling violations

### 3.3 Synthetic vs Physical Distinction

**Synthetic (fixture-generated):**
- Controls from `Line.kr`, `LFPulse.kr`, `Impulse.kr`
- Perfect coupling (by construction)
- Known timing (SC control rate)
- Use: harness self-test, regression detection

**Physical (real controller):**
- Controls from OSC/MIDI/sensors
- Coupling must be verified
- Timing includes network/hardware latency
- Use: final validation before deployment

**Red flag:** Treating synthetic test results as evidence of physical controller behavior.

---

## 4. Reproducible Offline Calculations

### 4.1 Frame Duration

```python
frames = 865024
sample_rate = 48000
duration_s = frames / sample_rate  # 18.021333...
```

### 4.2 Coupling Verification

```python
import numpy as np
# Load channels 1 (proximity) and 2 (touch_gate)
proximity = capture[:, 1]
touch_gate = capture[:, 2]
max_violation = np.max(touch_gate - proximity)  # Expected: 0.0
assert max_violation < 1e-6, "Coupling rule violated"
```

### 4.3 Marker Detection

```python
# Channel 4 contains K2A(Impulse.kr(1/60))
markers = capture[:, 4]
# Impulse.kr produces 1.0 at onset, 0.0 otherwise
marker_frames = np.where(markers > 0.5)[0]
# Expected: ~18 s × (1/60) Hz ≈ 0.3 markers (i.e., 0 or 1 in 18 s)
```

### 4.4 RSS Growth Rate

```python
# From report.json monitoring.scsynth_rss_kib_max and duration
peak_rss_kib = 296772
duration_s = 18.021333
# If linear from 0 (unlikely), growth = peak / duration
# More realistic: measure delta from t=0 to t=end
```

### 4.5 Clock Drift

```python
wall_clock_s = 18.032519406  # From progress.txt
frame_duration_s = 865024 / 48000  # 18.021333...
drift_ms = (wall_clock_s - frame_duration_s) * 1000  # 11.186 ms
drift_rate_ms_per_min = drift_ms / (frame_duration_s / 60)  # 37.2 ms/min
```

---

## 5. Red Flags Summary

| Symptom | Interpretation | Source |
|---------|---------------|--------|
| `max_abs_sample > 1.0` | Expected (channel 0 is f0 in Hz, up to 220) | `report.json` |
| `touch_gate > proximity + 1e-6` | Physically unrealistic; coupling rule violated | `FORESTPAD_CONTROL_SEMANTICS.md` |
| Marker count ≠ expected | Clock drift or detection failure | §2.2 |
| RSS growth > 1 MiB/min | Potential memory leak | §2.6 |
| Drift > 10 ms/min | Clock synchronization issue | §2.7 |
| `log_errors` non-empty | SuperCollider runtime error | `verify_wav.py` |
| `log_keyword_warning` true | Unknown keyword argument (typo/mismatch) | `verify_wav.py` |
| Server exit code ≠ 0 | Crash or intentional shutdown | `report.json` |
| Non-finite samples | NaN/Inf in audio (DSP bug) | `verify_wav.py` |
| Channel count ≠ 5 | Wrong capture format | `verify_wav.py` |

---

## 6. Runtime PASS Status

**Current status:** DISABLED

From `verify_wav.py` lines 162-167:
```python
checks["inconclusive_reason"] = (
    "runtime PASS is disabled pending independent pilot-result review and "
    "explicit approval of validated frame, marker, clock, and signal criteria"
)
return "INCONCLUSIVE", checks
```

**Enabling PASS requires:**
1. Independently reviewed calibration artifact (not just metadata approval)
2. Validated frame boundaries (DiskOut behavior)
3. Validated marker semantics (detection algorithm, expected count)
4. Validated clock drift tolerance
5. Validated signal thresholds (RMS, peak, coupling, dropout)
6. Explicit user authorization

**Note:** `report.json` field `checks.calibration_present_and_approved` checks metadata only; §1.3 of `report.json` notes "Approval metadata does not establish semantic validity by itself."

---

## 7. Execution Constraints

**DO NOT:**
- Run live JACK/audio tests without separately reviewed plan
- Merge or push without user proof gate
- Play five-channel `capture.wav` directly (channel 0 is unscaled f0)
- Treat synthetic test results as physical controller validation
- Assume `/tmp/opencode/` paths are durable (use `/home/marcello/Documents/polyddsp-runs/`)

**DO:**
- Verify source hashes before copying
- Run offline tests with `JACK_NO_START_SERVER=1`
- Distinguish observed facts from unknowns from tentative methods
- Cite concrete source paths and values
- Obtain high-level model review before live tests

---

## 8. Document Provenance

**Author:** SAIA Qwen3.5-397B-A17B (subagent)  
**Date:** 14 December 2026  
**Worktree:** `/tmp/opencode/forestpad-phase2-calibration`  
**Branch:** `orch/forestpad-phase2-w/2-calibration`  

**Sources reviewed:**
- `/home/marcello/Documents/interactive_ddsp/docs/FORESTPAD_HANDOFF_20261214.md`
- `/home/marcello/Documents/interactive_ddsp/docs/FORESTPAD_CONTROL_SEMANTICS.md`
- `/home/marcello/Documents/polyddsp-runs/forestpad-milestone-20261214/run/report.json`
- `/home/marcello/Documents/polyddsp-runs/forestpad-milestone-20261214/listening/manifest.json`
- `/home/marcello/Documents/polyddsp-runs/forestpad-milestone-20261214/run/progress.txt`
- `/home/marcello/Documents/polyddsp-runs/forestpad-milestone-20261214/run/meta.json`
- `/tmp/opencode/forestpad-short-pilot-monitor/scripts/forestpad_stability/run_harness.py`
- `/tmp/opencode/forestpad-short-pilot-monitor/scripts/forestpad_stability/verify_wav.py`
- `/tmp/opencode/forestpad-short-pilot-monitor/scripts/forestpad_stability/stability_probe.scd`
- `/tmp/opencode/forestpad-short-pilot-monitor/scripts/forestpad_stability/jack_observer.py`

**Gaps identified:**
- No `progress.txt` in milestone archive root (only in `run/`)
- Writer worktree `/tmp/opencode/forestpad-preserve-writer` no longer exists (ephemeral)
- Physical controller validation not yet performed
- No established RSS baseline or leak threshold
- No established clock drift tolerance

---

## Appendix A: File Checklist for Calibration Review

| File | Status | Location |
|------|--------|----------|
| Five-channel capture | Present | `milestone-20261214/run/capture.wav` |
| Mono listening audio | Present | `milestone-20261214/listening/forestpad_generated_mono.wav` |
| Control sonification | Present | `milestone-20261214/listening/forestpad_controls_sonified_stereo.wav` |
| Timeline plot | Present | `milestone-20261214/listening/forestpad_timeline.png` |
| Harness report | Present | `milestone-20261214/run/report.json` |
| Probe metadata | Present | `milestone-20261214/run/meta.json` |
| Progress log | Present | `milestone-20261214/run/progress.txt` |
| SHA256 manifest | Present | `milestone-20261214/SHA256SUMS` |
| Control semantics doc | Present | `interactive_ddsp/docs/FORESTPAD_CONTROL_SEMANTICS.md` |
| Handoff document | Present | `interactive_ddsp/docs/FORESTPAD_HANDOFF_20261214.md` |
| Monitored harness | Preserved | `orch/forestpad-preserve-w/1-harness` branch |

---

## Appendix B: Glossary

| Term | Definition |
|------|------------|
| **Coupling rule** | `proximity >= touch_gate - 1e-6`; active touch requires proximity = 1 |
| **DiskOut** | SuperCollider UGen for writing audio to disk; circular buffer behavior |
| **K2A** | Control-rate to audio-rate conversion (one block delay) |
| **NN.ar** | `nn.ar` SuperCollider extension for running TorchScript models |
| **Observer** | `JackObserver` class monitoring JACK graph without creating ports |
| **RSS** | Resident Set Size (memory usage in KiB) |
| **Synthetic** | Fixture-generated controls (Line.kr, LFPulse.kr, etc.) |
| **Physical** | Real controller/sensor streams (TouchOSC, Entire, etc.) |
