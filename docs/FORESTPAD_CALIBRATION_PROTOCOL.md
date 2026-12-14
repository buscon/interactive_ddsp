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

**Critical constraint:** This document describes calibration *design only*. Execution of live JACK/audio tests requires a separately reviewed plan and explicit user authorization. Never play five-channel captures directly (channel 0 contains NN.ar audio output, not normalized for direct playback; other channels contain controls).

---

## 1. Provenance and Source References

### 1.1 Listening Milestone Archive

**Location:** `/home/marcello/Documents/polyddsp-runs/forestpad-milestone-20261214/`

| File | SHA-256 | Purpose |
|------|---------|---------|
| `listening/forestpad_generated_mono.wav` | `e9331a2c7f00c2f0ca4efa78db06b786ca96f784f4d1d63c27416ff8ba6c9723` | Accepted model audio (mono, extracted from capture) |
| `listening/forestpad_timeline.png` | `063ea1e7764509729fed37e6891e2b31ef9b0b530b59f40cdbbbe4eb2f4664d8` | Waveform + control visualization |
| `listening/forestpad_controls_sonified_stereo.wav` | `fbb4e0d37c440f3eaf4055b14102746f17cde5f09b4bd22f87235c5c29b9e345` | Synthetic control reference only |
| `run/capture.wav` | `9c960127a3ea07f5c275adea04eee890421224582806dd23dd2ab75ea2545d70` | Five-channel raw capture (DO NOT PLAY directly) |
| `run/report.json` | See §1.3 | Harness verdict and metadata |
| `run/meta.json` | See §1.4 | Probe completion status |
| `run/progress.txt` | 8 lines | Boot/recording timeline |

**Source:** Handoff document `/home/marcello/Documents/interactive_ddsp/docs/FORESTPAD_HANDOFF_20261214.md` §4.

### 1.2 Model

| Path | SHA-256 |
|------|---------|
| `/home/marcello/Documents/polyddsp-runs/export/forestPad.ts` | `2d61e6704596a864a5505173cbfb8fdbdbd8afc5c410d31cbf199125ec3bdcf0` |

**Source:** `FORESTPAD_HANDOFF_20261214.md` §4; `report.json` field `model_sha256`.

### 1.3 Run Configuration (Observed)

From `run/report.json` — verified keys:

```json
{
  "mode": "continuous",
  "port": 45808,
  "jack_server": "default",
  "jack_client_name": "forestpad_91c3090224",
  "nn_buffer": 1024,
  "nn_warmup": 4,
  "output": "/tmp/opencode/forestpad-touch-coupled.9mLI9Ewq/run",
  "jack_configuration": {
    "server": "default",
    "sample_rate": 48000,
    "period_frames": 256
  }
}
```

### 1.4 Capture Metadata (Observed)

From `run/report.json` field `checks` — verified keys:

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

**Note:** `max_abs_sample: 220.0` indicates at least one channel contains unscaled values up to 220 (consistent with f0_Hz control in channel 1).

### 1.5 Five-Channel Probe Layout (From Source)

From `scripts/forestpad_stability/stability_probe.scd` line 81:

```supercollider
Out.ar(busIndex, [output, f0a, sensa, gatea, marka]);
```

**Channel order (zero-indexed):**
- **Channel 0:** `output` — NN.ar audio output (model synthesis)
- **Channel 1:** `f0a` — f0_Hz control (DC.kr(220.0) in listening run)
- **Channel 2:** `sensa` — proximity/sensor control (Line.kr sweep 0.2→0.9)
- **Channel 3:** `gatea` — touch_gate (LFPulse or Line.kr)
- **Channel 4:** `marka` — marker impulse (Impulse.kr via K2A)

**Source:** `stability_probe.scd` lines 64-82 (fixture function definition).

### 1.6 Control Coupling Verification (Observed)

From `listening/manifest.json`:

```json
{
  "coupling_max_gate_minus_proximity": 0.0,
  "generated_peak": 0.3874260187149048
}
```

**Interpretation:** Sample-wise verification of captured controls found `max(touch_gate - proximity) = 0.0`.

**Source:** `FORESTPAD_CONTROL_SEMANTICS.md` — rule: `proximity >= touch_gate - 1e-6`.

**Limitation:** This check alone does not establish test non-vacuity (e.g., all-zero controls would also satisfy). The handoff document separately reports verified touch plateaus and proximity = 1 during active touch (411,907 frames). See `FORESTPAD_HANDOFF_20261214.md` §3.

### 1.7 Process Timeline (Observed)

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

**Observed durations:**
- Wall-clock (progress.txt): 18.032519406 s
- Frame-based (report.json): 18.021333 s (865,024 / 48,000)

**Note:** These measure different boundaries (boot-to-close vs. file duration) and are not directly comparable for clock drift analysis.

### 1.8 Monitoring Statistics (Observed)

From `run/report.json` field `monitoring` — verified keys:

```json
{
  "snapshots": 272,
  "scans": 329,
  "sclang_identified_s": 0.000918,
  "scsynth_identified_s": 0.6063,
  "quiet_s": 0.254677,
  "close_verified": true,
  "observed_exit_code": 0,
  "reaped_exit_code": 0,
  "observation": "best effort; transient routes cannot be excluded"
}
```

**Source verification:** Keys match raw `report.json`. Do not assume scans cover only capture wall time or that RSS samples equal snapshot count.

### 1.9 Memory RSS (Observed)

From `run/report.json`:

```json
{
  "scsynth_rss_kib_max": 296772,
  "scsynth_rss_samples": 272
}
```

**Observed peak:** 296,772 KiB ≈ 290 MiB. Sampled 272 times (timing unspecified in report).

---

## 2. Unknowns Requiring Calibration

### 2.1 DiskOut Boundaries

**Current status:** UNRESOLVED
**Source:** `report.json` field `unresolved` — "DiskOut frame multiple and final partial-buffer/tail behavior"
**Source:** `scripts/forestpad_stability/verify_wav.py` line 14 — same text in `UNRESOLVED` tuple

**What is unknown:**
- Exact DiskOut buffer size behavior during circular write
- Whether final partial buffer is flushed
- How trailing frames are handled
- Relationship between buffer wraps and file length

**Probe code reference:** `stability_probe.scd` lines 183-187:
```supercollider
diskBuf = Buffer.alloc(server, 65536, 5);
...
diskBuf.write(probePath, "wav", "float", 0, 0, true);
```

**Calibration requirement:** Independent verification of DiskOut boundary behavior for long captures.

---

### 2.2 Marker Alignment and Shape

**Current status:** UNRESOLVED
**Source:** `report.json` field `unresolved` — "Impulse.kr/K2A marker timing, shape, and detection threshold"
**Source:** `verify_wav.py` line 15 — "marker onset/count/spacing semantics"

**What is unknown:**
- Exact sample positions of marker impulses
- K2A conversion timing characteristics (uncalibrated)
- Detection threshold for marker presence in channel 4
- Marker rate per mode (requires source verification)

**Probe code reference:** `stability_probe.scd` lines 73-77, 155-157:
```supercollider
markkr = Impulse.kr(markerRate);
...
marka = K2A.ar(markkr);
...
// continuous mode: markerRate = 1/60
```

**Channel layout:** Marker is in channel 4 (see §1.5).

**Calibration requirement:** Sample-accurate marker detection algorithm with characterized timing.

---

### 2.3 Initial vs Steady Latency

**Current status:** UNRESOLVED
**Source:** `report.json` field `unresolved` — "model-specific RMS, leading latency, gap semantics, and gate response thresholds"

**What is unknown:**
- NN warmup = 4 (configured) but actual samples discarded
- Buffering delay from `NN.ar(..., bufferSize: 1024, warmup: 4)`
- Control-to-audio latency (f0/proximity/touch change → audio response)
- Whether first warmup frames are valid audio or silence

**Probe code reference:** `stability_probe.scd` lines 17-18:
```supercollider
bufSize = ("FP_STAB_BUFSIZE".getenv ? "1024").asInteger;
warmup = ("FP_STAB_WARMUP".getenv ? "4").asInteger;
```

**Calibration requirement:** Measure step response and quantify latency characteristics.

---

### 2.4 Control Coupling and Missing Touch

**Current status:** VERIFIED for listening run, requires ongoing validation
**Source:** `FORESTPAD_CONTROL_SEMANTICS.md` — "proximity >= touch_gate - 1e-6"
**Source:** `listening/manifest.json` — `coupling_max_gate_minus_proximity: 0.0`

**What is known (listening run):**
- Sample-wise check: `max(touch_gate - proximity) = 0.0`
- Handoff reports proximity = 1 during active touch (411,907 frames)

**What requires validation:**
- Physical TouchOSC/Sentire streams (not yet validated against rule)
- Whether synthetic fixture matches real controller behavior
- Edge cases: touch release, proximity fade, sensor noise

**Source:** `FORESTPAD_HANDOFF_20261214.md` §3 — earlier scratch capture had "proximity zero during touch" (physically unrealistic, not generalized).

**Calibration requirement:** Automated coupling check for all future captures; flag any `touch_gate > proximity + 1e-6`.

---

### 2.5 RMS/Peak/Gap/Dropout and Release

**Current status:** UNRESOLVED
**Source:** `report.json` field `unresolved` — "model-specific RMS, leading latency, gap semantics, and gate response thresholds"

**What is known (listening run):**
- Generated peak: 0.387426 (from `listening/manifest.json`)
- Proximity range: 0.2 to 0.9 (sweep, from `stability_probe.scd` line 66)
- Touch pattern: LFPulse.kr(0.05, 0.5, 0.5) in continuous mode

**What is unknown:**
- RMS amplitude expectations for given proximity/touch inputs
- Acceptable dropout duration (audio gaps during continuous touch)
- Release tail behavior (touch 1→0 → decay time)
- Gap semantics: is silence between pulses expected or a defect?

**Calibration requirement:** Define RMS/peak thresholds per proximity value; specify acceptable dropout duration and release envelope.

---

### 2.6 RSS Baselines and Trend

**Current status:** OBSERVED only, no thresholds
**Source:** `report.json` — `scsynth_rss_kib_max: 296772`, `scsynth_rss_samples: 272`
**Source:** `verify_wav.py` — "memory RSS is observed only; no leak threshold or synth-count baseline is implemented"

**What is known (listening run):**
- Peak RSS: 296,772 KiB ≈ 290 MiB
- Samples: 272

**What is unknown:**
- Acceptable RSS growth rate
- Baseline RSS at t=0 vs t=end
- Memory leak detection threshold
- Synth count baseline (not implemented)

**Calibration requirement:** Establish baseline RSS for long tests; define leak threshold (TBD).

---

### 2.7 Clock Drift/Uncertainty

**Current status:** UNRESOLVED
**Source:** `report.json` field `unresolved` — "continuous capture clock/frame drift acceptance"
**Source:** `verify_wav.py` line 16 — "capture clock drift acceptance"

**What is known (listening run):**
- Wall-clock duration (progress.txt): 18.032519406 s
- Frame duration (report.json): 18.021333 s

**What is unknown:**
- Acceptable drift threshold
- Source of drift: JACK sample clock vs system clock vs SC scheduler
- Whether wall-clock and file duration share synchronized boundaries (they do not)

**Note:** Wall-clock time (capture_closed) and file duration measure different boundaries and cannot be directly compared for drift analysis without paired boundary synchronization.

**Calibration requirement:** Define drift measurement methodology and acceptable tolerance (TBD).

---

### 2.8 Observer/Routing Limits

**Current status:** BEST-EFFORT ONLY
**Source:** `report.json` field `monitoring.observation` — "best effort; transient routes cannot be excluded"
**Source:** `jack_observer.py` docstring — "Graph queries are not atomic and are supplemented by callbacks and repeated checks"

**What is known:**
- Observer scans: 329
- Successful snapshots: 272
- Uses `jack_get_ports()` and `jack_port_get_all_connections()`

**What is unknown:**
- False-negative rate for transient routing changes
- Minimum connection duration detectable
- Whether 57 missed scans indicate observer lag or no change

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

### 3.1 200-Cycle Test Design (Hypothesis)

**Proposed configuration:**
- Mode: `cycle` (single touch per cycle)
- Cycles: 200
- Marker: One impulse per cycle for alignment verification

**Note:** Expected marker count of 200 is a hypothesis subject to validated DiskOut boundaries and marker detection. DiskOut circular buffer behavior may affect final frame count and marker preservation.

**Calibration checks:**
1. Count markers in channel 4; hypothesis: 200 ± tolerance (TBD, requires validated detection)
2. Measure inter-onset intervals; hypothesis: consistent spacing (requires validated timing)
3. Verify coupling rule for all touch events
4. Track RSS growth over test duration

**Indicators requiring investigation:**
- Marker count significantly different from 200 (may indicate DiskOut/marker boundary issues)
- Coupling violation (touch without proximity)
- RSS growth exceeding threshold (TBD)
- Non-finite samples (requires root cause analysis)

### 3.2 Ten-Minute Continuous Test Design (Hypothesis)

**Proposed configuration:**
- Mode: `continuous` (LFPulse.kr(0.05, 0.5, 0.5))
- Duration: 600 s
- Hypothesized frames: 600 × 48000 = 28,800,000 (subject to DiskOut boundary validation)

**Note:** Expected frame count assumes DiskOut writes continuously without truncation. Actual frame count may differ based on DiskOut circular buffer behavior and final flush semantics.

**Calibration checks:**
1. Frame count compared to hypothesis (± tolerance TBD, requires DiskOut validation)
2. All samples finite
3. Peak amplitude within expected range (TBD)
4. RSS growth rate < threshold (TBD)
5. No ERROR/WARNING in sclang log
6. Marker rate matches configuration (± tolerance TBD, requires validated detection)

**Indicators requiring investigation:**
- Frame count significantly different from hypothesis (may indicate DiskOut boundary issue)
- Any NaN/Inf samples (requires root cause analysis; not necessarily DSP bug)
- Log errors or keyword warnings
- Server crash (nonzero exit code)
- Coupling violations

### 3.3 Synthetic vs Physical Distinction

**Synthetic (fixture-generated):**
- Controls from `Line.kr`, `LFPulse.kr`, `Impulse.kr`
- Original preserved fixture (`stability_probe.scd` in base commit) does NOT guarantee coupling; earlier runs exhibited proximity-zero-during-touch violations
- Corrected fixture under development aims to enforce coupling by construction
- Even with corrected fixture, actual recorded samples must be verified sample-wise
- Timing from SuperCollider control rate (uncalibrated)
- Use: harness self-test, regression detection (not physical controller validation)

**Physical (real controller):**
- Controls from OSC/MIDI/sensors
- Coupling must be verified sample-wise
- Timing includes network/hardware latency
- Use: final validation before deployment

**Red flag:** Treating synthetic test results (especially from uncorrected fixture) as evidence of physical controller behavior or model performance.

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
# Load channels 2 (proximity) and 3 (touch_gate) per §1.5
proximity = capture[:, 2]
touch_gate = capture[:, 3]
max_violation = np.max(touch_gate - proximity)  # Observed: 0.0 in listening run
# Note: max_violation = 0 alone does not prove non-vacuous test
```

### 4.3 Marker Detection

```python
# Channel 4 contains K2A(Impulse.kr(markerRate)) per §1.5
markers = capture[:, 4]
# Detection threshold and timing characteristics are UNCALIBRATED
# Expected count depends on mode and duration (verify source)
```

### 4.4 RSS Growth Rate

```python
# From report.json: scsynth_rss_kib_max, scsynth_rss_samples
# Baseline and threshold are TBD
# Requires t=0 and t=end measurements for slope calculation
```

---

## 5. Red Flags Summary

| Symptom | Interpretation | Source |
|---------|---------------|--------|
| `max_abs_sample > 1.0` | Expected (channel 1 is f0_Hz up to 220) | `report.json` |
| `touch_gate > proximity + 1e-6` | Physically unrealistic; coupling rule violated | `FORESTPAD_CONTROL_SEMANTICS.md` |
| Marker count ≠ expected | Detection failure or configuration mismatch | §2.2 |
| RSS growth > threshold (TBD) | Potential memory leak | §2.6 |
| Clock drift > tolerance (TBD) | Clock synchronization issue | §2.7 |
| `log_errors` non-empty | SuperCollider runtime error | `verify_wav.py` |
| `log_keyword_warning` true | Unknown keyword argument | `verify_wav.py` |
| Server exit code ≠ 0 | Crash or intentional shutdown | `report.json` |
| Non-finite samples | NaN/Inf in audio (requires root cause analysis) | `verify_wav.py` |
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

**Note:** `report.json` field `checks.calibration_present_and_approved` checks metadata only; the report notes "Approval metadata does not establish semantic validity by itself."

---

## 7. Execution Constraints

**DO NOT:**
- Run live JACK/audio tests without separately reviewed plan
- Merge or push without user proof gate
- Play five-channel `capture.wav` directly (contains controls, not normalized audio)
- Treat synthetic test results as physical controller validation
- Assume `/tmp/opencode/` paths are durable (use `/home/marcello/Documents/polyddsp-runs/`)
- Cite wall-clock vs frame duration difference as clock drift evidence

**DO:**
- Verify source hashes before copying
- Run offline tests with `JACK_NO_START_SERVER=1`
- Distinguish observed facts from unknowns from tentative methods
- Cite concrete source paths and values
- Obtain high-level model review before live tests
- Verify channel layout against source code (§1.5)

---

## 8. Document Provenance

**Author:** SAIA Qwen3.5-397B-A17B (subagent)
**Date:** 14 December 2026 (revised)
**Worktree:** `/tmp/opencode/forestpad-phase2-calibration`
**Branch:** `orch/forestpad-phase2-w/2-calibration`

**Sources reviewed:**
- `/home/marcello/Documents/interactive_ddsp/docs/FORESTPAD_HANDOFF_20261214.md`
- `/home/marcello/Documents/interactive_ddsp/docs/FORESTPAD_CONTROL_SEMANTICS.md`
- `/home/marcello/Documents/polyddsp-runs/forestpad-milestone-20261214/run/report.json`
- `/home/marcello/Documents/polyddsp-runs/forestpad-milestone-20261214/listening/manifest.json`
- `/home/marcello/Documents/polyddsp-runs/forestpad-milestone-20261214/run/progress.txt`
- `/home/marcello/Documents/polyddsp-runs/forestpad-milestone-20261214/run/meta.json`
- `/tmp/opencode/forestpad-short-pilot-monitor/scripts/forestpad_stability/stability_probe.scd`
- `/tmp/opencode/forestpad-short-pilot-monitor/scripts/forestpad_stability/verify_wav.py`
- `/tmp/opencode/forestpad-short-pilot-monitor/scripts/forestpad_stability/jack_observer.py`

**Gaps identified:**
- Physical controller validation not yet performed
- No established RSS baseline or leak threshold
- No established clock drift tolerance
- DiskOut boundary semantics unresolved
- K2A timing characteristics uncalibrated
- Marker detection algorithm not specified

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
| **K2A** | Control-rate to audio-rate conversion (timing uncalibrated) |
| **NN.ar** | `nn.ar` SuperCollider extension for running TorchScript models |
| **Observer** | `JackObserver` class monitoring JACK graph without creating ports |
| **RSS** | Resident Set Size (memory usage in KiB) |
| **Synthetic** | Fixture-generated controls (Line.kr, LFPulse.kr, etc.) |
| **Physical** | Real controller/sensor streams (TouchOSC, Entire, etc.) |
