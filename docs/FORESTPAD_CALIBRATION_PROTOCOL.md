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

**Critical constraint:** This document describes calibration *design only*. Execution of live JACK/audio tests requires a separately reviewed plan and explicit user authorization. Never play five-channel captures directly: **channel 1 contains unscaled f0_Hz control (up to 220)**, and channels 2-4 contain DC control steps; channel 0 (NN.ar audio output) peak observed at 0.387426 in milestone run.

---

## 1. Provenance and Source References

### 1.1 Listening Milestone Archive

**Durable location:** `/home/marcello/Documents/polyddsp-runs/forestpad-milestone-20261214/`

| File | SHA-256 | Purpose |
|------|---------|---------|
| `listening/forestpad_generated_mono.wav` | `e9331a2c7f00c2f0ca4efa78db06b786ca96f784f4d1d63c27416ff8ba6c9723` | Accepted model audio (mono, extracted from capture) |
| `listening/forestpad_timeline.png` | `063ea1e7764509729fed37e6891e2b31ef9b0b530b59f40cdbbbe4eb2f4664d8` | Waveform + control visualization |
| `listening/forestpad_controls_sonified_stereo.wav` | `fbb4e0d37c440f3eaf4055b14102746f17cde5f09b4bd22f87235c5c29b9e345` | Synthetic control reference only |
| `run/capture.wav` | `9c960127a3ea07f5c275adea04eee890421224582806dd23dd2ab75ea2545d70` | Five-channel raw capture (DO NOT PLAY directly) |
| `run/report.json` | See §1.3 | Harness verdict and metadata |
| `run/meta.json` | See §1.4 | Probe completion status |
| `run/progress.txt` | 8 lines | Recording timeline |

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

**Cross-reference:** `run/meta.json` contains probe completion status: `{"probe_completed": true, "message": "probe_completed; capture requires external validation", "port": 45808, "mode": "continuous", "jack_name": "forestpad_91c3090224", "server_pid": 1852979}`

### 1.5 Five-Channel Probe Layout (From Source)

From `stability_probe.scd` line 79 (milestone archive source) and line 81 (preserved d115546):

```supercollider
Out.ar(busIndex, [output, f0a, sensa, gatea, marka]);
```

**Channel order (zero-indexed):**
- **Channel 0:** `output` — NN.ar audio output (model synthesis); observed peak 0.387426 in milestone run
- **Channel 1:** `f0a` — f0_Hz control (DC.kr(220.0) in listening run; **UNSAFE for direct playback**)
- **Channel 2:** `sensa` — proximity/sensor control (DC steps, unsafe for direct playback)
- **Channel 3:** `gatea` — touch_gate (DC steps, unsafe for direct playback)
- **Channel 4:** `marka` — marker impulse via K2A (DC steps, unsafe for direct playback)

**Safety:** Channels 1-4 contain control signals, not normalized audio. Channel 1 reaches 220 (f0 in Hz). Channels 2-4 contain DC steps.

### 1.6 Probe Fixture Provenance

**Milestone Archive Fixture (Listening Run)**

**Source:** `/home/marcello/Documents/polyddsp-runs/forestpad-milestone-20261214/source/stability_probe.scd` lines 64-80

```supercollider
fixture = { |busIndex, markerRate, cycleMode = false|
    var f0kr, senskr, gatekr, markkr, f0a, sensa, gatea, marka, output;
    var t;
    f0kr = DC.kr(220.0);
    t = Sweep.kr(Impulse.kr(0)) - 0.5;
    gatekr = ((t >= 5) * (t < 5.3)) + ((t >= 6) * (t < 6.3)) + ((t >= 7) * (t < 15));
    senskr = (((t >= 0) * (t < 3)) * (t / 3).clip(0, 1)).max(gatekr);
    markkr = Impulse.kr(markerRate);
    // ... K2A conversions and NN.ar call
    Out.ar(busIndex, [output, f0a, sensa, gatea, marka]);
};
```

**Behavior:** `t`: Sweep from -0.5; `gatekr`: Two 0.3s touches + 8s hold; `senskr`: 3s ramp 0→1.

**Preserved d115546 Fixture**

**Source:** Branch `orch/forestpad-preserve` at `d115546`, file `scripts/forestpad_stability/stability_probe.scd` lines 64-82

```supercollider
fixture = { |busIndex, markerRate, cycleMode = false|
    var f0kr, senskr, gatekr, markkr, f0a, sensa, gatea, marka, output;
    f0kr = DC.kr(220.0);
    senskr = Line.kr(0.2, 0.9, (duration - 30).max(5));
    gatekr = if(cycleMode) {
        Line.kr(0, 1, 0.2) >= 0.5
    } {
        LFPulse.kr(0.05, 0.5, 0.5)
    };
    // ... K2A conversions and NN.ar call
    Out.ar(busIndex, [output, f0a, sensa, gatea, marka]);
};
```

**Behavior:** `senskr`: Line.kr sweep 0.2→0.9; `gatekr`: LFPulse at 0.05 Hz.

**Citation note:** Milestone source Buffer.alloc at lines 175-177; preserved d115546 at lines 177-179.

### 1.7 Model Input Provenance (Neutral)

Model inputs are recorded as `[f0_Hz, proximity, touch_gate]` in channels 1-3 of five-channel capture. Original controls are preserved unaltered from their source (synthetic fixture, Sentire-derived, or physical). Sentire user direction: touch EVENT originates at proximity > 0.98; proximity can remain on after triggered sound ends; training signals unchanged.

### 1.8 Process Timeline (Observed)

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
- Wall-clock (progress.txt): 18.032519406 s from **recording-start** to capture-close
- Frame duration (report.json): 18.021333 s (865,024 / 48,000)

**Note:** These measure different boundaries and are not directly comparable for clock drift analysis.

### 1.9 Monitoring Statistics (Observed)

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

**Note:** `scans` (329) are `/proc` session member scans; `snapshots` (272) are JACK port snapshots. Active monitoring tick performs both; additional scans occur pre-launch, post-exit, and during drain phases.

### 1.10 Memory RSS (Observed)

From `run/report.json`:

```json
{
  "scsynth_rss_kib_max": 296772,
  "scsynth_rss_samples": 272
}
```

**Observed peak:** 296,772 KiB ≈ 290 MiB. Sampled 272 times.

**Source:** `run_harness.py` line 44 notes "memory RSS is observed only; no leak threshold or synth-count baseline is implemented".

### 1.11 Dataset_v7 Provenance (Neutral)

**Dataset location:** `/home/marcello/sentire/Recordings/Dataset_v7_13ch_20261210`. Scripted injected control through Sentire — NOT physical controller capture. Config: `/home/marcello/Documents/polyddsp-fork-wt-M/configs/multivoice/forestPad.yaml`; loader `/home/marcello/Documents/polyddsp-fork-wt-M/polyddsp/data_v7.py` copies channels 10, 8, 9. curve_001: 3,168,000 samples at 48 kHz. Channel provenance: ch8 injected raw sensor (after scaling), ch9 Sentire-derived gate (64-sample delay). Export .ts timestamp/architecture consistent but no manifest proving exact checkpoint lineage.

---

## 2. Unknowns Requiring Calibration

### 2.1 DiskOut Boundaries

**Current status:** UNRESOLVED
**Source:** `report.json` field `unresolved` — "DiskOut frame multiple and final partial-buffer/tail behavior"

**What is unknown:**
- Exact DiskOut buffer size behavior during circular write
- Whether final partial buffer is flushed
- How trailing frames are handled
- Relationship between buffer wraps and file length

**Probe code reference:** `stability_probe.scd` (milestone source) lines 175-177; preserved d115546 lines 177-179:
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

**What is unknown:**
- Exact sample positions of marker impulses
- K2A conversion timing characteristics (uncalibrated)
- Detection threshold for marker presence in channel 4
- Marker rate per mode (requires source verification)

**Probe code reference:** `stability_probe.scd` (milestone source) lines 71-75:
```supercollider
markkr = Impulse.kr(markerRate);
...
marka = K2A.ar(markkr);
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

### 2.4 RMS/Peak/Gap/Dropout and Release

**Current status:** UNRESOLVED
**Source:** `report.json` field `unresolved` — "model-specific RMS, leading latency, gap semantics, and gate response thresholds"

**What is known (milestone listening run):**
- Generated peak: 0.387426 (from `listening/manifest.json`)
- Proximity: Sweep 0→1 over 3s, then max(sweep, gate)
- Touch pattern: Two 0.3s touches + 8s hold

**What is unknown:**
- RMS amplitude expectations for given proximity/touch inputs
- Acceptable dropout duration (audio gaps during continuous touch)
- Release tail behavior (touch 1→0 → decay time)
- Gap semantics: is silence between pulses expected or a defect?

**Calibration requirement:** Define RMS/peak thresholds per proximity value; specify acceptable dropout duration and release envelope.

---

### 2.5 RSS Baselines and Trend

**Current status:** OBSERVED only, no thresholds
**Source:** `report.json` — `scsynth_rss_kib_max: 296772`, `scsynth_rss_samples: 272`
**Source:** `run_harness.py` line 44 — "memory RSS is observed only; no leak threshold or synth-count baseline is implemented"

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

### 2.6 Clock Drift/Uncertainty

**Current status:** UNRESOLVED
**Source:** `report.json` field `unresolved` — "continuous capture clock/frame drift acceptance"
**Source:** `verify_wav.py` line 17 — "capture clock drift acceptance"

**What is known (listening run):**
- Wall-clock duration (progress.txt): 18.032519406 s (recording-start to capture-close)
- Frame duration (report.json): 18.021333 s

**What is unknown:**
- Acceptable drift threshold
- Source of drift: JACK sample clock vs system clock vs SC scheduler
- Whether wall-clock and file duration share synchronized boundaries (they do not)

**Note:** Wall-clock time and file duration measure different boundaries and cannot be directly compared for drift analysis without paired boundary synchronization. **This document does not interpret the 11 ms difference as drift.**

**Calibration requirement:** Define drift measurement methodology and acceptable tolerance (TBD).

---

### 2.7 Observer/Routing Limits

**Current status:** BEST-EFFORT ONLY
**Source:** `report.json` field `monitoring.observation` — "best effort; transient routes cannot be excluded"
**Source:** `jack_observer.py` docstring — "Graph queries are not atomic and are supplemented by callbacks and repeated checks"

**What is known:**
- Session scans (`/proc`) and JACK snapshots operate in different scopes
- Active monitoring tick performs both; additional scans occur pre-launch, post-exit, and during drain phases
- Uses `jack_get_ports()` and `jack_port_get_all_connections()`

**What is unknown:**
- False-negative rate for transient routing changes
- Minimum connection duration detectable

**Calibration requirement:** Document observer limitations explicitly; do not claim "no routing changes" without quantifying detection limits.

---

## 3. Tentative Future Methods (Design Only)

**WARNING:** The following are proposed validation approaches. Execution requires separately reviewed plan and explicit user authorization. Do not run live JACK/audio tests based on this document alone.

### 3.1 200-Cycle Test Design (Hypothesis)

**Proposed configuration:**
- Mode: `cycle` (single touch per cycle)
- Cycles: 200
- Marker: One impulse per cycle for alignment verification

**Note:** Expected marker count of 200 is a hypothesis subject to validated DiskOut boundaries and marker detection.

**Fixture selection:** Any future fixture must preserve intended controls with documented provenance. No fixture is currently planned.

**Calibration checks:**
1. Count markers in channel 4; hypothesis: 200 ± tolerance (TBD, requires validated detection)
2. Measure inter-onset intervals; hypothesis: consistent spacing (requires validated timing)
3. Track RSS growth over test duration

**Indicators requiring investigation:**
- Marker count significantly different from 200 (may indicate DiskOut/marker boundary issues)
- RSS growth exceeding threshold (TBD)
- Non-finite samples (requires root cause analysis)

### 3.2 Ten-Minute Continuous Test Design (Hypothesis)

**Proposed configuration:**
- Mode: `continuous`
- Duration: 600 s
- Hypothesized frames: 600 × 48000 = 28,800,000 (subject to DiskOut boundary validation)

**Note:** Expected frame count assumes DiskOut writes continuously without truncation.

**Fixture selection:** Any future fixture must preserve intended controls with documented provenance. No fixture is currently planned.

**Calibration checks:**
1. Frame count compared to hypothesis (± tolerance TBD, requires DiskOut validation)
2. All samples finite (boolean check)
3. Peak amplitude within expected range (TBD)
4. RSS growth rate < threshold (TBD)
5. No ERROR/WARNING in sclang log
6. Marker rate matches configuration (± tolerance TBD, requires validated detection)

**Indicators requiring investigation:**
- Frame count significantly different from hypothesis (may indicate DiskOut boundary issue)
- Any NaN/Inf samples (requires root cause analysis)
- Log errors or keyword warnings
- Server crash (nonzero exit code)

### 3.3 Synthetic vs Physical Distinction

**Synthetic (fixture-generated):**
- Controls from `Line.kr`, `LFPulse.kr`, `Impulse.kr`, `Sweep.kr`
- Milestone and preserved d115546 fixtures have different control patterns (§1.6)
- Actual recorded samples verified against source fixture
- Timing from SuperCollider control rate (uncalibrated)
- Use: harness self-test, regression detection (not physical controller validation)

**Physical (real controller):**
- Controls from OSC/MIDI/sensors (TouchOSC, Sentire)
- Sentire user direction: touch EVENT at proximity > 0.98; proximity can remain on after sound ends
- Dataset_v7: injected controls with documented channel provenance (§1.11)
- Timing includes network/hardware latency
- Use: final validation before deployment

**Red flag:** Treating synthetic test results as evidence of physical controller behavior. Conflating injected controls with physical capture.

---

## 4. Reproducible Offline Calculations

### 4.1 Frame Duration

```python
frames = 865024
sample_rate = 48000
duration_s = frames / sample_rate  # 18.021333...
```

### 4.2 Control Provenance Check

```python
import numpy as np
# Load channels 1-3 (f0_Hz, proximity, touch_gate) per §1.5
# Verify controls match expected source fixture pattern
f0 = capture[:, 1]
proximity = capture[:, 2]
touch_gate = capture[:, 3]
# Compare against fixture specification (§1.6) or Sentire user direction (§1.7)
```

### 4.3 Marker Detection

```python
# Channel 4 contains K2A(Impulse.kr(markerRate)) per §1.5
markers = capture[:, 4]
# Detection threshold and timing characteristics are UNCALIBRATED
```

### 4.4 RSS Growth Rate

```python
# From report.json: scsynth_rss_kib_max, scsynth_rss_samples
# Baseline and threshold are TBD
# Requires t=0 and t=end measurements for slope calculation
```

### 4.5 Finite/Peak Checking

```python
# Channel 0 (audio output)
# Milestone observed peak: 0.387426
import numpy as np
audio = capture[:, 0]
all_finite = np.all(np.isfinite(audio))  # Boolean check
peak = np.max(np.abs(audio))  # Compare to expected range (TBD)
```

---

## 5. Indicators Summary

| Symptom | Interpretation | Source |
|---------|---------------|--------|
| `max_abs_sample > 1.0` | Expected (channel 1 is f0_Hz up to 220) | `report.json` |
| Marker count ≠ expected | Detection failure, configuration mismatch, or DiskOut boundary issue | §2.2 |
| RSS growth > threshold (TBD) | Potential memory leak | §2.5 |
| Clock drift > tolerance (TBD) | Clock synchronization issue (measurement methodology TBD) | §2.6 |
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
5. Validated signal thresholds (RMS, peak, dropout)
6. Explicit user authorization

**Note:** `report.json` field `checks.calibration_present_and_approved` checks metadata only; the report notes "Approval metadata does not establish semantic validity by itself."

---

## 7. Execution Constraints

**DO NOT:**
- Run live JACK/audio tests without separately reviewed plan
- Merge or push without user proof gate
- Play five-channel `capture.wav` directly (channel 1 is unscaled f0_Hz up to 220; channels 2-4 are DC controls)
- Treat synthetic test results as physical controller validation
- Assume `/tmp/opencode/` paths are durable (use `/home/marcello/Documents/polyddsp-runs/` for archive)
- Cite wall-clock vs frame duration difference as clock drift evidence
- Interpret 329-272 scan/snapshot difference as "missed scans" (different scopes)
- Conflate Dataset_v7 injected controls (ch8/ch9) with physical capture
- Treat curve_001 verification as generalizable without reviewing other curves

**DO:**
- Verify source hashes before copying
- Run offline tests with `JACK_NO_START_SERVER=1`
- Distinguish observed facts from unknowns from tentative methods
- Cite concrete source paths and values (milestone source lines 175-177, preserved d115546 lines 177-179)
- Obtain high-level model review before live tests
- Verify channel layout against source code (§1.5)
- Distinguish milestone Sweep.kr fixture from preserved d115546 Line.kr/LFPulse fixture
- Cite preserved branch `orch/forestpad-preserve` at `d115546`, not ephemeral /tmp paths
- Attribute user clarification for Sentire behavior
- Distinguish archived synthetic fixture facts from physical controller behavior
- Note 64-sample delay in v7 ch8/ch9 timing; verify physical capture timing separately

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
- `/home/marcello/Documents/polyddsp-runs/forestpad-milestone-20261214/source/stability_probe.scd`
- Preserved branch `orch/forestpad-preserve` at `d115546`: `scripts/forestpad_stability/stability_probe.scd`
- Preserved branch `orch/forestpad-preserve` at `d115546`: `scripts/forestpad_stability/verify_wav.py`
- Preserved branch `orch/forestpad-preserve` at `d115546`: `scripts/forestpad_stability/jack_observer.py`
- Preserved branch `orch/forestpad-preserve` at `d115546`: `scripts/forestpad_stability/run_harness.py`
- `/home/marcello/sentire/Recordings/Dataset_v7_13ch_20261210` (curve_001 empirically reviewed)
- `/home/marcello/Documents/polyddsp-fork-wt-M/configs/multivoice/forestPad.yaml`
- `/home/marcello/Documents/polyddsp-fork-wt-M/polyddsp/data_v7.py`

**User clarification (Sentire):** Touch EVENT originates at proximity > 0.98; proximity can remain on after triggered sound ends; existing training signals unchanged.

**Gaps identified:**
- Physical controller validation not yet performed
- No established RSS baseline or leak threshold
- No established clock drift tolerance
- DiskOut boundary semantics unresolved
- K2A timing characteristics uncalibrated
- Marker detection algorithm not specified
- Dataset_v7 curves beyond curve_001 not yet independently reviewed
- Export .ts manifest proving exact checkpoint lineage not available

---

## Appendix A: File Checklist for Calibration Review

| File | Status | Location |
|------|--------|----------|
| Five-channel capture | Present | `/home/marcello/Documents/polyddsp-runs/forestpad-milestone-20261214/run/capture.wav` |
| Mono listening audio | Present | `/home/marcello/Documents/polyddsp-runs/forestpad-milestone-20261214/listening/forestpad_generated_mono.wav` |
| Control sonification | Present | `/home/marcello/Documents/polyddsp-runs/forestpad-milestone-20261214/listening/forestpad_controls_sonified_stereo.wav` |
| Timeline plot | Present | `/home/marcello/Documents/polyddsp-runs/forestpad-milestone-20261214/listening/forestpad_timeline.png` |
| Harness report | Present | `/home/marcello/Documents/polyddsp-runs/forestpad-milestone-20261214/run/report.json` |
| Probe metadata | Present | `/home/marcello/Documents/polyddsp-runs/forestpad-milestone-20261214/run/meta.json` |
| Progress log | Present | `/home/marcello/Documents/polyddsp-runs/forestpad-milestone-20261214/run/progress.txt` |
| SHA256 manifest | Present | `/home/marcello/Documents/polyddsp-runs/forestpad-milestone-20261214/SHA256SUMS` |
| Control semantics doc | Present | `/home/marcello/Documents/interactive_ddsp/docs/FORESTPAD_CONTROL_SEMANTICS.md` |
| Handoff document | Present | `/home/marcello/Documents/interactive_ddsp/docs/FORESTPAD_HANDOFF_20261214.md` |
| Milestone probe source | Present | `/home/marcello/Documents/polyddsp-runs/forestpad-milestone-20261214/source/stability_probe.scd` |
| Monitored harness | Preserved | Branch `orch/forestpad-preserve` at `d115546` |
| Dataset_v7 curve_001 | Empirically reviewed | `/home/marcello/sentire/Recordings/Dataset_v7_13ch_20261210` |
| forestPad.yaml config | Present | `/home/marcello/Documents/polyddsp-fork-wt-M/configs/multivoice/forestPad.yaml` |
| data_v7.py loader | Present | `/home/marcello/Documents/polyddsp-fork-wt-M/polyddsp/data_v7.py` |

---

## Appendix B: Glossary

| Term | Definition |
|------|------------|
| **DiskOut** | SuperCollider UGen for writing audio to disk; circular buffer behavior |
| **Injected controls** | Scripted control signals (Dataset_v7 ch8 injected raw sensor after scaling), NOT physical capture |
| **K2A** | Control-rate to audio-rate conversion (timing uncalibrated) |
| **NN.ar** | `nn.ar` SuperCollider extension for running TorchScript models |
| **Observer** | `JackObserver` class monitoring JACK graph without creating ports |
| **RSS** | Resident Set Size (memory usage in KiB) |
| **Sentire-derived gate** | Dataset_v7 ch9: gate derived from Sentire processing (NOT injected) |
| **Synthetic** | Fixture-generated controls (Line.kr, LFPulse.kr, Sweep.kr, etc.) |
| **Physical** | Real controller/sensor streams (TouchOSC, Sentire, etc.) |
| **touchDetectionSignal** | Source signal > 0.98 triggers `Env.perc(0.01, 3.5)` (Dataset_v7 wiring) |
