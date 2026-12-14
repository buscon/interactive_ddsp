# forestPad Calibration Protocol

**Branch:** `orch/forestpad-phase2-w/2-calibration`
**Document type:** Calibration specification (design only, not execution authorization)
**Runtime PASS status:** DISABLED pending independently reviewed calibration
**Date:** 14 December 2026 (revised with Sentire clarification)

---

## Executive Summary

This document specifies the calibration criteria required to enable runtime PASS verdicts for forestPad stability testing. It distinguishes:

1. **Independently checkable observed facts** — concrete values from the listening milestone archive
2. **Unknowns requiring calibration** — semantics not yet established
3. **Tentative future methods** — proposed validation approaches requiring separate high-level review

**Critical constraint:** This document describes calibration *design only*. Execution of live JACK/audio tests requires a separately reviewed plan and explicit user authorization. Never play five-channel captures directly: **channel 1 contains unscaled f0_Hz control (up to 220)**, and channels 2-4 contain DC control steps; channel 0 (NN.ar audio output) peak observed at 0.387426 in milestone run, future finite/peak checking TBD.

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
| `run/meta.json` | See §1.4 | Probe completion status (cross-reference §1.4) |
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
- **Channel 0:** `output` — NN.ar audio output (model synthesis); observed peak 0.387426 in milestone run; future finite/peak checking TBD
- **Channel 1:** `f0a` — f0_Hz control (DC.kr(220.0) in listening run; **UNSAFE for direct playback**)
- **Channel 2:** `sensa` — proximity/sensor control (DC steps, unsafe for direct playback)
- **Channel 3:** `gatea` — touch_gate (DC steps, unsafe for direct playback)
- **Channel 4:** `marka` — marker impulse via K2A (DC steps, unsafe for direct playback)

**Safety:** Channels 1-4 contain control signals, not normalized audio. Channel 1 reaches 220 (f0 in Hz). Channels 2-4 contain DC steps. Channel 0 is audio output; blanket "normalized" claims are not made — observed milestone peak was 0.387426.

### 1.6 Probe Fixture Provenance (Critical Distinction)

**Two different fixtures exist; do not conflate:**

#### Milestone Archive Fixture (Listening Run)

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

**Behavior:**
- `t`: Sweep from -0.5, reset by Impulse.kr(0)
- `gatekr`: Two 0.3s touches (5-5.3s, 6-6.3s) + 8s hold (7-15s)
- `senskr`: 3s ramp 0→1, then `proximity = max(sweep, gate)` enforces coupling
- **Coupling:** Enforced by `.max(gatekr)` — proximity never below gate

**This fixture enforces the coupling rule by construction for synthetic controls.**

#### Preserved d115546 Fixture (Integration Branch)

**Source:** Branch `orch/forestpad-preserve` at commit `d115546` (not ephemeral /tmp paths), file `scripts/forestpad_stability/stability_probe.scd` lines 64-82, Buffer.alloc at lines 177-179

```supercollider
fixture = { |busIndex, markerRate, cycleMode = false|
    var f0kr, senskr, gatekr, markkr, f0a, sensa, gatea, marka, output;
    f0kr = DC.kr(220.0);
    senskr = Line.kr(0.2, 0.9, (duration - 30).max(5));  // Line 67
    gatekr = if(cycleMode) {
        Line.kr(0, 1, 0.2) >= 0.5
    } {
        LFPulse.kr(0.05, 0.5, 0.5)
    };
    // ... K2A conversions and NN.ar call
    Out.ar(busIndex, [output, f0a, sensa, gatea, marka]);
};
```

**Behavior:**
- `senskr`: Line.kr sweep from 0.2 to 0.9 (uncoupled from gate)
- `gatekr`: LFPulse at 0.05 Hz, 50% duty (continuous mode)
- **Coupling:** NOT enforced — proximity and gate are independent

**This fixture does NOT enforce the coupling rule.** Note: preserved fixture proximity range is 0.2..0.9; separate scratch capture (not preserved d115546) had zero-proximity during touch.

**Citation note:** Milestone source Buffer.alloc at lines 175-177; preserved d115546 at lines 177-179.

### 1.7 Control Coupling Verification (Observed)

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

**Sentire clarification (direct user direction):** For Sentire physical controller, touch EVENT originates at proximity > 0.98 threshold; proximity can remain on after triggered sound ends. Existing training signals are kept unchanged. This document does NOT equate model touch_gate to this threshold without evidence, does NOT prescribe max(proximity, gate) or proximity==1 for Sentire. **curve_001 IS empirically verified** (injected controls, NOT physical); wider physical controller behavior remains unverified. Previous proximity==1 interpretation is marked under review/superseded for this work. Discrepancy between synthetic fixture coupling and physical Sentire behavior does not necessarily invalidate actual controls.

**Empirical findings (§1.11):** Dataset_v7 curve_001 independently verified: `touch_gate[n] == (proximity[n-64] > 0.98)` with zero mismatches across 3,168,000 samples; 256 frames had gate high with proximity < 0.98 (threshold boundary cases). Prior proximity==1 rule empirically contradicted for v7 injected controls.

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

**Note:** These measure different boundaries (recording start vs. file duration) and are not directly comparable for clock drift analysis.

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

**Note:** `scans` (329) are `/proc` session member scans; `snapshots` (272) are JACK port snapshots. These operate in different scopes: active monitoring tick performs both, but additional scans occur pre-launch, post-exit, and during drain phases. **No rate inference** should be drawn from 329 vs 272 counts — they measure different operations at different lifecycle stages.

### 1.10 Memory RSS (Observed)

From `run/report.json`:

```json
{
  "scsynth_rss_kib_max": 296772,
  "scsynth_rss_samples": 272
}
```

**Observed peak:** 296,772 KiB ≈ 290 MiB. Sampled 272 times (timing unspecified in report).

**Source:** `run_harness.py` line 44 notes "memory RSS is observed only; no leak threshold or synth-count baseline is implemented".

---

### 1.11 Empirically Reviewed Findings: Dataset_v7 (Independently Verified)

**Dataset location:** `/home/marcello/sentire/Recordings/Dataset_v7_13ch_20261210`

**Critical clarification:** This dataset is **scripted injected control through Sentire** — NOT physical controller capture. Config: `/home/marcello/Documents/polyddsp-fork-wt-M/configs/multivoice/forestPad.yaml`; loader `/home/marcello/Documents/polyddsp-fork-wt-M/polyddsp/data_v7.py` copies channels 10, 8, 9.

#### curve_001 Empirical Findings (Independently Reviewed)

| Metric | Value |
|--------|-------|
| Total samples | 3,168,000 at 48 kHz (66 s) |
| Gate high (touch) | 218,359 frames |
| Gate high AND ch8 ≠ ~1 | 1,907 frames |
| Gate high AND ch8 < 0.98 | 256 frames |

**Source wiring (independently verified):** `touchDetectionSignal > 0.98` triggers finite `Env.perc(0.01, 3.5)`; proximity can remain on after triggered sound ends.

**Independent verification (two reviewers):** Zero mismatches for `ch9[n] == (ch8[n-64] > 0.98)` with initial 64 zeros across entire 3,168,000-sample take. Formula: `touch_gate[n] = (proximity[n-64] > 0.98)` with 64-sample delay.

**Scope limitation:** This verification is for **curve_001 only**; other curves not yet independently reviewed.

**Channel distinctions (avoid conflation):**
- **ch8**: Injected raw sensor/proximity (after scaling)
- **ch9**: Sentire-derived touch gate (derived from ch8 with 64-sample delay; NOT injected)
- **ch11**: Mapped proximity (distinct from ch8)
- **Timing**: 64-sample delay between proximity threshold crossing and gate trigger
- **Physical capture**: Distinct from injected control; not yet empirically reviewed

**Export .ts model:** Timestamp/architecture consistent but **no manifest proving exact checkpoint lineage**.

**Prior ==1 rule status:** **Empirically contradicted for recorded v7** — gate high with ch8 < 0.98 occurred (256 frames); gate high with ch8 ≠ ~1 occurred (1,907 frames). Marked superseded for current work. Actual former controls unchanged; no validators applied to historical data.

**Source:** Independently reviewed data; leader confirmation.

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

### 2.4 Control Coupling and Missing Touch

**Current status:** VERIFIED for milestone listening run (Sweep.kr fixture with `.max(gatekr)`); preserved d115546 fixture does NOT enforce coupling; Sentire physical behavior under investigation; Dataset_v7 curve_001 empirically reviewed

**Source:** `FORESTPAD_CONTROL_SEMANTICS.md` — "proximity >= touch_gate - 1e-6"
**Source:** `listening/manifest.json` — `coupling_max_gate_minus_proximity: 0.0`
**Source:** §1.11 — Dataset_v7 curve_001 empirical findings (independently verified)

**What is known (milestone listening run):**
- Sample-wise check: `max(touch_gate - proximity) = 0.0`
- Handoff reports proximity = 1 during active touch (411,907 frames) — **observation stands; generalized proximity==1 rule superseded per Sentire clarification and empirical findings**
- Milestone fixture enforces coupling via `senskr = (...).max(gatekr)`

**What is known (Dataset_v7 curve_001, independently verified):**
- `touch_gate[n] == (proximity[n-64] > 0.98)` with zero mismatches across 3,168,000 samples
- Gate high: 218,359 frames; gate high with proximity < 0.98: 256 frames (threshold boundary)
- **Prior proximity==1 rule empirically contradicted** for v7 injected controls
- Source wiring: `touchDetectionSignal > 0.98` triggers `Env.perc(0.01, 3.5)`; proximity can remain on after sound ends

**What requires validation:**
- Physical TouchOSC/Sentire streams (not yet validated against rule)
- Preserved d115546 fixture does NOT enforce coupling; fixture provenance documented without prescribing alteration
- **Sentire clarification (direct user direction):** Touch EVENT originates at proximity > 0.98; proximity can remain on after sound ends; existing training signals unchanged. This document does NOT equate model touch_gate to threshold, does NOT prescribe max(prox, gate) or proximity==1. **curve_001 IS empirically verified** (injected controls); wider physical behavior unverified.
- Edge cases: touch release, proximity fade, sensor noise

**Source:** `FORESTPAD_HANDOFF_20261214.md` §3 — earlier scratch capture had "proximity zero during touch" (physically unrealistic, not generalized).

**Calibration requirement:** For milestone synthetic fixture, verify `touch_gate > proximity + 1e-6` indicates coupling violation. Do not assume discrepancy necessarily invalidates actual controls. Do not assume proximity==1 during active touch (empirically contradicted for v7). Do not prescribe generic coupling checks for physical captures without validated semantics.

---

### 2.5 RMS/Peak/Gap/Dropout and Release

**Current status:** UNRESOLVED
**Source:** `report.json` field `unresolved` — "model-specific RMS, leading latency, gap semantics, and gate response thresholds"

**What is known (milestone listening run):**
- Generated peak: 0.387426 (from `listening/manifest.json`)
- Proximity: Sweep 0→1 over 3s, then max(sweep, gate) — not Line.kr(0.2, 0.9)
- Touch pattern: Two 0.3s touches + 8s hold (not LFPulse)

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

### 2.7 Clock Drift/Uncertainty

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

**Note:** Wall-clock time (recording-start to capture-close) and file duration measure different boundaries and cannot be directly compared for drift analysis without paired boundary synchronization. **This document does not interpret the 11 ms difference as drift.**

**Calibration requirement:** Define drift measurement methodology and acceptable tolerance (TBD).

---

### 2.8 Observer/Routing Limits

**Current status:** BEST-EFFORT ONLY
**Source:** `report.json` field `monitoring.observation` — "best effort; transient routes cannot be excluded"
**Source:** `jack_observer.py` docstring — "Graph queries are not atomic and are supplemented by callbacks and repeated checks"

**What is known:**
- Session scans (`/proc`): 329
- JACK snapshots: 272
- Uses `jack_get_ports()` and `jack_port_get_all_connections()`

**What is known:**
- Session scans (`/proc`) and JACK snapshots operate in different scopes
- Active monitoring tick performs both; additional scans occur pre-launch, post-exit, and during drain phases
- Uses `jack_get_ports()` and `jack_port_get_all_connections()`

**What is unknown:**
- False-negative rate for transient routing changes
- Minimum connection duration detectable

**Calibration requirement:** Document observer limitations explicitly; do not claim "no routing changes" without quantifying detection limits.

---

### 2.9 Physical Controller Validation

**Current status:** NOT VALIDATED — investigation underway per direct user clarification; Dataset_v7 curve_001 empirically reviewed (injected controls, NOT physical)
**Source:** `FORESTPAD_HANDOFF_20261214.md` §8 — "Separately validate real physical controller/TouchOSC/Sentire streams against touch-implies-proximity"
**Source:** §1.11 — Dataset_v7 curve_001 empirical findings (independently verified injected controls)

**Sentire clarification (direct user direction):** Touch EVENT originates at proximity > 0.98 threshold; proximity can remain on after triggered sound ends; existing training signals kept unchanged.

**Empirical findings (curve_001, injected NOT physical):**
- `touch_gate[n] == (proximity[n-64] > 0.98)` verified with zero mismatches (3,168,000 samples)
- 256 frames had gate high with proximity < 0.98 (threshold boundary cases)
- **Prior proximity==1 rule empirically contradicted** for v7 injected controls
- Scope: curve_001 only; other curves not yet reviewed

**What is unknown:**
- Whether real physical TouchOSC/Sentire streams satisfy `proximity >= touch_gate` (under investigation)
- Sensor noise characteristics in physical capture
- Latency from physical touch to OSC message to SC control
- Whether synthetic fixture matches real controller behavior
- Whether model touch_gate corresponds to proximity > 0.98 threshold (do NOT equate without evidence)
- Whether physical capture exhibits same 64-sample delay as injected v7 controls

**Calibration requirement:** Record real physical controller streams; verify coupling rule sample-wise; document any violations. Do not assume discrepancy invalidates actual controls. Do not assume proximity==1 during active touch (empirically contradicted for v7).

---

## 3. Tentative Future Methods (Design Only)

**WARNING:** The following are proposed validation approaches. Execution requires separately reviewed plan and explicit user authorization. Do not run live JACK/audio tests based on this document alone.

### 3.1 200-Cycle Test Design (Hypothesis)

**Proposed configuration:**
- Mode: `cycle` (single touch per cycle)
- Cycles: 200
- Marker: One impulse per cycle for alignment verification

**Note:** Expected marker count of 200 is a hypothesis subject to validated DiskOut boundaries and marker detection. DiskOut circular buffer behavior may affect final frame count and marker preservation.

**Fixture requirement:** Candidate coupled fixture must be validated against original uncoupled d115546 fixture. Do not claim perfect coupling by construction without verified captured controls. For Sentire, do not prescribe max(prox, gate) or proximity==1 without evidence.

**Calibration checks:**
1. Count markers in channel 4; hypothesis: 200 ± tolerance (TBD, requires validated detection)
2. Measure inter-onset intervals; hypothesis: consistent spacing (requires validated timing)
3. Verify coupling rule for all touch events (sample-wise verification required)
4. Track RSS growth over test duration

**Indicators requiring investigation:**
- Marker count significantly different from 200 (may indicate DiskOut/marker boundary issues)
- Coupling violation (touch without proximity)
- RSS growth exceeding threshold (TBD)
- Non-finite samples (requires root cause analysis)

### 3.2 Ten-Minute Continuous Test Design (Hypothesis)

**Proposed configuration:**
- Mode: `continuous`
- Duration: 600 s
- Hypothesized frames: 600 × 48000 = 28,800,000 (subject to DiskOut boundary validation)

**Note:** Expected frame count assumes DiskOut writes continuously without truncation. Actual frame count may differ based on DiskOut circular buffer behavior and final flush semantics.

**Fixture requirement:** Candidate coupled fixture must be validated; do not claim coupling by construction without verified captured controls. Compare against original uncoupled d115546 fixture. For Sentire, do not prescribe max(prox, gate) or proximity==1 without evidence.

**Calibration checks:**
1. Frame count compared to hypothesis (± tolerance TBD, requires DiskOut validation)
2. All samples finite (future checking TBD)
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
- Controls from `Line.kr`, `LFPulse.kr`, `Impulse.kr`, `Sweep.kr`
- **Milestone fixture** (`/home/marcello/Documents/polyddsp-runs/forestpad-milestone-20261214/source/stability_probe.scd`): Enforces coupling via `.max(gatekr)` — verified in captured controls
- **Preserved d115546 fixture** (branch `orch/forestpad-preserve` at `d115546`): Does NOT enforce coupling
- Even with coupling-enforcing fixture, actual recorded samples must be verified sample-wise
- Timing from SuperCollider control rate (uncalibrated)
- Use: harness self-test, regression detection (not physical controller validation)

**Physical (real controller):**
- Controls from OSC/MIDI/sensors (TouchOSC, Sentire)
- **Sentire clarification (direct user direction):** Touch EVENT originates at proximity > 0.98; proximity can remain on after sound ends; existing training signals unchanged
- **Dataset_v7 curve_001 (independently verified, injected NOT physical):** `touch_gate[n] == (proximity[n-64] > 0.98)` with zero mismatches; 256 frames gate high with proximity < 0.98; prior proximity==1 rule empirically contradicted
- Coupling must be verified sample-wise; do NOT equate model touch_gate to threshold without evidence
- Timing includes network/hardware latency; v7 injected controls exhibit 64-sample delay
- Use: final validation before deployment

**Red flag:** Treating synthetic test results (especially from unverified or uncorrected fixture) as evidence of physical controller behavior or model performance. Assuming discrepancy between synthetic and physical necessarily invalidates actual controls. Conflating injected controls (Dataset_v7 ch8/ch9) with physical capture. Assuming proximity==1 during active touch (empirically contradicted for v7).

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
max_violation = np.max(touch_gate - proximity)  # Observed: 0.0 in milestone run
# Note: max_violation = 0 alone does not prove non-vacuous test
# Must also verify touch plateaus exist
# Sentire clarification: do not assume proximity==1; touch EVENT at proximity > 0.98
```

### 4.3 Marker Detection

```python
# Channel 4 contains K2A(Impulse.kr(markerRate)) per §1.5
markers = capture[:, 4]
# Detection threshold and timing characteristics are UNCALIBRATED
# Expected count depends on mode and duration (verify source fixture)
```

### 4.4 RSS Growth Rate

```python
# From report.json: scsynth_rss_kib_max, scsynth_rss_samples
# Baseline and threshold are TBD
# Requires t=0 and t=end measurements for slope calculation
```

### 4.5 Finite/Peak Checking (Future)

```python
# Channel 0 (audio output): future finite/peak checking TBD
# Milestone observed peak: 0.387426
# Do not assume "normalized" without verification
import numpy as np
audio = capture[:, 0]
all_finite = np.all(np.isfinite(audio))  # Boolean check (not TBD)
peak = np.max(np.abs(audio))  # Compare to expected range (TBD)
```

---

## 5. Indicators Summary

| Symptom | Interpretation | Source |
|---------|---------------|--------|
| `max_abs_sample > 1.0` | Expected (channel 1 is f0_Hz up to 220) | `report.json` |
| `touch_gate > proximity + 1e-6` | Synthetic fixture coupling violation; Sentire physical semantics under investigation | `FORESTPAD_CONTROL_SEMANTICS.md` |
| Marker count ≠ expected | Detection failure, configuration mismatch, or DiskOut boundary issue | §2.2 |
| RSS growth > threshold (TBD) | Potential memory leak | §2.6 |
| Clock drift > tolerance (TBD) | Clock synchronization issue (measurement methodology TBD) | §2.7 |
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
- Play five-channel `capture.wav` directly (channel 1 is unscaled f0_Hz up to 220; channels 2-4 are DC controls)
- Treat synthetic test results as physical controller validation
- Assume `/tmp/opencode/` paths are durable (use `/home/marcello/Documents/polyddsp-runs/` for archive; cite integrated preserved branch)
- Cite wall-clock vs frame duration difference as clock drift evidence
- Claim fixture enforces coupling without verified captured controls
- Interpret 329-272 scan/snapshot difference as "missed scans" (different scopes: active tick both, additional scans pre/post/drain)
- Equate model touch_gate to Sentire proximity > 0.98 threshold without evidence
- Prescribe max(proximity, gate) or proximity==1 for Sentire without evidence
- Claim historical Sentire behavior empirically verified
- Assume discrepancy between synthetic and physical necessarily invalidates actual controls
- Conflate Dataset_v7 injected controls (ch8/ch9) with physical capture
- Assume proximity==1 during active touch (empirically contradicted for v7: 256 frames gate high with proximity < 0.98)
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
- Mark previous proximity==1 interpretation under review/superseded per Sentire clarification and empirical findings
- Attribute direct user clarification for Sentire behavior; note investigation underway
- Distinguish archived synthetic fixture facts from intended physical contract
- Distinguish Dataset_v7 controls: ch8 is injected raw sensor (after scaling), ch9 is Sentire-derived gate (NOT injected)
- Cite §1.11 empirical findings for curve_001 (independently verified injected controls)
- Note 64-sample delay in v7 touch gate derivation; verify physical capture timing separately

---

## 8. Document Provenance

**Author:** SAIA Qwen3.5-397B-A17B (subagent)
**Date:** 14 December 2026 (revised with Sentire clarification)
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

**Direct user clarification (Sentire):** Touch EVENT originates at proximity > 0.98; proximity can remain on after triggered sound ends; existing training signals unchanged. Investigation underway.

**Empirical findings (independently reviewed):** Dataset_v7 curve_001: `touch_gate[n] == (proximity[n-64] > 0.98)` verified zero mismatches (3,168,000 samples); 256 frames gate high with proximity < 0.98; prior proximity==1 rule empirically contradicted for v7 injected controls. Source wiring: `touchDetectionSignal > 0.98` triggers `Env.perc(0.01, 3.5)`. Two independent reviewers confirmed.

**Gaps identified:**
- Physical controller validation not yet performed
- No established RSS baseline or leak threshold
- No established clock drift tolerance
- DiskOut boundary semantics unresolved
- K2A timing characteristics uncalibrated
- Marker detection algorithm not specified
- Sentire touch_gate correspondence to proximity > 0.98 threshold (under investigation)
- Previous proximity==1 interpretation marked under review/superseded (empirically contradicted for v7)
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
| **Coupling rule** | `proximity >= touch_gate - 1e-6` (synthetic); Sentire touch EVENT at proximity > 0.98 (under investigation); Dataset_v7 curve_001: `touch_gate[n] == (proximity[n-64] > 0.98)` (empirically verified) |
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
