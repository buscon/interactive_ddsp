# forestPad Phase 4: controller and sustained-touch protocols

**Branch:** `orch/forestpad-phase4-w/2-design`
**Document type:** Protocol design (design only, not execution authorization)
**Runtime PASS status:** DISABLED pending independently reviewed protocol approval
**Date:** 14 December 2026
**Design writer:** SAIA `saia/qwen3-coder-next`

---

## Executive Summary

This document specifies candidate protocols for forestPad physical-controller
validation and original-versus-model sustained-touch comparison. It distinguishes:

1. **Evidence-based protocols** — concrete recommendations derived from Phase 3
   observations and Sentire user direction
2. **Known limitations** — constraints that cannot be resolved without new
   instrumentation or hardware
3. **Deferred topics** — independently reviewed proposals requiring separate
   authorization before live work

**Critical constraint:** This document describes protocol *design only*.
Execution of live JACK/audio tests requires a separately reviewed plan and
explicit user authorization. Never play five-channel captures directly:
**channel 1 contains unscaled f0_Hz control (up to 220)**, and channels 2-4
contain DC control steps.

---

## 1. Provenance and Source References

### 1.1 Phase 3 Baseline

**Baseline commit:** `90b2f0ca6cde20e03847e713efd42ed192eaa863`

| Reference | SHA-256 | Location |
|-----------|---------|----------|
| Phase 3 design | — | `docs/FORESTPAD_PHASE3_DESIGN.md` |
| Phase 3 results | — | `docs/FORESTPAD_PHASE3_RESULTS.md` |
| Calibration protocol | — | `docs/FORESTPAD_CALIBRATION_PROTOCOL.md` |
| Characterization spec | — | `docs/FORESTPAD_CHARACTERIZATION_SPEC.md` |
| Handoff document | `55362002acf26568edd345400fda5b6904947b72ad860704261e309d8d147319` | `/home/marcello/Documents/interactive_ddsp/docs/FORESTPAD_HANDOFF_20261214.md` |
| Control semantics | — | `docs/FORESTPAD_CONTROL_SEMANTICS.md` |

**Source files referenced in Phase 3 (read-only, not modified):**

| Path | SHA-256 | Purpose |
|------|---------|---------|
| `/home/marcello/sentire/Sounds/02_forestPad.scd` | — | Sentire sound environment source |
| `/home/marcello/Documents/polyddsp-fork-wt-export/polyddsp/export/nnar.py` | — | Model input/output interface |
| `/home/marcello/Documents/polyddsp-fork-wt-export/polyddsp/data_v7.py` | — | Dataset_v7 loader |
| `/home/marcello/sentire/Recordings/Dataset_v7_13ch_20261210/curve_001.aiff` | — | Empirically reviewed training source |

### 1.2 Model Interface (Verified Neutral)

| File | Verified Properties |
|------|---------------------|
| `polyddsp/export/nnar.py` | Input: `[f0_Hz, proximity, touch_gate]`, output: mono float32 at 48 kHz |
| `data_v7.py` loader | Reads 13-channel AIFF, extracts channels 10, 8, 9 (f0, raw sensor, gate) |
| `data_v7.py` timing | 64-sample delay between ch8/ch9 (raw sensor vs Sentire gate) |

**No timer input** is part of the model interface. Timer behavior is internal to
each Sentire sound environment.

### 1.3 Sentire User Direction (Verified)

From `/home/marcello/Documents/interactive_ddsp/docs/FORESTPAD_CONTROL_SEMANTICS.md`:

> forestPad model inputs are `[f0_Hz, proximity, touch_gate]`. For realistic
> forestPad interaction, an active touch means proximity is 1 for the entire
> touch event. This is a one-way rule: proximity may be nonzero when touch is
> inactive.

**Verified at:**
- `02_forestPad.scd` lines 12, 32, 36, 78, 119-122, 152-160
- `dataset_v7_13ch_20261210/curve_001.aiff` channel mapping

---

## 2. Evidence and Unknowns

### 2.1 Physical Controller Capture (Observed)

| Observed | Source |
|----------|--------|
| JACK server default at 48 kHz / 256 frames | Phase 3 milestone run |
| NN.ar bufferSize 1024, warmup 4 | Phase 3 milestone run |
| Five-channel capture format (WAV, FLOAT) | Phase 3 milestone archive |
| Channel layout: audio, f0_Hz, proximity, touch_gate, marker | `stability_probe.scd` line 79 |
| Unscaled f0_Hz in channel 1 (up to 220) | Phase 3 report.json `max_abs_sample: 220.0` |
| Marker in channel 4 (K2A(Impulse.kr)) | Phase 3 stability probe source |
| DC control steps in channels 2-4 | Phase 3 stability probe fixture |

### 2.2 Sustained Touch Behavior (Known)

| Observation | Source |
|-------------|--------|
| Proximity ≥ touch_gate (satisfied by `proximity = max(sweep, gate)`) | Handoff §5, control-plot analysis |
| Touch gate active when ≥ 0.999999 | Handoff §5, sample-wise check |
| Proximity exactly 1 over 411,907 frames where gate ≥ 0.999999 | Handoff §5 |
| Model output audible throughout sustained hold | Handoff §5 |
| Proximity sweep 0→1 over 3s, then max(sweep, gate) | Phase 3 listening fixture |

### 2.3 Modulation After ~3s (User Report)

| Claim | Source |
|-------|--------|
| User expected modulation after ~3s sustained touch, heard little | Phase 3 results §1 |

**Resolution (Neon verification):**

The modulation behavior is **internal to the Sentire sound environment**,
governed by timer logic in `02_forestPad.scd`:

- Lines 12, 32, 36: Timer initiated on touch start
- Lines 78, 119-122, 152-160: Timer mapping to cutoff/detune via `Sweep.kr`
- Proximity lag (3s) is separate control-path behavior, not timer

**Model interface:** The NNar export (`nnar.py`) accepts only
`[f0_Hz, proximity, touch_gate]` as inputs. **No timer value is transmitted**
over OSC or exposed to the model.

**Conclusion:** There is **no contradiction** between Sentire's internal timer
mapping and the model interface specification. The timer is evaluated entirely
within SuperCollider.

### 2.4 Deferred: Sustained-Touch Comparison

| Topic | Status | Reason |
|-------|--------|--------|
| Original-versus-model modulation measurement | Deferred | Requires separate reviewed plan |
| Timer OSC stream | Not implemented | Not part of model interface |
| Timer-based comparison | Not applicable | Timer internal to Sentire |

---

## 3. Physical-Controller Protocol Design

This track addresses **actual controller capture** (TouchOSC, Sentire, MIDI).
Do not assume hardware is connected. The goal is to establish protocols for
synchronized capture and safe post-processing.

### 3.1 Clock-Domain Synchronization

**Requirement:** Unaltered capture clock domains with explicit sync event.

**Protocol:**

1. **JACK server selection:**
   - Use existing default JACK server (do not start/stop/reconfigure)
   - Record sample rate and period_frames from `jack_get_sample_rate()` and
     `jack_get_buffer_size()` at capture start
   - Log these values in capture metadata

2. **Clock source identification:**
   - Record JACK transport state at capture start/end (rolling/stop)
   - Record system wall-clock timestamps for capture start and close
   - Log both in `meta.json` under `clock_source: "jack_default"` and
     `wall_clock_start_s`, `wall_clock_end_s`

3. **Explicit sync event:**
   - Use a single marker impulse at capture start (channel 4)
   - Do NOT rely on system time alone; JACK transport provides higher
     temporal resolution
   - Record marker rate and expected timing in `meta.json`

**Limitations:**
- JACK clock drift relative to system clock is unquantified
- No mechanism to校验 JACK-to-system drift during capture
- Wall-clock and file duration measure different boundaries; do not subtract

### 3.2 Control Capture

**Requirement:** Unaltered recorded controls; preserve source semantics.

**Protocol:**

1. **Capture layout:**
   ```
   Channel 0: NN.ar output (audio)
   Channel 1: f0_Hz (Hz, unscaled; may reach 220)
   Channel 2: proximity (0.0–1.0, Sentire-derived)
   Channel 3: touch_gate (0.0 or 1.0, Sentire-derived)
   Channel 4: marker impulse (0.0 or 1.0, K2A conversion)
   ```

2. **Control integrity checks:**
   - Verify `proximity >= touch_gate - 1e-6` sample-wise
   - Verify `proximity == 1` wherever `touch_gate >= 0.999999`
   - Do NOT infer coupling from fixture code; check actual recorded values
   - Log max violation in capture report

3. **File format:**
   - WAV, 32-bit float, 48 kHz
   - Five channels, interleaved
   - Preserve raw sensor values without scaling

### 3.3 Safe Mono Extraction

**Requirement:** Never play 5ch raw; use safe extraction.

**Protocol:**

1. **Extraction:**
   - Extract channel 0 (audio output) only
   - Write as mono 48 kHz WAV
   - Use 24-bit PCM for listening; 32-bit float for analysis

2. **Verification before playback:**
   - Check `all_samples_finite: true`
   - Log peak absolute value
   - Do not scale or normalize; preserve original amplitude

3. **Playback instructions:**
   - Initial playback at low volume
   - Monitor for clipping or artifacts
   - Do not play the five-channel raw capture

### 3.4 Archive and Checksums

**Requirement:** Durable archive with checksums and provenance.

**Protocol:**

1. **Archive destination:**
   - Use durable path: `/home/marcello/Documents/polyddsp-runs/forestpad-phase4-<timestamp>/`
   - Do NOT use `/tmp/opencode/` for long-term storage

2. **Checksums:**
   - SHA-256 for all archived files
   - Record in `SHA256SUMS` file
   - Verify all checksums after copy

3. **Metadata manifest:**
   ```json
   {
     "schema_version": 1,
     "capture": {
       "frames": <integer>,
       "channels": 5,
       "sample_rate": 48000,
       "duration_s": <float>,
       "format": "WAV",
       "subtype": "FLOAT"
     },
     "controls": {
       "f0_max": <float>,
       "proximity_min": <float>,
       "proximity_max": <float>,
       "touch_gate_min": <float>,
       "touch_gate_max": <float>
     },
     "clock": {
       "source": "jack_default",
       "wall_start_s": <float>,
       "wall_end_s": <float>,
       "jack_sample_rate": 48000,
       "jack_period_frames": 256
     },
     "integrity": {
       "all_samples_finite": <boolean>,
       "max_abs_sample": <float>,
       "proximity_touch_violation_max": <float>
     }
   }
   ```

### 3.5 Fail-Closed Observer Limitations

**Requirement:** Document observer limitations explicitly.

**Protocol:**

1. **Observer capabilities:**
   - JACK port snapshots via `jack_get_ports()`
   - Session member scans via `/proc` filesystem
   - Best-effort; transient routes cannot be excluded

2. **Limitations (explicit):**
   - **False-negative rate for transient routing changes is unknown**
   - Minimum connection duration detectable is unquantified
   - Graph queries are not atomic
   - Cannot guarantee zero missed transient routes

3. **Reporting:**
   - Log `observer_observation: "best effort; transient routes cannot be excluded"`
   - Do not claim "no routing changes" without quantifying detection limits
   - Treat observer as supplementary, not definitive

### 3.6 Preflight and Cleanup

**Requirement:** Session-specific user approval; preflight stop cleanup.

**Protocol:**

1. **Preflight checklist:**
   - Verify JACK server status and configuration
   - Confirm no live audio is playing
   - Check archive destination exists and is writable
   - Verify model file exists and hash matches expectation

2. **Session-specific approval:**
   - User must explicitly approve each live session
   - Approval must be recorded in session log
   - No implicit approval from prior sessions

3. **Stop and cleanup:**
   - On any preflight failure, abort before starting capture
   - On any runtime error, stop JACK immediately
   - Clean up any temporary files created during session
   - Log all cleanup actions

---

## 4. Sustained-Touch Comparison Protocol (Deferred)

This track is **independently reviewed and separately authorized before live**.
Do not proceed without explicit user authorization after design review.

### 4.1 Comparison Method (Proposed)

**Requirement:** Matched trajectory, alignment, independent listening, modulation measurements.

**Protocol (design only):**

1. **Trajectory matching:**
   - Extract controls from original (Sentire) and model capture
   - Align by time (sample indices) or marker events
   - Compare proximity and touch_gate time series

2. **Alignment verification:**
   - Use marker impulses for coarse alignment
   - Compare control transitions (touch start/stop) for fine alignment
   - Report timing offsets and jitter

3. **Independent listening:**
   - Extract mono audio from original and model captures
   - Use same gain and filtering for fair comparison
   - Document listening environment and equipment

4. **Modulation measurement (deferred):**
   - Define modulation metric (RMS, spectral centroid, etc.)
   - Measure during sustained touch phase
   - Compare original vs model values
   - Report statistical significance if applicable

### 4.2 Timer Behavior (Clarification)

**Claim:** "User reports modulation after ~3s handled internally by Sentire, NOT OSC stream"

**Verified:**
- `02_forestPad.scd` lines 12, 32, 36, 78, 119-122, 152-160 implement timer
- Timer maps to cutoff/detune via `Sweep.kr`
- Proximity lag (3s) is separate, not timer-based
- Model interface accepts only `[f0_Hz, proximity, touch_gate]`

**Conclusion:** No timer OSC is emitted. Timer is evaluated entirely within
SuperCollider. The user's observation is consistent with internal timer behavior.

### 4.3 Deferred Implementation Conditions

**Before proceeding, the following must be independently reviewed and approved:**

1. **Design review:** This protocol must be reviewed by high-level model
2. **Hardware verification:** Confirm physical controller behavior matches
   Sentire user direction
3. **Acceptance criteria:** Define pass/fail thresholds for comparison
4. **User authorization:** Explicit approval for live capture and analysis

---

## 5. Evidence Summary

| Topic | Evidence | Status |
|-------|----------|--------|
| Clock domains | JACK default 48 kHz / 256 frames | Observed |
| Marker semantics | Channel 4 K2A(Impulse.kr) | Verified in source |
| Control semantics | `proximity >= touch_gate` | Verified in handoff |
| Touch-implies-proximity | Proximity = 1 where gate >= 0.999999 | Verified |
| Timer behavior | Internal to `02_forestPad.scd` | Verified in source |
| Model inputs | `[f0_Hz, proximity, touch_gate]` | Verified in `nnar.py` |
| No timer OSC | Not in model interface | Verified |

---

## 6. Known Limitations

| Limitation | Impact | Mitigation |
|------------|--------|------------|
| Clock drift unquantified | Cannot verify timing alignment | Log both JACK and wall clocks; avoid drift-critical operations |
| Observer best-effort | May miss transient routes | Document limitation explicitly |
| DiskOut boundary semantics | Uncertain final buffer handling | Validate frame count post-capture |
| K2A timing uncalibrated | Marker detection threshold unknown | Use high detection threshold (≥0.5) |
| No RSS baseline | Cannot detect memory leaks | Log RSS only; no verdict |
| No clock drift tolerance | Cannot verify drift | Log drift metrics only |

---

## 7. Protocol Compliance Checklist

**For each physical-controller capture session:**

- [ ] Clock domain verified (JACK default, sample rate/period logged)
- [ ] Marker impulse recorded at capture start
- [ ] All five channels captured, raw values preserved
- [ ] `proximity >= touch_gate` verified sample-wise
- [ ] Mono audio extracted (channel 0 only) before any playback
- [ ] SHA-256 checksums computed for all archived files
- [ ] Observer limitations documented in capture report
- [ ] Session-specific user approval recorded
- [ ] Preflight checklist completed successfully
- [ ] Post-capture cleanup performed and logged

---

## 8. Document Provenance

**Author:** SAIA `saia/qwen3-coder-next` (subagent, design writer)
**Date:** 14 December 2026
**Worktree:** `/tmp/opencode/forestpad-phase4-design`
**Branch:** `orch/forestpad-phase4-w/2-design`
**Source plan:** `docs/FORESTPAD_PHASE4_PLAN.md`
**Phase 3 baseline:** `90b2f0ca6cde20e03847e713efd42ed192eaa863`

**Sources reviewed:**
- `docs/FORESTPAD_PHASE4_PLAN.md` (this worktree)
- `docs/FORESTPAD_PHASE3_DESIGN.md` (this worktree)
- `docs/FORESTPAD_PHASE3_RESULTS.md` (this worktree)
- `docs/FORESTPAD_CALIBRATION_PROTOCOL.md` (this worktree)
- `docs/FORESTPAD_CHARACTERIZATION_SPEC.md` (this worktree)
- `docs/FORESTPAD_HANDOFF_20261214.md` (read-only reference)
- `docs/FORESTPAD_CONTROL_SEMANTICS.md` (read-only reference)
- `/home/marcello/sentire/Sounds/02_forestPad.scd` (read-only, Neon verified)
- `/home/marcello/Documents/polyddsp-fork-wt-export/polyddsp/export/nnar.py` (read-only)
- `/home/marcello/Documents/polyddsp-fork-wt-export/polyddsp/data_v7.py` (read-only)
- `/home/marcello/sentire/Recordings/Dataset_v7_13ch_20261210` (read-only)

**User clarifications incorporated:**
- Timer modulation is internal to Sentire sound environment, not OSC stream
- Touch-implies-proximity rule is one-way: proximity may be nonzero when touch inactive
- Proximity can remain on after triggered sound ends

---

## 9. Compliance Verification

**This document was created by design writer only. No code, audio, or live
JACK was invoked. No edits made outside `docs/FORESTPAD_PHASE4_DESIGN.md`.**

**Git verification commands (run before commit):**

```bash
cd /tmp/opencode/forestpad-phase4-design

# Check worktree status
git status --porcelain=v1

# Stage explicit file only
git add docs/FORESTPAD_PHASE4_DESIGN.md

# Show staged diff
git diff --cached

# Show diffstat
git diff --cached --stat

# Check for whitespace errors
git diff --cached --check
```

**Expected output:**
- Single file staged: `docs/FORESTPAD_PHASE4_DESIGN.md`
- No changes to other files
- No whitespace errors
- Git status clean except staged file

---

## 10. Agent Delegation Log

| Task | Agent | Model | Status |
|------|-------|-------|--------|
| Plan review | Project leader | OpenAI GPT-6.1 Terra | Approved (merge 728aa6c) |
| Protocol design | Design writer | SAIA `saia/qwen3-coder-next` | Complete (this commit) |
| Evidence verification | Neon (Herdr) | Gemini Neon | Read-only verification |

**This commit includes:**
- Design writer output only: `docs/FORESTPAD_PHASE4_DESIGN.md`
- No tests, no imports, no live audio, no control changes
- No edits to `/home/marcello/Documents/interactive_ddsp`
