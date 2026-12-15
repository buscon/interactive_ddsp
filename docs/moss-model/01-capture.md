# Moss Model Capture Session — Dataset v7 Full Recording

## Session Overview

**Date:** 2026-12-15
**Task:** 2 — Full mossAndMist dataset capture
**Agent:** general
**Model:** saia/qwen3.5-397b-a17b
**Branch:** `orch/moss-model-tasks/2-capture-record`
**Worktree:** `/tmp/opencode/moss-model-task2`

## Recording Plan

Capture full 13-channel mossAndMist dataset using Dataset v7 recorder with 20 curves across the sound environment.

### Preflight Verification (Verified)

| Check | Status | Evidence |
|-------|--------|----------|
| Recorder SHA256 (`/tmp/opencode/moss_record_v7_d8ecda9.scd`) | `61c25b1fdc15bf71744079244ba2c63fe363a5300860452c3e64557cb1172553` | `sha256sum` output |
| Sound file SHA256 (`/home/marcello/sentire/Sounds/05_moss_and_mist.scd`) | `36217583430e56d0ef476424524ab2d2a230fab4f294cbd12209d6cfc0cffef6` | `sha256sum` output |
| Disk space (>3.3GB required) | 167GB free | `df -h` output |
| Port 57131 free | Yes | `ss -tlnp` output |
| Port 8720 free | Yes | `ss -tlnp` output |
| Conflicting sclang/scsynth processes | None | `ps aux` grep |
| PipeWire running | Yes (v1.0.5) | `pactl info`, `pw-cli info 0` |

**Pre-run process snapshot:** Not captured. Only ad-hoc `ps aux` grep for sclang/scsynth before execution.

### Fresh Directories

| Purpose | Path |
|---------|------|
| Audio output | `/home/marcello/sentire/Recordings/Dataset_v7_13ch_mossAndMist_full_20261215` |
| Run logs | `/home/marcello/Documents/polyddsp-runs/moss-full-20261215` |

## Execution Command

```bash
env -u V7_CURVES \
  JACK_NO_START_SERVER=1 \
  SC_JACK_DEFAULT_OUTPUTS=none:none \
  SC_JACK_DEFAULT_INPUTS=none:none \
  QT_QPA_PLATFORM=offscreen \
  PIPEWIRE_QUANTUM=512/48000 \
  V7_SOUND=mossAndMist \
  V7_PORT=57131 \
  V7_FOLDER=/home/marcello/sentire/Recordings/Dataset_v7_13ch_mossAndMist_full_20261215 \
  timeout 2400 pw-jack sclang /tmp/opencode/moss_record_v7_d8ecda9.scd \
  > /home/marcello/Documents/polyddsp-runs/moss-full-20261215/full.log 2>&1
```

### Environment

- **PIPEWIRE_QUANTUM:** 512/48000 (requested)
- **Sample rate:** 48000 Hz (verified in log)
- **JACK:** Not started (`JACK_NO_START_SERVER=1`), PipeWire native
- **Timeout:** 2400 seconds (40 minutes)

## Results

### Exit Status

| Artifact | Status |
|----------|--------|
| Wrapper exit code (shell output) | `EXIT_CODE=0` — captured in subagent shell output only |
| `full.exit` file | **Missing** — not created in run directory |
| Server exit (in log) | `Server 'datasetV7' exited with exit code 0.` — verified in full.log line 513 |
| Post-run process snapshot | **Missing** — only ad-hoc `ps aux` grep after execution |

**Verified:** Server reported exit 0 in log.
**Unavailable:** No `full.exit` file, no structured pre/post process snapshots. Wrapper exit code visible only in ephemeral shell output.

### Broken Pipe Lines

- **Count:** 223 consecutive lines containing only `Broken pipe`
- **Location:** Lines 290–512 in `full.log`
- **Chronology in full.log:**
  - Line 285: `Dataset v7: done, files are in /home/marcello/sentire/Recordings/Dataset_v7_13ch_mossAndMist_full_20261215`
  - Line 289: `/quit` message sent to server
  - Lines 290–512: 223 × `Broken pipe`
  - Line 513: `Server 'datasetV7' exited with exit code 0.`

### Files Generated

**Output directory:** `/home/marcello/sentire/Recordings/Dataset_v7_13ch_mossAndMist_full_20261215`

| File Type | Count | Total Size |
|-----------|-------|------------|
| `.aiff` (13-channel audio) | 20 | ~3.1 GB |
| `.json` (curve metadata) | 20 | ~20 KB |
| CSV logs | 5 | ~20 KB |
| **Total** | **45 files** | **~3.1 GB** |

### Curve Summary

| Split | Count | Curves |
|-------|-------|--------|
| train | 14 | 001, 002, 003, 005, 006, 008, 009, 010, 012, 013, 015, 016, 018, 019 |
| val | 3 | 004, 011, 017 |
| test | 3 | 007, 014, 020 |

**Total duration:** ~23.7 minutes (20 curves × 1 sound)

### Completion Proof

Final log entries (verified):
```
Dataset v7: 05_moss_and_mist_curve_020 done, probe peak master -0.3 dBFS, env 1.6 dBFS
Dataset v7: done, files are in /home/marcello/sentire/Recordings/Dataset_v7_13ch_mossAndMist_full_20261215
Dataset v7: signal source and sound environment restored
Terminated
server 'datasetV7' disconnected shared memory interface
'/quit' message sent to server 'datasetV7'.
[223 × Broken pipe]
Server 'datasetV7' exited with exit code 0.
cleaning up OSC
```

### Safety Checks (Post-Run)

| Check | Status | Evidence |
|-------|--------|----------|
| Residual `.part` files | None | `find` command |
| Lingering sclang/scsynth processes | None | `ps aux` grep |
| All 20 pairs complete | Yes | File listing |

## Run Directory Contents

`/home/marcello/Documents/polyddsp-runs/moss-full-20261215/`

| File | Size | Notes |
|------|------|-------|
| `full.log` | 20846 bytes | Complete SuperCollider output (514 lines) |
| `full.exit` | **Missing** | Required artifact not created |
| Process snapshot | **Missing** | Required artifact not created |

## Notes

1. **Block size:** Log shows `driver's block size = 1024`. PIPEWIRE_QUANTUM=512 was requested. This is a recorded evidence limitation; effect uncalibrated.

2. **Warnings:** NodeProxy channel wrapping, Dstutter deprecation, envBuf keyword warnings appeared — non-fatal.

3. **Heldout files:** Files 007, 014, 020 are test split — filenames and pair existence verified only, content not opened per protocol.

4. **Missing artifacts:** Run directory lacks `full.exit` and process snapshot files. This is a recorded evidence limitation.

5. **Wrapper exit:** Exit code 0 captured in subagent shell output (`EXIT_CODE=0`), not persisted to run directory.

6. **Moss-specific metadata anomaly (factual observation, not investigated):**
   - `manifest.csv`: 5 lines (header + entries for curves 001, 002, 003, 004) — 4 curves recorded
   - `events.csv`: 5 lines (header + entries for curves 001, 002 only) — 2 curves recorded
   - Both files are short of 20 recorded audio pairs; no cause analysis performed.

## Recorded Evidence Limitations

| Limitation | Description |
|------------|-------------|
| Wrapper exit persistence | Exit code visible in shell output only, not written to `full.exit` |
| Process snapshots | No structured pre/post process snapshots; only ad-hoc `ps aux` greps |
| Block size | Driver used 1024 vs 512 requested; effect on audio uncalibrated |
| Metadata anomaly | manifest.csv and events.csv line count discrepancy (uninvestigated) |

## Training Acceptance Status

**BLOCKED** — Moss upper-harmonic safeguard uncalibrated.

The training acceptance gate is separate from the recorded evidence limitations above. The moss-specific upper-harmonic criterion requires calibration before training pipeline acceptance.

- **Block size discrepancy (512 vs 1024):** Evidence limitation, separate from training gate
- **Missing snapshots/exit file:** Evidence limitation, separate from training gate
- **Metadata anomaly:** Factual observation, uninvestigated, separate from training gate

Dataset capture completed; training pipeline acceptance deferred pending moss upper-harmonic safeguard calibration.

---

*Recording completed. Training acceptance blocked by uncalibrated moss upper-harmonic safeguard.*
