# Moss Model Experiment Handoff — Chronology, Achievements, and Open Gaps

**Status:** Experimental milestone only (not production-ready; upper-harmonic safeguard unverified)

**Date:** 2026-12-15

**Branch / Worktree:** `orch/moss-model-tasks/4-handoff` (`/tmp/opencode/moss-model-task4`)

---

## 1. Chronology & Verified Artifacts

### 1.1 Dataset Capture (2026-12-15)
- **Source capture:** `/home/marcello/sentire/Recordings/Dataset_v7_13ch_mossAndMist_full_20261215` (20 curve `.aiff` + `.json` pairs, `13ch`, `48 kHz`, `FLOAT`).
- **Recorder & patch provenance:** `/tmp/opencode/moss_record_v7_d8ecda9.scd` (`d8ecda968487e6772c4339ca779909592256b7a1:sc/record_dataset_v7.scd`), source patch `/home/marcello/sentire/Sounds/05_moss_and_mist.scd` (`sha256`: `36217583430e56d0ef476424524ab2d2a230fab4f294cbd12209d6cfc0cffef6`).
- **Caveats recorded in [01-capture.md](01-capture.md) and raw logs:**
  - `manifest.csv` (`4` curves) and `events.csv` (`2` curves: `curve_001`, `curve_002`) are incomplete inside the full `20`-curve `Dataset_v7_13ch_mossAndMist_full_20261215` capture; prior `/home/marcello/sentire/Recordings/Dataset_v7_13ch_mossAndMist_20261211` (including `005.aiff.part`) was left untouched.
  - No saved `full.exit` file or structured pre/post process snapshots in `/home/marcello/Documents/polyddsp-runs/moss-full-20261215/`.
  - Requested `PIPEWIRE_QUANTUM=512/48000` (`driver` block size `1024`); `full.log` contains `223` `Broken pipe` lines after `/quit` before `Server 'datasetV7' exited with exit code 0` (cause unknown).

### 1.2 Validation & Isolated Train/Val View
- **Validation report:** `/home/marcello/Documents/polyddsp-runs/mossandmist-data-validation-20261215/report.json` + `SHA256SUMS` — **`PASS`** on all `17` selected `train`/`val` takes (`14` train + `3` val `004, 011, 017`); test IDs `007, 014, 020` and `830737` excluded before open.
- **Regular-file view:** `/home/marcello/Documents/polyddsp-runs/mossandmist-trainval-view-20261215/` (`34` files: `17` `.aiff` + `17` `.json`, zero held-out/test files).
- **Safeguard status:** User explicitly authorized experimental training despite the upper-harmonic (`>12.5 f`) `mossAndMist` safeguard remaining **unverified**.

### 1.3 Experimental Baseline Training (20k Config, Early Stop @ 19000)
- **Run dir:** `/home/marcello/Documents/polyddsp-runs/mossandmist_20k_experimental_20261215/`
- **Logs:** `/home/marcello/Documents/polyddsp-runs/mossandmist-full-logs-20261215/` (`train.exit`: `0`, `train.log`; preceded by a 100-step smoke run).
- **Metrics (`val_log.csv`, `oracle.json`, `train.log`):**
  - Oracle `val_loss`: `36.1657` (`36.165670017401375`).
  - Early stop at step **`19000`** (`STOP: validation loss rose 3 checks in a row`, peak GPU `3.34 GiB`).
  - Best checkpoint: step **`14000`** (`best.pt`, `sha256`: `b396bec850036010512407676f5415325ef02cb395775e5409925be8e1140f33`), `val_loss = 7.734302580356598` (`val_mix = 3.7509`, `val_continuous = 3.6545`, `val_touch = 0.3289`, `loudness_corr = 0.9582`, `onset_err_ms = 0.0521`, `0` missed).

### 1.4 Initial `3×20s` Listening Examples & User Feedback
- **Examples dir:** `/home/marcello/Documents/polyddsp-runs/mossandmist-examples-experimental-20261215/` (`110`, `146.83`, `196 Hz`, mono `PCM_24`, `960,000` samples).
- **Exact user feedback:** *"The sound is very good, everything is there but one thing, the modulation of the staying in touch"*.
- **Diagnostic findings (numerical ≠ perceptual):**
  - Training data includes `72` holds (`12 > 10s`); the baseline `VoiceIDDecoder` GRU receives `timer` in `z_in` and learns high-frequency (`> 2 kHz`) spectral swell over sustained touches.
  - However, `MossAndMist` had `n_lfo = 0` and no active timer-scaled pitch detune path (`movement=None` in `render_take`), and across the `3` validation takes the baseline's late `250 ms` RMS range (`0.06–0.19 dB`) was flatter than the original (`1.04–1.41 dB`).

### 1.5 Optional Modulation Implementation & Zero-Shot A/B (Unmerged)
- **Implementation branch (separate `polyddsp` repo, unmerged):** `/tmp/opencode/polyddsp-moss-modulation` @ `5a3e53c` (`experiment/moss-optional-modulation-20261215`, base `6c772803`):
  - Opt-in `enable_modulation=False` (default off; `strict=True` compatible with `b396bec8...`; no retraining).
  - Timer-scaled exploratory pitch LFOs (`0.17, 0.23, 0.31, 0.41 Hz`, max `0.6%`) on hum voices `0..3` plus slow continuous-stem amplitude LFO (`0.13 Hz`, max `12%`) before `sounding`; `touch` stem untouched.
- **Zero-shot A/B dir:** `/home/marcello/Documents/polyddsp-runs/mossandmist-modulation-ab-20261215/` (`val_loss`: `7.7343 -> 7.7299`, late `timer_7_9s` `250 ms` RMS range `0.06–0.19 -> 0.38–0.63 dB` on val, `0.07–0.17 -> 0.44–0.56 dB` on `20s` clips). Not a perceptual improvement per user.

### 1.6 Direct Long-Touch Capture & Matched A/B Comparison
- **Raw capture:** `/home/marcello/Documents/polyddsp-runs/moss-longtouch-capture-20261215/moss_longtouch_13ch.aiff` (`sha256`: `86fd36d779e4a8d61af6c0ab2a970c432b99e414f21bbdcbcc8a178938debf8e`, `1,584,640` raw frames / `33.0133s`; delivered WAVs trimmed to `1,584,576` frames / `33.012s`, `max_ch9_active_run_s = 20.089729s`).
- **Capture & render logs:** `/home/marcello/Documents/polyddsp-runs/moss-longtouch-run-20261215/` (`capture_exit.txt = 0`, `render_exit.txt = 1` under `.venv-train` due to missing `matplotlib`, `render-system.exit = 0` under system `python3`).
- **Matched 3-way A/B outputs:** `/home/marcello/Documents/polyddsp-runs/moss-longtouch-ab-20261215/` (`manifest.json`, `SHA256SUMS`, `3` mono `PCM_24` WAVs + `3` same-basename 4-panel PNGs, `shared_gain = 0.4727865853602428`, `seed = 0`):
  - High-frequency (`> 2 kHz`) energy fraction increases across `hold_1_3s -> hold_7_9s -> hold_17_19s` in all three (`original`: `0.0028 -> 0.0159 -> 0.0544`; `baseline`: `0.0026 -> 0.0170 -> 0.0517`; `modulated`: `0.0026 -> 0.0171 -> 0.0518`).
  - `250 ms` RMS range remains flatter in both models (`baseline`: `0.236 / 0.145 / 0.075 dB`; `modulated`: `0.126 / 0.664 / 0.419 dB`) than original `ch2/3` (`2.949 / 1.505 / 1.760 dB`).
- **Exact user verdict:** *"the original has a modulation which is not there in both the baseline and the optional-modulation version"*.

---

## 2. What Is Missing / Open Risks

1. **Sustained-touch modulation modeling:** Remains unresolved across both `forestPad` and `mossAndMist` (do **not** assume identical root causes across sounds). Note: `harmonicSwarm` received positive user listening feedback.
2. **Unverified upper-harmonic safeguard:** `mossAndMist` (`> 12.5 f`) safeguard remains uncalibrated/unverified; current training is strictly an experimental milestone.
3. **Held-out evaluation:** Test curves `007, 014, 020` and held-out recording `830737` remain strictly unopened.
4. **Deployment & remaining sounds:** No physical-controller or live `scsynth` deployment verified for `mossAndMist`; `nn.ar` TorchScript export branch gap remains open; a `whisperingCanopy` v7 dataset was not identified in the inspected locations.
5. **Unmerged code provenance:** `experiment/moss-optional-modulation-20261215` (`@5a3e53c`) in `/tmp/opencode/polyddsp-moss-modulation` is unmerged and kept isolated from protected `BASE`.
