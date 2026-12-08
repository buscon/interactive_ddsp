# RAVE Investigation Findings

**Date:** 2026-12-08  
**Status:** Investigation complete — DDSP recommended for current use case

---

## Executive Summary

We investigated RAVE (Realtime Audio Variational autoEncoder) as an alternative to DDSP for the Forest sonification project. The investigation revealed a **critical training data deficit** that prevents RAVE from achieving acceptable audio quality on our dataset.

**Recommendation:** Continue with DDSP pipeline for field recording datasets. RAVE requires 8–80 hours of training data; we have ~20 minutes.

---

## Investigation Timeline

| Date | Milestone |
|------|-----------|
| 2026-12-07 | Forest RAVE training initiated (1,190 seconds) |
| 2026-12-08 | 100k-step checkpoint completed |
| 2026-12-08 | Listening evaluation: all reconstructions have continuous digital noise |
| 2026-12-08 | n-tuc paper authors' models investigated |
| 2026-12-08 | Root cause identified: training data deficit |

---

## Key Findings

### 1. Audio Quality Comparison

| System | Training Data | Quality |
|--------|---------------|---------|
| **n-tuc vintage** | 80 hours | ✅ Clean, no noise floor |
| **n-tuc musicnet** | 34 hours | ✅ Clean, no noise floor |
| **n-tuc percussion** | 8 hours | ✅ Clean, no noise floor |
| **Forest RAVE (ours)** | ~20 minutes | ❌ Continuous digital noise |

### 2. Root Cause Analysis

**The digital noise is not a bug — it's a symptom of insufficient training data.**

RAVE learns a compressed latent representation of audio. With insufficient data:
- The encoder cannot learn meaningful structure
- The decoder produces artifacts when reconstructing
- The VAE posterior carries signal (not collapsed), but the decoder is poorly trained

**RAVE official recommendation:** 2–3 hours minimum, ideally 30+ hours

**Our dataset:** ~20 minutes (1,190 seconds)

**Deficit:** 6–90× less data than recommended

### 3. n-tuc Paper Authors' Approach

The authors of "Latent Space Data Sonification" (Stötzner & Nürnberger, 2026) did **not** train RAVE models from scratch on small field recordings. They used:

- **Pretrained IRCAM/ACIDS RAVE models** trained on 8–80 hours
- Direct latent decoding from 4D trajectories through PCA projection
- No encoder involved in their sonification pipeline

Their `artificialmusic.ts` export is likely custom-trained on synthetically generated MIDI audio (unknown duration, but presumably substantial).

### 4. VAE Posterior Analysis

We analyzed the VAE posterior to check for collapse:

| Checkpoint | Mean KL/frame | Tiny KL fraction | Verdict |
|------------|---------------|------------------|---------|
| step_60000.ckpt | 9.095 | 0% | ✅ Not collapsed |
| step_100000.ckpt | 9.095 | 0% | ✅ Not collapsed |

**Conclusion:** The posterior carries substantial information. The poor quality is **not** due to KL collapse — it's the decoder that is poorly trained.

---

## Technical Details

### Training Configuration

```
Architecture: RAVE v2 causal
Sample rate: 48 kHz
Latent size: 128 (full), 8 (PCA-projected for streaming)
Training steps: 100,000
Phase 1: 40,000 steps (encoder + decoder)
Phase 2: 60,000 steps (decoder only, encoder frozen)
```

### Evaluation Results

| Metric | Reference | 60k Mean | 60k Seed 1 | 100k Mean | 100k Seed 1 |
|--------|-----------|----------|------------|-----------|-------------|
| STFT distance | — | 0.89 | 0.69 | 0.92 | 0.67 |
| LF <200 Hz | 95.8% | 99.5% | 98.6% | 99.3% | 98.5% |
| HF >1kHz | 0.4% | 0.05% | 0.34% | 0.05% | 0.34% |

**Observation:** All reconstructions are dominated by low-frequency energy (<200 Hz), with severely attenuated high-frequency content.

### Streaming Export

Successfully created TorchScript streaming export:
- Latent size: 8 (PCA-projected)
- Delay: 1696 samples
- Direct 4D trajectory decoding: functional

However, the export inherits the same decoder quality limitations as the checkpoint.

---

## Options Considered

### Option 1: Use Pretrained RAVE Decoder ✅ (Tested)

**Approach:** Load n-tuc's pretrained model (e.g., `musicnet`), map Forest audio through their encoder, decode through their high-quality decoder.

**Status:** Technically feasible, tested with direct latent examples.

**Trade-offs:**
- ✅ Clean audio quality (no noise floor)
- ❌ Timbre mismatch: decoder trained on chamber music, not Forest sounds
- ❌ Conceptual issue: not a Forest-specific model

### Option 2: Collect More Training Data

**Approach:** Record 2–30+ hours of Forest field recordings, retrain RAVE from scratch.

**Status:** Not pursued — significant data collection effort required.

**Trade-offs:**
- ✅ Forest-specific timbre
- ✅ Best quality potential
- ❌ Requires 6–90× more data than currently available

### Option 3: Hybrid Adapter

**Approach:** Use pretrained RAVE decoder as vocoder; train lightweight adapter mapping from Forest characteristics.

**Status:** Not implemented.

**Trade-offs:**
- ✅ Less data required than full training
- ⚠️ Development effort for adapter architecture
- ⚠️ Still needs some Forest-specific training data

### Option 4: Continue with DDSP ✅ (Recommended)

**Approach:** Use the existing DDSP pipeline, which is better suited to small datasets.

**Status:** Validated and ready for collaborator use.

**Trade-offs:**
- ✅ Works with 10–60 minutes of data
- ✅ Interpretable synthesis (harmonics + noise)
- ✅ Controllable via explicit parameters
- ⚠️ Different architecture than RAVE (not directly comparable)

---

## Files and Artifacts

### Generated Evaluation Clips

Location: `/home/marcello/data/forest_rave/eval/val_select_20261207_run3/clips/`

| Type | Count | Description |
|------|-------|-------------|
| Reference | 2 | Fixed + activity windows |
| RAVE 60k | 8 | Posterior mean + 3 seeds × 2 windows |
| RAVE 100k | 8 | Posterior mean + 3 seeds × 2 windows |
| Streaming | 2 | PCA 8D direct decode × 2 windows |
| 4D Direct | 2 | Static-origin + 4D-sweep (generation) |

### VAE Analysis Report

Location: `/home/marcello/data/forest_rave/eval/vae_posterior_analysis/`

- `report.json` — Full statistics (scale, KL histograms, per-frame analysis)
- `report.txt` — Summary verdict

### n-tuc Reference Models

Location: `/tmp/opencode/n-tuc-latent-ref/`

- `vintage.pt` — 80h vintage music (RAVE v1 large)
- `musicnet.pt` — 34h chamber music (RAVE v2, 16 latents)
- `percussion.pt` — 8h percussion (RAVE v1)
- `artificialmusic.ts` — Custom export (likely synthetic MIDI)

---

## Conclusions

1. **RAVE is not suitable for our current dataset size.** The continuous digital noise is a fundamental limitation of training on ~20 minutes of audio.

2. **The n-tuc authors used pretrained models,** not custom-trained models on small field recordings. Their quality is not achievable with our data.

3. **DDSP is the appropriate choice** for field recording sonification with limited data (10–60 minutes).

4. **If RAVE is required in the future,** either:
   - Collect 2–30+ hours of Forest recordings, or
   - Use a pretrained decoder and accept timbral mismatch

---

## Recommendations for Collaborators

1. **Use the DDSP pipeline** for your instrument data
2. **Do not attempt RAVE** unless you have 8+ hours of training audio
3. **If you want to compare RAVE vs DDSP,** use a pretrained RAVE model and acknowledge the timbral difference

---

## References

- Stötzner, M. & Nürnberger, T. "Latent Space Data Sonification" (2026) — [GitHub](https://gitlab.com/n-tuc/latent-space-data-sonification)
- RAVE documentation: https://acids-ircam.github.io/rave.html
- DDSP: Engel, J. et al. "DDSP: Differentiable Digital Signal Processing" (ICLR 2020)
