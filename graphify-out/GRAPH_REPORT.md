# Graph Report - interactive_ddsp  (2026-12-08)

## Corpus Check
- 142 files · ~2,007,810 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 7 file(s) not represented in the graph (top: .scd 5, (none) 1, .csv 1)

## Summary
- 2303 nodes · 3541 edges · 138 communities (118 shown, 20 thin omitted)
- Extraction: 98% EXTRACTED · 2% INFERRED · 0% AMBIGUOUS · INFERRED: 70 edges (avg confidence: 0.89)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `372c5157`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- paired_take.py
- SensorDDSP
- smoke_test_sensor_ddsp.py
- os
- sensor_ddsp.py
- model
- model
- model
- model
- model
- model
- train_paired_ddsp.py
- PairedTakeDataset
- eval_stageB_v5.py
- Track A Proof-of-Concept Report: DDSP vs RAVE Bake-off
- eval_stageB.py
- V9 Stage B — Final Report
- pathlib
- V7 Onset Rebuild Report
- GenericControlDDSP
- model
- audit_onset_alignment.py
- json
- train
- model
- preprocess
- V6 Ablation Final Report
- .step
- AlignedChunkDatasetV5
- Headless Dataset Recording
- TestSyntheticDataPipeline
- V6 Ablation Brief for Claude Code Review
- V6 Attack Ablation Report
- V9 f0 Freeze Postmortem
- numpy
- Generic Multi-Control DDSP
- sys
- Full report: touch-event audit, v6 re-record, v9 trainer and first v9 run
- V9 Stage B Results — NO-GO Decision
- 4. Frame-Sampling Convention, ZOH State, Ordering, and Gaps
- model
- Collab Pipeline Release — Generic Multi-Control DDSP
- V9 Attack-Lag Fix: Results
- V9 Stage B Failure: Data Distribution Shift
- model
- model
- model
- model
- TestConfigLoading
- analyze_v6_lag.py
- V9 Data Fix Report
- Project Timeline - Interactive DDSP
- train
- train
- train
- Dataset v6: Channel Structure & Usage
- GitHub Issues Update Summary
- GitHub Projects - How to Set Up a Gantt Chart
- proximity_viz.py
- rebuild_onsets_from_audio.py
- main
- train
- train
- compute_shape_loss
- confirm_attack_ab.py
- V7 Plan — Onset-Weighted Multiscale Loss (v2, Mistral Models)
- V9 Stage B Training Launch Report
- V9 Status and Next Steps
- prepare_aligned_data_v5.py
- test_shape_loss_v9.py
- V9 Stage B — Required Fixes Summary
- V9 onset lag measurement on Dataset v6
- prepare_aligned_data.py
- TestShapeLoss
- TestImportSmokeTests
- TestReRunExistingTests
- onset_weighting
- data
- data
- data
- data
- data
- Full Report — Touch-Event Restoration in Sensor DDSP (V6 → V8c)
- Track A v6 Addendum (2026-11-21)
- Sensor Sonification Plan
- loss_weights
- V8 Report
- Key Findings (so far)
- V7 Target Audibility Report — CORRECTED (Full Dataset)
- V8c Brief for Opus — "no touch event in preds; staying-in-touch plays at touch time"
- engine-ddsp
- TestConfigValidation
- TestEdgeCases
- onset_weighting
- onset_weighting
- loss_weights
- onset_weighting
- loss_weights
- onset_weighting
- loss_weights
- onset_weighting
- Bake-off comparison: Track A (DDSP) vs Track B (RAVE) — sensor-driven synthesis on Sentire
- V8 Conceptual Issue Brief — for Claude Opus 5.5 review
- V8c Results Brief — for Opus verification (project rule: results gate)
- make_onset_demo.py
- Phase 0: Prototype Bake-off (DDSP vs RAVE)
- test_v9_quad5_port.py
- loss_weights
- V7 Evaluation Report
- RAVE arm decision rule (pre-written before mapper training)
- Track B (RAVE) — Arm P results and bake-off position
- SuperCollider Debugging Notes
- TestBatchPreparation
- .test_evaluate_model_basic
- evaluate_model
- Data Characteristics
- Implementation Roadmap
- Multi-Sound Replay (Dataset Multiplication)
- AGENTS.md — interactive_ddsp (project-local rules)
- config_sensor_v9_armE_shape.yaml
- config_sensor_v9_stageB.yaml
- config_sensor_v9_stageB_fix.yaml
- config_sensor_v9_stageB_fixed.yaml
- V9 best listening set
- Next Steps
- Training Curriculum
- add_shape_loss
- _target_active_mask
- TestSingleTrainingStep
- Architecture Overview
- Related Work
- Project Goals
- Success Criteria
- Notes
- run_both.sh
- scripts/README.md

## God Nodes (most connected - your core abstractions)
1. `SensorDDSP` - 76 edges
2. `GenericControlDDSP` - 43 edges
3. `AlignedChunkDatasetV5` - 40 edges
4. `PairedTakeDataset` - 39 edges
5. `load_paired_take_manifest()` - 24 edges
6. `multiscale_fft()` - 24 edges
7. `safe_log()` - 22 edges
8. `AlignedChunkDataset` - 21 edges
9. `model` - 19 edges
10. `align_paired_take()` - 19 edges

## Surprising Connections (you probably didn't know these)
- `Executive Summary` --references--> `EngineDDSP`  [INFERRED]
  SENSOR_SONIFICATION_PLAN.md → engine_ddsp/model.py
- `v1.0-collab (2026-12-03)` --references--> `GenericControlDDSP`  [INFERRED]
  docs/COLLAB_PIPELINE_RELEASE.md → engine_ddsp/generic_ddsp.py
- `v1.0-collab (2026-12-03)` --references--> `PairedTakeDataset`  [INFERRED]
  docs/COLLAB_PIPELINE_RELEASE.md → engine_ddsp/paired_data.py
- `2. `engine_ddsp/sensor_data_v5.py`` --references--> `_set_notes_path()`  [INFERRED]
  docs/archive/ONSET_REBUILD_REPORT.md → engine_ddsp/sensor_data_v5.py
- `7. Open findings and candidate causes (nothing applied)` --references--> `frame_weights()`  [INFERRED]
  docs/FULL_REPORT_v6_v9.md → engine_ddsp/sensor_ddsp.py

## Import Cycles
- None detected.

## Communities (138 total, 20 thin omitted)

### Community 0 - "paired_take.py"
Cohesion: 0.08
Nodes (27): align_paired_take(), _append_channel_event(), ChannelSpec, ClockFit, _inspect_audio_wav(), _is_finite_number(), load_paired_take_manifest(), _load_per_channel_events() (+19 more)

### Community 1 - "SensorDDSP"
Cohesion: 0.06
Nodes (23): _onset_from_touch(), SensorDDSP, _onset_touch(), test_default_buffer_unchanged(), test_kwarg_sets_buffer(), test_old_five_key_call_unchanged(), test_onset_weighting_pass_through(), test_set_attack_lag_after_load_state_dict() (+15 more)

### Community 2 - "smoke_test_sensor_ddsp.py"
Cohesion: 0.05
Nodes (17): AlignedChunkDataset, estimate_f0_base(), _notes(), main(), test_dataset_alignment(), test_forward_pass(), test_git_untouched(), test_gradients() (+9 more)

### Community 3 - "os"
Cohesion: 0.08
Nodes (12): multiscale_fft(), safe_log(), build_synthetic_reverb(), compute_metrics_with_same_len(), compute_multiscale_loss(), compute_rms_envelope(), compute_spectral_centroid_envelope(), compute_touch_from_sensor() (+4 more)

### Community 4 - "sensor_ddsp.py"
Cohesion: 0.10
Nodes (11): EngineDDSP, _mlp(), amp_to_impulse_response(), fft_convolve(), gru(), harmonic_synth(), mlp(), remove_above_nyquist() (+3 more)

### Community 5 - "model"
Cohesion: 0.04
Nodes (48): data, chunk_s, notes_json, root, train_curves, train_sounds, val_curves, val_sounds (+40 more)

### Community 6 - "model"
Cohesion: 0.04
Nodes (48): data, chunk_s, notes_json, root, train_curves, train_sounds, val_curves, val_sounds (+40 more)

### Community 7 - "model"
Cohesion: 0.04
Nodes (48): data, chunk_s, notes_json, root, train_curves, train_sounds, val_curves, val_sounds (+40 more)

### Community 8 - "model"
Cohesion: 0.04
Nodes (48): data, chunk_s, notes_json, root, train_curves, train_sounds, val_curves, val_sounds (+40 more)

### Community 9 - "model"
Cohesion: 0.04
Nodes (47): data, chunk_s, notes_json, root, train_curves, train_sounds, val_curves, val_sounds (+39 more)

### Community 10 - "model"
Cohesion: 0.04
Nodes (46): data, align_audio, chunk_s, notes_json, root, train_curves, train_sounds, val_curves (+38 more)

### Community 11 - "train_paired_ddsp.py"
Cohesion: 0.08
Nodes (9): TestLossFunctions, TestMaskHandling, evaluate_model(), load_config(), main(), masked_spectral_loss(), prepare_batch(), silence_loss_fn() (+1 more)

### Community 12 - "PairedTakeDataset"
Cohesion: 0.09
Nodes (4): PairedTakeDataset, TestPairedTakeDataset, write_aligned_take(), write_pcm16_wav()

### Community 13 - "eval_stageB_v5.py"
Cohesion: 0.07
Nodes (23): _apply_lfo_buffers(), build_synthetic_reverb(), compute_active_frame_metrics(), compute_dynamics_metrics(), compute_hf_ratio(), compute_metrics_with_same_len(), compute_mod_depth(), compute_multiscale_loss() (+15 more)

### Community 14 - "Track A Proof-of-Concept Report: DDSP vs RAVE Bake-off"
Cohesion: 0.05
Nodes (41): 1. Dataset & Alignment, 2. Model, 3. Training Recipe & Collapse Analysis, 4. Overfit Gate, 5. Stage B Held-Out Results, 6. Sensor Conditioning Evidence, 7. Curve-018 Ablation Anomaly, 8. Caveats & Reproducibility (+33 more)

### Community 15 - "eval_stageB.py"
Cohesion: 0.07
Nodes (19): band_shape_corr(), load_files(), main(), __init__(), rms_env(), band_shape_corr(), main(), build_synthetic_reverb() (+11 more)

### Community 16 - "V9 Stage B — Final Report"
Cohesion: 0.05
Nodes (38): Appendix: Commands, Available Files, Code (`engine_ddsp/sensor_ddsp.py`), Completed Runs, Config (`config_sensor_v9_stageB_fixed.yaml`), Critical: f0 Learning Failure, Current Behavior (After Fix), Data (`bakeoff_data_aligned_v6/index.json`) (+30 more)

### Community 17 - "pathlib"
Cohesion: 0.08
Nodes (14): block_average(), Dataset, get_files(), load_multichannel(), preprocess_file(), run_preprocessing(), curve_from_4ch(), curve_from_csv() (+6 more)

### Community 18 - "V7 Onset Rebuild Report"
Cohesion: 0.06
Nodes (23): 1. `config_sensor_v6_onsetw.yaml`, 1. `rebuild_onsets_from_audio.py`, 2. `bakeoff_notes_v5_audio.json`, 2. `engine_ddsp/sensor_data_v5.py`, 3. `audit_audio_onsets.py`, 3. `train_sensor_ddsp_v5.py`, Alignment Verification, Audio-derived Onsets Statistics (+15 more)

### Community 20 - "model"
Cohesion: 0.06
Nodes (32): data, chunk_s, root, train_curves, train_sounds, val_curves, val_sounds, model (+24 more)

### Community 21 - "audit_onset_alignment.py"
Cohesion: 0.09
Nodes (13): analyze_file(), compute_statistics(), detect_audio_onset(), get_touch_onsets(), main(), make_decision(), OnsetMatch, SoundStats (+5 more)

### Community 22 - "json"
Cohesion: 0.09
Nodes (5): f0_median(), main(), snap(), extract_touch_onsets(), main()

### Community 23 - "train"
Cohesion: 0.07
Nodes (29): data, chunk_s, root, train_curves, train_sounds, val_curves, val_sounds, loss (+21 more)

### Community 24 - "model"
Cohesion: 0.07
Nodes (29): data, chunk_s, root, train_curves, train_sounds, val_curves, val_sounds, model (+21 more)

### Community 25 - "preprocess"
Cohesion: 0.07
Nodes (27): data, data_location, extension, model, block_size, hidden_size, n_bands, n_harmonic (+19 more)

### Community 26 - "V6 Ablation Final Report"
Cohesion: 0.07
Nodes (27): Analysis, Attack Loss, Audio Validity, Combined Losses, Dataset, Evaluation Metrics (20 held-out samples), Executive Summary, Experimental Setup (+19 more)

### Community 27 - ".step"
Cohesion: 0.10
Nodes (7): _iter_osc_messages(), load_sensor_ddsp(), main(), osc_loop(), _parse_osc_message(), PartitionedReverb, StreamingSensorDDSP

### Community 28 - "AlignedChunkDatasetV5"
Cohesion: 0.20
Nodes (14): AlignedChunkDatasetV5, test_align_false_is_unshifted(), test_chunks_no_padding_and_epoch_len_consistent(), test_default_v6_no_shift_no_trim(), test_epoch_len_matches_deterministic_chunk_count(), test_old_provenance_no_offset_unchanged(), test_old_real_dataset_align_true_equals_false(), test_real_v6_smoke() (+6 more)

### Community 29 - "Headless Dataset Recording"
Cohesion: 0.08
Nodes (24): Alternative: SuperCollider IDE, Configuration, Duration, Files, Files are silent, Headless Dataset Recording, How It Works, "late" messages (+16 more)

### Community 30 - "TestSyntheticDataPipeline"
Cohesion: 0.11
Nodes (3): create_synthetic_paired_take(), TestSyntheticDataPipeline, write_pcm16_wav()

### Community 31 - "V6 Ablation Brief for Claude Code Review"
Cohesion: 0.09
Nodes (21): Historical project material, Constraints, Context, Dataset Change (V4c → V6), Executive Summary, Files Available (If You Have Access), Loss Functions, Model Architecture (+13 more)

### Community 32 - "V6 Attack Ablation Report"
Cohesion: 0.09
Nodes (22): Ablation Analysis, Audio Validity, Comparison Table (20 held-out samples, curves 017-020), Comparison: V4c → V6 Baseline → V6 + Attack, Evaluation Results, Executive Summary, Files Produced, Future Experiments (+14 more)

### Community 33 - "V9 f0 Freeze Postmortem"
Cohesion: 0.09
Nodes (22): 1. Coupled Outputs Are Dangerous, 2. Metrics Don't Capture Everything, 3. The Real Problem: Note Input Scale, Appendix: Commands, Evaluate, Executive Summary, Files Changed, Git History (+14 more)

### Community 34 - "numpy"
Cohesion: 0.19
Nodes (14): estimate_f0(), find_attack(), lp_logenergy(), main(), scale_freqs(), attack(), compare(), dyn() (+6 more)

### Community 35 - "Generic Multi-Control DDSP"
Cohesion: 0.09
Nodes (22): 1. Prepare Paired-Take Data, 2. Configure Training, 3. Train, 4. Monitor, Architecture, "Channel count mismatch" error, CLI Options, Configuration Reference (+14 more)

### Community 37 - "Full report: touch-event audit, v6 re-record, v9 trainer and first v9 run"
Cohesion: 0.10
Nodes (18): 1. Goal, 2. Audit of the existing (v8) dataset (`docs/TOUCH_DATASET_AUDIT.md`), 3. TouchSync test (`docs/TOUCH_SYNC_RESULTS.md`), 4. v6 dataset (`docs/V6_DATASET.md`), 5. v9 trainer changes (`docs/V9_TRAINER.md`), 6. First v9 run (2000 steps, batch 8, from scratch, 13 min, `runs/bakeoff_ddsp_poc/v9_scratch/`), 7. Open findings and candidate causes (nothing applied), 7b. Root-cause analysis (Opus, read-only, scratch scripts in `scratchpad/opus_rca/`) (+10 more)

### Community 38 - "V9 Stage B Results — NO-GO Decision"
Cohesion: 0.10
Nodes (19): 1. Overfit ≠ Generalization, 2. Peak_ms=40 Insufficient, 3. w_rms=10 May Be Too High, 4. No Per-Sound Adaptation, Decision Record, Executive Summary, Full Results Comparison, Git Status (+11 more)

### Community 39 - "4. Frame-Sampling Convention, ZOH State, Ordering, and Gaps"
Cohesion: 0.11
Nodes (18): 1. Purpose and Design Principles, 2.1 Top-Level Fields, 2.2 Channels, 2.3 Control CSV Formats, 2. Manifest Schema (`paired_take_v1`), 3.1 `shared_clock`, 3.2 `independent_clocks`, 3. Clock Relationship (`clock`) (+10 more)

### Community 40 - "model"
Cohesion: 0.11
Nodes (18): model, attack_lag_s, block_size, f0_base_hz_override, hidden_size, lfo_depth_add_base, lfo_depth_mul_base, lfo_rate_base (+10 more)

### Community 41 - "Collab Pipeline Release — Generic Multi-Control DDSP"
Cohesion: 0.11
Nodes (17): 1. Prepare Your Data, 2. Write Manifest, 3. Validate & Align, 4. Train Model, 5. Monitor Training, Architecture, Changelog, Citation (+9 more)

### Community 42 - "V9 Attack-Lag Fix: Results"
Cohesion: 0.12
Nodes (16): Caveats, Change, Corrections to how the results above should be read, Draft plan for the next run (not approved), Dynamics, Follow-up findings and draft plan (added 2026-11-26), Listening, Listening feedback: priorities for the next run (added 2026-11-26) (+8 more)

### Community 43 - "V9 Stage B Failure: Data Distribution Shift"
Cohesion: 0.12
Nodes (15): 1. Attack Energy vs Sustain, 2. Training Signal Imbalance, 3. Explains Stage B Results, Critical Finding, Files, Option 1: Rebalance Train/Val Split (RECOMMENDED), Option 2: Train on Short-Touch Only, Option 3: Touch-Conditioned Model (+7 more)

### Community 44 - "model"
Cohesion: 0.13
Nodes (15): model, attack_lag_s, block_size, f0_base_hz_override, hidden_size, lfo_depth_add_base, lfo_depth_mul_base, lfo_rate_base (+7 more)

### Community 45 - "model"
Cohesion: 0.13
Nodes (15): model, attack_lag_s, block_size, f0_base_hz_override, hidden_size, lfo_depth_add_base, lfo_depth_mul_base, lfo_rate_base (+7 more)

### Community 46 - "model"
Cohesion: 0.13
Nodes (15): model, attack_lag_s, block_size, f0_base_hz_override, hidden_size, lfo_depth_add_base, lfo_depth_mul_base, lfo_rate_base (+7 more)

### Community 47 - "model"
Cohesion: 0.13
Nodes (15): model, attack_lag_s, block_size, f0_base_hz_override, hidden_size, lfo_depth_add_base, lfo_depth_mul_base, lfo_rate_base (+7 more)

### Community 49 - "analyze_v6_lag.py"
Cohesion: 0.22
Nodes (8): analyse(), centre_ms(), clean(), envelope_db(), hp_filter(), main(), measure_onset(), stats()

### Community 50 - "V9 Data Fix Report"
Cohesion: 0.14
Nodes (13): 1-Batch Forward Pass, 1. Exclude 04_modularPercussions, 2. Stratified Split by Touch Time, 3. Code Updates, Changes Made, Consistency Checks, Delegation Log, Git Summary (+5 more)

### Community 51 - "Project Timeline - Interactive DDSP"
Cohesion: 0.14
Nodes (13): Critical Path, Dependencies, Executive Summary, Gantt Chart (Text-based), Notes, Phase M0: Decision and Setup, Phase M1: Data Pipeline, Phase M2: Model (+5 more)

### Community 52 - "train"
Cohesion: 0.15
Nodes (13): train, batch, decay_over, eval_curves, eval_every, lr_start, lr_stop, overlap (+5 more)

### Community 53 - "train"
Cohesion: 0.15
Nodes (13): train, batch, decay_over, eval_curves, eval_every, lr_start, lr_stop, overlap (+5 more)

### Community 54 - "train"
Cohesion: 0.15
Nodes (13): train, batch, decay_over, eval_curves, eval_every, lr_start, lr_stop, overlap (+5 more)

### Community 55 - "Dataset v6: Channel Structure & Usage"
Cohesion: 0.15
Nodes (12): Channels 0-3 (Master + Touch Layer Audio), Dataset v6: Channel Structure & Usage, Excluding 04_modularPercussions, Loss Computation, Model Inputs, Model Output, Original 7-Channel Recording Structure, Potential Future Uses (+4 more)

### Community 56 - "GitHub Issues Update Summary"
Cohesion: 0.15
Nodes (12): Files Updated (Local Codebase), GitHub Issues That Need Manual Update, GitHub Issues Update Summary, Instructions to Update GitHub Issues, Issue #1: Prototype bake-off: DDSP vs RAVE, Issue #4: Record replay dataset with sync check, Issue #5: Update preprocess.py: stats, trajectory split, held-out sounds, Option 1: Manual Update (Recommended) (+4 more)

### Community 57 - "GitHub Projects - How to Set Up a Gantt Chart"
Cohesion: 0.15
Nodes (12): Alternative: Use the Project Board + Timeline, Current Status, GitHub Projects - How to Set Up a Gantt Chart, How to Create a Project with Timeline/Gantt View, Links, Next Steps, Overview, Recommended Project Structure (+4 more)

### Community 58 - "proximity_viz.py"
Cohesion: 0.19
Nodes (3): compute_envelope(), load_sensor(), main()

### Community 59 - "rebuild_onsets_from_audio.py"
Cohesion: 0.21
Nodes (4): compute_spectral_flux(), detect_audio_onsets_from_flux(), main(), onsets_to_frame_list()

### Community 60 - "main"
Cohesion: 0.15
Nodes (4): find_good_chunk(), FixedChunkDataset, main(), prepare_batch()

### Community 61 - "train"
Cohesion: 0.17
Nodes (12): train, batch, decay_over, eval_curves, eval_every, lr_start, lr_stop, overlap (+4 more)

### Community 62 - "train"
Cohesion: 0.17
Nodes (12): train, batch, decay_over, eval_curves, eval_every, lr_start, lr_stop, overlap (+4 more)

### Community 64 - "confirm_attack_ab.py"
Cohesion: 0.24
Nodes (4): count_valid_onsets(), main(), select_balanced_batch(), compute_attack_metrics()

### Community 65 - "V7 Plan — Onset-Weighted Multiscale Loss (v2, Mistral Models)"
Cohesion: 0.18
Nodes (10): 1. Onset Source (CORRECTED), 2. Audibility Finding (CORRECTED — Full Dataset), 3. V7 Solution (Implemented & Verified), 4. Execution Plan, 5. Training Commands, 6. Success Criteria, 7. Open Decisions, 8. Git State (+2 more)

### Community 66 - "V9 Stage B Training Launch Report"
Cohesion: 0.18
Nodes (10): Background, Git Status, Monitoring, Next Steps, Seed 0 (COMPLETED), Seed 1 (IN PROGRESS), Stage B Configuration, Success Criteria for Stage B (+2 more)

### Community 67 - "V9 Status and Next Steps"
Cohesion: 0.18
Nodes (10): 1. What we did, 2. Current state, 3.1 `attack_lag_s` is back at the old v8 value of 0.4 s (new finding, likely important), 3.2 The freeze postmortem's explanation is unproven, 3.3 Pitch, 3.4 Evaluation, 3. Problems in the current setup, 4. How to improve it (+2 more)

### Community 68 - "prepare_aligned_data_v5.py"
Cohesion: 0.29
Nodes (4): align_sensor_to_audio(), compute_touch_time(), main(), read_proximity_curve()

### Community 70 - "V9 Stage B — Required Fixes Summary"
Cohesion: 0.20
Nodes (9): Files Changed, Git Status, Issue 1: Swarm Modulation Starts at Frame 1 ✓ FIXED, Issue 2: Compressed Dynamics ✓ TO BE FIXED, Issue 3: f0 Head Doesn't Use Note Input ✓ FIXED, Issues Identified, Next Steps, Re-training Plan (+1 more)

### Community 71 - "V9 onset lag measurement on Dataset v6"
Cohesion: 0.20
Nodes (9): A. Unshifted timeline (primary result), per sound, X = 12 dB, B. Touch-layer onset lag versus the brief's reference values, C. Threshold sensitivity (unshifted, audio target), Caveats, D. Aligned timeline (brief's shift), E. Recommendation, Headline, Method (+1 more)

### Community 73 - "prepare_aligned_data.py"
Cohesion: 0.31
Nodes (4): align_sensor_to_audio(), compute_touch_time(), main(), read_proximity_curve()

### Community 77 - "onset_weighting"
Cohesion: 0.22
Nodes (8): model, onset_weighting, dilate_frames, dilate_ms, enabled, factor, touch_rate_hz, window_ms

### Community 78 - "data"
Cohesion: 0.22
Nodes (9): data, align_audio, chunk_s, notes_json, root, train_curves, train_sounds, val_curves (+1 more)

### Community 79 - "data"
Cohesion: 0.22
Nodes (9): data, align_audio, chunk_s, notes_json, root, train_curves, train_sounds, val_curves (+1 more)

### Community 80 - "data"
Cohesion: 0.22
Nodes (9): data, align_audio, chunk_s, notes_json, root, train_curves, train_sounds, val_curves (+1 more)

### Community 81 - "data"
Cohesion: 0.22
Nodes (9): data, align_audio, chunk_s, notes_json, root, train_curves, train_sounds, val_curves (+1 more)

### Community 82 - "data"
Cohesion: 0.22
Nodes (9): data, align_audio, chunk_s, notes_json, root, train_curves, train_sounds, val_curves (+1 more)

### Community 83 - "Full Report — Touch-Event Restoration in Sensor DDSP (V6 → V8c)"
Cohesion: 0.22
Nodes (8): 1. Goal, 2. What was done (chronological), 3. Achieved ✅, 4. Not achieved ❌, 5. My review (project leader), 6. Opus review (results gate, session ses_dfc3788b6ffexm6MpW8nvNphHV), 7. Artifacts, Full Report — Touch-Event Restoration in Sensor DDSP (V6 → V8c)

### Community 84 - "Track A v6 Addendum (2026-11-21)"
Cohesion: 0.22
Nodes (8): Files, Gap Analysis, Git, Per-Sound Breakdown (v6), Recommendations, Results: v4c vs v6 (held-out, 20 files), Summary, Track A v6 Addendum (2026-11-21)

### Community 85 - "Sensor Sonification Plan"
Cohesion: 0.22
Nodes (8): Data Augmentation Strategies, Dataset Recording Script, Executive Summary, Files and Directories, Logseq Links, Sensor Signal and Touch, Sensor Sonification Plan, Version History

### Community 86 - "loss_weights"
Cohesion: 0.25
Nodes (7): loss_weights, onset_rms_factor, w_attack, w_lin, w_mod_spec, w_multiscale, w_rms

### Community 87 - "V8 Report"
Cohesion: 0.25
Nodes (7): Code Change, Notes, Run Directory, Training, Unit Check, V8 Report, Verdict

### Community 88 - "Key Findings (so far)"
Cohesion: 0.25
Nodes (7): Attack Loss (w_attack=1.0), Combined (w_attack=1.0, w_mod_spec=1.0), Final Recommendation, Key Findings (so far), ModSpec Loss (w_mod_spec=1.0), Summary Table, V6 Ablation Final Report

### Community 89 - "V7 Target Audibility Report — CORRECTED (Full Dataset)"
Cohesion: 0.25
Nodes (7): Audio clips, Decision, Interpretation, Onset alignment check, Quantitative Results (230 onsets, 100 files), Summary, V7 Target Audibility Report — CORRECTED (Full Dataset)

### Community 90 - "V8c Brief for Opus — "no touch event in preds; staying-in-touch plays at touch time""
Cohesion: 0.25
Nodes (7): Demo clips (`listening_demo/01_canopy_*.wav`, 3 events, 3 s gaps), Measured target behavior (event-locked, 230 onsets, 0.98 crossings, v8 data), Model architecture facts (`engine_ddsp/sensor_ddsp.py`, branch orch/v8b-eval), Output format, Questions for Opus, User's domain description (ground truth), V8c Brief for Opus — "no touch event in preds; staying-in-touch plays at touch time"

### Community 91 - "engine-ddsp"
Cohesion: 0.25
Nodes (7): engine-ddsp, How it works, If your real sound has structure this doesn't capture, Install, License note, Usage, Verify the firing-order formula

### Community 94 - "onset_weighting"
Cohesion: 0.29
Nodes (7): onset_weighting, enabled, factor, peak_ms, pre_ms, touch_rate_hz, window_ms

### Community 95 - "onset_weighting"
Cohesion: 0.29
Nodes (7): onset_weighting, enabled, factor, peak_ms, pre_ms, touch_rate_hz, window_ms

### Community 96 - "loss_weights"
Cohesion: 0.29
Nodes (7): loss_weights, onset_rms_factor, w_attack, w_lin, w_mod_spec, w_multiscale, w_rms

### Community 97 - "onset_weighting"
Cohesion: 0.29
Nodes (7): onset_weighting, enabled, factor, peak_ms, pre_ms, touch_rate_hz, window_ms

### Community 98 - "loss_weights"
Cohesion: 0.29
Nodes (7): loss_weights, onset_rms_factor, w_attack, w_lin, w_mod_spec, w_multiscale, w_rms

### Community 99 - "onset_weighting"
Cohesion: 0.29
Nodes (7): onset_weighting, enabled, factor, peak_ms, pre_ms, touch_rate_hz, window_ms

### Community 100 - "loss_weights"
Cohesion: 0.29
Nodes (7): loss_weights, onset_rms_factor, w_attack, w_lin, w_mod_spec, w_multiscale, w_rms

### Community 101 - "onset_weighting"
Cohesion: 0.29
Nodes (7): onset_weighting, enabled, factor, peak_ms, pre_ms, touch_rate_hz, window_ms

### Community 102 - "Bake-off comparison: Track A (DDSP) vs Track B (RAVE) — sensor-driven synthesis on Sentire"
Cohesion: 0.29
Nodes (6): Bake-off comparison: Track A (DDSP) vs Track B (RAVE) — sensor-driven synthesis on Sentire, Conclusion, Shared protocol, Tier 1 — target fidelity (held-out means), Tier 2 — sensor dependence (the bake-off question), Tier 3 — practical

### Community 103 - "V8 Conceptual Issue Brief — for Claude Opus 5.5 review"
Cohesion: 0.29
Nodes (6): Constraints, Leading hypothesis: touch_time threshold mismatch (0.3 vs 0.98), Measured facts, Proposed fix, Questions for Opus, V8 Conceptual Issue Brief — for Claude Opus 5.5 review

### Community 104 - "V8c Results Brief — for Opus verification (project rule: results gate)"
Cohesion: 0.29
Nodes (6): Artifacts, Demo clips (listening_demo/, 3 events with 3 s gaps per sound), Eval metrics (held-out curves 017–020, 20 files, from raw metrics.json), Questions for Opus (verify against raw artifacts yourself), Runs completed (all fine-tuned from stageB_v8b, 3000 steps, batch 8, seed 0, lr 3e-4, fast_head @10x), V8c Results Brief — for Opus verification (project rule: results gate)

### Community 105 - "make_onset_demo.py"
Cohesion: 0.38
Nodes (3): ctor_kwargs(), main(), onset_frames_for()

### Community 106 - "Phase 0: Prototype Bake-off (DDSP vs RAVE)"
Cohesion: 0.29
Nodes (7): Caveats, Comparison (about 1 h), Decision rule, Phase 0: Prototype Bake-off (DDSP vs RAVE), Shared test set (build once, use for both tracks), Track A: DDSP (about 4 h), Track B: RAVE (about 5 h)

### Community 108 - "loss_weights"
Cohesion: 0.33
Nodes (6): loss_weights, w_attack, w_mod_spec, w_multiscale, w_rms, w_shape

### Community 109 - "V7 Evaluation Report"
Cohesion: 0.33
Nodes (5): Aggregate metrics (mean over 20 files, curves 017–020), Onset-window RMS ratio (500 ms post / 500 ms pre, onsets from `bakeoff_notes_v7.json`), Reproduction, V7 Evaluation Report, Verdict

### Community 110 - "RAVE arm decision rule (pre-written before mapper training)"
Cohesion: 0.33
Nodes (5): Decision rule, Gate results (pretrained .ts recon of held-out val curves 017-020, 20 files, Stage B metrics), RAVE arm decision rule (pre-written before mapper training), Shared ablation protocol (from Track A curve-018 diagnostic), Verdict

### Community 111 - "Track B (RAVE) — Arm P results and bake-off position"
Cohesion: 0.33
Nodes (5): Arm P: sensor->latent mapper on frozen water_pondbrain (engine_rave/armP.py, 80k params), Bake-off conclusion (vs Track A DDSP), Gate (task 4, engine_rave/gate_pretrained.py, runs/rave_gate/gate_results.json), Track B (RAVE) — Arm P results and bake-off position, Verdict vs pre-written decision rule

### Community 112 - "SuperCollider Debugging Notes"
Cohesion: 0.33
Nodes (5): Key Lesson: Command-Line sclang Execution, Key Lesson: Detecting Routine Completion, Key Lesson: Loading Scripts Programmatically, Routine States, SuperCollider Debugging Notes

### Community 115 - "evaluate_model"
Cohesion: 0.33
Nodes (3): compute_env_db(), evaluate_model(), onsets_from_touch()

### Community 116 - "Data Characteristics"
Cohesion: 0.40
Nodes (5): Data Characteristics, Dataset Requirements, Minimum Dataset Size, Must-Have Coverage, Preferred Characteristics

### Community 117 - "Implementation Roadmap"
Cohesion: 0.40
Nodes (5): Implementation Roadmap, Phase 1: Flexible Input Architecture (1-2 days), Phase 2: Pluggable Synthesis Backends (2-3 days), Phase 3: Hybrid Learning + Hand-Designed Mapping (Ongoing), Phase 4: Real-Time OSC Integration (1 week)

### Community 118 - "Multi-Sound Replay (Dataset Multiplication)"
Cohesion: 0.40
Nodes (5): Multi-Sound Replay (Dataset Multiplication), Open questions, Required design changes, What it does not give, What it gives

### Community 119 - "AGENTS.md — interactive_ddsp (project-local rules)"
Cohesion: 0.50
Nodes (3): AGENTS.md — interactive_ddsp (project-local rules), Mandatory Opus review gate (project-specific rule, added 2026-11-22), Model rules (see also LogSeq Rules___Model_Selection)

### Community 120 - "config_sensor_v9_armE_shape.yaml"
Cohesion: 0.50
Nodes (3): output, root, run_name

### Community 121 - "config_sensor_v9_stageB.yaml"
Cohesion: 0.50
Nodes (3): output, root, run_name

### Community 122 - "config_sensor_v9_stageB_fix.yaml"
Cohesion: 0.50
Nodes (3): output, root, run_name

### Community 123 - "config_sensor_v9_stageB_fixed.yaml"
Cohesion: 0.50
Nodes (3): output, root, run_name

### Community 125 - "V9 best listening set"
Cohesion: 0.50
Nodes (3): Files, Known defects to listen for, V9 best listening set

### Community 126 - "Next Steps"
Cohesion: 0.50
Nodes (4): Immediate (Today), Next Steps, Next Week, This Week

### Community 127 - "Training Curriculum"
Cohesion: 0.50
Nodes (4): Training Curriculum, Week 1-2: 100-200 segments, Week 3-4: 200-500 segments, Week 5+: 500-1000 segments

### Community 131 - "Architecture Overview"
Cohesion: 0.67
Nodes (3): Architecture Overview, Current State (EngineDDSP), Target State (SensorSonify)

### Community 132 - "Related Work"
Cohesion: 0.67
Nodes (3): Existing Implementations, Related Work, What's Missing

### Community 133 - "Project Goals"
Cohesion: 0.67
Nodes (3): Key Requirements, Primary Goal, Project Goals

### Community 134 - "Success Criteria"
Cohesion: 0.67
Nodes (3): Musical Qualities, Success Criteria, Technical Metrics

### Community 135 - "Notes"
Cohesion: 0.67
Nodes (3): Notes, Risks and Mitigations, Why This Approach?

## Knowledge Gaps
- **20 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `SensorDDSP` connect `SensorDDSP` to `confirm_attack_ab.py`, `smoke_test_sensor_ddsp.py`, `os`, `sensor_ddsp.py`, `sys`, `make_onset_demo.py`, `test_v9_quad5_port.py`, `eval_stageB_v5.py`, `main`, `eval_stageB.py`, `.step`, `.f0_regression_loss`?**
  _High betweenness centrality (0.040) - this node is a cross-community bridge._
- **Are the 2 inferred relationships involving `SensorDDSP` (e.g. with `Reverb` and `StreamingSensorDDSP`) actually correct?**
  _`SensorDDSP` has 2 INFERRED edges - model-reasoned connections that need verification._
- **Should `paired_take.py` be split into smaller, more focused modules?**
  _Cohesion score 0.08181126331811263 - nodes in this community are weakly interconnected._
- **Why does `EngineDDSP` connect `sensor_ddsp.py` to `pathlib`, `os`, `Sensor Sonification Plan`?**
  _High betweenness centrality (0.027) - this node is a cross-community bridge._
- **Are the 10 inferred relationships involving `GenericControlDDSP` (e.g. with `v1.0-collab (2026-12-03)` and `Reverb`) actually correct?**
  _`GenericControlDDSP` has 10 INFERRED edges - model-reasoned connections that need verification._
- **Should `SensorDDSP` be split into smaller, more focused modules?**
  _Cohesion score 0.05874125874125874 - nodes in this community are weakly interconnected._
- **Why does `GenericControlDDSP` connect `GenericControlDDSP` to `TestSingleTrainingStep`, `os`, `sensor_ddsp.py`, `sys`, `Collab Pipeline Release — Generic Multi-Control DDSP`, `TestImportSmokeTests`, `train_paired_ddsp.py`, `TestConfigLoading`, `.test_evaluate_model_basic`, `TestConfigValidation`, `TestEdgeCases`, `TestSyntheticDataPipeline`?**
  _High betweenness centrality (0.027) - this node is a cross-community bridge._