# Graph Report - graph-regen  (2026-12-16)

## Corpus Check
- cluster-only mode — file stats not available

## Summary
- 5080 nodes · 9103 edges · 235 communities (209 shown, 26 thin omitted)
- Extraction: 97% EXTRACTED · 3% INFERRED · 0% AMBIGUOUS · INFERRED: 279 edges (avg confidence: 0.89)
- Token cost: 87,862 input · 3,361 output

## Graph Freshness
- Built from commit: `c6848576`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- Audio Metrics and Preprocessing
- Note Label Generation
- Swarm Acceptance Verification
- Sensor DDSP Model
- Dataset Validation Preflight
- Attack Lag Tests
- Paired Take Alignment
- Basic Pitch Note Extraction
- Sentire Patch Description
- Voice Formula Tests
- ForestPad JACK Observer Tests
- Aligned Chunk Dataset
- Basic Pitch Model
- Stage B Evaluation
- Stage B Evaluation Copy
- Legacy Data Preprocessing
- Config Sensor v8b (Legacy)
- Config Sensor v8b Control (Legacy)
- Config Sensor v8c-a (Legacy)
- Config Sensor v8c-b (Legacy)
- Config Sensor v8b
- Config Sensor v8b Control
- Config Sensor v8c-a
- Config Sensor v8c-b
- ForestPad Dropout Test
- Config Sensor v6 Onsetw (Legacy)
- Config Sensor v6 Onsetw
- Paired Take Dataset
- Hydra Model Config
- Aligned Sensor Data Prep
- Config Sensor v9 (Legacy)
- Config Sensor v9
- SuperCollider Headless Debugging
- Render Fixes Scripts
- Multivoice DDSP Frontend State
- RAVE Gate Evaluation
- nn.ar SuperCollider Plugin
- Collab Pipeline Release
- Generic Control DDSP Tests
- Generic DDSP Realtime Synth
- Synthetic Comparison Helpers
- Moss v7 Recording Config
- Characterization Capture Tests
- Shape Loss Tests
- Offline Analysis Tests
- Inference Rendering
- Multivoice Model Tests
- TorchScript Streaming Export Tests
- Mono Decoder
- Config Sensor v6 (Legacy)
- Config Sensor v6
- Harmonic Swarm Train Config
- ForestPad Crash Experiment
- Harmonic Swarm Config
- Moss and Mist Config
- Whispering Canopy Config
- Harness Runner Recovery
- Raw Audio Dataset
- Config Sensor (Legacy)
- Paired v1 Config
- Config Sensor
- PolyDDSP Multivoice Model
- Shape Loss Unit Tests
- Base Config (Legacy)
- Base Config
- Shape Loss Unit Tests Copy
- ForestPad Config
- PolyDDSP Streaming Export
- Basic Pitch Preprocessing
- Touch Onset Lag Analysis
- Multivoice Training Script
- Task 2 Integration Tests
- Multiscale Spectral Loss
- Stage B Evaluation Metrics
- Sentire Envelope Mapping
- V6 Ablation Brief
- V7 Dataset Validation Tests
- Loudness Extraction
- JACK Observer
- PolyDDSP Model
- Sensor DDSP Smoke Tests
- PolyDDSP Training
- Onset Rebuild Report
- Basic Pitch Windowed Tests
- Dynamics Analysis Visualization
- Audio Onset Audit
- Synthetic Trajectory Tests
- Run Monitor
- Filtered Noise Synth
- Real-time Sensor Server
- Evaluation Metrics Pipeline
- Soak Dropout Test
- ForestPad Crash Cycle Tests
- V7 Take Loader
- Phase Accumulator
- Sensor Data v6 Tests
- V9 Quad5 Port Tests
- Real-time Sensor Server Copy
- JACK Observer Native
- Signal Alignment
- Synthetic Event Validation
- Fixed-Chunk Training Utilities
- Legacy Onset Alignment Audit
- Aligned Chunk Dataset V5
- Model Hyperparameter Config
- Onset Alignment Audit
- Model Hyperparameter Config
- Soak Crash Test Cycles
- Sensor Data V6 Tests
- CLAP Audio Metrics
- Maestro Dataset Config
- Model Hyperparameter Config
- Model Hyperparameter Config
- Model Hyperparameter Config
- Model Hyperparameter Config
- Model Hyperparameter Config
- Model Hyperparameter Config
- Model Hyperparameter Config
- Model Hyperparameter Config
- Moss Ablation Tests
- Sensor Sonification Plan
- Config and Checkpoint Tests
- GuitarSet Dataset Config
- Model Evaluation Utilities
- V6 Onset Lag Analysis
- GitHub Issues Update Summary
- GitHub Projects Gantt Guide
- Soak Test Runner
- Additive Synth Parity
- Basic Pitch Sine Resynthesis
- Legacy Sensor DDSP Model
- Fixed Chunk Dataset
- Training Schedule Config
- Training Schedule Config
- Training Schedule Config
- Training Schedule Config
- Training Schedule Config
- Training Schedule Config
- Project Timeline Phases
- Cycle Result Logging Tests
- Multipitch MSE Metric
- Learnable Reverb Module
- Training Schedule Config
- Training Schedule Config
- Training Schedule Config
- Training Schedule Config
- Checkpoint and Training State
- Process Termination Safety
- Soak Test Unit Tests
- Capture Verification Checks
- Segment Dropout Testing
- Checkpoint Resynthesis Rendering
- FAD Audio Metric
- Test Audio Fixtures
- Import Smoke Tests
- Regression Test Verification
- V8 Onset Weighting Config
- Dataset Data Config
- Dataset Data Config
- Dataset Data Config
- Dataset Data Config
- Dataset Data Config
- V8 Onset Weighting Config
- Dataset Data Config
- Dataset Data Config
- Dataset Data Config
- Dataset Data Config
- Dataset Data Config
- Engine DDSP README
- V8c Unit Tests
- MFCC L1 Metric
- Rising Edge Detection
- Train Step Tests
- V9 Loss Weights Config
- V9 Loss Weights Config
- V8 Run Report
- Paired Config Validation
- Model Edge Case Tests
- Loudness L1 Metric
- Voice ID Decoder
- Onset Demo Rendering
- Onset Weighting Config
- Onset Weighting Config
- Loss Weights Config
- Onset Weighting Config
- Loss Weights Config
- Onset Weighting Config
- Loss Weights Config
- Onset Weighting Config
- Onset Weighting Config
- Onset Weighting Config
- Loss Weights Config
- Onset Weighting Config
- Loss Weights Config
- Onset Weighting Config
- Loss Weights Config
- Onset Weighting Config
- DDSP vs RAVE Bake-off
- V9 Quad5 Port Tests
- Z Timbre Encoder
- Project Agent Rules
- OSC Message Parsing
- Model Evaluation Metrics
- Loss Weight Config
- Loss Weight Settings
- Phase 0 Bake-off Issues
- OSC Message Loop
- Run Tracking
- Soak Test Results
- Supervisor Process Tests
- Evaluate Model Tests
- Dataset Requirements
- Implementation Roadmap
- Multi-Sound Replay Design
- Lag Filter Tests
- Legacy Config ArmE Shape
- Legacy Config StageB
- Legacy Config StageB Fix
- Legacy Config StageB Fixed
- Config ArmE Shape
- Config StageB
- Config StageB Fix
- Config StageB Fixed
- Near-Term Next Steps
- Training Curriculum
- Architecture Overview
- Related Work Survey
- Project Goals
- JIT Trace Noise Blocker
- PolyDDSP

## God Nodes (most connected - your core abstractions)
1. `SensorDDSP` - 54 edges
2. `PolyDDSP` - 47 edges
3. `GenericControlDDSP` - 43 edges
4. `PairedTakeDataset` - 39 edges
5. `multiscale_fft()` - 29 edges
6. `SentireMultiVoiceDDSP` - 28 edges
7. `safe_log()` - 28 edges
8. `FakeJack` - 27 edges
9. `make_model()` - 25 edges
10. `make_model()` - 25 edges

## Surprising Connections (you probably didn't know these)
- `v1.0-collab (2026-12-03)` --references--> `GenericControlDDSP`  [INFERRED]
  docs/COLLAB_PIPELINE_RELEASE.md → engine_ddsp/generic_ddsp.py
- `v1.0-collab (2026-12-03)` --references--> `PairedTakeDataset`  [INFERRED]
  docs/COLLAB_PIPELINE_RELEASE.md → engine_ddsp/paired_data.py
- `test_null_connection_list_ambiguity_is_documented()` --uses--> `JackObserver`  [INFERRED]
  tests/test_forestpad_observer.py → scripts/forestpad_stability/jack_observer.py
- `TestSoakCrashTest` --uses--> `SoakCrashTest`  [INFERRED]
  tests/test_soak.py → scripts/soak_crash.py
- `TestCheckpointSaveLoad` --uses--> `GenericControlDDSP`  [INFERRED]
  tests/test_train_paired_ddsp.py → engine_ddsp/generic_ddsp.py

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Headless recording pipeline (driver → Sentire → recording script)** — sc_headless_recording_run_both_scd, sc_headless_recording_main_headless_scd, sc_headless_recording_record_dataset_scd, sc_headless_recording_g_controller [EXTRACTED 0.90]
- **Paired-take collab pipeline documentation** — docs_paired_take_v1, docs_collab_pipeline_release [INFERRED 0.85]

## Communities (235 total, 26 thin omitted)

### Community 0 - "Audio Metrics and Preprocessing"
Cohesion: 0.03
Nodes (36): main(), main(), build_synthetic_reverb(), compute_metrics_with_same_len(), compute_multiscale_loss(), compute_rms_envelope(), compute_spectral_centroid_envelope(), compute_touch_from_sensor() (+28 more)

### Community 1 - "Note Label Generation"
Cohesion: 0.04
Nodes (43): f0_median(), main(), snap(), main(), estimate_f0(), find_attack(), lp_logenergy(), main() (+35 more)

### Community 2 - "Swarm Acceptance Verification"
Cohesion: 0.03
Nodes (21): check_harmonic_structure(), check_peak_match_ratio(), check_take_independent(), find_peaks(), main(), spectrum(), validate_continuous_pitch(), validate_root_spectrum_consistency() (+13 more)

### Community 3 - "Sensor DDSP Model"
Cohesion: 0.04
Nodes (23): _onset_from_touch(), SensorDDSP, _onset_touch(), test_default_buffer_unchanged(), test_kwarg_sets_buffer(), test_old_five_key_call_unchanged(), test_onset_weighting_pass_through(), test_set_attack_lag_after_load_state_dict() (+15 more)

### Community 4 - "Dataset Validation Preflight"
Cohesion: 0.06
Nodes (37): check_pair(), compare(), historical_factory(), main(), strict_load(), validate(), verified(), assert_no_heldout() (+29 more)

### Community 5 - "Attack Lag Tests"
Cohesion: 0.06
Nodes (39): _onset_touch(), test_default_buffer_unchanged(), test_kwarg_sets_buffer(), test_old_five_key_call_unchanged(), test_onset_weighting_pass_through(), test_set_attack_lag_after_load_state_dict(), test_set_attack_lag_device_dtype(), test_wrong_length_raises() (+31 more)

### Community 6 - "Paired Take Alignment"
Cohesion: 0.09
Nodes (26): align_paired_take(), _append_channel_event(), ChannelSpec, ClockFit, _inspect_audio_wav(), _is_finite_number(), load_paired_take_manifest(), _load_per_channel_events() (+18 more)

### Community 7 - "Basic Pitch Note Extraction"
Cohesion: 0.08
Nodes (33): constrain_frequency(), drop_overlapping_pitch_bends(), get_infered_onsets(), get_pitch_bends(), _hz_to_midi(), midi_pitch_to_contour_bin(), NoteEvent, output_to_notes_polyphonic() (+25 more)

### Community 8 - "Sentire Patch Description"
Cohesion: 0.06
Nodes (8): kr_steps(), lin(), linexp(), SoundSpec, ForestPad, HarmonicSwarm, MossAndMist, WhisperingCanopy

### Community 9 - "Voice Formula Tests"
Cohesion: 0.06
Nodes (13): first_sound(), formula_hz(), kr_onset(), make_model(), peaks(), playing(), pure_envelope_model(), tap_table() (+5 more)

### Community 10 - "ForestPad JACK Observer Tests"
Cohesion: 0.06
Nodes (19): fake_latch(), FakeJack, Function, observer(), test_callbacks_survive_gc_and_latch(), test_close_exception_retains_client_and_callbacks(), test_close_failure_and_double_close(), test_compiled_adapter_with_fake_jack() (+11 more)

### Community 11 - "Aligned Chunk Dataset"
Cohesion: 0.05
Nodes (16): AlignedChunkDataset, _notes(), main(), test_dataset_alignment(), test_forward_pass(), test_git_untouched(), test_gradients(), test_optimiser_step() (+8 more)

### Community 12 - "Basic Pitch Model"
Cohesion: 0.07
Nodes (16): basic_pitch_to_voices(), BasicPitchModel, _Conv2dSame, _HarmonicStacking, PitchEncoder, main(), test_cached_basic_pitch_allows_polyphonic(), test_cached_basic_pitch_returns_pitch_and_velocity() (+8 more)

### Community 13 - "Stage B Evaluation"
Cohesion: 0.06
Nodes (27): count_valid_onsets(), main(), select_balanced_batch(), _apply_lfo_buffers(), build_synthetic_reverb(), compute_active_frame_metrics(), compute_attack_metrics(), compute_dynamics_metrics() (+19 more)

### Community 14 - "Stage B Evaluation Copy"
Cohesion: 0.06
Nodes (27): count_valid_onsets(), main(), select_balanced_batch(), _apply_lfo_buffers(), build_synthetic_reverb(), compute_active_frame_metrics(), compute_attack_metrics(), compute_dynamics_metrics() (+19 more)

### Community 15 - "Legacy Data Preprocessing"
Cohesion: 0.06
Nodes (17): block_average(), get_files(), load_multichannel(), preprocess_file(), run_preprocessing(), curve_from_4ch(), curve_from_csv(), main() (+9 more)

### Community 16 - "Config Sensor v8b (Legacy)"
Cohesion: 0.04
Nodes (48): data, chunk_s, notes_json, root, train_curves, train_sounds, val_curves, val_sounds (+40 more)

### Community 17 - "Config Sensor v8b Control (Legacy)"
Cohesion: 0.04
Nodes (48): data, chunk_s, notes_json, root, train_curves, train_sounds, val_curves, val_sounds (+40 more)

### Community 18 - "Config Sensor v8c-a (Legacy)"
Cohesion: 0.04
Nodes (48): data, chunk_s, notes_json, root, train_curves, train_sounds, val_curves, val_sounds (+40 more)

### Community 19 - "Config Sensor v8c-b (Legacy)"
Cohesion: 0.04
Nodes (48): data, chunk_s, notes_json, root, train_curves, train_sounds, val_curves, val_sounds (+40 more)

### Community 20 - "Config Sensor v8b"
Cohesion: 0.04
Nodes (48): data, chunk_s, notes_json, root, train_curves, train_sounds, val_curves, val_sounds (+40 more)

### Community 21 - "Config Sensor v8b Control"
Cohesion: 0.04
Nodes (48): data, chunk_s, notes_json, root, train_curves, train_sounds, val_curves, val_sounds (+40 more)

### Community 22 - "Config Sensor v8c-a"
Cohesion: 0.04
Nodes (48): data, chunk_s, notes_json, root, train_curves, train_sounds, val_curves, val_sounds (+40 more)

### Community 23 - "Config Sensor v8c-b"
Cohesion: 0.04
Nodes (48): data, chunk_s, notes_json, root, train_curves, train_sounds, val_curves, val_sounds (+40 more)

### Community 24 - "ForestPad Dropout Test"
Cohesion: 0.07
Nodes (6): dropout_test(), ForestPadDropoutTest, main(), _MetricsRecord, TestForestPadDropout, _TestResult

### Community 25 - "Config Sensor v6 Onsetw (Legacy)"
Cohesion: 0.04
Nodes (47): data, chunk_s, notes_json, root, train_curves, train_sounds, val_curves, val_sounds (+39 more)

### Community 26 - "Config Sensor v6 Onsetw"
Cohesion: 0.04
Nodes (47): data, chunk_s, notes_json, root, train_curves, train_sounds, val_curves, val_sounds (+39 more)

### Community 27 - "Paired Take Dataset"
Cohesion: 0.07
Nodes (3): v1.0-collab (2026-12-03), PairedTakeDataset, TestPairedTakeDataset

### Community 28 - "Hydra Model Config"
Cohesion: 0.04
Nodes (47): ckpt, defaults, experiment, hydra, run, model, clip_seconds, frame_hop (+39 more)

### Community 29 - "Aligned Sensor Data Prep"
Cohesion: 0.07
Nodes (16): align_sensor_to_audio(), compute_touch_time(), main(), read_proximity_curve(), align_sensor_to_audio(), compute_touch_time(), main(), read_proximity_curve() (+8 more)

### Community 30 - "Config Sensor v9 (Legacy)"
Cohesion: 0.04
Nodes (46): data, align_audio, chunk_s, notes_json, root, train_curves, train_sounds, val_curves (+38 more)

### Community 31 - "Config Sensor v9"
Cohesion: 0.04
Nodes (46): data, align_audio, chunk_s, notes_json, root, train_curves, train_sounds, val_curves (+38 more)

### Community 32 - "SuperCollider Headless Debugging"
Cohesion: 0.05
Nodes (43): Explicit completion flag (~recordingDone), Key Lesson: Command-Line sclang Execution, Key Lesson: Detecting Routine Completion, Key Lesson: Loading Scripts Programmatically, Loading scripts without outer parentheses, Routine States, Command-line sclang execution, SuperCollider Debugging Notes (+35 more)

### Community 33 - "Render Fixes Scripts"
Cohesion: 0.08
Nodes (18): apply_touch_dynamics(), analyze(), _check_path(), _frames(), high_frequency(), main(), metric_summary(), modulation() (+10 more)

### Community 34 - "Multivoice DDSP Frontend State"
Cohesion: 0.08
Nodes (10): FrameFeatures, FrontendState, initial_state(), kr_perc(), SentireMultiVoiceDDSP, StreamState, timer_from_edges(), touch_envelope_kr() (+2 more)

### Community 35 - "RAVE Gate Evaluation"
Cohesion: 0.07
Nodes (19): band_shape_corr(), load_files(), main(), __init__(), rms_env(), band_shape_corr(), main(), build_synthetic_reverb() (+11 more)

### Community 36 - "nn.ar SuperCollider Plugin"
Cohesion: 0.06
Nodes (20): ModelState, frames_queued, h, loudness, module, out_fifo, out_fill, out_read (+12 more)

### Community 37 - "Collab Pipeline Release"
Cohesion: 0.05
Nodes (37): 1. Prepare Your Data, 2. Write Manifest, 3. Validate & Align, 4. Train Model, 5. Monitor Training, Architecture, Changelog, Citation (+29 more)

### Community 38 - "Generic Control DDSP Tests"
Cohesion: 0.08
Nodes (3): GenericControlDDSP, TestGenericControlDDSP, TestSingleTrainingStep

### Community 39 - "Generic DDSP Realtime Synth"
Cohesion: 0.11
Nodes (9): amp_to_impulse_response(), fft_convolve(), gru(), harmonic_synth(), mlp(), remove_above_nyquist(), Reverb, scale_function() (+1 more)

### Community 40 - "Synthetic Comparison Helpers"
Cohesion: 0.12
Nodes (25): aligned_view(), _binary(), _bounds(), common_crop(), extended_windows(), _index(), marker_lag(), _pair() (+17 more)

### Community 41 - "Moss v7 Recording Config"
Cohesion: 0.06
Nodes (35): moss_safeguard, acceptance_blocked, commit, diagnostic_threshold_db, fail_closed, notes, recording_permitted, status (+27 more)

### Community 42 - "Characterization Capture Tests"
Cohesion: 0.13
Nodes (31): analyze(), cli(), digest(), inputs(), summary(), test_audio_reads_are_bounded(), bounded(), test_bool_report_number_rejected() (+23 more)

### Community 43 - "Shape Loss Tests"
Cohesion: 0.07
Nodes (13): add_shape_loss(), compute_shape_loss(), _frame_energy(), _read_w_shape(), _target_active_mask(), ComparisonFixtures, marker_delay(), synthetic_runs() (+5 more)

### Community 44 - "Offline Analysis Tests"
Cohesion: 0.09
Nodes (17): test_am_depth_and_resolution(), test_bounds(), test_cli_no_clobber_and_repo_refusal(), test_fractional_boundaries_constant_envelope_and_output_symlinks(), test_header_guard_and_nonfinite(), test_hf_conventions_and_silence(), test_reject_heldout_and_symlinks(), test_replicates() (+9 more)

### Community 45 - "Inference Rendering"
Cohesion: 0.10
Nodes (15): main(), _normalise_argv(), _cond(), test_decode_block_matches_mono_decoder(), test_load_run_errors_without_config(), test_main_end_to_end(), test_normalise_argv_accepts_both_spellings(), test_render_length_matches_non_frame_aligned_input() (+7 more)

### Community 46 - "Multivoice Model Tests"
Cohesion: 0.11
Nodes (10): controls(), env_of(), make_model(), playing(), pulses(), TestModel, TestPatchDelays, TestStreaming (+2 more)

### Community 47 - "TorchScript Streaming Export Tests"
Cohesion: 0.13
Nodes (23): build_model(), conditioning(), initial_state(), _load_generator(), render_reference(), stream(), test_480_sample_host_block_is_rejected_for_hop_64(), test_block_samples_spelling_matches_block_frames() (+15 more)

### Community 48 - "Mono Decoder"
Cohesion: 0.09
Nodes (11): _glorot_dense(), _MLP, _modified_sigmoid(), MonoDecoder, _stack_voice_features(), test_mono_decoder_joint_head_couples_amp_and_noise(), test_mono_decoder_post_mlp_takes_residual_skip(), test_mono_decoder_returns_raw_logits() (+3 more)

### Community 49 - "Config Sensor v6 (Legacy)"
Cohesion: 0.06
Nodes (32): data, chunk_s, root, train_curves, train_sounds, val_curves, val_sounds, model (+24 more)

### Community 50 - "Config Sensor v6"
Cohesion: 0.06
Nodes (32): data, chunk_s, root, train_curves, train_sounds, val_curves, val_sounds, model (+24 more)

### Community 51 - "Harmonic Swarm Train Config"
Cohesion: 0.06
Nodes (32): ckpt_every, data_root, delays, continuous, touch, grad_clip, loss, spectral (+24 more)

### Community 52 - "ForestPad Crash Experiment"
Cohesion: 0.08
Nodes (12): capture(), main(), socket_filter(), CrashTestResult, find_sc_binaries(), main(), run_crash_test(), run_cycle() (+4 more)

### Community 53 - "Harmonic Swarm Config"
Cohesion: 0.06
Nodes (32): ckpt_every, data_root, delays, continuous, touch, grad_clip, loss, spectral (+24 more)

### Community 54 - "Moss and Mist Config"
Cohesion: 0.06
Nodes (31): ckpt_every, data_root, delays, continuous, touch, grad_clip, loss, spectral (+23 more)

### Community 55 - "Whispering Canopy Config"
Cohesion: 0.06
Nodes (31): ckpt_every, data_root, delays, continuous, touch, grad_clip, loss, spectral (+23 more)

### Community 56 - "Harness Runner Recovery"
Cohesion: 0.12
Nodes (16): allocate_port(), build_env(), _capture_scsynth_identity(), compile_probe(), _exact_udp(), execute(), _execute(), _fd_exited() (+8 more)

### Community 57 - "Raw Audio Dataset"
Cohesion: 0.11
Nodes (10): Dataset, _file_duration(), _load_bp_cache_cached(), _load_cached(), _load_resample(), _random_window_with_start(), RawAudioDataset, test_getitem_shape() (+2 more)

### Community 58 - "Config Sensor (Legacy)"
Cohesion: 0.07
Nodes (29): data, chunk_s, root, train_curves, train_sounds, val_curves, val_sounds, model (+21 more)

### Community 59 - "Paired v1 Config"
Cohesion: 0.07
Nodes (29): data, chunk_s, root, train_curves, train_sounds, val_curves, val_sounds, loss (+21 more)

### Community 60 - "Config Sensor"
Cohesion: 0.07
Nodes (29): data, chunk_s, root, train_curves, train_sounds, val_curves, val_sounds, model (+21 more)

### Community 61 - "PolyDDSP Multivoice Model"
Cohesion: 0.10
Nodes (9): FlooredMultiScaleSpectral, forest_ratio_table(), phase_accumulate(), sc_curve(), stem_losses(), three_stem_loss(), touch_envelope(), TestLoss (+1 more)

### Community 63 - "Base Config (Legacy)"
Cohesion: 0.07
Nodes (27): data, data_location, extension, model, block_size, hidden_size, n_bands, n_harmonic (+19 more)

### Community 64 - "Base Config"
Cohesion: 0.07
Nodes (27): data, data_location, extension, model, block_size, hidden_size, n_bands, n_harmonic (+19 more)

### Community 66 - "ForestPad Config"
Cohesion: 0.07
Nodes (27): ckpt_every, data_root, grad_clip, loss, spectral, lr, model, frame_hop (+19 more)

### Community 67 - "PolyDDSP Streaming Export"
Cohesion: 0.12
Nodes (8): _angular_cumsum(), _DecoderParts, _exp_sigmoid(), _modified_sigmoid(), NNTildeStream, _stream_decode(), _stream_synthesise(), _upsample_with_windows()

### Community 68 - "Basic Pitch Preprocessing"
Cohesion: 0.15
Nodes (14): bp_cache_suffix(), cache_path_for(), load_resample(), main(), precompute_one_bp(), resolve_pitch_cache(), test_dataset_pads_when_file_shorter_than_window(), test_dataset_raises_clearly_when_bp_cache_missing() (+6 more)

### Community 69 - "Touch Onset Lag Analysis"
Cohesion: 0.11
Nodes (12): analyse(), centre_ms(), clean(), envelope_db(), hp_filter(), main(), measure_onset(), stats() (+4 more)

### Community 70 - "Multivoice Training Script"
Cohesion: 0.12
Nodes (15): rising_edges(), build_model(), _db(), evaluate(), _first_above(), load_config(), loudness_db(), main() (+7 more)

### Community 71 - "Task 2 Integration Tests"
Cohesion: 0.11
Nodes (3): create_synthetic_paired_take(), TestSyntheticDataPipeline, write_pcm16_wav()

### Community 72 - "Multiscale Spectral Loss"
Cohesion: 0.13
Nodes (6): MultiScaleSpectral, mss_l1(), test_loss_is_positive_when_only_log_term_differs(), test_loss_is_zero_for_identical_inputs(), test_identical_audio_zero(), test_per_example_shape()

### Community 73 - "Stage B Evaluation Metrics"
Cohesion: 0.12
Nodes (12): build_synthetic_reverb(), compute_hf_ratio(), compute_metrics_with_same_len(), compute_mod_depth(), compute_multiscale_loss(), compute_rms_envelope(), compute_spectral_centroid_envelope(), compute_sustained_touch_corr() (+4 more)

### Community 74 - "Sentire Envelope Mapping"
Cohesion: 0.09
Nodes (6): sentire_envelope(), SentireEnvelope, TestData, TestEnvelopeMapping, TestEvaluation, TestHistoryState

### Community 75 - "V6 Ablation Brief"
Cohesion: 0.08
Nodes (23): archive README, Historical project material, V6 ablation brief for Claude, Constraints, Context, Dataset Change (V4c → V6), Executive Summary, Files Available (If You Have Access) (+15 more)

### Community 76 - "V7 Dataset Validation Tests"
Cohesion: 0.20
Nodes (14): _make_13ch_signal(), _populate_full_dataset(), test_manifest_validation_rejects_adversarial_splits_before_open(), test_near_threshold_band_never_passes(), test_no_clobber_and_partial_write_failure(), test_nonfinite_format_rate_channel_length_and_alignment_failures(), test_source_mutation_during_read_fails_closed(), test_streaming_matches_independent_float64_calculation() (+6 more)

### Community 77 - "Loudness Extraction"
Cohesion: 0.13
Nodes (8): _a_weighting_db(), LoudnessExtractor, test_loudness_default_n_fft_is_512(), test_loudness_dynamic_range(), test_loudness_n_fft_changes_output(), test_loudness_static_scale_silence(), test_loudness_normalisation_applies_static_scale(), test_loudness_shape_and_finite()

### Community 78 - "JACK Observer"
Cohesion: 0.13
Nodes (3): JackObserver, _NativeShutdownLatch, _serialized()

### Community 79 - "PolyDDSP Model"
Cohesion: 0.15
Nodes (7): PolyDDSP, _cfg(), test_end_to_end_shape_and_finite(), test_gradient_flows_through_trainable_params(), test_polyddsp_accepts_pitch_velocity_kwargs_for_cached_bp(), test_solo_pitch_is_continuous(), test_solo_violin_config()

### Community 80 - "Sensor DDSP Smoke Tests"
Cohesion: 0.12
Nodes (9): main(), test_dataset_alignment(), test_forward_pass(), test_git_untouched(), test_gradients(), test_optimiser_step(), test_provenance_guard(), test_sound_id_effect() (+1 more)

### Community 81 - "PolyDDSP Training"
Cohesion: 0.15
Nodes (8): _evaluate_cheap(), _evaluate_full(), _infinite(), main(), _make_loader(), set_seed(), _unwrap(), WandbLogger

### Community 82 - "Onset Rebuild Report"
Cohesion: 0.09
Nodes (21): 1. `config_sensor_v6_onsetw.yaml`, 1. `rebuild_onsets_from_audio.py`, 2. `bakeoff_notes_v5_audio.json`, 2. `engine_ddsp/sensor_data_v5.py`, 3. `audit_audio_onsets.py`, 3. `train_sensor_ddsp_v5.py`, Alignment Verification, Audio-derived Onsets Statistics (+13 more)

### Community 83 - "Basic Pitch Windowed Tests"
Cohesion: 0.14
Nodes (10): load_basic_pitch(), _expected_frames(), test_forward_windowed_handles_audio_shorter_than_one_window(), test_forward_windowed_handles_mid_band_audio_lengths(), test_forward_windowed_handles_multi_window_audio(), test_forward_windowed_returns_2d_tensors_per_key(), test_forward_windowed_single_window_produces_correct_frame_count(), _sine_22k() (+2 more)

### Community 84 - "Dynamics Analysis Visualization"
Cohesion: 0.14
Nodes (7): compute_envelope(), load_sensor(), main(), bin_minmax(), main(), plot_curve(), sha256_file()

### Community 85 - "Audio Onset Audit"
Cohesion: 0.12
Nodes (7): compute_spectral_flux(), get_sensor_onsets(), load_audio_onsets(), main(), SoundStats, TestResult, TestResult

### Community 86 - "Synthetic Trajectory Tests"
Cohesion: 0.26
Nodes (13): validate_synthetic(), controls(), test_alias_is_not_a_distinct_sensor(), test_cannot_sum_two_short_holds(), test_exact_hold_spans_both_array_boundaries(), test_incompatible_shape(), test_mapped_proximity_required_even_on_short_touch_and_edges(), test_missing_sensor_no_fallback_to_proximity() (+5 more)

### Community 87 - "Run Monitor"
Cohesion: 0.22
Nodes (4): _leader_stat(), _Monitor, _process_identity(), _session_members()

### Community 88 - "Filtered Noise Synth"
Cohesion: 0.15
Nodes (8): _apply_hann_window_to_ir(), exp_sigmoid(), FilteredNoise, _next_pow2(), test_noise_energy_peak_aligned_with_band_impulse(), test_filtered_noise_window_zero_uses_ir_size(), test_noise_amplitude_bounded(), test_noise_shape_and_finite()

### Community 89 - "Real-time Sensor Server"
Cohesion: 0.15
Nodes (4): load_sensor_ddsp(), main(), PartitionedReverb, StreamingSensorDDSP

### Community 90 - "Evaluation Metrics Pipeline"
Cohesion: 0.13
Nodes (5): _all_metrics(), _generate(), main(), save_per_example_parquet(), test_save_per_example_parquet_roundtrip()

### Community 92 - "ForestPad Crash Cycle Tests"
Cohesion: 0.12
Nodes (4): build_cycle_sclang_script(), check_nn_ar_installed(), _sc_escape(), TestForestPadCrash

### Community 93 - "V7 Take Loader"
Cohesion: 0.19
Nodes (8): assert_no_heldout(), list_takes(), load_take(), make_sound(), train_takes(), config(), TestData, write_take()

### Community 94 - "Phase Accumulator"
Cohesion: 0.12
Nodes (8): angular_cumsum(), _upsample_linear(), test_additive_block_render_matches_whole_file(), test_additive_final_phase_matches_analytical(), test_angular_cumsum_is_split_invariant(), test_angular_cumsum_matches_plain_cumsum_mod_2pi(), test_constant_f0_phase_matches_analytical(), test_synthesised_sine_pure_tone_spectrum()

### Community 95 - "Sensor Data v6 Tests"
Cohesion: 0.24
Nodes (12): test_align_false_is_unshifted(), test_chunks_no_padding_and_epoch_len_consistent(), test_default_v6_no_shift_no_trim(), test_epoch_len_matches_deterministic_chunk_count(), test_old_provenance_no_offset_unchanged(), test_real_v6_smoke(), test_shift_direction_and_trim(), test_v6_missing_offset_loads_unshifted() (+4 more)

### Community 96 - "V9 Quad5 Port Tests"
Cohesion: 0.16
Nodes (6): make_model(), window_amp(), format_cell(), mean_sem(), test_format_cell_uses_three_decimals(), test_mean_sem_matches_numpy()

### Community 97 - "Real-time Sensor Server Copy"
Cohesion: 0.16
Nodes (4): load_sensor_ddsp(), main(), PartitionedReverb, StreamingSensorDDSP

### Community 98 - "JACK Observer Native"
Cohesion: 0.13
Nodes (4): dump(), link_info(), main(), opened()

### Community 99 - "Signal Alignment"
Cohesion: 0.20
Nodes (13): Alignment, estimate_lag(), _mono(), _unit(), scalar_score(), test_bad_input(), test_bad_options(), test_delay() (+5 more)

### Community 100 - "Synthetic Event Validation"
Cohesion: 0.25
Nodes (11): Event, InvalidBatch, validate_events(), malformed(), row(), test_generated_sequences_and_late_failure(), test_invalid_row_aborts_valid_prefix_and_suffix(), test_mapping_must_be_permutation() (+3 more)

### Community 101 - "Fixed-Chunk Training Utilities"
Cohesion: 0.11
Nodes (7): compute_env_db(), evaluate_model(), find_good_chunk(), FixedChunkDataset, main(), onsets_from_touch(), prepare_batch()

### Community 102 - "Legacy Onset Alignment Audit"
Cohesion: 0.17
Nodes (8): analyze_file(), compute_statistics(), detect_audio_onset(), get_touch_onsets(), main(), make_decision(), OnsetMatch, SoundStats

### Community 103 - "Aligned Chunk Dataset V5"
Cohesion: 0.14
Nodes (4): AlignedChunkDatasetV5, _notes(), _set_notes_path(), test_old_real_dataset_align_true_equals_false()

### Community 104 - "Model Hyperparameter Config"
Cohesion: 0.11
Nodes (18): model, attack_lag_s, block_size, f0_base_hz_override, hidden_size, lfo_depth_add_base, lfo_depth_mul_base, lfo_rate_base (+10 more)

### Community 105 - "Onset Alignment Audit"
Cohesion: 0.17
Nodes (8): analyze_file(), compute_statistics(), detect_audio_onset(), get_touch_onsets(), main(), make_decision(), OnsetMatch, SoundStats

### Community 106 - "Model Hyperparameter Config"
Cohesion: 0.11
Nodes (18): model, attack_lag_s, block_size, f0_base_hz_override, hidden_size, lfo_depth_add_base, lfo_depth_mul_base, lfo_rate_base (+10 more)

### Community 107 - "Soak Crash Test Cycles"
Cohesion: 0.16
Nodes (3): CycleResult, main(), SoakCrashTest

### Community 108 - "Sensor Data V6 Tests"
Cohesion: 0.26
Nodes (12): test_align_false_is_unshifted(), test_chunks_no_padding_and_epoch_len_consistent(), test_default_v6_no_shift_no_trim(), test_epoch_len_matches_deterministic_chunk_count(), test_old_provenance_no_offset_unchanged(), test_real_v6_smoke(), test_shift_direction_and_trim(), test_v6_missing_offset_loads_unshifted() (+4 more)

### Community 109 - "CLAP Audio Metrics"
Cohesion: 0.20
Nodes (8): clap_cos(), _clap_embed(), clap_fd(), _get_embedder(), _make_metric(), _noise_batch(), test_clap_cos_identical_audio_is_one(), test_identical_distribution_near_zero()

### Community 110 - "Maestro Dataset Config"
Cohesion: 0.12
Nodes (15): file_glob, root, experiment, dataset, metrics, model, name, clap_prompt (+7 more)

### Community 111 - "Model Hyperparameter Config"
Cohesion: 0.13
Nodes (15): model, attack_lag_s, block_size, f0_base_hz_override, hidden_size, lfo_depth_add_base, lfo_depth_mul_base, lfo_rate_base (+7 more)

### Community 112 - "Model Hyperparameter Config"
Cohesion: 0.13
Nodes (15): model, attack_lag_s, block_size, f0_base_hz_override, hidden_size, lfo_depth_add_base, lfo_depth_mul_base, lfo_rate_base (+7 more)

### Community 113 - "Model Hyperparameter Config"
Cohesion: 0.13
Nodes (15): model, attack_lag_s, block_size, f0_base_hz_override, hidden_size, lfo_depth_add_base, lfo_depth_mul_base, lfo_rate_base (+7 more)

### Community 114 - "Model Hyperparameter Config"
Cohesion: 0.13
Nodes (15): model, attack_lag_s, block_size, f0_base_hz_override, hidden_size, lfo_depth_add_base, lfo_depth_mul_base, lfo_rate_base (+7 more)

### Community 115 - "Model Hyperparameter Config"
Cohesion: 0.13
Nodes (15): model, attack_lag_s, block_size, f0_base_hz_override, hidden_size, lfo_depth_add_base, lfo_depth_mul_base, lfo_rate_base (+7 more)

### Community 116 - "Model Hyperparameter Config"
Cohesion: 0.13
Nodes (15): model, attack_lag_s, block_size, f0_base_hz_override, hidden_size, lfo_depth_add_base, lfo_depth_mul_base, lfo_rate_base (+7 more)

### Community 117 - "Model Hyperparameter Config"
Cohesion: 0.13
Nodes (15): model, attack_lag_s, block_size, f0_base_hz_override, hidden_size, lfo_depth_add_base, lfo_depth_mul_base, lfo_rate_base (+7 more)

### Community 118 - "Model Hyperparameter Config"
Cohesion: 0.13
Nodes (15): model, attack_lag_s, block_size, f0_base_hz_override, hidden_size, lfo_depth_add_base, lfo_depth_mul_base, lfo_rate_base (+7 more)

### Community 119 - "Moss Ablation Tests"
Cohesion: 0.28
Nodes (9): controls(), model(), test_baseline_actual_implementation(), test_controls_bounds(), test_each_factor_isolated(), test_factorial_touch_and_flutter_oracle_isolation(), test_guards(), test_script_save_reload() (+1 more)

### Community 120 - "Sensor Sonification Plan"
Cohesion: 0.13
Nodes (15): Data Augmentation Strategies, Dataset Recording Script, Executive Summary, Files and Directories, Logseq Links, Multi-sound replay and sound-ID conditioning, Musical Qualities, Notes (+7 more)

### Community 122 - "GuitarSet Dataset Config"
Cohesion: 0.13
Nodes (14): file_glob, root, experiment, dataset, metrics, model, name, clap_prompt (+6 more)

### Community 123 - "Model Evaluation Utilities"
Cohesion: 0.13
Nodes (5): evaluate_model(), find_good_chunk(), FixedChunkDataset, main(), prepare_batch()

### Community 124 - "V6 Onset Lag Analysis"
Cohesion: 0.22
Nodes (8): analyse(), centre_ms(), clean(), envelope_db(), hp_filter(), main(), measure_onset(), stats()

### Community 125 - "GitHub Issues Update Summary"
Cohesion: 0.14
Nodes (13): Files Updated (Local Codebase), GitHub Issues That Need Manual Update, GitHub Issues Update Summary, Instructions to Update GitHub Issues, Issue #1: Prototype bake-off: DDSP vs RAVE, Issue #4: Record replay dataset with sync check, Issue #5: Update preprocess.py: stats, trajectory split, held-out sounds, Option 1: Manual Update (Recommended) (+5 more)

### Community 126 - "GitHub Projects Gantt Guide"
Cohesion: 0.14
Nodes (13): Alternative: Use the Project Board + Timeline, Current Status, GitHub Projects - How to Set Up a Gantt Chart, How to Create a Project with Timeline/Gantt View, Links, Next Steps, Overview, Recommended Project Structure (+5 more)

### Community 127 - "Soak Test Runner"
Cohesion: 0.15
Nodes (3): main(), save_results(), SoakTestResult

### Community 128 - "Additive Synth Parity"
Cohesion: 0.18
Nodes (4): AdditiveSynth, ZEncoder, test_additive_normalises_and_masks_above_nyquist(), test_additive_silence_when_pitch_zero()

### Community 129 - "Basic Pitch Sine Resynthesis"
Cohesion: 0.25
Nodes (6): diagnostics(), main(), piano_roll_png(), _run_via_dataset(), synth_sines(), _upsample_linear()

### Community 131 - "Fixed Chunk Dataset"
Cohesion: 0.15
Nodes (4): find_good_chunk(), FixedChunkDataset, main(), prepare_batch()

### Community 132 - "Training Schedule Config"
Cohesion: 0.15
Nodes (13): train, batch, decay_over, eval_curves, eval_every, lr_start, lr_stop, overlap (+5 more)

### Community 133 - "Training Schedule Config"
Cohesion: 0.15
Nodes (13): train, batch, decay_over, eval_curves, eval_every, lr_start, lr_stop, overlap (+5 more)

### Community 134 - "Training Schedule Config"
Cohesion: 0.15
Nodes (13): train, batch, decay_over, eval_curves, eval_every, lr_start, lr_stop, overlap (+5 more)

### Community 135 - "Training Schedule Config"
Cohesion: 0.15
Nodes (13): train, batch, decay_over, eval_curves, eval_every, lr_start, lr_stop, overlap (+5 more)

### Community 136 - "Training Schedule Config"
Cohesion: 0.15
Nodes (13): train, batch, decay_over, eval_curves, eval_every, lr_start, lr_stop, overlap (+5 more)

### Community 137 - "Training Schedule Config"
Cohesion: 0.15
Nodes (13): train, batch, decay_over, eval_curves, eval_every, lr_start, lr_stop, overlap (+5 more)

### Community 138 - "Project Timeline Phases"
Cohesion: 0.15
Nodes (13): Critical Path, Dependencies, Executive Summary, Gantt Chart (Text-based), Notes, Phase M0: Decision and Setup, Phase M1: Data Pipeline, Phase M2: Model (+5 more)

### Community 139 - "Cycle Result Logging Tests"
Cohesion: 0.18
Nodes (3): CycleResult, log_result(), TestIntegration

### Community 140 - "Multipitch MSE Metric"
Cohesion: 0.26
Nodes (5): _bp(), _bp_post(), multipitch_mse(), test_identical_audio_zero_mse(), test_per_example_shape()

### Community 141 - "Learnable Reverb Module"
Cohesion: 0.19
Nodes (3): Reverb, test_reverb_first_sample_masked(), test_reverb_shape_and_finite()

### Community 142 - "Training Schedule Config"
Cohesion: 0.17
Nodes (12): train, batch, decay_over, eval_curves, eval_every, lr_start, lr_stop, overlap (+4 more)

### Community 143 - "Training Schedule Config"
Cohesion: 0.17
Nodes (12): train, batch, decay_over, eval_curves, eval_every, lr_start, lr_stop, overlap (+4 more)

### Community 144 - "Training Schedule Config"
Cohesion: 0.17
Nodes (12): train, batch, decay_over, eval_curves, eval_every, lr_start, lr_stop, overlap (+4 more)

### Community 145 - "Training Schedule Config"
Cohesion: 0.17
Nodes (12): train, batch, decay_over, eval_curves, eval_every, lr_start, lr_stop, overlap (+4 more)

### Community 147 - "Process Termination Safety"
Cohesion: 0.21
Nodes (6): _IdentityChanged, _pidfd_for_identity(), _same_process(), _signal_identity(), _terminate_owned_process(), _terminate_owned_scsynth()

### Community 149 - "Capture Verification Checks"
Cohesion: 0.25
Nodes (3): analyze_capture(), _approved_calibration(), inspect_runtime_log()

### Community 151 - "Checkpoint Resynthesis Rendering"
Cohesion: 0.24
Nodes (3): load_run(), pitch_features(), render_file()

### Community 152 - "FAD Audio Metric"
Cohesion: 0.25
Nodes (4): fad(), _make_metric(), _noise_batch(), test_identical_distribution_low_fad()

### Community 153 - "Test Audio Fixtures"
Cohesion: 0.20
Nodes (4): fake_features(), four_s_sine(), tiny_audio(), tmp_dataset()

### Community 156 - "V8 Onset Weighting Config"
Cohesion: 0.22
Nodes (8): model, onset_weighting, dilate_frames, dilate_ms, enabled, factor, touch_rate_hz, window_ms

### Community 157 - "Dataset Data Config"
Cohesion: 0.22
Nodes (9): data, align_audio, chunk_s, notes_json, root, train_curves, train_sounds, val_curves (+1 more)

### Community 158 - "Dataset Data Config"
Cohesion: 0.22
Nodes (9): data, align_audio, chunk_s, notes_json, root, train_curves, train_sounds, val_curves (+1 more)

### Community 159 - "Dataset Data Config"
Cohesion: 0.22
Nodes (9): data, align_audio, chunk_s, notes_json, root, train_curves, train_sounds, val_curves (+1 more)

### Community 160 - "Dataset Data Config"
Cohesion: 0.22
Nodes (9): data, align_audio, chunk_s, notes_json, root, train_curves, train_sounds, val_curves (+1 more)

### Community 161 - "Dataset Data Config"
Cohesion: 0.22
Nodes (9): data, align_audio, chunk_s, notes_json, root, train_curves, train_sounds, val_curves (+1 more)

### Community 162 - "V8 Onset Weighting Config"
Cohesion: 0.22
Nodes (8): model, onset_weighting, dilate_frames, dilate_ms, enabled, factor, touch_rate_hz, window_ms

### Community 163 - "Dataset Data Config"
Cohesion: 0.22
Nodes (9): data, align_audio, chunk_s, notes_json, root, train_curves, train_sounds, val_curves (+1 more)

### Community 164 - "Dataset Data Config"
Cohesion: 0.22
Nodes (9): data, align_audio, chunk_s, notes_json, root, train_curves, train_sounds, val_curves (+1 more)

### Community 165 - "Dataset Data Config"
Cohesion: 0.22
Nodes (9): data, align_audio, chunk_s, notes_json, root, train_curves, train_sounds, val_curves (+1 more)

### Community 166 - "Dataset Data Config"
Cohesion: 0.22
Nodes (9): data, align_audio, chunk_s, notes_json, root, train_curves, train_sounds, val_curves (+1 more)

### Community 167 - "Dataset Data Config"
Cohesion: 0.22
Nodes (9): data, align_audio, chunk_s, notes_json, root, train_curves, train_sounds, val_curves (+1 more)

### Community 168 - "Engine DDSP README"
Cohesion: 0.22
Nodes (8): engine-ddsp, engine_ddsp/synth.py (adapted from acids-ircam ddsp_pytorch), How it works, If your real sound has structure this doesn't capture, Install, License note, Usage, Verify the firing-order formula

### Community 169 - "V8c Unit Tests"
Cohesion: 0.22
Nodes (3): test_fast_curves_lagged(), test_loss_freq_norm(), test_vibrato_ramp()

### Community 170 - "MFCC L1 Metric"
Cohesion: 0.33
Nodes (3): mfcc_l1(), test_identical_audio_zero(), test_per_example_shape()

### Community 171 - "Rising Edge Detection"
Cohesion: 0.28
Nodes (3): recent_edges(), rising_edge_mask(), TestEdgesAndTimer

### Community 172 - "Train Step Tests"
Cohesion: 0.36
Nodes (4): train_step(), test_train_step_handles_dict_batch(), test_train_step_runs_and_returns_finite_loss(), _tiny_model()

### Community 173 - "V9 Loss Weights Config"
Cohesion: 0.25
Nodes (7): loss_weights, onset_rms_factor, w_attack, w_lin, w_mod_spec, w_multiscale, w_rms

### Community 174 - "V9 Loss Weights Config"
Cohesion: 0.25
Nodes (7): loss_weights, onset_rms_factor, w_attack, w_lin, w_mod_spec, w_multiscale, w_rms

### Community 175 - "V8 Run Report"
Cohesion: 0.25
Nodes (8): V8 report, Code Change, Notes, Run Directory, Training, Unit Check, V8 Report, Verdict

### Community 178 - "Loudness L1 Metric"
Cohesion: 0.36
Nodes (3): loudness_l1(), test_identical_audio_zero_l1(), test_returns_per_example_array()

### Community 180 - "Onset Demo Rendering"
Cohesion: 0.38
Nodes (3): ctor_kwargs(), main(), onset_frames_for()

### Community 181 - "Onset Weighting Config"
Cohesion: 0.29
Nodes (7): onset_weighting, enabled, factor, peak_ms, pre_ms, touch_rate_hz, window_ms

### Community 182 - "Onset Weighting Config"
Cohesion: 0.29
Nodes (7): onset_weighting, enabled, factor, peak_ms, pre_ms, touch_rate_hz, window_ms

### Community 183 - "Loss Weights Config"
Cohesion: 0.29
Nodes (7): loss_weights, onset_rms_factor, w_attack, w_lin, w_mod_spec, w_multiscale, w_rms

### Community 184 - "Onset Weighting Config"
Cohesion: 0.29
Nodes (7): onset_weighting, enabled, factor, peak_ms, pre_ms, touch_rate_hz, window_ms

### Community 185 - "Loss Weights Config"
Cohesion: 0.29
Nodes (7): loss_weights, onset_rms_factor, w_attack, w_lin, w_mod_spec, w_multiscale, w_rms

### Community 186 - "Onset Weighting Config"
Cohesion: 0.29
Nodes (7): onset_weighting, enabled, factor, peak_ms, pre_ms, touch_rate_hz, window_ms

### Community 187 - "Loss Weights Config"
Cohesion: 0.29
Nodes (7): loss_weights, onset_rms_factor, w_attack, w_lin, w_mod_spec, w_multiscale, w_rms

### Community 188 - "Onset Weighting Config"
Cohesion: 0.29
Nodes (7): onset_weighting, enabled, factor, peak_ms, pre_ms, touch_rate_hz, window_ms

### Community 189 - "Onset Weighting Config"
Cohesion: 0.29
Nodes (7): onset_weighting, enabled, factor, peak_ms, pre_ms, touch_rate_hz, window_ms

### Community 190 - "Onset Weighting Config"
Cohesion: 0.29
Nodes (7): onset_weighting, enabled, factor, peak_ms, pre_ms, touch_rate_hz, window_ms

### Community 191 - "Loss Weights Config"
Cohesion: 0.29
Nodes (7): loss_weights, onset_rms_factor, w_attack, w_lin, w_mod_spec, w_multiscale, w_rms

### Community 192 - "Onset Weighting Config"
Cohesion: 0.29
Nodes (7): onset_weighting, enabled, factor, peak_ms, pre_ms, touch_rate_hz, window_ms

### Community 193 - "Loss Weights Config"
Cohesion: 0.29
Nodes (7): loss_weights, onset_rms_factor, w_attack, w_lin, w_mod_spec, w_multiscale, w_rms

### Community 194 - "Onset Weighting Config"
Cohesion: 0.29
Nodes (7): onset_weighting, enabled, factor, peak_ms, pre_ms, touch_rate_hz, window_ms

### Community 195 - "Loss Weights Config"
Cohesion: 0.29
Nodes (7): loss_weights, onset_rms_factor, w_attack, w_lin, w_mod_spec, w_multiscale, w_rms

### Community 196 - "Onset Weighting Config"
Cohesion: 0.29
Nodes (7): onset_weighting, enabled, factor, peak_ms, pre_ms, touch_rate_hz, window_ms

### Community 197 - "DDSP vs RAVE Bake-off"
Cohesion: 0.29
Nodes (7): Caveats, Comparison (about 1 h), Decision rule, Phase 0: Prototype Bake-off (DDSP vs RAVE), Shared test set (build once, use for both tracks), Track A: DDSP (about 4 h), Track B: RAVE (about 5 h)

### Community 200 - "Project Agent Rules"
Cohesion: 0.33
Nodes (5): AGENTS.md — interactive_ddsp (project-local rules), Mandatory Opus review gate (project-specific rule, added 2026-11-22), Model selection rules, Model rules (see also LogSeq Rules___Model_Selection), Mandatory Opus review gate

### Community 201 - "OSC Message Parsing"
Cohesion: 0.33
Nodes (3): _iter_osc_messages(), osc_loop(), _parse_osc_message()

### Community 202 - "Model Evaluation Metrics"
Cohesion: 0.33
Nodes (3): compute_env_db(), evaluate_model(), onsets_from_touch()

### Community 203 - "Loss Weight Config"
Cohesion: 0.33
Nodes (6): loss_weights, w_attack, w_mod_spec, w_multiscale, w_rms, w_shape

### Community 204 - "Loss Weight Settings"
Cohesion: 0.33
Nodes (6): loss_weights, w_attack, w_mod_spec, w_multiscale, w_rms, w_shape

### Community 205 - "Phase 0 Bake-off Issues"
Cohesion: 0.33
Nodes (6): Issue update copy-paste text, Issue #1 Prototype bake-off DDSP vs RAVE, Issue #4 Record replay dataset with sync check, Issue #5 Update preprocess.py, Phase 0 bake-off DDSP vs RAVE, Derived touch_time input

### Community 206 - "OSC Message Loop"
Cohesion: 0.33
Nodes (3): _iter_osc_messages(), osc_loop(), _parse_osc_message()

### Community 208 - "Soak Test Results"
Cohesion: 0.33
Nodes (3): save_results(), convert(), SoakTestResult

### Community 211 - "Dataset Requirements"
Cohesion: 0.40
Nodes (5): Data Characteristics, Dataset Requirements, Minimum Dataset Size, Must-Have Coverage, Preferred Characteristics

### Community 212 - "Implementation Roadmap"
Cohesion: 0.40
Nodes (5): Implementation Roadmap, Phase 1: Flexible Input Architecture (1-2 days), Phase 2: Pluggable Synthesis Backends (2-3 days), Phase 3: Hybrid Learning + Hand-Designed Mapping (Ongoing), Phase 4: Real-Time OSC Integration (1 week)

### Community 213 - "Multi-Sound Replay Design"
Cohesion: 0.40
Nodes (5): Multi-Sound Replay (Dataset Multiplication), Open questions, Required design changes, What it does not give, What it gives

### Community 215 - "Legacy Config ArmE Shape"
Cohesion: 0.50
Nodes (3): output, root, run_name

### Community 216 - "Legacy Config StageB"
Cohesion: 0.50
Nodes (3): output, root, run_name

### Community 217 - "Legacy Config StageB Fix"
Cohesion: 0.50
Nodes (3): output, root, run_name

### Community 218 - "Legacy Config StageB Fixed"
Cohesion: 0.50
Nodes (3): output, root, run_name

### Community 219 - "Config ArmE Shape"
Cohesion: 0.50
Nodes (3): output, root, run_name

### Community 220 - "Config StageB"
Cohesion: 0.50
Nodes (3): output, root, run_name

### Community 221 - "Config StageB Fix"
Cohesion: 0.50
Nodes (3): output, root, run_name

### Community 222 - "Config StageB Fixed"
Cohesion: 0.50
Nodes (3): output, root, run_name

### Community 223 - "Near-Term Next Steps"
Cohesion: 0.50
Nodes (4): Immediate (Today), Next Steps, Next Week, This Week

### Community 224 - "Training Curriculum"
Cohesion: 0.50
Nodes (4): Training Curriculum, Week 1-2: 100-200 segments, Week 3-4: 200-500 segments, Week 5+: 500-1000 segments

### Community 225 - "Architecture Overview"
Cohesion: 0.67
Nodes (3): Architecture Overview, Current State (EngineDDSP), Target State (SensorSonify)

### Community 226 - "Related Work Survey"
Cohesion: 0.67
Nodes (3): Existing Implementations, Related Work, What's Missing

### Community 227 - "Project Goals"
Cohesion: 0.67
Nodes (3): Key Requirements, Primary Goal, Project Goals

## Knowledge Gaps
- **37 isolated node(s):** `polyddsp`, `frames_queued`, `h`, `loudness`, `module` (+32 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 2841 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **26 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `spectrum()` connect `Swarm Acceptance Verification` to `Note Label Generation`?**
  _High betweenness centrality (0.014) - this node is a cross-community bridge._
- **What connects `polyddsp`, `frames_queued`, `h` to the rest of the system?**
  _37 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `Audio Metrics and Preprocessing` be split into smaller, more focused modules?**
  _Cohesion score 0.03076923076923077 - nodes in this community are weakly interconnected._
- **Why does `PairedTakeDataset` connect `Paired Take Dataset` to `Audio Metrics and Preprocessing`, `Task 2 Integration Tests`, `Legacy Data Preprocessing`, `Model Edge Case Tests`, `ForestPad Crash Experiment`, `Raw Audio Dataset`, `Import Smoke Tests`?**
  _High betweenness centrality (0.012) - this node is a cross-community bridge._
- **Should `Note Label Generation` be split into smaller, more focused modules?**
  _Cohesion score 0.03618756371049949 - nodes in this community are weakly interconnected._
- **Why does `GenericControlDDSP` connect `Generic Control DDSP Tests` to `Audio Metrics and Preprocessing`, `Task 2 Integration Tests`, `Generic DDSP Realtime Synth`, `Paired Config Validation`, `Model Edge Case Tests`, `Evaluate Model Tests`, `Config and Checkpoint Tests`, `Import Smoke Tests`, `Paired Take Dataset`?**
  _High betweenness centrality (0.011) - this node is a cross-community bridge._
- **Should `Swarm Acceptance Verification` be split into smaller, more focused modules?**
  _Cohesion score 0.0327281414237936 - nodes in this community are weakly interconnected._