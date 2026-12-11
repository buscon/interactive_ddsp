# Task M Multi-Voice Model — Code Audit Report

**Auditor:** subagent (Task 2), 2026-12-11
**Scope:** branch `multivoice-M` in `/home/marcello/Documents/polyddsp-fork-wt-M` (read-only reference; worktree was clean — the Task M code is *committed* on `multivoice-M` as `4f92074` wip → `dec0139` fix → `ced920c` fix, on top of fork base `c68f0e8`; it is unmerged into `main`)
**Base of this audit worktree:** `15dca5b`, branch `orch/recommended/2-task-m-audit`
**Cross-references:** Opus R2 design spec = `/home/marcello/Documents/interactive_ddsp/docs/POLYDDSP_STATUS.md` §2; nn~ contract = `docs/polyddsp/P2_nnar_contract.md`; training evidence = `/home/marcello/Documents/polyddsp-runs/forestPad_20k/`

---

## 1. Executive summary

**The code at `multivoice-M` HEAD (`ced920c`) is ready for Opus review. No blocking bugs found.**

Both defects flagged in the leader's post-M note (2026-12-10, POLYDDSP_STATUS.md:196) **do not exist at HEAD** — they were present in the pre-review WIP state and are already fixed by commits `dec0139` and `ced920c`, each with regression tests:

1. **Attack shaper "last edge only" (`e = int(edges[-1])`)** — fixed. HEAD's `touch_envelope` (`polyddsp/model/multivoice.py:191-215`) sums a per-edge perc envelope × per-edge attack ramp over **all K=5 most recent edges** (the patch has 5 touch slots), so every touch is audible from its exact edge and ringing tails are not muted. Guarded by `test_every_touch_audible_from_its_exact_edge`, `test_overlapping_events_add`, `test_only_five_slots` (tests/test_multivoice.py:197, 204, 404).
2. **Phase cumsum drift (plain float32, no mod-2π)** — fixed. HEAD's `phase_accumulate` (`multivoice.py:243-257`) does per-192-sample-chunk cumsum with a **float64 carry wrapped to 2π** (`torch.remainder(..., 2π)` at chunk ends and on the returned state). `test_60s_1khz_phase_error` asserts < 1e-3 rad error over 60 s at 1 kHz; `test_same_as_angular_cumsum` matches the upstream `additive.angular_cumsum` to 1e-6.

**Verification performed by this audit (not just trusted from summaries):**
- Full test suite run on CPU (torch 2.14.0): **45 passed, 1 skipped** (122 s). The only GPU-mode failures were CUDA OOM caused by an external process holding the GPU (30 GiB in use by another PID) — environmental, not a code defect.
- V=18/H=4 forward+backward on 5 s of synthetic v7-style audio: **finite outputs and finite gradients** — but note this holds on branch `multivoice-sounds` (`harmonicSwarm`: V=18, H=4, 63 partials). On `multivoice-M` itself the model is **forestPad-only by design** (see finding B3).
- Export artifact inspected directly: `/home/marcello/Documents/polyddsp-runs/export/forestPad.ts` loads, `forward_params=[3,1,1,1]`, `reset_params=[2]`, methods `['forward']`, attributes `['reset']`, `sr=48000`, latency 192 (multiple of SC block 64), forward on 1000 samples returns finite `(1,1,1000)`.
- Training evidence cross-checked: `forestPad_20k/val_log.csv` best = **step 14000, val_loss 4.025** (`best=1`); oracle baseline `val_loss` 7.820 (`oracle.json`), model `val_mix` 1.884 = **0.52× oracle mix loss** — the R2 week-2 gate "validation beats oracle resynthesis" is met.

---

## 2. Bug findings

### B1 — Leader-flagged attack-shaper bug: NOT PRESENT at HEAD (resolved upstream of this audit)
- **Claim:** attack shaper used only the last edge (`e = int(edges[-1])`, seen in the pre-commit WIP), silencing all touch audio before the final edge of a crop.
- **Status at `ced920c`:** fixed in `dec0139` ("touch envelope sums the 5 most recent events"). Current code `multivoice.py:191-215` (`touch_envelope`) loops `for k in range(K)` over the `(B, n, 5)` edge tensor from `recent_edges` (`multivoice.py:153-173`), each event getting its own `perc(0.01, 3.5, curve −4)` envelope and its own learnable ramp `(dt / attack_seconds()).clamp(0,1)` (`multivoice.py:212-214`). Applied at audio rate: `touch = touch * env_a * sounding` (`multivoice.py:616`).
- **Severity now:** none. **Regression tests:** tests/test_multivoice.py:197 (`test_overlapping_events_add`), :204 (`test_only_five_slots`), :404 (`test_every_touch_audible_from_its_exact_edge`, also asserts onset = edge + 64 samples ±1, matching the measured SC block delay).
- **Residual risk:** none found; edge positions are sample-exact and causal (`recent_edges` uses cummax over past+current, never future).

### B2 — Phase drift: NOT PRESENT at HEAD (resolved)
- **Claim:** plain float32 cumsum without mod-2π → drift over 60 s.
- **Status at `ced920c`:** `phase_accumulate` (`multivoice.py:243-257`) — per-chunk cumsum, chunk-end phase lifted to float64 and wrapped `remainder(2π)`, carried across calls in the `StreamState.phase` float64 buffer (`multivoice.py:125`), final state also wrapped. Max within-chunk growth is 192 samples, so float32 within-chunk error is bounded (~1e-6 rad/chunk at 1 kHz).
- **Tests:** `test_60s_1khz_phase_error` (<1e-3 rad over 60 s), `test_same_as_angular_cumsum` (atol 1e-6 vs upstream), `test_phase_state_carries_across_blocks` (in test_torchscript.py, base model), streaming equivalence `test_two_calls_equal_one` (tests:352).
- **Severity now:** none.

### B3 — V=18/H=4 is NOT instantiable on `multivoice-M` (by design; scope note, not a bug)
- `SentireMultiVoiceDDSP.__init__` raises `ValueError("only the forestPad voice table (14 = 8 + 6) exists")` if `(n_voices, n_continuous) != (14, 8)` (`multivoice.py:370-371`); `PITCH_BASE`/`PITCH_DETUNE_SIGN`/drone tables are length-14 buffers (`multivoice.py:82-90`). Verified: `SentireMultiVoiceDDSP(n_voices=18, n_harmonics=4, n_continuous=15)` raises.
- The R2 table's **harmonicSwarm V=18, H=4** lives on branch `multivoice-sounds` (`6c77280`), where I verified forward+backward on 5 s audio is **finite with finite gradients** (V=18, H=4, 63 used partials). The task brief's "V=18, H=4 support" therefore holds on the sounds branch, not on `multivoice-M`.
- **Severity:** none for forestPad training. **Action for later sounds:** the per-sound tables must be parameterized (they are, on `multivoice-sounds`); keep the guard so a wrong sound is never silently built with forestPad's table. The export's `load_model` has the same guard for state_dicts (nnar.py).

### B4 — Legacy `sc_nn_ar/` skeleton on this branch (low, housekeeping)
- `sc_nn_ar/{README.md,generate_cpp.py,nn_ar.cpp,metadata.example.json}` is a **never-compiled** C++ UGen skeleton for the *old* PolyDDSP streaming export (guitarset geometry, 16 kHz/hop 64 — its own README says so). P2 (`docs/polyddsp/P2_nnar_contract.md`) concluded "Do NOT write `nn_ar.cpp`": the installed `nn.ar` (libtorch 2.3.0) loads nn~-format `.ts` directly. The real multi-voice export is `polyddsp/export/nnar.py` on branch `multivoice-export`.
- **Impact on training/review:** none. **Recommendation:** drop `sc_nn_ar/` from `multivoice-M` (or mark legacy) at merge time to avoid Opus confusion.

### B5 — Minor: model built twice in the training entry point (low)
- `train_multivoice.py:246-247`: `model = build_model(cfg["model"])` then `envelope = build_model(cfg["model"]).envelope` — a second full model instance just for the CPU envelope used by `history_state`. Harmless (small), but `model.envelope` already exists; one line to simplify.

### B6 — Environmental, not code: GPU tests OOM when the GPU is occupied
- `TestGpu::test_fwd_bwd_on_real_train_audio` and the training-loop test failed under the default GPU run only because another process held ~30 GiB. On CPU the whole file passes. No fix needed; just don't read those two GPU failures as code defects.

### B7 — Cosmetic: stem-weight key names differ between config and code (works, brittle)
- `configs/multivoice/forestPad.yaml:21-23` uses `continuous_stem`/`touch_stem`; `STEMS = ("mix","continuous","touch")` (`multivoice.py:638`). The mapping is explicit in `train_multivoice.py:228-230`, so weights apply correctly (all 1.0 here). If someone renames one side, weights silently fall back to 1.0 via `.get(k, 1.0)` (`multivoice.py:658`). Low.

**No training-blocking defects were found.**

---

## 3. Positive findings (checked against the Opus R2 spec)

| R2 requirement (POLYDDSP_STATUS.md §2) | Implementation | Evidence |
|---|---|---|
| 3-input forward `[root Hz, sensor 0..1, gate] → mono`, in_ratio=1 | `stream()`/`forward()` take `(B,n)` ×3, return `(mix, continuous, touch)`; export wrapper `SentireNNAR.forward(x)` `(1,3,T)→(1,1,T)` with `forward_params=[3,1,1,1]` | multivoice.py:517-530; export/nnar.py; forestPad.ts inspected |
| Voice ID: 8-dim learned embedding, internal | `VoiceIDDecoder` (`multivoice.py:278-315`): `nn.Embedding(V, 8)` concatenated with z into `z_mlp(z_dim+8)`; input channels unchanged | VOICE_EMB_DIM=8 (line 71) |
| Trigger features: 2 most recent triggers, decays τ = 10/40/160/640/2560 ms, gate, timer | `EDGE_TAUS_MS=(10,40,160,640,2560)` (line 59), `N_RECENT_EDGES=2` (line 60) → `decays` (B,T,10) at lines 445-449, plus root/sensor/gate/timer → `z_feat_dim=14` (line 414) | matches R2 exactly |
| Attack shaper: audio-rate, ~2 ms, learned per sound | `log_attack` Parameter init 2 ms (line 411), `attack_seconds()` clamped [1/sr, 0.05] (lines 425-427), per-edge ramp in `touch_envelope` | test_attack_shaper_init_2ms_and_learnable |
| Spectral loss on mix + touch stem + continuous stem | `stem_losses`/`three_stem_loss` (multivoice.py:641-658) over `STEMS`; FFT sizes `[8192..64]` match R2; config maps the three weights | test_each_stem_counts_and_grads_finite; forestPad.yaml:19-23 |
| Log term floored (no 1e-20 blow-up) | `FlooredMultiScaleSpectral._safe_log = log(clamp(min=log_eps))` (multivoice.py:629-635) on top of substitutive DDSP `safe_log` (losses.py:68-73) | test_tiny_magnitudes_do_not_dominate |
| 48 kHz native, hop 192, noise bands 129 | SR=48000, FRAME_HOP=192 (lines 56-57), `noise_bands=129`, causal 512-FFT overlap-add noise without the 127-sample lookahead (`CausalFilteredNoise`, lines 318-344) | config + tests |
| Patch timing: trigger/timer/root delayed 64 samples; sensor 256; continuous target 960 earlier (Limiter lookahead) | `CONTROL_DELAY=64`, `SENSOR_DELAY=256` (lines 63-65) used in `frontend` (lines 439-443); `data_v7.py:35` `CONTINUOUS_DELAY=960`, mix rebuilt as shifted cont + touch (lines 112-120) | test_touch_envelope_decays_and_timer_start_64_samples_late; test_targets_are_pre_fx_with_limiter_delay_removed |
| Envelope = server semantics (IEnvGen int-truncated curves), matches recorded ch11 | `sentire_envelope.py`: curves truncated `float(int(c))`, verified vs ch11 to ~1e-7 on all train takes | test_vs_recorded_ch11_all_train_takes |
| Causality to the sample; streaming == offline | frame controls interpolated causally (`upsample_controls`, lines 230-240, output frame k uses frames ≤ k−1); root/mute/touch at audio rate; `StreamState` round-trip | test_output_is_causal_to_the_sample, test_no_zipper_and_no_lookahead, test_two_calls_equal_one, test_crop_with_history_equals_full_take |
| root ≤ 0 silences everything incl. noise | `sounding = (root_hz > 0)`; `cont*sounding`, `touch*env_a*sounding` (lines 577, 615-616); midi input zeroed when voice_hz ≤ 0 (lines 558-561) | test_root_not_positive_is_silent_including_noise |
| Data hygiene: held-out 830737 and /test/ refused everywhere | `assert_no_heldout` in list_takes/load_take (data_v7.py:51-57, 86-93); stem residual check ch2/3 = ch4/5+ch6/7 ≤ −60 dB (lines 105-110) | test_heldout_and_test_refused |
| Training loop safety | non-finite loss → hard stop (train_multivoice.py:280-281), grad clip with `error_if_nonfinite`, 500-step LR warm-up, per-step `train_log.csv`, val every 1000 with oracle comparison, stop after 3 val rises, best/last checkpoints, crops rendered with preceding history, first 0.5 s rendered but not scored | test_training_writes_logs_and_stops_after_3_val_rises |
| nn~ ABI compliance | `forward_params=[3,1,1,1]`, `reset_params=[2]` (float type id), `get_methods`/`get_attributes`, `set_reset`/`get_reset` (pulse >0.5 clears; 0 is a no-op), `sr` attribute, latency 192 = multiple of 64, all state in registered buffers, input NaN-guarded (`nan_to_num`), 1-sample pulses across block boundaries detected via carried 65-sample gate history | export/nnar.py; test_export_nnar.py (9 tests incl. reset, pulses on block boundaries, non-finite input); forestPad.ts loaded and run by this audit |
| Export version guard | `scripts/export_nnar.py` refuses torch > 2.3 (nn.ar's libtorch is 2.3.0); emits noise + no-noise variants | file inspected |

---

## 4. Recommended fixes

**Required before Opus review: none.** Both leader-flagged bugs are already fixed and regression-tested at `ced920c`.

Optional cleanups (do not block review):

1. Drop or clearly mark `sc_nn_ar/` as legacy on `multivoice-M` (superseded by P2 / `polyddsp/export/nnar.py`):
   ```bash
   git rm -r sc_nn_ar   # at merge time, if Opus agrees
   ```
2. Reuse the model's own envelope in the trainer (B5):
   ```python
   # train_multivoice.py:246-247
   model = build_model(cfg["model"])
   envelope = model.envelope          # CPU copy for history_state
   model.to(device)
   ```
   (keep the envelope on CPU — `history_state` calls it on CPU tensors.)
3. Align stem-weight key names (B7): either rename config keys to `continuous`/`touch`, or add a validation that all config weight keys are in `STEMS`:
   ```python
   unknown = set(w) - {"mix", "continuous", "touch", "continuous_stem", "touch_stem"}
   assert not unknown, f"unknown stem weights: {unknown}"
   ```
4. When the other three sounds are trained, instantiate from the per-sound tables on `multivoice-sounds` — do **not** relax the `multivoice.py:370` guard on this branch.

---

## 5. Commit plan (after Opus approval)

1. **This audit worktree** (`orch/recommended/2-task-m-audit`, base `15dca5b`): add **only** `docs/TASK_M_AUDIT_REPORT.md` (this file). Nothing committed by the audit itself; no files under `polyddsp-fork-wt-M/` were touched.
2. **Task M branch** `multivoice-M` (`ced920c`): already contains the model + trainer + data loader + tests (commits `4f92074`, `dec0139`, `ced920c`). After Opus PASS: merge into the orchestration branch / `main` **only with user approval** (POLYDDSP_STATUS.md:24 — "Merges need your approval. `main` is at `15dca5b`"). Optionally apply cleanups §4.1–4.3 as one `chore` commit before merge.
3. **Training (task 8)**: `python polyddsp/train_multivoice.py --config configs/multivoice/forestPad.yaml --steps 20000 --out-dir ~/Documents/polyddsp-runs/forestPad_<n>` — note `forestPad_20k` already exists and passed all gates (best 14k); a rerun needs a fresh `--out-dir` (the trainer refuses to overwrite, train_multivoice.py:234-235). Opus reviews results after.
4. **Export (task 5/6)**: branch `multivoice-export` (`23a1d81`) — `scripts/export_nnar.py --ckpt .../best.pt --out forestPad.ts` with the torch ≤ 2.3 venv (`.venv-export`), artifacts to `polyddsp-runs/export/`; then scsynth soak tests (`sc/soak_*_nnar.scd`, `4d32d91`) before any live use, per the conditional list in POLYDDSP_STATUS.md:17-23.
5. **Other sounds**: branch `multivoice-sounds` (`6c77280`), one at a time, each with its own Opus results review.

---

## 6. Git diff summary (this worktree)

```
$ git status --short
?? docs/TASK_M_AUDIT_REPORT.md
```

Only `docs/TASK_M_AUDIT_REPORT.md` added (uncommitted, per the read-only instruction). No modifications anywhere else; `/home/marcello/Documents/polyddsp-fork-wt-M` untouched (clean tree, branch `multivoice-M` @ `ced920c`).

---

## Appendix: evidence commands run

- `pytest tests/test_multivoice.py` (CPU, torch 2.14.0+cu130 venv): **45 passed, 1 skipped** in 122 s. GPU run: 2 OOM failures from an external process holding 30 GiB — not code defects.
- `SentireMultiVoiceDDSP(n_voices=18, n_harmonics=4, n_continuous=15)` on `multivoice-M` → `ValueError` (by design); same shape on `multivoice-sounds` with `envelope_name='harmonicSwarm'` → V=18, H=4, 63 partials, 5 s forward+backward, outputs and grads all finite.
- `torch.jit.load('polyddsp-runs/export/forestPad.ts')` → methods `['forward']`, attrs `['reset']`, `forward_params=[3,1,1,1]`, `reset_params=[2]`, `sr=48000`, `latency_samples=192`, `forward((1,3,1000))` → finite `(1,1,1000)`; `set_reset(1.0)` clears.
- `polyddsp-runs/forestPad_20k/val_log.csv`: min val_loss **4.0250 at step 14000** (best=1); `oracle.json` val_loss 7.8198 → model beats oracle (mix 1.884 vs 3.630).
