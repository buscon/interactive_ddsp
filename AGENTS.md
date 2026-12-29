# AGENTS.md — interactive_ddsp (project-local rules)

## Mandatory high level model review gate (project-specific rule, added 2026-11-22)

**Always check plans AND results with a high level model before acting on them.**

This was added after repeated large errors that slipped through (onset-weight window shifted
backwards, onsets dropped at the 4096 scale, V8 RMS mask crash meaning "training completed"
reports were false, touch_time threshold 0.3 vs SC 0.98 mismatch).

Applies to:

1. **Plans** — before dispatching any experiment/change: send the plan (goal, evidence,
   exact changes, success criteria) to a high level model and incorporate its review. Do not dispatch
   on a plan a high level model has not seen.
2. **Results** — before believing or acting on results (training reports, eval metrics,
   "tests pass", "training complete"): have a high level model independently verify claims against the
   raw artifacts (logs, metrics.json, checkpoints, git state). A subagent's summary is
   not evidence — check `train_log.csv`, `metrics.json`, file existence yourself and via a high level model.
3. **Disagreements** — if a high level model and another model disagree, a high level model wins unless the user
   explicitly overrides.

Exceptions: none for training/eval decisions. Pure formatting/typo fixes may skip it.

## Model rules (see also LogSeq Rules___Model_Selection)

- SAIA/Qwen models may be used; check actual runtime availability and quota before dispatch.
- Coding → `mistral/codestral-2508`; reasoning/review → `mistral/mistral-large-latest`;
  verification tie-breaker → `claude-agent/sonnet`; **plans & results review → a high level model**.
- `/orchestrate` and `/orchestrate-git`: always show the task breakdown table
  (task, agent, model ID, file ownership) at the plan gate before approval.

## forestPad control rule

- Model inputs are `[f0_Hz, raw_proximity, touch_gate]`. Sentire derives touch
  from raw proximity strictly greater than 0.98; proximity below the threshold
  can be nonzero without touch. Do not require proximity to equal 1 during touch.
- In the verified Dataset_v7 recording path, the recorded gate follows the raw
  sensor by 64 samples. Verify timing separately for other capture paths and
  preserve recorded controls. See `docs/FORESTPAD_CONTROL_SEMANTICS.md`.

## Listening-file generation rule (user requirement, added 2026-12-22)

- Every generated audio set uses the same naming and folder pattern, scenario order and time
  windows, so that sets can be compared directly.
- Include all interaction scenarios, with all OSC streams and sounds, both together and each
  one alone (separated).

## Reviewer choice (user instruction, added 2026-12-23)

- Reviews of plans and results are done by a high level model only.
- Ask t15 (Gemini Neon) only as a second review, when the leader and Opus do not agree.
- This replaces the earlier use of t15 as the standing reviewer.
