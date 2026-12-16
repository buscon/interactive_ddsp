# AGENTS.md — interactive_ddsp (project-local rules)

## Mandatory high-level model review gate (project-specific rule, added 2026-11-22)

**Always check plans AND results with an independent high-level model before acting on them.**

This was added after repeated large errors that slipped through (onset-weight window shifted
backwards, onsets dropped at the 4096 scale, V8 RMS mask crash meaning "training completed"
reports were false, touch_time threshold 0.3 vs SC 0.98 mismatch).

Applies to:

1. **Plans** — before dispatching any experiment/change: send the plan (goal, evidence,
   exact changes, success criteria) to a high-level model and incorporate its review. Do not dispatch
   on a plan that has not been reviewed.
2. **Results** — before believing or acting on results (training reports, eval metrics,
   "tests pass", "training complete"): have a high-level model independently verify claims against the
   raw artifacts (logs, metrics.json, checkpoints, git state). A subagent's summary is
   not evidence — check `train_log.csv`, `metrics.json`, file existence yourself and via the reviewer.
3. **Disagreements** — if a high-level model and another model disagree, the high-level model wins unless the user
   explicitly overrides.

Exceptions: none for training/eval decisions. Pure formatting/typo fixes may skip it.

## Model rules (see also LogSeq Rules___Model_Selection)

- SAIA/Qwen models may be used; check actual runtime availability and quota before dispatch.
- Coding → `mistral/codestral-2508`; reasoning/review → `mistral/mistral-large-latest`;
  verification tie-breaker → `claude-agent/sonnet`; **plans & results review → a high-level model**.
- Any Claude model requires explicit user approval before use. If no approved
  independent high-level reviewer is available, stop and report the gate as blocked.
- `/orchestrate` and `/orchestrate-git`: always show the task breakdown table
  (task, agent, model ID, file ownership) at the plan gate before approval.

## Standing constraints (added 2026-12-15)

See `docs/PROMPTING_GUIDE.md` and the optional skills in `.claude/skills/`.

- Held-out takes `007`, `014`, `020`, `830737` stay unopened unless separately authorised.
- Never play raw multichannel captures; do not start, stop or reconfigure shared JACK
  without explicit user authorisation.
- Never commit audio, plots, checkpoints or original Sentire `.scd` patches.
- Never push to `TeeJayBaker/PolyDDSP` or to the local-path `origin`; publish to
  `https://github.com/buscon/interactive_ddsp.git` without force, auditing the outgoing range first.
- The checkout is often dirty: use a separate worktree from fetched GitHub `main`.
- Report verified, unverified and blocked items separately; scoped test runs are reported as scoped.
- forestPad inputs are `[f0_Hz, proximity, touch_gate]`: touch implies
  proximity 1 throughout the touch; proximity without touch is valid.
  Verify this coupling in recorded controls. Preserve historical controls as
  recorded without judgment or silent alteration.
