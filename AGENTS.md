# AGENTS.md — interactive_ddsp (project-local rules)

## Mandatory review gate by the HIGH-LEVEL MODEL (project-specific rule, added 2026-11-22)

**Always check plans AND results with the `<HIGH-LEVEL MODEL>` before acting on them.**

`<HIGH-LEVEL MODEL>` is a placeholder. It is **chosen by the user in each session/task**
(a model ID such as `provider/model`, or an agent terminal such as Herdr `t12` / Agy):
- Use the reviewer the user named for this session. If none was named, ask at the plan gate;
  never pick one silently, and never default to a Claude model (`claude-agent/*`) without
  the user's explicit approval (global rule).
- State the chosen reviewer in the plan table and in the delegation log of the report.
- Subagents: the leader runs this gate. A subagent that receives an approved, reviewed plan
  does not need to run its own review and must not call a Claude model for it.

This rule was added after repeated large errors that slipped through (onset-weight window
shifted backwards, onsets dropped at the 4096 scale, V8 RMS mask crash meaning "training
completed" reports were false, touch_time threshold 0.3 vs SC 0.98 mismatch).

Applies to:

1. **Plans** — before dispatching any experiment/change: send the plan (goal, evidence,
   exact changes, success criteria) to the `<HIGH-LEVEL MODEL>` and incorporate its review.
   Do not dispatch on a plan the `<HIGH-LEVEL MODEL>` has not seen.
2. **Results** — before believing or acting on results (training reports, eval metrics,
   "tests pass", "training complete"): have the `<HIGH-LEVEL MODEL>` independently verify
   claims against the raw artifacts (logs, metrics.json, checkpoints, git state). A
   subagent's summary is not evidence — check `train_log.csv`, `metrics.json`, file
   existence yourself and via the `<HIGH-LEVEL MODEL>`.
3. **Disagreements** — if the `<HIGH-LEVEL MODEL>` and another model disagree, the
   `<HIGH-LEVEL MODEL>` wins unless the user explicitly overrides.

Exceptions: none for training/eval decisions. Pure formatting/typo fixes may skip it.

## Model rules (see also LogSeq Rules___Model_Selection)

- SAIA/Qwen models are OUT OF TOKENS (daily limit) — do not use `saia/*`.
- Coding → `mistral/codestral-2508`; reasoning/review → `mistral/mistral-large-latest`;
  verification tie-breaker → `claude-agent/sonnet`; **plans & results review →
  `<HIGH-LEVEL MODEL>` (chosen by the user per session)**. The user may override any of
  these per session.
- `/orchestrate` and `/orchestrate-git`: always show the task breakdown table
  (task, agent, model ID, file ownership) at the plan gate before approval.
