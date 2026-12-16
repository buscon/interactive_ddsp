# forestPad Phase 3: controller and stability planning

Status: planning and read-only investigation only. Phase 2's integrated local
branch is frozen at `4359403eb98f7baec2e0bb31077ef78c374a83e1`.
No live operation, listening, code change to the harness, or training is
authorized by this plan.

## Goal

Prepare an evidence-based proposal for validating the physical controller and
calibrating future 200-cycle and ten-minute stability tests. Distinguish facts
from proposals and unknowns. Keep recorded controls unchanged; do not introduce
touch/proximity coupling checks or frame their relationship as a problem.

## Tasks, models, and ownership

| Task | Agent / model | Ownership and deliverable |
|---|---|---|
| 1. Save phase plan | Coordinator: GPT-6.1 Terra | This file on `orch/forestpad-phase3`; commit locally. |
| 2. Review phase plan | Gemini Neon, Herdr `t15` | Independent read-only review before dispatch. Discover current addresses with `echo $HC_TERMINAL_ID` and `hc ls --json`; do not assume availability. |
| 3. Controller evidence | SAIA `saia/qwen3-coder-next`, subject to runtime/quota | Read-only inspection of existing OSC/controller scripts, Sentire configuration, recording documentation, and their provenance; report observable versus missing physical evidence. No file ownership. |
| 4. Stability instrumentation | Local `ollama-local/qwen3-coder-30b-orpheus`, subject to runtime/quota | Read-only review of preserved harness and observer limits, especially RSS time-series and shared JACK graph sensitivity. No file ownership. |
| 5. Design synthesis | Coordinator: GPT-6.1 Terra | Draft a separately named Phase 3 design document in the isolated branch; commit completed work. Clearly label candidate criteria and unexecuted procedures. |
| 6. Independent review | Gemini Neon, Herdr `t15` | Inspect raw evidence and proposed design; require corrections before presenting a live plan. |
| 7. Record results | Coordinator: GPT-6.1 Terra | Commit phase outcomes, open issues, and next gates in a Phase 3 results document. |

Prefer local and SAIA models; use Mistral only if needed. No Claude model
without explicit user approval. If a nominated runtime or quota is unavailable,
stop and ask rather than silently changing providers.

## Read-only investigation

- Inspect applicable OSC and recording scripts, including `tests/record_osc.py`
  and `scripts/measure_alignment.py` if present, plus relevant setup documents
  and Sentire configuration. Identify which files and recordings actually
  support physical-controller observations; do not assume synthetic trajectories
  are physical data.
- Inspect the preserved harness and observer on this branch. Document what RSS
  metrics exist, what time-series evidence is absent, and the limitations of
  best-effort observation on a shared JACK graph.
- Identify what the existing offline characterization can and cannot establish.
  Do not convert a single observation into an acceptance threshold.

## Proposed live-session design, not authorization

The future proposal should specify a preflight, model identity verification
(expected SHA-256 prefix `2d61e670`, with full hash checked against the
documented artifact), native observer checks, existing default JACK settings
of 48 kHz / 256 frames, routing and process ownership, a durable archive,
and explicit stop/cleanup conditions. Never play the five-channel capture
directly: its frequency-control channel is unscaled. Define separate candidate
physical-controller, 200-cycle, and ten-minute procedures without implying
that any has been run or passed.

Before any live JACK/scsynth session, physical capture, or playback, obtain
an independent high-level plan review and explicit user authorization for
that particular session. Harness or verifier changes require their own
reviewed plan before implementation.

## Boundaries and stop conditions

- Stop and ask Marcello about any new apparent contradiction before assuming or
  investigating it.
- Never edit the protected starting checkout, its index, historical recordings,
  or controls; no push, PR, or merge to that checkout.
- Preserve the accidental untracked starting-checkout file
  `tests/test_characterize_capture.py` (SHA-256
  `6dc712e5315a3565c2bdd092b2f3a23281832f477798d20fe7fe8fbee861cf77`).
  Ask separately before cleanup; pytest there may discover it.
- The starting checkout index tree is
  `eacc2be3b967baa99ee8d0b46c695d477e2ae70c`; stop if unexpectedly changed.
- Submit this committed plan for Gemini Neon review before dispatching
  investigators. Record final results and unresolved issues in Git.
