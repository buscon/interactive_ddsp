# forestPad Phase 4: controller and sustained-touch protocols

Status: planning and read-only investigation. This plan authorizes no live
JACK, audio, playback, physical capture, training, code or control changes.
The Phase 3 baseline is `90b2f0ca6cde20e03847e713efd42ed192eaa863`.

## Objective

Prepare independently reviewed candidate protocols for physical-controller
validation and a matched original-versus-model sustained-touch comparison.
Do not assume hardware is connected, invent acceptance thresholds, or infer
the cause of Marcello's reported limited modulation after about three seconds.

## Tasks, models and ownership

| # | Task | Agent and model | File ownership |
|---|---|---|---|
| 1 | Save and independently review phase plan | Project leader `openai/gpt-6.1-terra`; reviewer Gemini Neon | `docs/FORESTPAD_PHASE4_PLAN.md` |
| 2 | Inspect physical-controller and OSC evidence | SAIA `saia/qwen3-coder-next` | None; read-only |
| 3 | Inspect original sustained-touch behavior and model interface | `ollama-local/qwen3-coder-30b-orpheus` | None; read-only |
| 4 | Verify findings and protocol plans against raw evidence | Gemini Neon, Herdr | None; read-only |
| 5 | Write protocol designs | SAIA `saia/qwen3-coder-next` | `docs/FORESTPAD_PHASE4_DESIGN.md` |
| 6 | Write results; independently review | `ollama-local/qwen3-coder-30b-orpheus`; reviewer Gemini Neon | `docs/FORESTPAD_PHASE4_RESULTS.md` for writer only |

Prefer local and SAIA; check runtime and quota availability before each
dispatch. Stop and ask if unavailable; never silently substitute Claude.
Claude requires explicit user approval. Investigators must not run pytest,
execute code that writes caches, edit files, or invoke live tools. Supply exact
file allowlists and require file-and-line citations. Check ignored and regular
worktree status after their work.

## Design tracks

1. **Physical-controller validation:** examine existing Sentire and OSC
   documentation and recording evidence. Propose control mapping, clock-domain
   alignment and explicit synchronization, unaltered recording, monitoring,
   safe output extraction, archive provenance, and fail-closed stop and cleanup
   conditions. Do not add touch/proximity coupling checks or frame the
   relationship as a problem.
2. **Sustained-touch comparison:** inspect original forestPad implementation
   and model input/export interface read-only. Propose a matched trajectory,
   alignment, independent listening and candidate modulation measurements.
   Clearly separate evidence, unknowns and future hypotheses; no causal claim.

Do not play raw five-channel captures with unscaled control channels. Future
live sessions need a separately reviewed session-specific plan and explicit
user authorization. Harness instrumentation changes, 200-cycle and ten-minute
tests are separate future projects, not execution tasks in this phase.

## Git, review and gates

- Protected BASE is `feature/forestpad-quarantine-implementation` at
  `18489aca707f7a3ae0b4c25a455601597cfe32e1`, index tree
  `eacc2be3b967baa99ee8d0b46c695d477e2ae70c`. Preserve the accidental
  untracked `tests/test_characterize_capture.py`, SHA-256
  `6dc712e5315a3565c2bdd092b2f3a23281832f477798d20fe7fe8fbee861cf77`.
- Integration branch `orch/forestpad-phase4` is isolated at
  `/tmp/opencode/forestpad-phase4-integration`, with the Phase 3 baseline merged.
  Sibling writer branches avoid Git ref collisions:
  `orch/forestpad-phase4-w/1-plan`, `/2-design`, `/3-results`, with respective
  worktrees `/tmp/opencode/forestpad-phase4-plan`, `-design`, and `-results`.
- Review each committed writer diff independently with Gemini and obtain
  explicit user proof approval before its local merge. Create the design from
  the approved plan merge and the results from the approved design merge.
  Use explicit paths for staging; no pushes, PRs or merges into BASE.
- Stop and ask Marcello before assuming or investigating any new apparent
  contradiction. Record outcomes, delegation, limitations and issues at the
  end of the phase.
