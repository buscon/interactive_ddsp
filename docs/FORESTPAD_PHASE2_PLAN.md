# forestPad Phase 2 plan

Status: in progress. This plan records the approved work retrospectively; Phase 2
began before this record was requested.

## Goal and starting point

Assess existing forestPad stability evidence offline, develop a reviewed
calibration design, and implement only justified offline changes. The
calibration protocol is locally integrated in `orch/forestpad-phase2` at
`09a9eb2`. Use the preserved harness on `orch/forestpad-preserve` (`d115546`);
the user confirmed this choice. Preserve the starting checkout and its index.

## Tasks and assigned models

| Task | Model | Ownership and output |
|---|---|---|
| Coordinate and integrate | GPT-6.1 Terra (`openai/gpt-6.1-terra`) | Orchestration and local integration |
| Recalculate existing capture measurements | Qwen3.5 397B (`saia/qwen3.5-397b-a17b`) | Read-only archive analysis |
| Independently verify measurements | Gemini Neon (Herdr `t15`) | Read-only raw-artifact review |
| Design remaining calibration work | GLM 5.3 (`saia/glm-5.3`) | Design only |
| Review design before implementation | Gemini Neon (Herdr `t15`) | Independent high-level plan review |
| Implement reviewed offline changes, if warranted | Qwen3 Coder Next (`saia/qwen3-coder-next`) | Files to be specified in reviewed design |
| Write and run offline tests, if warranted | Qwen3 Coder 30B (`ollama-local/qwen3-coder-30b-orpheus`) | Test files to be specified in reviewed design |
| Review results and integration | Gemini Neon (Herdr `t15`) | Raw results, diff, and integration review |
| Consolidate and hand off | GPT-6.1 Terra (`openai/gpt-6.1-terra`) | Phase outcome record and handoff |

Check model availability and SAIA quota before dispatch, and verify `t15` with
`hc ls`. Prioritize local and SAIA models. Mistral is a fallback only if
needed; Claude requires explicit user approval.

## Safeguards and gates

- If an apparent contradiction arises, ask the user before assuming or
  investigating it further.
- Preserve historical recordings and controls. Touch/proximity is not being
  treated as a problem; no coupling check is planned.
- Review the design with Gemini Neon before changing a harness or verifier.
- One capture does not establish a stability pass or acceptance thresholds.
  The existing monitored result remains INCONCLUSIVE.
- No live JACK, playback, training, physical-controller session, 200-cycle test,
  or ten-minute soak under this plan. Live work needs separate review and user
  authorization.
- Commit completed tasks to their local worktree branches. Verify results and
  integration independently. No push, PR, or merge into the dirty starting
  checkout.

## Completion record

At the end of Phase 2, save a separate results record with completed tasks,
model assignments, commit IDs, raw evidence and tests, outcomes, limitations,
possible issues, and any user decisions still required. Have a high-level
model review results against the raw artifacts.
