# Phase 4 Results Record: forestPad

## Overview
Phase 4 is planning and read-only investigation. No live testing, playback, code changes, training, or physical-controller capture occurred in this phase. Previous Phase 3 synthetic diagnostics remain inconclusive, not physical-controller or stability validation. The results record awaits independent review and user proof approval.

## Approved Documents
- Plan: docs/FORESTPAD_PHASE4_PLAN.md
- Design: docs/FORESTPAD_PHASE4_DESIGN.md

## Key Findings
- Marcello clarified that expected sustained-touch modulation after ~3 seconds is handled internally by each Sentire sound environment, not by an OSC stream. The investigator's alleged contradiction was not a contradiction.
- Marcello heard little of that modulation in the generated output; the cause remains uninvestigated. Further comparison and solution investigation are deferred and nonblocking, not proven impossible.
- The original source includes an internal touch timer; the model export accepts frequency, raw sensor and gate, with no separate timer input. The loader includes a recorded timer channel and reconstructs frontend history. No physical-controller capture has been established.
- Source references include:
  - `/home/marcello/sentire/Sounds/02_forestPad.scd`
  - `/home/marcello/Documents/polyddsp-fork-wt-export/polyddsp/export/nnar.py`
  - `polyddsp/data_v7.py`
  - `/home/marcello/Documents/interactive_ddsp/tests/record_osc.py` (generic logger; no evidence of physical capture)

## Task & Model Assignments
| Task | Assignment and outcome |
|---|---|
| Plan | OpenAI GPT-6.1 Terra wrote the plan; Gemini Neon reviewed it; Marcello approved it. |
| Physical-controller evidence | SAIA `saia/qwen3-coder-next`, read-only; findings independently reviewed by Gemini Neon. |
| Sustained-touch source inspection | Local `ollama-local/qwen3-coder-30b-orpheus`, read-only; its alleged contradiction was clarified by Marcello and source evidence reviewed by Gemini Neon. |
| Design | SAIA `saia/qwen3-coder-next` drafted and revised; Gemini Neon rejected draft `7f9c903b6094c8f4d38bd35a6fa1e480046fec3d` for repeated safety and factual defects. OpenAI GPT-6.1 Terra rewrote it at `bf710c960ca68023bb9b4a5fcf5da50b5899cc07`; Gemini Neon reviewed the rewrite and Marcello approved it. |
| Results | Local Ollama `qwen3-coder:30b` generated an initial draft; OpenAI GPT-6.1 Terra reviewed and corrected it. Independent review and user approval are pending. |

The rejected design introduced excluded control checks, unsafe shared-JACK cleanup, an insufficient audio-only marker for independent clocks, and unsupported or incorrect claims. It was never used to run a session. The approved rewrite is design-only.

The original plan's model preference is superseded: Marcello directed **no SAIA for future tasks**, local models first and OpenAI if unsuitable; Claude requires explicit prior approval.

## Merge History
- Design locally merged at 7918850ddd0cfbf6303f59b0ada91849cf2c470e
- Plan commit: 406b675d04e7c3a84ef3cb1f3d5d843011c5ca6b
- Plan merge: 728aa6cd3caf90dd422c47a542fe4c8980cd9cae
- Phase 3 baseline: 90b2f0ca6cde20e03847e713efd42ed192eaa863

## Limitations & Pending Steps
- Physical-controller validation, matched sustained-touch comparison, 200-cycle testing and the ten-minute soak were not conducted. Each future live activity requires a separately reviewed plan and explicit authorization.
- If independent clocks are used, alignment requires a common synchronization event visible in both audio and OSC streams, with uncertainty assessed.
- Never start, stop or reconfigure the shared JACK server for a future test; clean up only session-owned processes.
- No raw five-channel control playback.
- Local-only workflow; no pushes, PRs, or protected branch merges.
- Protected base at `feature/forestpad-quarantine-implementation` (18489aca707f7a3ae0b4c25a455601597cfe32e1)
- Preserve untracked test: `tests/test_characterize_capture.py`
- Preserve recorded controls unchanged; do not add touch/proximity relationship checks.

## Review Gates
- Pending independent review and user proof before merge
- This results branch needs independent high-level review and explicit user proof approval before its local merge. Approval of the design does not authorize live work.
