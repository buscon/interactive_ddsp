# forestPad Phase 3: results and handoff

Status: investigation and design documented; this results branch awaits its
own proof approval and local integration. No physical-controller validation
or 200-cycle or ten-minute stability test was performed.

## Provenance and approvals

- Phase 3 plan: `8075d7b4604004fd52a4b06b3d6e749b92b835a2`.
- Integration baseline containing prior reviewed work:
  `848a8fd20f0a0ac79c01403be177a78ca7b6f331`.
- Design writer commit: `3007fe0c36e1b4b088233b179d5387b75339fd57`.
  Marcello approved its merge; the independently verified local merge is
  `f535252fedeca1d09a1221d5c3cc5d9a40c126bc`.
- Model used in the diagnostics:
  `/home/marcello/Documents/polyddsp-runs/export/forestPad.ts`, SHA-256
  `2d61e6704596a864a5505173cbfb8fdbdbd8afc5c410d31cbf199125ec3bdcf0`.
  An exact lineage to a particular training checkpoint is not established.
- Detailed evidence, format distinctions and future tracks are in
  `FORESTPAD_PHASE3_DESIGN.md`. Phase 2's 211 offline tests and prior archive
  analysis are documented in `FORESTPAD_PHASE2_RESULTS.md`.

## Diagnostic outcomes

Each live synthetic test had a separately reviewed plan and user authorization.
All returned exit 2, **INCONCLUSIVE**, with runtime PASS disabled.

- Two-cycle diagnostic:
  `/home/marcello/Documents/polyddsp-runs/forestpad-phase3-diag-20261214/`.
  Independent review confirmed two marker steps, finite capture, clean
  completion and 10/10 archive checksums.
- Original 30-second continuous diagnostic:
  `/home/marcello/Documents/polyddsp-runs/forestpad-phase3-cont30-20261214/`.
  Independent review confirmed the mono listening extraction, clean
  completion and 11/11 archive checksums. The separate control plot is at
  `/home/marcello/Documents/polyddsp-runs/forestpad-phase3-cont30-controls-20261214/`.
- Corrected 30-second ramp/touch fixture:
  `/home/marcello/Documents/polyddsp-runs/forestpad-phase3-ramp30-20261214/`.
  The isolated, user-requested fixture and its source diff are archived.
  Independent review found zero mismatches between the specified threshold
  and gate over 1,441,024 frames; the 16 archive checksums passed after
  recording listening feedback. This one-off check does not alter historical
  controls or authorize general coupling checks.

These are synthetic observations, not physical-controller validation or a
stability verdict. The observer is best effort; RSS maximum and sample count
cannot establish leak freedom. Do not play the raw five-channel capture: it
includes unscaled controls. Use the extracted mono listening file at low volume.

## Listening, formats and open issues

- Marcello (2026-12-14): the corrected sound was very good and very close to
  the original. He expected modulation after approximately three seconds of
  sustained touch but heard very little. Important but non-blocking; root
  cause uninvestigated. A future original-versus-model comparison needs a
  separately reviewed plan.
- Verified source takes are 13-channel 48 kHz float AIFF; the associated loader
  derives mono 48 kHz float32 targets. Model output is mono float32 at 48 kHz;
  checked offline validation WAVs are PCM-16, while the corrected mono
  listening WAV is PCM-24. Suggested collaborator interchange is mono 48 kHz
  float32 WAV, **not** a direct input to the existing 13-channel AIFF/JSON
  loader. This supersedes the earlier tentative PCM-16 interchange choice.
- Logseq project and forestPad pages and the 2026-12-14 journal were updated;
  Gemini independently reviewed the entries and the archived listening feedback.
- Further work requires separate reviewed plans for physical-controller
  capture, instrumentation improvements, and calibrated long-duration
  tests. Explicit user authorization is required for each live session.

## Delegation and incident record

| Task | Agent | Model | Outcome |
|---|---|---|---|
| Planning, coordination, design and results | Project leader | OpenAI GPT-6.1 Terra | Design approved and locally merged; results awaiting proof gate. |
| Controller evidence | Read-only investigator | SAIA `saia/qwen3-coder-next` | Evidence reviewed; missing-file claims corrected against actual checkout and Git history. |
| Instrumentation investigation | Read-only investigator | `ollama-local/qwen3-coder-30b-orpheus` | Drifted off-task and ran pytest, creating ignored caches; output was discarded. Exact test counts cannot be verified. |
| Independent plans, evidence, diagnostics and design | Herdr reviewer | Gemini Neon | Independently checked raw artifacts and numerical results; completed the instrumentation audit. |
| Training and generation formats | Read-only investigator | Agent model not recorded in this results document | Findings independently checked by Gemini against source and file headers; checkpoint lineage remains uncertain. |

The off-task pytest surfaced a pre-existing, documented legacy `engine_ddsp`
import issue unrelated to Phase 3. It was not fixed. Ignored pytest and Python
caches were created in the integration worktree; they are not project outputs.

## Protected state and handoff

BASE is `feature/forestpad-quarantine-implementation` at
`18489aca707f7a3ae0b4c25a455601597cfe32e1`. Its protected index tree is
`eacc2be3b967baa99ee8d0b46c695d477e2ae70c`. The accidental untracked BASE file
`tests/test_characterize_capture.py` remains untouched, SHA-256
`6dc712e5315a3565c2bdd092b2f3a23281832f477798d20fe7fe8fbee861cf77`;
cleanup requires separate user approval. Work is local only: no push, PR or
merge into BASE is authorized.
