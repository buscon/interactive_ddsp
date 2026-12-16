# harmonicSwarm validation execution planning: phase plan

Status: planning and read-only schema/tooling inspection only. No dataset
audio access, code execution, implementation, tests, validation, training,
playback or live operations are authorized by this phase plan.

## Goal and assignments

Prepare an actionable, independently reviewed execution plan for validating
harmonicSwarm train/validation data, consistent with the previously approved
`docs/HARMONICSWARM_DATA_VALIDATION_PLAN.md`.

| Task | Agent / model | Ownership | Gate |
|---|---|---|---|
| 1. Save phase plan | Project leader / `openai/gpt-6.1-terra` | This document on isolated branch | Neon review and user proof before merge |
| 2. Inspect schemas and tooling | OpenAI investigator | Read-only, no owned files | Neon checks raw evidence |
| 3. Prepare execution and possible implementation specification | Project leader / `openai/gpt-6.1-terra` | `docs/HARMONICSWARM_VALIDATION_EXECUTION_PLAN.md`, separate branch | Neon review and user proof before merge |
| 4. Record phase outcomes | Project leader / `openai/gpt-6.1-terra` | `docs/HARMONICSWARM_VALIDATION_PHASE_RESULTS.md`, separate branch | Neon review and user proof before merge |
| Future programming if needed | Hydrogen / Herdr `t12` | Exact repo, branch and files in separately approved plan | Separate authorization, review and proof before merge |

Neon / Herdr `t15` independently reviews plans and raw results. No SAIA or
local GPU inference; Claude only with explicit user approval. Verify Herdr
availability before dispatch and include a callback.

## Investigation boundaries

Read only source files, split manifest, and non-test sidecar schemas. Identify
train and validation labels from the manifest before opening sidecars. Do not
open test takes 007/014/020, held-out `830737` content, or any AIFF; inspect
only test split names/counts for exclusion. No project-code execution, imports,
tests, cache writes or changes to datasets or polyddsp worktrees. Stop and ask
Marcello before assuming or investigating a new apparent contradiction.
Preserve existing controls, with no touch/proximity relationship checks.

Investigate actual loader and available tools, split schema, exact metadata
keys, provenance, resource estimates and feasibility of fail-closed selection.
Do not assume a historical validator exists or is safe. If new tooling is
necessary, specify a standalone CPU-streaming validator with bounded memory,
source-preserving pre-open held-out exclusions, synthetic offline tests and
independent verification. Its implementation and tests require their own
reviewed plan and explicit authorization; real data access requires a further
independent review and explicit authorization.

Keep all branches local. The protected starting checkout and its staged,
modified, untracked and ignored files must remain untouched. Every writer uses
an isolated worktree; each merge requires independent review and separate
user proof approval. Never start, stop or reconfigure shared JACK, and never
play raw multichannel control captures. Record results, uncertainties and
remaining gates at phase end.
