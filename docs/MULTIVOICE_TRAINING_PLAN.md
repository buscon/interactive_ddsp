# Multivoice Sentire: planning and read-only audit

Status: phase plan for review; no training or other execution is authorized.

## Goal and scope

Plan the extension of the forestPad multivoice work to whisperingCanopy,
harmonicSwarm and mossAndMist. Determine what already exists and what each
sound needs before proposing separate training runs. Physical-controller
validation can follow later. Explore a future matched sustained-touch
comparison for each sound; do not assume that forestPad's mechanism or the
user's experience generalizes to other environments.

## Assignments and ownership

| Task | Agent/model | Ownership | Gate |
|---|---|---|---|
| 1. Save phase plan | OpenAI GPT-6.1 Terra | This file, isolated writer branch | Neon review and user proof approval before local merge |
| 2. Audit existing branches, worktrees, code and configs | OpenAI investigator | Read-only, no owned files | Neon checks raw evidence |
| 3. Audit dataset inventory, existing runs and per-sound Sentire sources | OpenAI investigator | Read-only, no owned files | Neon checks raw evidence |
| 4. Independently review audit evidence | Neon, Herdr t15 | Read-only | Blocks design |
| 5. Document per-sound readiness and future execution designs | OpenAI GPT-6.1 Terra | `docs/MULTIVOICE_TRAINING_DESIGN.md`, separate writer branch | Neon review and user proof approval before local merge |
| 6. Record outcomes, assignments, issues and next gates | OpenAI GPT-6.1 Terra | `docs/MULTIVOICE_TRAINING_RESULTS.md`, separate writer branch | Neon review and user proof approval before local merge |

Hydrogen, Herdr t12, is reserved for suitable future programming tasks, not
dispatched during this read-only audit. Any such task requires a separately
reviewed plan, explicit user authorization, and exact repository, branch and
file ownership. No SAIA or local GPU inference; no Claude without explicit
user approval. Verify Herdr availability before dispatch and include callbacks.

## Audit boundaries

- `interactive_ddsp` is the documentation repository. Its protected starting
  checkout and existing untracked and dirty files must remain untouched. Work
  only in isolated local worktrees; no push, PR or protected-branch merge.
- Multivoice implementation and configurations are in separate polyddsp
  worktrees. Inspect provenance, commits and dirty states without editing
  them. Inventory existing swarm and moss branches and artifacts before
  concluding that models are unavailable.
- Recordings under `~/sentire/Recordings` and runs under
  `~/Documents/polyddsp-runs` are inputs, not writer-owned files. Preserve
  partial files, especially moss `.part` files. No tests, imports that write
  caches, audio playback, model execution or dataset modifications.
- Preserve historical controls unchanged. Do not introduce checks or claims
  about relationships between touch and proximity.
- Protect held-out ID `830737` and takes labeled `test`: inspect split labels
  and counts only, not their content for audit or tuning. Verify applicable
  split provenance before treating this rule as complete.
- Stop and ask Marcello before assuming or investigating any new apparent
  contradiction.

## Readiness and future decisions

For each sound document dataset provenance, available complete pairs and
metadata, sound-specific source and configuration, split provenance, resource
needs, and remaining unknowns. Counts alone do not prove readiness. A future
readiness assessment must establish the actual loader requirements, including
13-channel 48 kHz float AIFF and JSON where applicable, stem residual
validation, verified train/validation separation and exclusion of partial
files from training. Any content-level verification that requires execution
needs its own reviewed and authorized plan; do not inspect held-out content.

If sufficient data and implementation are verified, propose training one
sound at a time; harmonicSwarm is a candidate first, not a commitment. Select
checkpoints using validation, retain logs and checkpoints, and reserve test
data for a separately approved final evaluation. Define failure criteria and
matched original/model listening, including sustained touch, before evaluation.
Do not infer the cause of forestPad's limited modulation or claim it impossible.

Recording, implementation changes, training, evaluation, export and live use
each require separately reviewed plans and explicit user authorization.
Independently verify future claims against raw logs, metrics and artifacts.
Never start, stop or reconfigure shared JACK; stop only session-owned
processes. Never play raw multichannel control captures.

The final phase results must distinguish established facts from proposals,
record task/model assignments and issues, and identify what Marcello must
approve next.
