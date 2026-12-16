# Prompting guide for interactive_ddsp

How to ask an AI agent for work on this project, and what the repository's
rules and optional skills describe. It is based on the forestPad,
harmonicSwarm and mossAndMist work of November–December 2026.

## 1. Why this exists

Most corrections in this project were not about code. They were about
claims that sounded settled and were not:

| What was reported | What it turned out to be |
|---|---|
| "Training completed" | The run had crashed (V8 RMS mask) |
| "Tests pass" | A scoped subset passed; a full-suite run had 13 collection errors on 2026-12-15, not necessarily today |
| "Capture the exact 0→1 sweep" | Conflicted with the sample-exact touch/proximity rule; nothing was captured |
| "Push the branch" | `origin` is a local path, and the PolyDDSP checkout's `origin` is someone else's repository |
| "Switch to main" | The checkout is dirty, and local `main` was behind GitHub `main` |

A good prompt makes the evidence status, the limits and the stopping
conditions explicit, so the agent does not have to guess them.

## 2. Prompt template

```
GOAL        One sentence: what should exist or be decided afterwards.
EVIDENCE    What is already established (files, commits, metrics) and what is
            only a claim. Name the artifacts to trust.
SCOPE       What may be touched. What must not be (paths, branches, remotes).
CONSTRAINTS Standing rules that apply (see section 5), plus any new ones.
SUCCESS     Observable criteria: counts, durations, thresholds, tests.
REPORT      Verified / unverified / blocked, separately. Paths in full.
APPROVAL    What needs my go-ahead first (push, merge, new model, capture).
```

Short tasks can drop sections, but keep GOAL, SCOPE and APPROVAL.

## 3. Examples from this project

**Listening deliverable**

Weak: "Give me some examples of the model."

Better: "Render three ~20 s files, each with a same-basename control plot.
Each file contains all three phases: three touches in 0–5 s, a proximity sweep
0→1 in 5–10 s, and sustained touch in 10–20 s. Present the files in chat.
Do not commit audio or plots."

**Matched original/model comparison**

Weak: "Compare the original with the model."

Better: "Same controls and shared gain for original and model, at least 20 s of
sustained touch, one factor changed per file. State the hold length, the gain
and the seed, and say whether baselines are sample-identical."

**Publication**

Weak: "Push it."

Better: "Publish only the moss code and documentation to
`buscon/interactive_ddsp`. Build a clean branch from the live GitHub `main`
in a separate worktree, audit the outgoing range for audio, checkpoints,
private `.scd` and secrets. Ask for approval before pushing the feature branch,
and separately before merging or fast-forwarding and pushing `main`. Never push
to `TeeJayBaker/PolyDDSP` or the local `origin`."

**Investigation versus fix**

Weak: "Fix forestPad's sustained-touch modulation."

Better: "Investigate forestPad separately from moss; do not assume the same
cause or remedy. Report findings before changing code or controls."

## 4. Habits that worked

1. **Plan before edits**, including a table of tasks, owners and files. Ask
   for the plan explicitly when the change is large.
2. **Independent verification**: results are checked against raw artifacts
   (`train_log.csv`, `metrics.json`, checksums, git state), not against a
   summary. See the review gate in `AGENTS.md`.
3. **Work in a separate worktree** when the main checkout is dirty.
4. **Blocked is a valid outcome.** When a request conflicts with a rule, the
   agent stops and says so rather than adjusting silently.
5. **Record your verdict verbatim** in the experiment report, together with
   its limits (single example, zero-shot, unvalidated safeguard).
6. **One decision per question** when approval is needed, with a recommended
   default.

## 5. Standing constraints

Also in `AGENTS.md`. These are instructions, not a security boundary or an
automatic enforcement guarantee.

- Held-out takes `007`, `014`, `020` and `830737` stay unopened unless
  separately authorised.
- Never play raw multichannel control captures (e.g. `*_13ch.aiff`).
- Do not start, stop or reconfigure the shared JACK server without explicit
  user authorisation.
- Do not commit audio, plots, model checkpoints or original Sentire `.scd`
  patches.
- Never push to `TeeJayBaker/PolyDDSP`; approved PolyDDSP changes go through
  the vendored snapshot in `third_party/polyddsp`.
- `origin` of this checkout is a local path. Use
  `https://github.com/buscon/interactive_ddsp.git` explicitly.
- Do not use force pushes. Audit the outgoing range before pushing `main`.
- For forestPad, touch implies proximity 1 throughout the touch; proximity
  without touch is valid. Verify this coupling in recorded controls. Preserve
  historical controls as recorded without judgment or silent alteration.
- Claude models need explicit approval.

## 6. Repository map

| Item | State to remember |
|---|---|
| Checkout `/home/marcello/Documents/interactive_ddsp` | Often dirty; do not switch branches or clean it without asking |
| `origin` | Local path, not GitHub |
| GitHub `main` | Source of truth; local `main` can be stale |
| PolyDDSP checkout | `origin` is upstream `TeeJayBaker/PolyDDSP`; never push |
| Full pytest | On 2026-12-15, a run had 13 collection errors; check current status and report scoped runs as scoped |

## 7. Repository tooling

- **Rules**: `AGENTS.md`.
- **Skills** (`.claude/skills/`): `listening-deliverable`, `safe-publish`,
  `experiment-report`, `capture-safety`. These are guidance, not enforcement;
  whether a client discovers or uses them depends on its configuration.
- **Hooks**: no project guard hook is provided. Future hooks could provide
  defense in depth after independent design and testing, but cannot replace
  approval, manual verification, or a security boundary.
- **Clients**: Claude Code hooks and settings are not OpenCode hooks. Do not
  assume a Claude-specific configuration protects OpenCode; check the actual
  client's configuration and permissions.

## 8. Checklist before sending a prompt

- [ ] Is the goal one sentence?
- [ ] Do I say which artifacts to trust and which statements are unverified?
- [ ] Are the paths, branches and remotes in scope named?
- [ ] Are success criteria observable (counts, durations, thresholds)?
- [ ] Have I said what needs approval before it happens?
- [ ] Do I want a plan first?
