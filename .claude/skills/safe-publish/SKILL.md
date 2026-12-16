---
name: safe-publish
description: Use before committing, pushing or merging work in interactive_ddsp or its vendored PolyDDSP.
---

# Safe publish

## Remote map
- Publish target: `https://github.com/buscon/interactive_ddsp.git` (`main`).
- `origin` of the checkout is a local path; do not push to it.
- The PolyDDSP checkout's `origin` is `TeeJayBaker/PolyDDSP`; never push there.
  Approved PolyDDSP changes are copied into `third_party/polyddsp` with an
  updated `VENDORED_FROM.md`.
- The checkout is often dirty and local `main` can be stale. Do not switch or
  clean it. Fetch GitHub `main` and use a separate worktree.

## Steps
1. `git ls-remote <url> refs/heads/main` and record the live SHA.
2. New worktree and branch from that SHA; copy or cherry-pick only the
   intended files.
3. Audit `<base>..HEAD`: file list, blob sizes, no audio, plots, model
   checkpoints, original or private Sentire `.scd` patches, or secrets;
   verify a byte-for-byte match with the approved source commits and run
   `git diff --check`. Legitimate public `.scd` code is not categorically
   excluded.
4. Run relevant tests and report scoped runs as scoped. The 13 collection
   errors recorded on 2026-12-15 are a historical baseline, not a current result.
5. Get independent high-level model review of the plan before acting and of
   results against raw artifacts before acting on them. Claude requires explicit
   user approval. Obtain user approval before any push or merge.
6. Only after approval and the outgoing-range audit, push the feature branch
   (non-force), then fast-forward `main` and push if separately approved.
7. Verify with `git ls-remote`, confirm the protected checkout's HEAD and
   `git write-tree` are unchanged. Remove a temporary worktree only after
   verifying its ownership and clean status (including untracked files); if
   either is uncertain, leave it in place and report it. Never force removal.

## Documentation
State limits next to results: sample size, zero-shot or not, unvalidated
safeguards, held-out status, and deployment status.
