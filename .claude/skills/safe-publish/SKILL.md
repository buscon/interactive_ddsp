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
3. Audit `<base>..HEAD`: file list, blob sizes, no `.wav/.aiff/.png/.pt/.pth/
   .scd`, no secrets, byte-for-byte match with the approved source commits,
   `git diff --check`.
4. Run the scoped tests. Report scoped runs as scoped; the full suite has
   13 pre-existing collection errors.
5. Get independent review of the plan and of the results.
6. Push the feature branch (non-force), then fast-forward `main` and push
   with `AUDITED_PUSH=1` in the command.
7. Verify with `git ls-remote`, confirm the protected checkout's HEAD and
   `git write-tree` are unchanged, then remove the temporary worktrees.

## Documentation
State limits next to results: sample size, zero-shot or not, unvalidated
safeguards, held-out status, and deployment status.
