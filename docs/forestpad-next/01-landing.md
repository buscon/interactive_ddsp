# forestPad landing assessment — 2026-12-16

**Hold both candidates. No merge or fast-forward is authorized by this plan.**
The protected checkout is `/home/marcello/Documents/interactive_ddsp`,
`feature/forestpad-quarantine-implementation` at `18489ac`. Leave its branch,
index and working files in place. A clean integration elsewhere would not
clear this checkout for landing.

## What would land

Local history shows `18489ac` is the merge base of the two tips and an
ancestor of each. Counts are net path changes from that commit, with rename
detection off so that both ends of a move count.

| Candidate | Commits ahead | Net change | Protected overlap |
|---|---:|---|---|
| `orch/forestpad-inventory-recovery` at `a568d12` | 86 | 153 additions, 2 deletions | 11 staged, 2 untracked |
| `orch/forestpad-pipeline` at `ba2a1d6` | 18 | 13 additions | None observed |

Recovery includes the public baseline `c66e5bb` (local ancestry checked;
remote state not queried). Its six subsequent commits add
`docs/COLLABORATOR_GUIDE.md` and `docs/FORESTPAD_CHECKOUT_INVENTORY_RESULTS.md`
and modify `tests/test_forestpad_stability.py`. Reviewing only that delta
misses the inherited quarantine changes, other projects and results files.
The baseline alone already overlaps all 11 staged paths and the untracked
characterization test. Pipeline adds six investigation documents, four
script/source files and three tests. The two net change sets have no shared
leaf or file/ancestor conflict; this says nothing about runtime compatibility.

## Recovery collision ledger

Nine staged additions and two staged deletions account for the entire
observed staged delta. Comparisons below use index mode and object ID versus
the candidate tree, **not** working-file contents.

| Protected state | Paths |
|---|---|
| Staged addition differs (8) | `archive/forestpad-unverified/README.md`, `archive/forestpad-unverified/test_forestpad_crash.py.disabled`, `docs/FORESTPAD_QUARANTINE_REPORT.md`, `scripts/forestpad_stability/__init__.py`, `scripts/forestpad_stability/run_harness.py`, `scripts/forestpad_stability/stability_probe.scd`, `scripts/forestpad_stability/verify_wav.py`, `tests/test_forestpad_stability.py` |
| Staged addition matches (1) | `archive/forestpad-unverified/test_forestpad_dropout.py.disabled` |
| Staged deletion, also absent at tip (2) | `tests/test_forestpad_crash.py`, `tests/test_forestpad_dropout.py` |
| Untracked regular file at incoming addition (2) | `docs/COLLABORATOR_GUIDE.md`, `tests/test_characterize_capture.py` |

Even the three matching outcomes would cease to represent the same staged
work relative to a new HEAD. The two untracked files have unknown contents;
neither is disposable. The other 142 recovery additions and all 13 pipeline
additions had no existing leaf. No ignored-only leaf, directory at a file
destination, symlink or non-directory ancestor was observed for either set.
Existing parent directories were ordinary directories.

## Evidence and limits

Read-only local checks used `git worktree list --porcelain`, `git rev-parse`,
`git merge-base`, `git rev-list --left-right --count A...B` and
`git diff-tree -r --no-renames --name-status A B`. For the protected index,
use `git --no-optional-locks -c core.fsmonitor=false -C <protected>` with
`ls-files --stage -z` and `diff-index --cached --no-renames -z --name-only <commit>`.
No unmerged entries were reported. Compare NUL-delimited `ls-tree -rz`
records against the base and index, checking component prefixes both ways.
For each changed path, `lstat` each component from the root, stopping at
the first missing component or obstruction. This includes ignored objects
and dangling links. Cross-check occupied untracked paths with `check-ignore`
and the changed paths with `ls-files -oz --ignored --exclude-standard -- <paths>`.

These are separate observations, not an atomic snapshot or a byte-preservation
test. No protected payloads were compared. No conclusion follows about
unstaged edits, unrelated ignored files, filter behavior or later writes.

## Conditions for a later decision

1. With separate approval, evaluate pinned commits in a clean, isolated
   integration environment with its own index, refs and storage. Start from
   the agreed base. Review pipeline independently and select recovery items
   individually, including inherited dependencies and deletions. Record each
   source, destination, owner decision and validation; defer unresolved items.
   Never populate that environment from protected working files.
2. Keep the protected checkout out of integration. No copying over files,
   stashing, cleaning, resetting, switching, restaging or moving its ref.
   Preserve HEAD-relative staging, modes, stages, flags, deletions and any
   partial staging independently of raw working bytes, links, untracked and
   ignored material. A patch or matching blob IDs cannot establish this:
   attributes, clean/smudge filters, LFS, encoding and line endings can
   transform bytes or trigger external access.
3. Before any separately authorized transition, require owner coordination
   to exclude concurrent writers throughout, explicit resolution of each
   overlap, and an approved independent preservation and recovery check.
   Revalidate refs, index semantics, raw-byte evidence and the full proposed
   path set including ancestors immediately before and after. Stop on drift,
   unknown transformations, aliases, obstructions, incomplete evidence or
   inability to exclude races. If verification would require restricted
   content, leave the checkout untouched and refer it to the owner.
