# forestPad landing decision — 2026-12-16

**Hold all three tips.** This is preparation only. Keep the protected
`/home/marcello/Documents/interactive_ddsp` checkout on
`feature/forestpad-quarantine-implementation` at BASE. No landing, ref
advance, merge or push is authorized. A lack of observed collisions is
only a reason to consider a candidate for separate review.

## What to review

| Local pin | Commit | Commits beyond BASE | Full BASE-to-tip delta | Staged / untracked / ignored overlaps |
|---|---|---:|---|---|
| BASE | `18489aca707f7a3ae0b4c25a455601597cfe32e1` | 0 | — | — |
| `orch/forestpad-nextstage` | `b0ff670ef72ea4287fbb12879d3415085a29c865` | 9 | 4 additions | 0 / 0 / 0 |
| `orch/forestpad-pipeline` | `ba2a1d66aeb11e1e499b9f62d4cd77f7a9049eb4` | 18 | 13 additions | 0 / 0 / 0 |
| `orch/forestpad-inventory-recovery` | `a568d126c9664ab1e0713a44b14e5ee2e4d82afb` | 86 | 153 additions, 2 deletions | 11 / 2 / 0 |

BASE is the sole pairwise merge base. The tips diverge; none includes
another. No pair shares a changed leaf or file/ancestor conflict. That
does not establish functional independence or compatibility.

* Review **nextstage** first for comparison work: three documents under
  `docs/forestpad-next/` and `tests/forestpad_next/test_comparison_fixtures.py`.
  Reconcile the earlier landing assessment with this three-tip snapshot.
* Consider **pipeline** separately if investigation tooling is needed:
  six documents, four script/source files and three tests. Review execution
  requirements and dependencies before selecting any tooling.
* **Exclude wholesale recovery.** The six commits after `c66e5bb` show
  just two added documents and one modified stability test. The full range
  touches 101 third-party paths, 25 docs, 11 scripts, nine tests, five
  results, three archive paths and `pytest.ini`. Require an owner decision
  for each proposed item, including inherited dependencies and deletions.

For any later proposal, record source commit, mode, object ID, destination,
dependencies, rationale and validation per item. Recompute the actual
combined delta against the intended destination, including any offline work.
Do not treat these historical counts as clearance for a new tree.

## Protected checkout collision ledger

All 11 staged changes collide with recovery. The comparison is between
index and candidate tree entries; working bytes were not compared.

| State relative to BASE | Recovery outcome | Paths |
|---|---|---|
| Staged additions (8) | Different blob, same mode | `archive/forestpad-unverified/README.md`, `archive/forestpad-unverified/test_forestpad_crash.py.disabled`, `docs/FORESTPAD_QUARANTINE_REPORT.md`, `scripts/forestpad_stability/__init__.py`, `scripts/forestpad_stability/run_harness.py`, `scripts/forestpad_stability/stability_probe.scd`, `scripts/forestpad_stability/verify_wav.py`, `tests/test_forestpad_stability.py` |
| Staged addition (1) | Same mode and blob | `archive/forestpad-unverified/test_forestpad_dropout.py.disabled` |
| Staged deletions (2) | Also absent | `tests/test_forestpad_crash.py`, `tests/test_forestpad_dropout.py` |
| Untracked regular files (2) | Incoming additions; local contents unknown | `docs/COLLABORATOR_GUIDE.md`, `tests/test_characterize_capture.py` |

Even the three matching outcomes would lose their staged meaning against
recovery HEAD. Preserve both untracked files in place. The other 142
recovery additions and all 17 nextstage/pipeline additions had no existing
leaf. Existing ancestors were directories. No ignored leaf, obstructing
prefix or unmerged index entry was observed.

### Evidence and limits

Local metadata only. Use `git --no-optional-locks -c core.fsmonitor=false`
for protected queries. Resolve refs and worktree identity, then:

1. Check `merge-base --all A B` and `rev-list --parents BASE..TIP`.
   Compare every parent/child edge, including all merge parents, with
   `diff-tree -r -z --no-renames --name-only PARENT CHILD`. Each range's
   path union equalled its endpoint path set. Count endpoints with
   `diff-tree -r -z --no-renames --raw BASE TIP`; all additions were `100644`.
2. Compare `diff-index --cached --no-renames --raw BASE` and the corresponding
   TIP comparison on staged paths. Cross-check `ls-files -z`, `ls-files -u -z`,
   `ls-files -o -z --exclude-standard` and `ls-files -oi -z --exclude-standard`
   (64 untracked, 35,491 ignored entries observed). Compare NUL-delimited
   names for equality and component prefixes both ways. Check ancestors
   and leaves with `lstat`, stopping at missing or obstructing components;
   include dangling links and directories even when Git omits them.

These observations were separate, not atomic. They do not prove absence
of unstaged edits, filesystem aliases, races or content transformations.
No protected payloads were inspected. Keep held-out 007, 014, 020, 830737,
V9 keys/answers, audio and private material closed, including to hashing,
filters and test discovery.

## Conditions for a separate, future decision

1. **Isolate.** Require explicit scope and owner approval first. Review
   only approved objects in independent external storage with its own refs,
   index and object database. A linked worktree shares repository state.
   Never source candidate files from the protected checkout. Check hooks,
   effective attributes and config for clean/smudge/process filters, LFS,
   encoding, ident and EOL conversion before materialization. Unknown
   transformations or external access block the operation. Blob equality
   and filtered diffs cannot certify on-disk bytes.
2. **Preserve before any transition.** Require an owner-controlled writer
   freeze across preflight, operation and postflight. Git's index lock or
   an atomic ref update does not cover the working tree. Require an
   independently verified, access-controlled external snapshot and a
   successful restore rehearsal into a fresh isolated location. Include
   refs, required objects (including staged-only blobs), index and backing
   files, working files, untracked and ignored material. A patch or bundle
   alone is insufficient. Require owner-provided evidence for restricted
   material; if complete verification is unavailable, stop.
3. **Compare before and after under the same freeze.** Record checkout
   identity, symbolic HEAD and OID, actual candidate manifest and collision
   ledger. Capture index paths, stages, modes, OIDs and flags (including
   intent-to-add, skip-worktree and assume-unchanged), plus the staged delta
   relative to HEAD and partial staging. Require identical pre-existing
   staging semantics, not just an unchanged index checksum. Independently
   compare raw-byte digests for every pre-existing regular file, link
   targets, types, permissions, hard-link relationships and expected
   absences, including staged deletions. Account for all new paths and
   verify their bytes and modes against the approved manifest. Repeat
   ancestor, alias and ignored-path checks. For external review the
   protected checkout must show zero change.
4. **Fail closed.** On drift, a partial operation, unresolved collision or
   missing evidence, stop and retain both states. Reconstruct only in a
   new external location, verify against the preflight manifest and hand
   off discrepancies to the owner. Never restore over live files, stash,
   reset, clean, switch, merge, restage or move the protected ref. No
   backup, restore rehearsal or transition is claimed here.
