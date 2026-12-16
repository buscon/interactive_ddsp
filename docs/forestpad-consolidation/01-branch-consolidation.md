# ForestPad local branch consolidation (read-only report)

Analysis base: `18489ac`. The report branch itself is based on `d543bb9` (the offline tip), so the working tree also contains the offline files. Documentation only. Nothing was merged, pushed, captured, or run. All data below comes from `git log`, `git diff --name-status`, `git rev-parse` and `git hash-object` (blob ids only). No V9 keys or answers, no held-out takes (007/014/020/830737), and no checkpoints were opened.

## 1. Branches

| Branch | Tip | Commits over base | Added paths |
|---|---|---|---|
| orch/forestpad-offline | d543bb9 | 9 | 4 docs (`docs/forestpad-offline/01..04`), 3 modules (`scripts/forestpad_offline/{alignment,comparison,events}.py`), 3 tests (`tests/forestpad_offline/`) |
| orch/forestpad-nextstage | b0ff670 | 9 | 3 docs (`docs/forestpad-next/01..03`), 1 test (`tests/forestpad_next/test_comparison_fixtures.py`) |
| orch/forestpad-investigation | cd5e041 | 9 | 3 docs (`docs/forestpad-investigation/01..03`), 2 scripts (`preflight.py`, `trajectory.py`), 2 tests |
| orch/forestpad-pipeline | ba2a1d6 | 18 | the investigation set plus `04-sandbox.md`, `05-matched-capture.md`, `06-synthetic-sandbox.md`, `sandbox/probe.c`, `sandbox/run.py`, `tests/forestpad_investigation/test_sandbox_synthetic.py` |
| orch/forestpad-inventory-recovery | a568d12 | 86 | 153 paths (details below) |

`inventory-recovery` is the large branch. Its additions fall into these groups:
- 2 renames: the crash and dropout tests moved to `archive/forestpad-unverified/*.disabled`, plus that directory's README.
- Docs: `docs/FORESTPAD_*` (calibration, characterization spec, phase 2 plan and results, phase 3 and 4 plan, design and results, quarantine report, inventory results), `HARMONICSWARM_*`, `MULTIVOICE_*`, `COLLABORATOR_GUIDE.md`, `docs/moss-model/01..03`.
- `pytest.ini`.
- `results/harmonicSwarm_20k_20261214/*` (5 files).
- `scripts/forestpad_stability/*` (7 files, including `characterize_capture.py`, `jack_observer*`, `run_harness.py`, `verify_wav.py`).
- `scripts/multivoice/*`, `scripts/sustained_touch/*`.
- The matching tests.
- A vendored `third_party/polyddsp/**` tree (101 files, including `uv.lock`).

## 2. Overlaps between branches

Evidence: pairwise intersection of `git diff --name-only 18489ac..<branch>`.

- investigation and pipeline share 7 paths. investigation is an ancestor of pipeline, and the shared `preflight.py` and `trajectory.py` are byte-identical (`git diff --quiet cd5e041 ba2a1d6 -- <path>`). `git diff --name-status cd5e041 ba2a1d6` shows only 6 additions, so pipeline is a strict superset.
- The other 9 pairs have 0 common paths. offline, nextstage, recovery and pipeline occupy disjoint directories, so they can be combined without path conflicts.
- Topical overlap, with no path overlap: `forestpad-next/01-landing.md` and `forestpad-offline/01-landing.md` both assess landing and collisions. They should be cross-referenced, not deleted. `forestpad-next/03-comparison.md` is the design for the comparison primitives in `forestpad_offline/comparison.py`.

## 3. Per-path decisions

| Path set | Decision | Rationale |
|---|---|---|
| forestpad-investigation (all) | **supersede** by pipeline | Strict ancestor with identical files. Keeping both adds nothing. |
| forestpad-pipeline (all) | **keep** | Superset of investigation, plus the sandbox work. `sandbox/probe.c` and `run.py` need review before anyone runs them. They are only tested with inert fixtures. |
| forestpad-offline (all) | **keep** | Disjoint, synthetic-only primitives with reviewed merges. The nonfinite-sum fix (e58441c) is included. |
| forestpad-nextstage docs and test | **keep** | Disjoint. The landing doc is the basis for the landing procedure below. |
| recovery: `docs/FORESTPAD_*`, `HARMONICSWARM_*`, `MULTIVOICE_*`, `moss-model/*` | **keep** | Plan and results records, no collisions except the paths in section 4. |
| recovery: `results/harmonicSwarm_20k_*` | **keep** | Small logs, yaml and json. |
| recovery: `third_party/polyddsp/**` | **keep, land as its own commit or PR** | 101 vendored files. It is large and unrelated to ForestPad stability, so it should be reviewable separately. |
| recovery: `pytest.ini` | **keep, with a change** | New root config. Its `norecursedirs = third_party .git .venv tmp` replaces pytest's defaults (`.* build dist venv node_modules` and similar) and does not exclude `archive/`, so collection in the protected checkout could walk into untracked `archive/V9/`. Before landing, set it to keep the defaults and add `archive` (for example `.* build dist venv node_modules archive third_party tmp`). Run `--collect-only` only in the landing worktree, never in the protected checkout. |
| recovery: `scripts/forestpad_stability/*` | see section 4 | Collides with the staged work in the protected checkout. |
| recovery: `scripts/multivoice`, `sustained_touch`, matching tests | **keep** | Disjoint. |

## 4. Protected checkout collisions

Checkout: `/home/marcello/Documents/interactive_ddsp`, branch feature/forestpad-quarantine-implementation, HEAD 18489ac, `git status --porcelain | wc -l` gives 32 lines (31 without V9). With `-uall` it gives 76 lines (39 without V9). Read-only. Blob ids come from `git hash-object` on the working tree and `git ls-files -s` for the index. `rec` is the blob in a568d12.

**Staged (9 staged status lines, 11 paths including the 2 rename sources; with the 2 untracked paths below this makes the 11 collision paths in the landing step):**

| Path | Checkout state | Blob vs recovery | Recommendation |
|---|---|---|---|
| `archive/forestpad-unverified/README.md` | A | differs (5986e7f vs aaff2d6) | **keep checkout version**. Diff and merge by hand, then reconcile. |
| `archive/.../test_forestpad_crash.py.disabled` | R from `tests/` | differs (7d200f5 vs 808f518). Recovery is R099, so it is a near-copy. | **keep checkout version**. Review the small delta. |
| `archive/.../test_forestpad_dropout.py.disabled` | R | **identical** (9806f4a) | **drop** the duplicate. Nothing to land. |
| `docs/FORESTPAD_QUARANTINE_REPORT.md` | A | differs (5ae2403 vs bb23ae7) | **rename** the recovery copy to `..._QUARANTINE_REPORT_RECOVERY.md`, then merge by hand. |
| `scripts/forestpad_stability/__init__.py` | A | differs (11e2cc5 vs 4723519) | **keep checkout**. Probably trivial. |
| `scripts/forestpad_stability/run_harness.py` | AM (index a0465df, worktree 1e63887) | differs from both (c704fe6) | **keep checkout**. It has unstaged edits. Land the recovery version as a separate file or branch for a three-way merge. |
| `scripts/forestpad_stability/stability_probe.scd` | A | differs (183b714 vs 355ee73) | **keep checkout**, and diff. |
| `scripts/forestpad_stability/verify_wav.py` | AM (index c6c40c1, worktree f723f2f) | differs (d2a4cc8) | **keep checkout**, same handling as `run_harness.py`. |
| `tests/test_forestpad_stability.py` | AM (index 6439ea1, worktree 2460b34) | differs (b7fe7a8) | **keep checkout**, same handling. |

**Untracked (2):**

| Path | Blob vs recovery | Recommendation |
|---|---|---|
| `docs/COLLABORATOR_GUIDE.md` | differs (8bfb259 vs 6219a43) | **rename** the recovery copy to `docs/COLLABORATOR_GUIDE_RECOVERY.md`, then merge. Do not overwrite the untracked file. |
| `tests/test_characterize_capture.py` | differs (18515cb vs b3bbb2f) | **rename** the recovery copy and diff. The recovery version tests the reviewed streaming `characterize_capture.py`. |

Non-colliding recovery paths do not touch any dirty path. Untracked-only checkout paths such as `docs/FORESTPAD_CONTROL_SEMANTICS.md`, `RECORDING_PLAN.md`, `docs/polyddsp/` and `tmp/` are not in recovery. Do not delete them.

## 5. Proposed safe landing procedure (not executed)

1. Do not merge in, or write to, the protected checkout. Take a backup into a scratch directory `<scratch>`:
   - `git -C <checkout> diff --cached --binary > <scratch>/index.patch` and `git -C <checkout> diff --binary > <scratch>/worktree.patch`. These cover tracked changes only.
   - `git -C <checkout> status --porcelain=v2 -uall > <scratch>/manifest.txt`.
   - Copy the untracked non-V9 paths explicitly, including `docs/COLLABORATOR_GUIDE.md` and `tests/test_characterize_capture.py`, with `cp --parents` from the `-uall` list. Exclude `archive/V9/` and the held-out takes (007/014/020/830737). Do not open or copy V9 keys or answers.
2. Create an isolated worktree from 18489ac: `git worktree add /tmp/opencode/forestpad-landing -b orch/forestpad-landing 18489ac`. This worktree does not contain the checkout's uncommitted work. "Keep checkout version" therefore only takes effect if that content is brought in deliberately, as in step 3.
3. Bring in the owner's work first, as its own commits: apply `index.patch`, then `worktree.patch`, then commit. Add the copied untracked files in a separate commit. How each collision row is then handled:
   - A rows (README, quarantine report, `__init__.py`, `.scd` probe): the checkout version is now in the branch. The recovery copy is renamed in the landing branch (for example `*_RECOVERY`) or merged by hand.
   - R rows (crash and dropout tests): the rename arrives with `index.patch`. The dropout recovery copy is identical and is dropped. The crash recovery copy is renamed.
   - The 3 AM files: the `worktree.patch` edits are applied on top of the staged versions. The recovery versions are kept separately for a three-way merge.
   - The 2 untracked rows (`COLLABORATOR_GUIDE.md`, `test_characterize_capture.py`): the copied file keeps the original name. The recovery copy is renamed `*_RECOVERY`.
4. Then merge in order offline, nextstage, pipeline (skip investigation), recovery, with `--no-ff`, resolving the 11 collision paths as above in the worktree only. Fix `pytest.ini` as described in section 3. Verify with `git diff --check`, `python -m pytest --collect-only` and synthetic tests, in the landing worktree only. Do not run capture, JACK, audio or checkpoints.
5. Prefer not mutating the checkout at all. If the owner wants the landing there, the safest route is to commit the owner's staged work to a branch there first, or to check out the landing branch in a separate worktree. Do not run `git stash push --include-untracked` in the checkout: it would stash and remove the untracked `archive/V9/` and `tmp/`. If a stash is unavoidable, use a pathspec that excludes `archive/V9` and `tmp`.
6. Review the landing diff against the backup manifest. Per the project rule, a high level model must review the plan and the results before the landing is acted on.

## 6. Evidence commands

```
git log --oneline 18489ac..orch/forestpad-<name>
git diff --name-status 18489ac..orch/forestpad-<name>
git merge-base --is-ancestor orch/forestpad-investigation orch/forestpad-pipeline
git diff --name-status cd5e041 ba2a1d6
git -C /home/marcello/Documents/interactive_ddsp status --porcelain
git hash-object <path>; git ls-files -s -- <path>; git rev-parse orch/forestpad-inventory-recovery:<path>
```
