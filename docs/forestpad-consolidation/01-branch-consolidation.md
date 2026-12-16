# ForestPad local branch consolidation (read-only report)

Base: `18489ac`. Documentation only. Nothing was merged, pushed, captured, or run. All data below comes from `git log`, `git diff --name-status`, `git rev-parse` and `git hash-object` (blob ids only). No V9 keys or answers, no held-out takes (007/014/020/830737), and no checkpoints were opened.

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
- Docs: `docs/FORESTPAD_*` (calibration, characterization spec, phase 2 to 4 plan, design and results, quarantine report, inventory results), `HARMONICSWARM_*`, `MULTIVOICE_*`, `COLLABORATOR_GUIDE.md`, `docs/moss-model/01..03`.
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
| recovery: `pytest.ini` | **keep, check** | New root config. Verify it does not change collection of existing tests. |
| recovery: `scripts/forestpad_stability/*` | see section 4 | Collides with the staged work in the protected checkout. |
| recovery: `scripts/multivoice`, `sustained_touch`, matching tests | **keep** | Disjoint. |

## 4. Protected checkout collisions

Checkout: `/home/marcello/Documents/interactive_ddsp`, branch feature/forestpad-quarantine-implementation, HEAD 18489ac, 32 non-V9 status lines (76 including V9). Read-only. Blob ids come from `git hash-object` on the working tree and `git ls-files -s` for the index. `rec` is the blob in a568d12.

**Staged (11 status entries: 9 paths, with the 2 renames each counting a deletion):**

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

1. Do not merge in the protected checkout. Take a backup first: `git -C <checkout> diff --cached --binary > <scratch>/index.patch`, `git diff --binary > worktree.patch`, plus a manifest of `git status --porcelain=v2`. Do not copy V9 or held-out content.
2. Create an isolated worktree from 18489ac: `git worktree add /tmp/opencode/forestpad-landing -b orch/forestpad-landing 18489ac`.
3. Merge the branches in this order, all disjoint: offline, nextstage, pipeline (skip investigation), then recovery. Use `--no-ff` for each. Resolve the 9 collision paths in the worktree only. For the rename or keep rows, apply the recommendations above. Take the 3 AM files from the checkout's final working tree contents, if the owner approves.
4. Verify in the worktree: `git diff --check`, `python -m pytest --collect-only` (checks `pytest.ini`), synthetic tests only. Do not run capture, JACK, audio or checkpoints.
5. Preserve the checkout's index. Landing into the checkout is the owner's step, and only after the owner has committed or stashed the dirty entries there (`git stash push --include-untracked`, no reset or force). Staged state can be restored from the `index.patch` backup.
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
