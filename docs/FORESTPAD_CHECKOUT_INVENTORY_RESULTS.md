# ForestPad checkout inventory — 2026-12-16

**Local only. Preserve the original checkout in place.** Use public `main`
at `c66e5bb` as the comparison baseline. The protected checkout had HEAD
`18489ac` and reported index tree prefix `eacc2be3`; local `main` pointed
to `15dca5b`. These are distinct snapshots. Do not merge or discard the
original staged, unstaged or untracked work as a group.

The recovery branch adds a zero-byte capture regression (`63b2612`) and a
rewritten synthetic pilot guide (`4d5cb3b`). Neither authorizes capture.
The reported successful 128 ms GPU smoke check establishes neither audio
quality nor sustained stability. Licensing and redistribution rights remain
unestablished. Keep this inventory local; do not push.

## Scope decisions

| Area | Decision and basis |
| --- | --- |
| Stability harness | Retain the public implementation of `__init__.py`, `run_harness.py`, `verify_wav.py` and `test_forestpad_stability.py`, plus the focused regression above. The staged placeholders and working mock are superseded. A filename-based PASS is not evidence of stability. |
| Stability probe | Retain the developed public version of `scripts/forestpad_stability/stability_probe.scd`. Preserve the staged placeholder in the original checkout. |
| Quarantine | Preserve the archive and `FORESTPAD_QUARANTINE_REPORT.md`. Partial overlap with public material does not establish that every item is redundant. Compare individual items before reuse. |
| V9 | Keep mapping keys and answers private and unopened to protect blinding. No item-level clearance follows from this inventory. |
| Generated graphs | Do not publish the graphs. Indicators in modified and already-public artifacts warrant a privacy review; they do not prove disclosure. |
| Temporary material | Preserve `tmp` locally pending provenance and purpose review. The demo decision appears below. |

## Documents

Decisions apply to the original files. Historical documents provide context
only; deferred material needs fresh review before reuse.

| Filename | Disposition |
| --- | --- |
| `RECORDING_PLAN.md` | Defer until the proposed workflow and capture permissions are confirmed. |
| `COLLABORATOR_GUIDE.md` | Use the generic synthetic pilot rewrite on the recovery branch. Keep the original local. |
| `FORESTPAD_CHECKOUT_INVENTORY_PLAN.md` | Keep local as the scope and snapshot record. |
| `FORESTPAD_CONTROL_SEMANTICS.md` | Defer. Distinguish historical raw sensor readings from the prospective model-input rule: proximity must equal 1 throughout touch; proximity without touch is valid. Verify coupling before claiming recorded controls comply. |
| `FORESTPAD_HANDOFF_20261214.md` | Keep local as a dated handoff. |
| `FORESTPAD_MILESTONE_20261214.md` | Retain as historical context. |
| `FORESTPAD_NEXT_WORK_PLAN.md` | Defer until reconciled with current priorities and implementation. |
| `FORESTPAD_VERIFICATION.md` | Withhold. Its readiness claims exceed the reported evidence. |
| `JACK_SUPERCOLLIDER_WORKING_SETUP.md` | Keep local as machine-specific setup notes. |
| `POLYDDSP_3WEEK_PLAN.md` | Retain as a historical schedule. |
| `POLYDDSP_STATUS.md` | Keep local as a status snapshot. |
| `P1_baseline.md` | Retain as a historical baseline. |
| `P2_nnar_contract.md` | Defer reuse of generic interface concepts until checked against the current contract. |
| `P3_training_data.md` | Keep local as training-data notes. |
| `voice_formulas.md` | Preserve privately; exclude from transfer. |

## Utilities and tests

| Filename | Disposition |
| --- | --- |
| `test_characterize_capture.py` | Retain the public test. The original scaffold is superseded. |
| `record_osc.py` | Consider only a sanitized version after safety and rights review. No capture is authorized. |
| `measure_alignment.py` | Consider only a sanitized version after safety and rights review. |
| `test_nn_ar_load.py` | Defer the live integration check pending explicit authorization for the runtime setup. |
| `red_demo.py` | Preserve and defer. Simulated behavior cannot verify a live system. |

## Review limits

This report consolidates the inventory plan and reviewer reports. The plan
recorded 75 status entries, including 63 untracked, at inventory time.
Ignored material was not reviewed, so the count says nothing about whether
ignored recordings exist. Review did not cover every V9 item. Preparing this
report involved no inspection of keys, answers, held-out data, audio or
private SuperCollider material, and no tests, JACK sessions or capture.
