# MOSS Synthetic Verification Work

## Overview

This document summarizes the **synthetic-only verification work** completed for the MOSS (Moss and Mist) calibration capture system. The work establishes calibration verification machinery **without live audio capture authorization**.

**Status: SYNTHETIC ONLY.** No live recording, no audio server boot, no real isolation verification, no host routing verification. All tests use synthetic fixtures and in-memory operations.

### What Was Built

Two features were implemented and tested:

1. **Feature 1 (Safety Fallback)**: In-memory identity validation gate with filesystem publication refusal
2. **Feature 2 (Instrumentation)**: Pre-effects mix verification via actual SuperCollider subprocess execution

### Why Synthetic Verification

The moss calibration work requires verification of the signal processing chain before live capture can be authorized. Synthetic verification provides:

- **Safe testing**: No risk to protected recordings or held-out data
- **Deterministic fixtures**: Known inputs produce known outputs
- **Isolation from hardware**: No audio interface or server dependencies
- **Fail-closed design**: Empty allowlist approves nothing

---

## Feature 1: Safety Fallback

**Source branch:** `orch/moss-execute-w/1-safety`
**Merge commit:** `75fb8af` — "merge: approved moss synthetic safety fallback"

### Design

Feature 1 implements a **fail-closed safety gate** that:

1. **Validates capture identities entirely in memory** — no filesystem access during validation
2. **Refuses all filesystem publication** — same-UID isolation is not established, so `WriterUnavailableError` is raised unconditionally
3. **Refuses SuperCollider execution** — the SC script (`moss_calibration_recorder.scd`) posts a refusal message and exits immediately (`0.exit`)

### What It Refuses

| Refusal Type | Mechanism |
|--------------|-----------|
| **Unknown identity** | Identity not in explicit allowlist is rejected |
| **Missing/empty fields** | Any identity field empty/absent/non-string is rejected |
| **Duplicate identities** | Batch containing same identity twice is rejected |
| **Mixed denial** | Batch with any rejected identity is rejected wholesale |
| **Empty batch** | Empty batch is rejected |
| **Filesystem publication** | All paths raise `WriterUnavailableError` |
| **SC execution** | Script posts refusal and exits host process |

### What It Validates

The `CaptureSafetyGate` performs pure in-memory validation:

- **Identity coercion**: Converts dict/tuple to `CaptureIdentity` with frozen fields
- **Allowlist check**: Only explicitly approved identities pass
- **Batch integrity**: Rejects duplicates, mixed denial, empty batches
- **Curve ID validation**: `SyntheticCurveGenerator` only produces curves for allowlisted curve IDs

### Files

| File | Purpose |
|------|---------|
| `sc/moss_capture_safety.py` | In-memory gate, synthetic curve generator, writer unavailable |
| `sc/moss_calibration_recorder.scd` | SC refusal script (posts message, exits) |
| `tests/test_moss_capture_safety.py` | Unit tests (40 functions, 1 parametrized × 6 = 45 tests) |
| `tests/test_moss_capture_integration.py` | Integration tests (9 tests) |
| `docs/MOSS_CAPTURE_SAFETY.md` | Feature 1 documentation |

### Test Results

**Total: 54 tests passing**

- `test_moss_capture_safety.py`: 45 tests (40 functions + 6 parametrized variations)
- `test_moss_capture_integration.py`: 9 tests

Tests verify:
- Identity coercion and validation
- Gate fail-closed behavior
- Batch rejection logic
- Synthetic curve generation
- SC file static safety (refusal script)
- No filesystem access during validation

---

## Feature 2: Instrumentation

**Source branch:** `orch/moss-execute-w/2-instrumentation`
**Merge commit:** `d9ff049` — "merge: approved moss synthetic SC instrumentation (Feature 2)"

### Design

Feature 2 implements **synthetic numeric verification** of the pre-effects mix formula from `mossAndMist` (line 42 of `Sounds/05_moss_and_mist.scd` in the Sentire repository).

**Purpose:** Verify the numeric computation independently from the SuperCollider server, audio hardware, or actual patch execution.

### Source Pin

| Item | Value |
|------|-------|
| Repository | `/home/marcello/sentire` |
| Commit | `61d81c8a` |
| Relative path | `Sounds/05_moss_and_mist.scd` |
| Reference SHA-256 | `36217583430e56d0ef476424524ab2d2a230fab4f294cbd12209d6cfc0cffef6` |
| Formula line | 42 |

**Critical:** The source digest is verified **BEFORE** any sclang subprocess call. If the source file is missing or the hash mismatches, tests fail immediately without invoking subprocess.

### Formula

```supercollider
// Line 42: sig = (hum * (1 - (proxAudio * 0.25))) + (breeze * proxAudio * 1.6)
humContribution = hum * (1 - (proximity * 0.25))
breezeContribution = breeze * proximity * 1.6
total = humContribution + breezeContribution
```

### SC Execution Verification

The Python tests:

1. **Verify source digest** before any subprocess call
2. **Generate SC driver** that loads instrumentation by path at SC runtime using `File.readAllString()`
3. **Execute actual sclang subprocess** with isolated environment
4. **Assert all three values**: hum contribution, breeze contribution, AND total
5. **Verify COMPLETED marker** in output
6. **Assert exit code 0** on pass

### Files

| File | Purpose |
|------|---------|
| `sc/moss_calibration_instrumentation.scd` | SC language-side mix function ONLY (no tests, no print, no exit) |
| `tests/test_moss_calibration_instrumentation.py` | Python TDD tests with actual SC execution |
| `docs/MOSS_CALIBRATION_INSTRUMENTATION.md` | Feature 2 documentation |

### Test Results

**Total: 24 tests passing, 12 subtests**

| Test Class | Tests |
|------------|-------|
| `TestSourceVerification` | 6 tests (source exists, hash matches, instrumentation valid, protected data defined, source verified before subprocess, missing/mismatch fail without subprocess) |
| `TestPythonReference` | 6 tests (primary fixture, all four switches, paired nonzero variations) |
| `TestSCLanguageExecution` | 8 tests (sclang available, source verified before SC, instrumentation loads, executes all fixtures, timeout handling, deterministic timeout injection) |
| `TestDriverGeneration` | 4 tests (driver generated, loads file by path at SC runtime, includes all assertions, isolates subprocess) |

**Subtests:** `test_all_fixtures_assert_contributions_and_total` iterates over 12 fixtures with `subTest()`, asserting hum, breeze, AND total for each.

### Fixtures

12 test fixtures covering:
- Primary fixture (hum=2, breeze=3, proximity=0.5 → total=4.15)
- All four enable/disable combinations
- Negative hum values
- Varied proximity values
- Zero inputs
- Edge cases (proximity=0, proximity=1)

---

## Combined Test Summary

| Feature | Tests | Subtests | Total |
|---------|-------|----------|-------|
| Feature 1 (Safety) | 54 | — | 54 |
| Feature 2 (Instrumentation) | 24 | 12 | 36 |
| **Combined** | **78** | **12** | **90** |

**Note:** The task specification states "78 tests passing" which counts test functions only (54 + 24 = 78), excluding subtest iterations.

---

## Limitations

### What Is NOT Verified

| Limitation | Status |
|------------|--------|
| **Live audio capture** | NOT authorized, NOT tested |
| **Real audio server boot** | NOT verified |
| **Actual recording to disk** | NOT tested (filesystem publication refused) |
| **Real isolation verification** | NOT established (same-UID isolation unverified) |
| **Host routing** | NOT verified |
| **Audio interface interaction** | NOT tested |
| **Real curve timing parity** | NOT claimed (6000 samples is fixture constant only) |
| **Protected data access** | NOT touched (curves 007/014/020, recording 830737 excluded) |
| **SC patch full execution** | NOT tested (only pre-effects mix formula verified) |

### Synthetic Scope

All tests use:
- Synthetic identity strings (`run_synth_A`, `curve_s001`, etc.)
- Synthetic fixture paths
- In-memory operations only
- No real recording directories
- No audio files
- No held-out data
- No excluded curve IDs

---

## Remaining Blockers

### Critical Blockers

| Blocker | Status | Notes |
|---------|--------|-------|
| **Real capture authorization** | NOT granted | Live recording remains disabled |
| **Frozen verifier pilot** | NOT implemented | Identity verification pilot not deployed |
| **Same-UID isolation** | NOT established | Directory file descriptors not verified |
| **Filesystem publication** | UNAVAILABLE | All paths raise `WriterUnavailableError` |
| **Audio server boot** | NOT verified | No real engine behavior tested |
| **Host routing verification** | NOT done | Network/host isolation unverified |

### Policy Requirements

The following policy exclusions must be applied when building the trusted allowlist (NOT hard-coded in this feature):

- Recording `830737` — excluded
- All `/test/` data — excluded
- Curves `007`, `014`, `020` — excluded

The gate is generic and fail-closed: an empty allowlist approves nothing.

---

## Source References

### Feature 1 (Safety Fallback)

- **Branch:** `orch/moss-execute-w/1-safety`
- **Merge commit:** `75fb8afbffccf771fac15d4f661de50918e6774c`
- **Commit message:** "merge: approved moss synthetic safety fallback"
- **Parent commits:**
  - `91f3af0` — docs/fix(moss): correct inaccurate strings per Astra feedback
  - `38993e1` — feat/fix(moss): Astra blockers - frozen gate policy, full-identity generation
  - `4e8efc9` — feat/fix(moss): Astra fallback - refuse all filesystem publication
  - `ced4775` — feat/fix(moss): Astra review fixes - factory entry point, frozen identity
  - `6d846b4` — feat/fix(moss): safety gate validation order, parent privacy enforcement
  - `005780f` — feat(moss): synthetic-only capture safety gate and exclusive writer

### Feature 2 (Instrumentation)

- **Branch:** `orch/moss-execute-w/2-instrumentation`
- **Merge commit:** `d9ff049144629cf6eb62672507a0ac9e596781d5`
- **Commit message:** "merge: approved moss synthetic SC instrumentation (Feature 2)"
- **Parent commits:**
  - `1ffc22c` — fix(moss): driver loads instrumentation .scd by path at SC runtime
  - `4fa6e44` — fix(moss): verify source digest before subprocess, isolate env
  - `ef1dd02` — fix(moss): instrumentation callable-only, Python generates/executes SC driver
  - `fe54d90` — feat(moss): synthetic calibration instrumentation for pre-effects mix verification

### Sentire Source

- **Repository:** `/home/marcello/sentire`
- **Commit:** `61d81c8a`
- **File:** `Sounds/05_moss_and_mist.scd`
- **SHA-256:** `36217583430e56d0ef476424524ab2d2a230fab4f294cbd12209d6cfc0cffef6`

---

## Conclusion

This synthetic verification work establishes a **foundation for calibration testing** without live capture authorization. The safety fallback (Feature 1) ensures fail-closed behavior with filesystem publication refusal. The instrumentation (Feature 2) verifies the pre-effects mix formula via actual SC subprocess execution with source pinning.

**Next steps require:**
1. Live capture authorization (NOT granted by this work)
2. Real isolation verification (same-UID, host routing)
3. Audio server boot verification
4. Frozen verifier pilot deployment

Until these blockers are resolved, all moss calibration work remains **synthetic-only**.
