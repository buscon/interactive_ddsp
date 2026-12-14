# harmonicSwarm: proposed validation execution

**Status:** design only. Neither implementation, synthetic testing, access to
recorded audio, nor training is authorized by this document. Obtain separate
review and explicit authorization at each gate below.

## Correction to prior proposal

This plan **supersedes the uniform 0.5 s residual window** in
`HARMONICSWARM_DATA_VALIDATION_PLAN.md`. At polyddsp `multivoice-sounds`
commit `6c77280372283eeec7c68f86f00019fc74ce5920`,
`polyddsp/train_multivoice.py:239-244` uses the loader's 0.5 s default for
training takes but explicitly uses 0 s for validation takes. The residual
check is before delay slicing (`polyddsp/data_v7.py:125-136`).

| Split | Authoritative residual window | Supplemental diagnostic |
|---|---|---|
| Train | frames `[24000:]`, 0.5 s skip | frames `[0:]`, no skip |
| Validation | frames `[0:]`, no skip | frames `[24000:]`, 0.5 s skip |

Use the loader's `-60.0 dB` maximum for the authoritative window; the
supplemental window is descriptive only. Capture both in one pass. If a
window has no samples, report it as unavailable, not a pass.

## Established metadata and boundaries

The read-only inventory of
`/home/marcello/sentire/Recordings/Dataset_v7_13ch_harmonicSwarm`
found 14 train IDs `001 002 003 005 006 008 009 010 012 013 015 016 018 019`
and three validation IDs `004 011 017`; test IDs `007 014 020` are excluded.
The 17 selected sidecars match manifest identity/split and report
`03_harmonicSwarm`, 48 kHz and 13 channels. No AIFF was opened. Metadata
claims, regular-file observations and code state must be rechecked at the
authorized session; none establishes valid audio.

Protect all test content and `830737`: inspect only test split labels/counts
for exclusion; do not open test sidecars or AIFFs, or hash held-out audio.
Preserve all source data, existing controls and partial files. No
touch/proximity relationship checks. Stop and ask Marcello before assuming or
investigating any new apparent contradiction.

## Proposed implementation, separately authorized

No suitable standalone streaming validator was identified in the inspected
locations. If implementation is approved, assign Hydrogen / Herdr `t12` an
isolated `interactive_ddsp` writer branch and exactly these owned files:

- `scripts/multivoice/validate_v7_dataset.py`
- `tests/test_validate_v7_dataset.py`

Leave all polyddsp worktrees and datasets unchanged. Use Python standard
library, NumPy and soundfile only; no Torch or polyddsp imports. Confirm
dependency availability and AIFF support in the approved implementation plan.
Before opening selected sidecars or audio, parse `splits.json`, construct a
unique explicit train/validation allowlist, reject test IDs, held-out paths,
duplicates, invalid split assignments, symlinks and root escapes. Check
selected regular files and sidecars against the allowlist. Specify and review
path-race protection; fail closed if safe opening cannot be established.

Read bounded chunks on CPU with `CUDA_VISIBLE_DEVICES=''` and
`OMP_NUM_THREADS=1`. Verify actual AIFF format/subtype, 48 kHz, 13 channels,
finite samples, metadata identity, nonempty windows, and post-skip length
greater than both configured 1,920-sample delays. Record whether train length
after delay supports the trainer's 240,000-frame crop; do not invent a
different threshold. Verify required 64-frame alignment against source.

Compute residual and power on stereo channels after each stated skip and
before delay slicing. Match the loader's formula and epsilon exactly; stream
float32 input in bounded chunks and accumulate sums in float64. Independent
review must assess numerical differences from the loader's float32 operations:
**do not claim bitwise equivalence**. As a conservative proposed diagnostic,
classify values in `[-61, -59] dB` as `NEAR_THRESHOLD_RECHECK`, not an
automatic pass; separately review and authorize a faithful float32-expression
recheck before resolving them. Record the method and numerical limitations.

Write only to a newly created, non-overwriting session directory under
`/home/marcello/Documents/polyddsp-runs/harmonicswarm-data-validation-<date>/`.
Use exclusive creation for output files, record manifest, selected IDs,
provenance, per-take measurements, failures, timestamps and `SHA256SUMS`.
Never hash held-out audio. Specify bounded CPU/memory/disk use, no-clobber
behavior, owned-process cleanup and source-preservation verification in the
implementation/execution plan.

Synthetic offline tests must cover exclusion before open, malformed manifest
and sidecars, duplicates, held-out paths, symlinks and escapes, output
no-clobber, headers, non-finite data, lengths, both skip windows, chunk
boundaries, numerical formula and near-threshold behavior. Tests must not
access real recordings. Neon independently checks code, synthetic test
artifacts and raw calculations; a user proof gate precedes local merge.

## Explicit gates and handoff

1. Neon review and user proof approval before this document is merged locally.
2. Separately reviewed implementation plan and explicit user approval before
   dispatching Hydrogen or running synthetic tests.
3. Independent code/test review and user proof approval before script merge.
4. Separately reviewed, concrete session plan and explicit user authorization
   before any real train/validation audio access or processing.
5. Independently recalculate authoritative and diagnostic results from
   authorized raw selected takes; report pass/fail/unknown and limitations.
   Training requires its own reviewed plan and explicit authorization.

The existing training loader reads all per-take sidecars before filtering;
the separately proposed validator must not. A future training plan must resolve
that policy distinction explicitly. No SAIA, local GPU inference, push, PR or
protected-branch merge; Claude requires explicit prior approval. Never start,
stop or reconfigure shared JACK, or play raw multichannel control captures.
