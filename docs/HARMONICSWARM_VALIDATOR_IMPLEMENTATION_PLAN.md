# harmonicSwarm validator: implementation plan

Status: proposal for independently reviewed implementation and synthetic
tests only. Approval of this plan authorizes neither a real-data run nor GPU
training. Execution against real recordings requires a further, concrete
reviewed session plan and explicit authorization.

## Tasks, ownership and gates

| Task | Agent/model | Ownership | Gate |
|---|---|---|---|
| Plan | Project leader / `openai/gpt-6.1-terra` | This document on isolated branch | Neon review and user proof before merge |
| Validator and synthetic tests | Hydrogen / Herdr `t12` | `scripts/multivoice/validate_v7_dataset.py`, `tests/test_validate_v7_dataset.py` only, on separate isolated branch | Explicit implementation approval; Neon raw review and user proof before merge |
| Independent verification | Neon / Herdr `t15` | Read-only review, no owned files | Verify code, synthetic test logs and safety; report discrepancies |
| Results | Project leader / `openai/gpt-6.1-terra` | Separate implementation-results document on isolated branch | Neon review and user proof before merge |

No SAIA or local GPU inference; Claude only with explicit prior approval.
Verify Herdr availability and specify callback before dispatch. Work only on
local branches; preserve protected BASE, other worktrees, datasets and partial
files. No change to polyddsp. Stop and ask Marcello before assuming or
investigating a new apparent contradiction.

## Implementation contract

Implement a standalone CPU validator using standard library, NumPy and
soundfile; do not import Torch or polyddsp. First confirm dependencies and
libsndfile AIFF/FLOAT support using synthetic fixtures only. Do not install
packages or change environment without review. If unavailable, stop and
report. Synthetic tests use isolated temporary directories and must not
access real recordings, test content or shared JACK. Set
`CUDA_VISIBLE_DEVICES=''` and `OMP_NUM_THREADS=1`.

Parse a split manifest first and create a unique train/val allowlist. Reject
unexpected splits, duplicates, unknown IDs, test selections and paths
containing `830737` or a case-insensitive `test` path component before opening
any selected sidecar or audio. Do not open or hash test sidecars/audio. Check
selected JSON metadata (`curve`, `base`, `split`, `sound`, `sampleRate_Hz`,
`n_channels`) against expected identity, manifest and configuration; fail on
missing/mismatched values. Require actual AIFF/FLOAT, 48,000 Hz, 13 channels,
finite samples and valid lengths.

All selected files must remain within the dataset root. Refuse symlinks,
including intermediate path components; prevent path substitution races.
Design around directory file descriptors, `O_RDONLY|O_NOFOLLOW|O_CLOEXEC` and
`fstat` regular-file checks, retaining the validated descriptor for the
actual read. If soundfile cannot safely read the validated descriptor without
reopening a path, fail closed and report; do not silently weaken the guard.
Reject unexpected source mutations detected during reading. Never write to
source files.

Stream bounded chunks and calculate both residual windows using the loader's
stereo expression and epsilon. Authoritative train starts at frame 24,000;
authoritative validation starts at frame 0. Supplemental windows use the
opposite start. Compute before delay slicing; record post-skip length against
1,920-frame delay and whether train supports the trainer's 240,000-frame
crop. Confirm 64-frame alignment. The loader's authoritative residual limit is
`-60.0 dB`; a float64 accumulated result within `[-61,-59] dB` is
`NEAR_THRESHOLD_RECHECK`, never an automatic pass. Float64 streaming is not
claimed bitwise equivalent to loader float32; an independent faithful
recheck requires its own review and authorization on real data.

## Output contract

Only a caller-specified fresh session directory outside the dataset is
permitted; do not overwrite any existing directory or file. Create output
files using exclusive creation (`O_CREAT|O_EXCL`); never unlink a pre-existing
file after `FileExistsError`. Define and test partial-write failure handling.
The eventual real-data output location is a fresh directory under
`/home/marcello/Documents/polyddsp-runs/`, but synthetic tests write only
temporary fixtures.

Pin a versioned JSON schema containing `schema_version`, source and code
provenance, manifest identity, selected IDs, and for each take: split,
frames, sample rate, channels, subtype, `all_finite`, post-skip frames,
`supports_train_crop_240k`, authoritative and supplemental `resid_db` and
status from `PASS`, `FAIL`, `NEAR_THRESHOLD_RECHECK`, `UNAVAILABLE`. Aggregate
status must not report pass when any required check fails or is unknown.
Output `SHA256SUMS` for generated artifacts and selected inputs only when
explicitly authorized; never hash held-out audio. Record errors, methods and
uncertainties, and verify any purported source-preservation claim.

## Tests and verification

Synthetic offline tests cover selection/exclusion before open, malformed or
duplicate manifest/sidecars, missing/mismatched metadata, root escapes,
symlinks including intermediate components, path replacement/race safeguards,
no-clobber outputs, non-finite audio, format/rate/channel mismatch, length,
alignment, chunk boundaries, both split windows, threshold band, failure and
unavailable propagation, report schema and independently calculated residuals.
Use fixtures that make the 0–0.5 s validation region materially affect the
residual. Check exact dependency and test commands on the isolated worktree;
do not access real recordings or run live audio.

The leader independently inspects ownership, commit and test results. Neon
reviews raw code, test logs and calculations; a user proof gate precedes
merge. Any real-data validation, recheck, export, recording or training needs
its own independently reviewed plan and explicit authorization. Never start,
stop or reconfigure shared JACK or play raw multichannel control captures.
