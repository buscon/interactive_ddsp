# Contact D sealed readiness audit

This is a read-only, fail-closed **development-data** audit, not a training,
rendering, listening, or held-out evaluation tool. No real-data audit was run
as part of implementation; development used synthetic fixtures. Dataset
manifest metadata was inspected to understand its schema.

Run with explicit package directories:

```sh
python3 -B scripts/contact_d/readiness.py --d1 /path/to/D1 --d2 /path/to/D2
```

JSON goes to stdout; READY exits 0, NOT_READY exits 1. Each required check
is PASS, FAIL, or UNVERIFIABLE; either of the latter prevents READY. This
initial implementation **always returns NOT_READY**, because checksum
completeness, D2 matched-pair evidence, aligned export state, and
controls/event provenance are not independently established.
It does not establish suitability for training.

Both `manifest.json` files must be validated before any payload checksums are
read: D1 must have six distinct test labels, both packages need train and val,
and D2 must have no test labels or overlapping take identities. Only paths
under `raw/<allowlisted-take>/` or `ddsp/<allowlisted-take>/` are eligible for
checksumming. Test entries are counted but never opened; other package entries
are skipped. It does not blanket-verify `SHA256SUMS`, prove the checksum list
complete, inspect audio, or establish that a renamed independent copy cannot
exist. Opens traverse with no-follow directory descriptors; symlinks,
non-regular files and hard-linked files are rejected. Dataset paths must
therefore contain no symlink components. Do not run against actively changing
or untrusted datasets: concurrent mutation and independent copies cannot be
excluded by this audit.

For each development take, metadata is checked separately in integer samples,
without rounding or tolerance: `audio_start` must equal `first_marker` plus
`limiter_latency`, and `start_sample` must equal `first_marker`. A contradiction
among known valid fields is FAIL even if other fields are missing; otherwise,
missing, invalid, or consistent but noncanonical values are UNVERIFIABLE.
The documented canonical values are 48 kHz, marker 960,
limiter latency 480, and raw shared start 1440. This does **not** prove the
export's already-aligned state; do not
shift an already-aligned export again. Missing or ambiguous evidence remains
UNVERIFIABLE. The expected 20 Hz control hold onto 100 Hz controls, actual
coverage, validity, and touch are distinct claims and are not established by
these metadata checks. Exact event provenance requires a separate check;
audio-derived events must never be supplied as model inputs.

Exact family labels from development takes are compared between train and val
within each package and jointly across packages. An exact label in both splits
is a FAIL; missing or ambiguous labels are UNVERIFIABLE. Labels are compared
case-sensitively without normalization, so this check cannot establish that
differently named families are independent. D1's test family labels are not
inspected, so D1-wide grouping cannot PASS even when its development labels are
disjoint. The combined check is explicitly limited to development records.

Matched-pair identity and split membership are not inferred from tag IDs,
take ordering, or filenames: D2 matched pairs remain UNVERIFIABLE. A PASS for
listed development checksums is not evidence that required files are all
present or listed. The separate per-take coverage gate requires at least one
successfully checked listed file for every development take, but does not
establish the required inventory; the checksum-completeness gate remains
UNVERIFIABLE.
None of these checks proves actual control quality, event provenance, or
alignment of audio and controls.
