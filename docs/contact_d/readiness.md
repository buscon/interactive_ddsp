# Contact D readiness audit (development evidence)

This is a read-only, fail-closed **development-data** audit. It distinguishes
`READY_FOR_DEV` (every development evidence gate passes) from any
training-readiness claim, which it **never makes**
(`"training_readiness": "NOT_CLAIMED"` in every report). No real-data audit
was run as part of this implementation; development used synthetic fixtures.
The real development-only run happens separately after independent review.

Run with explicit package directories (no paths are hardcoded):

```sh
python3 -B scripts/contact_d/readiness.py --d1 /path/to/D1 --d2 /path/to/D2
```

JSON goes to stdout; `READY_FOR_DEV` exits 0, `NOT_READY` exits 1. Every
check is PASS, FAIL, or UNVERIFIABLE; any FAIL or UNVERIFIABLE in a gate
prevents `READY_FOR_DEV`.

## Status and caveats

`status` is `READY_FOR_DEV` only when all gates below PASS in both packages
and the joint development family grouping PASSes. Two caveats are always
reported prominently at the top level and never block `READY_FOR_DEV`, but
they are never lifted either:

- `sealed_test_family_uninspected` (UNVERIFIABLE): D1 test takes 025–030
  are never opened, hashed, or listed; only take/split label metadata is
  read from their manifest rows, and their family labels are not inspected.
- `acoustic_alignment_diagnostic` (UNVERIFIABLE): `audio.wav` payloads are
  checksummed but never acoustically compared against the raw shared stems.
  Alignment evidence is metadata-only; no correction is ever applied, let
  alone twice.

## Gates

Per package (D1 and D2):

- `split` — both manifests must validate before any payload is touched: D1
  must have exactly six test labels, D2 none; train and val nonempty; no
  cross-package take identity collision. Test rows contribute take/split
  label metadata only.
- `checksums` — every listed development file under `raw/<dev-take>/` or
  `ddsp/<dev-take>/` is opened via `safe_read` and hashed; sealed entries are
  counted (`skipped_test_entries`) and skipped, never opened.
- `checksum_take_coverage` — every development take has at least one
  verified listed file (not file completeness).
- `checksum_completeness` — the explicit required inventory
  (`aligned_controls.npz`, `alignment_manifest.json`, `audio.wav`,
  `controls.csv`, `events.npz`, `take.json` under each allowlisted dev take)
  must be present in `SHA256SUMS` and verified. A missing required entry is
  FAIL; a listed-but-unreadable required file stays UNVERIFIABLE.
- `raw_alignment_metadata` and `per_take_alignment` — the signed marker 960
  plus limiter 480 give raw target start 1440 at 48 kHz. Per-take
  `alignment_manifest.json` fields are validated and cross-checked against
  the package manifest (`first_marker`, `end_frame`, `limiter_latency`,
  `audio_start`, `audio_end`, gong fields, frame grid, `audio_sample_bounds`,
  `frame_sampling_convention`, `source_provenance` payload hashes). A
  double-shift (`audio_start` 2880 or 0) or a wrong-sign shift
  (`marker - limiter`) is FAIL; any other inconsistency among valid integer
  fields is FAIL; missing or consistent-but-noncanonical values are
  UNVERIFIABLE. The audit never shifts anything itself, so a correction can
  never be applied twice.
- `controls_hold` — the 100 Hz frame-start zero-order hold is reconstructed
  from the 20 Hz timestamped `controls.csv` rows (each observation holds the
  five frames `[5i, 5i+5)`, boundaries included, mapped by its own timestamp
  so a one-frame shift is caught) and compared against
  `aligned_controls.npz`. NaN/Inf anywhere is FAIL. `valid`/`gate` must be
  boolean tracking-validity channels that agree with each other; `valid_mask`
  is state coverage and must not equal the broadcast of `valid`, `gate`, or
  any touch channel (conflation is FAIL) and must report full coverage.
  `frame_times_s` must be the 100 Hz grid and `audio_sample_bounds` must be
  `[0, n_frames * block]`.
- `events_coordinates` — target-relative (`events.npz` `gong_samples`,
  `contact.gong_samples`, `validation.gong_samples`), raw marker
  (`manifest.json` `gong_frames` = target + `first_marker`), and shared-stem
  (package `events.csv` `raw_shared_sample` = `raw_gong_sample` +
  `limiter_latency`) coordinates are distinguished and must be mutually
  consistent; `gong_onset` must be the next-or-equal frame-start impulse grid;
  `contact.events_sha256` must match the `events.npz` bytes.
- `event_provenance` — audio-derived event provenance is rejected as model
  input (FAIL); a declared non-audio origin (events file, tracker, sensor,
  OSC, ticks, markers) is PASS; anything ambiguous or undeclared is
  UNVERIFIABLE.
- `family_grouping` — exact development family labels must be disjoint
  across train and val within the package (and jointly across packages via
  `development_family_grouping`), compared case-sensitively without
  normalization.
- `matched_pairs` (D2) — `pair_checks.csv` has no pair ID column; pair
  membership is derived from adjacent rows plus the family/split equality
  assertion verified in the source of `reproduction/review.py`
  (`if j%2==0: assert row['family']==s[j+1]['family'] and
  row['split']==s[j+1]['split']`), cross-checked against the manifest
  family labels and the scenario prefix. A pair straddling train/val or any
  reference to a sealed 025–030 take is FAIL; a family or scenario-prefix
  mismatch leaves matched-pair identity UNVERIFIABLE. D1 declares no matched
  pairs; an unexpected `pair_checks.csv` there stays UNVERIFIABLE.

## Safety rules

All reads go through `safe_read` (no-follow directory-descriptor traversal;
symlinks, non-regular files, and hard-linked files rejected). `.npz` files
are loaded strictly via `np.load(io.BytesIO(safe_read(...)), allow_pickle=False)`;
`np.load(path)` and `allow_pickle=True` never occur, and `raw/`/`ddsp/` are
never listed, globbed, or scanned — only explicit required-file lists per
allowlisted development take are read. Sealed D1 test takes 025–030 are
never opened, hashed, or listed. Dataset paths are passed explicitly on the
CLI; the audit writes nothing and prints the report to stdout only. Do not
run it against actively changing or untrusted datasets: concurrent mutation
and independent copies cannot be excluded by this audit.
