# Contact D readiness audit (development evidence)

A read-only, fail-closed **development-data** audit. `READY_FOR_DEV` means every
gate below passes. It **never** claims training readiness
(`"training_readiness": "NOT_CLAIMED"` in every report). The implementation was
tested on synthetic fixtures only; the audit itself has not been run on real
data.

```sh
python3 -B scripts/contact_d/readiness.py --d1 /path/to/D1 --d2 /path/to/D2
```

JSON goes to stdout; `READY_FOR_DEV` exits 0, `NOT_READY` exits 1. Each gate is
PASS, FAIL or UNVERIFIABLE (evidence absent, or the gate did not run). Anything
but PASS prevents `READY_FOR_DEV`.

Each package also reports `dataset_role`, copied from the per-take alignment
manifests. The current exports declare
`portable_paired_take_aligned_v1_not_sentire_trainer_ready`. The role is
reported, not gated.

## Fixed inventory

| Set | Takes |
| --- | --- |
| D1 development | 001–024 |
| D1 sealed test | 025–030 |
| D2 development | 031–054 |

`split` requires `manifest.json` to list exactly these takes, with the test set
exactly 025–030, before any payload is read. If either package fails, neither is
opened further.

Sealed take payloads are never opened, hashed or listed, and `safe_read` refuses
any path naming one. The package metadata files (`manifest.json`, `events.csv`,
`SHA256SUMS`) are read and hashed whole, so their sealed lines pass through
memory. On load, sealed manifest rows are reduced to the take ID, split and
family label, and sealed `events.csv` rows are dropped.

## Gates

Per package:

- `checksums`: every listed development file under `raw/` or `ddsp/`, plus
  `manifest.json`, `events.csv` and (D2) `pair_checks.csv`, matches
  `SHA256SUMS`.
- `checksum_completeness`: the required files are all listed. These are the six
  `ddsp/<take>` files, `ticks.jsonl`, `stems.wav` and `stems.wav.sync.csv` under
  `raw/<take>`, and the package files above.
- `alignment`: exact comparison with the fixed geometry (48 kHz, marker 960,
  limiter 480, target start 1440, 960000 samples, 2000 frames at 100 Hz, 400
  ticks) in both manifests, and the `source_provenance` hashes.
- `controls`: the nine channels in fixed order; `controls.csv` is 400 rows on the
  20 Hz grid and `aligned_controls.npz` is exactly its frame-start hold;
  `valid_mask` all true; values finite; `valid` boolean and equal to `gate`;
  `distance_m < 0` exactly when `valid == 0`; the invalid frame count equals both
  declared `invalid_frames`.
- `events`: `events.npz`, both manifests and `events.csv` agree on gong samples
  (target, raw and shared coordinates) and counts; `gong_onset` is the
  next-or-equal frame impulse grid; a gong after the last frame start fails.
- `event_provenance`: rests on raw evidence, not on descriptive text.
  `ticks.jsonl` and `stems.wav.sync.csv` match both `contact.raw_sha256` and
  `SHA256SUMS`, hold sequences 0–399 and agree with `controls.csv` on `valid`.
  Ticks with `gong: true` equal `gong_ticks`; their sync frames minus the first
  equal `events.npz` `gong_samples`; and `distance_m` with `valid` alone replays
  them.
- `audio`: `stems.wav` (six-channel PCM24, same two checksums) has identical
  shared channels 5 and 6, and `audio.wav` (mono PCM16, 960000 frames) equals
  `rint(shared[1440:961440] / 256)` clipped to int16.
- `matched_pairs` (D2 only): each family has exactly two takes with the same
  split and seed and different scenarios; `pair_checks.csv` covers exactly the
  D2 takes and agrees on `scenario` and `split`.

Across both packages:

- `development_family_grouping`: no family label in both train and val.
- `test_family_disjoint`: no D1 test family label (manifest metadata only) among
  the development labels.

### Replay rule

Taken from the tracker in the captured `dance_contact.scd`: an invalid reading
resets; three consecutive readings at or below 0.70 m arm; two consecutive
readings above 0.70 m then fire.

## Limits

All reads use no-follow directory descriptors and reject symlinks, non-regular
and hard-linked files. `.npz` files load from memory with `allow_pickle=False`.
The audit writes nothing. Do not run it on changing or untrusted data: it cannot
exclude concurrent mutation. The checksums are package self-consistency, not an
external signature.
