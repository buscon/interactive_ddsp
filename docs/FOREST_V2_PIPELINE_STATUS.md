# Forest DDSP v2: pipeline status and handoff

## Status

Tasks 1 and 2 prepare a noise-only model and its training/evaluation pipeline.
They do **not** constitute a full v2 training run, a trained deployment model,
or evidence that the result sounds natural. A two-step CUDA run and restricted
evaluations were integration smoke tests only. Full training, held-out evaluation,
real-time SuperCollider verification, and human listening remain outstanding.

The original v1 trained export is documented in `docs/FOREST_DEPLOYMENT.md`.
Its macOS nn.ar test passed, but the listener reported that it did not sound
very natural. Do not treat the v1 spectral metrics or the smoke metrics below as
evidence that the proposed v2 architecture improves perceived quality.

## Changes

- `engine_ddsp/sensor_ddsp.py`: an optional `noise_only` mode disables harmonic
  synthesis while keeping the default harmonic-plus-noise path. Noise-only mode
  uses a gentler initial noise-band bias slope.
- `scripts/export_sentire_nn.py` and `scripts/forest/export_forest_nn.py`:
  propagate noise-only mode to the nn.ar-compatible streaming exporter and test
  parity with the training model. A peak guard rejects unreliable inverse-tanh
  parity comparisons. This guard concerns actual model output; bounding data
  peaks alone does not guarantee export parity.
- `scripts/forest/train_forest_ddsp.py`: optional per-recording gain, an
  optional train-only segment crest-factor screen, a peak gain cap, a frame
  log-RMS loss option, sound-ID mapping, and isolated run directories.
- `scripts/forest/eval_forest_ddsp.py`: common evaluation loss mode, consistent
  sound IDs, raw and normalized-basis metrics and separate evaluation output.
- `configs/forest_ddsp_v2_noise.yaml`: proposed 129-band noise-only experiment.
  `tests/test_forest_noise_only.py` and `tests/test_forest_norm_eval.py` cover
  the changes. Existing defaults preserve v1 operation.

## Data, screening and gain

The manifest at `/tmp/opencode/forest-ddsp-data/forest_manifest_prepared.json`
records splits by original recording, before windowing. The smoke-test manifest
had 34 active ten-second segments: 22 train, 6 validation and 6 test. V2's
configured screening excludes active **training** segments with peak/RMS crest
factor greater than 26 dB, leaving 18 training segments:

| Screened filename | Crest factor |
|---|---:|
| `train_822812_250.0.npz` | 35.03 dB |
| `train_822812_260.0.npz` | 28.38 dB |
| `train_830641_180.0.npz` | 33.73 dB |
| `train_830641_280.0.npz` | 35.90 dB |

This is a numerical screening rule, **not an auditory determination** that a
segment is handling noise. The excluded segments should be auditioned before
deciding they should be discarded. Validation and test segments are not screened.

For each recording, gain is calculated from its own retained segments to target
−23 dBFS RMS, with a maximum gain of 35.5 dB and a maximum post-gain peak of
−1 dBFS. The cap can prevent reaching the target on another dataset. The smoke
run reached the target for all six recordings; the largest post-gain peak was
−1.94 dBFS. Logs are written as `gains.json` and `screened_segments.json` in
the new run directory. The audio itself is not destructively rewritten.

Train sound IDs are determined from the sorted active training-recording IDs:
0=822797, 1=822812, 2=830641, 3=830645. Unseen validation/test recordings
use trained ID 0, rather than an untrained embedding. The sensor proxy remains
the existing per-segment normalized audio-derived envelope; this experiment does
not fix its weak or potentially inconsistent physical interpretation.

## Evaluation and compatibility

The v2 configuration enables `noise_only`, 129 noise bands and frame-level
log-RMS loss. Configured onset weighting is disabled because this trainer did not
call the model's onset-weighted curriculum in v1.

Evaluation defaults to a shared `frame_log` RMS metric and records the metric
mode. For comparison on the same normalized basis, predictions from an
unnormalized model are scaled by the recording gain along with the target;
predictions from a normalized model are unscaled for raw-basis reporting.
Matching a numerical loss is not a substitute for listening. The validation and
test recording gains are computed from each recording's own segments, so this
is a documented per-recording normalization protocol, not a fully unseen
recording-level calibration.

Known reporting caveats:

1. `gains.json` reports `n_segments_excluded` including both segments already
   filtered by the manifest and newly crest-screened segments. Use
   `screened_segments.json` to identify the new exclusions.
2. With `eval_forest_ddsp.py --norm-from <run_dir>`, stored `gain` and `gain_db`
   can replace calculated values without refreshing ancillary train-recording
   peak/count metadata in the evaluation JSON. Treat those diagnostics as
   potentially stale. The reviewed smoke validation/test metrics used their
   expected gains.

## Verification completed

- Targeted integration tests: 25 passed across `tests/test_forest_norm_eval.py`,
  `tests/test_forest_noise_only.py` and `tests/test_generic_ddsp.py`; PyTorch
  emitted a TorchScript deprecation warning.
- Independent t12/Agy integration review: `/tmp/opencode/forest-noise/REVIEW_task2_integration.md`.
  This is a local, temporary artifact, not part of the repository.
- On the merged branch, the reviewer reported v1 checkpoint exporter parity
  maximum absolute difference `1.135e-06`, and the two-step v2 smoke checkpoint
  parity `3.492e-10` for both step-block and nn.ar forward paths.
- The two-step smoke log and one-segment-per-split eval artifacts are under
  `/tmp/opencode/forest-noise/task2-revision/`; those temporary paths may not
  exist on another computer and are not a substitute for a full experiment.
- No trained v2 checkpoint has been validated by a live scsynth listening test.

## Reproducible next steps — do not run as an implicit approval

Before any full experiment, have the session's user-selected high-level reviewer
review the run plan and independently review results against raw artifacts, per
`AGENTS.md`. Audition the source recordings and screened segments. Check the
manifest, paths and GPU availability. Use a fresh run name: the trainer refuses
to reuse an existing run directory or write into `forest_pilot_v1`.

The proposed training command, **not yet run as a full experiment**, is:

```bash
python3 scripts/forest/train_forest_ddsp.py \
  --config configs/forest_ddsp_v2_noise.yaml --name forest_v2_noise
```

Inspect `gains.json`, `screened_segments.json`, `train_log.csv`, checkpoint
existence and output peaks. Compare against v1 with the same evaluation mode and
normalization basis, using `scripts/forest/eval_forest_ddsp.py --help` for the
current CLI and a fresh output directory. Export via
`scripts/forest/export_forest_nn.py`, run parity on the actual trained checkpoint,
then verify the exported nn.ar ABI and safe levels in scsynth on the target
machine. Listen to matched-level original/v1/v2 renders before making quality
claims. Do not use the v1 listening helper's +36 dB gain blindly for a newly
normalized model; begin at a low monitoring level.

## Version history

Task 1 feature `9ad4492` was merged at `f6af9e0`. Task 2 candidate `b4d6cc4`
and corrective follow-up `7eb2182` were merged at `8a23f1c`. These are local
Git commit identifiers; consult `git log` for complete ancestry.
