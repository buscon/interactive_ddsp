# Offline capture characterization: interface specification

Status: reviewed plan; interface frozen for test-first implementation.
This tool describes files; it must not evaluate stability.

## Interface

Python module: `scripts/forestpad_stability/characterize_capture.py`.

```python
def characterize(capture, report, progress, meta, *, block_frames=262144,
                 max_runs=100) -> dict:
    """Read input paths without modifying them; return the schema below."""
```

The CLI accepts required `--capture`, `--report`, `--progress`, `--meta`, and
`--out-json` path arguments. It creates a new JSON output exclusively; it must
not overwrite a file or write into the capture's source directory. Invalid
input, malformed/nonfinite audio, or an existing output is an error, not a
stability verdict. No JACK, subprocess, playback, model loading, or full-file
audio reads. Stream audio in blocks of at most `block_frames`; preserve run
boundaries across blocks. Do not compare sensor and touch channels.

## JSON schema (all indices zero-based and inclusive)

- `schema_version`: integer `1`.
- `descriptive_only`: boolean `true`.
- `runtime_pass_disabled`: boolean `true`.
- `capture`: `sample_rate`, `channels`, `frames`, `duration_s`, `format`,
  `subtype`, and `all_finite`. Require five channels.
- `audio`: `peak_abs`, `rms`, `first_activity_frame` with keys `nonzero`,
  `gt_1e-6`, `gt_1e-4`, `gt_1e-3` (integer or null); `zero_runs` and
  `near_silence_runs`. A zero run is consecutive samples exactly zero; a
  near-silence run has absolute value < 1e-4 and at least 256 frames.
- `marker`: `peak`, `positive_steps_gt_0_5`, and `regions`, whose keys are
  `eq_1`, `ge_0_99`, `ge_0_5`, `nonzero`.
- Every run/region summary has `count` (all qualifying contiguous runs),
  `sample_count` (sum of their frame counts), `runs` (up to `max_runs`
  objects with integer `start` and `end`), and `truncated` (boolean).
- `timing`: `capture_duration_s`, `capture_closed_wall_s` (number or null
  from progress), `supervisor_wall_clock_s` (number or null from report),
  and `clock_drift_concluded` set to false. These fields describe separate
  clocks and intervals; do not subtract them.
- `resources`: `scsynth_rss_kib_max` and `scsynth_rss_samples` (number or
  null, from report `monitoring`), and `rss_time_series_available` false.

Output fields are measurements, not thresholds for success. Report missing
optional metadata as null. Do not label results PASS or FAIL. Error exits must
not leave a partial output. Default JSON is deterministic for the same inputs.

## Test and integration sequence

1. Local `ollama-local/qwen3-coder-30b-orpheus`: write only
   `tests/test_characterize_capture.py`, using generated small WAVs in pytest
   temporary directories. Test streaming boundaries, run truncation, explicit
   definitions, malformed input, nonfinite input, overwrite and no source
   writes. Commit tests locally and demonstrate expected red before code exists.
2. SAIA `saia/qwen3-coder-next`: start from the tests commit and write only the
   module. Follow this interface exactly; commit locally after green tests.
3. Independently review tests, script, raw logs and outputs with Gemini Neon
   before local-only integration. Do not edit the existing harness or verifier.
4. Analyze the existing archive into a fresh durable directory outside the
   source archive. Preserve input SHA-256s, commands, script commit, output
   hashes and results in a manifest. Never overwrite an existing output.

If a new apparent contradiction appears, stop and ask Marcello before
assuming or investigating it. No live audio, training, push, PR, or merge to
the protected starting checkout.
