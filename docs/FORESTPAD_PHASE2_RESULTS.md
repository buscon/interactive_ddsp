# forestPad Phase 2: offline characterization results

Status: offline characterization completed; live calibration and stability
testing remain unexecuted. This record does not claim a stability pass.

## Work and provenance

- The reviewed characterization interface is in `FORESTPAD_CHARACTERIZATION_SPEC.md`.
- The standalone analyzer and tests were integrated locally at
  `c935b9143a4947c4749a1a7c04eb03680fbbd9c8`. Gemini Neon independently
  reviewed the implementation, merge, tests, and archive results.
- Integrated offline tests: 211 passed (39 characterization, 65 stability,
  80 monitored, 27 observer); raw log `/tmp/opencode/phase2-integrated-test.log`.
- Durable descriptive results, input hashes, command, and output checksums:
  `/home/marcello/Documents/polyddsp-runs/forestpad-phase2-characterization-20261214/`.
- The source archive is
  `/home/marcello/Documents/polyddsp-runs/forestpad-milestone-20261214/`.
  Its 15 checksums passed before and after the analysis.

## Verified single-capture observations

- Five-channel FLOAT WAV, 48 kHz, 865,024 frames, 18.021333 s; all samples finite.
- Audio channel 0: absolute peak 0.3874260187, whole-file RMS 0.0772402170;
  first nonzero frame 9,152. These are descriptive, not acceptance thresholds.
- Marker channel 4: one positive step greater than 0.5. Exact nonzero support
  is frames 512–1,023 inclusive; values at least 0.99 occupy frames 512–770.
  Definitions differ, so these spans describe the same marker.
- Reported maximum scsynth RSS is 296,772 KiB across 272 samples; no retained
  RSS time series is available to establish a leak or growth rate.
- The source run was INCONCLUSIVE. Its approximately 18-second listening
  milestone does not establish 200-cycle stability or a ten-minute soak.

## Issues, safeguards, and remaining work

- No live JACK, playback, training, or physical-controller validation was
  performed in this phase. Original control signals were not modified.
- A prior test agent accidentally created the untracked file
  `/home/marcello/Documents/interactive_ddsp/tests/test_characterize_capture.py`
  in the protected starting checkout. Its SHA-256 is
  `6dc712e5315a3565c2bdd092b2f3a23281832f477798d20fe7fe8fbee861cf77`.
  It was left untouched and may be discovered by pytest in that checkout;
  its cleanup requires separate user approval.
- Further work requires calibrated acceptance criteria and separately reviewed,
  authorized live tests. The measurements here alone cannot establish
  clock drift, dropout-free operation, long-duration resource behavior, or
  physical-controller performance.
- All integration is local. No push, pull request, or merge to the dirty
  starting checkout was performed.
