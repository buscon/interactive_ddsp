# forestPad utility review: event capture and alignment

**Disposition: keep both utilities private and unapproved for use.** This is a
static review of two untracked local files. Their line references describe the
reviewed versions; neither is part of public baseline `c66e5bb`. No utility,
listener, recording or live system was exercised. The checks below are proposals,
not results.

## What the event rows establish

`tests/record_osc.py:28–59` writes `timestamp,osc_address,osc_arg_index,value`.
One callback supplies a single timestamp for all numeric arguments. Indices are
zero-based and retain gaps when booleans or nonnumeric arguments are skipped.
The counter counts callbacks, even those producing no rows.

- **Time:** elapsed host monotonic seconds at dispatch, rounded to six decimals.
  Start mode begins before file and socket setup; first mode starts on the first
  callback, even if it emits nothing. Neither records sender time, hardware event
  time or an audio sample position. Scheduling, queueing and synchronous writes
  can add jitter. UDP can lose, duplicate or reorder packets; without sender
  sequence evidence, loss is unknown. A quiet interval is not proof of loss or
  of an unchanged control.
- **Reader contract:** `c66e5bb:engine_ddsp/paired_take.py:529–568,600–632`
  accepts the header with `timestamp` configured in seconds. It requires finite
  values and declared address/index pairs; the recorder enforces neither.
  Per-channel time must not regress. Rounding can create ties, which the reader
  rejects or resolves by last row according to policy. Its 100 Hz frame-start
  hold cannot restore missing transitions. For independent clocks, use spaced
  fit anchors and a separate verification marker with a predetermined residual
  limit (lines 180–245). One coincident event cannot verify drift.
- **Exposure and completion:** the default IPv4 wildcard bind and catch-all
  dispatcher accept unrelated traffic without sender authentication. Addresses
  and values persist; stderr reveals the endpoint and destination. Exclusive
  creation prevents overwriting but relies on ambient permissions. The file is
  opened before binding, so startup failure can leave an empty or header-only
  file. Flushing per callback does not guarantee durable storage or complete
  rows after interruption. Closing on Ctrl+C does not certify completeness
  (lines 36–68).

## What an alignment peak establishes

`scripts/measure_alignment.py:57–95` correlates the mean-centred absolute
target with the mean-centred gate. It selects the largest signed correlation
within a symmetric window (default ±500 ms). Positive lag means the target
envelope follows the recorded gate. The score uses whole-record energies,
not lag-specific overlap normalization. **This is an envelope association,
not a measurement of physical, transport or limiter latency.** Gate derivation,
slow attack, release tails, overlapping notes and unrelated sustained energy
can all move the peak. Averaging stereo before rectification can cancel
opposite-polarity activity. Compare per-side results and a documented
energy combination; do not silently substitute one estimator for another.

| Zero-based layout | Evidence and consequence |
|---|---|
| Local six-channel “v7” | Gate 5; preFX 0, touch 1/2, master 3. |
| Local seven-channel “v6” | Gate 5; touch 2/3. Channel 0 is labelled preFX despite a comment describing master left. Resolve against the producer before assigning a layer. |
| Publicly documented 13-channel source | `c66e5bb:third_party/polyddsp/polyddsp/data_v7.py:5–6,47–50,142–145` maps 8 to raw sensor, 9 to touch gate, 10 to root frequency (`root_hz`) and 11 to mapped proximity. `docs/FORESTPAD_CALIBRATION_PROTOCOL.md:214` lists 10/8/9 and describes the injected sensor and derived gate, but does not name channel 10. |
| Public five-channel probe | The same protocol (lines 90–105) places output at 0, controls at 1–3 and marker at 4. `scripts/forestpad_stability/characterize_capture.py:112–122` requires five channels, nonempty frames and finite samples. |

Auto-selection rejects counts other than six or seven, but forcing a layout
bypasses that check (local lines 21–54). A forced 13-channel input could
silently use channel 5 as gate. Require an explicit producer schema and exact
count; reject unsupported and mixed layouts. The batch report currently uses
the first layout and pools like-named layers (lines 168–202).

Flat signals get a skip status, but nonfinite samples can evade the energy
check and contaminate the FFT and JSON. An argmax still chooses among weak,
tied, periodic or boundary peaks. Validate nonempty equal lengths, positive
sample rate, finite samples, energies, scores and a finite positive search
bound with adequate overlap. Report invalid or ambiguous cases separately,
with no lag in summaries. Predefine minimum energy, peak separation and
confidence criteria on synthetic examples. Return an explicit insufficient-data
result if none qualify. Resolved paths, filenames and inferred patch labels leak
through reports or console output; direct JSON writes can truncate existing
files (lines 125–154,193–202,238–249).

## Recovery proposal and review evidence

1. **Establish authority first.** Record provenance, authorship, dependency
   licences and permission to reuse or distribute each utility separately.
   Local access grants no publication rights. Obtain separate consent and
   retention, access and deletion rules for any future participant data.
   Timing and control traces can identify sessions even without names.
   Keep originals outside the proposed changes; publish only cleared material.
2. **Review two independent changes.** Specify the event schema and clock
   policy separately from the array estimator and layout registry. Start with
   pure offline interfaces, mock clocks and synthetic arrays. Require explicit
   sender and address/index allowlists, finite bounded values and rejection
   counts. A UDP source allowlist filters traffic but cannot authenticate a
   sender: source addresses can be spoofed. Any later network adapter needs
   separate authorization, loopback
   by default and explicit approval for wider exposure. Check model inputs in
    order `[f0_Hz, raw_proximity, touch_gate]`: Sentire touch derives from raw
    proximity > 0.98. Account for the independently verified capture-path delay
    rather than requiring exact unity or rewriting source events.
3. **Test failure and publication paths.** Inject skipped arguments, ties,
   missing sequence numbers, malformed values, clock drift, failed verification,
   setup failure, interrupted writes and disk errors without opening a socket.
   Compare expected rows and rejection counts with the public reader contract.
   Use a private directory (0700), exclusive partial files (0600), validation,
   flush and sync, then atomic no-clobber publication with a completion record.
   Consumers must reject incomplete sets. Test permissions and collisions.
   Use synthetic IDs only in review outputs; strip paths, endpoint details,
   raw addresses and identifying labels from logs, errors and metadata.
4. **Verify lag independently.** Generate irregular binary pulses with ample
   zero margins. Shift a nonnegative copy by −240, 0 and +240 samples without
   wraparound at 48 kHz; expect −5, 0 and +5 ms respectively, within one sample.
   Cross-check against direct time-domain correlation. Repeat at another rate.
   Include opposite-polarity stereo, attack/release variants, periodic ties,
   window-edge peaks, silence, NaN/Inf and wrong or forced layouts. Require
   bias to be visible, ambiguous cases to abstain and invalid inputs to fail.
5. **Independent sign-off:** provide a reviewer with the proposed sanitized
   diffs, schema, dependency versions, deterministic fixture definitions,
   expected versus observed results, exclusions and strict JSON output.
   Have them reproduce each check and inspect the staged file list for leaks.
   Synthetic agreement alone cannot establish real clock accuracy, physical
   latency, capture reliability or permission for live use.
