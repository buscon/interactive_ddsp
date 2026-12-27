# forestPad synthetic trajectory — offline design

## Standard requested example (approximately 20 seconds)

1. **0–5 s:** three distinct touches, separated by gate-off intervals.
2. **5–10 s:** proximity sweep without touch.
3. **10–20 s:** sustained touch, separate from the three earlier touches.

## Separate extended matched comparison

The standard example's final hold lasts 10 seconds. It cannot meet the
matched comparison's requirement of **at least 20 seconds of uninterrupted
touch**. The comparison needs a separate, longer file. For example, keeping
the first two phases would put the hold at 10–30 s at minimum, with extra
time for margins and release. This is a proposal requiring separate approval.
Neither trajectory's feasibility is established. Do not alter the standard
example or substitute the extended comparison without authorization.

## What the offline check establishes

`scripts/forestpad_investigation/trajectory.py::validate_synthetic` takes
new synthetic, equal-length, finite 1-D arrays keyed by zero-based channel
number and an explicit sample rate of 48,000 Hz. As established in
[01-provenance](01-provenance.md), the historical model input order is
root Hz (10), **raw sensor (8)**, gate (9). Mapped proximity (11) is a
separate diagnostic for coupling. Never substitute it for 8. Separate
storage cannot prove that the caller labelled the signals correctly.

For the synthetic 0/1 gate, the midpoint **≥ 0.5** is active. This is a gate
readout convention, not a sensor detector threshold. At every active sample,
including short touches, channel 11 must equal 1 (absolute and relative
tolerance zero: the intended constant is exactly representable). Any
proximity is allowed while inactive. No edge grace, shifting or repair.
This is a synthetic-validator convention, not the Sentire detector rule:
touch derives from raw sensor > 0.98, and the verified Dataset_v7 gate lags
the raw sensor by 64 samples. Other capture paths require separate timing checks.

Returned intervals are `[first active, first inactive)` in samples, with
array boundaries at 0 and length. At least one interval must contain
960,000 consecutive samples. One inactive sample splits a run. This minimum
is for the matched comparison; the standard example alone will fail it by
design. The validator permits any phase order and does not verify either
example's touch count, timing, sweep shape or margins.

## Feasibility and authorization

The actual detector may activate before delayed mapped proximity reaches
unity or remain active after it falls. A passing synthetic example proves
neither achievable timing nor alignment. A future review must establish
detector behavior, units, clock and channel alignment, then verify the
actual new traces sample by sample. Stop on uncertainty or mismatch.
Historical recordings are outside this check.

See `4564367:scripts/sustained_touch/forestpad_reference/README.md` for
the reference design. New capture and routing require separate safety
review and authorization. No shared JACK changes. This check uses no
audio, checkpoints or held-out material.
