# forestPad synthetic trajectory — offline design

Keep the requested **three touches with a sweep**. Proposed phases:

1. Start gate-off, sweep through proximity without touch, and reach mapped
   unity before the first onset.
2. Make two short touches, each followed by a distinct gate-off interval.
   Keep mapped proximity at unity across each onset and release.
3. Sustain the third touch for a target 22 seconds, allowing a one-second
   margin at each end of a 20-second interior window. Release before
   sweeping away and ending gate-off.

This proposes extending the third touch, not replacing the sweep with a
single plateau. Sweep timing and feasibility remain open. If the requested
sweep cannot accommodate the hold, agree on a separate long-touch trial
before changing the protocol.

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

Returned intervals are `[first active, first inactive)` in samples, with
array boundaries at 0 and length. At least one interval must contain
960,000 consecutive samples. One inactive sample splits a run. Check the
returned intervals against the three-touch plan separately; this minimum
check does not certify count, sweep shape or margins.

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
