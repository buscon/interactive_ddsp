# Offline comparison on synthetic arrays

`scripts/forestpad_offline/comparison.py` uses one-dimensional arrays at
48,000 samples/s. All intervals are half-open. Inputs to a pair must have
equal length and finite values. Supply explicit integer slice endpoints.

`synthetic_controls()` returns a constant 220 Hz root, mapped proximity and
binary gate. The standard example has three quarter-second touches starting
at 1, 2 and 3 s in [0,5), an inactive proximity sweep in [5,10), then a
hold in [10,20). Active samples require mapped proximity **exactly 1**;
inactive samples can have any proximity in [0,1], including 1.
`validate_new_controls` checks only mapped proximity and gate. It does
not validate root frequency or the raw sensor.

Historical input order remains **[root Hz, raw sensor, gate]**, channels
**[10,8,9]**. Channel 11 is diagnostic mapped proximity only. The new
fixture is not a historical input adapter. Do not validate, relabel or
judge historical controls with these rules.
Sentire derives touch from raw sensor > 0.98, not mapped proximity exactly 1.
The verified Dataset_v7 recorded gate has a 64-sample delay; other paths must
be timed independently.

## Timing and support

`marker_lag(reference, observed)` requires one isolated nonzero sample in
each synthetic marker vector. It compares positions only, ignoring amplitude
and sign. It cannot establish marker identity or provide evidence of
synchronization. A marker at 164 rather than 100 gives +64:
read observed sample `t + 64` at reference sample `t`. Fix alignment from
independent markers; never optimize it against model output. For equal
length N, `common_crop(N, *lags)` intersects reference support with all
shifted supports. `aligned_view` rejects out-of-range reads.

`reconstruct(continuous, transient)` sums at zero offset by default.
It raises `ValueError` if any float64 sum is nonfinite, even for finite inputs.
Only `advance_continuous=True` selects `continuous[960:] + transient[:-960]`.
That result starts at reference zero and loses its last 960 samples. Include
960 as a parallel support constraint when comparing it to other arrays:

```python
from scripts.forestpad_offline.comparison import (
    aligned_view, common_crop, extended_windows, reconstruct, synthetic_controls,
)

root, mapped, gate = synthetic_controls(extended=True)
crop = common_crop(len(root), -64, 256, 960)
mix = reconstruct(mapped, gate, advance_continuous=True)  # toy stems
views = (aligned_view(mapped, crop, -64), aligned_view(gate, crop, 256), mix[crop])
windows = extended_windows(mapped, gate, crop)
segments = [[view[w] for w in windows] for view in views]
```

64, 256 and 960 samples are independent examples, **never additive**
corrections. No wrapping, padding or second advance of the mix.

The extended fixture holds from 10 to 30 s. Before cropping, require a
unique longest run of at least 960,000 consecutive active samples. The
standard ten-second hold is insufficient. Windows [1,3), [7,9), [17,19)
seconds from the original hold onset must each lie entirely inside common
support. Returned slices index the cropped arrays; no clipping or rebasing
the onset to the first surviving sample.

Synthetic checks establish no model, clock or routing readiness and grant
no authorization for live work.
