# Integer lag between two mono arrays

`scripts.forestpad_offline.alignment.estimate_lag` takes two nonempty, finite,
real 1-D arrays sampled on the same grid. Select a channel explicitly upstream.
The function performs no I/O, resampling, channel inference or signal shifting.

```python
import numpy as np
from scripts.forestpad_offline.alignment import estimate_lag

x = np.random.default_rng(42).normal(size=1024)
y = np.pad(-x, (12, 0))
peak = estimate_lag(x, y, max_lag=32)
assert peak.lag_samples == 12 and peak.score < 0
```

Positive `k` means the observed pattern occurs later: compare `x[i]` with
`y[i+k]`. Divide `k` by the common sample rate in Hz for seconds. A negative
score indicates reversed polarity. Neither the sign nor the magnitude of the
lag establishes physical latency. Repetition, drift, filtering, unrelated
signals and delays outside the search can produce misleading matches.

The search covers integer lags from `-max_lag` to `+max_lag` inclusive.
Each lag uses only the actual overlap, with no wraparound or added padding.
`overlap` reports its sample count. Each side is independently scaled by its
peak magnitude, centered and normalized to unit length in float64. Zero or
near-constant windows (centered RMS at most 32 machine epsilons after scaling)
are skipped. The signed dot product is Pearson correlation in `[-1, 1]`.

Invalid inputs and rejected estimates raise `ValueError`. Choose thresholds
for the signals and search range; defaults are illustrative, not calibrated.

| Keyword | Default | Rule |
|---|---:|---|
| `max_lag` | required | Positive integer, in samples |
| `min_overlap` | 32 | Integer ≥ 3; require at least this many paired samples |
| `min_fraction` | 0.5 | Also require this fraction of the shorter array, rounded up |
| `min_score` | 0.6 | Minimum absolute correlation |
| `min_margin` | 0.05 | Minimum difference between the two largest absolute correlations |
| `boundary_guard` | 1 | Minimum distance in samples from both outermost scorable lags |

Fraction, score and margin thresholds lie in `[0, 1]`. At least three lags
must be scorable. The guard is a positive integer; a winner at an effective
or configured endpoint always fails. Every other lag competes, including
adjacent samples and opposite polarities. `margin` reports the winning gap;
ties within `1e-12` always fail. Broad peaks can therefore be rejected even
when the signals are related. Rejection never substitutes a zero delay.

The direct search is intended for bounded windows: work scales with the sum
of the overlap lengths across searched lags.
