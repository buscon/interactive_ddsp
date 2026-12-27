# Offline synthetic event validation

`scripts.forestpad_offline.events.validate_events(rows, touch_to_proximity, *,
check_touch=False)` validates one nonempty built-in list in memory. Example:

```python
from scripts.forestpad_offline.events import validate_events

stamp = {"clock": "synthetic-relative", "timestamp_ns": 10}
events = validate_events([
    dict(stamp, address="/proximity", index=1, value=1),
    dict(stamp, address="/touch", index=0, value=1),
], (1, 0), check_touch=True)
```

Each row must be a plain dict with exactly the five string keys shown.
Use built-in types only. There is no string parsing, clipping or boolean-to-number
conversion. `check_touch` itself must be a bool.

- `clock` must be the literal string `synthetic-relative`. `timestamp_ns` is an
  integer offset from a single synthetic batch origin, in `[0, 2**63)`. Times
  must be nondecreasing. Ties execute sequentially in list order, without sorting,
  grouping or deduplication.
- `touch_to_proximity` must be a nonempty tuple permuting integer indices
  `0..N-1`, where N is its length. Both addresses require an integer `index`
  in that range. Touch `i` maps to proximity `touch_to_proximity[i]`.
- `address` is exactly `/touch` (value 0 or 1) or `/proximity` (inclusive
  range 0 to 1). Values must be finite ints or floats.
- With `check_touch=True`, both controls start at zero on every call. Each
  update holds until replaced; repeats are legal. After **each** row, every
  active touch requires its mapped proximity to equal 1 exactly. Raise proximity
  before pressing and release before lowering, even at tied times. Proximity
  alone is valid. An active final touch needs no invented release. The default
  checks schema and ordering only.

This exact-unity check is a synthetic OSC fixture convention, not Sentire's
raw-sensor touch rule (> 0.98); it cannot validate recorded detector timing.

Success returns a tuple of frozen `Event` records in input order with float
values. On failure, `InvalidBatch` (a `ValueError`) exposes the first failing
zero-based `position` (`None` for configuration or batch errors) and
`rejected_count`: the entire list length, zero for non-list or empty input.
This counts withheld rows, not independent faults. No partial result is returned.

This independently defined synthetic schema does not establish hardware addresses,
sender authenticity, clock synchronization, event completeness or state outside
the supplied sequence. It performs no transport or media I/O. Rights to external
materials and data are unverified; the tests generate their own inputs.

CPU-only check from the repository root:

```sh
python3 -m pytest -q tests/forestpad_offline/test_events.py
```
