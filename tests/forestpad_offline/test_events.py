import math
from itertools import permutations

import pytest

from scripts.forestpad_offline.events import InvalidBatch, validate_events


def row(address="/proximity", index=0, value=1, ns=0):
    return dict(address=address, index=index, value=value,
                timestamp_ns=ns, clock="synthetic-relative")


def test_generated_sequences_and_late_failure():
    for mapping in permutations(range(3)):
        rows = []
        for i, p in enumerate(mapping):
            rows.extend([row(index=p, ns=i), row("/touch", i, ns=i),
                         row("/touch", i, 0, i), row(index=p, value=0, ns=i)])
        before = [r.copy() for r in rows]
        result = validate_events(rows, mapping, check_touch=True)
        assert result == validate_events(rows, mapping, check_touch=True)
        assert rows == before
        assert [(e.address, e.index, e.value, e.timestamp_ns) for e in result] == [
            (r["address"], r["index"], r["value"], r["timestamp_ns"]) for r in rows
        ]
        rows.append(row(ns=1))
        with pytest.raises(InvalidBatch) as caught:
            validate_events(rows, mapping, check_touch=True)
        assert caught.value.position == len(rows) - 1
        assert caught.value.rejected_count == len(rows)


@pytest.mark.parametrize("batch", [None, {}, "abc", (), [], iter([])])
def test_no_implicit_batch_conversion(batch):
    with pytest.raises(InvalidBatch) as caught:
        validate_events(batch, (0,))
    assert caught.value.rejected_count == 0
    assert caught.value.position is None


@pytest.mark.parametrize("mapping", [None, [], [0], (), (False,), (0.0,), ("0",),
                                     (0, 0), (-1,), (1,), ([],)])
def test_mapping_must_be_permutation(mapping):
    with pytest.raises(InvalidBatch) as caught:
        validate_events([row()], mapping)
    assert caught.value.rejected_count == 1
    assert caught.value.position is None


@pytest.mark.parametrize("flag", [0, 1, None, "false"])
def test_strict_switch(flag):
    with pytest.raises(InvalidBatch):
        validate_events([row()], (0,), check_touch=flag)


def malformed():
    class Number(float):
        pass

    yield row(value=Number(1))
    yield from [None, [], (), 0, "row", dict(row(), extra=1), {**row(), 1: True}]
    for key in row():
        incomplete = row()
        del incomplete[key]
        yield incomplete
        for bad in (None, False, True, [], {}, "1", math.nan, math.inf, -math.inf):
            yield {**row(), key: bad}
    for address in ("", "touch", "/Touch", "/touch/0", "/touch ", "/other"):
        yield row(address)
    for bad in (-1, 1.0, 2**63):
        yield row(ns=bad)
    for bad in (-1, 1, 0.0):
        yield row(index=bad)
    for bad in (-0.01, 1.001, 10**400):
        yield row(value=bad)
    yield row("/touch", value=0.99)
    yield dict(row(), clock="unix")
    yield dict(row(), clock="synthetic-relative ")


@pytest.mark.parametrize("bad", list(malformed()))
def test_invalid_row_aborts_valid_prefix_and_suffix(bad):
    with pytest.raises(InvalidBatch) as caught:
        validate_events([row(), bad, row()], (0,))
    assert caught.value.position == 1
    assert caught.value.rejected_count == 3


def test_ties_and_held_state():
    touch = row("/touch", value=1.0)
    high = row(index=1)
    low = row(index=1, value=math.nextafter(1, 0), ns=2)
    release = row("/touch", value=0.0, ns=2)
    mapping = (1, 0)
    assert validate_events([touch], mapping)
    for rows in ([high], [low], [high, touch, touch, row(value=0), release, low]):
        assert validate_events(rows, mapping, check_touch=True)
    for rows in ([touch, high], [row(), touch], [high, touch, low, release],
                 [low, row("/touch", ns=3)], [row(), high, touch, row("/touch", 1),
                                              release, row(value=0, ns=3)]):
        with pytest.raises(InvalidBatch, match="coupling"):
            validate_events(rows, mapping, check_touch=True)
