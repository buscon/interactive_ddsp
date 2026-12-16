"""Atomic validation of synthetic, in-memory control events."""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Event:
    address: str
    index: int
    value: float
    timestamp_ns: int
    clock: str


class InvalidBatch(ValueError):
    """First error; rejected_count includes every row withheld from the caller."""

    def __init__(self, reason: str, rejected_count: int, position: int | None = None):
        self.rejected_count = rejected_count
        self.position = position
        super().__init__(reason if position is None else f"row {position}: {reason}")


def validate_events(
    rows: list[dict], touch_to_proximity: tuple[int, ...], *, check_touch: bool = False
) -> tuple[Event, ...]:
    """Validate in input order. Raise InvalidBatch instead of returning partial data."""
    if type(rows) is not list or not rows:
        raise InvalidBatch("expected nonempty list", 0)
    count = len(rows)
    if type(check_touch) is not bool:
        raise InvalidBatch("expected boolean check_touch", count)
    mapping = touch_to_proximity
    if (
        type(mapping) is not tuple
        or not mapping
        or any(type(i) is not int or not 0 <= i < len(mapping) for i in mapping)
        or len(set(mapping)) != len(mapping)
    ):
        raise InvalidBatch("expected nonempty index permutation", count)

    events = []
    previous_ns = 0
    # Track both controls in proximity-index space, so only one pair changes per row.
    active = [False] * len(mapping)
    proximity = [0.0] * len(mapping)
    for pos, row in enumerate(rows):
        if (
            type(row) is not dict
            or any(type(k) is not str for k in row)
            or row.keys() != Event.__annotations__.keys()
        ):
            raise InvalidBatch("invalid event fields", count, pos)
        clock, ns = row["clock"], row["timestamp_ns"]
        if type(clock) is not str or clock != "synthetic-relative":
            raise InvalidBatch("invalid clock", count, pos)
        if type(ns) is not int or not previous_ns <= ns < 2**63:
            raise InvalidBatch("invalid or decreasing timestamp", count, pos)
        previous_ns = ns

        address, index, value = row["address"], row["index"], row["value"]
        if type(address) is not str or address not in ("/touch", "/proximity"):
            raise InvalidBatch("unknown address", count, pos)
        if type(index) is not int or not 0 <= index < len(mapping):
            raise InvalidBatch("invalid index", count, pos)
        if (
            (type(value) is not int and type(value) is not float)
            or not 0 <= value <= 1
            or not isfinite(value)
            or (address == "/touch" and value not in (0, 1))
        ):
            raise InvalidBatch("invalid value", count, pos)

        if check_touch:
            if address == "/touch":
                pair = mapping[index]
                active[pair] = value == 1
            else:
                pair = index
                proximity[pair] = value
            if active[pair] and proximity[pair] != 1:
                raise InvalidBatch("touch/proximity coupling violation", count, pos)
        events.append(Event(address, index, float(value), ns, clock))
    return tuple(events)
