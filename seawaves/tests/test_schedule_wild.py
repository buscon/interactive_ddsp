"""Exact frame-clock regression for the reviewed wild-wave schedule."""
import torch


def test_sustained_hold_schedule_and_plateau():
    from seawaves.common.controls_wild import WildScheduler

    scheduler = torch.jit.script(WildScheduler())
    state = scheduler.initial_state()
    events = []
    for frame in range(10001):
        started, state = scheduler.step(True, state)
        if started:
            events.append(frame)
        if frame == 7500:
            assert len(events) == 31
            assert int(state[1]) == 45000
    assert events[0:2] == [0, 562]
    assert all(frame in events for frame in (2500, 5000, 7500))
    assert len(events) == 47
    assert events[-1] == 10000


def test_suppressed_edge_and_release_reset():
    from seawaves.common.controls_wild import WildScheduler

    scheduler = WildScheduler()
    state = scheduler.initial_state()
    started, state = scheduler.step(True, state)
    assert started
    started, state = scheduler.step(False, state)
    assert not started
    started, state = scheduler.step(True, state)
    assert not started
    assert int(state[0]) == 0 and int(state[1]) == 0
    for _ in range(124):
        _, state = scheduler.step(False, state)
    started, state = scheduler.step(True, state)
    assert started
