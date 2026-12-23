"""Tests for the multi-voice forestPad model.

Reference numbers come from outside the code under test: scsynth 3.13.0 NRT
renders (IEnvGen, EnvGen, Lag), voice_formulas.md, brute-force numpy, or the
recorded v7 TRAIN takes. Val/test takes and the held-out recording are never
read.
"""
import io
import math
import sys
import os
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from polyddsp import data_v7
from polyddsp.model.additive import angular_cumsum
from polyddsp.model.multivoice import (
    FRAME_HOP, NO_EDGE, SR, SentireMultiVoiceDDSP, forest_ratio_table,
    initial_state, one_pole_lag, phase_accumulate, recent_edges,
    stem_losses, three_stem_loss, timer_from_edges, touch_envelope,
    upsample_controls)
from polyddsp.model.sentire_envelope import SentireEnvelope, sentire_envelope

DATA_ROOT = os.environ.get("POLYDDSP_DATA_ROOT", "/path/to/Recordings/Dataset_v7_13ch_20261210")
V, H = 14, 8
needs_data = pytest.mark.skipif(not Path(DATA_ROOT).is_dir(), reason="no v7 data")


def make_model(**kw):
    torch.manual_seed(0)
    kw.setdefault("use_noise", False)
    return SentireMultiVoiceDDSP(**kw).eval()


def controls(n, B=1, root=210.0, sensor=0.5):
    return (torch.full((B, n), root), torch.full((B, n), sensor),
            torch.zeros(B, n))


def env_of(gate, ramp_s=1e-9, state=None):
    state = state or initial_state(gate.shape[0], gate.device)
    edges = recent_edges(gate, state.edge_pos, state.gate_hist[:, -1])
    return touch_envelope(edges, torch.tensor(ramp_s))


def pulses(n, starts, width=100):
    g = torch.zeros(1, n)
    for s in starts:
        g[0, s:s + width] = 1.0
    return g


@pytest.fixture(scope="module")
def train_takes():
    takes = data_v7.list_takes(DATA_ROOT, split="train")
    assert len(takes) == 14
    return [data_v7.load_take(a, j) for a, j, _ in takes]


class TestEnvelopeMapping:
    # sensor values and IEnvGen.ar outputs from an scsynth NRT render
    X = [0.1, 0.2999999, 0.3999999, 0.4999999, 0.6999999, 0.8999999, 0.95]

    @pytest.mark.parametrize("sound,expected", [
        ("forestPad", [0.2, 0.4615384, 0.5230769, 0.5846153, 0.7076923,
                       0.8460474, 0.9103119]),
        ("whisperingCanopy", [0.0666667, 0.1999999, 0.3999998, 0.5999998,
                              0.7399999, 0.8799999, 0.915]),
    ])
    def test_matches_server_ienvgen(self, sound, expected):
        out = sentire_envelope(sound)(torch.tensor(self.X, dtype=torch.float64))
        assert out.tolist() == pytest.approx(expected, abs=1e-6)

    def test_fractional_curves_truncate_toward_zero(self):
        env = SentireEnvelope([0, .4, .8, 1], [0.5, -0.9, -2.7], [0.2, 0.85])
        assert env.curves.tolist() == [0.0, 0.0, -2.0]

    @needs_data
    def test_vs_recorded_ch11_all_train_takes(self, train_takes):
        """ch11 lags the sensor channel by a fixed 256 samples."""
        env = sentire_envelope("forestPad")
        for take in train_takes:
            p = env(torch.from_numpy(take["sensor"]).double()).numpy()
            err = np.abs(p[:-256] - take["proximity"][256:]).max()
            assert err <= 1e-3, f"{take['path']}: {err}"


class TestEdgesAndTimer:
    def test_recent_edges_matches_brute_force(self):
        rng = np.random.default_rng(1)
        n = 4000
        gate = np.zeros((3, n), np.float32)
        for b, count in enumerate((0, 3, 25)):
            for s in rng.integers(0, n - 50, count):
                gate[b, s:s + rng.integers(1, 40)] = 1.0     # includes 1-sample pulses
        past = torch.full((3, 5), NO_EDGE, dtype=torch.long)
        past[1, :2] = torch.tensor([-10, -700])
        got = recent_edges(torch.from_numpy(gate), past, torch.zeros(3)).numpy()
        for b in range(3):
            edges = data_v7.rising_edges(gate[b])
            before = [int(p) for p in past[b] if p > NO_EDGE][::-1]
            everything = before + edges.tolist()
            for i in range(0, n, 7):
                want = [e for e in everything if e <= i][::-1][:5]
                want += [NO_EDGE] * (5 - len(want))
                assert got[b, i].tolist() == want, (b, i)

    def test_gate_held_across_start_is_not_a_new_edge(self):
        gate = torch.ones(1, 100)
        past = torch.full((1, 5), NO_EDGE, dtype=torch.long)
        assert (recent_edges(gate, past, torch.ones(1))[0, :, 0] == NO_EDGE).all()
        assert (recent_edges(gate, past, torch.zeros(1))[0, :, 0] == 0).all()

    @needs_data
    def test_timer_vs_recorded_ch12(self, train_takes):
        """Timer on the 64-sample-delayed gate equals the recorded ch12."""
        for take in train_takes:
            gate = torch.from_numpy(take["gate"])[None]
            delayed = torch.cat([torch.zeros(1, 64), gate[:, :-64]], dim=1)
            past = torch.full((1, 1), NO_EDGE, dtype=torch.long)
            edges = recent_edges(delayed, past, torch.zeros(1))
            t = timer_from_edges(delayed, edges[:, :, 0])[0].numpy()
            err = np.abs(t - take["timer"]).max()
            assert err <= 1e-4, f"{take['path']}: {err}"


class TestPatchDelays:
    def test_touch_envelope_decays_and_timer_start_64_samples_late(self):
        m = make_model()
        n = 20 * FRAME_HOP
        r, s, _ = controls(n)
        e = 5 * FRAME_HOP - 30                 # edge + 64 falls in the next frame
        g = pulses(n, [e], width=n)
        with torch.no_grad():
            f, env, _ = m.frontend(r, s, g, initial_state(1, torch.device("cpu")))
        assert env[0, : e + 65].abs().max() == 0.0
        assert env[0, e + 66] > 0
        assert f.decays[0, 4].abs().max() == 0.0 and f.timer[0, 4] == 0.0
        age = (6 * FRAME_HOP - 1 - (e + 64)) / SR
        assert float(f.decays[0, 5, 0]) == pytest.approx(math.exp(-age / 0.010), rel=1e-4)
        assert float(f.timer[0, 5]) == pytest.approx(age, abs=1e-6)

    @needs_data
    def test_proximity_matches_ch11_timing(self, train_takes):
        m = make_model()
        take = train_takes[0]
        n = 4000 * FRAME_HOP
        x = [torch.from_numpy(take[k][:n])[None] for k in ("root_hz", "sensor", "gate")]
        with torch.no_grad():
            f, _, _ = m.frontend(*x, initial_state(1, torch.device("cpu")))
        ch11 = take["proximity"][:n].reshape(-1, FRAME_HOP).mean(axis=1)
        assert np.abs(f.prox[0].numpy() - ch11)[2:].max() <= 1e-3

    @needs_data
    def test_touch_onsets_match_recording(self, train_takes):
        """Isolated touches of the train takes, threshold 1e-4. The oracle
        render has free-running oscillator phases, so single touches scatter by
        a few samples around the recording; without the 64-sample delay the
        difference would be about -69."""
        from polyddsp.train_multivoice import render_take, _first_above, ISOLATED_S
        m = make_model()
        diffs = []
        for take in train_takes:
            pred = render_take(m, take, "cpu", oracle=True)["touch"].numpy()
            previous = None
            for e in data_v7.rising_edges(take["gate"]):
                isolated = previous is None or e - previous > ISOLATED_S * SR
                previous = e
                if not isolated or e < 192 or e + 4800 > len(pred):
                    continue
                rec = _first_above(take["touch"][e - 192:e + 4800])
                if rec is None or rec < 192:
                    continue
                assert 64 <= rec - 192 <= 96, "recorded onset"
                diffs.append(_first_above(pred[e - 192:e + 4800]) - rec)
        d = np.abs(diffs)
        assert len(d) >= 40
        assert np.median(d) <= 8 and np.mean(d <= 8) >= 0.8 and d.max() <= 16, sorted(diffs)


class TestTouchEnvelope:
    # EnvGen.ar(Env.perc(0.01, 3.5, curve: -4)) from an scsynth NRT render
    PERC = {1: 0.3364009, 2: 0.5617089, 5: 0.8813715, 100: 0.9004104,
            500: 0.5631951, 1000: 0.3099253, 2000: 0.0861298, 3400: 0.0024988}

    def test_single_event_matches_server_perc(self):
        e = env_of(pulses(4 * SR, [100]))[0]
        assert e[:101].abs().max() == 0.0
        for ms, want in self.PERC.items():
            assert float(e[100 + ms * 48]) == pytest.approx(want, abs=1e-3), ms
        assert e[100 + int(3.52 * SR):].abs().max() < 1e-6

    def test_overlapping_events_add(self):
        e = env_of(pulses(3 * SR, [0, SR // 2]))[0]
        # 1 s after the first = 0.5 s after the second
        assert float(e[SR]) == pytest.approx(0.3099253 + 0.5631951, abs=3e-4)
        # a new touch does not mute the tail that is still ringing
        assert float(e[SR // 2]) == pytest.approx(0.5631951, abs=3e-4)

    def test_only_five_slots(self):
        step = SR // 10
        six = env_of(pulses(SR, [i * step for i in range(6)]))[0]
        last_five = env_of(pulses(SR, [i * step for i in range(1, 6)]))[0]
        assert torch.allclose(six[5 * step:], last_five[5 * step:])
        four = env_of(pulses(SR, [i * step for i in range(2, 6)]))[0]
        assert (six[6 * step] - four[6 * step]) > 0.3

    def test_attack_shaper_init_2ms_and_learnable(self):
        m = make_model()
        assert float(m.attack_seconds().detach()) == pytest.approx(0.002, rel=1e-5)
        e = env_of(pulses(SR, [0]), ramp_s=0.002)[0]
        assert float(e[48]) == pytest.approx(0.5 * 0.3364009, abs=1e-3)
        r, s, g = controls(SR // 2)
        g[0, 1000:] = 1.0
        m(r, s, g)[2].abs().sum().backward()
        assert m.log_attack.grad is not None and float(m.log_attack.grad.abs()) > 0


class TestLagAndUpsampling:
    def test_lag_time_is_60db_time(self):
        """SC Lag.ar of a unit step, from an NRT render: Lag(3) reads 0.9000
        after 1 s, lag(0.2) reads 0.9990 after 0.2 s."""
        x = torch.ones(1, 250)
        zero = torch.zeros(1)
        assert float(one_pole_lag(x, zero, 3.0)[0, 249]) == pytest.approx(0.9000, abs=1e-3)
        assert float(one_pole_lag(x, zero, 0.2)[0, 49]) == pytest.approx(0.9990, abs=1e-4)

    def test_lag_state_continues(self):
        x = torch.rand(1, 300)
        full = one_pole_lag(x, torch.zeros(1), 0.2)
        second = one_pole_lag(x[:, 100:], full[:, 99], 0.2)
        assert torch.allclose(second, full[:, 100:], atol=1e-5)

    def test_no_zipper_and_no_lookahead(self):
        x = torch.zeros(1, 6, 1)
        x[0, 3:] = 1.0
        y = upsample_controls(x, torch.zeros(1, 2, 1))[0, :, 0]
        assert y[:4 * FRAME_HOP].abs().max() == 0.0        # value 3 starts in frame 4
        assert y[5 * FRAME_HOP - 1] == 1.0
        assert float(y.diff().abs().max()) <= 1.0 / FRAME_HOP + 1e-6


class TestHistoryState:
    @needs_data
    def test_crop_with_history_equals_full_take(self, train_takes):
        """Touch envelope, timer and lags of a crop must be what they are at
        that place in the whole take."""
        m = make_model()
        take = train_takes[1]                    # has long held touches
        edges = data_v7.rising_edges(take["gate"])
        for e in edges[:3]:
            start = (int(e) // FRAME_HOP + 60) * FRAME_HOP      # 0.24 s after a touch
            n = 500 * FRAME_HOP
            get = lambda a, b: [torch.from_numpy(take[k][a:b])[None]
                                for k in ("root_hz", "sensor", "gate")]
            with torch.no_grad():
                full, env_full, _ = m.frontend(*get(0, start + n),
                                               initial_state(1, torch.device("cpu")))
                crop, env_crop, _ = m.frontend(
                    *get(start, start + n),
                    data_v7.history_state(take, start, m.envelope))
            k = start // FRAME_HOP
            assert env_crop[0, 0] > 0.1, "ringing tail missing at crop start"
            assert torch.allclose(env_crop, env_full[:, start:], atol=1e-5)
            for name in ("timer", "p_out", "p_lag3", "decays", "detune"):
                a, b = getattr(crop, name), getattr(full, name)[:, k:]
                assert torch.allclose(a, b, atol=1e-4), name


class TestVoiceFormulas:
    def test_ratio_table(self):
        r, mask = forest_ratio_table()
        assert r.shape == mask.shape == (V, H)
        for v in range(V):
            want = [1.0, 3.0, 5.0, 7.0] if v in (2, 9) else [1.0]
            assert r[v][mask[v]].tolist() == want
        assert make_model().partial_ratio.numel() == 12 + 2 * 4

    def test_pitches_and_levels(self):
        """voice_formulas.md section 4, written out by hand."""
        m = make_model()
        p, p_out, p3, t = 0.6, 0.5, 0.3, 7.0
        d = (0.001 + 0.009 * p) + 0.01 * t
        pitches = [1, .5 * (1 + d), 1.5 * (1 - d), 2.01 * (1 - d), 3.02 * (1 - d),
                   4.03 * (1 - d), 4.01, 5.03, .6, 1.2, 1.608, 2.416, 3.224, 1]
        got = m.pitch_multipliers(torch.tensor([[d]]))[0, :, 0]
        assert got.tolist() == pytest.approx(pitches, rel=1e-6)
        drone = [(.10, .30), (.05, .20), (.03, .15), (.02, .20), (.01, .15), (.005, .10)]
        levels = [(lo + (hi - lo) * p) * .25 * p_out * .5 for lo, hi in drone]
        levels += [.01 * p3 * p_out * .5] * 2 + [.05] * 6     # no pan law
        got = m.nominal_levels(*[torch.tensor([[v]]) for v in (p, p_out, p3)])[0, :, 0]
        assert got.tolist() == pytest.approx(levels, rel=1e-6)

    def test_detune_in_frontend(self):
        m = make_model()
        r, s, g = controls(SR)                  # sensor 0.5 -> p = 0.5846153
        g[:] = 1.0
        f, _, _ = m.frontend(r, s, g, initial_state(1, torch.device("cpu")))
        t_end = (SR - 1 - 64) / SR
        assert float(f.detune[0, -1]) == pytest.approx(
            0.001 + 0.009 * 0.5846153 + 0.01 * t_end, abs=1e-6)

    def test_masked_partials_excluded_from_normalisation(self):
        m = make_model()
        logits = torch.randn(1, V, 3, H)
        hz = torch.full((1, V, 3), 200.0)
        w = m.partial_weights(logits, hz)
        mask = m.ratio_mask[None, :, None, :].expand_as(w)
        assert (w >= 0).all() and (w[~mask] == 0).all()
        assert torch.allclose(w.sum(-1), torch.ones(1, V, 3))
        assert torch.allclose(w[0, 0, :, 0], torch.ones(3))       # a sine: exactly 1
        logits2 = torch.where(mask, logits, logits + 5.0)
        assert torch.equal(m.partial_weights(logits2, hz), w)


class TestPhase:
    def test_same_as_angular_cumsum(self):
        w = torch.rand(2, 50 * FRAME_HOP, 3) * 0.5
        zero = torch.zeros(2, 3, dtype=torch.float64)
        a, _ = phase_accumulate(w, zero)
        b = angular_cumsum(w, chunk_size=FRAME_HOP)
        assert torch.allclose(a, b, atol=1e-6)

    def test_60s_1khz_phase_error(self):
        n = 60 * SR
        omega = 2 * math.pi * 1000.0 / SR
        phase, final = phase_accumulate(
            torch.full((1, n, 1), omega, dtype=torch.float64),
            torch.zeros(1, 1, dtype=torch.float64))
        for value in (float(phase[0, -1, 0]), float(final[0, 0])):
            err = (value - omega * n + math.pi) % (2 * math.pi) - math.pi
            assert abs(err) < 1e-3


def playing(n):
    """Controls with moving sensor, changing root and several touches."""
    r, s, g = controls(n)
    s[0] = 0.5 + 0.45 * torch.sin(torch.arange(n) / SR * 1.7)
    for start, width, root in ((0.5, 3.0, 249.73), (4.9, 0.5, 314.64), (6.0, 3.0, 280.32)):
        a = int(start * SR)
        g[0, a:a + int(width * SR)] = 1.0
        r[0, a + 64:] = root
    return r, s, g


class TestStreaming:
    @pytest.mark.parametrize("oracle", [False, True])
    def test_two_calls_equal_one(self, oracle):
        m = make_model()
        n = 10 * SR // FRAME_HOP * FRAME_HOP
        r, s, g = playing(n)
        # split 40 samples after an edge: its 64-sample delay straddles the cut
        cut = (int(4.9 * SR) // FRAME_HOP + 1) * FRAME_HOP
        g[0, cut - 40:cut + 9000] = 1.0
        g[0, cut - 2000:cut - 40] = 0.0
        with torch.no_grad():
            whole = m(r, s, g, oracle=oracle)
            state = m.initial_stream_state(1, torch.device("cpu"))
            *first, state = m.stream(r[:, :cut], s[:, :cut], g[:, :cut], state, None, oracle)
            *second, state = m.stream(r[:, cut:], s[:, cut:], g[:, cut:], state, None, oracle)
        for w, a, b in zip(whole, first, second):
            assert (torch.cat([a, b], dim=1) - w).abs().max() <= 1e-4
        assert whole[2].abs().max() > 1e-3

    def test_noise_tail_carried(self):
        """With a fixed random sequence per frame the filtered noise of two
        calls equals one call."""
        noise = make_model(use_noise=True).noise_synth
        logits = torch.randn(1, 8, 129) + 3
        zero = torch.zeros(1, 320)
        torch.manual_seed(1)
        whole, tail = noise(logits, zero)
        torch.manual_seed(1)
        a, t = noise(logits[:, :3], zero)
        b, t = noise(logits[:, 3:], t)
        assert torch.allclose(torch.cat([a, b], 1), whole, atol=1e-5)
        assert torch.allclose(t, tail, atol=1e-5)


class TestModel:
    @pytest.mark.parametrize("cut", [40 * FRAME_HOP, 40 * FRAME_HOP + 97])
    def test_output_is_causal_to_the_sample(self, cut):
        """Changing root, sensor and gate from `cut` on leaves earlier output
        untouched (noise included)."""
        m = make_model(use_noise=True)
        n = 80 * FRAME_HOP
        r, s, g = controls(n)
        g[0, 1000:3000] = 1.0
        r2, s2, g2 = r.clone(), s.clone(), g.clone()
        r2[:, cut:], s2[:, cut:], g2[:, cut:] = 374.0, 0.95, 1.0
        with torch.no_grad():
            torch.manual_seed(5)
            a = m(r, s, g)
            torch.manual_seed(5)
            b = m(r2, s2, g2)
        for x, y in zip(a, b):
            assert torch.allclose(x[:, :cut], y[:, :cut], atol=1e-6)
        assert (a[0][:, cut:] - b[0][:, cut:]).abs().max() > 1e-3

    def test_every_touch_audible_from_its_exact_edge(self):
        m = make_model()
        edges = [SR // 2 + 17, int(4.5 * SR) + 101, int(8.5 * SR) + 5]
        n = 13 * SR
        r, s, _ = controls(n, sensor=0.9)
        g = pulses(n, edges, width=SR // 5)
        with torch.no_grad():
            touch = m(r, s, g)[2][0]
        assert touch[: edges[0] + 65].abs().max() == 0.0
        for e in edges:
            assert touch[e + 480: e + 4800].abs().max() > 1e-3, e
        # between events the tail has ended
        for e in edges[:2]:
            assert touch[e + int(3.6 * SR): e + int(3.9 * SR)].abs().max() < 1e-6
        # starts one SC block after the edge, not on a frame boundary
        first = int(torch.nonzero(touch)[0])
        assert edges[0] + 64 < first <= edges[0] + 66

    def test_batch_items_independent(self):
        m = make_model()
        n = SR
        r1, s1, g1 = controls(n, sensor=0.8)
        g1[0, n // 3:] = 1.0
        r2, s2, g2 = controls(n, root=280.32, sensor=0.3)
        g2[0, 100:200] = 1.0
        st2 = initial_state(1, torch.device("cpu"))
        st2.edge_pos[0, 0] = -4800
        st2.lag[0] = 0.5
        st1 = initial_state(1, torch.device("cpu"))
        both = type(st1)(*[torch.cat(p) for p in zip(st1, st2)])
        with torch.no_grad():
            b = m(torch.cat([r1, r2]), torch.cat([s1, s2]), torch.cat([g1, g2]), both)
            a1 = m(r1, s1, g1, st1)
            a2 = m(r2, s2, g2, st2)
        for k in range(3):
            assert torch.allclose(b[k][:1], a1[k], atol=1e-6)
            assert torch.allclose(b[k][1:], a2[k], atol=1e-6)

    def test_stems_shapes_and_sum(self):
        m = make_model(use_noise=True)
        r, s, g = controls(SR + 50, B=2)
        g[:, 1000:] = 1.0
        mix, cont, touch = m(r, s, g)
        assert mix.shape == cont.shape == touch.shape == (2, SR // FRAME_HOP * FRAME_HOP)
        assert torch.allclose(mix, cont + touch)
        assert m.decoder.voice_embed.weight.shape == (V, 8)
        assert m.decoder.gru.hidden_size == 256 and m.noise_synth.n_bands == 129

    @pytest.mark.parametrize("root", [0.0, -1.0])
    def test_root_not_positive_is_silent_including_noise(self, root):
        m = make_model(use_noise=True)
        r, s, g = controls(SR // 2, root=root, sensor=0.9)
        g[0, 100:] = 1.0
        assert all(x.abs().max() == 0.0 for x in m(r, s, g))

    def test_movement_multiplies_voices_0_and_13_only(self):
        m = make_model()
        n = 100 * FRAME_HOP
        r, s, g = controls(n, sensor=0.9)
        g[0, 100:] = 1.0
        one = torch.ones(1, 2, n)
        with torch.no_grad():
            base = m(r, s, g, oracle=True)
            same = m(r, s, g, movement=one, oracle=True)
            up0 = m(r, s, g, movement=one * torch.tensor([1.1, 1.0]).view(1, 2, 1), oracle=True)
            up13 = m(r, s, g, movement=one * torch.tensor([1.0, 1.1]).view(1, 2, 1), oracle=True)
        for a, b in zip(base, same):
            assert torch.equal(a, b)
        assert torch.equal(up0[2], base[2]) and (up0[1] - base[1]).abs().max() > 1e-3
        assert torch.equal(up13[1], base[1]) and (up13[2] - base[2]).abs().max() > 1e-3

    def test_amplitude_can_reach_8(self):
        m = make_model()
        with torch.no_grad():
            m.decoder.head.weight.zero_()
            m.decoder.head.bias[0] = 50.0
            _, amp, _, _ = m.decoder(torch.zeros(1, V, 2), torch.zeros(1, V, 2),
                                     torch.zeros(1, 2), torch.zeros(1, 2, 16),
                                     torch.zeros(1, V, 256))
        assert torch.allclose(amp, torch.full_like(amp, 8.0), atol=1e-4)

    def test_oracle_ignores_network_and_noise(self):
        n = 50 * FRAME_HOP
        r, s, g = controls(n, sensor=0.9)
        g[0, 100:] = 1.0
        a = make_model(use_noise=True)
        b = make_model(use_noise=True)
        with torch.no_grad():
            for p in b.decoder.parameters():
                p.add_(1.0)
            for x, y in zip(a(r, s, g, oracle=True), b(r, s, g, oracle=True)):
                assert torch.equal(x, y)
        tri = a.oracle_weights[2][a.ratio_mask[2]].tolist()
        assert tri == pytest.approx([0.8106, 0.0901, 0.0324, 0.0165], abs=1e-4)
        assert a.oracle_weights[0].tolist() == [1.0] + [0.0] * 7

    def test_torchscript_same_output_after_save_load(self):
        m = make_model()
        r, s, g = controls(50 * FRAME_HOP, B=2)
        g[:, 500:900] = 1.0
        buf = io.BytesIO()
        torch.jit.save(torch.jit.script(m), buf)
        buf.seek(0)
        with torch.no_grad():
            for a, b in zip(m(r, s, g), torch.jit.load(buf)(r, s, g)):
                assert torch.allclose(a, b, atol=1e-6)


class TestLoss:
    def test_preroll_is_not_scored(self):
        torch.manual_seed(0)
        n, skip = 48000, 24000
        pred = tuple(torch.rand(1, n) * 0.1 for _ in range(3))
        tgt = {k: torch.rand(1, n) * 0.1 for k in ("mix", "continuous", "touch")}
        changed = tuple(p.clone() for p in pred)
        for p in changed:
            p[:, :skip] = 0.7
        kw = dict(fft_sizes=[8192, 64], stem_weights={})
        assert three_stem_loss(pred, tgt, skip=skip, **kw) == \
            three_stem_loss(changed, tgt, skip=skip, **kw)
        assert three_stem_loss(pred, tgt, **kw) != three_stem_loss(changed, tgt, **kw)
        assert set(stem_losses(pred, tgt, fft_sizes=[64])) == set(tgt)

    def test_tiny_magnitudes_do_not_dominate(self):
        silent = {k: torch.zeros(1, 8192) for k in ("mix", "continuous", "touch")}
        tiny = tuple(torch.full((1, 8192), 1e-20) for _ in range(3))
        loss = three_stem_loss(tiny, silent, fft_sizes=[2048, 64], stem_weights={})
        assert float(loss) < 1e-6

    def test_each_stem_counts_and_grads_finite(self):
        m = make_model(use_noise=True)
        r, s, g = controls(SR // 2)
        g[0, SR // 8:] = 1.0
        pred = m(r, s, g)
        tgt = {k: torch.randn(1, SR // 2) * 0.1 for k in ("mix", "continuous", "touch")}
        zero = {k: 0.0 for k in tgt}
        for key in tgt:
            one = three_stem_loss(pred, tgt, fft_sizes=[512],
                                  stem_weights={**zero, key: 1.0})
            assert float(one) > 0, key
        loss = three_stem_loss(pred, tgt, fft_sizes=[8192, 512, 64], stem_weights={})
        loss.backward()
        missing = [n for n, p in m.named_parameters() if p.grad is None]
        assert not missing, missing
        assert all(torch.isfinite(p.grad).all() for p in m.parameters())


class TestData:
    def test_heldout_and_test_refused(self, tmp_path):
        for bad in ("/x/830737/a.aiff", "/x/test/a.aiff"):
            with pytest.raises(ValueError):
                data_v7.assert_no_heldout(bad)
        with pytest.raises(ValueError):
            data_v7.list_takes(DATA_ROOT, split="test")
        take = tmp_path / "a.aiff"
        take.write_bytes(b"")
        take.with_suffix(".json").write_text('{"split": "test"}')
        with pytest.raises(ValueError, match="test take refused"):
            data_v7.load_take(take)

    @needs_data
    def test_targets_are_pre_fx_with_limiter_delay_removed(self, train_takes):
        import soundfile as sf
        take = train_takes[0]
        raw, _ = sf.read(take["path"], dtype="float32", always_2d=True)
        raw = raw[SR // 2:]
        n = len(raw) - 960
        mono = lambda a: 0.5 * (raw[:, a] + raw[:, a + 1])
        assert len(take["mix"]) == len(take["gate"]) == n
        assert np.array_equal(take["continuous"], mono(4)[960:])
        assert np.array_equal(take["touch"], mono(6)[:n])
        assert np.array_equal(take["mix"], take["continuous"] + take["touch"])
        assert np.array_equal(take["mix_recorded"], mono(2)[:n])
        assert np.array_equal(take["gate"], raw[:n, 9])


class TestEvaluation:
    def test_touch_onsets(self):
        from polyddsp.train_multivoice import touch_onsets
        n = 6 * SR
        gate = pulses(n, [SR, SR + 4800, 5 * SR])[0].numpy()
        target = np.zeros(n, np.float32)
        pred = np.zeros(n, np.float32)
        for e in (SR, 5 * SR):
            target[e + 76:e + 3000] = 0.1
            pred[e + 76 + 48:e + 3000] = 0.1        # 1 ms late
        got = touch_onsets(gate, pred, target)
        # the second edge arrives while the first still rings: not counted
        assert len(got) == 2
        assert [o["err_ms"] for o in got] == pytest.approx([1.0, 1.0])
        assert all(o["pre_db"] < -100 for o in got)
        assert touch_onsets(gate, pred * 0, target)[0]["err_ms"] is None

    @needs_data
    def test_training_writes_logs_and_stops_after_3_val_rises(self, tmp_path, monkeypatch):
        import csv
        import polyddsp.train_multivoice as tm
        values = iter([9.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0])   # oracle first

        def fake_evaluate(*a, **kw):
            v = next(values)
            m = {k: 0.0 for k in tm.VAL_FIELDS[:13] if k != "step"}
            m.update(val_loss=v, onset_count=0, onset_missed=0)
            return m

        monkeypatch.setattr(tm, "evaluate", fake_evaluate)
        cfg = str(Path(__file__).resolve().parent.parent / "configs/multivoice/forestPad.yaml")
        history, checks, _ = tm.train(cfg, steps=10, batch_size=1, out_dir=tmp_path,
                                      val_every=1, ckpt_every=2, data_root=DATA_ROOT)
        assert [c["val_loss"] for c in checks] == [1.0, 2.0, 3.0, 4.0]
        rows = list(csv.DictReader(open(tmp_path / "train_log.csv")))
        assert len(rows) == 4 and list(rows[0]) == tm.TRAIN_FIELDS
        assert float(rows[0]["lr"]) == pytest.approx(3e-4 / 500)
        for name in ("best.pt", "last.pt", "ckpt_000002.pt", "ckpt_000004.pt"):
            assert (tmp_path / name).is_file(), name
        state = torch.load(tmp_path / "last.pt", weights_only=True, map_location="cpu")
        make_model(use_noise=True).load_state_dict(state)
        with pytest.raises(FileExistsError):
            tm.train(cfg, steps=1, out_dir=tmp_path, data_root=DATA_ROOT)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
@needs_data
class TestGpu:
    def test_fwd_bwd_on_real_train_audio(self, train_takes):
        import random
        from polyddsp.train_multivoice import make_batch
        model = SentireMultiVoiceDDSP().cuda()
        x, tgt, state = make_batch(train_takes, 2, make_model().envelope,
                                   device="cuda", rng=random.Random(0))
        pred = model(x["root_hz"], x["sensor"], x["gate"], state)
        loss = three_stem_loss(pred, tgt, fft_sizes=[8192, 4096, 2048, 1024, 512, 256, 128, 64],
                               stem_weights={})
        assert torch.isfinite(loss)
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters())
