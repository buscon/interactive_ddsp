"""Tests for the per-sound specs (whisperingCanopy, mossAndMist, harmonicSwarm)
and for forestPad being unchanged by their introduction.

References from outside the code under test: scsynth NRT renders of the patch
copies in ``fixtures/sentire_patches``, formulas written out from
voice_formulas.md, stored outputs (``fixtures/reference``), and (for the control-rate touch
onsets) the v6 whisperingCanopy TRAIN takes; no other recording is read.
"""
import hashlib
import io
import json
import math
import subprocess
import sys
import os
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
PATCHES = ROOT / "tests" / "fixtures" / "sentire_patches"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PATCHES))

import nrt  # noqa: E402
from polyddsp import data_v7  # noqa: E402
from polyddsp.model.multivoice import (  # noqa: E402
    FRAME_HOP, NO_EDGE, SR, FrontendState, SentireMultiVoiceDDSP, initial_state,
    recent_edges)

SOUNDS = ["forestPad", "whisperingCanopy", "mossAndMist", "harmonicSwarm"]
NEW = SOUNDS[1:]
PARTIALS = {"forestPad": (20, 11), "whisperingCanopy": (9, 5),
            "mossAndMist": (15, 12), "harmonicSwarm": (63, 60)}
DELAYS = {"forestPad": (960, 0), "whisperingCanopy": (1920, 0),
          "mossAndMist": (0, 0), "harmonicSwarm": (1920, 1920)}
ROOTS = {"whisperingCanopy": 146.83, "mossAndMist": 130.81, "harmonicSwarm": 133.48}
POINTS = [(p, t) for p in (0.3, 0.7, 1.0) for t in (0, 10, 40)]
KR = ("whisperingCanopy", "harmonicSwarm")          # EnvGen.kr touch envelopes
V6 = Path(os.environ.get("POLYDDSP_V6_ROOT", "/path/to/Recordings/Dataset_v6"))
EXPORT_PYTHON = Path(os.environ.get("POLYDDSP_EXPORT_PYTHON", "/path/to/.venv-export/bin/python"))


def config(sound):
    return yaml.safe_load((ROOT / f"configs/multivoice/{sound}.yaml").read_text())


def make_model(sound, **kw):
    torch.manual_seed(0)
    kw.setdefault("use_noise", False)
    return SentireMultiVoiceDDSP(envelope_name=sound, **kw).eval()


def playing(n, root):
    """Moving sensor, a long held touch (LFOs speed up) and two more touches."""
    r = torch.full((1, n), root)
    s = (0.55 + 0.4 * torch.sin(torch.arange(n) / SR * 1.7))[None]
    g = torch.zeros(1, n)
    for start, stop, f in ((0.3, 5.5, root * 1.19), (6.0, 6.3, root), (7.0, 9.5, root * 1.5)):
        a, b = int(start * SR), int(stop * SR)
        g[0, a:b] = 1.0
        r[0, a + 64:] = f
    return r, s, g


# ---------------------------------------------------------------------------
# forestPad unchanged
# ---------------------------------------------------------------------------

REFERENCE = ROOT / "tests" / "fixtures" / "reference" / "forestpad_unchanged.npz"
STRIDE = 211


def forestpad_outputs():
    """Every ``STRIDE``-th sample of the continuous and touch stems of a
    forestPad model with fixed pseudo-random weights, plus its state_dict
    names and shapes."""
    torch.manual_seed(7)
    m = SentireMultiVoiceDDSP()
    with torch.no_grad():
        for p in m.parameters():
            p.add_(0.01 * torch.randn_like(p))
    m.eval()
    n = 10 * SR // FRAME_HOP * FRAME_HOP
    t = torch.arange(n) / SR
    r = torch.full((1, n), 210.0)
    s = (0.5 + 0.45 * torch.sin(t * 1.7))[None]
    g = torch.zeros(1, n)
    for start, width, root in ((0.5, 3.0, 249.73), (4.9, 0.5, 314.64), (6.0, 3.0, 280.32)):
        a = int(start * SR)
        g[0, a:a + int(width * SR)] = 1.0
        r[0, a + 64:] = root
    mv = torch.stack([1 + 0.02 * torch.sin(t), 1 + 0.1 * torch.cos(t)])[None]
    out = {"state": np.array(json.dumps([[k, list(v.shape)]
                                         for k, v in m.state_dict().items()]))}
    with torch.no_grad():
        for name, kw in (("model", {}), ("oracle", {"oracle": True}),
                         ("movement", {"movement": mv})):
            torch.manual_seed(123)
            mix, cont, touch = m(r, s, g, **kw)
            torch.testing.assert_close(mix, cont + touch)
            out[name] = torch.stack([cont[0], touch[0]])[:, ::STRIDE].numpy()
    return out


class TestForestPadUnchanged:
    def test_state_dict_and_output_equal_reference(self):
        expected = np.load(REFERENCE)
        actual = forestpad_outputs()
        assert str(actual.pop("state")) == str(expected["state"])
        for key, value in actual.items():
            assert np.abs(value).max() > 1e-3
            torch.testing.assert_close(torch.from_numpy(value),
                                       torch.from_numpy(expected[key]),
                                       rtol=1e-4, atol=1e-5)

    def test_aux_is_empty(self):
        m = make_model("forestPad")
        assert m.initial_stream_state(3, torch.device("cpu")).aux.shape == (3, 0)


# ---------------------------------------------------------------------------
# Specs
# ---------------------------------------------------------------------------

class TestSpecs:
    @pytest.mark.parametrize("sound", SOUNDS)
    def test_builds_from_config_with_partial_count(self, sound):
        from polyddsp.train_multivoice import build_model
        cfg = config(sound)
        m = build_model(cfg["model"])
        assert (m.n_partials, m.n_cont_partials) == PARTIALS[sound]
        assert m.sound_name == sound
        d = cfg.get("delays", {"continuous": 960, "touch": 0})
        assert (d["continuous"], d["touch"]) == DELAYS[sound] == m.sound.delays

    def test_wrong_voice_count_refused(self):
        with pytest.raises(ValueError):
            SentireMultiVoiceDDSP(envelope_name="mossAndMist", n_voices=14, n_continuous=8)

    def test_canopy_formulas(self):
        """voice_formulas.md section 5, written out by hand."""
        m = make_model("whisperingCanopy")
        p, t, l0, l1 = 0.6, 7.0, 0.27, 0.55
        shift = (1.0 + 0.1 * (p - 0.2) / 0.75) * 1.5 ** ((t - 1) / 39)
        mult, nominal, depth, rate = [x[0] for x in m.sound(
            *[torch.tensor([[v]]) for v in (p, t, 0.0, l0, l1)])]
        assert mult[:, 0].tolist() == pytest.approx(
            [1, 1.01, 0.99, 2.5 * shift, 1.5 * shift, 1.01, 1.02 * 1.01, 1.015], rel=1e-6)
        pan = math.sqrt(0.5)                       # Pan2; mono = 0.5 (L + R)
        layer = pan * (l0 + l1) * 0.2 * p
        assert nominal[:, 0].tolist() == pytest.approx(
            [.3 * layer] * 3 + [.2 * layer] * 2 + [.5 * pan, .5 * pan, .1 * pan], rel=1e-6)
        assert depth[0].tolist() == pytest.approx(
            [3.5, 0.3 * 3.5, 0.005 + 0.095 * 7 / 40, 0.5], rel=1e-6)
        assert rate[0].tolist() == pytest.approx([3.1, 0.9 * 3.1, 0.1, 0.03], rel=1e-6)
        assert m.sound.env_release == [0.3, 0.5, 0.1]
        assert m.sound.voice_env == [0, 0, 1] and m.sound.noise_env == [2, 2, 2]

    def test_canopy_lag_is_on_each_clipped_term(self):
        """A step of p from 0 to 1: lag(0.5) of each clipped linlin term."""
        m = make_model("whisperingCanopy")
        r = torch.full((1, SR), 110.0)
        s = torch.ones(1, SR)
        f, _, _ = m.frontend(r, s, torch.zeros(1, SR),
                             m.initial_stream_state(1, torch.device("cpu")).frontend)
        k = 20                                   # 80 ms after the step
        a = 0.001 ** (k / (0.5 * 250))           # lag(0.5) still to go
        # terms step 0.2 -> 0.3 and 0.3 -> 1.0 (p goes 0 -> 0.95)
        assert float(f.p_out[0, k]) == pytest.approx(0.3 - 0.1 * a, abs=0.01)
        assert float(f.p_lag3[0, k]) == pytest.approx(1.0 - 0.7 * a, abs=0.01)
        # lagging p itself and mapping afterwards would give 0.71, not 0.77
        assert float(f.p_lag3[0, k]) > 0.75
        assert float(f.p_out[0, 0]) == pytest.approx(0.2, abs=1e-6)

    def test_moss_formulas(self):
        m = make_model("mossAndMist")
        p, lag = 0.6, 0.4
        mult, nominal = [x[0, :, 0].tolist() for x in m.sound(
            *[torch.tensor([[v]]) for v in (p, 3.0, 0.0, lag, lag)])[:2]]
        assert (m.n_voices, m.n_continuous) == (6, 5)
        assert mult == pytest.approx([1, 2, 3, 4, 1, 2])
        hum = (0.2 + p) * 0.18 * (1 - 0.25 * p) * lag * 0.8
        upper = sum(1 / k for k in range(5, 13))
        assert nominal == pytest.approx(
            [hum, hum / 2, hum / 3, hum / 4, hum * upper, 0.18], rel=1e-6)
        assert m.partial_ratio.tolist() == pytest.approx(
            [1, 1, 1, 1, 5, 6, 7, 8, 9, 10, 11, 12, 1, 2.02, 3.5])
        assert m.oracle_weights[4].tolist() == pytest.approx(
            [(1 / k) / upper for k in range(5, 13)], rel=1e-6)
        # in the oracle, partial k of the upper hum has amplitude hum / k
        assert (nominal[4] * m.oracle_weights[4]).tolist() == pytest.approx(
            [hum / k for k in range(5, 13)], rel=1e-6)
        assert m.sound.movement_voices == [0, 1, 2, 3]

    def test_swarm_formulas(self):
        m = make_model("harmonicSwarm")
        p, t = 0.5, 12.0
        mult, nominal, depth, rate = [x[0] for x in m.sound(
            *[torch.tensor([[v]]) for v in (p, t, 0.0, 0.0, 0.0)])]
        table = [1.5, 1.783811, 2.002260, 2.247461, 2.672696, 1, 1.189207, 1.334840,
                 1.498307, 1.781797, 2, 2.378414, 2.669680, 2.996614, 3.563595,
                 1.875, 2.025, 2.475]
        assert mult[:, 0].tolist() == pytest.approx(table, rel=1e-6)
        levels = [0.4 * max(0.0, (p - i / 15) / (1 - i / 15)) * 0.1 for i in range(15)]
        assert nominal[:, 0].tolist() == pytest.approx(levels + [.3, .15, .07], abs=1e-7)
        assert depth[0, 0] == pytest.approx(0.003 + 0.096, rel=1e-6)
        assert rate[0, 0] == pytest.approx(0.1 + 0.36, rel=1e-6)
        assert m.oracle_weights[3].tolist() == pytest.approx([1, .3, .15, .07])
        assert m.sound.env_attack == [0.001] * 3
        assert m.sound.env_release == [0.5, 0.7, 0.9]


def pure_envelope_model(sound):
    """Learned attack shaper switched off (one sample long)."""
    m = make_model(sound)
    with torch.no_grad():
        m.log_attack.fill_(math.log(1e-9))
    return m


def kr_onset(edge):
    """First non-zero sample for a gate edge, control-rate envelope."""
    return (edge + 64 + 63) // 64 * 64 + 65


class TestControlRateEnvelope:
    def test_flag(self):
        for sound in SOUNDS:
            assert make_model(sound).sound.env_rate == ("kr" if sound in KR else "ar")

    def test_segment_lengths_are_truncated_like_scsynth(self):
        swarm = make_model("harmonicSwarm").sound
        assert swarm.env_attack_steps == [1, 1, 1]
        assert swarm.env_release_steps == [375, 524, 674]    # float32 0.7, 0.9
        canopy = make_model("whisperingCanopy").sound
        assert canopy.env_attack_steps == [7, 7, 7]
        assert canopy.env_release_steps == [225, 375, 75]

    @pytest.mark.parametrize("sound", KR)
    @pytest.mark.parametrize("offset", [0, 1, 31, 63])
    def test_first_nonzero_sample(self, sound, offset):
        m = make_model(sound)                         # default 2 ms attack shaper
        n = 100 * FRAME_HOP
        gate = 50 * 64 + offset
        g = torch.zeros(1, n)
        g[0, gate:] = 1.0
        with torch.no_grad():
            f, env, _ = m.frontend(torch.full((1, n), 110.0), torch.zeros(1, n), g,
                                   initial_state(1, torch.device("cpu")))
            for k in range(len(m.sound.env_attack)):
                e = m.group_envelope(f.edges, k)[0]
                assert int(torch.nonzero(e)[0]) == kr_onset(gate)

    def test_only_the_newest_of_two_edges_in_one_block_sounds(self):
        m = pure_envelope_model("whisperingCanopy")
        one, two = torch.zeros(1, 9600), torch.zeros(1, 9600)
        one[0, 1000:] = 1.0
        two[0, 980:985] = 1.0
        two[0, 1000:] = 1.0                           # both reach block 1088
        state = initial_state(1, torch.device("cpu"))
        x = torch.full((1, 9600), 110.0), torch.zeros(1, 9600)
        with torch.no_grad():
            a = m.frontend(*x, one, state)[1]
            b = m.frontend(*x, two, state)[1]
        assert a.max() > 0.9 and torch.equal(a, b)

    @pytest.mark.parametrize("sound", KR)
    def test_block_phase_survives_chunked_streaming(self, sound):
        """Calls of 1, 2, 3, ... frames, edges at awkward places (also right
        before a call boundary)."""
        m = make_model(sound)
        sizes = [1, 2, 3, 1, 5, 1, 1, 4, 7, 2] * 4
        n = sum(sizes) * FRAME_HOP
        r = torch.full((1, n), 130.81)
        s = torch.full((1, n), 0.9)
        g = torch.zeros(1, n)
        cuts = np.cumsum(sizes) * FRAME_HOP
        for edge in (37, int(cuts[3]) - 65, int(cuts[8]) - 1, int(cuts[15]) - 64,
                     int(cuts[22]) + 63):
            g[0, edge:edge + 40] = 1.0
        with torch.no_grad():
            whole = m(r, s, g, oracle=True)
            state = m.initial_stream_state(1, torch.device("cpu"))
            parts, a = [], 0
            for b in cuts.tolist():
                *out, state = m.stream(r[:, a:b], s[:, a:b], g[:, a:b], state, None, True)
                parts.append(out[2])
                a = b
        assert whole[2].abs().max() > 1e-3
        assert (torch.cat(parts, dim=1) - whole[2]).abs().max() <= 1e-4

    def test_loader_refuses_a_skip_off_the_block_grid(self, tmp_path):
        path, _ = write_take(tmp_path, "whisperingCanopy")
        with pytest.raises(ValueError, match="multiples of 64"):
            data_v7.load_take(path, sound="whisperingCanopy",
                              delays=config("whisperingCanopy")["delays"], skip_s=0.001)

    @pytest.mark.skipif(not V6.is_dir(), reason="no v6 data")
    def test_onsets_of_v6_canopy_train_touches(self):
        """Isolated touches of the recorded touch layer (ch 2/3) against the
        model envelope computed from the recorded gate (ch 5). TRAIN takes
        only; the split is read from the sidecar before any audio is opened."""
        import soundfile as sf
        takes = []
        for sidecar in sorted(V6.glob("01_canopy_curve_*.json")):
            if json.loads(sidecar.read_text())["split"] == "train":
                takes.append(sidecar.with_suffix(".aiff"))
        assert len(takes) == 14
        m = make_model("whisperingCanopy")
        errors = []
        for path in takes:
            data_v7.assert_no_heldout(path)
            audio = sf.read(str(path), dtype="float32", always_2d=True)[0]
            n = len(audio) // FRAME_HOP * FRAME_HOP
            touch = np.abs(audio[:n, 2:4]).max(axis=1)
            gate = torch.from_numpy(audio[:n, 5].copy())[None]
            with torch.no_grad():
                env = m.frontend(torch.full((1, n), 110.0), torch.zeros(1, n), gate,
                                 initial_state(1, torch.device("cpu")))[1][0].numpy()
            previous = -10 * SR
            for edge in data_v7.rising_edges(audio[:n, 5]):
                isolated = edge - previous > 2 * SR
                previous = edge
                if not isolated or edge < 64 or edge + 4800 > n:
                    continue
                if touch[edge - 64:edge].max() > 0:    # a tail is still ringing
                    continue
                recorded = int(np.flatnonzero(touch[edge:edge + 4800])[0])
                model = int(np.flatnonzero(env[edge:edge + 4800])[0])
                errors.append(recorded - model)
        print(f"v6 canopy train: {len(errors)} isolated touches, onset errors "
              f"{sorted(set(errors))}")
        assert len(errors) >= 60
        assert errors == [0] * len(errors)


class TestModel:
    @pytest.mark.parametrize("sound", SOUNDS)
    @pytest.mark.parametrize("oracle", [False, True])
    def test_two_calls_equal_one(self, sound, oracle):
        m = make_model(sound)
        n = 10 * SR // FRAME_HOP * FRAME_HOP
        r, s, g = playing(n, 130.81)
        # 40 samples after an edge: the 64-sample delay straddles the cut
        cut = (int(4.9 * SR) // FRAME_HOP + 1) * FRAME_HOP
        g[0, cut - 2000:cut - 40] = 0.0
        g[0, cut - 40:cut + 9000] = 1.0
        with torch.no_grad():
            state = m.initial_stream_state(1, torch.device("cpu"))
            *whole, end = m.stream(r, s, g, state, None, oracle)
            *first, state = m.stream(r[:, :cut], s[:, :cut], g[:, :cut], state, None, oracle)
            *second, state = m.stream(r[:, cut:], s[:, cut:], g[:, cut:], state, None, oracle)
        for w, a, b in zip(whole, first, second):
            assert (torch.cat([a, b], dim=1) - w).abs().max() <= 1e-4
        assert whole[1].abs().max() > 1e-3 and whole[2].abs().max() > 1e-3
        assert state.aux.shape == (1, 5 * m.n_lfo) == end.aux.shape
        assert m.n_lfo == {"whisperingCanopy": 4, "harmonicSwarm": 1}.get(sound, 0)
        if m.n_lfo:
            diff = (state.aux - end.aux)[:, :m.n_lfo]
            diff = torch.remainder(diff + math.pi, 2 * math.pi) - math.pi
            assert diff.abs().max() < 1e-3
            assert torch.allclose(state.aux[:, m.n_lfo:], end.aux[:, m.n_lfo:], atol=1e-5)

    def test_lfo_is_a_sine_of_the_accumulated_rate(self):
        m = make_model("harmonicSwarm")
        T = 250
        depth = torch.full((1, T, 1), 2.0)
        rate = torch.full((1, T, 1), 5.0)
        aux = torch.zeros(1, 5, dtype=torch.float64)
        aux[:, 1:3], aux[:, 3:5] = 2.0, 5.0              # already running
        y, new = m.run_lfos(depth, rate, aux)
        t = torch.arange(1, T * FRAME_HOP + 1, dtype=torch.float64) / SR
        assert (y[0, :, 0] - 2.0 * torch.sin(2 * math.pi * 5.0 * t)).abs().max() < 1e-3
        assert new[0, 1:].tolist() == [2.0, 2.0, 5.0, 5.0]

    @pytest.mark.parametrize("sound", NEW)
    def test_root_not_positive_is_silent(self, sound):
        m = make_model(sound, use_noise=True)
        n = SR // 2
        g = torch.zeros(1, n)
        g[0, 100:] = 1.0
        out = m(torch.zeros(1, n), torch.full((1, n), 0.9), g)
        assert all(x.abs().max() == 0.0 for x in out)

    @pytest.mark.parametrize("sound", NEW)
    def test_all_parameters_get_finite_gradients(self, sound):
        m = make_model(sound, use_noise=config(sound)["model"].get("use_noise", True))
        r, s, g = playing(SR, 130.81)
        mix, _, _ = m(r, s, g)
        mix.pow(2).mean().backward()
        for name, p in m.named_parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), name
        assert m.decoder.head.weight.grad.abs().max() > 0

    @pytest.mark.parametrize("sound", SOUNDS)
    def test_movement_moves_only_the_listed_voices(self, sound):
        m = make_model(sound)
        listed = {"forestPad": [0, 13], "mossAndMist": [0, 1, 2, 3]}.get(sound, [])
        assert m.sound.movement_voices == listed
        if not listed:
            return
        n = 100 * FRAME_HOP
        r = torch.full((1, n), 130.81)
        s = torch.full((1, n), 0.9)
        g = torch.zeros(1, n)
        g[0, 100:] = 1.0
        with torch.no_grad():
            base = m(r, s, g, oracle=True)
            up = m(r, s, g, movement=torch.full((1, len(listed), n), 1.1), oracle=True)
        assert (up[1] - base[1]).abs().max() > 1e-3
        if sound == "mossAndMist":
            assert torch.equal(up[2], base[2])

    def test_canopy_touch_voices_have_their_own_decays(self):
        m = make_model("whisperingCanopy")
        n = SR
        g = torch.zeros(1, n)
        g[0, 100:200] = 1.0
        with torch.no_grad():
            touch = m(torch.full((1, n), 110.0), torch.full((1, n), 0.9), g, oracle=True)[2][0]
        start = kr_onset(100) - 1
        assert touch[: start + 1].abs().max() == 0.0
        # after 0.31 s only voice 7 (release 0.5 s, level 0.07 per partial) is left
        assert touch[start + int(.32 * SR): start + int(.40 * SR)].abs().max() < 0.1 * 0.3
        assert touch[start + int(.32 * SR): start + int(.40 * SR)].abs().max() > 1e-4
        assert touch[start + int(.52 * SR):].abs().max() < 1e-6

    @pytest.mark.parametrize("sound", SOUNDS)
    def test_torchscript_same_output_after_save_load(self, sound):
        m = make_model(sound)
        r, s, g = playing(2 * SR, 130.81)
        buf = io.BytesIO()
        torch.jit.save(torch.jit.script(m), buf)
        buf.seek(0)
        with torch.no_grad():
            for a, b in zip(m(r, s, g), torch.jit.load(buf)(r, s, g)):
                assert torch.allclose(a, b, atol=1e-6)

    @pytest.mark.skipif(not EXPORT_PYTHON.exists(), reason="no torch 2.3.1 env")
    def test_scripts_under_torch_231(self, tmp_path):
        script = tmp_path / "s.py"
        script.write_text(f"""
import sys, torch
sys.path.insert(0, {str(ROOT)!r})
from polyddsp.model.multivoice import SentireMultiVoiceDDSP
assert torch.__version__.startswith("2.3.1"), torch.__version__
for name in {SOUNDS!r}:
    m = torch.jit.script(SentireMultiVoiceDDSP(envelope_name=name).eval())
    m.save({str(tmp_path)!r} + "/" + name + ".ts")
    m = torch.jit.load({str(tmp_path)!r} + "/" + name + ".ts")
    x = torch.full((1, 9600), 110.0), torch.full((1, 9600), 0.9), torch.ones(1, 9600)
    with torch.no_grad():
        state = m.initial_stream_state(1, torch.device("cpu"))
        mix, cont, touch, state = m.stream(*x, state)
    assert torch.isfinite(mix).all() and mix.abs().max() > 0
""")
        run = subprocess.run([str(EXPORT_PYTHON), str(script)], capture_output=True, text=True)
        assert run.returncode == 0, run.stderr[-3000:]


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------

def write_take(folder, sound, n=3 * SR, split="train", name="take"):
    """A synthetic 13-channel take whose stems are random noise."""
    import soundfile as sf
    rng = np.random.default_rng(0)
    audio = np.zeros((n, 13), np.float32)
    audio[:, 4:8] = rng.uniform(-0.2, 0.2, (n, 4))
    audio[:, 2:4] = audio[:, 4:6] + audio[:, 6:8]
    audio[:, 8] = np.linspace(0, 1, n)
    audio[SR:SR + 4800, 9] = 1.0
    audio[:, 10] = 110.0
    path = folder / f"{name}.aiff"
    sf.write(str(path), audio, SR, subtype="FLOAT", format="AIFF")
    path.with_suffix(".json").write_text(json.dumps({"split": split}))
    (folder / "splits.json").write_text(json.dumps({"train": [], "val": [], split: [name]}))
    return path, audio


class TestData:
    @pytest.mark.parametrize("sound", SOUNDS)
    def test_test_takes_and_heldout_refused(self, sound, tmp_path):
        kw = dict(sound=sound, delays=config(sound).get("delays"))
        take, _ = write_take(tmp_path, sound, split="test")
        with pytest.raises(ValueError, match="test take refused"):
            data_v7.load_take(take, **kw)
        assert data_v7.list_takes(tmp_path, split="train") == []
        with pytest.raises(ValueError):
            data_v7.list_takes(tmp_path, split="test")
        for sub in ("830737", "x830737y", "test"):
            (tmp_path / sub).mkdir()
            bad, _ = write_take(tmp_path / sub, sound)
            with pytest.raises(ValueError, match="refused"):
                data_v7.load_take(bad, **kw)
            with pytest.raises(ValueError, match="refused"):
                data_v7.list_takes(tmp_path / sub)
        bad, _ = write_take(tmp_path, sound, name="take_830737")
        with pytest.raises(ValueError, match="refused"):
            data_v7.load_take(bad, **kw)

    @pytest.mark.parametrize("sound", SOUNDS)
    def test_delays_from_config_are_removed(self, sound, tmp_path):
        path, audio = write_take(tmp_path, sound)
        take = data_v7.load_take(path, sound=sound, delays=config(sound).get("delays"),
                                 skip_s=0.0)
        dc, dt = DELAYS[sound]
        n = len(audio) - max(dc, dt)
        mono = lambda a: 0.5 * (audio[:, a] + audio[:, a + 1])
        assert np.array_equal(take["continuous"], mono(4)[dc:dc + n])
        assert np.array_equal(take["touch"], mono(6)[dt:dt + n])
        assert np.array_equal(take["mix"], take["continuous"] + take["touch"])
        assert np.array_equal(take["gate"], audio[:n, 9])

    def test_new_sounds_need_delays_and_matching_take(self, tmp_path):
        path, _ = write_take(tmp_path, "mossAndMist")
        with pytest.raises(ValueError, match="delays"):
            data_v7.load_take(path, sound="mossAndMist")
        path.with_suffix(".json").write_text('{"sound": "02_forestPad", "split": "train"}')
        with pytest.raises(ValueError, match="loaded as"):
            data_v7.load_take(path, sound="mossAndMist", delays={"continuous": 0, "touch": 0})

    @pytest.mark.parametrize("sound", NEW)
    def test_crop_history_equals_full_take(self, sound, tmp_path):
        m = make_model(sound)
        path, _ = write_take(tmp_path, sound)
        take = data_v7.load_take(path, sound=sound, delays=config(sound)["delays"],
                                 skip_s=0.0)
        n = 200 * FRAME_HOP
        get = lambda a, b: [torch.from_numpy(take[k][a:b])[None]
                            for k in ("root_hz", "sensor", "gate")]
        for start in (0, 300 * FRAME_HOP):
            with torch.no_grad():
                full, env_full, _ = m.frontend(
                    *get(0, start + n),
                    m.initial_stream_state(1, torch.device("cpu")).frontend)
                crop, env_crop, _ = m.frontend(
                    *get(start, start + n), data_v7.history_state(take, start, m.envelope))
            k = start // FRAME_HOP
            for name in ("timer", "p_out", "p_lag3"):
                assert torch.allclose(getattr(crop, name), getattr(full, name)[:, k:],
                                      atol=1e-4), name
            assert torch.allclose(env_crop, env_full[:, start:], atol=1e-5)


PHASES = {"origin_s": 37.3, "theta": 1.1, "vibrato": 2.2, "harmonic": 0.4}


def canopy_take(folder, skip_s=0.0, phases=PHASES):
    """A 12 s take: near, then a touch held for 7 s, then two short ones."""
    import soundfile as sf
    path, audio = write_take(folder, "whisperingCanopy", n=12 * SR)
    r, s, g = [x[0].numpy() for x in playing(12 * SR, 130.81)]
    audio[:, 8], audio[:, 9], audio[:, 10] = s, g, r
    sf.write(str(path), audio, SR, subtype="FLOAT", format="AIFF")
    return data_v7.load_take(path, sound="whisperingCanopy", skip_s=skip_s, phases=phases,
                             delays=config("whisperingCanopy")["delays"])


class TestCanopyPhases:
    @pytest.mark.parametrize("p", (0.1, 0.5, 0.95))
    def test_filter_gain_is_that_of_the_rlpf_difference_equation(self, p):
        m = make_model("whisperingCanopy").sound
        rq = 0.3 + 0.6 * min(max((p - 0.2) / 0.75, 0), 1)
        base = 200 * 10 ** min(max((p - 0.2) / 0.75, 0), 1)
        hz = [110.0, 111.1, 108.9, 275.0, 165.0, 220.0, 224.0, 110.0]
        for lfo in (-0.5, 0.0, 0.5):
            w0 = 2 * math.pi * base * (1 + lfo) / SR
            d = math.tan(w0 * rq * 0.5)
            c = (1 - d) / (1 + d)
            b1, a0 = (1 + c) * math.cos(w0), (1 + c - (1 + c) * math.cos(w0)) * 0.25
            z = np.exp(-2j * np.pi * np.array(hz[:5]) / SR)
            want = np.abs(a0 * (1 + z) ** 2 / (1 - b1 * z + c * z ** 2)).tolist()
            got = m.filter_gain(torch.tensor([[p]]), torch.tensor(hz).view(1, 8, 1),
                                torch.tensor([[lfo]]))[0, :, 0].tolist()
            assert got == pytest.approx(want + [1.0] * 3, rel=1e-4)
        lfo = torch.linspace(-0.5, 0.5, 101)[None]
        level = 20 * torch.log10(m.filter_gain(
            torch.full_like(lfo, p), torch.full((1, 8, 101), 130.81), lfo)[0, 0])
        swing = float(level.max() - level.min())
        assert swing > 8.5 if p == 0.1 else swing < 3.0

    def test_other_sounds_have_no_filter_lfo(self):
        for sound in SOUNDS:
            assert (make_model(sound).sound.filter_lfo >= 0) == (sound == "whisperingCanopy")

    @pytest.mark.parametrize("second", (0.0, 2.0, 5.2, 7.5))
    def test_crop_equals_the_same_place_in_the_full_render(self, tmp_path, second):
        """Oracle: all controls, LFOs and oscillator phases must be in place at the
        crop start. Two frames of amplitude history are left out."""
        from polyddsp.train_multivoice import make_batch, render_crops, render_take
        m = make_model("whisperingCanopy")
        take = canopy_take(tmp_path)
        data_v7.attach_oscillators(take, m)
        full = render_take(m, take, "cpu", oracle=True)
        frame = int(second * SR) // FRAME_HOP

        class Rng:
            choice = staticmethod(lambda x: x[0])
            randint = staticmethod(lambda a, b: frame)

        x, _, state = make_batch([take], 2, m.envelope, window_s=2.0, rng=Rng)
        with torch.no_grad():
            crop = render_crops(m, x, state, oracle=True)
        a, skip = frame * FRAME_HOP, 2 * FRAME_HOP
        for stem, y in zip(("mix", "continuous", "touch"), crop):
            want = full[stem][a:a + y.shape[1]]
            assert (y[1] - want)[skip:].abs().max() <= 2e-4, stem
        assert full["continuous"][a:a + 2 * SR].abs().max() > 1e-2

    def test_skipping_the_start_of_a_file_keeps_the_phases(self, tmp_path):
        m = make_model("whisperingCanopy")
        whole, skipped = canopy_take(tmp_path), canopy_take(tmp_path, skip_s=0.5)
        for take in (whole, skipped):
            data_v7.attach_oscillators(take, m)
        k = SR // 2 // FRAME_HOP
        lfo = [t["osc"][2][i, :m.n_lfo] for t, i in ((whole, k), (skipped, 0))]
        beat = [t["osc"][0][i, 1] - t["osc"][0][i, 0] for t, i in ((whole, k), (skipped, 0))]
        for a, b in (lfo, beat):
            assert torch.remainder(a - b + math.pi, 2 * math.pi).sub(math.pi).abs().max() < 1e-4

    def test_phases_change_the_render_and_are_optional(self, tmp_path):
        from polyddsp.train_multivoice import render_take
        m = make_model("whisperingCanopy")
        take = canopy_take(tmp_path)
        data_v7.attach_oscillators(take, m)
        plain = canopy_take(tmp_path, phases=None)
        assert "osc" not in plain and "start_phases" not in plain
        zero = render_take(m, plain, "cpu", oracle=True)["mix"]
        assert torch.equal(render_take(m, take, "cpu", oracle=True, aligned=False)["mix"], zero)
        assert (render_take(m, take, "cpu", oracle=True)["mix"] - zero).abs().max() > 1e-2

    def test_live_state_starts_at_phase_zero(self):
        m = make_model("whisperingCanopy")
        state = m.initial_stream_state(1, torch.device("cpu"))
        assert state.aux.shape == (1, 20)
        assert not state.aux.any() and not state.phase.any()

    def test_phase_file_is_checked(self, tmp_path):
        from polyddsp.train_multivoice import load_takes
        write_take(tmp_path, "whisperingCanopy")
        cfg = config("whisperingCanopy")
        assert data_v7.read_phases(tmp_path, "whisperingCanopy") is None
        path = tmp_path / "phases.json"
        path.write_text(json.dumps({"sound": "01_canopy", "takes": {"take": PHASES}}))
        assert "osc" in load_takes(cfg, "train", tmp_path)[0]
        path.write_text(json.dumps({"sound": "01_canopy", "takes": {}}))
        with pytest.raises(ValueError, match="no entry for take"):
            load_takes(cfg, "train", tmp_path)
        with pytest.raises(ValueError, match="is for 01_canopy"):
            data_v7.read_phases(tmp_path, "harmonicSwarm")


# ---------------------------------------------------------------------------
# scsynth NRT renders of the patch copies
# ---------------------------------------------------------------------------

def patch_copies_present():
    """The four patch copies are not published; tests that need them skip."""
    return all((PATCHES / f"{sound}.scd").is_file() for sound in SOUNDS)


def test_patch_copies_match_the_current_patches():
    if not patch_copies_present():
        pytest.skip("no patch copies in fixtures/sentire_patches")
    hashes = json.loads((PATCHES / "hashes.json").read_text())
    assert set(hashes) == set(SOUNDS)
    for sound, entry in hashes.items():
        original = Path.home() / "sentire" / entry["file"]
        if not original.is_file():
            pytest.skip("no sentire checkout")
        assert hashlib.sha256(original.read_bytes()).hexdigest() == entry["sha256"], sound


GATE = 4736              # the patch gets the gate one block later, at 4800
TRIG = GATE + 64
IMPULSE = 9600
OFFSETS = (0, 1, 30, 63)                 # of the gate edge inside a block
N_ENVS = {"forestPad": 1, "whisperingCanopy": 3, "mossAndMist": 1, "harmonicSwarm": 3}
ENV_TAP = 2 + 8                          # channel of the first envelope tap


@pytest.fixture(scope="module")
def renders(tmp_path_factory):
    if not patch_copies_present():
        pytest.skip("no patch copies in fixtures/sentire_patches")
    if not nrt.available():
        pytest.skip("no SuperCollider")
    jobs = []
    for sound in SOUNDS:
        for stem in ("continuous", "touch"):
            jobs.append(dict(name=f"imp_{sound}_{stem}", sound=sound, stem=stem, dur=0.4,
                             args=dict(proximity=0.7, freq=220, impSample=IMPULSE,
                                       trig=TRIG)))
        for off in OFFSETS:
            jobs.append(dict(name=f"env_{sound}_{off}", sound=sound, stem="touch",
                             dur=1.2, args=dict(freq=220, trig=TRIG + off)))
    for sound in NEW:
        for p, t in POINTS:
            jobs.append(dict(name=f"f_{sound}_{p}_{t}", sound=sound, stem="continuous",
                             dur=2.5, args=dict(proximity=p, timer=t, freq=ROOTS[sound])))
        extra = {"ping": 1} if sound == "mossAndMist" else {}
        jobs.append(dict(name=f"tf_{sound}", sound=sound, stem="touch", dur=1.2,
                         args=dict(freq=ROOTS[sound], trig=TRIG, **extra)))
    return nrt.render(jobs, tmp_path_factory.mktemp("nrt"))


def first_sound(x):
    return int(np.flatnonzero(np.abs(x) > 1e-7)[0])


def peaks(x, count):
    """Frequencies of the ``count`` largest spectral peaks (Hann window, zero
    padding, parabolic interpolation), ascending."""
    n = 1 << 20
    mag = np.abs(np.fft.rfft(x * np.hanning(len(x)), n))
    found = []
    for _ in range(count):
        i = int(np.argmax(mag))
        a, b, c = np.log(mag[i - 1:i + 2] + 1e-30)
        found.append((i + 0.5 * (a - c) / (a - 2 * b + c)) * SR / n)
        guard = int(20 * n / SR)
        mag[max(0, i - guard):i + guard] = 0.0
    return sorted(found)


def formula_hz(sound, p, t):
    """Model formula: frequency of every partial, one list per voice (LFOs at
    their nominal value)."""
    m = make_model(sound)
    with torch.no_grad():
        mult = m.sound(*[torch.tensor([[float(v)]]) for v in (p, t, 0.0, 0.0, 0.0)])[0][0, :, 0]
    hz = [[] for _ in range(m.n_voices)]
    for v, ratio in zip(m.partial_voice.tolist(), m.partial_ratio.tolist()):
        hz[v].append(ROOTS[sound] * float(mult[v]) * ratio)
    return hz


def tap_table(sound, p):
    """(continuous, touch): lists of (tap, [(voice, partial), ...])."""
    if sound == "whisperingCanopy":
        return ([(0, [(0, 0)]), (1, [(1, 0)]), (2, [(2, 0)]), (3, [(3, 0), (4, 0)])],
                [(0, [(5, 0)]), (1, [(6, 0)]), (2, [(7, 0), (7, 1)])])
    if sound == "mossAndMist":
        return ([(i, [(i, 0)]) for i in range(4)]
                + [(i, [(4, i - 4)]) for i in range(4, 12)],
                [(0, [(5, 0)]), (1, [(5, 0)]), (2, [(5, 1)]), (3, [(5, 2)])])
    return ([(4 * i + j, [(i, j)]) for i in range(15) for j in range(4) if p > i / 15],
            [(i, [(15 + i, 0)]) for i in range(3)])


class TestNrt:
    @pytest.mark.parametrize("sound", SOUNDS)
    @pytest.mark.parametrize("stem", ["continuous", "touch"])
    def test_impulse_delay(self, renders, sound, stem):
        out = renders[f"imp_{sound}_{stem}"][:, :2]
        got = first_sound(np.abs(out).max(axis=1)) - IMPULSE
        assert got == DELAYS[sound][stem == "touch"]

    @pytest.mark.parametrize("sound", NEW)
    def test_continuous_frequencies(self, renders, sound):
        checked, worst = set(), 0.0
        for p, t in POINTS:
            hz = formula_hz(sound, p, t)
            x = renders[f"f_{sound}_{p}_{t}"][SR // 2:]
            for tap, members in tap_table(sound, p)[0]:
                want = sorted(hz[v][h] for v, h in members)
                got = peaks(x[:, 2 + tap], len(want))
                for g, w in zip(got, want):
                    worst = max(worst, abs(g / w - 1))
                    assert abs(g / w - 1) <= 0.002, (p, t, tap, g, w)
                checked.update(members)
        n_cont = make_model(sound).n_cont_partials
        assert len(checked) == n_cont
        print(f"{sound}: worst continuous frequency error {100 * worst:.4f} %")

    @pytest.mark.parametrize("sound", NEW)
    def test_touch_frequencies(self, renders, sound):
        hz = formula_hz(sound, 0.7, 0)
        x = renders[f"tf_{sound}"][TRIG:TRIG + SR // 2]
        checked, worst = set(), 0.0
        for tap, members in tap_table(sound, 0.7)[1]:
            want = sorted(hz[v][h] for v, h in members)
            for g, w in zip(peaks(x[:, 2 + tap], len(want)), want):
                worst = max(worst, abs(g / w - 1))
                assert abs(g / w - 1) <= 0.002, (tap, g, w)
            checked.update(members)
        m = make_model(sound)
        assert len(checked) == m.n_partials - m.n_cont_partials
        print(f"{sound}: worst touch frequency error {100 * worst:.4f} %")

    @pytest.mark.parametrize("sound", SOUNDS)
    @pytest.mark.parametrize("offset", OFFSETS)
    def test_touch_onset_and_envelope(self, renders, sound, offset):
        """Measured on the envelope taps (no noise, no filters). Audio-rate
        envelopes start at gate + 65; control-rate ones at B + 65, B the first
        block boundary at or after gate + 64. Model and patch agree to 1e-3."""
        gate = GATE + offset
        want = kr_onset(gate) if sound in KR else gate + 65
        x = renders[f"env_{sound}_{offset}"]
        m = pure_envelope_model(sound)
        n = 290 * FRAME_HOP
        g = torch.zeros(1, n)
        g[0, gate:] = 1.0
        with torch.no_grad():
            f = m.frontend(torch.full((1, n), 220.0), torch.zeros(1, n), g,
                           initial_state(1, torch.device("cpu")))[0]
            for k in range(N_ENVS[sound]):
                patch = x[:n, ENV_TAP + k].astype(np.float64)
                model = m.group_envelope(f.edges, k)[0].numpy().astype(np.float64)
                assert int(np.flatnonzero(patch)[0]) == want
                assert int(np.flatnonzero(model)[0]) == want
                assert np.abs(model - patch).max() <= 1e-3      # peak is 1
                if sound in KR:
                    big = patch > 1e-3
                    assert (np.abs(model - patch)[big] / patch[big]).max() <= 1e-3

    @pytest.mark.parametrize("sound", SOUNDS)
    def test_model_audio_onset(self, sound):
        m = make_model(sound)
        n = 100 * FRAME_HOP
        g = torch.zeros(1, n)
        g[0, GATE:] = 1.0
        with torch.no_grad():
            touch = m(torch.full((1, n), 220.0), torch.full((1, n), 0.9), g,
                      oracle=True)[2][0].numpy()
        assert int(np.flatnonzero(touch)[0]) == (kr_onset(GATE) if sound in KR
                                                 else GATE + 65)

    @pytest.mark.parametrize("sound", NEW)
    def test_perc_decay_times(self, renders, sound):
        """Time from the peak to 50, 10 and 1 % of each envelope."""
        x = renders[f"env_{sound}_0"]
        m = pure_envelope_model(sound)
        g = torch.zeros(1, x.shape[0])
        g[0, GATE + 64:] = 1.0                       # as the touch synth sees it
        edges = recent_edges(g, torch.full((1, 5), NO_EDGE), torch.zeros(1))
        worst = 0.0
        for k in range(N_ENVS[sound]):
            with torch.no_grad():
                model = m.group_envelope(edges, k)[0].numpy()
            patch = x[:, ENV_TAP + k]
            for level in (0.5, 0.1, 0.01):
                times = []
                for env in (patch, model):
                    top = int(np.argmax(env))
                    times.append(int(np.argmax(env[top:] < level * env[top])))
                err = times[0] / times[1] - 1
                worst = max(worst, abs(err))
                assert abs(err) <= 0.05, (k, level, times)
        print(f"{sound}: worst decay time error {100 * worst:.2f} %")
