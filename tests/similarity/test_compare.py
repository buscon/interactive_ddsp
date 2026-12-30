import json
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "similarity"))
import compare  # noqa: E402

SR = 48000
LEVELS = [0.0, 0.33, 0.67, 1.0]
HOLD = 1.0  # s per hold; the first 0.2 s are not analysed
rng_of = np.random.default_rng


def tone(n, freqs_amps):
    t = np.arange(n) / SR
    return sum(a * np.sin(2 * np.pi * f * t) for f, a in freqs_amps)


def sound(values, seed, gain=1.0, ignore_control=False, partials=(1, 2), ratio=1.0, noise=0.01):
    """A toy instrument: partials and noise whose level and brightness follow the control."""
    rng = rng_of(seed)
    out = []
    for v in values:
        if ignore_control:
            v = rng.uniform(0, 1)
        n = int(HOLD * SR)
        amp = 0.02 + 0.2 * v
        jitter = 1 + 0.05 * rng.standard_normal()
        x = tone(n, [(220 * ratio * k, amp * jitter / k) for k in partials if k != 2] +
                 ([(440 * ratio, amp * jitter * v)] if 2 in partials else []))
        out.append(x + noise * (0.3 + v) * rng.standard_normal(n))
    return gain * np.concatenate(out)


def scenario_values():
    return {"levels": LEVELS, "sweep": [0.0, 0.5, 1.0, 0.5, 0.0]}


def manifest(deterministic, clones, sources):
    sc = {}
    for name, values in scenario_values().items():
        trans = [{"sample": int(i * HOLD * SR), "sensor": v} for i, v in enumerate(values)]
        sc[name] = {"duration_s": len(values) * HOLD, "transitions": trans, "holds": [], "events": []}
    sc["levels"]["holds"] = [{"value": v, "label": f"{v:g}", "start_s": i * HOLD + 0.2, "end_s": (i + 1) * HOLD}
                             for i, v in enumerate(LEVELS)]
    sc["sweep"]["events"] = [{"sample": SR, "kind": "touch"}]
    return {"pair": "toy", "deterministic": deterministic, "seed_mechanism": "numpy", "tuning_hz": 220.0,
            "control": {"name": "sensor", "unit": ""}, "latency_removed": {},
            "clones": {c: {"file": f"{c}.ts", "sha256": "0", "label": c} for c in clones},
            "scenarios": sc, "sources": sources}


def write_pair(root, renders, deterministic=False):
    """renders: source -> (seeds, fn(values, seed))"""
    clones = [s[6:] for s in renders if s.startswith("clone_")]
    m = manifest(deterministic, clones, {s: list(seeds) for s, (seeds, _) in renders.items()})
    for source, (seeds, fn) in renders.items():
        d = root / "audio" / source
        d.mkdir(parents=True, exist_ok=True)
        for name, values in scenario_values().items():
            if source.startswith("reversed_") and name != "levels":
                continue
            for seed in seeds:
                v = values[::-1] if source.startswith("reversed_") else values
                sf.write(d / f"{name}_s{seed}.wav", np.float32(fn(v, seed)), SR, subtype="FLOAT")
    (root / "controls").mkdir(exist_ok=True)
    for name, values in scenario_values().items():
        t = np.arange(0, len(values) * HOLD, 0.01)
        np.savez(root / "controls" / f"{name}.npz", t=t, sensor=np.array(values)[(t / HOLD).astype(int)])
    (root / "manifest.json").write_text(json.dumps(m))
    return root


def standard(extra=None):
    return {"original_A": (range(1, 9), sound), "original_B": (range(9, 13), sound),
            "clone_replica": (range(101, 105), sound),
            "clone_ignores": (range(101, 105), lambda v, s: sound(v, s, ignore_control=True)),
            "reversed_replica": (range(101, 105), sound), **(extra or {})}


@pytest.fixture(scope="module")
def toy(tmp_path_factory):
    root = tmp_path_factory.mktemp("toy")
    write_pair(root / "pair", standard())
    return root, compare.run([root / "pair"], root / "out", workers=8)[0]


# ----------------------------------------------------------------- distances

def brute_null(a):
    half = len(a) // 2
    p, q = (a[:half], a[half:]) if len(a) > 1 else (a, a)
    vals = []
    for c in range(a.shape[2]):
        for ai in p[:, :, c]:
            for aj in q[:, :, c]:
                vals.append(np.abs(ai[:, None] - aj[None]).mean() - np.abs(ai - aj).mean())
    return np.mean(vals)


def test_energy_and_null_against_brute_force():
    rng = rng_of(0)
    a, x = rng.normal(size=(8, 7, 3)), rng.normal(1, 2, size=(4, 7, 3))

    def within(v):
        n = len(v)
        return np.mean([np.abs(v[i] - v[j]) for i in range(n) for j in range(n) if i != j], 0) if n > 1 else 0

    cross = np.mean([np.abs(i - j) for i in a for j in x], 0)
    assert compare.energy(a, x) == pytest.approx(np.mean(2 * cross - within(a) - within(x)))
    assert compare.energy(a[:1], x[:1]) == pytest.approx(2 * np.abs(a[0] - x[0]).mean())
    assert compare.null_distance(a) == pytest.approx(brute_null(a))
    assert compare.null_distance(a[:1]) == pytest.approx(brute_null(a[:1]))
    assert len(list(compare.half_splits(8))) == 35


def test_cells_replica_copy_ignoring_and_untestable():
    rng = rng_of(1)
    m = rng.normal(0, 3, (24, 20))
    draw = lambda n: m + rng.normal(size=(n, 24, 20))
    a = draw(8)
    det = m[None]
    assert compare.make_cell(det, det.copy())["raw"] == pytest.approx(100)
    assert compare.make_cell(a, draw(4))["raw"] == pytest.approx(100, abs=3)
    ignores = m.mean(0) + np.sqrt(10) * rng.normal(size=(4, 24, 20))
    assert abs(compare.make_cell(a, ignores)["raw"]) < 10

    noise = rng.normal(size=(8, 24, 20))  # no response to the control: nothing to test against
    bad = compare.make_cell(noise, noise[:4])
    assert not bad["testable"] and bad["reason"] and bad["clipped"] is None and bad["E_clone"] is not None
    cells = [dict(feature="spectrum", scenario="levels", **compare.make_cell(a, draw(4))),
             dict(feature="loudness", scenario="levels", **bad)]
    agg = compare.aggregate(cells)
    assert list(agg["features"]) == ["spectrum"] and agg["cells_used"] == 1
    assert agg["overall"] == agg["features"]["spectrum"]["score"]
    assert compare.aggregate(cells[1:])["overall"] is None
    assert compare.make_cell(a[:, :0], a[:4, :0])["reason"] == "no active frames"


# ----------------------------------------------------------------- features

def feats(tmp_path, x, name):
    sf.write(tmp_path / f"{name}.wav", np.float32(x), SR, subtype="FLOAT")
    compare.extract(tmp_path / f"{name}.wav", 0.5, [(0.0, len(x) / SR)], 220.0, tmp_path / f"{name}.npz")
    return dict(np.load(tmp_path / f"{name}.npz"))


def test_gain_and_notes(tmp_path):
    base = [(220, .1), (330, .05)]
    f = {k: feats(tmp_path, tone(SR, v), k) for k, v in dict(
        ref=base, shifted=[(q * 2 ** (1 / 12), a) for q, a in base], removed=base[:1],
        added=base + [(523, .05)], loud=[(q, a * 10 ** (6 / 20)) for q, a in base]).items()}
    floor = f["ref"]["h_mel"].max() * 1e-6
    rise = compare.db(f["loud"]["h_mel"], floor) - compare.db(f["ref"]["h_mel"], floor)
    assert rise.max() == pytest.approx(6, abs=.01) and rise.min() >= 0
    assert f["loud"]["h_loud"][0] > 1.3 * f["ref"]["h_loud"][0]
    silent = np.array([False])
    np.testing.assert_allclose(compare.mfcc(f["loud"]["h_mel"], silent), compare.mfcc(f["ref"]["h_mel"], silent),
                               atol=1e-3)

    nfloor = f["ref"]["h_notes"].max() * 1e-6
    n = {k: compare.db(v["h_notes"], nfloor)[None] for k, v in f.items()}  # one deterministic run
    # a different original hold, so that E(null) is positive
    other = compare.db(feats(tmp_path, tone(SR, [(440, .1)]), "other")["h_notes"], nfloor)[None]
    a = np.concatenate([n["ref"], other], 1)
    score = {k: compare.make_cell(a, np.concatenate([n[k], other], 1))["raw"] for k in n}
    assert score["ref"] == pytest.approx(100)
    assert all(score[k] < 99 for k in ("shifted", "removed", "added"))


def test_known_delay_and_events(tmp_path):
    curve = np.zeros(3000)
    curve[500:700], curve[1500:1900] = 2.0, 3.0
    got = compare.delay(curve, np.roll(curve, 60))  # 60 x 2 ms
    assert got["delay_ms"] == pytest.approx(120) and got["correlation"] > 0.99

    class Fake:  # original: events at 1 s and 3 s; clone: misses the second, adds one at 5 s
        scenarios, seeds = ["touch"], {"original_A": [1], "clone_x": [1]}
        m = {"scenarios": {"touch": {"events": [{"sample": s * SR, "kind": "touch"} for s in (1, 3)],
                                     "transitions": []}}}

        def raw(self, source, sc, seed):
            x = np.zeros(3500)
            for start in ((1, 3) if source == "original_A" else (1, 5)):
                x[start * 500:start * 500 + 200] = 4.0
            return {"loud2": x}

    e = compare.events(Fake(), "clone_x")
    assert (e["found"], e["missed"], e["added"]) == (1, 1, 1)
    assert e["added_events"][0]["time_s"] == pytest.approx(5, abs=0.5)


# ----------------------------------------------------------------- end to end

def test_end_to_end(toy):
    root, res = toy
    rep, ign = res["clones"]["replica"], res["clones"]["ignores"]
    assert rep["overall"] > 90 > ign["overall"] + 40
    assert res["checks"]["original_B"]["passed"] and res["checks"]["reversed_replica"]["passed"]
    assert rep["cells_used"] + len(rep["excluded"]) == len(rep["cells"])
    assert rep["seed_spread"]["min"] <= rep["seed_spread"]["max"]
    assert abs(rep["level_difference_db"]) < 1
    out = root / "out"
    md = (out / "overview.md").read_text()
    # the tool alone can never establish validity
    assert res["validity"]["status"] == "incomplete" and res["validity"]["failed"] == []
    assert set(res["validity"]["not_run"]) == {"reversed_ignores", *compare.NOT_RUN_HERE}
    assert "Validity is not established" in md and "independent_recomputation" in md
    assert all(f"_v{compare.FEATURE_VERSION}_" in f.name for f in (out / "toy" / "cache").iterdir())
    assert "no pass mark" in md and "not ranked" in md and "toy/replica_control_map.png" in md
    for f in ("overview.png", "overview.json", "toy/scores.json", "toy/replica_control_map.png",
              "toy/replica_curves.png", "toy/replica_logmel_levels.png", "toy/ignores_logmel_sweep.png"):
        assert (out / f).stat().st_size > 0, f


def test_control_map(tmp_path):
    def at_hold(gain):  # differs from the original at the third hold only
        def fn(v, s):
            x = sound(v, s)
            x[2 * SR:3 * SR] *= gain
            return x
        return fn

    def quiet_first(v, s):  # hold 0 is below 0.5 sone: outside the active mask
        x = sound(v, s)
        x[:SR] *= 1e-4
        return x

    write_pair(tmp_path / "p", {"original_A": (range(1, 9), quiet_first), "original_B": (range(9, 13), quiet_first),
                                "clone_loud": ([101, 102], at_hold(4)), "clone_quiet": ([101, 102], at_hold(.25))})
    res = compare.run([tmp_path / "p"], tmp_path / "out", workers=8)[0]
    for name, sign in (("loud", 1), ("quiet", -1)):
        cm = res["clones"][name]["control_map"]
        for f in ("spectrum", "loudness"):
            v = cm[f]["mean_abs_diff"]
            assert v[2] > 3 * max(v[1], v[3])
            assert np.sign(cm[f]["signed_diff"][2]) == sign
        assert cm["timbre"]["signed_diff"] is None
        assert cm["timbre"]["mean_abs_diff"][0] is None and cm["sharpness"]["reference"][0] is None
        assert cm["loudness"]["mean_abs_diff"][0] is not None and cm["loudness"]["reference"][1] > 0


def test_deterministic_original_and_map_does_not_change_scores(tmp_path, monkeypatch):
    fn = lambda v, s: sound(v, 0, noise=0.0)
    write_pair(tmp_path / "p", {"original_A": ([1], fn), "clone_copy": ([101], fn)}, deterministic=True)
    res = compare.run([tmp_path / "p"], tmp_path / "out", workers=4)[0]
    c = res["clones"]["copy"]
    assert c["overall"] == pytest.approx(100) and c["seed_spread"] is None
    assert res["checks"]["original_B"]["passed"] is None
    assert "original_B" not in res["validity"]["not_run"]  # not applicable
    assert "reversed_copy" in res["validity"]["not_run"]
    assert all(v in (0, None) for m in c["control_map"].values() for v in m["reference"])
    monkeypatch.setattr(compare.Pair, "control_map", lambda self, *a: {})
    monkeypatch.setattr(compare, "plot_control_maps", lambda *a: None)
    again = compare.run([tmp_path / "p"], tmp_path / "out2", workers=4)[0]["clones"]["copy"]
    assert (again["cells"], again["overall"]) == (c["cells"], c["overall"])


def test_bad_input_fails_clearly(tmp_path):
    with pytest.raises(compare.DataError, match="manifest.json is missing"):
        compare.load_pair(tmp_path)
    root = write_pair(tmp_path / "p", standard())
    victim = root / "audio" / "clone_replica" / "sweep_s102.wav"
    x = sf.read(victim)[0]
    victim.unlink()
    with pytest.raises(compare.DataError, match="sweep_s102.wav is missing"):
        compare.load_pair(root)
    for data, rate, msg in ((x, 44100, "sample rate"), (x[:-5], SR, "samples"), (np.stack([x, x], 1), SR, "mono"),
                            (np.where(np.arange(len(x)) == 7, np.nan, x), SR, "non-finite")):
        sf.write(victim, np.float32(data), rate, subtype="FLOAT")
        with pytest.raises(compare.DataError, match=msg):
            compare.load_pair(root)


def test_loudness_bins_have_no_omission_or_duplicate():
    frames = 400  # long enough for the former float boundaries to skip and repeat values
    n = 25 * frames
    sizes = np.r_[13, np.full(frames - 1, 25)]
    # value k of the curve is 2**(k % 50): each bin sum identifies exactly which values it holds
    curve = 2.0 ** (np.arange(n) % 50)
    got = compare.frame_bins(curve, frames) * sizes
    edges = np.r_[0, np.cumsum(sizes)]
    assert edges[-1] == 25 * (frames - 1) + 13
    np.testing.assert_array_equal(np.rint(got), [curve[a:b].sum() for a, b in zip(edges[:-1], edges[1:])])


def test_loudness_grid_is_96_samples():
    from mosqito.sq_metrics import loudness_zwtv

    x = np.zeros(SR)
    x[SR // 2:] = 0.02 * np.sin(2 * np.pi * 1000 * np.arange(SR // 2) / SR)
    n, _, _, t = loudness_zwtv(x, SR)
    assert len(n) == SR // compare.LOUD_HOP
    np.testing.assert_allclose(t, np.arange(len(n)) * compare.LOUD_HOP / SR, atol=compare.LOUD_HOP / SR)
    assert 250 <= np.argmax(n[50:] > 0.05) + 50 <= 252  # onset at 0.5 s; the first samples are not silent in MoSQITo


def test_no_peak_is_dropped():
    freqs = 100 + 8.0 * np.arange(500)  # more than the former cap of 200
    _, peaks = compare.note_analysis(tone(6 * SR, [(f, 0.001) for f in freqs]), 220.0)
    strong = peaks[peaks[:, 1] >= peaks[:, 1].max() * 1e-2]
    np.testing.assert_allclose(np.sort(strong[:, 0]), freqs, atol=0.05)


def test_validity_status():
    ok, bad, missing = dict(passed=True), dict(passed=False), dict(passed=None)
    assert compare.validity(dict(a=ok))["status"] == "passed"
    assert compare.validity(dict(a=ok, b=missing)) == dict(status="incomplete", failed=[], not_run=["b"])
    assert compare.validity(dict(a=bad, b=missing))["status"] == "failed"
