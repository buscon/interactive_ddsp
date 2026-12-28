import json
import hashlib
import io
import os
from pathlib import Path
from typing import Tuple

import numpy as np
import pytest
import soundfile as sf
import torch

from seawaves.eval import compare_wild as compare
from seawaves.tests.test_mapper_wild import fixture_bank
from seawaves.export.nnar_v2 import SeaWavesNNARV2
from seawaves.export.nnar_wild import SeaWavesWild


class BrokenWild(SeaWavesWild):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (self.forward_stems(x).sum(1, keepdim=True) + .1).clamp(-1., 1.)


def test_historical_control_hashes():
    key = json.loads(Path(
        "/home/marcello/data/seawaves_ddsp/listening/"
        "v3-layered-task2-fix2-20261225/key.json"
    ).read_text())
    scenarios = compare.default_scenarios()
    assert tuple(scenarios)[:7] == tuple(key["scenarios"])
    for name in tuple(scenarios)[:7]:
        for stream, controls in compare.control_streams(*scenarios[name]).items():
            assert compare.stream_hash(*controls) == key["scenarios"][name]["stream_controls_sha256"][stream]


def test_physical_threshold_is_strict_float32():
    threshold = np.float32(0.98)
    values = np.array([np.nextafter(threshold, np.float32(0)), threshold,
                       np.nextafter(threshold, np.float32(1))], np.float32)
    assert compare.physical_gate(values).tolist() == [0, 0, 1]


def test_new_scenario_layout():
    scenarios = compare.default_scenarios()
    assert tuple(len(s) // compare.SR for s, _ in scenarios.values()) == (
        20, 20, 30, 30, 60, 30, 18, 24, 46)
    s, g = scenarios["08_low_proximity_steps"]
    assert [float(s[int(t * compare.SR)]) for t in (0, 3, 7, 11, 15, 19, 23)] == [
        0, *[float(np.float32(x)) for x in (.1, .2, .3, .4, .5)], 0]
    assert not g.any()
    s, g = scenarios["09_continuous_hold"]
    assert np.array_equal(g, compare.physical_gate(s))
    assert g[:2 * compare.SR].sum() == 0
    assert g[2 * compare.SR:42 * compare.SR].sum() == 40 * compare.SR
    assert g[42 * compare.SR:].sum() == 0


@pytest.fixture
def scripted_models(tmp_path):
    models = {}
    for kind, cls in (("v2", SeaWavesNNARV2), ("wild", SeaWavesWild)):
        path = tmp_path / (kind + ".ts")
        torch.jit.save(torch.jit.script(cls(fixture_bank(), [1.] * 96,
                                           1.7575876641916413).eval()), str(path))
        models[kind] = path.read_bytes()
    return models


@pytest.mark.parametrize("kind", ["v2", "wild"])
def test_native_mix_and_independently_validated_stems(scripted_models, kind):
    sensor = np.full(192 * 24, .5, np.float32)
    gate = np.zeros_like(sensor)
    gate[192 * 4:192 * 6] = 1.
    result = compare.render_stems(scripted_models[kind], kind, sensor, gate)
    assert np.count_nonzero(result["mix"][:192]) == 0
    assert np.count_nonzero(result["waves"]) > 0
    np.testing.assert_allclose(result["mix"], np.clip(result["background"] + result["waves"], -1, 1),
                               atol=1e-5, rtol=0)
    assert result["validation"]["status"] == "PASS"
    if kind == "wild":
        assert result["state"]["accepted_events"] == 1
    no_wave = compare.render_stems(scripted_models[kind], kind, sensor, np.zeros_like(gate))
    assert np.count_nonzero(no_wave["waves"]) == 0


def test_bad_public_mix_fails_verdict():
    checks = {"identity": {"status": "FAIL"}}
    assert compare.verdict(checks, {"identity": True}) == "FAIL"


def test_clip_and_nonfinite_are_not_accepted():
    assert compare.peak_check(np.array([0., .9], np.float32))["status"] == "FAIL"
    assert compare.peak_check(np.array([0., 1.1], np.float32))["clipped_samples"] == 1
    with pytest.raises(ValueError):
        compare.peak_check(np.array([float("nan")], np.float32))


@pytest.mark.parametrize("kind", ["v2", "wild"])
def test_irregular_callback_matches_regular(scripted_models, kind):
    s = np.full(192 * 12 + 37, .5, np.float32)
    g = np.zeros_like(s)
    g[211:245] = 1.
    a = compare._render(compare._load(scripted_models[kind]), s, g, [1024])
    b = compare._render(compare._load(scripted_models[kind]), s, g, [1, 191, 192, 193, 512])
    np.testing.assert_allclose(a, b, atol=1e-5, rtol=0)


def test_measurement_windows_account_for_fifo():
    controls = np.zeros(1000, np.float32)
    controls[50:150] = 1
    mask = compare.active_mask(controls, np.zeros_like(controls))
    assert np.flatnonzero(mask).tolist() == list(range(242, 342))
    y = np.zeros_like(controls)
    y[mask] = .25
    metrics = compare.file_metrics(y, mask)
    assert metrics["sample_peak"] == .25
    assert metrics["matched_rms"] == .25
    assert metrics["full_rms"] == pytest.approx(.25 * np.sqrt(.1))


def test_publication_rejects_bad_names_and_existing_destination(tmp_path):
    for name in ("", ".", "..", "a/b", "../bad"):
        with pytest.raises(ValueError):
            compare.check_destination(tmp_path, name)
    (tmp_path / "existing").mkdir()
    with pytest.raises(FileExistsError):
        compare.check_destination(tmp_path, "existing")
    (tmp_path / "link").symlink_to(tmp_path / "target", target_is_directory=True)
    with pytest.raises(FileExistsError):
        compare.check_destination(tmp_path, "link")


def test_exclusive_publication_and_substitution_detection(tmp_path):
    with compare.Output(tmp_path, "set") as out:
        out.write("scenario/both/file", b"fixture")
        for bad in ("../escape", "/absolute", "a/../b", "bad//name"):
            with pytest.raises(ValueError):
                out.write(bad, b"x")
        out.publish()
    assert (tmp_path / "set/scenario/both/file").read_bytes() == b"fixture"
    with pytest.raises(FileExistsError):
        with compare.Output(tmp_path, "set"):
            pass
    with compare.Output(tmp_path, "second") as out:
        out.write("scenario/file", b"first")
        os.rename(out.staging / "scenario", out.staging / "displaced")
        (out.staging / "scenario").symlink_to(out.staging / "displaced", target_is_directory=True)
        with pytest.raises(RuntimeError, match="changed"):
            out.publish()
    assert not (tmp_path / "second").exists()


def test_wild_hold_trace_counts_and_plateau(scripted_models):
    trace = compare.wild_hold_trace(scripted_models["wild"], 10001)
    starts = trace["starts"]
    assert len([e for e in starts if e["frame"] <= 7500]) == 31
    assert len([e for e in starts if e["frame"] < 10000]) == 46
    assert len(starts) == 47 and starts[-1]["frame"] == 10000
    assert all(0 <= e["intensity"] <= 1 for e in starts)
    assert starts[-1]["intensity"] == 1
    assert compare.hold_trace_check(trace)["status"] == "PASS"
    starts[10]["intensity"] = -1
    assert compare.hold_trace_check(trace)["status"] == "FAIL"


def test_full_render_hold_event_count_is_required():
    assert compare.rendered_hold_check(46 * compare.SR, 46)["status"] == "PASS"
    assert compare.rendered_hold_check(46 * compare.SR, 47)["status"] == "FAIL"
    assert compare.rendered_hold_check(1000, 0)["status"] == "NOT_MEASURED"


def test_public_entry_requires_opt_in_and_pinned_direct_child(tmp_path, monkeypatch):
    root = tmp_path / "listening"
    root.mkdir()
    monkeypatch.setattr(compare, "LISTENING_ROOT", root)
    called = []
    monkeypatch.setattr(compare, "_run", lambda *args, **kw: called.append((args, kw)))
    with pytest.raises(ValueError, match="trusted"):
        compare.run(tmp_path / "wild.ts", "a" * 64, root / "new")
    for path in (root / ".." / "outside", root / "nested" / "new", Path("relative")):
        with pytest.raises(ValueError):
            compare.run(tmp_path / "wild.ts", "a" * 64, path, trusted_writer=True)
    with pytest.raises(ValueError, match="hash"):
        compare.run(tmp_path / "wild.ts", "wrong", root / "new", trusted_writer=True)
    compare.run(tmp_path / "wild.ts", "a" * 64, root / "new", trusted_writer=True)
    args, kwargs = called[0]
    assert args[0:2] == (root, "new")
    assert args[3]["v2"] == compare.REFERENCE_HASH
    assert kwargs == {}


def test_historical_hash_verification_rejects_mutated_controls():
    controls = compare.default_scenarios()
    key = json.loads(compare.HISTORICAL_KEY.read_text())
    compare.verify_historical_controls(controls, key)
    name = "05_combined"
    s, g = controls[name]
    changed = s.copy()
    changed[0] = .25
    controls[name] = changed, g
    with pytest.raises(ValueError, match="historical control"):
        compare.verify_historical_controls(controls, key)


def test_output_rejects_replaced_file_and_destination_race(tmp_path):
    with compare.Output(tmp_path, "replaced") as out:
        out.write("a/file", b"before")
        os.rename(out.staging / "a/file", out.staging / "a/original")
        (out.staging / "a/file").write_bytes(b"substitute")
        with pytest.raises(RuntimeError, match="changed"):
            out.publish()
    with compare.Output(tmp_path, "race") as out:
        out.write("file", b"new")
        (tmp_path / "race").mkdir()
        (tmp_path / "race" / "keep").write_text("untouched")
        with pytest.raises(FileExistsError):
            out.publish()
        assert (tmp_path / "race" / "keep").read_text() == "untouched"


def test_output_rejects_ancestor_symlink(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(root, target_is_directory=True)
    with pytest.raises(OSError):
        with compare.Output(alias, "new"):
            pass
    assert not (root / "new").exists()


def test_corrupt_and_stateful_models_rejected(tmp_path, scripted_models):
    paths = {}
    hashes = {}
    for kind, blob in scripted_models.items():
        path = tmp_path / f"{kind}.ts"
        path.write_bytes(blob)
        paths[kind] = path
        hashes[kind] = hashlib.sha256(blob).hexdigest()
    paths["wild"].write_bytes(b"not a model")
    hashes["wild"] = hashlib.sha256(b"not a model").hexdigest()
    with pytest.raises(RuntimeError):
        compare._model_inputs(paths, hashes)
    wild = compare._load(scripted_models["wild"])
    wild.playing = torch.tensor(1)
    torch.jit.save(wild, str(paths["wild"]))
    hashes["wild"] = hashlib.sha256(paths["wild"].read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="initial state"):
        compare._model_inputs(paths, hashes)


@pytest.mark.parametrize("kind", ["v2", "wild"])
def test_partially_corrupted_fifo_rejected(tmp_path, scripted_models, kind):
    paths = {}
    hashes = {}
    for k, blob in scripted_models.items():
        path = tmp_path / f"{k}.ts"
        path.write_bytes(blob)
        paths[k] = path
        hashes[k] = hashlib.sha256(blob).hexdigest()
    model = compare._load(scripted_models[kind])
    model.out_fifo = torch.ones_like(model.out_fifo)
    torch.jit.save(model, str(paths[kind]))
    hashes[kind] = hashlib.sha256(paths[kind].read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="initial state"):
        compare._model_inputs(paths, hashes)


def test_model_drift_at_final_write_prevents_publication(tmp_path, scripted_models, monkeypatch):
    paths = {}
    hashes = {}
    for kind, blob in scripted_models.items():
        path = tmp_path / (kind + ".ts")
        path.write_bytes(blob)
        paths[kind] = path
        hashes[kind] = hashlib.sha256(blob).hexdigest()
    root = tmp_path / "listening"
    root.mkdir()
    controls = {name: (np.zeros(192, np.float32), np.zeros(192, np.float32))
                for name in compare.default_scenarios()}
    real_write = compare.Output.write

    def write_and_drift(out, name, data):
        real_write(out, name, data)
        if name == "metrics.json":
            paths["wild"].write_bytes(b"changed")

    monkeypatch.setattr(compare.Output, "write", write_and_drift)
    with pytest.raises(RuntimeError, match="model or source changed"):
        compare._run(root, "drift", paths, hashes, controls, synthetic=True)
    assert not (root / "drift").exists()


def test_model_file_identity_replacement_rejected(tmp_path, scripted_models, monkeypatch):
    paths = {}
    hashes = {}
    for kind, blob in scripted_models.items():
        path = tmp_path / (kind + ".ts")
        path.write_bytes(blob)
        paths[kind] = path
        hashes[kind] = hashlib.sha256(blob).hexdigest()
    root = tmp_path / "listening"
    root.mkdir()
    controls = {name: (np.zeros(192, np.float32), np.zeros(192, np.float32))
                for name in compare.default_scenarios()}
    real_write = compare.Output.write

    def replace_same_bytes(out, name, data):
        real_write(out, name, data)
        if name == "metrics.json":
            replacement = tmp_path / "replacement.ts"
            replacement.write_bytes(scripted_models["wild"])
            os.replace(replacement, paths["wild"])

    monkeypatch.setattr(compare.Output, "write", replace_same_bytes)
    with pytest.raises(RuntimeError, match="model or source changed"):
        compare._run(root, "drift", paths, hashes, controls, synthetic=True)
    assert not (root / "drift").exists()


@pytest.mark.parametrize("kind", ["v2", "wild"])
def test_reset_fade_with_partial_hop(scripted_models, kind):
    result = compare.reset_probe(scripted_models[kind], kind)
    assert result["pending_peak"] > 0
    assert result["max_abs_error"] <= 1e-6
    assert result["last_sample"] == 0
    assert result["status"] == "PASS"
    assert result["seed_after_reset"] == (compare.SEED + 7368787) % 16777213


def test_deliberately_broken_mix_fails_verdict():
    model = torch.jit.script(BrokenWild(fixture_bank(), [1.] * 96,
                                       1.7575876641916413).eval())
    encoded = io.BytesIO()
    torch.jit.save(model, encoded)
    sensor = np.full(8 * 192, .5, np.float32)
    result = compare.render_stems(encoded.getvalue(), "wild", sensor, np.zeros_like(sensor))
    assert compare.verdict({"broken": result["validation"]}, {"broken": True}) == "FAIL"


def test_v2_diagnostic_saturation_rejected(scripted_models):
    model = compare._load(scripted_models["v2"])
    model.gain *= 1e9
    encoded = io.BytesIO()
    torch.jit.save(model, encoded)
    sensor = np.full(12 * 192, 1., np.float32)
    with pytest.raises(ValueError, match="saturated"):
        compare.render_stems(encoded.getvalue(), "v2", sensor, np.ones_like(sensor))


def test_scenario_measurements_use_delayed_settled_windows():
    wave = np.zeros(24 * compare.SR, np.float32)
    for i, amplitude in enumerate((.1, .2, .3, .4, .5)):
        a = (2 + 4*i)*compare.SR + compare.HOP
        b = min((6 + 4*i)*compare.SR + compare.HOP, len(wave))
        wave[a:b] = amplitude
    measures = compare.scenario_measurements("08_low_proximity_steps", wave, wave)
    assert measures["status"] == "INFO"
    assert measures["plateaus"]["0.1"]["rms"] == pytest.approx(.1)
    assert measures["plateaus"]["0.5"]["ratio_to_0.1"] == pytest.approx(5.)
    assert compare.scenario_measurements("08_low_proximity_steps", wave[:100], wave[:100])["status"] == "NOT_MEASURED"


def test_onset_measurements_and_release_while_near():
    mix = np.zeros(20 * compare.SR, np.float32)
    wave = np.zeros_like(mix)
    start = 16 * compare.SR + compare.HOP
    wave[start:start + compare.SR * 2] = .25
    mix[:] = wave
    result = compare.scenario_measurements("05_combined", mix, wave)
    assert result["onsets"][0]["boundary_jump"] == .25
    assert result["onsets"][0]["early_rms"] == .25
    assert result["release_while_near_rms"] > 0


@pytest.mark.parametrize("kind", ["v2", "wild"])
def test_stream_probe_checks_partition_and_reentry(scripted_models, kind):
    result = compare.stream_probe(scripted_models[kind])
    assert result["partition"]["status"] == "PASS"
    assert result["reentry"]["status"] == "PASS"
    assert result["partition"]["max_abs_error"] < 1e-4
    assert result["reentry"]["max_abs_error"] < 1e-6


def test_required_measurements_cannot_be_implicitly_accepted():
    required = compare.required_measurement_keys()
    diagnostics = {key: {"status": "INFO"} for key in required}
    assert compare.measurement_coverage(diagnostics)["status"] == "PASS"
    diagnostics.pop(required[0])
    assert compare.measurement_coverage(diagnostics)["status"] == "NOT_MEASURED"
    diagnostics[required[0]] = {"status": "FAIL"}
    assert compare.measurement_coverage(diagnostics)["status"] == "FAIL"


def test_pinned_input_snapshot_rejects_hash_and_identity_changes(tmp_path):
    p = tmp_path / "input"
    p.write_bytes(b"fixture")
    expected = {p: hashlib.sha256(b"fixture").hexdigest()}
    snapshot = compare.pinned_snapshot(expected)
    assert snapshot[str(p)]["sha256"] == expected[p]
    p.write_bytes(b"changed")
    with pytest.raises(ValueError, match="protected input"):
        compare.pinned_snapshot(expected)
    p.unlink()
    p.symlink_to(tmp_path / "elsewhere")
    with pytest.raises(ValueError, match="protected input"):
        compare.pinned_snapshot(expected)


def test_internal_production_run_rejects_unpinned_parent_before_read(tmp_path):
    with pytest.raises(ValueError, match="pinned"):
        compare._run(tmp_path, "new", {}, {}, {}, synthetic=False)


def test_candidate_manifest_binds_candidate_and_protected_inputs(tmp_path):
    candidate = tmp_path / "candidate.ts"
    expected = {tmp_path / "source": "a" * 64}
    manifest = {"candidate_sha256": "b" * 64,
                "inputs": {str(next(iter(expected))): "a" * 64},
                "source": {"source_commit": "fixture"},
                "derivative": "V2 wild waves", "trusted_writer_precondition": True}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    result = compare.candidate_manifest(candidate, "b" * 64, expected)
    assert result["manifest"]["source"]["source_commit"] == "fixture"
    with pytest.raises(ValueError, match="candidate manifest"):
        compare.candidate_manifest(candidate, "c" * 64, expected)
    manifest["inputs"][str(next(iter(expected)))] = "0" * 64
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="candidate manifest"):
        compare.candidate_manifest(candidate, "b" * 64, expected)


# -- checks on rendered audio -------------------------------------------------
class SwappedWild(SeaWavesWild):
    """Mutant: the stem channels are exchanged; the public mix is unchanged."""

    @torch.jit.export
    def forward_stems(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            n = x.shape[2]
            new_in = torch.nan_to_num(x[0].float(), nan=0.0, posinf=0.0, neginf=0.0)
            pending = torch.cat([self.in_fifo, new_in], dim=1)
            out = self.out_fifo
            ready = (pending.shape[1] // self.hop) * self.hop
            if ready > 0:
                out = torch.cat([out, self.frames(pending[:, :ready])], dim=1)
                pending = pending[:, ready:]
            self.in_fifo = pending.clone()
            self.out_fifo = out[:, n:].clone()
            return out[:, :n].clone().view(1, 2, n).flip(1)


def save(model):
    encoded = io.BytesIO()
    torch.jit.save(torch.jit.script(model.eval()), encoded)
    return encoded.getvalue()


def wild_model(cls=SeaWavesWild):
    return cls(fixture_bank(), [1.] * 96, 1.7575876641916413)


def silent_waves(model):
    model.silent_db = float("inf")
    return model


class FirstOnly(SeaWavesWild):
    """Mutant: only the first wave of a hold is audible; events are still counted."""

    def waves_audible(self, wave_db: torch.Tensor) -> torch.Tensor:
        T = wave_db.shape[0]
        k = torch.arange(T, device=wave_db.device)
        on = (wave_db > self.silent_db).any(dim=1)
        before = (-1 - self.quiet).view(1)
        last = torch.cummax(torch.cat([before, torch.where(on, k, before)]), 0)[0][1:]
        self.quiet = (T - 1 - last[-1]).clamp(max=self.never)
        first = float(int(self.map_state[0, 15]) <= 270)
        return (k - last <= self.ringing).float() * first


class StuckMapper(torch.nn.Module):
    """Mutant: waves do not end while the hand stays near."""

    def __init__(self, inner):
        super().__init__()
        self.inner = inner
        self.register_buffer("held", torch.full((4,), -120.))

    @torch.jit.export
    def initial_state(self, batch: int, seed: int) -> torch.Tensor:
        return self.inner.initial_state(batch, seed)

    def forward(self, sensor: torch.Tensor, gate: torch.Tensor, state: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        background, waves, state = self.inner(sensor, gate, state)
        waves = waves.clone()
        held = self.held.clone()
        for i in range(sensor.shape[1]):
            if float(sensor[0, i]) > 0:
                held = torch.maximum(held, waves[0, i])
                waves[0, i] = held
            else:
                held = torch.full_like(held, -120.)
        self.held = held.clone()
        return background, waves, state


def mutant(name):
    model = wild_model({"swapped": SwappedWild, "firstonly": FirstOnly}.get(name, SeaWavesWild))
    if name == "silent":
        silent_waves(model)
    elif name == "quiet60":
        model.mapper.near_power *= 1e-6
    elif name == "flatprox":
        model.mapper.base.knee_y = torch.zeros(3, dtype=torch.float64)
        model.mapper.base.far_db = torch.zeros(4, dtype=torch.float64)
    elif name == "stuck":
        model.mapper = StuckMapper(model.mapper)
    return save(model)


def hold_controls():
    """5 s: proximity 0.5 held, one long touch from frame 40 to 900."""
    sensor = np.full(1250 * 192, .5, np.float32)
    gate = np.zeros_like(sensor)
    gate[40 * 192:900 * 192] = 1.
    sensor[gate > 0] = 1.
    return sensor, gate


def short_controls(gate_on=True):
    """1 s: proximity 0.5 held, one touch from frame 40 to 90."""
    sensor = np.full(250 * 192, .5, np.float32)
    gate = np.zeros_like(sensor)
    if gate_on:
        gate[40 * 192:90 * 192] = 1.
        sensor[gate > 0] = 1.
    return sensor, gate


def audio_status(data, kind, sensor, gate):
    r = compare.render_stems(data, kind, sensor, gate)
    return compare.audio_check(kind, sensor, gate, r["mix"], r["background"], r["waves"],
                               near_rms=compare.proximity_probe(data)["near_rms"])


@pytest.mark.parametrize("kind", ["v2", "wild"])
def test_audio_check_accepts_correct_renders(scripted_models, kind):
    zero = np.zeros(100 * 192, np.float32)
    for sensor, gate in (short_controls(), short_controls(False), (zero, zero)):
        result = audio_status(scripted_models[kind], kind, sensor, gate)
        assert result["status"] == "PASS", result


@pytest.mark.parametrize("name", ["silent", "swapped"])
def test_audio_check_rejects_wave_mutants(name):
    result = audio_status(mutant(name), "wild", *short_controls())
    assert result["status"] == "FAIL"
    assert "wave_missing_after_onset" in result["failures"] or name == "swapped"
    if name == "swapped":
        result = audio_status(mutant(name), "wild", *short_controls(False))
        assert {"wave_before_touch", "background_missing"} <= set(result["failures"])


def test_audio_check_rejects_v2_without_waves():
    model = silent_waves(SeaWavesNNARV2(fixture_bank(), [1.] * 96, 1.7575876641916413))
    result = audio_status(save(model), "v2", *short_controls())
    assert result["failures"] == ["wave_missing_after_onset"]


def test_correct_wild_passes_hold_and_proximity_checks(scripted_models):
    result = audio_status(scripted_models["wild"], "wild", *hold_controls())
    assert result["status"] == "PASS", result
    assert result["weakest_onset_db_re_near"] > 0
    probe = compare.proximity_probe(scripted_models["wild"])
    assert probe["status"] == "PASS"
    assert min(probe["steps_db"]) > 1.8


@pytest.mark.parametrize("name,failure", [("quiet60", "wave_missing_after_onset"),
                                          ("firstonly", "wave_missing_after_onset"),
                                          ("stuck", "wave_after_event_end")])
def test_audio_check_rejects_hold_mutants(name, failure):
    result = audio_status(mutant(name), "wild", *hold_controls())
    assert result["failures"] == [failure]


def test_proximity_probe_rejects_flat_background():
    result = compare.proximity_probe(mutant("flatprox"))
    assert result["status"] == "FAIL"
    assert max(result["steps_db"]) < .5


def test_wild_schedule_matches_the_mapper(scripted_models):
    trace = compare.wild_hold_trace(scripted_models["wild"], 10001)
    assert compare.wild_schedule(np.ones(10001, bool)) == [e["frame"] for e in trace["starts"]]
    high = np.zeros(600, bool)
    high[[10, 100, 135, 300]] = True      # 100: too soon after 10
    assert compare.wild_schedule(high) == [10, 135, 300]


def test_audio_check_silence_rules():
    zero = np.zeros(200 * 192, np.float32)
    noise = zero.copy()
    noise[-1] = 1e-9
    result = compare.audio_check("wild", zero, zero, noise, zero, zero)
    assert result["failures"] == ["sound_without_controls"]
    sensor = zero.copy()
    sensor[10 * 192:20 * 192] = .5          # inactive from frame 20 on
    mix = zero.copy()
    mix[71 * 192 - 1] = 1e-9                # last sample allowed to be nonzero
    assert compare.audio_check("wild", sensor, zero, mix, zero, zero)["status"] == "PASS"
    mix[71 * 192] = 1e-9
    result = compare.audio_check("wild", sensor, zero, mix, zero, zero)
    assert result["failures"] == ["sound_without_controls"]


class Echo(torch.nn.Module):
    """The touch gate delayed by ``delay`` samples; ``stuck`` never releases."""

    def __init__(self, delay: int, stuck: bool):
        super().__init__()
        self.stuck: bool = stuck
        self.register_buffer("fifo", torch.zeros(delay))
        self.register_buffer("latch", torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g = x[0, 2]
        if self.stuck:
            g = torch.cummax(torch.cat([self.latch, g]), 0)[0][1:]
            self.latch = g[-1:].clone()
        both = torch.cat([self.fifo, g])
        self.fifo = both[g.shape[0]:].clone()
        return both[:g.shape[0]].clone().view(1, 1, -1)


@pytest.mark.parametrize("kind", ["v2", "wild"])
def test_timing_probe_measures_latency_and_release(scripted_models, kind):
    result = compare.timing_probe(scripted_models[kind])
    assert result["latency"]["status"] == "PASS"
    assert result["latency"]["measured_samples"] == 192
    assert result["release"]["status"] == "PASS"
    assert 0 < result["release"]["measured_samples"] <= 51 * 192


def test_timing_probe_rejects_wrong_latency_and_release():
    model = wild_model()
    model.out_fifo = torch.zeros(2, 384)        # really one hop later
    result = compare.timing_probe(save(model))
    assert result["latency"]["status"] == "FAIL"
    assert result["latency"]["measured_samples"] == 384
    assert compare.timing_probe(save(Echo(192, False)))["release"]["status"] == "PASS"
    result = compare.timing_probe(save(Echo(192, True)))
    assert result["latency"]["status"] == "PASS"
    assert result["release"]["status"] == "FAIL"


def test_physical_rule_mismatch_of_every_stream():
    found = {name: compare.physical_rule(*compare.control_streams(*pair)["both"])
             for name, pair in compare.default_scenarios().items()}
    expected = {"02_near": 20., "03_approach_withdraw": 6.4, "05_combined": 31.6,
                "06_interaction_scripted": 3.8}
    for name, result in found.items():
        assert result["mismatch_seconds"] == pytest.approx(expected.get(name, 0.), abs=.05), name
        assert result["inconsistent"] is (name in expected)


def test_verdict_fails_closed():
    expected = {"a": True, "info": False}
    good = {"a": {"status": "PASS"}, "info": {"status": "INFO"}}
    assert compare.verdict(good, expected) == "PASS"
    assert compare.verdict({}, {}) == "NOT_MEASURED"
    assert compare.verdict({}, expected) == "NOT_MEASURED"
    assert compare.verdict({"a": {"status": "PASS"}}, expected) == "NOT_MEASURED"
    for bad in ({"a": {"status": "pass"}}, {"a": {}}, {"a": {"status": "INFO"}},
                {"extra": {"status": "PASS"}}):
        assert compare.verdict({**good, **bad}, expected) == "FAIL", bad


def test_expected_checks_cover_every_stream():
    expected = compare.expected_checks(tuple(compare.default_scenarios()))
    for kind in ("v2", "wild"):
        for key in ("latency", "release", "partition", "reentry", "reset_partial_hop"):
            assert expected[f"{kind}_{key}"] is True
        assert expected[f"09_continuous_hold/both/{kind}/audio"] is True
    assert expected["wild_proximity_levels"] is True
    assert expected["01_far/both/v2/headroom"] is False
    assert expected["01_far/both/wild/headroom"] is True
    assert sum(key.endswith("/audio") for key in expected) == 9 * 3 * 2


@pytest.mark.parametrize("field,value", [
    ("forward_params", torch.tensor([3, 1, 2, 1])), ("reset_params", torch.tensor([0])),
    ("_methods", ["forward", "extra"]), ("_attributes", ["gain"]), ("quiet", torch.tensor(0))])
@pytest.mark.parametrize("kind", ["v2", "wild"])
def test_model_abi_rejected(tmp_path, scripted_models, kind, field, value):
    model = (SeaWavesNNARV2 if kind == "v2" else SeaWavesWild)(
        fixture_bank(), [1.] * 96, 1.7575876641916413)
    setattr(model, field, value)
    paths, hashes = write_models(tmp_path, {**scripted_models, kind: save(model)})
    with pytest.raises(ValueError, match="initial state"):
        compare._model_inputs(paths, hashes)


# -- whole runs ----------------------------------------------------------------
def write_models(folder, blobs):
    paths, hashes = {}, {}
    for kind, blob in blobs.items():
        path = folder / (kind + ".ts")
        path.write_bytes(blob)
        paths[kind] = path
        hashes[kind] = hashlib.sha256(blob).hexdigest()
    return paths, hashes


@pytest.mark.parametrize("name,expected", [
    ("silent", "05_combined/both/wild/audio"), ("swapped", "05_combined/both/wild/audio"),
    ("quiet60", "05_combined/both/wild/audio"), ("firstonly", "05_combined/both/wild/audio"),
    ("stuck", "05_combined/both/wild/audio"), ("flatprox", "wild_proximity_levels")])
def test_run_verdict_fails_for_wave_mutants(tmp_path, scripted_models, name, expected):
    paths, hashes = write_models(tmp_path, {**scripted_models, "wild": mutant(name)})
    root = tmp_path / "listening"
    root.mkdir()
    zero = np.zeros(192, np.float32)
    controls = {scenario: (zero, zero) for scenario in compare.default_scenarios()}
    controls["05_combined"] = hold_controls()
    output = compare._run(root, "mutant", paths, hashes, controls, synthetic=True)
    metrics = json.loads((output / "metrics.json").read_text())
    assert metrics["status"] == "FAIL"
    failed = {k for k, c in metrics["checks"].items() if c["status"] == "FAIL"}
    assert expected in failed
    assert all(k.endswith("/wild/audio") or k.startswith("wild_") for k in failed)


def test_failed_publication_claims_no_completion(tmp_path, scripted_models, monkeypatch):
    paths, hashes = write_models(tmp_path, scripted_models)
    root = tmp_path / "listening"
    root.mkdir()
    controls = {name: (np.zeros(192, np.float32), np.zeros(192, np.float32))
                for name in compare.default_scenarios()}

    def fail(out):
        raise OSError("rename failed")

    monkeypatch.setattr(compare.Output, "publish", fail)
    with pytest.raises(OSError, match="rename failed"):
        compare._run(root, "new", paths, hashes, controls, synthetic=True)
    staging = next(root.glob(".new.*.partial"))
    assert not (staging / "completion.json").exists()
    key = json.loads((staging / "key.json").read_text())
    assert "completion" not in key and key["publication_status"] != "complete"


@pytest.mark.skipif(os.environ.get("SEAWAVES_FULL_TEST") != "1",
                    reason="about 4 min and 1.1 GB; set SEAWAVES_FULL_TEST=1")
def test_full_synthetic_run_passes(tmp_path, scripted_models):
    """Slow (minutes; leaves about 1 GB in tmp_path): every scenario at full length, verdict PASS."""
    paths, hashes = write_models(tmp_path, scripted_models)
    root = tmp_path / "listening"
    root.mkdir()
    scenarios = compare.default_scenarios()
    with pytest.raises(ValueError, match="hash"):
        compare._run(root, "bad", paths, {**hashes, "v2": "0" * 64}, scenarios, synthetic=True)
    assert not (root / "bad").exists()
    output = compare._run(root, "good", paths, hashes, scenarios, synthetic=True)
    key = json.loads((output / "key.json").read_text())
    metrics = json.loads((output / "metrics.json").read_text())
    failed = {k: c for k, c in metrics["checks"].items() if c["status"] not in ("PASS", "INFO")}
    assert not failed
    assert metrics["status"] == key["acceptance_status"] == "PASS"
    done = json.loads((output / "completion.json").read_text())
    assert done["completion"] == "complete"
    for name in ("key.json", "metrics.json"):
        assert done["sha256"][name] == hashlib.sha256((output / name).read_bytes()).hexdigest()
    assert b"license" in (output / "ATTRIBUTION.md").read_bytes().lower()
    assert len(metrics["diagnostics"]["wild_hold"]["starts"]) == 47
    for name in scenarios:
        for stream in ("both", "proximity_only", "touch_only"):
            for model in ("v2", "wild"):
                for stem in ("", "__background", "__waves"):
                    assert (output / name / stream / (model + stem + ".wav")).is_file()
    rule = key["scenarios"]["05_combined"]["physical_rule"]["both"]
    assert rule["inconsistent"] is True
    assert rule["mismatch_seconds"] == pytest.approx(31.6, abs=.05)
    names = sorted(p.name for p in (output / "shortlist").iterdir())
    assert names == sorted(key["shortlist"]) and len(names) == 18
    assert key["shortlist"]["4_release_while_near_WILD.wav"]["scenario"] == "05_combined"
    for folder, entries in (("shortlist/", key["shortlist"]), ("", metrics["files"])):
        for relative, entry in entries.items():
            path = output / (folder + relative)
            assert entry["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
            samples = sf.read(path, dtype="float32")[0]
            assert entry["samples_sha256"] == hashlib.sha256(samples.tobytes()).hexdigest()
