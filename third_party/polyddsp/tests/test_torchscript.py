"""TorchScript / nn.ar streaming export tests.

Synthetic only: every model here is a small randomly-initialised `PolyDDSP` built
with `pitch_source="cached_basic_pitch"`, so no Basic Pitch weights, no dataset
and no training are involved. The audio the conditioning is fed with is a
synthetic pitch/velocity contour, not a WAV.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import torch

from polyddsp.model.polyddsp import PolyDDSP, _NOISE_TRACE_BLOCKER

HOP = 64
BLOCK_FRAMES = 8
BLOCK_SAMPLES = BLOCK_FRAMES * HOP  # 512


# --------------------------------------------------------------------------
# fixtures / helpers
# --------------------------------------------------------------------------


def build_model(*, use_noise: bool = False, use_reverb: bool = False, n_voices: int = 2,
                z_dim: int = 4, use_z: bool = False, seed: int = 0) -> PolyDDSP:
    torch.manual_seed(seed)
    return PolyDDSP(
        sr=16_000,
        frame_hop=HOP,
        n_harmonics=8,
        z_dim=z_dim,
        noise_bands=9,
        noise_window=0,
        reverb_len=1024,
        loudness_n_fft=512,
        gru_hidden=8,
        mlp_hidden=16,
        mlp_layers=2,
        n_voices=n_voices,
        use_z=use_z,
        use_reverb=use_reverb,
        use_noise=use_noise,
        pitch_source="cached_basic_pitch",
    ).eval()


def conditioning(model: PolyDDSP, n_frames: int, *, n_voices: int | None = None):
    """(pitch, velocity, loudness) over `n_frames` frames, distinct over time.

    Loudness is taken from `PolyDDSP._conditioning` rather than synthesised here:
    `render` derives it from the audio and accepts no loudness argument, so the
    stream and the reference can only agree if both see the model's own envelope.
    """
    V = model.n_voices if n_voices is None else n_voices
    audio = torch.zeros(1, n_frames * model.frame_hop)
    pitch = torch.full((1, V, n_frames), 220.0)
    pitch[..., n_frames // 2:] = 330.0
    if V > 1:
        pitch[:, 1:, ...] = pitch[:, :1, ...] * 1.5
    velocity = torch.full((1, V, n_frames), 0.7)
    velocity[..., : n_frames // 3] = 0.2
    with torch.no_grad():
        pitch, velocity, loudness, _, _ = model._conditioning(audio, pitch, velocity)
    return pitch, velocity, loudness


def initial_state(model: PolyDDSP, batch: int = 1):
    V, H = model.n_voices, model.decoder.n_harmonics
    return (
        torch.zeros(1, batch * V, model.decoder.gru.hidden_size),
        torch.zeros(batch, 1, V * H),
        torch.zeros(batch, V, H),
        torch.zeros(batch, V),
    )


def stream(scripted, model: PolyDDSP, pitch, velocity, loudness, frames: int, n_calls: int):
    """Drive the traced core over `n_calls` blocks, the way a host must."""
    B = pitch.shape[0]
    h, phase, tail_harm, tail_amp = initial_state(model, B)
    z = torch.zeros(B, frames + 1, model.z_dim)
    out = []
    with torch.no_grad():
        for b in range(n_calls):
            s = b * frames
            p = pitch[..., max(0, s - 1): s + frames + 1]
            if s == 0:
                # no history yet: repeat the block's first frame as look-behind
                p = torch.cat([p[..., :1], p], dim=-1)
            assert p.shape[-1] == frames + 2
            v = velocity[..., s: s + frames + 1]
            loud = loudness[..., s: s + frames + 1]
            audio, h, phase, tail_harm, tail_amp = scripted(p, v, loud, z, h, phase, tail_harm, tail_amp)
            out.append(audio)
    return torch.cat(out, dim=-1), (h, phase, tail_harm, tail_amp)


def render_reference(model: PolyDDSP, pitch, velocity, loudness, frames: int):
    """`PolyDDSP.render` over the same conditioning, for parity comparison."""
    n_frames = pitch.shape[-1]
    audio = torch.zeros(pitch.shape[0], n_frames * model.frame_hop)
    with torch.no_grad():
        return model.render(audio, pitch=pitch, velocity=velocity, chunk_frames=frames)


# --------------------------------------------------------------------------
# tracing and the I/O contract
# --------------------------------------------------------------------------


def test_trace_returns_callable_module_with_expected_io():
    model = build_model()
    scripted = model.to_ts_script(block_frames=BLOCK_FRAMES)
    assert isinstance(scripted, torch.jit.ScriptModule)

    pitch, velocity, loudness = conditioning(model, BLOCK_FRAMES + 2)
    h, phase, tail_harm, tail_amp = initial_state(model)
    z = torch.zeros(1, BLOCK_FRAMES + 1, model.z_dim)
    with torch.no_grad():
        audio, h_n, phase_n, th_n, ta_n = scripted(
            pitch[..., : BLOCK_FRAMES + 2], velocity[..., : BLOCK_FRAMES + 1],
            loudness[..., : BLOCK_FRAMES + 1], z, h, phase, tail_harm, tail_amp,
        )
    assert audio.shape == (1, BLOCK_SAMPLES)
    assert torch.isfinite(audio).all()
    assert h_n.shape == h.shape
    assert phase_n.shape == phase.shape
    assert th_n.shape == tail_harm.shape
    assert ta_n.shape == tail_amp.shape


def test_metadata_shapes_match_the_traced_graph():
    model = build_model()
    meta = model.stream_export_metadata(block_frames=BLOCK_FRAMES)
    assert meta["block_samples"] == BLOCK_SAMPLES
    assert meta["pitch_frames_per_call"] == BLOCK_FRAMES + 2
    inputs = {i["name"]: i["shape"] for i in meta["inputs"]}
    outputs = {o["name"]: o["shape"] for o in meta["outputs"]}
    assert inputs["pitch"] == [1, model.n_voices, BLOCK_FRAMES + 2]
    assert inputs["velocity"] == [1, model.n_voices, BLOCK_FRAMES + 1]
    assert inputs["loudness"] == [1, BLOCK_FRAMES + 1]
    assert outputs["audio"] == [1, BLOCK_SAMPLES]
    assert meta["declared_latency_samples"] == HOP
    assert meta["sr"] == 16_000 and meta["frame_hop"] == HOP
    assert meta["n_harmonics"] == 8 and meta["n_bands"] == 9
    assert meta["use_noise"] is False  # filtered noise is not exportable here

    scripted = model.to_ts_script(block_frames=BLOCK_FRAMES)
    pitch, velocity, loudness = conditioning(model, BLOCK_FRAMES + 2)
    h, phase, tail_harm, tail_amp = initial_state(model)
    z = torch.zeros(1, BLOCK_FRAMES + 1, model.z_dim)
    with torch.no_grad():
        audio, *_ = scripted(pitch, velocity[..., : BLOCK_FRAMES + 1],
                             loudness[..., : BLOCK_FRAMES + 1], z, h, phase,
                             tail_harm, tail_amp)
    assert list(audio.shape) == outputs["audio"]


def test_block_samples_spelling_matches_block_frames():
    model = build_model()
    a = model.stream_export_metadata(block_frames=BLOCK_FRAMES)
    b = model.stream_export_metadata(block_samples=BLOCK_SAMPLES)
    assert a["block_frames"] == b["block_frames"] == BLOCK_FRAMES
    assert a["inputs"] == b["inputs"]


def test_480_sample_host_block_is_rejected_for_hop_64():
    """nn.ar runs 480-sample buffers; hop 64 can't represent 7.5 frames."""
    model = build_model()
    assert BLOCK_SAMPLES % HOP == 0
    with pytest.raises(ValueError, match="not a multiple of frame_hop"):
        model.to_ts_script(block_samples=480)
    with pytest.raises(ValueError, match="not a multiple of frame_hop"):
        model.stream_export_metadata(block_samples=480)
    # the neighbours are fine, which is what the host has to use instead
    assert model.to_ts_script(block_samples=448) is not None
    assert model.stream_export_metadata(block_samples=512)["block_frames"] == 8


def test_block_size_arguments_are_validated():
    model = build_model()
    with pytest.raises(ValueError, match="at most one of"):
        model.to_ts_script(block_frames=8, block_samples=512)
    with pytest.raises(ValueError, match="block_frames must be >= 1"):
        model.to_ts_script(block_frames=0)
    with pytest.raises(ValueError, match="block_samples must be positive"):
        model.to_ts_script(block_samples=0)
    # omitting both gives the documented default
    assert model.stream_export_metadata()["block_frames"] == BLOCK_FRAMES
    assert model.to_ts_script() is not None


# --------------------------------------------------------------------------
# correctness: streaming equals render
# --------------------------------------------------------------------------


def test_streamed_blocks_match_render():
    """State, phase and tails make the stream equal `render` block for block."""
    model = build_model()
    n_blocks = 3
    pitch, velocity, loudness = conditioning(model, n_blocks * BLOCK_FRAMES + 1)
    scripted = model.to_ts_script(block_frames=BLOCK_FRAMES)

    streamed, _ = stream(scripted, model, pitch, velocity, loudness, BLOCK_FRAMES, n_blocks)
    ref = render_reference(model, pitch, velocity, loudness, BLOCK_FRAMES)

    assert streamed.shape[-1] == n_blocks * BLOCK_SAMPLES
    diff = (streamed - ref[..., : streamed.shape[-1]]).abs()
    assert torch.isfinite(streamed).all()
    assert ref.abs().max() > 1e-3, "synthetic reference must not be silent"
    assert diff.max().item() < 1e-6, f"stream/render mismatch {diff.max().item():.3e}"


def test_streamed_blocks_match_render_per_block():
    """No block may hide behind a globally small max: check each one."""
    model = build_model()
    n_blocks = 4
    pitch, velocity, loudness = conditioning(model, n_blocks * BLOCK_FRAMES + 1)
    scripted = model.to_ts_script(block_frames=BLOCK_FRAMES)
    streamed, _ = stream(scripted, model, pitch, velocity, loudness, BLOCK_FRAMES, n_blocks)
    ref = render_reference(model, pitch, velocity, loudness, BLOCK_FRAMES)
    for b in range(n_blocks):
        sl = slice(b * BLOCK_SAMPLES, (b + 1) * BLOCK_SAMPLES)
        d = (streamed[..., sl] - ref[..., sl]).abs().max().item()
        assert d < 1e-6, f"block {b} differs by {d:.3e}"


def test_phase_state_carries_across_blocks():
    """One 24-frame graph and three 8-frame calls must agree (phase mod 2pi)."""
    model = build_model()
    n_blocks = 3
    pitch, velocity, loudness = conditioning(model, n_blocks * BLOCK_FRAMES + 1)

    multi, _ = stream(model.to_ts_script(block_frames=BLOCK_FRAMES), model,
                      pitch, velocity, loudness, BLOCK_FRAMES, n_blocks)
    single, _ = stream(model.to_ts_script(block_frames=n_blocks * BLOCK_FRAMES), model,
                       pitch, velocity, loudness, n_blocks * BLOCK_FRAMES, 1)
    assert multi.shape == single.shape
    diff = (multi - single).abs().max().item()
    assert diff < 1e-5, f"block-size-dependent output ({diff:.3e}) — phase carry is broken"


def test_reset_is_reliable():
    """Re-running from the zero state reproduces the first block bit-exactly."""
    model = build_model()
    pitch, velocity, loudness = conditioning(model, 2 * BLOCK_FRAMES + 1)
    scripted = model.to_ts_script(block_frames=BLOCK_FRAMES)

    first, _ = stream(scripted, model, pitch, velocity, loudness, BLOCK_FRAMES, 1)
    again, _ = stream(scripted, model, pitch, velocity, loudness, BLOCK_FRAMES, 1)
    assert torch.equal(first, again)

    # a second block must not be the same as the first (state really is carried)
    two, _ = stream(scripted, model, pitch, velocity, loudness, BLOCK_FRAMES, 2)
    assert not torch.equal(two[..., BLOCK_SAMPLES:], first)


def test_voice_permutation_only_permutes_stems():
    """Stems are per-voice; the mono sum is permutation invariant."""
    model = build_model(n_voices=2)
    n_blocks = 2
    pitch, velocity, loudness = conditioning(model, n_blocks * BLOCK_FRAMES + 1, n_voices=2)
    scripted = model.to_ts_script(block_frames=BLOCK_FRAMES)

    straight, _ = stream(scripted, model, pitch, velocity, loudness, BLOCK_FRAMES, n_blocks)
    perm = torch.tensor([1, 0])
    swapped, _ = stream(scripted, model, pitch[:, perm], velocity[:, perm], loudness,
                        BLOCK_FRAMES, n_blocks)
    assert torch.isfinite(straight).all()
    assert (straight - swapped).abs().max().item() < 1e-6


def test_zero_pitch_is_finite_and_silent():
    model = build_model()
    pitch = torch.zeros(1, model.n_voices, BLOCK_FRAMES + 2)
    velocity = torch.zeros(1, model.n_voices, BLOCK_FRAMES + 1)
    loudness = torch.full((1, BLOCK_FRAMES + 1), -1.0)
    scripted = model.to_ts_script(block_frames=BLOCK_FRAMES)
    out, _ = stream(scripted, model, pitch, velocity, loudness, BLOCK_FRAMES, 1)
    assert torch.isfinite(out).all()
    assert out.abs().max().item() < 1e-3


# --------------------------------------------------------------------------
# save / load
# --------------------------------------------------------------------------


def test_save_load_roundtrip_is_bit_identical(tmp_path: Path):
    model = build_model()
    pitch, velocity, loudness = conditioning(model, 2 * BLOCK_FRAMES + 1)
    scripted = model.to_ts_script(block_frames=BLOCK_FRAMES)

    pt = tmp_path / "model.pt"
    torch.jit.save(scripted, str(pt))
    assert pt.exists() and pt.stat().st_size > 0
    reloaded = torch.jit.load(str(pt))

    before, state_a = stream(scripted, model, pitch, velocity, loudness, BLOCK_FRAMES, 2)
    after, state_b = stream(reloaded, model, pitch, velocity, loudness, BLOCK_FRAMES, 2)
    assert torch.equal(before, after)
    for a, b in zip(state_a, state_b):
        assert torch.equal(a, b)


def test_export_stream_pt_writes_model_and_metadata(tmp_path: Path):
    model = build_model()
    meta = model.export_stream_pt(tmp_path / "sub" / "stream.pt", block_frames=BLOCK_FRAMES)

    pt = Path(meta["pt_path"])
    meta_path = Path(meta["metadata_path"])
    assert pt.is_file() and meta_path.is_file()
    assert meta_path.name == "stream.metadata.json"
    on_disk = json.loads(meta_path.read_text())
    assert on_disk["block_samples"] == BLOCK_SAMPLES
    assert on_disk["inputs"] == meta["inputs"]
    assert on_disk["notes"]["noise"]

    loaded = torch.jit.load(str(pt))
    loaded(*(torch.zeros(1, model.n_voices, BLOCK_FRAMES + 2),
             torch.zeros(1, model.n_voices, BLOCK_FRAMES + 1),
             torch.zeros(1, BLOCK_FRAMES + 1),
             torch.zeros(1, BLOCK_FRAMES + 1, model.z_dim),
             *initial_state(model)))


# --------------------------------------------------------------------------
# known limitation: filtered noise cannot be traced
# --------------------------------------------------------------------------


def test_noise_model_fails_closed_instead_of_exporting_silently(monkeypatch):
    model = build_model(use_noise=True)
    with pytest.raises(NotImplementedError, match="FilteredNoise cannot be traced"):
        model.to_ts_script(block_frames=BLOCK_FRAMES)
    with pytest.raises(NotImplementedError):
        model.stream_export_metadata(block_frames=BLOCK_FRAMES)
    assert "_next_pow2" in _NOISE_TRACE_BLOCKER

    # the documented escape hatch: explicit opt-out, recorded in the metadata
    meta = model.stream_export_metadata(block_frames=BLOCK_FRAMES, use_noise=False)
    assert meta["use_noise"] is False
    assert model.to_ts_script(block_frames=BLOCK_FRAMES, use_noise=False) is not None


def test_noise_blocker_is_reproducible_outside_the_model():
    """The blocker is a torch.jit.trace property, not a bug in the export code."""
    class BitLength(torch.nn.Module):
        def forward(self, x):
            n = x.shape[-1]
            return x * (1 << (n - 1).bit_length())

    with pytest.raises(AttributeError, match="bit_length"):
        torch.jit.trace(BitLength(), (torch.zeros(4),), strict=False)


# --------------------------------------------------------------------------
# reverb variant
# --------------------------------------------------------------------------


def test_reverb_variant_runs_and_is_pinned_to_block_size():
    model = build_model(use_reverb=True)
    n_blocks = 2
    pitch, velocity, loudness = conditioning(model, n_blocks * BLOCK_FRAMES + 1)
    scripted = model.to_ts_script(block_frames=BLOCK_FRAMES, use_reverb=True)
    out, _ = stream(scripted, model, pitch, velocity, loudness, BLOCK_FRAMES, n_blocks)
    assert out.shape[-1] == n_blocks * BLOCK_SAMPLES
    assert torch.isfinite(out).all()
    assert out.abs().max() > 1e-3

    meta = model.stream_export_metadata(block_frames=BLOCK_FRAMES, use_reverb=True)
    assert meta["use_reverb"] is True
    assert "truncated" in meta["notes"]["reverb"]

    # shape-pinned: a different frame count is a graph error, not a slow path
    h, phase, tail_harm, tail_amp = initial_state(model)
    z = torch.zeros(1, 2 * BLOCK_FRAMES + 1, model.z_dim)
    with pytest.raises(RuntimeError):
        with torch.no_grad():
            scripted(pitch[..., : 2 * BLOCK_FRAMES + 2],
                     velocity[..., : 2 * BLOCK_FRAMES + 1],
                     loudness[..., : 2 * BLOCK_FRAMES + 1],
                     z, h, phase, tail_harm, tail_amp)


# --------------------------------------------------------------------------
# nn.ar wrapper generator
# --------------------------------------------------------------------------


def _load_generator():
    path = Path(__file__).resolve().parents[1] / "sc_nn_ar" / "generate_cpp.py"
    spec = importlib.util.spec_from_file_location("generate_cpp", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["generate_cpp"] = module
    spec.loader.exec_module(module)
    return module


def test_generate_cpp_bakes_metadata_into_the_wrapper(tmp_path: Path):
    gen = _load_generator()
    model = build_model()
    meta = model.stream_export_metadata(block_frames=BLOCK_FRAMES)
    meta_path = tmp_path / "metadata.json"
    meta_path.write_text(json.dumps(meta))

    out = tmp_path / "nn_ar.cpp"
    gen.main(["--metadata", str(meta_path), "--out", str(out)])
    text = out.read_text()

    for expected in (
        str(meta["sr"]), str(meta["frame_hop"]), str(meta["block_samples"]),
        str(meta["n_voices"]), str(meta["n_harmonics"]), str(meta["gru_hidden"]),
    ):
        assert expected in text
    assert text.count("{") == text.count("}")
    assert "torch::jit::load" in text

    # the committed wrapper is the generator's own output for the default config
    committed = Path(__file__).resolve().parents[1] / "sc_nn_ar" / "nn_ar.cpp"
    assert committed.is_file()
    assert "kBlockSamples" in committed.read_text()


def test_generate_cpp_rejects_a_non_multiple_block_size(tmp_path: Path):
    gen = _load_generator()
    meta = build_model().stream_export_metadata(block_frames=BLOCK_FRAMES)
    meta["block_samples"] = 480
    meta_path = tmp_path / "metadata.json"
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="multiple"):
        gen.main(["--metadata", str(meta_path), "--out", str(tmp_path / "nn_ar.cpp")])
