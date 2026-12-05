import os
import subprocess
import sys

import numpy as np
import pytest
import torch

from sentire_latent.mapping import (
    FeatureNormalizer,
    build_instance_trajectory,
    build_timeseries_trajectory,
    decode_trajectory,
    load_torchscript_decoder,
    standardize,
)


def test_standardization_ddof_and_zero_variance():
    values = np.array([[1.0, 7.0], [3.0, 7.0], [5.0, 7.0]])
    sample, stats = standardize(values, ddof=1)
    population, _ = standardize(values, ddof=0)
    np.testing.assert_allclose(sample[:, 0], [-1, 0, 1])
    np.testing.assert_allclose(population[:, 0], [-np.sqrt(1.5), 0, np.sqrt(1.5)])
    np.testing.assert_array_equal(sample[:, 1], 0)
    assert stats["mean"] == [3.0, 7.0]
    assert stats["scale"] == [2.0, 0.0]


def test_one_dimensional_series_standardization_and_multifeature_row():
    series, stats = standardize([1.0, 2.0, 3.0])
    assert series.shape == (3,)
    np.testing.assert_allclose(series, [-1.0, 0.0, 1.0])
    assert stats["mean"] == [2.0]
    fitted = FeatureNormalizer.fit([[1.0, 10.0], [3.0, 20.0]])
    np.testing.assert_allclose(fitted.transform([2.0, 15.0]), [0.0, 0.0])


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_nonfinite_inputs_rejected(value):
    with pytest.raises(ValueError, match="finite"):
        standardize([1.0, value])


def test_timeseries_paper_and_notebook_are_distinct():
    series = np.array([-1.0, 0.0, 1.0])
    paper = build_timeseries_trajectory(series, preset="paper")
    notebook = build_timeseries_trajectory(series, preset="notebook")
    np.testing.assert_array_equal(paper[0, 0], series)
    np.testing.assert_array_equal(paper[0, 1:], 0)
    np.testing.assert_allclose(notebook[0, 0], series * 1.8)
    np.testing.assert_array_equal(notebook[0, 1], -1.0)


def test_instance_sign_flips_padding_and_notebook_adaptations():
    paper = build_instance_trajectory(
        [4.0, 2.0, 1.0, 0.5], petal_length=0.25, steps=8,
        dimensions=6, mode="paper",
    )
    # max(1, round(10 * .25)) == 2; notebook-observed flips begin at sample 0.
    np.testing.assert_array_equal(paper[0, 0, :], [-4, -4, 4, 4, -4, -4, 4, 4])
    assert np.all(paper[0, 4:] == 0)
    notebook = build_instance_trajectory(
        [4.0, 2.0, 1.0, 0.5], petal_length=0.25, steps=8,
        mode="notebook",
    )
    assert notebook.shape == (1, 4, 8)
    assert np.max(np.abs(notebook)) <= 3.0
    assert notebook[0, 0, 0] == -3.0


class TinyDecoder:
    def decode(self, value):
        return value.numpy().sum(axis=1, keepdims=True)


def test_decoder_zero_padding_and_seed_repeatability():
    trajectory = build_timeseries_trajectory([0.25, -0.5], dimensions=2)
    decoder = TinyDecoder()
    a = decode_trajectory(decoder, trajectory, model_dimensions=5, seed=13)
    b = decode_trajectory(decoder, trajectory, model_dimensions=5, seed=13)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(a[0, 0], trajectory[0, 0])
    long_audio = decode_trajectory(
        decoder, build_timeseries_trajectory(np.arange(8.0), dimensions=2),
        truncate_half=True,
    )
    assert long_audio.shape[-1] == 4
    with pytest.raises(ValueError, match="finite"):
        decode_trajectory(decoder, np.full((1, 1, 1), np.nan))


class ScriptableStub(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.decode_params = [6, 4, 1, 1]
        self.latent_size = 4
        self.full_latent_size = 8
        self.sr = 44100

    @torch.jit.export
    def decode(self, value):
        return value[:, :1, :].repeat_interleave(4, dim=-1)


def _stub_model_path(tmp_path):
    import torch
    scripted = torch.jit.script(ScriptableStub())
    path = tmp_path / "stub.ts"
    scripted.save(str(path))
    return path


def test_decode_params_metadata_is_authoritative(tmp_path):
    model, metadata = load_torchscript_decoder(_stub_model_path(tmp_path))
    assert metadata["decode_params"] == [6, 4, 1, 1]
    assert metadata["decode_input_dims"] == 6
    assert metadata["in_ratio"] == 4


def test_decoder_output_must_match_declared_shape():
    trajectory = build_timeseries_trajectory([0.0, 1.0], dimensions=2)
    with pytest.raises(ValueError, match="sample count"):
        decode_trajectory(
            TinyDecoder(), trajectory, expected_output_channels=1, samples_per_step=2
        )


@pytest.mark.parametrize(
    "kind,csv_text,extra,expected_samples",
    [
        ("timeseries", "value\n1\n2\n3\n4\n", ["--skip-header"], 16),
        (
            "instance",
            "5.1,3.5,1.4,0.2\n4.9,3.0,1.4,0.2\n4.7,3.2,1.3,0.2\n",
            ["--preset", "notebook"], 160,
        ),
    ],
)
def test_cli_end_to_end_with_torchscript_stub(
    tmp_path, kind, csv_text, extra, expected_samples
):
    model_path = _stub_model_path(tmp_path)
    source = tmp_path / f"{kind}.csv"
    source.write_text(csv_text)
    output = tmp_path / f"{kind}.npy"
    command = [
        sys.executable, "-m", "sentire_latent.cli", str(source),
        "--kind", kind, "--model-path", str(model_path),
        "--output", str(output), "--seed", "0", *extra,
    ]
    env = os.environ.copy()
    repo = os.path.dirname(os.path.dirname(__file__))
    env["PYTHONPATH"] = repo + os.pathsep + env.get("PYTHONPATH", "")
    result = subprocess.run(command, env=env, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    audio = np.load(output)
    assert audio.shape[-1] == expected_samples
    assert np.isfinite(audio).all()
    assert '"decode_input_dims": 6' in result.stdout
    assert '"in_ratio": 4' in result.stdout
