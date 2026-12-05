import numpy as np
import pytest

from sentire_latent.mapping import (
    build_instance_trajectory,
    build_timeseries_trajectory,
    decode_trajectory,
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
    assert notebook.shape == (1, 4, 4)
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
    with pytest.raises(ValueError, match="finite"):
        decode_trajectory(decoder, np.full((1, 1, 1), np.nan))
