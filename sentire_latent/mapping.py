"""Paper-faithful deterministic feature-to-RAVE latent trajectories."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np


PAPER_CITATION = (
    "Stötzner & Nürnberger, 'Exploring Latent Space Audio Generation for "
    "Data Sonification', SMC 2026, CC BY 3.0."
)


def _finite_array(values: Any, *, name: str = "features") -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    return array


@dataclass(frozen=True)
class FeatureNormalizer:
    """Feature-wise statistics and transform; zero-variance columns map to zero."""

    mean: np.ndarray
    scale: np.ndarray
    ddof: int = 1

    @classmethod
    def fit(cls, values: Any, ddof: int = 1) -> "FeatureNormalizer":
        array = _finite_array(values)
        if array.ndim == 1:
            array = array[:, None]
        if array.ndim != 2:
            raise ValueError("features must have shape (observations, features)")
        if not isinstance(ddof, int) or ddof < 0:
            raise ValueError("ddof must be a non-negative integer")
        if array.shape[0] <= ddof:
            raise ValueError("not enough observations for requested ddof")
        mean = array.mean(axis=0)
        scale = array.std(axis=0, ddof=ddof)
        scale[np.all(array == array[0], axis=0)] = 0.0
        return cls(mean=mean, scale=scale, ddof=ddof)

    def transform(self, values: Any) -> np.ndarray:
        array = _finite_array(values)
        one_feature_series = array.ndim == 1 and self.mean.size == 1
        one_row = array.ndim == 1 and not one_feature_series
        if one_feature_series:
            array = array[:, None]
        elif one_row:
            array = array[None, :]
        if array.ndim != 2 or array.shape[-1] != self.mean.size:
            raise ValueError("feature count does not match fitted statistics")
        result = np.zeros_like(array, dtype=np.float64)
        variable = self.scale != 0
        result[:, variable] = (array[:, variable] - self.mean[variable]) / self.scale[variable]
        if one_feature_series:
            return result[:, 0]
        return result[0] if one_row else result

    def to_dict(self) -> dict[str, Any]:
        return {"mean": self.mean.tolist(), "scale": self.scale.tolist(), "ddof": self.ddof}


def standardize(values: Any, ddof: int = 1) -> tuple[np.ndarray, dict[str, Any]]:
    """Standardize columns and return values plus explicit reusable statistics."""
    array = _finite_array(values)
    normalizer = FeatureNormalizer.fit(array, ddof=ddof)
    transformed = normalizer.transform(array)
    return transformed, normalizer.to_dict()


def _latent_array(dimensions: int, steps: int) -> np.ndarray:
    if dimensions < 1:
        raise ValueError("dimensions must be at least one")
    if steps < 1:
        raise ValueError("trajectory must contain at least one step")
    return np.zeros((1, dimensions, steps), dtype=np.float32)


def build_timeseries_trajectory(
    standardized_values: Any,
    dimensions: int = 4,
    preset: str = "paper",
) -> np.ndarray:
    """Map one standardized series to z0; other dimensions remain zero.

    ``notebook`` separately reproduces observed AirPassengers notebook additions:
    z0 is multiplied by 1.8 and z1 is the series minimum at every step.
    """
    values = _finite_array(standardized_values, name="standardized_values").reshape(-1)
    if dimensions < 1:
        raise ValueError("dimensions must be at least one")
    if preset not in {"paper", "notebook"}:
        raise ValueError("preset must be 'paper' or 'notebook'")
    latent = _latent_array(dimensions, values.size)
    latent[0, 0] = values * (1.8 if preset == "notebook" else 1.0)
    if preset == "notebook" and dimensions > 1:
        latent[0, 1] = values.min()
    return latent


def build_instance_trajectory(
    standardized_features: Any,
    *,
    petal_length: float,
    dimensions: int = 4,
    steps: int = 80,
    max_steps: int = 10,
    mode: str = "paper",
    clamp: float | None = None,
) -> np.ndarray:
    """Build one Iris-like trajectory from [petal length, sepal width,
    sepal length, petal width] standardized features.

    Paper mapping uses four dimensions and 80 steps, and specifies interval
    ``max(1, petal_length * max_steps)`` without a rounding rule or initial
    sign phase. To make discrete trajectories deterministic, this implementation
    uses Python's ties-to-even ``round`` and flips at sample zero; those are
    explicit implementation adaptations, not claims of exact paper reproduction.
    Notebook observations independently confirm that interval rounding, the
    sample-zero flip, clamp to +/-3, and post-decode waveform truncation were
    used there. This function always returns the full latent trajectory.
    """
    features = _finite_array(standardized_features).reshape(-1)
    if features.size > dimensions:
        raise ValueError("feature count exceeds requested latent dimensions")
    if mode not in {"paper", "notebook"}:
        raise ValueError("mode must be 'paper' or 'notebook'")
    if not np.isfinite(petal_length) or not 0.0 <= petal_length <= 1.0:
        raise ValueError("petal_length must be min-max normalized to [0, 1]")
    if max_steps < 1:
        raise ValueError("max_steps must be at least one")
    interval = max(1, round(max_steps * float(petal_length)))
    latent = _latent_array(dimensions, steps)
    latent[0, : features.size, :] = features[:, None]
    for start in range(0, steps, interval):
        latent[0, : min(2, features.size), start:] *= -1
    use_clamp = (3.0 if mode == "notebook" else None) if clamp is None else clamp
    if use_clamp is not None:
        if use_clamp <= 0 or not np.isfinite(use_clamp):
            raise ValueError("clamp must be a positive finite value")
        np.clip(latent, -use_clamp, use_clamp, out=latent)
    return latent


class Decoder(Protocol):
    def decode(self, latent: Any) -> Any: ...


def decode_trajectory(
    decoder: Decoder,
    trajectory: Any,
    *,
    model_dimensions: int | None = None,
    pad_to_model_latent: bool = True,
    seed: int | None = None,
    truncate_half: bool = False,
    expected_output_channels: int | None = None,
    samples_per_step: int | None = None,
) -> np.ndarray:
    """Decode a trajectory, optionally zero-padding to a model's input width.

    If padding is disabled, any model-side channel filling is outside this
    function's determinism guarantees. Seed is applied to NumPy and torch when
    available, but does not override randomness internal to a decoder.
    """
    latent = np.asarray(trajectory, dtype=np.float32)
    if latent.ndim != 3 or latent.shape[0] != 1:
        raise ValueError("trajectory must have shape (1, dimensions, time)")
    if not np.isfinite(latent).all():
        raise ValueError("trajectory must contain only finite values")
    target = model_dimensions if model_dimensions is not None else latent.shape[1]
    if target < latent.shape[1]:
        raise ValueError("model dimensions cannot be smaller than trajectory")
    if pad_to_model_latent and target > latent.shape[1]:
        latent = np.pad(latent, ((0, 0), (0, target - latent.shape[1]), (0, 0)))
    if seed is not None:
        np.random.seed(seed)
        try:
            import torch
            torch.manual_seed(seed)
        except ImportError:
            pass
    try:
        import torch
        input_value: Any = torch.from_numpy(np.ascontiguousarray(latent))
        with torch.inference_mode():
            output = decoder.decode(input_value)
        if hasattr(output, "detach"):
            output = output.detach().cpu().numpy()
    except ImportError:
        output = decoder.decode(latent)
    result = np.asarray(output)
    if not np.isfinite(result).all():
        raise ValueError("decoder output contains non-finite values")
    if expected_output_channels is not None or samples_per_step is not None:
        if result.ndim != 3 or result.shape[0] != 1:
            raise ValueError("decoder output must have shape (1, output_channels, samples)")
        if expected_output_channels is not None and result.shape[1] != expected_output_channels:
            raise ValueError("decoder output channel count disagrees with decode_params")
        if samples_per_step is not None and result.shape[-1] != latent.shape[-1] * samples_per_step:
            raise ValueError("decoder output sample count disagrees with decode_params")
    if truncate_half:
        if result.ndim < 1 or result.shape[-1] < 2:
            raise ValueError("decoded waveform is too short to truncate")
        result = result[..., : round(result.shape[-1] / 2)]
    return result


def load_torchscript_decoder(path: str | Path) -> tuple[Any, dict[str, Any]]:
    """Load a user-supplied TorchScript RAVE model exposing ``decode``."""
    import torch

    model_path = Path(path).expanduser()
    if not model_path.is_file():
        raise FileNotFoundError(f"TorchScript model not found: {model_path}")
    model = torch.jit.load(str(model_path), map_location="cpu").eval()
    if not hasattr(model, "decode"):
        raise ValueError("TorchScript model does not expose a decode method")
    metadata: dict[str, Any] = {"model_path": str(model_path.resolve())}
    for attribute in ("latent_size", "full_latent_size", "sr"):
        try:
            value = getattr(model, attribute)
            metadata[attribute] = int(value.item()) if hasattr(value, "item") else int(value)
        except (AttributeError, TypeError, ValueError, RuntimeError):
            pass
    try:
        raw_params = getattr(model, "decode_params")
    except AttributeError:
        raw_params = None
    if raw_params is not None:
        if hasattr(raw_params, "tolist"):
            raw_params = raw_params.tolist()
        try:
            params = [int(value.item()) if hasattr(value, "item") else int(value) for value in raw_params]
        except (TypeError, ValueError, RuntimeError) as exc:
            raise ValueError("model decode_params must be a sequence of integers") from exc
        if len(params) != 4 or any(value <= 0 for value in params):
            raise ValueError("model decode_params must contain four positive integers")
        metadata["decode_params"] = params
        metadata["decode_input_dims"] = params[0]
        metadata["in_ratio"] = params[1]
    if "decode_input_dims" not in metadata and "latent_size" not in metadata:
        raise ValueError("model exposes neither decode_params input width nor latent_size")
    return model, metadata
