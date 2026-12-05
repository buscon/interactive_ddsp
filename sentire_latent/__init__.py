"""Deterministic data-to-latent mapping for RAVE decoders.

The mapping follows Stötzner & Nürnberger (SMC 2026), with notebook-specific
behaviour exposed as separately named options rather than conflated with paper.
"""

from .mapping import (
    Decoder,
    FeatureNormalizer,
    build_instance_trajectory,
    build_timeseries_trajectory,
    decode_trajectory,
    standardize,
)

__all__ = [
    "Decoder",
    "FeatureNormalizer",
    "build_instance_trajectory",
    "build_timeseries_trajectory",
    "decode_trajectory",
    "standardize",
]
