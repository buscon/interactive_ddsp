"""Small optional-dependency CLI for mapping arrays and decoding user models."""

from __future__ import annotations

import argparse
import json

import numpy as np

from .mapping import (
    build_instance_trajectory,
    build_timeseries_trajectory,
    decode_trajectory,
    load_torchscript_decoder,
    standardize,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Map numeric data to a RAVE latent trajectory.")
    parser.add_argument(
        "input",
        help=(
            "headerless numeric CSV (timeseries: one column; instances: one row per "
            "instance, columns ordered petal length, sepal width, sepal length, petal width)"
        ),
    )
    parser.add_argument("--kind", choices=("timeseries", "instance"), required=True)
    parser.add_argument("--model-path", required=True, help="Local user-provided TorchScript model")
    parser.add_argument("--output", required=True, help="Decoded waveform output as .npy")
    parser.add_argument("--dimensions", type=int, default=4)
    parser.add_argument("--ddof", type=int, default=1)
    parser.add_argument(
        "--skip-header", action="store_true",
        help="Skip exactly one CSV header row; all remaining fields must be numeric",
    )
    parser.add_argument("--preset", choices=("paper", "notebook"), default="paper")
    parser.add_argument("--row", type=int, default=0, help="Instance row index (zero-based)")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--no-pad", action="store_true", help="Do not zero-pad to model latent size")
    args = parser.parse_args()

    data = np.loadtxt(
        args.input, delimiter=",", ndmin=2, skiprows=1 if args.skip_header else 0
    )
    model, metadata = load_torchscript_decoder(args.model_path)
    model_dims = metadata.get("decode_input_dims", metadata.get("latent_size"))
    if args.kind == "timeseries":
        if data.shape[1] != 1:
            parser.error("timeseries CSV must contain exactly one numeric column")
        standardized, stats = standardize(data[:, 0], ddof=args.ddof)
        trajectory = build_timeseries_trajectory(standardized, args.dimensions, args.preset)
    else:
        if not 0 <= args.row < data.shape[0] or data.shape[1] < 1:
            parser.error("--row must select an existing instance row")
        standardized, stats = standardize(data, ddof=args.ddof)
        raw_petal_length = data[:, 0]
        span = np.ptp(raw_petal_length)
        petal_length = (
            0.0 if span == 0 else
            float((raw_petal_length[args.row] - raw_petal_length.min()) / span)
        )
        trajectory = build_instance_trajectory(
            standardized[args.row], petal_length=petal_length,
            dimensions=args.dimensions, mode=args.preset,
        )
    audio = decode_trajectory(
        model, trajectory, model_dimensions=model_dims,
        pad_to_model_latent=not args.no_pad, seed=args.seed,
        truncate_half=(args.kind == "instance" and args.preset == "notebook"),
        expected_output_channels=(
            metadata["decode_params"][2] if "decode_params" in metadata else None
        ),
        samples_per_step=metadata.get("in_ratio"),
    )
    np.save(args.output, audio)
    print(json.dumps({
        "model": metadata,
        "normalization": stats,
        "trajectory_shape": list(trajectory.shape),
        "decoded_shape": list(audio.shape),
        "sample_rate_hz": metadata.get("sr"),
        "seed": args.seed,
        "output": args.output,
    }, indent=2))


if __name__ == "__main__":
    main()
