#!/usr/bin/env python3
"""Play the validation takes through a trained model, next to the originals."""
import argparse
from pathlib import Path

import soundfile as sf
import torch

from engine_ddsp.generic_ddsp import GenericControlDDSP
from engine_ddsp.paired_data import PairedTakeDataset


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path, help="best.pt from a training run")
    p.add_argument("out", type=Path, help="new folder for the .wav files")
    args = p.parse_args(argv)
    if args.out.exists():
        raise SystemExit(f"{args.out} already exists; choose a new folder")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    saved = torch.load(args.checkpoint, map_location=device, weights_only=True)
    config, weights = saved["config"], saved["model_state_dict"]
    data = PairedTakeDataset(config["data"]["root"], split="val", train=False,
                             chunk_s=config["data"].get("chunk_s", 10.0))
    settings = {k: v for k, v in config["model"].items()
                if k not in ("n_controls", "channel_names", "n_sounds")}
    model = GenericControlDDSP(
        n_controls=len(data.index["channels"]),
        channel_names=[c["name"] for c in data.index["channels"]],
        n_sounds=weights["sound_emb.weight"].shape[0],
        **settings,
    ).to(device)
    model.load_state_dict(weights)
    model.eval()

    torch.manual_seed(0)
    args.out.mkdir(parents=True)
    for take in data.loaded:
        controls = torch.from_numpy(take["controls"]).unsqueeze(0).to(device)
        sound_id = torch.tensor([take["sound_id"]], device=device)
        with torch.no_grad():
            audio = model(controls, sound_id).squeeze().cpu().numpy()
        name = f"{take['sound']}_{take['curve']}"
        sf.write(args.out / f"{name}_1_original.wav", take["audio"][: len(audio)], 48000, subtype="FLOAT")
        sf.write(args.out / f"{name}_2_model.wav", audio, 48000, subtype="FLOAT")
        print(f"wrote {name}")


if __name__ == "__main__":
    main()
