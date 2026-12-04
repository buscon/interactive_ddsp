#!/usr/bin/env python3
"""
Export a forest SensorDDSP checkpoint as an nn.ar (nn~ ABI) TorchScript model.

Replaces the earlier scripts/forest/test_forest_export.py output, which was a plain
torch.jit.trace without the nn~ ABI (no get_methods/forward_params/sr) and therefore
loaded in nn.ar with *no methods* and sampleRate 0.

This reuses SentireNN from scripts/export_sentire_nn.py (scripted, streaming, nn~ ABI,
verified in scsynth for the Sentire models) with touch_mode=1, which reproduces the
forest trainer's sensor-proxy touch features exactly.

Faithfulness to training (scripts/forest/train_forest_ddsp.py):
  * touch features: t = 30*sensor -> [log1p(t), exp(-t/0.5), clip(t,0,40)]
  * onset: SensorDDSP._onset_from_touch -> 0 < t <= 0.015
  * note = 0 -> f0 = f0_base (110 Hz)
  * filtered noise is frame-local (no FIR tail across 480-sample frames), as in
    SensorDDSP.forward / synth.fft_convolve -> noise_history=False
  * f0/amplitudes are held per 480-sample frame: synth.upsample uses F.interpolate's
    default mode='nearest' (despite its docstring) -> hold_controls=True
  * LFO base buffers: the trainer popped the config's LFO keys, so training used the
    checkpoint's (V9 5-sound) buffers. We use those, padded to n_sounds with 0.0
    (what SensorDDSP pads with), and drop the config's unused zero overrides.
  * sound_id: each trainer Dataset built its own id map. Train ids:
    0=822797, 1=822812, 2=830641, 3=830645. ids 4,5 were never trained.
    (val/test segments were evaluated with id 0.)

nn.ar ABI of the exported model:
  forward: 4 inputs [sensor 0..1, sound_id, note_hz (0 = base), reset (>0.5)], 1 output,
  in_ratio 64, sr 48000; attribute: reset.

Usage:
  python3 scripts/forest/export_forest_nn.py \
      --ckpt /tmp/opencode/forest-ddsp-training/forest_pilot_v1/checkpoints/state_best.pth \
      --config configs/forest_ddsp_v1.yaml \
      --output /tmp/opencode/forest-ddsp-export/forest_trained_nnar.ts \
      --parity-npz /tmp/opencode/forest-ddsp-data/prepared/val_822960_110.0.npz
"""
import argparse
import os
import sys
import tempfile

import numpy as np
import torch
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from export_sentire_nn import load_and_export  # noqa: E402

TRAIN_SOUND_IDS = {0: "822797", 1: "822812", 2: "830641", 3: "830645"}


def stage_run_dir(ckpt_path: str, config_path: str, run_dir: str) -> str:
    """Write config.yaml + raw state_dict into run_dir in the layout export_sentire_nn expects."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    n_sounds = int(sd["f0_base"].shape[0])
    for name in ("lfo_rate_base", "lfo_depth_mul_base", "lfo_depth_add_base"):
        buf = sd[name]
        if buf.shape[0] < n_sounds:
            sd[name] = torch.cat([buf, torch.zeros(n_sounds - buf.shape[0], dtype=buf.dtype)])
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    for name in ("lfo_rate_base", "lfo_depth_mul_base", "lfo_depth_add_base"):
        cfg["model"].pop(name, None)  # trainer ignored these; checkpoint buffers are authoritative
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.yaml"), "w") as f:
        yaml.safe_dump(cfg, f)
    torch.save(sd, os.path.join(run_dir, "state.pth"))
    return run_dir


def build_reference_model(ckpt_path: str, config_path: str):
    """SensorDDSP exactly as train_forest_ddsp.build_model builds it, with checkpoint weights."""
    sys.path.insert(0, os.path.join(ROOT, "scripts", "forest"))
    from train_forest_ddsp import build_forest_model  # type: ignore

    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    model = build_forest_model(cfg)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt["model"] if "model" in ckpt else ckpt
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model


def parity_check(ts_path: str, ckpt_path: str, config_path: str, npz_path: str,
                 n_frames: int = 100, sound_id: int = 0) -> float:
    """Batch SensorDDSP (training forward) vs exported TorchScript streamed at in_ratio frames."""
    data = np.load(npz_path, allow_pickle=True)
    sensor = data["sensor"].astype(np.float32)[:n_frames]
    t = sensor * 30.0
    touch = np.stack([np.log1p(t), np.exp(-t / 0.5), np.clip(t, 0, 40)], axis=-1).astype(np.float32)

    ref = build_reference_model(ckpt_path, config_path)
    ts = torch.jit.load(ts_path, map_location="cpu")
    ts.eval()
    in_ratio = int(ts.forward_params[1].item())

    with torch.no_grad():
        torch.manual_seed(1234)
        y_ref = ref(
            sensor=torch.from_numpy(sensor).view(1, -1, 1),
            touch=torch.from_numpy(touch).view(1, -1, 3),
            sound_id=torch.tensor([sound_id]),
            note=torch.zeros(1, n_frames, 1),
        ).reshape(-1)

        # (a) exported step_block (one 480-sample block per control frame) vs training forward.
        #     SentireNN ends with a tanh soft limiter that SensorDDSP does not have: undo it.
        torch.manual_seed(1234)
        ts.reset_state()
        y_blk = torch.cat([ts.step_block(float(v), int(sound_id), 0.0, False) for v in sensor])
        y_blk = torch.atanh(y_blk.clamp(-0.999999, 0.999999))

        # (b) nn.ar path: forward() at in_ratio-sample frames. The zero-latency FIFO computes
        #     block k at the first input frame where < in_ratio samples are buffered, reading
        #     the control value *at that moment* (causal). Feed block k's sensor at those frames.
        n_in = n_frames * 480 // in_ratio
        x = torch.zeros(1, 4, n_in)
        x[0, 1] = float(sound_id)
        buffered, k = 0, -1
        for f in range(n_in):
            while buffered < in_ratio:
                k += 1
                buffered += 480
            x[0, 0, f] = float(sensor[min(k, n_frames - 1)])
            buffered -= in_ratio
        torch.manual_seed(1234)
        ts.reset_state()
        y_fwd = torch.atanh(ts(x).reshape(-1).clamp(-0.999999, 0.999999))

    n = min(y_ref.numel(), y_fwd.numel())
    d_blk = (y_ref - y_blk).abs().max().item()
    d_fwd = (y_ref[:n] - y_fwd[:n]).abs().max().item()
    rms_ref = y_ref.pow(2).mean().sqrt().item()
    max_ref = y_ref.abs().max().item()
    print(f"Parity ({os.path.basename(npz_path)}, {n_frames} frames, sound_id {sound_id}, "
          f"in_ratio {in_ratio}, reference rms {rms_ref:.3e}, max|y_ref| {max_ref:.6f}):")
    if max_ref >= 0.95:
        raise RuntimeError(
            f"Reference peak {max_ref:.6f} >= 0.95; tanh/atanh parity comparison is unreliable"
        )
    print(f"  (a) TS step_block vs training forward : max abs diff {d_blk:.3e}")
    print(f"  (b) TS nn.ar forward() vs training fwd: max abs diff {d_fwd:.3e}")
    return max(d_blk, d_fwd)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--config", default=os.path.join(ROOT, "configs", "forest_ddsp_v1.yaml"))
    ap.add_argument("--output", required=True)
    ap.add_argument("--in-ratio", type=int, default=64)
    ap.add_argument("--no-reverb", action="store_true")
    ap.add_argument("--parity-npz", default=None, help="prepared npz for training-forward parity check")
    ap.add_argument("--parity-tol", type=float, default=1e-4)
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    noise_only = bool(cfg.get("model", {}).get("noise_only", False))

    with tempfile.TemporaryDirectory(prefix="forest_nn_run_") as run_dir:
        stage_run_dir(args.ckpt, args.config, run_dir)
        load_and_export(
            run_dir=run_dir,
            ckpt_name="state.pth",
            output_path=args.output,
            in_ratio=args.in_ratio,
            use_reverb=not args.no_reverb,
            touch_mode=1,
            noise_history=False,
            hold_controls=True,
            noise_only=noise_only,
        )

    if args.parity_npz:
        diff = parity_check(args.output, args.ckpt, args.config, args.parity_npz)
        if not diff <= args.parity_tol:  # NaN-safe
            print(f"PARITY FAIL: {diff:.3e} > tol {args.parity_tol:.1e}")
            sys.exit(1)
        print("PARITY OK")


if __name__ == "__main__":
    main()
