#!/usr/bin/env python3
"""
Training script for generic multi-control DDSP using PairedTakeDataset and GenericControlDDSP.

Trains a DDSP model on paired-take aligned data with N arbitrary control channels
from a manifest (not hardcoded f0/rpm/torque like EngineDDSP).

Usage:
    python3 train_paired_ddsp.py \
      --config config_paired_v1.yaml \
      --name <run_name> \
      --root <runs_directory> \
      --steps 2000 \
      --batch 8 \
      --lr 1e-3 \
      --eval_every 250 \
      --seed 0
"""
import argparse
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.tensorboard import SummaryWriter

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from engine_ddsp.generic_ddsp import GenericControlDDSP
from engine_ddsp.paired_data import PairedTakeDataset
from engine_ddsp.synth import multiscale_fft, safe_log


def spectral_loss(pred, target, scales, overlap):
    """
    Multi-scale spectral reconstruction loss.
    
    Args:
        pred: Predicted audio (batch, samples)
        target: Target audio (batch, samples)
        scales: List of FFT sizes
        overlap: STFT overlap (0-1)
    
    Returns:
        Total loss (scalar tensor)
    """
    loss = 0.0
    for s in scales:
        pred_stft = multiscale_fft(pred, [s], overlap)[0]
        target_stft = multiscale_fft(target, [s], overlap)[0]
        
        # Magnitude loss (L1)
        loss += nn.functional.l1_loss(safe_log(pred_stft), safe_log(target_stft))
        
        # Phase loss (optional, using spectral convergence)
        # loss += nn.functional.mse_loss(pred_stft, target_stft)
    
    return loss


def masked_spectral_loss(pred, target, valid_mask, scales, overlap):
    """
    Multi-scale spectral loss with frame-level masking.
    
    Args:
        pred: Predicted audio (batch, samples)
        target: Target audio (batch, samples)
        valid_mask: Valid frame mask (batch, frames, channels) or None
        scales: List of FFT sizes
        overlap: STFT overlap (0-1)
    
    Returns:
        Masked loss (scalar tensor)
    """
    if valid_mask is None:
        return spectral_loss(pred, target, scales, overlap)
    
    # valid_mask: (batch, frames, channels) -> reduce to (batch, frames)
    mask = valid_mask.any(dim=-1).float()  # Valid if any channel is valid
    
    loss = 0.0
    total_weight = 0.0
    
    for s in scales:
        pred_stft = multiscale_fft(pred, [s], overlap)[0]
        target_stft = multiscale_fft(target, [s], overlap)[0]
        
        # STFT magnitude: (batch, freq, time)
        # Downsample mask to match STFT time dimension
        mask_time = mask.shape[1]
        stft_time = pred_stft.shape[2]
        
        if mask_time >= stft_time:
            # Interpolate mask to STFT time resolution
            mask_stft = nn.functional.interpolate(
                mask.unsqueeze(1).float(),  # (batch, 1, time)
                size=stft_time,
                mode='linear',
                align_corners=False
            ).squeeze(1)  # (batch, time)
        else:
            # Repeat mask if it's shorter
            mask_stft = nn.functional.interpolate(
                mask.unsqueeze(1).float(),
                size=stft_time,
                mode='linear',
                align_corners=False
            ).squeeze(1)
        
        # Weighted loss
        pred_log = safe_log(pred_stft)
        target_log = safe_log(target_stft)
        
        # Apply mask to frequency dimension (broadcast)
        mask_2d = mask_stft.unsqueeze(1)  # (batch, 1, time)
        loss_unmasked = torch.abs(pred_log - target_log)
        loss_masked = (loss_unmasked * mask_2d).sum()
        weight = mask_2d.sum()
        
        if weight > 0:
            loss += loss_masked / weight
            total_weight += weight
    
    return loss if total_weight > 0 else spectral_loss(pred, target, scales, overlap)


def silence_loss_fn(audio, scales, overlap):
    """
    Baseline loss: compare audio to silence.
    
    Args:
        audio: Target audio (batch, samples)
        scales: List of FFT sizes
        overlap: STFT overlap (0-1)
    
    Returns:
        Silence baseline loss (scalar tensor)
    """
    silence = torch.zeros_like(audio)
    return spectral_loss(silence, audio, scales, overlap)


def evaluate_model(model, val_loader, scales, overlap, device, mask_loss=False):
    """
    Evaluate model on validation data.
    
    Args:
        model: DDSP model
        val_loader: DataLoader for validation
        scales: FFT scales for loss
        overlap: STFT overlap
        device: torch device
        mask_loss: Whether to use masked loss
    
    Returns:
        val_loss, silence_loss, losses_by_sound
    """
    model.eval()
    val_losses = []
    silence_losses = []
    losses_by_sound = {}
    
    with torch.no_grad():
        for batch in val_loader:
            controls = batch["controls"].to(device)  # (B, T, N)
            audio = batch["audio"].to(device)  # (B, T*480)
            sound_id = batch["sound_id"].to(device)  # (B,)
            valid_mask = batch.get("valid_mask")
            if valid_mask is not None:
                valid_mask = valid_mask.to(device)
            
            # Forward
            pred = model(controls, sound_id).squeeze(-1)  # (B, T*480)
            
            # Loss
            if mask_loss and valid_mask is not None:
                loss = masked_spectral_loss(pred, audio, valid_mask, scales, overlap)
            else:
                loss = spectral_loss(pred, audio, scales, overlap)
            val_losses.append(loss.item())
            
            # Silence baseline
            sil_loss = silence_loss_fn(audio, scales, overlap)
            silence_losses.append(sil_loss.item())
            
            # Per-sound losses
            sounds = batch.get("sound", ["unknown"] * len(sound_id))
            for i, sound in enumerate(sounds):
                if sound not in losses_by_sound:
                    losses_by_sound[sound] = []
                losses_by_sound[sound].append(loss.item())
    
    model.train()
    
    # Compute means
    val_loss = float(np.mean(val_losses)) if val_losses else None
    silence_loss = float(np.mean(silence_losses)) if silence_losses else None
    
    losses_by_sound_mean = {
        k: np.mean(v) for k, v in losses_by_sound.items() if v
    }
    
    return val_loss, silence_loss, losses_by_sound_mean


def prepare_batch(batch, device):
    """Prepare a training batch."""
    # Convert numpy arrays to tensors if needed
    controls = batch["controls"]
    if isinstance(controls, np.ndarray):
        controls = torch.from_numpy(controls)
    controls = controls.to(device).float()
    
    audio = batch["audio"]
    if isinstance(audio, np.ndarray):
        audio = torch.from_numpy(audio)
    audio = audio.to(device).float()
    
    sound_id = batch["sound_id"]
    if isinstance(sound_id, np.ndarray):
        sound_id = torch.from_numpy(sound_id)
    sound_id = sound_id.to(device).long()
    
    valid_mask = batch.get("valid_mask")
    if valid_mask is not None:
        if isinstance(valid_mask, np.ndarray):
            valid_mask = torch.from_numpy(valid_mask)
        valid_mask = valid_mask.to(device).float()
    
    return {
        "controls": controls,
        "audio": audio,
        "sound_id": sound_id,
        "valid_mask": valid_mask,
        "sound": batch.get("sound", ["unknown"] * len(sound_id)),
    }


def load_config(config_path):
    """Load and validate YAML config."""
    with open(config_path) as f:
        config = yaml.safe_load(f)
    
    # Validate required sections
    required_sections = ["data", "model", "loss", "train"]
    for section in required_sections:
        if section not in config:
            raise ValueError(f"Config missing required section: {section}")
    
    # Validate data section
    if "root" not in config["data"]:
        raise ValueError("Config data.root is required")
    
    # Validate model section
    if "n_sounds" not in config["model"]:
        raise ValueError("Config model.n_sounds is required")
    
    # Validate train section
    train_defaults = {
        "lr_start": 1e-3,
        "steps": 2000,
        "seed": 0,
        "eval_every": 250,
        "save_every": 250,
    }
    for key, default in train_defaults.items():
        config["train"].setdefault(key, default)
    
    return config


def main():
    p = argparse.ArgumentParser(description="Train generic multi-control DDSP")
    p.add_argument("--config", default="config_paired_v1.yaml", help="Config YAML path")
    p.add_argument("--name", default="paired_ddsp", help="Run name")
    p.add_argument("--root", default="runs/paired_ddsp", help="Runs directory")
    p.add_argument("--steps", type=int, default=None, help="Override training steps")
    p.add_argument("--batch", type=int, default=None, help="Override batch size")
    p.add_argument("--lr", type=float, default=None, help="Override learning rate")
    p.add_argument("--eval_every", type=int, default=None, help="Override eval frequency")
    p.add_argument("--seed", type=int, default=None, help="Override random seed")
    p.add_argument("--resume", type=str, default=None, help="Resume from checkpoint")
    p.add_argument("--no_mask_loss", action="store_true", help="Disable masked loss")
    args = p.parse_args()
    
    # Load config
    config = load_config(args.config)
    
    # Override config with CLI args
    if args.steps is not None:
        config["train"]["steps"] = args.steps
        config["train"]["lr_decay_steps"] = args.steps
    if args.batch is not None:
        config["train"]["batch"] = args.batch
    if args.lr is not None:
        config["train"]["lr_start"] = args.lr
    if args.eval_every is not None:
        config["train"]["eval_every"] = args.eval_every
    if args.seed is not None:
        config["train"]["seed"] = args.seed
    
    # Set seeds
    seed = config["train"]["seed"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    
    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on {device}")
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
    
    # Run directory
    run_dir = os.path.join(args.root, args.name)
    if os.path.exists(os.path.join(run_dir, "best.pt")) and not args.resume:
        sys.exit(f"{run_dir} already holds a model; choose another --name (or use --resume)")
    os.makedirs(run_dir, exist_ok=True)
    print(f"Run directory: {run_dir}")
    
    # Save config with metadata
    run_config = config.copy()
    run_config["seed"] = seed
    try:
        git_hash = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=os.path.dirname(os.path.abspath(__file__))
        ).decode().strip()
    except Exception:
        git_hash = "unknown"
    run_config["git_hash"] = git_hash
    run_config["cli_args"] = vars(args)
    
    with open(os.path.join(run_dir, "config.yaml"), "w") as f:
        yaml.safe_dump(run_config, f, default_flow_style=False)
    
    # Logging
    writer = SummaryWriter(run_dir, flush_secs=20)
    log_file = open(os.path.join(run_dir, "train_log.csv"), "w")
    log_file.write("step,train_loss,val_loss,silence_loss,best_val_loss\n")
    
    # Load datasets
    data_config = config["data"]
    data_root = data_config["root"]
    chunk_s = data_config.get("chunk_s", 10.0)
    
    print(f"\nLoading datasets from {data_root}...")
    
    train_dataset = PairedTakeDataset(
        root=data_root,
        split="train",
        chunk_s=chunk_s,
        sounds=data_config.get("train_sounds"),
        curves=data_config.get("train_curves"),
        epoch_len=None,
        seed=seed,
        train=True,
    )
    
    val_dataset = PairedTakeDataset(
        root=data_root,
        split="val",
        chunk_s=chunk_s,
        sounds=data_config.get("val_sounds"),
        curves=data_config.get("val_curves"),
        epoch_len=None,
        seed=seed,
        train=False,
    )
    
    # Get n_controls from dataset index
    n_controls = len(train_dataset.index["channels"])
    channel_names = [c["name"] for c in train_dataset.index["channels"]]
    print(f"\nDetected {n_controls} control channels: {channel_names}")
    
    # Override from config if specified
    n_controls_config = config["model"].get("n_controls")
    if n_controls_config is not None:
        if n_controls_config != n_controls:
            print(f"Warning: config n_controls ({n_controls_config}) differs from dataset ({n_controls})")
            print(f"Using config value: {n_controls_config}")
        n_controls = n_controls_config
    
    # Get n_sounds from dataset
    n_sounds_dataset = len(train_dataset.sound_ids)
    n_sounds_config = config["model"].get("n_sounds")
    if n_sounds_config < n_sounds_dataset:
        print(f"Warning: model n_sounds ({n_sounds_config}) < dataset sounds ({n_sounds_dataset})")
        print(f"Increasing to {n_sounds_dataset}")
        n_sounds_config = n_sounds_dataset
    
    # Create model
    model_config = config["model"].copy()
    model_config["n_controls"] = n_controls
    model_config["channel_names"] = channel_names
    model_config["n_sounds"] = n_sounds_config
    
    # Remove keys that are not constructor args
    model_config.pop("n_controls", None)  # Will be set from dataset
    model_config.pop("channel_names", None)  # Will be set from dataset
    
    model = GenericControlDDSP(
        n_controls=n_controls,
        channel_names=channel_names,
        **{k: v for k, v in model_config.items() if k not in ["n_controls", "channel_names"]}
    ).to(device)
    
    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Optimizer
    lr_start = config["train"]["lr_start"]
    opt = torch.optim.Adam(model.parameters(), lr=lr_start)
    
    # Resume from checkpoint
    start_step = 0
    best_val_loss = float("inf")
    
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        opt.load_state_dict(checkpoint["optimizer_state_dict"])
        start_step = checkpoint.get("step", 0)
        best_val_loss = checkpoint.get("best_val_loss", float("inf"))
        print(f"\nResumed from step {start_step}, best_val_loss={best_val_loss:.6f}")
    
    # DataLoaders
    batch_size = config["train"].get("batch", 8)
    
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=0,
    )
    
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=0,
    )
    
    # Loss config
    loss_config = config["loss"]
    scales = loss_config.get("scales", [4096, 2048, 1024, 512, 256, 128])
    overlap = loss_config.get("overlap", 0.75)
    mask_loss = not args.no_mask_loss
    
    # Training config
    train_config = config["train"]
    total_steps = train_config["steps"]
    eval_every = train_config["eval_every"]
    save_every = train_config.get("save_every", eval_every)
    
    # LR schedule
    lr_decay_steps = train_config.get("lr_decay_steps", total_steps)
    lr_end = train_config.get("lr_end", lr_start * 0.1)
    
    def lr_lambda(step):
        """Linear warmup + cosine decay."""
        warmup_steps = 100
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        else:
            decay_length = max(lr_decay_steps - warmup_steps, 1)
            decay_step = min(step - warmup_steps, decay_length)
            decay_ratio = decay_step / decay_length
            # float(): a NumPy number in the saved optimizer state cannot be loaded safely
            return float(lr_end / lr_start + (1 - lr_end / lr_start) * (1 + np.cos(np.pi * decay_ratio)) / 2)
    
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    
    # Training loop
    print(f"\nStarting training for {total_steps} steps")
    print(f"Batch size: {batch_size}")
    print(f"Learning rate: {lr_start} -> {lr_end}")
    print(f"Evaluate every: {eval_every} steps")
    print(f"Save every: {save_every} steps")
    print()
    
    step = start_step
    step_times = []
    
    # Initial evaluation
    if start_step == 0:
        print("Initial evaluation...")
        val_loss, silence_loss, losses_by_sound = evaluate_model(
            model, val_loader, scales, overlap, device, mask_loss
        )
        if val_loss is not None:
            print(f"  Initial val_loss: {val_loss:.6f}, silence_loss: {silence_loss:.6f}")
            writer.add_scalar("val/loss", val_loss, 0)
            writer.add_scalar("val/silence_loss", silence_loss, 0)
            best_val_loss = val_loss
    
    model.train()
    
    # Create infinite loader
    def infinite_loader(loader):
        while True:
            for batch in loader:
                yield batch
    
    train_iter = infinite_loader(train_loader)
    
    for epoch in range((total_steps // len(train_loader)) + 2):
        for batch in train_iter:
            if step >= total_steps:
                break
            
            # Update LR
            lr = lr_start * lr_lambda(step)
            for g in opt.param_groups:
                g["lr"] = lr
            
            # Prepare batch
            batch_data = prepare_batch(batch, device)
            controls = batch_data["controls"]
            audio = batch_data["audio"]
            sound_id = batch_data["sound_id"]
            valid_mask = batch_data["valid_mask"]
            
            # Forward
            pred = model(controls, sound_id).squeeze(-1)  # (B, T*480)
            
            # Loss
            if mask_loss and valid_mask is not None:
                loss = masked_spectral_loss(pred, audio, valid_mask, scales, overlap)
            else:
                loss = spectral_loss(pred, audio, scales, overlap)
            
            # Guard against NaN/Inf
            if not torch.isfinite(loss).item():
                print(f"  Skipping step {step}: loss={loss.item():.6e}")
                opt.zero_grad()
                step += 1
                continue
            
            # Backward
            opt.zero_grad()
            loss.backward()
            
            # Gradient clipping
            max_grad_norm = train_config.get("max_grad_norm", 5.0)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            
            opt.step()
            scheduler.step()
            
            # Timing
            step_times.append(time.time())
            if len(step_times) > 25:
                step_times.pop(0)
            
            # Logging
            if step % 50 == 0 or step == total_steps - 1:
                if len(step_times) >= 2:
                    steps_per_sec = len(step_times) / (step_times[-1] - step_times[0])
                else:
                    steps_per_sec = 0
                
                print(f"Step {step:5d}/{total_steps}: loss={loss.item():.6f}, lr={lr:.2e}, steps/sec={steps_per_sec:.2f}")
                
                writer.add_scalar("train/loss", loss.item(), step)
                writer.add_scalar("train/lr", lr, step)
            
            # Evaluation
            if step % eval_every == 0 or step == total_steps - 1:
                print(f"  Evaluating at step {step}...")
                val_loss, silence_loss, losses_by_sound = evaluate_model(
                    model, val_loader, scales, overlap, device, mask_loss
                )
                
                if val_loss is not None:
                    print(f"    val_loss: {val_loss:.6f}, silence_loss: {silence_loss:.6f}")
                    
                    writer.add_scalar("val/loss", val_loss, step)
                    writer.add_scalar("val/silence_loss", silence_loss, step)
                    
                    for sound, sound_loss in losses_by_sound.items():
                        writer.add_scalar(f"val/loss_{sound}", sound_loss, step)
                    
                    # Save best model
                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        torch.save({
                            "model_state_dict": model.state_dict(),
                            "optimizer_state_dict": opt.state_dict(),
                            "step": step,
                            "best_val_loss": best_val_loss,
                            "config": run_config,
                        }, os.path.join(run_dir, "best.pt"))
                        print(f"    New best val_loss: {val_loss:.6f}")
                    
                    # Log to CSV
                    log_file.write(f"{step},{loss.item():.6f},{val_loss:.6f},{silence_loss:.6f},{best_val_loss:.6f}\n")
                    log_file.flush()
            
            # Checkpoint
            if step % save_every == 0 and step > 0:
                checkpoint_path = os.path.join(run_dir, f"checkpoint_{step:06d}.pt")
                torch.save({
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": opt.state_dict(),
                    "step": step,
                    "best_val_loss": best_val_loss,
                    "config": run_config,
                }, checkpoint_path)
                print(f"  Saved checkpoint: {checkpoint_path}")
            
            step += 1
        
        if step >= total_steps:
            break
    
    # Final checkpoint
    final_path = os.path.join(run_dir, "final.pt")
    torch.save({
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": opt.state_dict(),
        "step": step,
        "best_val_loss": best_val_loss,
        "config": run_config,
    }, final_path)
    print(f"\nSaved final checkpoint: {final_path}")
    
    # Save best model separately if not already saved
    if best_val_loss < float("inf"):
        best_path = os.path.join(run_dir, "best.pt")
        if not os.path.exists(best_path):
            torch.save({
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": opt.state_dict(),
                "step": step,
                "best_val_loss": best_val_loss,
                "config": run_config,
            }, best_path)
            print(f"Saved best model: {best_path}")
    
    # Save log as JSON
    log_json_path = os.path.join(run_dir, "log.json")
    log_data = {
        "total_steps": total_steps,
        "final_step": step,
        "best_val_loss": best_val_loss,
        "config": run_config,
    }
    with open(log_json_path, "w") as f:
        json.dump(log_data, f, indent=2)
    
    writer.close()
    log_file.close()
    
    print(f"\nTraining complete!")
    print(f"  Total steps: {step}")
    print(f"  Best val_loss: {best_val_loss:.6f}")
    print(f"  Run directory: {run_dir}")


if __name__ == "__main__":
    main()
