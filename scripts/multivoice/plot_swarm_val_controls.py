#!/usr/bin/env python3
"""One-off headless control plotter for harmonicSwarm validation examples 004, 011, 017."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf

CURVES = ("004", "011", "017")
SOUND = "03_harmonicSwarm"
VIEW_DIR = Path("/home/marcello/Documents/polyddsp-runs/harmonicswarm-trainval-view-20261214")
EXAMPLES_DIR = Path("/home/marcello/Documents/polyddsp-runs/harmonicSwarm_examples_20261214")
OUT_DIR = Path("/home/marcello/Documents/polyddsp-runs/harmonicSwarm_examples_controls_20261214")

SR = 48_000
BIN_FRAMES = 240  # 5 ms at 48 kHz
PREROLL_S = 0.5
DELAY_FRAMES = 1920
HOP_FRAMES = 192


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def bin_minmax(arr: np.ndarray, bin_size: int = BIN_FRAMES) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(arr)
    n_full = n // bin_size
    trimmed = arr[: n_full * bin_size].reshape(n_full, bin_size)
    b_min = trimmed.min(axis=1)
    b_max = trimmed.max(axis=1)
    t_mid = (np.arange(n_full, dtype=np.float64) + 0.5) * (bin_size / SR)
    rem = n - n_full * bin_size
    if rem > 0:
        tail = arr[n_full * bin_size :]
        b_min = np.append(b_min, tail.min())
        b_max = np.append(b_max, tail.max())
        t_mid = np.append(t_mid, (n_full * bin_size + 0.5 * rem) / SR)
    return t_mid, b_min, b_max


def plot_curve(curve_id: str, examples_manifest: dict) -> dict:
    aiff_path = VIEW_DIR / f"{SOUND}_curve_{curve_id}.aiff"
    if not aiff_path.is_file():
        raise FileNotFoundError(aiff_path)

    aiff_sha = sha256_file(aiff_path)
    data, sr = sf.read(str(aiff_path), dtype="float32", always_2d=True)
    if sr != SR or data.shape[1] != 13:
        raise ValueError(f"{aiff_path}: unexpected sr={sr}, ch={data.shape[1]}")

    raw_frames = int(data.shape[0])
    n_render = ((raw_frames - DELAY_FRAMES) // HOP_FRAMES) * HOP_FRAMES

    # Verify against all 3 WAVs in harmonicSwarm_examples_20261214
    wav_info = {}
    for role in ("model", "model_matched", "recorded"):
        wav_name = f"{SOUND}_curve_{curve_id}_{role}.wav"
        wav_path = EXAMPLES_DIR / wav_name
        info = sf.info(str(wav_path))
        if info.frames != n_render:
            raise ValueError(
                f"{wav_name}: frames={info.frames} != n_render={n_render}"
            )
        ex_entry = next(
            e for e in examples_manifest["examples"] if e["file"] == wav_name
        )
        wav_info[role] = {
            "file": wav_name,
            "frames": int(info.frames),
            "sha256": ex_entry["sha256"],
        }

    # Slice controls 0:n_render (val loader skip=0)
    ch10_root = data[:n_render, 10].astype(np.float64)
    ch8_sensor = data[:n_render, 8].astype(np.float64)
    ch9_gate = data[:n_render, 9].astype(np.float64)
    ch12_timer = data[:n_render, 12].astype(np.float64)

    stats = {
        "ch10_root_hz": {"min": float(ch10_root.min()), "max": float(ch10_root.max())},
        "ch8_sensor": {"min": float(ch8_sensor.min()), "max": float(ch8_sensor.max())},
        "ch9_gate": {"min": float(ch9_gate.min()), "max": float(ch9_gate.max())},
        "ch12_timer_s": {"min": float(ch12_timer.min()), "max": float(ch12_timer.max())},
    }

    fig, axes = plt.subplots(4, 1, figsize=(13, 9.5), sharex=True, dpi=150)
    panels = [
        ("ch10: Root Frequency (Hz) [MODEL INPUT]", ch10_root, "#1f77b4", False),
        ("ch8: Raw Sensor (0..1) [MODEL INPUT]", ch8_sensor, "#2ca02c", False),
        ("ch9: Touch Gate (0/1) [MODEL INPUT]", ch9_gate, "#d62728", False),
        ("ch12: Sentire Timer (s) [RECORDED ONLY — NOT MODEL INPUT]", ch12_timer, "#7f7f7f", True),
    ]

    dur_s = n_render / SR
    for ax, (label, sig, color, is_non_model) in zip(axes, panels):
        t_mid, b_min, b_max = bin_minmax(sig, BIN_FRAMES)
        ax.fill_between(t_mid, b_min, b_max, color=color, alpha=0.45, linewidth=0)
        ax.plot(t_mid, 0.5 * (b_min + b_max), color=color, linewidth=0.7)
        ax.axvline(PREROLL_S, color="black", linestyle="--", linewidth=1.0)
        ax.axvspan(0.0, PREROLL_S, color="#cccccc", alpha=0.25)

        s_min, s_max = float(sig.min()), float(sig.max())
        span = max(s_max - s_min, 1e-6)
        pad = 0.12 * span
        ax.set_ylim(s_min - pad, s_max + pad)
        ax.set_xlim(0.0, dur_s)
        ax.set_ylabel(label.split(":")[0], fontsize=9, fontweight="bold")
        ax.set_title(
            f"{label}   |   min={s_min:.4g}, max={s_max:.4g}",
            loc="left",
            fontsize=9.5,
            fontweight="bold" if not is_non_model else "normal",
            color="#111111" if not is_non_model else "#444444",
        )
        ax.grid(True, alpha=0.25, linewidth=0.5)

    axes[0].text(
        PREROLL_S + 0.35,
        axes[0].get_ylim()[1] - 0.03 * (axes[0].get_ylim()[1] - axes[0].get_ylim()[0]),
        "0.5s evaluation preroll (excluded from score)",
        fontsize=8,
        va="top",
        color="#222222",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.8, edgecolor="#aaaaaa"),
    )
    axes[-1].set_xlabel(f"Time (s) — val loader skip=0, 0:{n_render} frames ({dur_s:.3f} s @ {SR} Hz), 5 ms (240-frame) min/max bins", fontsize=9.5)

    fig.suptitle(
        f"{SOUND}_curve_{curve_id} (Validation Example) — Raw Recorded Controls & Non-Model Timer\n"
        f"Nominal target 1920 frames / 40 ms delay compensation vs unshifted recorded reference\n"
        f"(not an experimentally calibrated audible alignment); 0.5s evaluation preroll excluded from score",
        fontsize=10.0,
        fontweight="bold",
        y=0.985,
    )

    prov_text = (
        f"Source AIFF: {aiff_path.name} | raw_frames={raw_frames} | n_render={n_render} | sr={SR} Hz | sha256={aiff_sha[:16]}...\n"
        f"Example WAVs (frames={n_render}): model={wav_info['model']['sha256'][:12]}... | "
        f"model_matched={wav_info['model_matched']['sha256'][:12]}... | "
        f"recorded={wav_info['recorded']['sha256'][:12]}... | ckpt_step={examples_manifest['checkpoint_step']}"
    )
    fig.text(0.5, 0.012, prov_text, ha="center", va="bottom", fontsize=7.5, family="monospace", color="#333333")
    fig.tight_layout(rect=[0.0, 0.04, 1.0, 0.925])

    out_png = OUT_DIR / f"{SOUND}_curve_{curve_id}_controls.png"
    fig.savefig(str(out_png), dpi=150)
    plt.close(fig)

    return {
        "curve": curve_id,
        "source_aiff": str(aiff_path),
        "source_aiff_sha256": aiff_sha,
        "raw_frames": raw_frames,
        "n_render": n_render,
        "duration_s": round(dur_s, 6),
        "bin_frames": BIN_FRAMES,
        "bin_ms": 5.0,
        "preroll_s": PREROLL_S,
        "nominal_delay_compensation_frames": DELAY_FRAMES,
        "nominal_delay_compensation_ms": 40.0,
        "wav_provenance": wav_info,
        "control_stats": stats,
        "png_file": out_png.name,
        "png_sha256": sha256_file(out_png),
    }


def main() -> None:
    if OUT_DIR.exists():
        raise FileExistsError(f"Output directory already exists: {OUT_DIR}")
    OUT_DIR.mkdir(parents=True, exist_ok=False)

    examples_manifest = json.loads((EXAMPLES_DIR / "manifest.json").read_text())
    records = [plot_curve(cid, examples_manifest) for cid in CURVES]

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "sound": SOUND,
        "split": "val",
        "curves": list(CURVES),
        "sample_rate_hz": SR,
        "val_loader_skip_frames": 0,
        "delay_formula": "n_render = ((raw_frames - 1920) // 192) * 192",
        "binning": {"frames": BIN_FRAMES, "ms": 5.0, "method": "min_max"},
        "notes": [
            "Validation examples 004, 011, 017 only; zero other takes, test 007/014/020, or 830737 accessed.",
            "ch10 (root Hz), ch8 (sensor), ch9 (touch gate) are the 3 model inputs; ch12 (Sentire timer) is recorded metadata and NOT a model input.",
            "Nominal target 1920 frames / 40 ms delay compensation vs unshifted recorded reference; not an experimentally calibrated audible alignment.",
            "0.5 s evaluation preroll is excluded from score.",
        ],
        "examples_manifest_sha256": sha256_file(EXAMPLES_DIR / "manifest.json"),
        "plots": records,
    }
    manifest_text = json.dumps(manifest, indent=2) + "\n"
    (OUT_DIR / "manifest.json").write_text(manifest_text)

    sha_lines = [f"{r['png_sha256']}  {r['png_file']}" for r in records]
    sha_lines.append(f"{sha256_file(OUT_DIR / 'manifest.json')}  manifest.json")
    (OUT_DIR / "SHA256SUMS").write_text("\n".join(sha_lines) + "\n")

    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
