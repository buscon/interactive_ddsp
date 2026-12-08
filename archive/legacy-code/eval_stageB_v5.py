import argparse
import hashlib
import os
import json
import yaml
import numpy as np
import torch
import soundfile as sf
from scipy import signal
from scipy.stats import pearsonr
from torch.utils.tensorboard import SummaryWriter

# Add the project to path for imports
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from engine_ddsp.sensor_data_v5 import AlignedChunkDatasetV5 as AlignedChunkDataset
from engine_ddsp.sensor_ddsp import SensorDDSP
from engine_ddsp.synth import multiscale_fft, safe_log


def compute_touch_from_sensor(sensor, threshold=0.98):
    """
    Compute touch_time from sensor values.
    Rule: run length in seconds of consecutive frames with sensor >= threshold (0 when below).
    This matches the dataset's touch_time computation.
    FIX: Accumulate actual elapsed index per contact run (not final duration).
    """
    # Find consecutive runs where sensor >= threshold
    touch_time = np.zeros_like(sensor)
    run_start = 0
    
    for i in range(len(sensor)):
        if sensor[i] >= threshold:
            # FIX: count actual elapsed frames from run_start to i
            # Update each frame with its current elapsed time
            elapsed_frames = i - run_start + 1
            touch_time[i] = elapsed_frames / 100.0  # Convert frames to seconds
        else:
            # Reset run
            run_start = i + 1
    
    return touch_time


def build_synthetic_reverb(sampling_rate=48000, duration_s=1.8, pre_delay_ms=20, seed=42):
    """
    Build a synthetic reverb impulse response.
    - Exponentially decaying noise
    - RT60 about duration_s
    - Pre-delay of pre_delay_ms
    - Low-passed tail
    """
    np.random.seed(seed)
    
    # Pre-delay samples
    pre_delay_samples = int(pre_delay_ms * sampling_rate / 1000)
    
    # Decay constant for RT60
    # RT60 = duration_s, so decay to -60dB at that time
    # decay = exp(-60 * ln(10) / (20 * RT60 * sampling_rate))
    decay_factor = np.exp(-60 * np.log(10) / (20 * duration_s * sampling_rate))
    
    # Number of samples
    n_samples = int(duration_s * sampling_rate)
    
    # Generate exponentially decaying noise
    t = np.arange(n_samples) / sampling_rate
    noise = np.random.randn(n_samples)
    decay = np.exp(-t / (duration_s / 5))  # Fast initial decay
    ir = noise * decay
    
    # Apply pre-delay (shift)
    ir_full = np.zeros(pre_delay_samples + n_samples)
    ir_full[pre_delay_samples:] = ir
    
    # Low-pass filter the tail (simple moving average)
    lp_order = 101
    lp_filter = signal.windows.hann(lp_order)
    lp_filter = lp_filter / lp_filter.sum()
    ir_full = signal.convolve(ir_full, lp_filter, mode='same')
    
    # Normalize to peak = 1
    peak = np.abs(ir_full).max()
    if peak > 0:
        ir_full = ir_full / peak
    
    return ir_full


def compute_multiscale_loss(pred, target, scales, overlap, device='cpu'):
    """Compute multiscale STFT loss on chunks or full file."""
    # Pad or truncate to same length
    min_len = min(len(pred), len(target))
    pred = pred[:min_len]
    target = target[:min_len]
    
    # Convert to tensors
    pred_t = torch.from_numpy(pred).unsqueeze(0).to(device)
    target_t = torch.from_numpy(target).unsqueeze(0).to(device)
    
    # Compute loss
    pred_stft = multiscale_fft(pred_t, scales, overlap)
    target_stft = multiscale_fft(target_t, scales, overlap)
    
    loss = 0.0
    for p_s, t_s in zip(pred_stft, target_stft):
        loss = loss + (p_s - t_s).abs().mean() + (safe_log(p_s) - safe_log(t_s)).abs().mean()
    
    return loss.item()


def compute_rms_envelope(audio, frame_size=480, hop=480):
    """Compute log-RMS envelope."""
    n_frames = (len(audio) - frame_size) // hop + 1
    rms = np.zeros(n_frames)
    for i in range(n_frames):
        frame = audio[i*hop:i*hop+frame_size]
        rms[i] = np.sqrt(np.mean(frame**2))
    
    # Log RMS (add small epsilon to avoid log(0))
    log_rms = np.log(rms + 1e-8)
    return log_rms


def compute_spectral_centroid_envelope(audio, frame_size=2048, hop=480, sr=48000):
    """Compute spectral centroid envelope."""
    n_frames = (len(audio) - frame_size) // hop + 1
    centroids = np.zeros(n_frames)
    
    for i in range(n_frames):
        frame = audio[i*hop:i*hop+frame_size]
        frame = frame * np.hanning(frame_size)  # Use fixed frame_size for window
        spectrum = np.abs(np.fft.rfft(frame))
        freqs = np.fft.rfftfreq(frame_size, 1/sr)
        centroids[i] = np.sum(freqs * spectrum) / (np.sum(spectrum) + 1e-8)
    
    return centroids


def compute_hf_ratio(audio, sr=48000, cutoff=6000.0):
    """Compute log-energy above cutoff frequency over total log-energy."""
    frame_size = 2048
    hop = 480
    n_frames = (len(audio) - frame_size) // hop + 1
    hf_ratios = []
    for i in range(n_frames):
        frame = audio[i*hop:i*hop+frame_size]
        frame = frame * np.hanning(frame_size)
        spectrum = np.abs(np.fft.rfft(frame))
        freqs = np.fft.rfftfreq(frame_size, 1/sr)
        # Total energy
        total_energy = (spectrum**2).sum() + 1e-12
        # High-frequency energy (above cutoff)
        hf_mask = freqs > cutoff
        hf_energy = (spectrum[hf_mask]**2).sum() + 1e-12
        # Log-energy ratio
        hf_ratios.append(np.log(hf_energy / total_energy + 1e-8))
    return np.mean(hf_ratios)


def compute_mod_depth(audio, touch_time_raw, sr=48000):
    """Compute std of log-RMS envelope over frames where touch_time_raw > 2 s."""
    frame_size = 480
    hop = 480
    n_blocks = len(audio) // frame_size
    touch_time = touch_time_raw[:n_blocks] if len(touch_time_raw) > n_blocks else touch_time_raw
    mask = (touch_time > 2.0)
    if mask.sum() < 4:
        return 0.0
    rms = np.zeros(n_blocks)
    for i in range(n_blocks):
        frame = audio[i*hop:(i+1)*hop]
        rms[i] = np.sqrt(np.mean(frame**2) + 1e-12)
    log_rms = np.log(rms + 1e-8)
    return np.std(log_rms[mask])


def _estimate_f0_autocorr(x, sr=48000, fmin=50.0, fmax=500.0):
    """Autocorrelation f0 estimate on a short window; None if unvoiced/quiet."""
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean()
    if np.sqrt((x**2).mean()) < 1e-3:
        return None
    ac = signal.correlate(x, x, mode='full', method='fft')[len(x)-1:]
    if ac[0] <= 0:
        return None
    ac = ac / ac[0]
    lo, hi = int(sr / fmax), int(sr / fmin)
    lo = max(lo, 1); hi = min(hi, len(ac) - 1)
    if hi <= lo:
        return None
    lag = lo + int(np.argmax(ac[lo:hi]))
    if ac[lag] < 0.3:
        return None
    return sr / lag

def compute_touch_onset_f0_error(pred, target, touch_time, sr=48000, window_s=0.5):
    """Mean |f0 error| in cents over the first window_s after each touch onset."""
    min_len = min(len(pred), len(target))
    pred, target = pred[:min_len], target[:min_len]
    tt = touch_time[:len(pred) // 100 + 1] if len(touch_time) > len(pred) // 100 else touch_time
    tt = np.resize(touch_time, (min_len + 99) // 100)[: (min_len // 100) + 1]
    onsets = [i for i in range(1, len(tt)) if tt[i] > 0 and tt[i-1] == 0]
    if tt[0] > 0:
        onsets.insert(0, 0)
    W = int(window_s * sr)
    errs = []
    for o in onsets:
        a0 = o * 480  # touch frame at 100 Hz -> samples (block 480)
        a1 = min(a0 + W, min_len)
        if a1 - a0 < W // 2:
            continue
        f_p = _estimate_f0_autocorr(pred[a0:a1], sr)
        f_t = _estimate_f0_autocorr(target[a0:a1], sr)
        if f_p and f_t:
            errs.append(abs(1200 * np.log2(f_p / f_t)))
    return float(np.mean(errs)) if errs else None

def compute_sustained_touch_corr(pred, target, touch_time, sr=48000):
    """Pearson corr of log-RMS envelopes over samples where touch_time > 2 s."""
    from scipy.stats import pearsonr as _pr
    min_len = min(len(pred), len(target))
    pred, target = pred[:min_len], target[:min_len]
    n_blocks = min_len // 480
    mask = (touch_time[:n_blocks] > 2.0)
    if mask.sum() < 4:
        return None
    idx = np.repeat(mask, 480)[:min_len]
    def env(x):
        e = np.array([np.sqrt(np.mean(x[i*480:(i+1)*480]**2) + 1e-12) for i in range(n_blocks)])
        return np.log(e + 1e-4)
    ep, et = env(pred), env(target)
    m = mask
    if m.sum() < 4:
        return None
    return float(_pr(ep[m], et[m])[0])

def compute_attack_metrics(pred, target, touch_raw, sr=48000, hop=96, win=240):
    """
    Event-locked short-attack metrics matching opus_rca/common.py.
    - env(x): 10 * np.log10(mean_sq_over_win + 1e-12) at 2 ms hop (hop=96, win=240).
    - onsets: np.where((tt[1:] > 0) & (tt[:-1] == 0))[0] + 1.
    - For each onset o where f0 = round(o * 0.01 * sr / hop) satisfies f0 >= 55 and f0 + 160 <= len(et):
        pre = median(e[f0-50:f0-5])
        seg = e[f0:f0+150]
        pk = seg.max()
        tpk = seg.argmax() * 2.0  (ms)
        p300 = median(e[f0+140:f0+160])
        bump = pk - p300
    - Returns per-file medians: dpk_db, dtpk_ms, abs_dtpk_ms, p_bump_db, t_bump_db, dpre_db, dp300_db, n_onsets
    """
    def _env(x):
        x = np.asarray(x, dtype=np.float64)
        n_frames = (len(x) - win) // hop + 1
        if n_frames <= 0:
            return np.zeros(0, dtype=np.float64)
        x2 = x ** 2
        frames = np.lib.stride_tricks.sliding_window_view(x2, win)[::hop]
        mean_sq = frames.mean(axis=-1)
        return 10.0 * np.log10(mean_sq + 1e-12)

    min_len = min(len(pred), len(target))
    ep = _env(pred[:min_len])
    et = _env(target[:min_len])
    min_env_len = min(len(ep), len(et))
    ep = ep[:min_env_len]
    et = et[:min_env_len]

    tt = np.asarray(touch_raw)
    onsets = np.where((tt[1:] > 0) & (tt[:-1] == 0))[0] + 1

    dpk_list = []
    dtpk_list = []
    abs_dtpk_list = []
    p_bump_list = []
    t_bump_list = []
    dpre_list = []
    dp300_list = []
    onset_records = []

    for o in onsets:
        f0 = int(round(o * 0.01 * sr / hop))
        if f0 >= 55 and f0 + 160 <= min_env_len:
            pre_p = float(np.median(ep[f0 - 50 : f0 - 5]))
            seg_p = ep[f0 : f0 + 150]
            pk_p = float(seg_p.max())
            tpk_p = float(seg_p.argmax() * 2.0)
            p300_p = float(np.median(ep[f0 + 140 : f0 + 160]))
            bump_p = pk_p - p300_p

            pre_t = float(np.median(et[f0 - 50 : f0 - 5]))
            seg_t = et[f0 : f0 + 150]
            pk_t = float(seg_t.max())
            tpk_t = float(seg_t.argmax() * 2.0)
            p300_t = float(np.median(et[f0 + 140 : f0 + 160]))
            bump_t = pk_t - p300_t

            dpk = pk_p - pk_t
            dtpk = tpk_p - tpk_t
            abs_dtpk = abs(dtpk)
            dpre = pre_p - pre_t
            dp300 = p300_p - p300_t

            dpk_list.append(dpk)
            dtpk_list.append(dtpk)
            abs_dtpk_list.append(abs_dtpk)
            p_bump_list.append(bump_p)
            t_bump_list.append(bump_t)
            dpre_list.append(dpre)
            dp300_list.append(dp300)

            onset_records.append({
                "onset_frame": int(o),
                "f0": int(f0),
                "dpk_db": dpk,
                "dtpk_ms": dtpk,
                "abs_dtpk_ms": abs_dtpk,
                "p_bump_db": bump_p,
                "t_bump_db": bump_t,
                "dpre_db": dpre,
                "dp300_db": dp300,
                "pk_p": pk_p,
                "pk_t": pk_t,
                "tpk_p": tpk_p,
                "tpk_t": tpk_t,
            })

    n_onsets = len(dpk_list)
    if n_onsets > 0:
        return {
            "dpk_db": float(np.median(dpk_list)),
            "dtpk_ms": float(np.median(dtpk_list)),
            "abs_dtpk_ms": float(np.median(abs_dtpk_list)),
            "p_bump_db": float(np.median(p_bump_list)),
            "t_bump_db": float(np.median(t_bump_list)),
            "dpre_db": float(np.median(dpre_list)),
            "dp300_db": float(np.median(dp300_list)),
            "n_onsets": n_onsets,
            "onsets": onset_records,
        }
    else:
        return {
            "dpk_db": float("nan"),
            "dtpk_ms": float("nan"),
            "abs_dtpk_ms": float("nan"),
            "p_bump_db": float("nan"),
            "t_bump_db": float("nan"),
            "dpre_db": float("nan"),
            "dp300_db": float("nan"),
            "n_onsets": 0,
            "onsets": [],
        }


def compute_dynamics_metrics(audio, frame_size=480, hop=480):
    """
    Compute dynamics metrics (Status doc §4 Step 4):
    - crest_factor_db: 20 * log10(peak / rms)
    - env_dyn_range_db: 95th minus 10th percentile of frame RMS in dB
    """
    x = np.asarray(audio, dtype=np.float64)
    if len(x) == 0:
        return 0.0, 0.0
    peak = float(np.max(np.abs(x)))
    rms_all = float(np.sqrt(np.mean(x ** 2) + 1e-12))
    crest_factor_db = float(20.0 * np.log10((peak + 1e-12) / rms_all))

    n_frames = (len(x) - frame_size) // hop + 1
    if n_frames <= 0:
        return crest_factor_db, 0.0
    x2 = x ** 2
    frames = np.lib.stride_tricks.sliding_window_view(x2, frame_size)[::hop]
    frame_rms = np.sqrt(np.mean(frames, axis=-1) + 1e-12)
    frame_db = 20.0 * np.log10(frame_rms + 1e-8)
    p95 = float(np.percentile(frame_db, 95))
    p10 = float(np.percentile(frame_db, 10))
    env_dyn_range_db = float(p95 - p10)
    return crest_factor_db, env_dyn_range_db


def _apply_lfo_buffers(model, model_cfg):
    """Copy lfo_rate_base, lfo_depth_mul_base, lfo_depth_add_base from config into model buffers."""
    with torch.no_grad():
        for buf_name in ("lfo_rate_base", "lfo_depth_mul_base", "lfo_depth_add_base"):
            if buf_name in model_cfg and model_cfg[buf_name] is not None and hasattr(model, buf_name):
                buf = getattr(model, buf_name)
                vals = torch.as_tensor(model_cfg[buf_name], dtype=buf.dtype, device=buf.device).reshape(-1)
                if vals.numel() == buf.numel():
                    buf.copy_(vals)
                else:
                    buf.zero_()
                    n = min(vals.numel(), buf.numel())
                    buf[:n].copy_(vals[:n])
                if buf_name == "lfo_depth_mul_base" and model_cfg.get("freeze_zero_lfo_mul", False) and hasattr(model, "lfo_depth_mul_emb"):
                    for idx in range(min(vals.numel(), model.lfo_depth_mul_emb.weight.shape[0])):
                        if float(vals[idx].item()) == 0.0:
                            model.lfo_depth_mul_emb.weight.data[idx].zero_()


def compute_metrics_with_same_len(pred, target, scales, overlap, device='cpu'):
    """Compute metrics ensuring pred and target have same length."""
    # Pad or truncate to same length
    min_len = min(len(pred), len(target))
    pred = pred[:min_len]
    target = target[:min_len]
    
    # (a) Multiscale STFT loss
    multiscale_loss = compute_multiscale_loss(pred, target, scales, overlap, device)
    
    # (b) Pearson correlation of log-RMS envelope
    pred_rms = compute_rms_envelope(pred)
    target_rms = compute_rms_envelope(target)
    
    # (c) Pearson correlation of spectral centroid envelope
    pred_centroid = compute_spectral_centroid_envelope(pred)
    target_centroid = compute_spectral_centroid_envelope(target)
    
    return multiscale_loss, pred_rms, target_rms, pred_centroid, target_centroid


# =============================================================================
# V9: MODIFIED MAIN FUNCTION WITH ALL V9 CHANGES
# =============================================================================

# Keys that pre-V9 checkpoints (e.g. lagfix_s0/s1, trained at c708fa6/ae95734) do not contain.
# They are buffers added later with fixed defaults; a missing one is filled from the model
# constructor and reported as a migration. Anything else missing or unexpected is an error.
LEGACY_MISSING_BUFFERS = (
    "swarm_mode", "swarm_rate_base", "swarm_rate_coef",
    "swarm_depth_base", "swarm_depth_coef", "swarm_depth_floor", "touch_branch_gain",
)
CHECKED_BUFFERS = ("lfo_rate_base", "lfo_depth_mul_base", "lfo_depth_add_base",
                   "swarm_rate_base", "swarm_rate_coef", "swarm_depth_base",
                   "swarm_depth_coef", "swarm_depth_floor", "swarm_mode",
                   "swarm_depth_buildup", "swarm_depth_power", "swarm_depth_min",
                   "touch_branch_gain")


def _normalize_swarm_mode(val):
    if isinstance(val, str):
        low = val.lower()
        if low in ("legacy", "false", "off", "0"):
            return False
        if low in ("source", "true", "on", "1"):
            return True
        raise ValueError(f"unknown swarm_mode label {val!r}")
    return bool(val)


def validate_checkpoint_keys(model, state):
    """Check a raw state_dict against the model BEFORE loading.

    The model's _load_from_state_dict silently fills missing keys with defaults, so this must run
    first. Allowed migrations (documented, reported): LEGACY_MISSING_BUFFERS absent; f0_head.weight
    [1, D-1] -> [1, D] (V8b checkpoints lack the trailing note column); fast_head.weight [*, 3] when
    the model uses fast_head_sound_cond. Everything else raises ValueError.
    Returns the list of applied migrations.
    """
    expected = model.state_dict()
    migrations, errors = [], []
    for k, ref in expected.items():
        if k not in state:
            if k in LEGACY_MISSING_BUFFERS:
                migrations.append(f"missing {k}: model default {ref.detach().cpu().tolist()}")
            elif k == "swarm_depth_buildup":
                # Pre-buildup checkpoints lack this key; the engine migrates it to 0.0 (ramp
                # disabled), NOT the constructor value. Deliberately excluded from the
                # partial-V9-set rejection below: a V9 checkpoint missing only this key is a
                # valid pre-buildup checkpoint, not a damaged one.
                migrations.append("missing swarm_depth_buildup: migrated to 0.0 (legacy ramp disabled)")
            elif k == "swarm_depth_power":
                # Pre-quad checkpoints lack this key; the engine migrates it to 1.0 (Arm F
                # linear path), NOT the constructor value. Same partial-set exemption as
                # swarm_depth_buildup above.
                migrations.append("missing swarm_depth_power: migrated to 1.0 (Arm F linear path)")
            elif k == "swarm_depth_min":
                migrations.append("missing swarm_depth_min: migrated to 0.0 (Arm F linear path)")
            else:
                errors.append(f"missing key {k}")
            continue
        got = tuple(state[k].shape)
        want = tuple(ref.shape)
        if got == want:
            continue
        if k == "f0_head.weight" and len(got) == 2 and got[0] == want[0] and got[1] == want[1] - 1:
            migrations.append(f"{k} {got}->{want}: zero-padded trailing note column")
        elif k == "fast_head.weight" and len(got) == 2 and got[1] == 3 and getattr(model, "fast_head_sound_cond", False):
            migrations.append(f"{k} {got}->{want}: zero-padded sound-conditioning columns")
        else:
            errors.append(f"shape mismatch {k}: checkpoint {got} vs model {want}")
    for k in state:
        if k not in expected:
            errors.append(f"unexpected key {k}")
    present = [k for k in LEGACY_MISSING_BUFFERS if k in expected and k in state]
    absent = [k for k in LEGACY_MISSING_BUFFERS if k in expected and k not in state]
    if present and absent:
        # pre-V9 checkpoints lack all of these; a partial set means a damaged V9 checkpoint
        errors.append(f"partial V9 buffer set: present {present}, missing {absent}")
    if errors:
        raise ValueError("checkpoint does not match model:\n  " + "\n  ".join(errors))
    return migrations


def load_checkpoint_strictly(model, ckpt_path, model_cfg):
    """Load a checkpoint without letting YAML override stored tensors.

    - Accepts a raw state_dict or {"model": state_dict}.
    - validate_checkpoint_keys() rejects unknown/missing keys except documented migrations.
    - After loading, every tensor present in the checkpoint must be identical in the model.
    - Config values are only compared and reported, never applied. 5-slot historical LFO
      buffers are compared slot-by-slot over the configured n_sounds; extra slots are reported.
    Returns (state, buffer_report, config_disagreements, migrations).
    """
    ckpt_obj = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if isinstance(ckpt_obj, dict) and "model" in ckpt_obj and isinstance(ckpt_obj["model"], dict):
        print("  [FORMAT] checkpoint wrapped as {'model': state_dict}")
        ckpt_obj = ckpt_obj["model"]

    migrations = validate_checkpoint_keys(model, ckpt_obj)
    for m in migrations:
        print(f"  [MIGRATION] {m}")

    model.load_state_dict(ckpt_obj, strict=False)  # keys already validated above
    loaded = model.state_dict()
    for k, v in ckpt_obj.items():
        if tuple(v.shape) == tuple(loaded[k].shape):
            if not torch.equal(v.to(loaded[k].device, loaded[k].dtype), loaded[k]):
                raise ValueError(f"tensor {k} changed during load")

    buffer_report, config_disagreements = {}, []
    n_cfg = model_cfg.get("n_sounds")
    for name in CHECKED_BUFFERS:
        if name not in loaded:
            continue
        val = loaded[name].detach().cpu()
        buffer_report[name] = {
            "shape": list(val.shape),
            "values": val.reshape(-1).tolist(),
            "source": "checkpoint" if name in ckpt_obj else "model default (migration)",
        }
        cfg = model_cfg.get(name)
        if cfg is None:
            continue
        ck = np.asarray(val.reshape(-1).tolist(), dtype=np.float64)
        if name == "swarm_mode":
            cf = np.asarray([float(_normalize_swarm_mode(cfg))])
        else:
            cf = np.asarray(cfg, dtype=np.float64).reshape(-1)
        n = len(cf)
        extra = ck[n:].tolist() if len(ck) > n else []
        if len(ck) < n or not np.allclose(ck[:n], cf, atol=1e-6):
            config_disagreements.append({"buffer": name, "checkpoint": ck.tolist(),
                                         "config": cfg if not isinstance(cfg, np.ndarray) else cfg.tolist(),
                                         "compared_slots": n})
        if extra:
            buffer_report[name]["extra_slots_beyond_config"] = extra
            if n_cfg is not None and n == n_cfg and any(abs(x) > 0 for x in extra):
                print(f"  [NOTE] {name}: slots beyond n_sounds={n_cfg} are non-zero: {extra}")
    return ckpt_obj, buffer_report, config_disagreements, migrations


def compute_active_frame_metrics(pred, target, frame_size=480, target_P95_threshold=-60, min_active_frames=20):
    """
    Compute active-frame dynamics metrics on UNNORMALIZED length-matched float audio.
    
    - 480-sample non-overlapping frames
    - frame_db = 10 * log10(max(mean(x^2), 1e-12))
    - target-active mask: target_frame_db >= max(target_P95_threshold, target_P95 - 40)
    - require >= min_active_frames else return null + reason
    - Report: active_range_db=P95-P10 on active frames, crest_factor_db, peak_to_median_active_db
    - Per-file absolute errors: range_err, crest_err, peak_to_median_err
    - Event-level absolute |dpk|, |dtpk| (from attack metrics)
    
    Returns: dict with active_metrics, null_reason (if any), per_file_errors
    """
    # Pad/truncate to same length
    min_len = min(len(pred), len(target))
    pred = pred[:min_len]
    target = target[:min_len]
    
    if len(pred) == 0:
        return {
            "null_reason": "empty audio",
            "per_file_errors": None,
        }
    
    # Frame-level RMS in dB
    n_frames = len(target) // frame_size
    if n_frames < min_active_frames:
        return {
            "null_reason": f"insufficient frames ({n_frames} < {min_active_frames})",
            "per_file_errors": None,
        }
    
    # Compute frame energies (mean of squared samples per frame)
    pred_frames = pred[:n_frames * frame_size].reshape(n_frames, frame_size)
    target_frames = target[:n_frames * frame_size].reshape(n_frames, frame_size)
    
    pred_energy = np.mean(pred_frames**2, axis=1)  # per frame
    target_energy = np.mean(target_frames**2, axis=1)
    
    # Convert to dB: 10 * log10(energy + epsilon)
    pred_frame_db = 10.0 * np.log10(np.maximum(pred_energy, 1e-12))
    target_frame_db = 10.0 * np.log10(np.maximum(target_energy, 1e-12))
    
    # Active frame mask: target_frame_db >= max(target_P95_threshold, target_P95 - 40)
    target_P95 = float(np.percentile(target_frame_db, 95))
    active_threshold = max(target_P95_threshold, target_P95 - 40)
    active_mask = target_frame_db >= active_threshold
    n_active = active_mask.sum()
    
    if n_active < min_active_frames:
        return {
            "null_reason": f"insufficient active frames ({n_active} < {min_active_frames}), threshold={active_threshold:.1f}dB, P95={target_P95:.1f}dB",
            "per_file_errors": None,
        }
    
    # Compute metrics on ACTIVE frames only
    active_pred_db = pred_frame_db[active_mask]
    active_target_db = target_frame_db[active_mask]
    
    # Active range: P95 - P10 on active frames
    active_P95_pred = float(np.percentile(active_pred_db, 95))
    active_P10_pred = float(np.percentile(active_pred_db, 10))
    active_range_pred_db = active_P95_pred - active_P10_pred
    
    active_P95_tgt = float(np.percentile(active_target_db, 95))
    active_P10_tgt = float(np.percentile(active_target_db, 10))
    active_range_tgt_db = active_P95_tgt - active_P10_tgt
    
    # Crest factor on active frames: 20 * log10(peak / rms)
    # Flatten the active_mask to match samples
    sample_mask = active_mask.repeat(frame_size)
    active_pred_peak = float(np.max(np.abs(pred[:n_frames * frame_size][sample_mask])))
    active_pred_rms = float(np.sqrt(np.mean(pred[:n_frames * frame_size][sample_mask]**2)))
    crest_pred_db = 20.0 * np.log10((active_pred_peak + 1e-12) / (active_pred_rms + 1e-12))
    
    active_tgt_peak = float(np.max(np.abs(target[:n_frames * frame_size][sample_mask])))
    active_tgt_rms = float(np.sqrt(np.mean(target[:n_frames * frame_size][sample_mask]**2)))
    crest_tgt_db = 20.0 * np.log10((active_tgt_peak + 1e-12) / (active_tgt_rms + 1e-12))
    
    # Peak to median on active frames
    active_pred_median = float(np.median(np.abs(pred[:n_frames * frame_size][sample_mask])))
    active_tgt_median = float(np.median(np.abs(target[:n_frames * frame_size][sample_mask])))
    peak_to_median_pred_db = 20.0 * np.log10((active_pred_peak + 1e-12) / (active_pred_median + 1e-12))
    peak_to_median_tgt_db = 20.0 * np.log10((active_tgt_peak + 1e-12) / (active_tgt_median + 1e-12))
    
    # Absolute errors for range and crest
    range_err = abs(active_range_pred_db - active_range_tgt_db)
    crest_err = abs(crest_pred_db - crest_tgt_db)
    peak_to_median_err = abs(peak_to_median_pred_db - peak_to_median_tgt_db)
    
    return {
        "active_range_pred_db": active_range_pred_db,
        "active_range_tgt_db": active_range_tgt_db,
        "active_range_db": active_range_pred_db,  # pred value (like env_dyn_range_pred_db)
        "crest_factor_pred_db": crest_pred_db,
        "crest_factor_tgt_db": crest_tgt_db,
        "peak_to_median_active_pred_db": peak_to_median_pred_db,
        "peak_to_median_active_tgt_db": peak_to_median_tgt_db,
        "target_active_mask_threshold": active_threshold,
        "target_active_mask_P95": target_P95,
        "target_active_count": int(n_active),
        "per_file_errors": {
            "active_range_err": range_err,
            "crest_err": crest_err,
            "peak_to_median_err": peak_to_median_err,
        },
    }


# =============================================================================
# V9: MODIFIED MAIN FUNCTION WITH ALL V9 CHANGES
# =============================================================================

def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, help="Run directory")
    p.add_argument("--ckpt", default="state_final.pth", help="Checkpoint file")
    p.add_argument("--out", required=True, help="Output renders directory")
    p.add_argument("--sounds", nargs="+", default=None, help="Sound names to render (default: all)")
    p.add_argument("--curves", nargs="+", default=None, help="Curve IDs to render (default: all curves of the split in index.json)")
    p.add_argument("--split", default="val", choices=["train", "val", "test"], help="Dataset split (train, val or test)")
    p.add_argument("--use_npz_note_hz", action="store_true", help="Use note_hz from npz")
    p.add_argument("--eval-seed", type=int, default=1234, help="Eval seed for deterministic renders (default: 1234)")
    p.add_argument("--eval-seeds", type=int, nargs="+", default=None,
                   help="Render every file once per seed into <out>/seed_<n>/ and write <out>/seed_summary.json")
    p.add_argument("--note-source", choices=["config", "json", "npz"], default="config",
                   help="Note labels: json/npz force the source; config follows run config.yaml "
                        "(the trainer before V9 always used JSON, whatever the config said)")
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto",
                   help="Render device. Deterministic CUDA kernels are enabled; use cpu if bit-exact "
                        "repeatability is required and CUDA results still vary")
    p.add_argument("--allow-fallback", action="store_true",
                   help="Allow chunked rendering on OOM (results are then NOT official)")
    return p.parse_args(argv)


def render_seed(eval_seed, sound, curve):
    """Per-file render seed: depends only on (eval_seed, sound, curve), stable across processes."""
    digest = hashlib.sha256(f"{eval_seed}|{sound}|{curve}".encode()).digest()
    return int.from_bytes(digest[:4], byteorder="little") & 0xFFFFFFFF


def main(argv=None):
    args = parse_args(argv)
    if not args.eval_seeds:
        return run_eval(args)
    import copy
    base_out = args.out
    per_seed = {}
    for s in args.eval_seeds:
        a = copy.copy(args)
        a.eval_seed = s
        a.out = os.path.join(base_out, f"seed_{s}")
        run_eval(a)
        with open(os.path.join(a.out, "attack_summary.json")) as f:
            per_seed[s] = json.load(f)
    summary = {"seeds": args.eval_seeds, "per_seed": per_seed, "mean": {}, "spread": {}}
    def _walk(prefix, vals):
        if all(isinstance(v, dict) for v in vals):
            for k in vals[0]:
                if all(k in v for v in vals):
                    _walk(prefix + (k,), [v[k] for v in vals])
        elif all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals):
            arr = np.asarray(vals, dtype=np.float64)
            key = "/".join(prefix)
            summary["mean"][key] = float(np.nanmean(arr)) if np.isfinite(arr).any() else None
            summary["spread"][key] = float(np.nanmax(arr) - np.nanmin(arr)) if np.isfinite(arr).any() else None
    _walk((), [per_seed[s] for s in args.eval_seeds])
    os.makedirs(base_out, exist_ok=True)
    with open(os.path.join(base_out, "seed_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Seed summary: {os.path.join(base_out, 'seed_summary.json')}")


def _enable_determinism():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def run_eval(args):
    _enable_determinism()
    
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"Rendering on {device}")
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
    
    # Load config
    config_path = os.path.join(args.run, "config.yaml")
    with open(config_path) as f:
        run_config = yaml.safe_load(f)
    
    # Build f0_base list (v5: use override from config)
    override = run_config["model"].get("f0_base_hz_override")
    if override:
        f0_base = list(override)
    else:
        f0_base = [110.0, 210.0, 100.0, 200.0, 110.0]
    
    # Create model - remove config-only params (registered as buffers or set separately)
    import inspect
    sig = inspect.signature(SensorDDSP.__init__).parameters
    model_config = run_config["model"].copy()
    model_config.pop("lfo_rate_base", None)
    model_config.pop("lfo_depth_mul_base", None)
    model_config.pop("lfo_depth_add_base", None)
    model_config.pop("f0_base_hz_override", None)
    model_config["f0_base_hz"] = f0_base

    # Wire swarm_mode and touch_branch_gain
    # Normalize swarm_mode: legacy/false/off/0 -> False, source/true/on/1 -> True
    if "swarm_mode" in run_config["model"]:
        _sm_val = run_config["model"]["swarm_mode"]
        # Normalize string values
        if isinstance(_sm_val, str):
            _sm_lower = _sm_val.lower()
            if _sm_lower in ("legacy", "false", "off", "0"):
                model_config["swarm_mode"] = False
            elif _sm_lower in ("source", "true", "on", "1"):
                model_config["swarm_mode"] = True
            else:
                # Unknown string - keep as-is (will be caught by signature filter)
                model_config["swarm_mode"] = _sm_val
        else:
            model_config["swarm_mode"] = bool(_sm_val)
    
    # touch_branch_gain: pass through raw value if present
    if "touch_branch_gain" in run_config["model"]:
        model_config["touch_branch_gain"] = run_config["model"]["touch_branch_gain"]
    
    # Safely extract optional model kwargs from run_config["model"] / run_config.get("loss_weights", {})
    loss_weights = run_config.get("loss_weights", {}) or {}
    for kw in ["w_lin", "w_rms", "onset_rms_factor", "w_attack", "w_mod_spec", "w_touch_layer",
               "touch_amp_head", "touch_branch", "fast_head_sound_cond", "freeze_zero_lfo_mul",
               "touch_layer_lag_samples"]:
        val = None
        if kw in run_config["model"]:
            val = run_config["model"][kw]
        elif kw in loss_weights:
            val = loss_weights[kw]
        if val is not None and kw in sig:
            model_config[kw] = val

    # Filter model_config against signature so unknown keys do not cause TypeError
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.values())
    if not has_var_kw:
        for k in list(model_config.keys()):
            # Tolerate swarm_* buffer keys by not passing them as ctor args
            # unless signature accepts them (they'll be buffers anyway)
            if k.startswith("swarm_") and k not in sig:
                model_config.pop(k, None)
            elif k not in sig:
                model_config.pop(k, None)

    model = SensorDDSP(**model_config).to(device)
    model.eval()
    
    # =============================================================================
    # V9: STRICT CHECKPOINT LOADING
    # =============================================================================
    ckpt_path = os.path.join(args.run, args.ckpt)
    print(f"\n=== STRICT CHECKPOINT LOADING ===")
    print(f"Loading: {ckpt_path}")
    
    # Load checkpoint and report
    ckpt_obj, buffer_report, config_disagreements, migrations = load_checkpoint_strictly(model, ckpt_path, run_config["model"])
    
    # Report loaded buffers
    print("\nBuffers after load:")
    for buf_name, rep_ in buffer_report.items():
        print(f"  {buf_name}: {rep_['values']} ({rep_['source']})")
    
    # Report config disagreements
    if config_disagreements:
        print("\n[CONFIG DISAGREEMENTS] YAML buffers differ from checkpoint:")
        for d in config_disagreements:
            print(f"  {d['buffer']}: checkpoint={d['checkpoint']}, config={d['config']}")
    else:
        print("\n[OK] All buffers in checkpoint match config (no override needed)")
    
    # Report attack_lag from checkpoint vs config
    # FIX: Never call set_attack_lag() after load_checkpoint_strictly
    # Checkpoint value is authoritative; report disagreement if any
    _ckpt_lag = None
    if hasattr(model, "attack_lag_s"):
        _ckpt_lag = model.attack_lag_s.detach().cpu().tolist()
        print(f"\nattack_lag_s buffer (from checkpoint): {_ckpt_lag}")
    
    if "attack_lag_s" in run_config["model"]:
        _cfg_lag = run_config["model"]["attack_lag_s"]
        if _ckpt_lag is not None:
            if not np.allclose(_ckpt_lag, _cfg_lag, atol=1e-6):
                print(f"  [CONFIG DISAGREEMENT] attack_lag_s: checkpoint={_ckpt_lag} config={_cfg_lag}")
            else:
                print(f"  [OK] attack_lag_s matches config: {_ckpt_lag}")
        else:
            print(f"  [CONFIG ONLY] attack_lag_s in config but not in checkpoint: {_cfg_lag}")
            print(f"  [WARNING] Using model default attack_lag_s (not YAML)")
    
    print("=== END CHECKPOINT LOADING ===\n")
    
    # Create output directory
    os.makedirs(args.out, exist_ok=True)
    
    # Build synthetic reverb IR
    print("\nBuilding synthetic reverb IR...")
    ir = build_synthetic_reverb(sampling_rate=48000, duration_s=1.8, pre_delay_ms=20, seed=42)
    print(f"  IR length: {len(ir)} samples ({len(ir)/48000:.2f}s)")
    
    scales = run_config["train"]["scales"]
    overlap = run_config["train"]["overlap"]
    chunk_s = run_config["data"]["chunk_s"]
    
    # Dataset for loading full files
    root = run_config["data"]["root"]
    if args.note_source == "json":
        use_npz_note_hz = False
    elif args.note_source == "npz":
        use_npz_note_hz = True
    else:
        use_npz_note_hz = bool(args.use_npz_note_hz or run_config["data"].get("use_npz_note_hz", False))
    print(f"Note source: {'npz note_hz' if use_npz_note_hz else 'notes JSON'} (--note-source {args.note_source})")
    full_dataset = AlignedChunkDataset(
        root, split=args.split, chunk_s=chunk_s,
        epoch_len=None, seed=0, train=False,  # train=False for deterministic
        notes_json=run_config["data"].get("notes_json", None),
        align_audio=run_config["data"].get("align_audio", False),
        use_npz_note_hz=use_npz_note_hz,
    )

    # Determine sounds to render from dataset index.json (sorted by ID) unless overridden on CLI
    if args.sounds:
        sounds = args.sounds
    else:
        sound_ids_dict = full_dataset.index.get("sound_ids", {})
        if sound_ids_dict:
            sounds = sorted(sound_ids_dict.keys(), key=lambda x: sound_ids_dict[x])
        else:
            sounds = ["01_canopy", "02_forestPad", "03_harmonicSwarm", "05_moss_and_mist"]

    # Process each sound/curve combination
    all_metrics = []
    metrics_by_sound = {s: [] for s in sounds}
    # Curves: CLI override, else every curve of the requested split in the dataset index
    if args.curves is not None:
        curves = args.curves
    else:
        curves = sorted({f["curve"] for f in full_dataset.files})
    available = {(f["sound"], f["curve"]) for f in full_dataset.files}
    pairs = [(s, c) for s in sounds for c in curves if (s, c) in available]
    skipped_pairs = [f"{s}_{c}" for s in sounds for c in curves if (s, c) not in available] \
        if (args.sounds or args.curves) and args.curves is not None else []
    print(f"Curves to render ({args.split}): {curves}")
    print(f"\nRendering {len(pairs)} (sound, curve) pairs present in split {args.split}")
    if skipped_pairs:
        print(f"  [NOTE] requested but not in split: {skipped_pairs}")

    # Determine render mode for each file (for official scoring)
    # One consistent full-file render mode per file (no fallback = official)
    render_modes = {}  # (sound, curve) -> "full" | "chunked" | "oom_fallback"

    for sound, curve in pairs:
        if True:  # keep original indentation of the per-file body
            print(f"\n  {sound}_{curve}...")
            item = full_dataset.full(sound, curve)  # pair is known to exist
            
            audio = item["audio"]
            sensor = item["sensor"]
            touch = item["touch"]
            sound_id = item["sound_id"]
            
            # Convert to tensor
            audio_t = torch.from_numpy(audio).unsqueeze(0).to(device)
            sensor_t = torch.from_numpy(sensor).unsqueeze(0).unsqueeze(-1).to(device)
            touch_t = torch.from_numpy(touch).unsqueeze(0).to(device)
            if touch_t.dim() == 2:
                touch_t = touch_t.unsqueeze(-1)
            note_np = np.asarray(item.get("note", np.zeros_like(sensor)), dtype=np.float32)
            note_t = torch.from_numpy(note_np).unsqueeze(0).to(device)
            if note_t.dim() == 2:
                note_t = note_t.unsqueeze(-1)
            sound_id_t = torch.tensor([sound_id], dtype=torch.long, device=device)
            
            # =============================================================================
            # V9: DETERMINISTIC RENDER WITH PER-FILE SEED
            # =============================================================================
            # Derive stable per-file render seed from (eval_seed, sound, curve)
            # Use SHA256 for deterministic hash across processes/runs
            file_seed = render_seed(args.eval_seed, sound, curve)
            torch.manual_seed(file_seed)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(file_seed)
            
            # Run model in eval mode
            try:
                with torch.no_grad():
                    pred = model(sensor_t, touch_t, sound_id_t, note=note_t).squeeze(0).squeeze(-1).cpu().numpy()
                render_mode = "full"
            except RuntimeError as e:
                if "out of memory" in str(e) and not args.allow_fallback:
                    raise RuntimeError(f"OOM rendering {sound}_{curve}; full-file render required for "
                                       f"official scoring (use --allow-fallback for a non-official run)") from e
                if "out of memory" in str(e):
                    print("    GPU OOM, falling back to chunked rendering...")
                    render_mode = "chunked"
                    # Chunked rendering with 30s windows and 2s crossfade
                    chunk_size = int(30 * 48000)
                    overlap_size = int(2 * 48000)
                    hop = chunk_size - overlap_size
                    
                    n_chunks = (len(audio) - overlap_size) // hop + 1
                    pred = np.zeros_like(audio)
                    
                    for i in range(n_chunks):
                        start = i * hop
                        end = min(start + chunk_size, len(audio))
                        if end - start < 1000:  # Minimum chunk size
                            break
                        
                        # Extract chunk
                        sensor_chunk = torch.from_numpy(sensor[start//480:end//480]).unsqueeze(0).unsqueeze(-1).to(device)
                        touch_chunk = torch.from_numpy(touch[start//480:end//480]).unsqueeze(0).to(device)
                        if touch_chunk.dim() == 2:
                            touch_chunk = touch_chunk.unsqueeze(-1)
                        note_chunk = torch.from_numpy(note_np[start//480:end//480]).unsqueeze(0).to(device)
                        if note_chunk.dim() == 2:
                            note_chunk = note_chunk.unsqueeze(-1)
                        audio_target_chunk = audio[start:end]
                        
                        with torch.no_grad():
                            pred_chunk = model(sensor_chunk, touch_chunk, sound_id_t, note=note_chunk).squeeze(0).squeeze(-1).cpu().numpy()
                        
                        # Crossfade
                        fade_samples = overlap_size // 480
                        fade_in = np.linspace(0, 1, fade_samples)
                        fade_out = np.linspace(1, 0, fade_samples)
                        
                        pred_chunk = pred_chunk[:len(audio_target_chunk)]
                        
                        if i == 0:
                            # First chunk: no fade out
                            pred[start:end] = pred_chunk
                        elif i == n_chunks - 1:
                            # Last chunk: no fade in
                            pred[start:end] = pred_chunk
                        else:
                            # Middle chunks: crossfade
                            fade_start = i * hop
                            fade_end = fade_start + overlap_size
                            pred[fade_start:fade_end] = (
                                pred[fade_start:fade_end] * fade_out[:overlap_size] + 
                                pred_chunk[:overlap_size] * fade_in[:overlap_size]
                            )
                            # Outside fade region
                            pred[fade_end:end] = pred_chunk[overlap_size:]
                else:
                    raise
            
            render_modes[(sound, curve)] = render_mode
            if render_mode != "full":
                print(f"    [WARN] Non-full render mode: {render_mode} (not official for scoring)")
            
            # Write dry files with COMMON gain for loudness comparability
            pred_dry_path = os.path.join(args.out, f"{sound}_{curve}_pred.wav")
            target_dry_path = os.path.join(args.out, f"{sound}_{curve}_target.wav")
            
            # Compute peak for both
            pred_peak = np.abs(pred).max()
            target_peak = np.abs(audio).max()
            # Common gain = 1 / max(peak_pred, peak_target)
            common_gain = 1.0 / max(pred_peak, target_peak)
            
            # Apply common gain to both
            pred_norm = pred * common_gain
            target_norm = audio * common_gain
            
            sf.write(pred_dry_path, pred_norm, 48000, subtype='PCM_16')
            sf.write(target_dry_path, target_norm, 48000, subtype='PCM_16')
            print(f"    Dry files: {os.path.basename(pred_dry_path)}, {os.path.basename(target_dry_path)}")
            print(f"    Common gain: {common_gain:.6f} (pred_peak={pred_peak:.4f}, target_peak={target_peak:.4f})")
            
            # Apply synthetic reverb (25% wet, 75% dry)
            pred_reverb = 0.75 * pred_norm + 0.25 * signal.convolve(pred_norm, ir, mode='same')
            target_reverb = 0.75 * target_norm + 0.25 * signal.convolve(target_norm, ir, mode='same')
            
            # Re-peak normalize (they might have changed peak after reverb)
            pred_reverb = pred_reverb / (np.abs(pred_reverb).max() + 1e-8)
            target_reverb = target_reverb / (np.abs(target_reverb).max() + 1e-8)
            
            pred_reverb_path = os.path.join(args.out, f"{sound}_{curve}_pred_reverb.wav")
            target_reverb_path = os.path.join(args.out, f"{sound}_{curve}_target_reverb.wav")
            
            sf.write(pred_reverb_path, pred_reverb, 48000, subtype='PCM_16')
            sf.write(target_reverb_path, target_reverb, 48000, subtype='PCM_16')
            print(f"    Reverb files: {os.path.basename(pred_reverb_path)}, {os.path.basename(target_reverb_path)}")
            
            # Compute metrics on dry pred vs target (on unnormalised audio)
            # Ensure same length first
            metrics = compute_metrics_with_same_len(pred, audio, scales, overlap, device)
            multiscale_loss, pred_rms, target_rms, pred_centroid, target_centroid = metrics
            
            # Compute correlations
            rms_corr, _ = pearsonr(pred_rms, target_rms)
            centroid_corr, _ = pearsonr(pred_centroid, target_centroid)
            
            # (d) RMS ratio (on unnormalised audio)
            pred_rms_val = np.sqrt(np.mean(pred**2))
            target_rms_val = np.sqrt(np.mean(audio**2))
            rms_ratio = pred_rms_val / (target_rms_val + 1e-8)
            
            # Silence loss
            silence_loss = compute_multiscale_loss(np.zeros_like(audio), audio, scales, overlap, device)

            touch_time_raw = item["touch_raw"] if "touch_raw" in item else np.expm1(touch[..., 0])  # raw seconds
            onset_f0_err = compute_touch_onset_f0_error(pred, audio, touch_time_raw)
            sustained_corr = compute_sustained_touch_corr(pred, audio, touch_time_raw)
            # New metrics: HF ratio (log-energy above 6kHz over total) and mod depth (std of log-RMS where touch>2s)
            hf_ratio_pred = compute_hf_ratio(pred)
            hf_ratio_tgt = compute_hf_ratio(audio)
            mod_depth_pred = compute_mod_depth(pred, touch_time_raw)
            mod_depth_tgt = compute_mod_depth(audio, touch_time_raw)

            # Dynamics metrics (Status doc §4 Step 4) - on UNNORMALIZED
            crest_factor_pred_db, env_dyn_range_pred_db = compute_dynamics_metrics(pred)
            crest_factor_tgt_db, env_dyn_range_tgt_db = compute_dynamics_metrics(audio)

            # Attack metrics (event-locked short-attack metrics)
            attack_res = compute_attack_metrics(pred, audio, touch_time_raw)
            
            # =============================================================================
            # V9: ACTIVE-FRAME DYNAMICS METRICS (NEW)
            # =============================================================================
            active_frame_metrics = compute_active_frame_metrics(pred, audio)
            
            # Build metrics dict (keep legacy names separate, add new active-frame metrics)
            metrics_out = {
                "sound": sound,
                "curve": curve,
                "multiscale_loss": multiscale_loss,
                "silence_loss": silence_loss,
                "rms_envelope_corr": rms_corr if not np.isnan(rms_corr) else 0,
                "centroid_corr": centroid_corr if not np.isnan(centroid_corr) else 0,
                "rms_ratio": rms_ratio,
                "touch_onset_f0_err_cents": onset_f0_err if onset_f0_err is not None else -1.0,
                "sustained_touch_corr": sustained_corr if sustained_corr is not None else -1.0,
                "hf_ratio_pred": hf_ratio_pred,
                "hf_ratio_tgt": hf_ratio_tgt,
                "mod_depth_pred": mod_depth_pred,
                "mod_depth_tgt": mod_depth_tgt,
                "crest_factor_pred_db": crest_factor_pred_db,
                "crest_factor_tgt_db": crest_factor_tgt_db,
                "env_dyn_range_pred_db": env_dyn_range_pred_db,
                "env_dyn_range_tgt_db": env_dyn_range_tgt_db,
                "dpk_db": attack_res["dpk_db"],
                "dtpk_ms": attack_res["dtpk_ms"],
                "abs_dtpk_ms": attack_res["abs_dtpk_ms"],
                "p_bump_db": attack_res["p_bump_db"],
                "t_bump_db": attack_res["t_bump_db"],
                "dpre_db": attack_res["dpre_db"],
                "dp300_db": attack_res["dp300_db"],
                "n_onsets": attack_res["n_onsets"],
                # NEW: active-frame dynamics (legacy names kept separate)
                "active_range_pred_db": active_frame_metrics.get("active_range_pred_db"),
                "active_range_tgt_db": active_frame_metrics.get("active_range_tgt_db"),
                "active_range_db": active_frame_metrics.get("active_range_db"),
                "active_crest_factor_pred_db": active_frame_metrics.get("crest_factor_pred_db"),
                "active_crest_factor_tgt_db": active_frame_metrics.get("crest_factor_tgt_db"),
                "peak_to_median_active_pred_db": active_frame_metrics.get("peak_to_median_active_pred_db"),
                "peak_to_median_active_tgt_db": active_frame_metrics.get("peak_to_median_active_tgt_db"),
                "target_active_mask_threshold": active_frame_metrics.get("target_active_mask_threshold"),
                "target_active_mask_P95": active_frame_metrics.get("target_active_mask_P95"),
                "target_active_count": active_frame_metrics.get("target_active_count"),
                "null_reason": active_frame_metrics.get("null_reason"),  # null with reason if insufficient support
                "per_file_errors": active_frame_metrics.get("per_file_errors"),
            }
            
            # Include attack onsets records if available
            if attack_res["n_onsets"] > 0:
                metrics_out["onset_records"] = attack_res["onsets"]
            
            all_metrics.append(metrics_out)
            metrics_by_sound[sound].append(metrics_out)
            
            print(f"    Metrics: MS loss={multiscale_loss:.4f} (silence={silence_loss:.4f}, ratio={multiscale_loss/(silence_loss+1e-8):.4f}), RMS corr={rms_corr:.4f}, Centroid corr={centroid_corr:.4f}, RMS ratio={rms_ratio:.4f}")
            if attack_res["n_onsets"] > 0:
                print(f"      Attack (N={attack_res['n_onsets']}): dpk={attack_res['dpk_db']:.2f}dB, dtpk={attack_res['dtpk_ms']:.1f}ms, |dtpk|={attack_res['abs_dtpk_ms']:.1f}ms, bump={attack_res['p_bump_db']:.2f}dB (tgt {attack_res['t_bump_db']:.2f}dB)")
            
            # (e) Sensor ablation
            print(f"    Sensor ablation...")
            
            # (i) sensor=0, touch=0
            sensor_zero = torch.zeros_like(sensor_t)
            touch_zero = torch.zeros_like(touch_t)
            with torch.no_grad():
                pred_abl_zero = model(sensor_zero, touch_zero, sound_id_t, note=note_t).squeeze(0).squeeze(-1).cpu().numpy()
            
            multiscale_abl_zero = compute_multiscale_loss(pred_abl_zero, audio, scales, overlap, device)
            pred_rms_abl_zero = compute_rms_envelope(pred_abl_zero)
            rms_corr_abl_zero, _ = pearsonr(pred_rms_abl_zero, pred_rms)
            
            # (ii) sensor circularly rolled, touch recomputed with dataset rule
            # Dataset rule: run length in seconds of consecutive frames with sensor >= 0.98
            # V8b: read touch threshold from dataset metadata (train/eval consistency)
            thr = 0.98
            _meta = os.path.join(run_config["data"]["root"], "metadata.json")
            if os.path.exists(_meta):
                thr = float(json.load(open(_meta)).get("touch_threshold", 0.98))

            # Verify touch recomputation rule against UNROLLED stored touch_time
            touch_time_unrolled = compute_touch_from_sensor(sensor, threshold=thr)
            stored_touch_time = item["touch_raw"]  # This is touch_time
            diff = np.abs(touch_time_unrolled - stored_touch_time).max()
            if diff > 0.001:
                print(f"    WARNING: Touch_time recomputation diff={diff:.6f} from stored")
            else:
                print(f"    Touch_time recomputation verified (max diff={diff:.6f})")

            touch_unrolled = np.stack([np.log1p(touch_time_unrolled), (touch_time_unrolled > 0) * np.exp(-touch_time_unrolled / 0.5), np.clip(touch_time_unrolled, 0.0, 40.0)], axis=-1)
            stored_touch = item["touch"]
            touch_diff = np.abs(touch_unrolled - stored_touch).max()
            if touch_diff > 0.001:
                print(f"    WARNING: Touch recomputation diff={touch_diff:.6f} from stored")
            else:
                print(f"    Touch recomputation verified (max diff={touch_diff:.6f})")

            sensor_rolled = np.roll(sensor, 2000)  # shared protocol: roll 2000 frames (20 s), per curve-018 diagnostic
            touch_time_rolled = compute_touch_from_sensor(sensor_rolled, threshold=thr)
            # v5: 3 touch features - log1p(t), exp(-t/0.5), clip(t,0,40)
            touch_rolled = np.stack([np.log1p(touch_time_rolled), (touch_time_rolled > 0) * np.exp(-touch_time_rolled / 0.5), np.clip(touch_time_rolled, 0.0, 40.0)], axis=-1)
            
            sensor_rolled_t = torch.from_numpy(sensor_rolled).unsqueeze(0).unsqueeze(-1).to(device)
            touch_rolled_t = torch.from_numpy(touch_rolled).unsqueeze(0).to(device)
            if touch_rolled_t.dim() == 2:
                touch_rolled_t = touch_rolled_t.unsqueeze(-1)
            
            with torch.no_grad():
                pred_abl_rolled = model(sensor_rolled_t, touch_rolled_t, sound_id_t, note=note_t).squeeze(0).squeeze(-1).cpu().numpy()
            
            multiscale_abl_rolled = compute_multiscale_loss(pred_abl_rolled, audio, scales, overlap, device)
            pred_rms_abl_rolled = compute_rms_envelope(pred_abl_rolled)
            rms_corr_abl_rolled, _ = pearsonr(pred_rms_abl_rolled, pred_rms)
            
            print(f"      Ablation zero: MS loss={multiscale_abl_zero:.4f}, RMS corr vs normal={rms_corr_abl_zero:.4f}")
            print(f"      Ablation rolled: MS loss={multiscale_abl_rolled:.4f}, RMS corr vs normal={rms_corr_abl_rolled:.4f}")
            
            # Save ablation results with SAME common_gain as pred/target dry (no per-file peak normalization)
            abl_zero_path = os.path.join(args.out, f"{sound}_{curve}_pred_abl_zero.wav")
            abl_rolled_path = os.path.join(args.out, f"{sound}_{curve}_pred_abl_rolled.wav")
            
            sf.write(abl_zero_path, pred_abl_zero * common_gain, 48000, subtype='PCM_16')
            sf.write(abl_rolled_path, pred_abl_rolled * common_gain, 48000, subtype='PCM_16')
            
            # Update metrics with ablation
            metrics_out["multiscale_abl_zero"] = multiscale_abl_zero
            metrics_out["rms_corr_abl_zero"] = rms_corr_abl_zero if not np.isnan(rms_corr_abl_zero) else 0
            metrics_out["multiscale_abl_rolled"] = multiscale_abl_rolled
            metrics_out["rms_corr_abl_rolled"] = rms_corr_abl_rolled if not np.isnan(rms_corr_abl_rolled) else 0
    
    # Write metrics.json
    metrics_path = os.path.join(args.out, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump([{k: float(v) if isinstance(v, (np.floating, float)) else v for k, v in m.items()} for m in all_metrics], f, indent=2)
    
    # Compute means
    overall_mean = {k: np.mean([m[k] for m in all_metrics]) for k in ["multiscale_loss", "silence_loss", "rms_envelope_corr", "centroid_corr", "rms_ratio"]}
    overall_mean["multiscale_abl_zero"] = np.mean([m.get("multiscale_abl_zero", 0) for m in all_metrics])
    overall_mean["rms_corr_abl_zero"] = np.mean([m.get("rms_corr_abl_zero", 0) for m in all_metrics])
    overall_mean["multiscale_abl_rolled"] = np.mean([m.get("multiscale_abl_rolled", 0) for m in all_metrics])
    overall_mean["rms_corr_abl_rolled"] = np.mean([m.get("rms_corr_abl_rolled", 0) for m in all_metrics])
    overall_mean["hf_ratio_pred"] = np.mean([m.get("hf_ratio_pred", 0) for m in all_metrics])
    overall_mean["hf_ratio_tgt"] = np.mean([m.get("hf_ratio_tgt", 0) for m in all_metrics])
    overall_mean["mod_depth_pred"] = np.mean([m.get("mod_depth_pred", 0) for m in all_metrics])
    overall_mean["mod_depth_tgt"] = np.mean([m.get("mod_depth_tgt", 0) for m in all_metrics])
    overall_mean["crest_factor_pred_db"] = float(np.mean([m.get("crest_factor_pred_db", 0.0) for m in all_metrics]))
    overall_mean["crest_factor_tgt_db"] = float(np.mean([m.get("crest_factor_tgt_db", 0.0) for m in all_metrics]))
    overall_mean["env_dyn_range_pred_db"] = float(np.mean([m.get("env_dyn_range_pred_db", 0.0) for m in all_metrics]))
    overall_mean["env_dyn_range_tgt_db"] = float(np.mean([m.get("env_dyn_range_tgt_db", 0.0) for m in all_metrics]))
    
    # Active-frame means (only where not null)
    active_range_keys = ["active_range_pred_db", "active_range_tgt_db", "active_range_db", 
                         "active_crest_factor_pred_db", "active_crest_factor_tgt_db",
                         "peak_to_median_active_pred_db", "peak_to_median_active_tgt_db"]
    for k in active_range_keys:
        valid_values = [m[k] for m in all_metrics if m.get(k) is not None]
        if valid_values:
            overall_mean[k] = float(np.mean(valid_values))
        else:
            overall_mean[k] = None
    
    sound_means = {}
    for sound in sounds:
        sound_metrics = [m for m in all_metrics if m["sound"] == sound]
        if sound_metrics:
            sound_means[sound] = {
                k: np.mean([m[k] for m in sound_metrics])
                for k in [
                    "multiscale_loss", "silence_loss", "rms_envelope_corr", "centroid_corr", "rms_ratio",
                    "crest_factor_pred_db", "crest_factor_tgt_db", "env_dyn_range_pred_db", "env_dyn_range_tgt_db",
                ]
            }
    
    # Compute ablation means directly from all_metrics per sound
    ablation_means = {}
    for sound in sounds:
        sms = [m for m in all_metrics if m["sound"] == sound]
        if sms:
            ablation_means[sound] = {
                "multiscale_abl_zero": float(np.mean([m["multiscale_abl_zero"] for m in sms if "multiscale_abl_zero" in m])),
                "multiscale_abl_rolled": float(np.mean([m["multiscale_abl_rolled"] for m in sms if "multiscale_abl_rolled" in m])),
                "rms_corr_abl_zero": float(np.mean([m["rms_corr_abl_zero"] for m in sms if "rms_corr_abl_zero" in m])),
                "rms_corr_abl_rolled": float(np.mean([m["rms_corr_abl_rolled"] for m in sms if "rms_corr_abl_rolled" in m])),
            }

    # Attack metrics summary (per-sound & overall medians) + dynamics
    attack_keys = ["dpk_db", "dtpk_ms", "abs_dtpk_ms", "p_bump_db", "t_bump_db", "dpre_db", "dp300_db"]
    dyn_keys = ["crest_factor_pred_db", "crest_factor_tgt_db", "env_dyn_range_pred_db", "env_dyn_range_tgt_db"]
    sound_attack = {}
    strict_pass_count = 0
    for sound in sounds:
        sms = [m for m in all_metrics if m["sound"] == sound]
        total_onsets = sum(m.get("n_onsets", 0) for m in sms)
        if total_onsets > 0:
            s_dpk = float(np.nanmedian([m["dpk_db"] for m in sms]))
            s_dtpk = float(np.nanmedian([m["dtpk_ms"] for m in sms]))
            s_abs_dtpk = float(np.nanmedian([m["abs_dtpk_ms"] for m in sms]))
            s_p_bump = float(np.nanmedian([m["p_bump_db"] for m in sms]))
            s_t_bump = float(np.nanmedian([m["t_bump_db"] for m in sms]))
            s_dpre = float(np.nanmedian([m["dpre_db"] for m in sms]))
            s_dp300 = float(np.nanmedian([m["dp300_db"] for m in sms]))
            passed = bool(abs(s_dpk) <= 4.0 and s_abs_dtpk <= 20.0)
            if passed:
                strict_pass_count += 1
            sound_attack[sound] = {
                "dpk_db": s_dpk,
                "dtpk_ms": s_dtpk,
                "abs_dtpk_ms": s_abs_dtpk,
                "p_bump_db": s_p_bump,
                "t_bump_db": s_t_bump,
                "dpre_db": s_dpre,
                "dp300_db": s_dp300,
                "n_onsets": int(total_onsets),
                "pass": passed,
            }
        else:
            sound_attack[sound] = {k: float("nan") for k in attack_keys}
            sound_attack[sound]["n_onsets"] = 0
            sound_attack[sound]["pass"] = False
        for dk in dyn_keys:
            sound_attack[sound][dk] = float(np.mean([m[dk] for m in sms])) if sms else float("nan")

    all_onsets = sum(m.get("n_onsets", 0) for m in all_metrics)
    if all_onsets > 0:
        overall_attack = {
            k: float(np.nanmedian([m[k] for m in all_metrics])) for k in attack_keys
        }
        overall_attack["n_onsets"] = int(all_onsets)
        overall_attack["pass"] = bool(abs(overall_attack["dpk_db"]) <= 4.0 and overall_attack["abs_dtpk_ms"] <= 20.0)
    else:
        overall_attack = {k: float("nan") for k in attack_keys}
        overall_attack["n_onsets"] = 0
        overall_attack["pass"] = False
    for dk in dyn_keys:
        overall_attack[dk] = float(overall_mean[dk]) if all_metrics else float("nan")

    # Active-frame attack summary
    attack_summary_out = {
        "overall": overall_attack,
        "per_sound": sound_attack,
        "dynamics": {
            "crest_factor_pred_db": float(overall_mean["crest_factor_pred_db"]),
            "crest_factor_tgt_db": float(overall_mean["crest_factor_tgt_db"]),
            "env_dyn_range_pred_db": float(overall_mean["env_dyn_range_pred_db"]),
            "env_dyn_range_tgt_db": float(overall_mean["env_dyn_range_tgt_db"]),
        },
        "strict_pass_count": int(strict_pass_count),
        "strict_pass_total": len(sounds),
        "strict_pass_fraction": float(strict_pass_count / len(sounds)) if len(sounds) > 0 else 0.0,
        "provenance": {
            "checkpoint": os.path.abspath(ckpt_path),
            "checkpoint_sha256": hashlib.sha256(open(ckpt_path, "rb").read()).hexdigest(),
            "eval_seed": args.eval_seed,
            "device": str(device),
            "note_source": "npz" if use_npz_note_hz else "json",
            "split": args.split,
            "rendered_pairs": [f"{s}_{c}" for (s, c) in render_modes],
            "skipped_pairs": skipped_pairs,
            "render_modes": {f"{s}_{c}": m for (s, c), m in render_modes.items()},
            "migrations": migrations,
            "config_disagreements": config_disagreements,
        },
    }

    # Save attack_summary.json
    attack_summary_path = os.path.join(args.out, "attack_summary.json")
    with open(attack_summary_path, "w") as f:
        json.dump(attack_summary_out, f, indent=2)

    # Write STAGE_B_REPORT.md
    report_path = os.path.join(args.out, "STAGE_B_REPORT.md")
    with open(report_path, "w") as f:
        f.write("# Stage B Evaluation Report\n\n")
        f.write("## Run Configuration\n\n")
        f.write(f"- Run directory: {args.run}\n")
        f.write(f"- Checkpoint: {args.ckpt}\n")
        f.write(f"- Output directory: {args.out}\n")
        f.write(f"- Sounds: {sounds}\n")
        f.write(f"- Curves: {curves}\n")
        f.write(f"- Dataset split: {args.split}\n")
        f.write(f"- Eval seed: {args.eval_seed}\n")
        f.write(f"- Render modes: {render_modes}\n\n")
        
        f.write("## Validation Loss vs Silence\n\n")
        f.write("| Sound | Multiscale Loss | Silence Loss | Loss Ratio |\n")
        f.write("|-------|------------------|---------------|------------|\n")
        for sound in sounds:
            if sound in sound_means:
                m = sound_means[sound]
                silence_loss = m["silence_loss"]
                loss_ratio = m["multiscale_loss"] / (silence_loss + 1e-8)
                f.write(f"| {sound} | {m['multiscale_loss']:.6f} | {silence_loss:.6f} | {loss_ratio:.6f} |\n")
        
        f.write("\n## Metrics\n\n")
        f.write("### Overall Mean\n\n")
        f.write("| Metric | Value |\n")
        f.write("|--------|-------|\n")
        f.write(f"| Multiscale STFT Loss | {overall_mean['multiscale_loss']:.6f} |\n")
        f.write(f"| RMS Envelope Correlation | {overall_mean['rms_envelope_corr']:.6f} |\n")
        f.write(f"| Spectral Centroid Correlation | {overall_mean['centroid_corr']:.6f} |\n")
        f.write(f"| RMS Ratio (pred/target) | {overall_mean['rms_ratio']:.6f} |\n")
        f.write(f"| Multiscale Loss (ablation zero) | {overall_mean['multiscale_abl_zero']:.6f} |\n")
        f.write(f"| RMS Corr vs Normal (ablation zero) | {overall_mean['rms_corr_abl_zero']:.6f} |\n")
        f.write(f"| Multiscale Loss (ablation rolled) | {overall_mean['multiscale_abl_rolled']:.6f} |\n")
        f.write(f"| RMS Corr vs Normal (ablation rolled) | {overall_mean['rms_corr_abl_rolled']:.6f} |\n")
        f.write(f"| Crest Factor Pred (dB) | {overall_mean['crest_factor_pred_db']:.2f} |\n")
        f.write(f"| Crest Factor Target (dB) | {overall_mean['crest_factor_tgt_db']:.2f} |\n")
        f.write(f"| Env Dynamic Range Pred (dB) | {overall_mean['env_dyn_range_pred_db']:.2f} |\n")
        f.write(f"| Env Dynamic Range Target (dB) | {overall_mean['env_dyn_range_tgt_db']:.2f} |\n")
        
        # Active-frame metrics
        f.write("\n## Active-Frame Dynamics\n\n")
        f.write("| Metric | Value |\n")
        f.write("|--------|-------|\n")
        for k in active_range_keys:
            v = overall_mean.get(k)
            if v is not None:
                f.write(f"| {k} | {v:.4f} |\n")
        
        f.write("\n### Per-Sound Means\n\n")
        f.write("| Sound | MS Loss | RMS Env Corr | Centroid Corr | RMS Ratio |\n")
        f.write("|-------|---------|--------------|---------------|-----------|\n")
        for sound in sounds:
            if sound in sound_means:
                m = sound_means[sound]
                f.write(f"| {sound} | {m['multiscale_loss']:.6f} | {m['rms_envelope_corr']:.6f} | ")
                f.write(f"{m['centroid_corr']:.6f} | {m['rms_ratio']:.6f} |\n")
        
        f.write("\n## Ablation Results\n\n")
        f.write("| Sound | Ablation Zero MS Loss | Ablation Rolled MS Loss | RMS Corr Zero | RMS Corr Rolled |\n")
        f.write("|-------|------------------------|--------------------------|---------------|------------------|\n")
        for sound in sounds:
            if sound in ablation_means:
                am = ablation_means[sound]
                f.write(f"| {sound} | {am['multiscale_abl_zero']:.6f} | {am['multiscale_abl_rolled']:.6f} | ")
                f.write(f"{am['rms_corr_abl_zero']:.6f} | {am['rms_corr_abl_rolled']:.6f} |\n")

        f.write("\n## Attack Metrics Summary\n\n")
        f.write(f"- Strict criteria: |med dpk| <= 4 dB and med |dtpk| <= 20 ms\n")
        f.write(f"- Strict pass count: {strict_pass_count} / {len(sounds)}\n\n")
        f.write("### Overall Attack Medians\n\n")
        f.write("| Metric | Value |\n")
        f.write("|--------|-------|\n")
        f.write(f"| dpk (dB) | {overall_attack['dpk_db']:.2f} |\n")
        f.write(f"| dtpk (ms) | {overall_attack['dtpk_ms']:.1f} |\n")
        f.write(f"| abs_dtpk (ms) | {overall_attack['abs_dtpk_ms']:.1f} |\n")
        f.write(f"| pred bump (dB) | {overall_attack['p_bump_db']:.2f} |\n")
        f.write(f"| target bump (dB) | {overall_attack['t_bump_db']:.2f} |\n")
        f.write(f"| dpre (dB) | {overall_attack['dpre_db']:.2f} |\n")
        f.write(f"| dp300 (dB) | {overall_attack['dp300_db']:.2f} |\n")
        f.write(f"| Total onsets | {overall_attack['n_onsets']} |\n\n")
        f.write("### Per-Sound Attack Medians\n\n")
        f.write("| Sound | Onsets | med dpk (dB) | med dtpk (ms) | med |dtpk| (ms) | pred bump (dB) | target bump (dB) | Pass |\n")
        f.write("|-------|--------|--------------|---------------|-------------------|----------------|------------------|------|\n")
        for sound in sounds:
            if sound in sound_attack:
                sa = sound_attack[sound]
                pass_str = "PASS" if sa["pass"] else "FAIL"
                f.write(f"| {sound} | {sa['n_onsets']} | {sa['dpk_db']:.2f} | {sa['dtpk_ms']:.1f} | {sa['abs_dtpk_ms']:.1f} | {sa['p_bump_db']:.2f} | {sa['t_bump_db']:.2f} | {pass_str} |\n")
        
        f.write("\n## Pass/Fail Criteria\n\n")
        f.write("- Audible: peak > 1e-3, RMS 0.4-2.0\n")
        f.write("- Loss ratio < 0.6\n")
        f.write("- Ablation shuffled < 0.5\n")
        f.write("- Band-shape > 0.65\n\n")
        
        f.write("## Notes\n\n")
        f.write("- 04_modularPercussions expected weaker fit\n")
        f.write("- render_modes: 'full'=official, 'chunked'/'oom_fallback'=fallback (not official)\n")
    
    print(f"\nResults written to: {args.out}")
    print(f"  - metrics.json: Per-file metrics")
    print(f"  - STAGE_B_REPORT.md: Summary report")
    print(f"\nDry files: pred vs target (common gain applied)")
    print(f"Reverb files: synthetic IR (1.8s, 25% wet)")
    print(f"Ablation files: sensor=0, touch=0 and sensor rolled")

if __name__ == "__main__":
    main()
