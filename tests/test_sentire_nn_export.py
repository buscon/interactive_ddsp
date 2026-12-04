#!/usr/bin/env python3
"""
Tests for Sentire NN (nn.ar TorchScript) export functionality.

Covers:
1. Checkpoint loading and parameter sanity
2. TorchScript export & nn.ar / nn_tilde ABI verification
3. Exact numerical parity against realtime_ddsp.StreamingSensorDDSP (all 5 sounds + note_hz)
4. 64-sample nn.ar FIFO streaming parity vs 480-sample SensorDDSP blocks
5. Streaming state persistence & reset (both signal channel 3 and nn.ar `reset` attribute)
6. Actual scsynth `NN.load` + non-silent audio synthesis + control/reset verification
"""
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import torch
import torch.nn as nn
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engine_ddsp.sensor_ddsp import SensorDDSP
from realtime_ddsp import StreamingSensorDDSP
from scripts.export_sentire_nn import load_and_export

RUN_DIR = "/home/marcello/Documents/interactive_ddsp/runs/bakeoff_ddsp_poc/stageB_v8c_b"
CKPT_NAME = "state_final.pth"
TMP_OUT_DIR = "/tmp/opencode"
EXPORT_TS_PATH = os.path.join(TMP_OUT_DIR, "test_sentire_nn_export.ts")


def _load_reference_streaming_ddsp(use_reverb: bool = True) -> StreamingSensorDDSP:
    """Build reference StreamingSensorDDSP directly from checkpoint + config."""
    with open(os.path.join(RUN_DIR, "config.yaml")) as f:
        cfg = yaml.safe_load(f)
    sd = torch.load(os.path.join(RUN_DIR, CKPT_NAME), map_location="cpu")
    mcfg = dict(cfg["model"])
    n_sounds = int(sd["f0_base"].shape[0])
    mcfg["n_sounds"] = n_sounds
    mcfg["f0_base_hz"] = sd["f0_base"].tolist()
    for k in (
        "f0_base_hz_override",
        "lfo_rate_base",
        "lfo_depth_mul_base",
        "lfo_depth_add_base",
        "attack_lag_s",
    ):
        mcfg.pop(k, None)

    model = SensorDDSP(**mcfg)
    if "attack_lag_s" in sd and model.attack_lag_s.shape != sd["attack_lag_s"].shape:
        model.register_buffer("attack_lag_s", torch.zeros_like(sd["attack_lag_s"]))
    ckpt_f0_in = int(sd["f0_head.weight"].shape[1])
    if model.f0_head.in_features != ckpt_f0_in:
        model.f0_head = nn.Linear(ckpt_f0_in, 1)
    model.load_state_dict(sd, strict=True)
    model.eval()
    return StreamingSensorDDSP(
        model=model,
        device=torch.device("cpu"),
        touch_threshold=0.98,
        use_reverb=use_reverb,
    )


def _ensure_exported_ts() -> str:
    os.makedirs(TMP_OUT_DIR, exist_ok=True)
    return load_and_export(
        run_dir=RUN_DIR,
        ckpt_name=CKPT_NAME,
        output_path=EXPORT_TS_PATH,
        touch_threshold=0.98,
        in_ratio=64,
        use_reverb=True,
    )


def test_checkpoint_loading():
    """Verify target checkpoint exists and contains expected SensorDDSP tensors."""
    ckpt_path = os.path.join(RUN_DIR, CKPT_NAME)
    assert os.path.exists(ckpt_path), f"Checkpoint missing: {ckpt_path}"
    state_dict = torch.load(ckpt_path, map_location="cpu")
    assert "f0_base" in state_dict
    assert state_dict["f0_base"].shape == (5,)
    assert state_dict["attack_lag_s"].shape == (5,)
    assert state_dict["f0_head.weight"].shape == (1, 516)
    print("✓ Checkpoint loading test passed")
    return True


def test_torchscript_export_and_nnar_abi():
    """Verify exported file is a valid TorchScript archive matching the nn.ar ABI."""
    ts_path = _ensure_exported_ts()
    assert os.path.exists(ts_path) and os.path.getsize(ts_path) > 100_000

    ts = torch.jit.load(ts_path, map_location="cpu").eval()
    assert int(ts.sr) == 48000
    assert list(ts.get_methods()) == ["forward"]
    assert list(ts.get_attributes()) == ["reset"]
    assert ts.forward_params.tolist() == [4, 64, 1, 1]

    # Attribute getter/setter contract
    assert ts.get_reset() is False
    assert ts.set_reset(True) == 0
    assert ts.get_reset() is True
    assert ts.set_reset(False) == 0
    assert ts.get_reset() is False

    # Forward tensor contract [B, 4, T_frames] -> [B, 1, T_frames * 64]
    with torch.no_grad():
        x = torch.zeros(1, 4, 8, dtype=torch.float32)  # 512 samples
        x[0, 0, :] = 0.5
        y = ts(x)
        assert y.shape == (1, 1, 512)
        assert not torch.isnan(y).any()
        assert not torch.isinf(y).any()
        assert float(y.abs().max().item()) <= 1.0
        assert float(y.abs().max().item()) > 1e-4

    print("✓ TorchScript export & nn.ar ABI test passed")
    return True


def test_streaming_reference_parity():
    """Verify exported TorchScript matches StreamingSensorDDSP across all sounds & controls."""
    ts_path = _ensure_exported_ts()
    ref = _load_reference_streaming_ddsp(use_reverb=True)
    ts = torch.jit.load(ts_path, map_location="cpu").eval()

    with torch.no_grad():
        # 1) Exact 480-sample block parity across all 5 sounds and sensor levels
        for sid in range(5):
            for sval in (0.0, 0.5, 1.0):
                torch.manual_seed(123)
                ref.reset()
                ref_wav = np.concatenate([ref.step(sval, sid, 0.0, 1.0) for _ in range(50)])

                torch.manual_seed(123)
                ts.reset_state()
                ts_wav = np.concatenate(
                    [ts.step_block(sval, sid, 0.0, False).numpy() for _ in range(50)]
                )

                max_diff = float(np.abs(ref_wav - ts_wav).max())
                assert max_diff < 1e-5, (
                    f"Parity mismatch sound={sid} sensor={sval}: max_diff={max_diff}"
                )

        # 2) note_hz override parity
        torch.manual_seed(7)
        ref.reset()
        ref_note = np.concatenate([ref.step(1.0, 2, 220.0, 1.0) for _ in range(20)])
        torch.manual_seed(7)
        ts.reset_state()
        ts_note = np.concatenate(
            [ts.step_block(1.0, 2, 220.0, False).numpy() for _ in range(20)]
        )
        assert float(np.abs(ref_note - ts_note).max()) < 1e-5

        # 3) 64-sample nn.ar forward() FIFO parity against 480-sample reference
        # 15 frames * 64 samples = 960 samples = exact 2 blocks of 480 samples
        torch.manual_seed(99)
        ref.reset()
        ref_960 = np.concatenate([ref.step(1.0, 0, 0.0, 1.0) for _ in range(2)])

        torch.manual_seed(99)
        ts.reset_state()
        x_frame = torch.zeros(1, 4, 1, dtype=torch.float32)
        x_frame[0, 0, 0] = 1.0
        chunks = [ts(x_frame)[0, 0].numpy() for _ in range(15)]
        ts_960 = np.concatenate(chunks)

        fifo_diff = float(np.abs(ref_960 - ts_960).max())
        assert fifo_diff < 1e-5, f"FIFO 64-sample vs 480-sample mismatch: {fifo_diff}"

    print("✓ Streaming reference parity test passed (max_diff < 1e-5)")
    return True


def test_control_and_state_reset():
    """Verify control sensitivity, streaming state persistence, and both reset paths."""
    ts_path = _ensure_exported_ts()
    ts = torch.jit.load(ts_path, map_location="cpu").eval()

    with torch.no_grad():
        # Control sensitivity: sensor=0.0 vs sensor=1.0
        x_zero = torch.zeros(1, 4, 15, dtype=torch.float32)  # 960 samples
        x_touch = torch.zeros(1, 4, 15, dtype=torch.float32)
        x_touch[0, 0, :] = 1.0

        ts.reset_state()
        y_zero = ts(x_zero)
        ts.reset_state()
        y_touch = ts(x_touch)
        assert float((y_touch - y_zero).abs().mean().item()) > 1e-4

        # Control sensitivity: sound_id=0 vs sound_id=2
        x_s2 = x_touch.clone()
        x_s2[0, 1, :] = 2.0
        ts.reset_state()
        y_s2 = ts(x_s2)
        assert float((y_touch - y_s2).abs().mean().item()) > 1e-4

        # Control sensitivity: note_hz=0 vs note_hz=330
        x_note = x_touch.clone()
        x_note[0, 2, :] = 330.0
        ts.reset_state()
        y_note = ts(x_note)
        assert float((y_touch - y_note).abs().mean().item()) > 1e-4

        # State persistence: consecutive calls with same input evolve (GRU + touch_time + phase)
        torch.manual_seed(0)
        ts.reset_state()
        y_blk1 = ts(x_touch)
        y_blk2 = ts(x_touch)
        assert float((y_blk1 - y_blk2).abs().mean().item()) > 1e-5

        # Reset path A: nn.ar `reset` attribute (`set_reset(True)`)
        torch.manual_seed(55)
        ts.set_reset(True)
        ts.set_reset(False)
        y_after_attr_reset = ts(x_touch)

        # Advance state, then reset via attribute again
        _ = ts(x_touch)
        torch.manual_seed(55)
        ts.set_reset(True)
        ts.set_reset(False)
        y_after_attr_reset_2 = ts(x_touch)
        assert torch.allclose(y_after_attr_reset, y_after_attr_reset_2, atol=1e-6)

        # Reset path B: signal channel 3 (> 0.5) on frame 0
        x_sig_reset = x_touch.clone()
        x_sig_reset[0, 3, 0] = 1.0
        _ = ts(x_touch)
        torch.manual_seed(55)
        y_after_sig_reset = ts(x_sig_reset)
        assert torch.allclose(y_after_attr_reset, y_after_sig_reset, atol=1e-6)

    print("✓ Control sensitivity, state persistence, and reset tests passed")
    return True


def test_nonfinite_control_sanitization_and_recovery():
    """Regression: NaN/Inf controls must not corrupt GRU/phase state or require reset."""
    ts_path = _ensure_exported_ts()
    ts = torch.jit.load(ts_path, map_location="cpu").eval()

    with torch.no_grad():
        # 1) NaN, +Inf, -Inf on sensor followed by valid sensor=1.0 WITHOUT reset
        for bad_val in (float("nan"), float("inf"), float("-inf")):
            ts.reset_state()
            # Prime with valid touch
            x_valid = torch.zeros(1, 4, 8, dtype=torch.float32)  # 512 samples
            x_valid[0, 0, :] = 1.0
            y_pre = ts(x_valid)
            assert torch.isfinite(y_pre).all(), f"Pre-injection output non-finite ({bad_val})"

            # Inject non-finite sensor value
            x_bad = torch.zeros(1, 4, 8, dtype=torch.float32)
            x_bad[0, 0, :] = bad_val
            y_bad = ts(x_bad)
            assert torch.isfinite(y_bad).all(), f"Output became non-finite on sensor={bad_val}"

            # Follow with valid sensor=1.0 WITHOUT reset -> must stay finite & recover audio
            rec_chunks = [ts(x_valid)[0, 0].numpy() for _ in range(50)]
            rec_wav = np.concatenate(rec_chunks)
            assert np.isfinite(rec_wav).all(), (
                f"State corrupted after sensor={bad_val}: subsequent output has NaN/Inf"
            )
            rec_rms = float(np.sqrt(np.mean(rec_wav ** 2)))
            assert rec_rms > 0.01, (
                f"Model failed to recover non-silent audio after sensor={bad_val}: rms={rec_rms}"
            )

        # 2) Non-finite sound_id, note_hz, reset, and huge finite sound_id/note_hz
        ts.reset_state()
        x_mix = torch.zeros(1, 4, 8, dtype=torch.float32)
        x_mix[0, 0, :] = 0.5
        x_mix[0, 1, 0] = float("nan")
        x_mix[0, 1, 1] = float("inf")
        x_mix[0, 1, 2] = 1e30
        x_mix[0, 2, 0] = float("nan")
        x_mix[0, 2, 1] = float("inf")
        x_mix[0, 2, 2] = -100.0
        x_mix[0, 2, 3] = 1e30
        x_mix[0, 3, 0] = float("nan")
        x_mix[0, 3, 1] = float("inf")
        y_mix = ts(x_mix)
        assert torch.isfinite(y_mix).all(), "Non-finite output on bad sound_id/note_hz/reset"

        # 3) step_block() path also sanitizes NaN/Inf sensor and note_hz
        ts.reset_state()
        y_sb_nan = ts.step_block(float("nan"), 0, float("nan"), False)
        y_sb_inf = ts.step_block(float("inf"), 0, float("inf"), False)
        y_sb_rec = ts.step_block(0.5, 0, 0.0, False)
        assert torch.isfinite(y_sb_nan).all()
        assert torch.isfinite(y_sb_inf).all()
        assert torch.isfinite(y_sb_rec).all()

    print("✓ Non-finite (NaN/Inf) control sanitization & recovery test passed")
    return True


def test_rejects_unsupported_batch_size():
    """Verify forward() explicitly rejects batch sizes != 1 and wrong channel counts."""
    ts_path = _ensure_exported_ts()
    ts = torch.jit.load(ts_path, map_location="cpu").eval()

    with torch.no_grad():
        for bad_shape, expected_substr in (
            ((2, 4, 8), "batch size 1"),
            ((0, 4, 8), "batch size 1"),
            ((1, 3, 8), "expects input shape"),
        ):
            raised_msg = None
            try:
                _ = ts(torch.zeros(*bad_shape, dtype=torch.float32))
            except (RuntimeError, torch.jit.Error) as exc:
                raised_msg = str(exc)
            assert raised_msg is not None, (
                f"Expected RuntimeError/torch.jit.Error for unsupported input shape {bad_shape}"
            )
            assert expected_substr in raised_msg, (
                f"Unexpected error message for {bad_shape}: {raised_msg}"
            )

    print("✓ Unsupported batch size / shape rejection test passed")
    return True


def test_scsynth_nn_load_and_audio():
    """Prove exported .ts loads via actual scsynth NN.load and generates non-silent audio."""
    if shutil.which("sclang") is None or shutil.which("scsynth") is None:
        print("⊘ Skipping scsynth test (sclang/scsynth not in PATH)")
        return True

    ts_path = _ensure_exported_ts()
    scd_code = f"""
(
s = Server(\\test_sentire_ci, NetAddr("127.0.0.1", 57188));
s.options.blockSize = 64;
s.options.numInputBusChannels = 0;
s.options.numOutputBusChannels = 2;
s.options.sampleRate = 48000;
s.waitForBoot({{
    NN.load(\\sentire, "{ts_path}", server: s, action: {{ |m|
        "SC_INFO sr=% minBuf=% in=% out=% attrs=%".format(
            m.info.sampleRate,
            m.info.minBufferSize,
            m.method(\\forward).numInputs,
            m.method(\\forward).numOutputs,
            m.attributes
        ).postln;
        // 1) Sync bufferSize: 0 with sensor=1.0 (touch), sound_id=0
        {{
            NN(\\sentire, \\forward).ar([DC.ar(1.0), DC.ar(0.0), DC.ar(0.0), DC.ar(0.0)], bufferSize: 0)
        }}.loadToFloatArray(0.5, s, {{ |aTouch|
            var rmsTouch = (aTouch.squared.mean).sqrt;
            var peakTouch = aTouch.abs.maxItem;
            var badTouch = aTouch.any({{ |v| v.isNaN or: {{ v == inf }} or: {{ v == -inf }} }});
            "SC_SYNC_TOUCH len=% peak=% rms=% bad=%".format(aTouch.size, peakTouch, rmsTouch, badTouch).postln;

            // 2) Sync bufferSize: 0 with sensor=0.0 (idle) for control parity
            {{
                NN(\\sentire, \\forward).ar([DC.ar(0.0), DC.ar(0.0), DC.ar(0.0), DC.ar(0.0)], bufferSize: 0)
            }}.loadToFloatArray(0.2, s, {{ |aIdle|
                var rmsIdle = (aIdle.squared.mean).sqrt;
                "SC_SYNC_IDLE len=% rms=%".format(aIdle.size, rmsIdle).postln;

                // 3) Async bufferSize: 1024 + attribute reset
                {{
                    var rst = Trig1.kr(Impulse.kr(4), 0.02);
                    NN(\\sentire, \\forward).ar(
                        [DC.ar(1.0), DC.ar(2.0), DC.ar(220.0), DC.ar(0.0)],
                        bufferSize: 1024,
                        attributes: [reset: rst]
                    )
                }}.loadToFloatArray(0.5, s, {{ |aAsync|
                    var rmsAsync = (aAsync.squared.mean).sqrt;
                    var peakAsync = aAsync.abs.maxItem;
                    var badAsync = aAsync.any({{ |v| v.isNaN or: {{ v == inf }} or: {{ v == -inf }} }});
                    "SC_ASYNC_RESET len=% peak=% rms=% bad=%".format(
                        aAsync.size, peakAsync, rmsAsync, badAsync
                    ).postln;
                    s.quit;
                    0.exit;
                }});
            }});
        }});
    }});
}});
AppClock.sched(25, {{ "SC_TIMEOUT".postln; s.quit; 1.exit; }});
)
"""
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".scd", dir=TMP_OUT_DIR, delete=False
    ) as tmp_scd:
        tmp_scd.write(scd_code)
        scd_path = tmp_scd.name

    try:
        env = os.environ.copy()
        env.pop("DISPLAY", None)
        env["QT_QPA_PLATFORM"] = "offscreen"
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"

        cmd = ["sclang", "-u", "57131", scd_path]
        if shutil.which("pw-jack") is not None:
            cmd = ["pw-jack"] + cmd

        proc = subprocess.run(
            cmd,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        out = proc.stdout + "\n" + proc.stderr
        assert proc.returncode == 0, f"sclang failed (rc={proc.returncode}):\n{out}"
        assert "SC_INFO sr=48000 minBuf=64 in=4 out=1 attrs=[ reset ]" in out, (
            f"Unexpected NN.load info:\n{out}"
        )

        # Parse SC_SYNC_TOUCH, SC_SYNC_IDLE, SC_ASYNC_RESET
        metrics = {}
        for line in out.splitlines():
            for tag in ("SC_SYNC_TOUCH", "SC_SYNC_IDLE", "SC_ASYNC_RESET"):
                if line.startswith(tag + " "):
                    kv = dict(tok.split("=", 1) for tok in line.split()[1:] if "=" in tok)
                    metrics[tag] = kv

        assert "SC_SYNC_TOUCH" in metrics, f"Missing SC_SYNC_TOUCH in:\n{out}"
        assert "SC_SYNC_IDLE" in metrics, f"Missing SC_SYNC_IDLE in:\n{out}"
        assert "SC_ASYNC_RESET" in metrics, f"Missing SC_ASYNC_RESET in:\n{out}"

        assert metrics["SC_SYNC_TOUCH"]["bad"] == "false"
        assert float(metrics["SC_SYNC_TOUCH"]["rms"]) > 0.01
        assert float(metrics["SC_SYNC_IDLE"]["rms"]) < 1e-4
        assert metrics["SC_ASYNC_RESET"]["bad"] == "false"
        assert float(metrics["SC_ASYNC_RESET"]["rms"]) > 0.005
    finally:
        if os.path.exists(scd_path):
            os.remove(scd_path)

    print("✓ scsynth NN.load + audio + control + reset test passed")
    return True


def main():
    print("Running Sentire NN export tests...\n")
    tests = [
        ("Checkpoint loading", test_checkpoint_loading),
        ("TorchScript export & nn.ar ABI", test_torchscript_export_and_nnar_abi),
        ("Streaming reference parity", test_streaming_reference_parity),
        ("Control sensitivity & state/reset", test_control_and_state_reset),
        ("NaN/Inf sanitization & recovery", test_nonfinite_control_sanitization_and_recovery),
        ("Batch > 1 / shape rejection", test_rejects_unsupported_batch_size),
        ("scsynth NN.load & audio", test_scsynth_nn_load_and_audio),
    ]
    results = []
    for name, func in tests:
        try:
            passed = func()
            results.append((name, passed))
        except Exception as e:
            print(f"✗ {name} test failed: {e}")
            results.append((name, False))

    print("\n" + "=" * 60)
    print("Test Results:")
    print("=" * 60)
    for name, passed in results:
        status = "PASS" if passed else "FAIL"
        print(f"  {name:.<45} {status}")
    print("=" * 60)

    return 0 if all(p for _, p in results) else 1


if __name__ == "__main__":
    sys.exit(main())
