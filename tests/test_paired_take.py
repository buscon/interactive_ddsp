#!/usr/bin/env python3
"""TDD test suite for paired_take_v1 portable data contract, validation, alignment, and CLI."""
import csv
import hashlib
import json
import math
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine_ddsp.paired_take import (  # noqa: E402
    PairedTakeError,
    PairedTakeValidationError,
    align_paired_take,
    load_paired_take_manifest,
    prepare_paired_take,
)


def write_pcm16_wav(path: Path, n_samples: int, sr: int = 48000, n_channels: int = 1) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Deterministic non-zero waveform so raw preservation SHA checks are meaningful
    t = np.arange(n_samples, dtype=np.float64) / float(sr)
    mono = (0.25 * np.sin(2.0 * np.pi * 220.0 * t) * 32767.0).astype(np.int16)
    if n_channels == 1:
        interleaved = mono
    else:
        interleaved = np.repeat(mono[:, None], n_channels, axis=1).reshape(-1)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(n_channels)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(interleaved.tobytes())


def write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for row in rows:
            w.writerow(row)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def base_manifest(
    take_id: str = "take_001",
    ctrl_format: str = "sparse_event_csv",
    clock: dict | None = None,
    channels: list[dict] | None = None,
    alignment: dict | None = None,
    controls_extra: dict | None = None,
) -> dict:
    if channels is None:
        channels = [
            {
                "name": "proximity",
                "osc_address": "/sensor/proximity",
                "osc_arg_index": 0,
                "unit": "normalized",
                "semantics": "state",
                "initial_value": 0.0,
            },
            {
                "name": "pressure",
                "osc_address": "/sensor/pressure",
                "osc_arg_index": 1,
                "unit": "newtons",
                "semantics": "state",
                "initial_value": 0.5,
            },
        ]
    if clock is None:
        clock = {"mode": "shared_clock", "offset_s": 0.0}
    if alignment is None:
        alignment = {
            "partial_frame_policy": "reject",
            "window_s": None,
            "require_full_coverage": False,
            "reject_gaps": False,
        }
    controls = {
        "path": "raw/controls.csv",
        "format": ctrl_format,
        "timestamp_column": "timestamp",
        "timestamp_unit": "seconds",
        "timestamp_origin": "recording_start",
        "timestamp_meaning": "osc_receipt_time",
        "same_time_policy": "last_wins",
        "unrepresentable_event_policy": "reject",
        "max_gap_s": None,
    }
    if controls_extra:
        controls.update(controls_extra)
    return {
        "schema_version": "paired_take_v1",
        "take_id": take_id,
        "profile": "mono_48k_100hz_v1",
        "audio": {"path": "raw/audio.wav"},
        "controls": controls,
        "channels": channels,
        "clock": clock,
        "alignment": alignment,
    }


def write_manifest(take_dir: Path, data: dict) -> Path:
    p = take_dir / "take.yaml"
    p.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return p


class TestPairedTakeAlignmentAndValidation(unittest.TestCase):
    def test_sparse_event_hand_computed_frames_and_provenance(self):
        """Hand-computed 5-frame (50 ms) alignment with sparse events and two channels."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "take_sparse"
            out_dir = Path(tmp) / "out_sparse"
            # 5 frames = 2400 samples @ 48 kHz -> frame times: 0.00, 0.01, 0.02, 0.03, 0.04
            audio_path = root / "raw/audio.wav"
            ctrl_path = root / "raw/controls.csv"
            write_pcm16_wav(audio_path, n_samples=2400, sr=48000, n_channels=1)
            # Interleaved channels in CSV; proximity initial=0.0, pressure initial=0.5
            write_csv(
                ctrl_path,
                ["timestamp", "osc_address", "osc_arg_index", "value"],
                [
                    [0.010, "/sensor/proximity", 0, 0.25],
                    [0.005, "/sensor/pressure", 1, 1.50],   # takes effect at frame 1 (t=0.01)
                    [0.025, "/sensor/proximity", 0, 0.75],  # takes effect at frame 3 (t=0.03)
                    [0.040, "/sensor/pressure", 1, 2.00],   # exact frame 4 (t=0.04)
                ],
            )
            manifest_path = write_manifest(root, base_manifest(ctrl_format="sparse_event_csv"))
            raw_audio_sha = sha256_file(audio_path)
            raw_ctrl_sha = sha256_file(ctrl_path)

            res = prepare_paired_take(manifest_path, out_dir)

            # Raw files untouched
            self.assertEqual(sha256_file(audio_path), raw_audio_sha)
            self.assertEqual(sha256_file(ctrl_path), raw_ctrl_sha)

            npz = np.load(out_dir / "aligned_controls.npz", allow_pickle=False)
            controls = npz["controls"]
            valid_mask = npz["valid_mask"]
            frame_times = npz["frame_times_s"]
            bounds = npz["audio_sample_bounds"]

            self.assertEqual(controls.shape, (5, 2))
            self.assertEqual(controls.dtype, np.float32)
            self.assertEqual(valid_mask.shape, (5, 2))
            self.assertTrue(bool(valid_mask.all()))
            np.testing.assert_allclose(frame_times, [0.00, 0.01, 0.02, 0.03, 0.04], atol=1e-12)
            np.testing.assert_array_equal(bounds, [0, 2400])

            # Hand-computed expected [frames, channels]:
            # frame 0 (0.00): prox=0.00 (init), pres=0.50 (init)
            # frame 1 (0.01): prox=0.25 (t=0.01), pres=1.50 (t=0.005)
            # frame 2 (0.02): prox=0.25 (ZOH),    pres=1.50 (ZOH)
            # frame 3 (0.03): prox=0.75 (t=0.025), pres=1.50 (ZOH)
            # frame 4 (0.04): prox=0.75 (ZOH),    pres=2.00 (t=0.04)
            expected = np.array(
                [
                    [0.00, 0.50],
                    [0.25, 1.50],
                    [0.25, 1.50],
                    [0.75, 1.50],
                    [0.75, 2.00],
                ],
                dtype=np.float32,
            )
            np.testing.assert_allclose(controls, expected, atol=1e-6)

            meta = json.loads((out_dir / "alignment_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["schema_version"], "paired_take_aligned_v1")
            self.assertEqual(
                meta["dataset_role"],
                "portable_paired_take_aligned_v1_not_sentire_trainer_ready",
            )
            self.assertEqual(meta["source_provenance"]["audio_sha256"], raw_audio_sha)
            self.assertEqual(meta["source_provenance"]["controls_sha256"], raw_ctrl_sha)
            self.assertEqual(res["n_frames"], 5)
            self.assertEqual(res["n_channels"], 2)

    def test_wide_periodic_csv_milliseconds_and_shared_offset(self):
        """Wide CSV with millisecond timestamps and shared_clock offset_s."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "take_wide"
            out_dir = Path(tmp) / "out_wide"
            write_pcm16_wav(root / "raw/audio.wav", n_samples=1920, sr=48000, n_channels=1)  # 4 frames
            # offset_s = -0.100 => t_audio = t_ctrl_ms/1000 - 0.100
            # ctrl_ms=100 -> audio 0.00; 110 -> 0.01; 120 -> 0.02; 130 -> 0.03
            write_csv(
                root / "raw/controls.csv",
                ["t_ms", "proximity", "pressure"],
                [
                    [100.0, 0.1, 1.0],
                    [110.0, 0.2, 2.0],
                    [120.0, 0.3, 3.0],
                    [130.0, 0.4, 4.0],
                ],
            )
            m = base_manifest(
                ctrl_format="wide_periodic_csv",
                clock={"mode": "shared_clock", "offset_s": -0.100},
                controls_extra={
                    "timestamp_column": "t_ms",
                    "timestamp_unit": "milliseconds",
                },
            )
            manifest_path = write_manifest(root, m)
            prepare_paired_take(manifest_path, out_dir)
            controls = np.load(out_dir / "aligned_controls.npz")["controls"]
            expected = np.array([[0.1, 1.0], [0.2, 2.0], [0.3, 3.0], [0.4, 4.0]], dtype=np.float32)
            np.testing.assert_allclose(controls, expected, atol=1e-6)

    def test_independent_clocks_offset_drift_and_held_out_verification(self):
        """Independent clocks with exact offset + drift and separate held-out verification marker."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "take_indep"
            out_dir = Path(tmp) / "out_indep"
            # 10 frames = 4800 samples = 0.10 s
            write_pcm16_wav(root / "raw/audio.wav", n_samples=4800, sr=48000, n_channels=1)
            # True relation: t_audio = 1.02 * t_ctrl - 10.0
            # Fit anchors: ctrl=9.8039215686 -> audio=0.00; ctrl=9.9019607843 -> audio=0.10
            a_true, b_true = 1.02, -10.0
            t_ctrl_0 = (0.0 - b_true) / a_true
            t_ctrl_end = (0.10 - b_true) / a_true
            t_ctrl_mid = (0.05 - b_true) / a_true
            # Place event at audio time 0.025 (between frame 2=0.02 and frame 3=0.03)
            t_ctrl_ev = (0.025 - b_true) / a_true
            write_csv(
                root / "raw/controls.csv",
                ["timestamp", "osc_address", "osc_arg_index", "value"],
                [
                    [t_ctrl_0, "/sensor/proximity", 0, 0.10],
                    [t_ctrl_ev, "/sensor/proximity", 0, 0.90],
                    [t_ctrl_0, "/sensor/pressure", 1, 1.00],
                ],
            )
            clock = {
                "mode": "independent_clocks",
                "fit_anchors": [
                    {"control_time": t_ctrl_0, "audio_time_s": 0.0},
                    {"control_time": t_ctrl_end, "audio_time_s": 0.10},
                ],
                "verification_marker": {
                    "control_time": t_ctrl_mid,
                    "audio_time_s": 0.0504,  # residual = 0.4 ms < 1 ms tol
                },
                "max_verification_residual_s": 0.001,
            }
            manifest_path = write_manifest(root, base_manifest(clock=clock))
            prepare_paired_take(manifest_path, out_dir)

            controls = np.load(out_dir / "aligned_controls.npz")["controls"]
            # Frames 0,1,2 -> 0.10; frames 3..9 -> 0.90
            np.testing.assert_allclose(controls[:3, 0], 0.10, atol=1e-6)
            np.testing.assert_allclose(controls[3:, 0], 0.90, atol=1e-6)
            meta = json.loads((out_dir / "alignment_manifest.json").read_text(encoding="utf-8"))
            self.assertAlmostEqual(meta["clock"]["slope"], a_true, places=6)
            self.assertAlmostEqual(meta["clock"]["verification_residual_s"], 0.0004, places=6)

    def test_independent_clocks_reject_bad_verification_residual(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "take_bad_resid"
            write_pcm16_wav(root / "raw/audio.wav", n_samples=4800, sr=48000, n_channels=1)
            write_csv(root / "raw/controls.csv", ["timestamp", "osc_address", "osc_arg_index", "value"], [])
            clock = {
                "mode": "independent_clocks",
                "fit_anchors": [
                    {"control_time": 0.0, "audio_time_s": 0.0},
                    {"control_time": 0.10, "audio_time_s": 0.10},
                ],
                "verification_marker": {"control_time": 0.05, "audio_time_s": 0.055},  # 5ms > 1ms
                "max_verification_residual_s": 0.001,
            }
            manifest_path = write_manifest(root, base_manifest(clock=clock))
            with self.assertRaises(PairedTakeValidationError):
                align_paired_take(load_paired_take_manifest(manifest_path))

    def test_independent_clocks_reject_extrapolation_and_duplicate_verification_anchor(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "take_extrap"
            write_pcm16_wav(root / "raw/audio.wav", n_samples=4800, sr=48000, n_channels=1)  # 0.0..0.10s
            write_csv(root / "raw/controls.csv", ["timestamp", "osc_address", "osc_arg_index", "value"], [])
            # Anchors only cover [0.02, 0.08] -> default window [0.0, 0.10] extrapolates -> REJECT
            clock_extrap = {
                "mode": "independent_clocks",
                "fit_anchors": [
                    {"control_time": 0.02, "audio_time_s": 0.02},
                    {"control_time": 0.08, "audio_time_s": 0.08},
                ],
                "verification_marker": {"control_time": 0.05, "audio_time_s": 0.05},
                "max_verification_residual_s": 0.001,
            }
            manifest_path = write_manifest(root, base_manifest(clock=clock_extrap))
            with self.assertRaises(PairedTakeValidationError):
                align_paired_take(load_paired_take_manifest(manifest_path))

            # Duplicate verification marker == fit anchor -> REJECT
            clock_dup = {
                "mode": "independent_clocks",
                "fit_anchors": [
                    {"control_time": 0.0, "audio_time_s": 0.0},
                    {"control_time": 0.10, "audio_time_s": 0.10},
                ],
                "verification_marker": {"control_time": 0.0, "audio_time_s": 0.0},
                "max_verification_residual_s": 0.001,
            }
            manifest_path2 = write_manifest(root, base_manifest(clock=clock_dup))
            with self.assertRaises(PairedTakeValidationError):
                align_paired_take(load_paired_take_manifest(manifest_path2))

    def test_same_time_deterministic_ordering_and_reject_policy(self):
        """Same-time events on one channel follow deterministic CSV row order (last wins) or reject."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "take_sametime"
            write_pcm16_wav(root / "raw/audio.wav", n_samples=1440, sr=48000, n_channels=1)  # 3 frames
            write_csv(
                root / "raw/controls.csv",
                ["timestamp", "osc_address", "osc_arg_index", "value"],
                [
                    [0.010, "/sensor/proximity", 0, 0.11],
                    [0.010, "/sensor/proximity", 0, 0.99],  # same timestamp, later row -> wins
                ],
            )
            m = base_manifest(controls_extra={"same_time_policy": "last_wins"})
            res = align_paired_take(load_paired_take_manifest(write_manifest(root, m)))
            np.testing.assert_allclose(res["controls"][:, 0], [0.0, 0.99, 0.99], atol=1e-6)
            self.assertEqual(res["metadata"]["validity"]["per_channel"]["proximity"]["same_time_overwrites"], 1)

            # Under same_time_policy="reject", must fail
            m_rej = base_manifest(controls_extra={"same_time_policy": "reject"})
            with self.assertRaises(PairedTakeValidationError):
                align_paired_take(load_paired_take_manifest(write_manifest(root, m_rej)))

    def test_reject_unrepresentable_off_grid_subframe_pulse(self):
        """Two distinct-timestamp events with different values between consecutive frames must be rejected."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "take_offgrid"
            write_pcm16_wav(root / "raw/audio.wav", n_samples=1440, sr=48000, n_channels=1)  # frames 0.00, 0.01, 0.02
            write_csv(
                root / "raw/controls.csv",
                ["timestamp", "osc_address", "osc_arg_index", "value"],
                [
                    [0.000, "/sensor/proximity", 0, 0.0],
                    [0.002, "/sensor/proximity", 0, 1.0],  # off-grid pulse
                    [0.008, "/sensor/proximity", 0, 0.0],  # returns before frame 1 (0.01) -> 1.0 would vanish!
                ],
            )
            manifest_path = write_manifest(root, base_manifest())
            with self.assertRaises(PairedTakeValidationError):
                align_paired_take(load_paired_take_manifest(manifest_path))

    def test_reject_per_channel_out_of_order_and_nonfinite_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "take_order"
            write_pcm16_wav(root / "raw/audio.wav", n_samples=1440, sr=48000, n_channels=1)
            # Decreasing timestamp within same channel
            write_csv(
                root / "raw/controls.csv",
                ["timestamp", "osc_address", "osc_arg_index", "value"],
                [
                    [0.020, "/sensor/proximity", 0, 0.5],
                    [0.010, "/sensor/proximity", 0, 0.2],
                ],
            )
            with self.assertRaises(PairedTakeValidationError):
                align_paired_take(load_paired_take_manifest(write_manifest(root, base_manifest())))

            # Non-finite value (NaN / Inf)
            write_csv(
                root / "raw/controls.csv",
                ["timestamp", "osc_address", "osc_arg_index", "value"],
                [[0.010, "/sensor/proximity", 0, "nan"]],
            )
            with self.assertRaises(PairedTakeValidationError):
                align_paired_take(load_paired_take_manifest(write_manifest(root, base_manifest())))

            # Undeclared OSC channel -> reject (never silently drop)
            write_csv(
                root / "raw/controls.csv",
                ["timestamp", "osc_address", "osc_arg_index", "value"],
                [[0.010, "/sensor/unknown", 0, 0.5]],
            )
            with self.assertRaises(PairedTakeValidationError):
                align_paired_take(load_paired_take_manifest(write_manifest(root, base_manifest())))

    def test_reject_trigger_semantics(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "take_trigger"
            write_pcm16_wav(root / "raw/audio.wav", n_samples=960, sr=48000, n_channels=1)
            write_csv(root / "raw/controls.csv", ["timestamp", "osc_address", "osc_arg_index", "value"], [])
            channels = [
                {
                    "name": "bang",
                    "osc_address": "/sensor/bang",
                    "osc_arg_index": 0,
                    "unit": "boolean",
                    "semantics": "trigger",
                    "initial_value": 0.0,
                }
            ]
            with self.assertRaises(PairedTakeValidationError):
                load_paired_take_manifest(write_manifest(root, base_manifest(channels=channels)))

    def test_initial_value_null_coverage_and_max_gap_behavior(self):
        """Null initial_value marks leading frames invalid; max_gap_s marks stale frames invalid."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "take_cov"
            write_pcm16_wav(root / "raw/audio.wav", n_samples=2400, sr=48000, n_channels=1)  # 5 frames: 0..0.04
            write_csv(
                root / "raw/controls.csv",
                ["timestamp", "osc_address", "osc_arg_index", "value"],
                [[0.010, "/sensor/proximity", 0, 0.6]],  # frame 0 uncovered; frames 1,2 valid; frames 3,4 stale if gap=0.015
            )
            channels = [
                {
                    "name": "proximity",
                    "osc_address": "/sensor/proximity",
                    "osc_arg_index": 0,
                    "unit": "normalized",
                    "semantics": "state",
                    "initial_value": None,
                }
            ]
            m = base_manifest(channels=channels, controls_extra={"max_gap_s": 0.015})
            res = align_paired_take(load_paired_take_manifest(write_manifest(root, m)))
            # frame 0: invalid (no initial), frame 1 (dt=0.00): valid, frame 2 (dt=0.01<=0.015): valid,
            # frame 3 (dt=0.02>0.015): invalid, frame 4 (dt=0.03>0.015): invalid
            np.testing.assert_array_equal(res["valid_mask"][:, 0], [False, True, True, False, False])
            self.assertTrue(math.isnan(float(res["controls"][0, 0])))
            self.assertAlmostEqual(float(res["controls"][1, 0]), 0.6, places=6)
            self.assertAlmostEqual(float(res["controls"][2, 0]), 0.6, places=6)
            self.assertTrue(math.isnan(float(res["controls"][3, 0])))

            # With require_full_coverage=True -> must reject
            m_req = base_manifest(
                channels=channels,
                controls_extra={"max_gap_s": 0.015},
                alignment={
                    "partial_frame_policy": "reject",
                    "window_s": None,
                    "require_full_coverage": True,
                    "reject_gaps": False,
                },
            )
            with self.assertRaises(PairedTakeValidationError):
                align_paired_take(load_paired_take_manifest(write_manifest(root, m_req)))

    def test_partial_frame_policies_and_audio_profile_guards(self):
        """Partial trailing frame rejected under 'reject', truncated cleanly under 'drop_trailing_partial'."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "take_partial"
            # 1000 samples = 2 full frames (960) + 40 trailing samples
            write_pcm16_wav(root / "raw/audio.wav", n_samples=1000, sr=48000, n_channels=1)
            write_csv(root / "raw/controls.csv", ["timestamp", "osc_address", "osc_arg_index", "value"], [])

            m_rej = base_manifest(
                alignment={
                    "partial_frame_policy": "reject",
                    "window_s": None,
                    "require_full_coverage": False,
                    "reject_gaps": False,
                }
            )
            with self.assertRaises(PairedTakeValidationError):
                align_paired_take(load_paired_take_manifest(write_manifest(root, m_rej)))

            m_drop = base_manifest(
                alignment={
                    "partial_frame_policy": "drop_trailing_partial",
                    "window_s": None,
                    "require_full_coverage": False,
                    "reject_gaps": False,
                }
            )
            res = align_paired_take(load_paired_take_manifest(write_manifest(root, m_drop)))
            self.assertEqual(res["controls"].shape, (2, 2))
            self.assertEqual(res["audio_sample_bounds"], [0, 960])
            self.assertEqual(res["metadata"]["dropped_trailing_samples"], 40)

            # Wrong sample rate (44100 Hz) -> reject (no hidden resampling)
            write_pcm16_wav(root / "raw/audio.wav", n_samples=960, sr=44100, n_channels=1)
            with self.assertRaises(PairedTakeValidationError):
                align_paired_take(load_paired_take_manifest(write_manifest(root, m_drop)))

            # Stereo audio -> reject
            write_pcm16_wav(root / "raw/audio.wav", n_samples=960, sr=48000, n_channels=2)
            with self.assertRaises(PairedTakeValidationError):
                align_paired_take(load_paired_take_manifest(write_manifest(root, m_drop)))

    def test_path_traversal_and_no_overwrite_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "take_sec"
            outside = Path(tmp) / "outside.wav"
            write_pcm16_wav(outside, n_samples=960, sr=48000, n_channels=1)
            write_csv(root / "raw/controls.csv", ["timestamp", "osc_address", "osc_arg_index", "value"], [])
            m = base_manifest()
            m["audio"]["path"] = "../outside.wav"
            with self.assertRaises(PairedTakeValidationError):
                load_paired_take_manifest(write_manifest(root, m))

            # Never overwrite existing output directory/files
            write_pcm16_wav(root / "raw/audio.wav", n_samples=960, sr=48000, n_channels=1)
            m_ok = base_manifest()
            mp = write_manifest(root, m_ok)
            out_dir = Path(tmp) / "out_once"
            prepare_paired_take(mp, out_dir)
            with self.assertRaises(PairedTakeError):
                prepare_paired_take(mp, out_dir)

    def test_cli_success_and_failure_writes_no_output(self):
        """CLI writes outputs on valid take, exits non-zero and creates NO output on invalid take."""
        cli = REPO_ROOT / "prepare_paired_take.py"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "take_cli"
            write_pcm16_wav(root / "raw/audio.wav", n_samples=1440, sr=48000, n_channels=1)
            write_csv(
                root / "raw/controls.csv",
                ["timestamp", "osc_address", "osc_arg_index", "value"],
                [[0.010, "/sensor/proximity", 0, 0.5]],
            )
            mp = write_manifest(root, base_manifest())
            out_ok = Path(tmp) / "cli_ok"
            proc_ok = subprocess.run(
                [sys.executable, str(cli), "--manifest", str(mp), "--out", str(out_ok)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_ok.returncode, 0, msg=proc_ok.stderr)
            self.assertTrue((out_ok / "aligned_controls.npz").exists())
            self.assertTrue((out_ok / "alignment_manifest.json").exists())

            # Invalid manifest (trigger semantics) -> non-zero exit AND out_bad must NOT be created
            bad_m = base_manifest(
                channels=[
                    {
                        "name": "trig",
                        "osc_address": "/trig",
                        "osc_arg_index": 0,
                        "unit": "bool",
                        "semantics": "trigger",
                        "initial_value": 0.0,
                    }
                ]
            )
            mp_bad = write_manifest(root, bad_m)
            out_bad = Path(tmp) / "cli_bad"
            proc_bad = subprocess.run(
                [sys.executable, str(cli), "--manifest", str(mp_bad), "--out", str(out_bad)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc_bad.returncode, 0)
            self.assertFalse(out_bad.exists())


if __name__ == "__main__":
    unittest.main()
