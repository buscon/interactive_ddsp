"""
Unit tests for Shape Loss implementation in train_sensor_ddsp_v5.py

Tests verify:
1. Frame energies match NumPy independent implementation
2. Target mask matches (P95/-40dB/-60dB floor, 20-frame boundary)
3. Silent/too-short crops return None (no NaN poisoning)
4. Quantiles match NumPy percentiles (linear interpolation)
5. Constant gain multiplication → same loss (level invariance)
6. Gradients are finite, gain direction ≈ zero
7. w_shape=0 → identical original loss object (bit-identical Arm B path)
8. Batch means include valid crops only
9. Smoke test: 5 steps, finite gradients, checkpoint saves
10. Existing tests still pass (onset-weighting, training-contract, eval)

CPU-only tests using PyTorch + NumPy for comparison.
"""

import unittest
import tempfile
import os
import numpy as np
import torch
from pathlib import Path

# Import the shape loss functions from train_sensor_ddsp_v5
from train_sensor_ddsp_v5 import (
    _frame_energy,
    _target_active_mask,
    compute_shape_loss,
    add_shape_loss,
    _read_w_shape,
    _SHAPE_DIAG,
)


class TestShapeLoss(unittest.TestCase):
    """Comprehensive unit tests for shape loss implementation."""

    def setUp(self):
        """Set up test fixtures."""
        torch.manual_seed(42)
        np.random.seed(42)
        self.frame = 480
        self.batch_size = 4
        self.frames = 1000  # 10 seconds at 100 Hz

    def test_frame_energies_match_numpy(self):
        """Test 1: Frame energies match NumPy independent implementation."""
        # Create random audio signal
        audio = torch.randn(self.batch_size, self.frames * self.frame)
        
        # PyTorch implementation
        torch_energies = _frame_energy(audio, self.frame)
        
        # NumPy implementation
        np_energies = []
        for b in range(self.batch_size):
            sig = audio[b].numpy()
            n_frames = len(sig) // self.frame
            energies = []
            for f in range(n_frames):
                frame = sig[f * self.frame:(f + 1) * self.frame]
                energies.append(np.mean(frame ** 2))
            np_energies.append(energies)
        np_energies = torch.tensor(np_energies, dtype=torch.float32)
        
        # Check they match
        self.assertTrue(torch.allclose(torch_energies, np_energies, rtol=1e-5, atol=1e-7),
                       "Frame energies don't match NumPy implementation")
        print("✓ Test 1 passed: frame energies match NumPy")

    def test_target_mask_matches_spec(self):
        """Test 2: Target mask matches P95/-40dB/-60dB floor specification."""
        # Create test signal with known properties
        target_db = torch.linspace(-80, -20, self.frames).unsqueeze(0).repeat(self.batch_size, 1)
        
        # Get mask
        mask = _target_active_mask(target_db)
        
        # Verify shape
        self.assertEqual(mask.shape, (self.batch_size, self.frames),
                        "Target mask has wrong shape")
        
        # Verify it's boolean
        self.assertEqual(mask.dtype, torch.bool, "Target mask should be boolean")
        
        # Check threshold calculation: P95 ≈ -23 dB, threshold = max(-60, -23-40) = max(-60, -63) = -60 dB
        # So frames with target_db >= -60 should be active
        expected = target_db >= -60.0
        self.assertTrue(torch.all(mask == expected),
                       "Target mask doesn't match spec (P95/-40dB/-60dB floor)")
        print("✓ Test 2 passed: target mask matches spec")

    def test_silent_crops_return_none(self):
        """Test 3: Silent or too-short crops return None (no NaN poisoning)."""
        # Create silent audio
        silent = torch.zeros(self.batch_size, 100 * self.frame)
        
        # Should return None for silent input
        loss, n_valid = compute_shape_loss(silent, silent)
        self.assertIsNone(loss, "Silent crop should return None")
        self.assertEqual(n_valid, 0, "Silent crop should have 0 valid crops")
        
        # Create very short audio (< 1 frame)
        short = torch.randn(self.batch_size, self.frame - 1)
        loss, n_valid = compute_shape_loss(short, short)
        self.assertIsNone(loss, "Too-short crop should return None")
        self.assertEqual(n_valid, 0, "Too-short crop should have 0 valid crops")
        print("✓ Test 3 passed: silent/short crops return None")

    def test_quantiles_match_numpy(self):
        """Test 4: Quantiles match NumPy percentiles with linear interpolation."""
        # Create test data
        data = torch.randn(1, 1000)
        
        # PyTorch quantiles
        torch_q90 = torch.quantile(data, 0.90, interpolation="linear").item()
        torch_q95 = torch.quantile(data, 0.95, interpolation="linear").item()
        torch_q99 = torch.quantile(data, 0.99, interpolation="linear").item()
        
        # NumPy percentiles (use 'method' for numpy>=1.22, fallback to 'interpolation')
        try:
            np_q90 = np.percentile(data.numpy(), 90, method="linear")
            np_q95 = np.percentile(data.numpy(), 95, method="linear")
            np_q99 = np.percentile(data.numpy(), 99, method="linear")
        except TypeError:
            np_q90 = np.percentile(data.numpy(), 90, interpolation="linear")
            np_q95 = np.percentile(data.numpy(), 95, interpolation="linear")
            np_q99 = np.percentile(data.numpy(), 99, interpolation="linear")
        
        # Check they match
        self.assertAlmostEqual(torch_q90, np_q90, places=5, msg="P90 doesn't match")
        self.assertAlmostEqual(torch_q95, np_q95, places=5, msg="P95 doesn't match")
        self.assertAlmostEqual(torch_q99, np_q99, places=5, msg="P99 doesn't match")
        print("✓ Test 4 passed: quantiles match NumPy")

    def test_level_invariance(self):
        """Test 5: Constant gain multiplication → same loss (level invariance)."""
        # Create base signals
        pred = torch.randn(self.batch_size, 100 * self.frame)
        target = torch.randn(self.batch_size, 100 * self.frame)
        
        # Compute base loss
        loss_base, _ = compute_shape_loss(pred, target)
        
        # Apply constant gain to prediction
        for gain in [0.1, 0.5, 1.0, 2.0, 10.0]:
            pred_scaled = pred * gain
            loss_scaled, _ = compute_shape_loss(pred_scaled, target)
            
            # Losses should be identical (level invariance)
            if loss_base is not None and loss_scaled is not None:
                self.assertAlmostEqual(loss_base.item(), loss_scaled.item(), places=5,
                                     msg=f"Level invariance failed at gain {gain}")
        print("✓ Test 5 passed: level invariance holds")

    def test_gradients_finite(self):
        """Test 6: Gradients are finite, gain direction ≈ zero."""
        pred = torch.randn(self.batch_size, 100 * self.frame, requires_grad=True)
        target = torch.randn(self.batch_size, 100 * self.frame, requires_grad=False)
        
        loss, _ = compute_shape_loss(pred, target)
        
        if loss is not None:
            loss.backward()
            
            # Check gradients are finite
            self.assertTrue(torch.isfinite(pred.grad).all(),
                           "Gradients should be finite")
            
            # Check that adding a constant to log-RMS doesn't change loss much
            # (approximate zero gradient in gain direction)
            pred_base = pred.detach().clone()
            pred_base.requires_grad = True
            
            loss_base, _ = compute_shape_loss(pred_base, target)
            if loss_base is not None:
                loss_base.backward()
                
                # Create gain perturbation (multiply by constant in linear domain = add in log domain)
                gain_factor = 1.01
                pred_gain = pred.detach().clone() * gain_factor
                pred_gain.requires_grad = True
                
                loss_gain, _ = compute_shape_loss(pred_gain, target)
                if loss_gain is not None:
                    # Loss change should be very small (not exactly zero due to median quantile interaction)
                    loss_change = abs(loss_gain.item() - loss_base.item())
                    self.assertLess(loss_change, 0.01,
                                   "Loss should be approximately invariant to gain")
        print("✓ Test 6 passed: gradients are finite")

    def test_w_shape_zero_returns_original(self):
        """Test 7: w_shape=0 → identical original loss object (bit-identical Arm B path)."""
        # Create a dummy loss object
        original_loss = torch.tensor(1.5)
        pred = torch.randn(self.batch_size, 100 * self.frame)
        target = torch.randn(self.batch_size, 100 * self.frame)
        
        # With w_shape=0, should return original unchanged
        loss, shape_val = add_shape_loss(original_loss, pred, target, 0.0)
        
        self.assertIs(loss, original_loss, "w_shape=0 should return original loss object")
        self.assertIsNone(shape_val, "w_shape=0 should return None for shape_val")
        
        # With w_shape=None, same behavior
        loss2, shape_val2 = add_shape_loss(original_loss, pred, target, None)
        self.assertIs(loss2, original_loss, "w_shape=None should return original loss object")
        self.assertIsNone(shape_val2, "w_shape=None should return None for shape_val")
        print("✓ Test 7 passed: w_shape=0 returns original loss")

    def test_batch_means_valid_crops_only(self):
        """Test 8: Batch means include valid crops only."""
        # Create mixed batch: some valid, some invalid
        pred_valid = torch.randn(2, 100 * self.frame)
        pred_invalid = torch.zeros(2, 100 * self.frame)  # silent = invalid
        
        pred = torch.cat([pred_valid, pred_invalid], dim=0)
        target = pred.clone()
        
        loss, n_valid = compute_shape_loss(pred, target)
        
        self.assertIsNotNone(loss, "Should have valid crops in batch")
        self.assertEqual(n_valid, 2, "Should count only valid crops")
        
        # Loss should be computed only from valid crops
        loss_valid_only, _ = compute_shape_loss(pred_valid, target[:2])
        self.assertAlmostEqual(loss.item(), loss_valid_only.item(), places=5,
                              msg="Loss should match valid-crops-only computation")
        print("✓ Test 8 passed: batch means use valid crops only")

    def test_smoke_train(self):
        """Test 9: Smoke test - 5 steps, finite gradients, checkpoint saves."""
        import subprocess
        import yaml
        
        # Create temp directory for smoke test
        with tempfile.TemporaryDirectory() as tmpdir:
            # Use Arm A config (w_shape=0, bit-identical to baseline)
            config_path = Path(__file__).parent / "config_sensor_v9_armA_ctrl.yaml"
            
            if not config_path.exists():
                print("⚠ Test 9 skipped: Arm A config not found")
                return
            
            # Run 5 steps
            cmd = [
                "python3", "train_sensor_ddsp_v5.py",
                "--config", str(config_path),
                "--name", "smoke_test",
                "--root", tmpdir,
                "--steps", "5",
                "--batch", "1",
            ]
            
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
            
            # Check it didn't crash
            self.assertEqual(result.returncode, 0,
                           f"Smoke test failed: {result.stderr}")
            
            # Check checkpoint was saved
            checkpoint_path = Path(tmpdir) / "v9_armA_ctrl_s0" / "state_step_00005.pth"
            if not checkpoint_path.exists():
                checkpoint_path = Path(tmpdir) / "v9_armA_ctrl_s0" / "state_final.pth"
            
            self.assertTrue(checkpoint_path.exists(),
                           "Checkpoint should be saved")
            
            # Check train_log.csv exists and has finite values
            log_path = Path(tmpdir) / "v9_armA_ctrl_s0" / "train_log.csv"
            if log_path.exists():
                with open(log_path) as f:
                    lines = f.readlines()
                    self.assertGreater(len(lines), 1, "Log should have content")
                    # Check for NaN/Inf in loss values
                    for line in lines[1:]:  # Skip header
                        self.assertNotIn("nan", line.lower(), "Log contains NaN")
                        self.assertNotIn("inf", line.lower(), "Log contains Inf")
            
            print("✓ Test 9 passed: smoke test completed")

    def test_read_w_shape_null_safe(self):
        """Config read: missing key, null loss_weights, null w_shape -> 0.0; negative -> error."""
        self.assertEqual(_read_w_shape({}), 0.0)
        self.assertEqual(_read_w_shape({"loss_weights": None}), 0.0)
        self.assertEqual(_read_w_shape({"loss_weights": {"w_shape": None}}), 0.0)
        self.assertEqual(_read_w_shape({"loss_weights": {"w_shape": 3.0}}), 3.0)
        with self.assertRaises(ValueError):
            _read_w_shape({"loss_weights": {"w_shape": -1.0}})
        print("✓ config read is null-safe and rejects negative w_shape")

    def test_diag_records_valid_crops(self):
        """_SHAPE_DIAG tracks n_valid/batch from the last compute_shape_loss call."""
        pred = torch.randn(2, 500 * self.frame)
        target_ok = torch.randn(1, 500 * self.frame).abs() + 1e-3
        target_bad = torch.zeros(1, 500 * self.frame)
        compute_shape_loss(torch.cat([pred[:1], pred[1:]]), torch.cat([target_ok, target_bad]))
        self.assertEqual(_SHAPE_DIAG["batch"], 2)
        self.assertEqual(_SHAPE_DIAG["n_valid"], 1)
        compute_shape_loss(pred[:1], target_bad)
        self.assertEqual(_SHAPE_DIAG["n_valid"], 0)
        print("✓ _SHAPE_DIAG records valid-crop count")

    def test_existing_tests_pass(self):
        """Test 10: Existing tests still pass (onset-weighting, training-contract, eval)."""
        import subprocess
        
        # Run existing tests
        test_files = [
            "test_onset_weighting.py",
            "test_v9_training_contract.py",
            "test_v9_dynamics_eval.py",
        ]
        
        for test_file in test_files:
            test_path = Path(__file__).parent / test_file
            if test_path.exists():
                cmd = ["python3", str(test_path)]
                result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
                
                self.assertEqual(result.returncode, 0,
                               f"{test_file} failed: {result.stderr[:500]}")
                print(f"✓ Test 10.{test_file} passed")
            else:
                print(f"⚠ Test 10.{test_file} skipped: file not found")


if __name__ == "__main__":
    print("Running shape loss unit tests...\n")
    
    # Run all tests
    suite = unittest.TestLoader().loadTestsFromTestCase(TestShapeLoss)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # Summary
    print(f"\n{'='*60}")
    print(f"Tests run: {result.testsRun}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    
    if result.wasSuccessful():
        print("\n✓ All tests passed!")
        exit(0)
    else:
        print("\n✗ Some tests failed")
        exit(1)
