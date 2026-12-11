#!/usr/bin/env python3
"""Unit tests for soak test scripts."""
import pytest
import tempfile
import json
from pathlib import Path

import sys
import os

# Add scripts directory to path
SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


import torch


class TestSoakCrashTest:
    """Tests for SoakCrashTest class."""
    
    def test_verify_prerequisites_omp(self):
        """Test prerequisite checking for OMP_NUM_THREADS."""
        from soak_crash import SoakCrashTest
        
        # Set to wrong value
        os.environ["OMP_NUM_THREADS"] = "4"
        test = SoakCrashTest(model_path="/fake/model.ts")
        ok, errors = test.verify_prerequisites()
        
        assert not ok
        assert any("OMP_NUM_THREADS" in e for e in errors)
        
        # Reset
        os.environ["OMP_NUM_THREADS"] = "1"
    
    def test_verify_prerequisites_model_missing(self):
        """Test prerequisite checking for missing model."""
        from soak_crash import SoakCrashTest
        
        test = SoakCrashTest(model_path="/nonexistent/model.ts")
        ok, errors = test.verify_prerequisites()
        
        assert not ok
        assert any("Model file not found" in e for e in errors)
    
    def test_verify_prerequisites_buffer_size(self):
        """Test prerequisite checking for buffer size."""
        from soak_crash import SoakCrashTest
        
        # Invalid buffer size (not power of 2)
        test = SoakCrashTest(
            model_path="/fake/model.ts",
            buffer_size=100,
        )
        ok, errors = test.verify_prerequisites()
        
        assert not ok
        assert any("power of two" in e for e in errors)
    
    def test_verify_prerequisites_valid(self):
        """Test valid prerequisites."""
        from soak_crash import SoakCrashTest
        
        # Create a fake model file
        with tempfile.NamedTemporaryFile(suffix=".ts", delete=False) as f:
            fake_model = f.name
            # Write dummy content
            f.write(b"FAKE_TS_MODEL")
        
        try:
            os.environ["OMP_NUM_THREADS"] = "1"
            test = SoakCrashTest(
                model_path=fake_model,
                buffer_size=512,
            )
            ok, errors = test.verify_prerequisites()
            
            assert ok
            assert len(errors) == 0
        finally:
            os.unlink(fake_model)
            os.environ.pop("OMP_NUM_THREADS", None)
    
    def test_load_model(self):
        """Test model loading."""
        from soak_crash import SoakCrashTest
        
        # Create a valid TorchScript file
        import torch
        
        class SimpleModel(torch.nn.Module):
            def forward(self, x):
                return x * 2
        
        with tempfile.NamedTemporaryFile(suffix=".ts", delete=False) as f:
            model_path = f.name
        
        try:
            model = SimpleModel()
            scripted = torch.jit.script(model)
            torch.jit.save(scripted, model_path)
            
            test = SoakCrashTest(model_path=model_path)
            load_time = test.load_model("test")
            
            assert load_time > 0
            assert test.model is not None
            
            # Free and verify
            free_time = test.free_model()
            assert free_time > 0
            assert test.model is None
        finally:
            os.unlink(model_path)
    
    def test_run_cycle(self):
        """Test running a single cycle."""
        from soak_crash import SoakCrashTest, CycleResult
        import torch
        
        # Create a valid TorchScript file
        class SimpleModel(torch.nn.Module):
            def forward(self, x):
                return x * 2
        
        with tempfile.NamedTemporaryFile(suffix=".ts", delete=False) as f:
            model_path = f.name
        
        try:
            model = SimpleModel()
            scripted = torch.jit.script(model)
            torch.jit.save(scripted, model_path)
            
            test = SoakCrashTest(
                model_path=model_path,
                buffer_size=64,
                cycles=1,
            )
            
            # Run a cycle - use actual values from the test
            result = test.run_cycle(
                cycle=1,
                key="soakA",
                lifetime_ms=10,
                num_voices=1,
            )
            
            # Verify the result has all expected fields
            assert result.cycle == 1
            assert result.model_key == "soakA"
            assert result.lifetime_ms == 10
            assert result.num_voices == 1
            assert isinstance(result.load_time_ms, float)
            assert isinstance(result.play_time_ms, float)
            assert isinstance(result.free_time_ms, float)
            assert isinstance(result.total_time_ms, float)
            assert result.load_time_ms >= 0
            assert result.play_time_ms >= 0
        finally:
            os.unlink(model_path)
    
    def test_verify_cycle(self):
        """Test cycle verification."""
        from soak_crash import SoakCrashTest, CycleResult
        
        test = SoakCrashTest(model_path="/fake/model.ts")
        
        # Valid cycle
        result = CycleResult(
            cycle=1,
            load_time_ms=10,
            play_time_ms=5,
            free_time_ms=1,
            total_time_ms=16,
            model_key="soakA",
            lifetime_ms=10,
            num_voices=1,
            errors=[],
            has_nan=False,
        )
        assert test.verify_cycle(result)
        
        # Cycle with errors
        result_with_errors = CycleResult(
            cycle=2,
            load_time_ms=10,
            play_time_ms=5,
            free_time_ms=1,
            total_time_ms=16,
            model_key="soakA",
            lifetime_ms=10,
            num_voices=1,
            errors=["Test error"],
            has_nan=False,
        )
        assert not test.verify_cycle(result_with_errors)
        
        # Cycle with NaN
        result_with_nan = CycleResult(
            cycle=3,
            load_time_ms=10,
            play_time_ms=5,
            free_time_ms=1,
            total_time_ms=16,
            model_key="soakA",
            lifetime_ms=10,
            num_voices=1,
            errors=[],
            has_nan=True,
        )
        assert not test.verify_cycle(result_with_nan)


class TestSoakDropoutTest:
    """Tests for SoakDropoutTest class."""
    
    def test_verify_prerequisites_omp(self):
        """Test prerequisite checking for OMP_NUM_THREADS."""
        from soak_dropout import SoakDropoutTest
        
        # Set to wrong value
        os.environ["OMP_NUM_THREADS"] = "4"
        test = SoakDropoutTest(model_path="/fake/model.ts")
        ok, errors = test.verify_prerequisites()
        
        assert not ok
        assert any("OMP_NUM_THREADS" in e for e in errors)
        
        # Reset
        os.environ["OMP_NUM_THREADS"] = "1"
    
    def test_verify_prerequisites_model_missing(self):
        """Test prerequisite checking for missing model."""
        from soak_dropout import SoakDropoutTest
        
        test = SoakDropoutTest(model_path="/nonexistent/model.ts")
        ok, errors = test.verify_prerequisites()
        
        assert not ok
        assert any("Model file not found" in e for e in errors)
    
    def test_verify_prerequisites_buffer_size(self):
        """Test prerequisite checking for buffer size."""
        from soak_dropout import SoakDropoutTest
        
        # Invalid buffer size (too small)
        test = SoakDropoutTest(
            model_path="/fake/model.ts",
            buffer_size=32,
        )
        ok, errors = test.verify_prerequisites()
        
        assert not ok
        assert any("buffer_size must be >= 64" in e for e in errors)
    
    def test_verify_prerequisites_buffer_size_not_power_of_two(self):
        """Test prerequisite checking for buffer size power of two."""
        from soak_dropout import SoakDropoutTest
        
        # Invalid buffer size (not power of 2)
        test = SoakDropoutTest(
            model_path="/fake/model.ts",
            buffer_size=100,
        )
        ok, errors = test.verify_prerequisites()
        
        assert not ok
        assert any("power of two" in e for e in errors)
    
    def test_generate_test_input(self):
        """Test input generation."""
        import torch
        from soak_dropout import SoakDropoutTest
        
        test = SoakDropoutTest(
            model_path="/fake/model.ts",
            buffer_size=512,
            sample_rate=48000,
        )
        
        f0, sensor, gate = test.generate_test_input(0, 1.0)
        
        assert f0.shape == (1, 48000, 1)
        assert sensor.shape == (1, 48000, 1)
        assert gate.shape == (1, 48000, 1)
        
        assert f0.dtype == torch.float32
        assert sensor.dtype == torch.float32
        assert gate.dtype == torch.float32
    
    def test_run_segment(self):
        """Test running a time segment."""
        from soak_dropout import SoakDropoutTest
        import torch
        
        # Create a valid TorchScript file
        class SimpleModel(torch.nn.Module):
            def forward(self, x):
                return x * 2
        
        with tempfile.NamedTemporaryFile(suffix=".ts", delete=False) as f:
            model_path = f.name
        
        try:
            model = SimpleModel()
            scripted = torch.jit.script(model)
            torch.jit.save(scripted, model_path)
            
            test = SoakDropoutTest(
                model_path=model_path,
                buffer_size=64,
                duration=30,
                sample_rate=48000,
            )
            
            # Load model first
            test.load_model()
            
            # Run a segment
            result = test.run_segment(0, 30)
            
            assert result.start_s == 0
            assert result.end_s == 30
            assert result.duration_s == 30
            assert result.samples_processed == 1440000  # 30 * 48000
            assert result.avg_cpu >= 0
            assert result.peak_cpu >= 0
            
            test.free_model()
        finally:
            os.unlink(model_path)
    
    def test_verify_segment(self):
        """Test segment verification."""
        from soak_dropout import SoakDropoutTest, CycleResult
        
        test = SoakDropoutTest(model_path="/fake/model.ts")
        
        # Valid segment
        result = CycleResult(
            start_s=0,
            end_s=30,
            duration_s=30,
            dropouts=[],
            samples_processed=1440000,
            avg_cpu=20,
            peak_cpu=30,
            errors=[],
        )
        assert test.verify_segment(result)
        
        # Segment with errors
        result_with_errors = CycleResult(
            start_s=0,
            end_s=30,
            duration_s=30,
            dropouts=[],
            samples_processed=1440000,
            avg_cpu=20,
            peak_cpu=30,
            errors=["Test error"],
        )
        assert not test.verify_segment(result_with_errors)
        
        # Segment with dropouts
        result_with_dropouts = CycleResult(
            start_s=0,
            end_s=30,
            duration_s=30,
            dropouts=[{"timestamp_s": 5}],  # Simplified
            samples_processed=1440000,
            avg_cpu=20,
            peak_cpu=30,
            errors=[],
        )
        assert not test.verify_segment(result_with_dropouts)


class TestIntegration:
    """Integration tests for the full workflow."""
    
    def test_crash_test_results_save(self):
        """Test that crash test results can be saved."""
        from soak_crash import SoakCrashTest, CycleResult, SoakTestResult
        import json
        
        with tempfile.TemporaryDirectory() as tmpdir:
            results = [
                CycleResult(
                    cycle=1,
                    load_time_ms=10,
                    play_time_ms=5,
                    free_time_ms=1,
                    total_time_ms=16,
                    model_key="soakA",
                    lifetime_ms=10,
                    num_voices=1,
                    errors=[],
                    has_nan=False,
                ),
                CycleResult(
                    cycle=2,
                    load_time_ms=12,
                    play_time_ms=6,
                    free_time_ms=2,
                    total_time_ms=20,
                    model_key="soakB",
                    lifetime_ms=20,
                    num_voices=1,
                    errors=[],
                    has_nan=False,
                ),
            ]
            
            result = SoakTestResult(
                total_cycles=2,
                passed_cycles=2,
                failed_cycles=0,
                min_cycle_time_ms=16,
                max_cycle_time_ms=20,
                avg_cycle_time_ms=18,
                total_time_s=0.036,
                max_cpu=0,
                results=results,
                errors=[],
                final_state={"model_loaded": False, "errors_count": 0},
            )
            
            # Save results
            from soak_crash import save_results
            save_results(result, Path(tmpdir))
            
            # Verify files exist
            assert (Path(tmpdir) / "summary.txt").exists()
            assert (Path(tmpdir) / "results.json").exists()
            
            # Verify JSON content
            with open(Path(tmpdir) / "results.json") as f:
                data = json.load(f)
            
            assert data["total_cycles"] == 2
            assert data["passed_cycles"] == 2
            assert len(data["cycles"]) == 2
    
    def test_dropout_test_results_save(self):
        """Test that dropout test results can be saved."""
        from soak_dropout import SoakDropoutTest, CycleResult, SoakTestResult, DropOutRecord
        import json
        
        with tempfile.TemporaryDirectory() as tmpdir:
            results = [
                CycleResult(
                    start_s=0,
                    end_s=30,
                    duration_s=30,
                    dropouts=[],
                    samples_processed=1440000,
                    avg_cpu=20,
                    peak_cpu=30,
                    errors=[],
                ),
                CycleResult(
                    start_s=30,
                    end_s=60,
                    duration_s=30,
                    dropouts=[],
                    samples_processed=1440000,
                    avg_cpu=25,
                    peak_cpu=35,
                    errors=[],
                ),
            ]
            
            result = SoakTestResult(
                total_duration_s=60,
                actual_duration_s=60,
                num_segments=2,
                total_dropouts=0,
                dropouts_by_severity={},
                results=results,
                errors=[],
                final_state={"model_loaded": False, "errors_count": 0},
            )
            
            # Save results
            from soak_dropout import save_results
            save_results(result, Path(tmpdir))
            
            # Verify files exist
            assert (Path(tmpdir) / "summary.txt").exists()
            assert (Path(tmpdir) / "results.json").exists()
            
            # Verify JSON content
            with open(Path(tmpdir) / "results.json") as f:
                data = json.load(f)
            
            assert data["total_duration_s"] == 60
            assert data["num_segments"] == 2
            assert len(data["segments"]) == 2


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
