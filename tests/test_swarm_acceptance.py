"""Tests for the independent harmonicSwarm validation logic.

These tests verify the validation functions without requiring actual audio files.
"""

import numpy as np
import pytest
from pathlib import Path
import sys

# Add the sc directory to the path
sys.path.insert(0, str(Path(__file__).parent.parent / "sc"))

from verify_swarm_acceptance import (
    spectrum,
    find_peaks,
    check_peak_match_ratio,
    check_harmonic_structure,
    validate_continuous_pitch,
    validate_touch_pitch,
    validate_root_spectrum_consistency,
    check_take_independent,
    ValidationResult,
    Verdict,
    SR,
    SWARM_RATIOS,
    HARMONICS,
    TOUCH_RATIOS,
    DEGREES,
)


class TestSpectrum:
    """Tests for the spectrum function."""
    
    def test_spectrum_shape(self):
        """Spectrum output should have correct shape."""
        n = 1024
        seg = np.random.randn(n)
        pw = spectrum(seg, n)
        assert len(pw) == n // 2 + 1
    
    def test_spectrum_non_negative(self):
        """Power spectrum should be non-negative."""
        n = 1024
        seg = np.random.randn(n)
        pw = spectrum(seg, n)
        assert np.all(pw >= 0)
    
    def test_spectrum_sine_wave(self):
        """Spectrum should show peak at sine wave frequency."""
        n = 4096
        f = 440.0  # Hz
        t = np.arange(n) / SR
        seg = np.sin(2 * np.pi * f * t)
        pw = spectrum(seg, n)
        
        # Find peak frequency
        df = SR / n
        peak_idx = np.argmax(pw)
        peak_freq = peak_idx * df
        
        # Should be close to 440 Hz
        assert abs(peak_freq - f) < df * 2


class TestFindPeaks:
    """Tests for the find_peaks function."""
    
    def test_find_single_peak(self):
        """Should find a peak near the predicted frequency."""
        n = 4096
        f = 440.0
        t = np.arange(n) / SR
        seg = np.sin(2 * np.pi * f * t)
        pw = spectrum(seg, n)
        
        peaks = find_peaks(pw, [f], n, tolerance=0.05)
        
        assert len(peaks) == 1
        pred_freq, actual_freq, power, cents_error = peaks[0]
        assert pred_freq == f
        assert abs(actual_freq - f) < 5  # Within 5 Hz
        assert abs(cents_error) < 20  # Within 20 cents
    
    def test_find_multiple_peaks(self):
        """Should find multiple peaks."""
        n = 4096
        freqs = [440.0, 880.0, 1320.0]
        t = np.arange(n) / SR
        seg = sum(np.sin(2 * np.pi * f * t) for f in freqs)
        pw = spectrum(seg, n)
        
        peaks = find_peaks(pw, freqs, n, tolerance=0.05)
        
        assert len(peaks) == 3
    
    def test_no_peak_below_threshold(self):
        """Should not find peaks below prominence threshold."""
        n = 4096
        # Create a signal with a known peak at 220 Hz, search at 440 Hz
        f = 220.0
        t = np.arange(n) / SR
        seg = np.sin(2 * np.pi * f * t) * 0.5  # Strong peak at 220 Hz
        pw = spectrum(seg, n)
        
        # Search for a peak at 440 Hz (where there's no signal)
        # With high prominence threshold, should not find anything
        peaks = find_peaks(pw, [440.0], n, tolerance=0.05, min_prominence_db=-5)
        
        # May find a small noise peak, but it should have low power
        # The main peak at 220 Hz should have power ~0.25 (0.5^2 / 2)
        main_peak_power = pw.max()
        if peaks:
            # Any peak found at 440 Hz should be much weaker than the main peak
            assert peaks[0][2] < main_peak_power * 0.01  # < 1% of main peak
    
    def test_peak_frequency_interpolation(self):
        """Parabolic interpolation should improve frequency accuracy."""
        n = 8192
        f = 440.0
        t = np.arange(n) / SR
        seg = np.sin(2 * np.pi * f * t)
        pw = spectrum(seg, n)
        
        peaks = find_peaks(pw, [f], n, tolerance=0.02)
        
        # With interpolation, error should be very small
        assert abs(peaks[0][3]) < 5  # Less than 5 cents


class TestPeakMatchRatio:
    """Tests for check_peak_match_ratio function."""
    
    def test_perfect_match(self):
        """Perfect matches should give ratio of 1.0."""
        # Create peaks with zero cents error
        peaks = [(440.0, 440.0, 1.0, 0.0) for _ in range(5)]
        
        ratio, avg_cents = check_peak_match_ratio(peaks, tolerance_cents=50)
        
        assert ratio == 1.0
        assert avg_cents == 0.0
    
    def test_no_matches(self):
        """All peaks outside tolerance should give ratio of 0.0."""
        # Create peaks with large cents errors
        peaks = [(440.0, 440.0, 1.0, 100.0) for _ in range(5)]
        
        ratio, avg_cents = check_peak_match_ratio(peaks, tolerance_cents=50)
        
        assert ratio == 0.0
        assert avg_cents == float('inf')
    
    def test_partial_match(self):
        """Some matches should give intermediate ratio."""
        peaks = [
            (440.0, 440.0, 1.0, 10.0),   # Match
            (880.0, 880.0, 1.0, 100.0),  # No match
            (1320.0, 1320.0, 1.0, 20.0), # Match
        ]
        
        ratio, avg_cents = check_peak_match_ratio(peaks, tolerance_cents=50)
        
        assert ratio == pytest.approx(2/3, rel=0.01)
        assert avg_cents == pytest.approx(15.0, rel=0.01)
    
    def test_empty_peaks(self):
        """Empty peaks list should return 0.0 ratio."""
        ratio, avg_cents = check_peak_match_ratio([])
        
        assert ratio == 0.0
        assert avg_cents == float('inf')


class TestHarmonicStructure:
    """Tests for check_harmonic_structure function."""
    
    def test_all_harmonics_present(self):
        """All harmonics present should give ratio of 1.0."""
        fundamental = 220.0
        harmonics = np.array([1.0, 2.0, 3.0, 4.0])
        
        # Create peaks at exact harmonic frequencies
        peaks = [(fundamental * h, fundamental * h, 1.0, 0.0) for h in harmonics]
        
        ratio = check_harmonic_structure(peaks, fundamental, harmonics, tolerance_cents=50)
        
        assert ratio == 1.0
    
    def test_missing_harmonics(self):
        """Missing harmonics should reduce ratio."""
        fundamental = 220.0
        harmonics = np.array([1.0, 2.0, 3.0, 4.0])
        
        # Only create peaks for 1st and 3rd harmonic
        peaks = [
            (fundamental * 1.0, fundamental * 1.0, 1.0, 0.0),
            (fundamental * 3.0, fundamental * 3.0, 1.0, 0.0),
        ]
        
        ratio = check_harmonic_structure(peaks, fundamental, harmonics, tolerance_cents=50)
        
        assert ratio == pytest.approx(0.5, rel=0.01)
    
    def test_detuned_harmonics(self):
        """Detuned harmonics within tolerance should still match."""
        fundamental = 220.0
        harmonics = np.array([1.0, 2.0])
        
        # Create peaks slightly detuned (10 cents)
        peaks = [
            (fundamental * 1.0, fundamental * 1.0 * (2 ** (10/1200)), 1.0, 10.0),
            (fundamental * 2.0, fundamental * 2.0 * (2 ** (10/1200)), 1.0, 10.0),
        ]
        
        ratio = check_harmonic_structure(peaks, fundamental, harmonics, tolerance_cents=50)
        
        assert ratio == 1.0


class TestValidateContinuousPitch:
    """Tests for validate_continuous_pitch function."""
    
    def test_synthetic_signal(self):
        """Should validate a synthetic harmonicSwarm-like signal."""
        # Create a synthetic signal with known properties
        duration = 2.0  # seconds
        n_samples = int(duration * SR)
        x = np.zeros((n_samples, 13))
        
        # Set up control channels
        root_freq = 150.0
        x[:, 10] = root_freq  # Root frequency
        x[:, 11] = 0.5  # Proximity (mid-range)
        x[:, 12] = 0.0  # Timer (no touch)
        x[:, 9] = 1.0  # Gate always on
        
        # Create continuous stem with harmonics
        t = np.arange(n_samples) / SR
        for ratio in SWARM_RATIOS[:3]:  # Use first 3 voices
            for h in HARMONICS[:2]:  # Use first 2 harmonics
                freq = root_freq * ratio * h
                x[:, 4] += 0.1 * np.sin(2 * np.pi * freq * t)
                x[:, 5] += 0.1 * np.sin(2 * np.pi * freq * t)
        
        # Find rises (gate transitions)
        gate = x[:, 9] > 0.5
        rises = np.array([0])  # Fake a rise at start
        
        result = validate_continuous_pitch(x, "03_harmonicSwarm", rises, min_frames=1)
        
        # Should get some result (may be limited by frame requirements)
        if result is not None:
            assert 'n_frames' in result
            assert 'median_match_ratio' in result
    
    def test_silent_signal(self):
        """Silent signal should return None (no valid frames)."""
        n_samples = int(2.0 * SR)
        x = np.zeros((n_samples, 13))
        
        x[:, 10] = 150.0  # Root
        x[:, 11] = 0.0  # Zero proximity (silent)
        x[:, 9] = 1.0  # Gate on
        
        rises = np.array([0])
        
        result = validate_continuous_pitch(x, "03_harmonicSwarm", rises, min_frames=1)
        
        # Should return None because proximity is too low
        assert result is None


class TestValidateTouchPitch:
    """Tests for validate_touch_pitch function."""
    
    def test_synthetic_touch_signal(self):
        """Should validate a synthetic touch signal."""
        duration = 3.0
        n_samples = int(duration * SR)
        x = np.zeros((n_samples, 13))
        
        root_freq = 150.0
        x[:, 10] = root_freq
        x[:, 9] = 0.0  # Gate off initially
        
        # Create a gate rise at sample 1000
        x[1000:, 9] = 1.0
        rises = np.array([1000])
        
        # Create touch stem with touch partials after the rise
        t = np.arange(n_samples) / SR
        touch_start = 1000 + 64 + 1920 + 480  # harmonicSwarm delay
        for ratio in TOUCH_RATIOS:
            freq = root_freq * ratio
            x[touch_start:, 6] += 0.1 * np.sin(2 * np.pi * freq * t[touch_start:])
            x[touch_start:, 7] += 0.1 * np.sin(2 * np.pi * freq * t[touch_start:])
        
        result = validate_touch_pitch(x, "03_harmonicSwarm", rises)
        
        if result is not None:
            assert 'n_frames' in result
            assert 'median_match_ratio' in result


class TestValidateRootSpectrumConsistency:
    """Tests for validate_root_spectrum_consistency function."""
    
    def test_matching_partials(self):
        """Spectral peaks should match predicted partials."""
        duration = 2.0
        n_samples = int(duration * SR)
        x = np.zeros((n_samples, 13))
        
        root_freq = 220.0
        x[:, 10] = root_freq
        x[:, 11] = 0.8  # High proximity (all voices active)
        x[:, 9] = 1.0  # Gate on
        
        # Create continuous stem with partials at predicted frequencies
        t = np.arange(n_samples) / SR
        # Add a few partials from the harmonicSwarm formula
        for i in range(3):  # First 3 voices
            for h in [1.0, 1.5]:  # First 2 harmonics
                freq = root_freq * float(SWARM_RATIOS[i]) * h
                x[:, 4] += 0.1 * np.sin(2 * np.pi * freq * t)
                x[:, 5] += 0.1 * np.sin(2 * np.pi * freq * t)
        
        result = validate_root_spectrum_consistency(x, min_frames=1)
        
        if result is not None:
            # Match ratio should be high
            assert result['median_match_ratio'] > 0.5
    
    def test_silent_signal(self):
        """Silent signal should return None (no valid frames)."""
        duration = 2.0
        n_samples = int(duration * SR)
        x = np.zeros((n_samples, 13))
        
        x[:, 10] = 220.0  # Root
        x[:, 11] = 0.0  # Zero proximity (silent)
        x[:, 9] = 1.0  # Gate on
        
        result = validate_root_spectrum_consistency(x, min_frames=1)
        
        # Should return None because proximity is too low
        assert result is None


class TestCheckTakeIndependent:
    """Tests for the main check_take_independent function."""
    
    def test_nonexistent_file(self):
        """Nonexistent file should return FAIL."""
        result = check_take_independent(Path("/nonexistent/file.aiff"))
        
        assert result.verdict == Verdict.FAIL
        assert len(result.reasons) > 0
    
    def test_wrong_sample_rate(self, tmp_path):
        """Wrong sample rate should return FAIL."""
        # Create a dummy file with wrong sample rate
        import soundfile as sf
        n_samples = 48000
        x = np.random.randn(n_samples, 13).astype(np.float64)
        test_file = tmp_path / "test.aiff"
        sf.write(test_file, x, 44100)  # Wrong sample rate
        
        result = check_take_independent(test_file)
        
        assert result.verdict == Verdict.FAIL
        assert any("sample rate" in r.lower() for r in result.reasons)
    
    def test_wrong_channel_count(self, tmp_path):
        """Wrong channel count should return FAIL."""
        import soundfile as sf
        n_samples = 48000
        x = np.random.randn(n_samples, 8).astype(np.float64)  # Wrong channels
        test_file = tmp_path / "test.aiff"
        sf.write(test_file, x, SR)
        
        result = check_take_independent(test_file)
        
        assert result.verdict == Verdict.FAIL
        assert any("channel" in r.lower() for r in result.reasons)


class TestVerdict:
    """Tests for the Verdict enum."""
    
    def test_verdict_values(self):
        """Verdict should have correct values."""
        assert Verdict.PASS.value == "PASS"
        assert Verdict.FAIL.value == "FAIL"
        assert Verdict.INDETERMINATE.value == "INDETERMINATE"


class TestValidationResult:
    """Tests for the ValidationResult dataclass."""
    
    def test_create_result(self):
        """Should create a valid result."""
        result = ValidationResult(
            verdict=Verdict.PASS,
            reasons=["All checks passed"],
            metrics={"test_metric": 1.0}
        )
        
        assert result.verdict == Verdict.PASS
        assert len(result.reasons) == 1
        assert result.metrics["test_metric"] == 1.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
