# ForestPad Unverified Tests

This directory contains test files that were moved out of active pytest discovery due to validation concerns.

## Original Crash Test Failure

The original integration's crash test (test_forestpad_crash.py) failed during initial validation. The test attempted to verify 200 consecutive play/free cycles of the forestPad TorchScript model in nn.ar without crashes, NaNs, or memory leaks.

## Separate fd7675f Revision

A separate revision (fd7675f) was created to address the crash test. This revision reported 155 passing cycles out of 200 before hitting a 603.85-second timeout. Its recorded RMS values were zero, and silence was explicitly accepted. These results do not establish that the model produced audible output or that the intended live signal path worked.

## Offline PyTorch Dropout Test Limitations

The test_forestpad_dropout.py file performs an offline PyTorch inference test using `torch.jit.load()` and direct tensor operations. This is fundamentally different from:

1. **Real nn.ar validation**: The offline test does not exercise the nn.ar SuperCollider extension, which is the actual runtime environment for live use. The nn.ar extension uses `NN(\key, \forward).ar()` UGens within SynthDefs, with specific buffer size requirements, warmup periods, and real-time audio server constraints that cannot be validated through pure PyTorch inference.

2. **Ten-minute wall-clock test**: The dropout test uses extrapolation from shorter runs and does not perform a genuine ten-minute continuous wall-clock test with actual audio output monitoring.

## Proposed Real nn.ar Validation

To properly validate forestPad for live nn.ar use, the following conditions should be met:

1. **Real-time audio server test**: Run the model through scsynth with nn.ar extension loaded, using actual `NN.load()` and `NN(\fp, \forward).ar()` calls within SynthDefs.

2. **Audible output verification**: Capture and analyze actual audio output from RecordBuf.ar, verifying:
   - RMS above silence threshold (e.g., > -80 dBFS)
   - No NaN or Inf values in the audio buffer
   - Plausible output under a validated, non-silent control fixture

3. **Sustained operation**: Run for the full intended duration (e.g., 10 minutes) without:
   - Audio dropouts (gaps > 10ms)
   - CPU overload exceeding real-time thresholds
   - Memory growth indicating leaks

4. **Play/free cycle stability**: Verify that repeated model load/play/free cycles do not accumulate state or degrade performance.

5. **Buffer size compliance**: Verify buffer sizes against the exported model and installed nn.ar requirements.

## Current Status

These tests are archived as unverified. They provide a testing framework structure but have not demonstrated successful real-time nn.ar operation with audible output validation.

**This remediation does not claim implementation complete.** The tests are moved out of active discovery pending proper validation against the conditions above.
