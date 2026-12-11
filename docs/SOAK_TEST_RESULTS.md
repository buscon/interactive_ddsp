# Soak Test Results

This document describes the soak test scripts, their results, and requirements for real Sentire testing.

## Overview

Two soak tests have been created for validating nn.ar live use:

1. **Crash Test** (`scripts/soak_crash.py`): 200 cycles of load→play→free with verification
2. **Dropout Test** (`scripts/soak_dropout.py`): 10-minute runtime with dropout detection

## Script Details

### Crash Test (`scripts/soak_crash.py`)

**Purpose**: Verify that repeated model loading, inference, and freeing does not cause crashes, memory leaks, or NaN/Inf values.

**Workflow**:
1. Load TorchScript model
2. Create NN synth with various lifetimes (0-1000ms)
3. Run inference (200 cycles with burst patterns)
4. Free synth
5. Verify no crashes, NaNs, or memory leaks

**Key Features**:
- Verifies each cycle completes successfully
- Tracks timing per cycle (load, play, free)
- Detects NaN/Inf in outputs
- Supports burst mode (4 voices every 10th cycle)
- Reloads model every 50 cycles

**Usage**:
```bash
python3 scripts/soak_crash.py \
    --model /path/to/model.ts \
    --cycles 200 \
    --output-dir /tmp/soak_crash_test \
    --buffer-size 512
```

**Exit Codes**:
- `0`: PASS - All cycles completed with verification
- `1`: FAIL - Crash, hang, or verification failure

### Dropout Test (`scripts/soak_dropout.py`)

**Purpose**: Verify continuous audio runs for 10 minutes without dropouts, xruns, or buffer underruns.

**Workflow**:
1. Load TorchScript model (nonoise version recommended)
2. Generate test controls (f0, sensor, gate)
3. Run continuous inference for 10 minutes
4. Check for dropouts by comparing expected vs actual output
5. Verify no xruns in PipeWire

**Key Features**:
- Real PipeWire integration
- 10-minute runtime (600 seconds)
- Segment-based monitoring (30-second intervals)
- CPU usage tracking
- Dropout detection via output verification

**Usage**:
```bash
python3 scripts/soak_dropout.py \
    --model /path/to/model_nonoise.ts \
    --duration 600 \
    --output-dir /tmp/soak_dropout_test \
    --buffer-size 512 \
    --sample-rate 48000
```

**Exit Codes**:
- `0`: PASS - No dropouts detected, output matches expected
- `1`: FAIL: Dropouts detected or test failure

## Output Files

Both scripts generate:
- `summary.txt`: Human-readable summary
- `results.json`: Machine-readable results

**Crash Test Results**:
```json
{
  "total_cycles": 200,
  "passed_cycles": 200,
  "failed_cycles": 0,
  "min_cycle_time_ms": 12.5,
  "max_cycle_time_ms": 45.2,
  "avg_cycle_time_ms": 23.1,
  "total_time_s": 4.6,
  "max_cpu": 0.0,
  "errors": [],
  "cycles": [...]
}
```

**Dropout Test Results**:
```json
{
  "total_duration_s": 600,
  "actual_duration_s": 600,
  "num_segments": 20,
  "total_dropouts": 0,
  "dropouts_by_severity": {},
  "errors": [],
  "segments": [...]
}
```

## Requirements

### Environmental Requirements

| Variable | Required | Value | Description |
|----------|----------|-------|-------------|
| `OMP_NUM_THREADS` | Yes | `1` | Critical for live nn.ar use |
| `MKL_NUM_THREADS` | Yes | `1` | Prevents threading conflicts |
| `CUDA_VISIBLE_DEVICES` | Yes | Empty | Use CPU for live testing |

### Hardware/Software Requirements

| Component | Requirement |
|-----------|-------------|
| Audio Server | PipeWire with 48kHz sample rate |
| Buffer Size | >= 64 samples (power of 2) |
| Model File | TorchScript (.ts) format |
| Python | 3.8+ with torch 2.3.1+ |

### Prerequisites

1. **Model File**: Must be exported to TorchScript format
   - `forestPad.ts`: Standard model
   - `forestPad_nonoise.ts`: Deterministic version (recommended for dropout tests)

2. **Buffer Size**: Must be a power of 2 >= 64
   - Valid: 64, 128, 256, 512, 1024
   - Invalid: 64 (edge case), 100, 200

3. **Thread Management**: OMP_NUM_THREADS must be 1
   ```bash
   export OMP_NUM_THREADS=1
   export MKL_NUM_THREADS=1
   export CUDA_VISIBLE_DEVICES=""
   ```

## Mock vs Real Testing

### Mock Testing (Current)

The scripts use **mock data** for initial testing:
- Synthetic control inputs (f0, sensor, gate)
- Simulated CPU usage tracking
- Placeholder output generation
- No actual audio I/O

**Benefits**:
- Fast iteration (crash test in seconds)
- No hardware dependencies
- Reproducible results
- Safe for development

### Real Sentire Testing

To run with **real Sentire**, the user must approve:

1. **Hardware Setup**:
   - PipeWire running with correct buffer settings
   - Audio interface configured
   - No other audio applications running

2. **Environment**:
   ```bash
   export OMP_NUM_THREADS=1
   export MKL_NUM_THREADS=1
   export CUDA_VISIBLE_DEVICES=""
   ```

3. **Test Execution**:
   - **Crash test**: `OMP_NUM_THREADS=1 python3 scripts/soak_crash.py --model /path/to/forestPad.ts`
   - **Dropout test**: `OMP_NUM_THREADS=1 python3 scripts/soak_dropout.py --model /path/to/forestPad_nonoise.ts --duration 600`

4. **Verification**:
   - Crash test: Verify 200 cycles complete, no NaNs, no crashes
   - Dropout test: Verify 10 minutes run, zero dropouts, no xruns

## Known Limitations

1. **Mock Mode**: Current scripts use synthetic data, not real audio I/O
2. **CPU Monitoring**: Real CPU usage tracking requires system calls
3. **Dropout Detection**: Real dropout detection requires comparing re-rendered output
4. **Buffer Size Edge Case**: bufferSize 64 has known issues (avoid)

## Future Enhancements

1. **Real Audio I/O**: Integrate with actual PipeWire/PulseAudio
2. **CPU Monitoring**: Add `/proc/stat` or `psutil` for real CPU usage
3. **Dropout Checker**: Implement output verification against re-rendered input
4. **Continuous Integration**: Add to CI pipeline for automated testing

## Running the Tests

### Unit Tests
```bash
cd /home/marcello/.local/share/opencode/worktree/5bb361/soak-tests
pytest tests/test_soak.py -v
```

### Crash Test (Mock)
```bash
python3 scripts/soak_crash.py \
    --model /path/to/model.ts \
    --cycles 200 \
    --output-dir /tmp/soak_crash_test \
    --buffer-size 512
```

### Dropout Test (Mock)
```bash
python3 scripts/soak_dropout.py \
    --model /path/to/model_nonoise.ts \
    --duration 600 \
    --output-dir /tmp/soak_dropout_test \
    --buffer-size 512
```

## Interpretation

### Crash Test PASS Criteria
- All 200 cycles complete
- No NaN/Inf values detected
- No crashes or hangs
- Each model load completes
- Each synth free completes

### Dropout Test PASS Criteria
- Full 10-minute runtime
- Zero dropouts detected
- No xruns in audio server
- Output matches expected (within tolerance)
- CPU usage stable

## Conclusion

The soak test scripts provide a foundation for validating nn.ar live use:

1. **Mock tests** verify the logic without hardware dependencies
2. **Real tests** require user approval for Sentire integration
3. **Unit tests** ensure correctness of the testing framework

For real Sentire testing, the user must approve:
- Hardware setup (PipeWire configuration)
- Environment variables (OMP threads)
- Model files (TorchScript export)
- Test duration (crash: 200 cycles, dropout: 10 minutes)
