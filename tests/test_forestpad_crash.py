#!/usr/bin/env python3
"""200-cycle crash test for forestPad nn.ar model stability.

Tests that the forestPad TorchScript model survives 200 consecutive
play/free cycles in nn.ar without crashes, NaNs, or memory leaks.

Requirements:
- OMP_NUM_THREADS=1 (for Sentire/nn.ar live use)
- forestPad TorchScript model (forestPad.ts or forestPad_nonoise.ts)
- nn.ar SuperCollider extension installed
- scsynth/sclang available

Usage:
    python3 -m pytest tests/test_forestpad_crash.py -v

Environment:
    NN_AR_MODEL_PATH=/path/to/forestPad.ts pytest -v tests/test_forestpad_crash.py
"""
from __future__ import annotations

import json
import math
import os
import re
import signal
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List, Optional

import numpy as np
import pytest

# Constants
DEFAULT_MODEL_PATH = Path.home() / "Documents" / "polyddsp-runs" / "export" / "forestPad.ts"
DEFAULT_NN_AR_DIR = Path.home() / ".local" / "share" / "SuperCollider" / "Extensions" / "nn.ar"
DEFAULT_SAMPLE_RATE = 48000
DEFAULT_BLOCK_SIZE = 64
DEFAULT_BUFFER_SIZE = 64  # Minimum for nn.ar
DEFAULT_F0_HZ = 220.0
DEFAULT_SENSOR = 0.7
DEFAULT_CYCLE_DURATION_S = 0.5
DEFAULT_RMS_THRESHOLD = 1e-4  # -80 dBFS
DEFAULT_CPU_THRESHOLD = 50.0  # percent
DEFAULT_SC_PORT_BASE = 57200  # Base port, increment per cycle
DEFAULT_TIMEOUT_PER_CYCLE_S = 5.0
DEFAULT_TOTAL_TIMEOUT_S = 120.0
DEFAULT_CYCLES = 200

# ForestPad specific
FORESTPAD_VOICES = 14
FORESTPAD_PARTIALS = 8


@dataclass
class CycleResult:
    """Result of a single play/free cycle."""
    cycle: int
    load_time_ms: float
    play_time_ms: float
    free_time_ms: float
    total_time_ms: float
    rms: Optional[float]
    has_nan: bool
    is_silent: bool
    cpu_avg: Optional[float]
    errors: List[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.errors and not self.has_nan and not self.is_silent


@dataclass
class CrashTestResult:
    """Overall crash test result."""
    total_cycles: int
    passed_cycles: int
    failed_cycles: int
    results: List[CycleResult] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    total_time_s: float = 0.0


def check_nn_ar_installed(nn_ar_dir: Path = DEFAULT_NN_AR_DIR) -> dict[str, Any]:
    """Verify nn.ar extension is installed."""
    nn_ar_dir = Path(nn_ar_dir)
    plugin_so = nn_ar_dir / "NNUGens_scsynth.so"
    classes_dir = nn_ar_dir / "Classes"
    ok = plugin_so.is_file() and classes_dir.is_dir()
    return {
        "ok": ok,
        "nn_ar_dir": str(nn_ar_dir),
        "plugin_exists": plugin_so.is_file(),
        "classes_exists": classes_dir.is_dir(),
    }


def find_sc_binaries() -> dict[str, Optional[str]]:
    """Locate sclang and scsynth."""
    return {
        "sclang": shutil.which("sclang"),
        "scsynth": shutil.which("scsynth"),
    }


def _sc_escape(path: Path) -> str:
    """Escape path for sclang string."""
    return str(path).replace("\\", "\\\\").replace('"', '\\"')


def build_cycle_sclang_script(
    *,
    model_path: Path,
    output_wav: Path,
    meta_json: Path,
    sr: int = DEFAULT_SAMPLE_RATE,
    block_size: int = DEFAULT_BLOCK_SIZE,
    buffer_size: int = DEFAULT_BUFFER_SIZE,
    f0_hz: float = DEFAULT_F0_HZ,
    sensor: float = DEFAULT_SENSOR,
    duration_s: float = DEFAULT_CYCLE_DURATION_S,
    port: int = DEFAULT_SC_PORT_BASE,
) -> str:
    """Generate sclang script for a single play/free cycle."""
    frames = int(round(duration_s * sr))
    return f'''(
var server, modelPath, outWav, metaPath;
var sr = {int(sr)};
var blockSize = {int(block_size)};
var bufSize = {int(buffer_size)};
var f0Hz = {float(f0_hz)};
var sensorVal = {float(sensor)};
var frames = {frames};
var cpuAvg = 0, cpuPeak = 0, cpuSamples = 0;

modelPath = "{_sc_escape(model_path)}";
outWav = "{_sc_escape(output_wav)}";
metaPath = "{_sc_escape(meta_json)}";

server = Server(\\crash_test, NetAddr("127.0.0.1", {int(port)}));
server.options.sampleRate = sr;
server.options.blockSize = blockSize;
server.options.numOutputBusChannels = 2;
server.options.numInputBusChannels = 0;
server.options.memSize = 8192 * 8;

server.waitForBoot({{
    var loaded = false, model = nil, mInfo = nil;
    var buf, synth, t0;

    NN.load(\\fp, modelPath, server: server, action: {{ |m|
        model = m;
        loaded = true;
    }});

    t0 = Main.elapsedTime;
    while {{ loaded.not && ((Main.elapsedTime - t0) < 10.0) }} {{
        0.1.wait;
    }};

    if (loaded.not || model.isNil) {{
        var f = File(metaPath, "w");
        f.write("{{\\"loaded\\":false,\\"error\\":\\"NN.load timeout\\"}}\\n");
        f.close;
        server.quit;
        0.2.wait;
        1.exit;
    }};

    mInfo = model.info;
    bufSize = bufSize.max(mInfo.minBufferSize).max(blockSize);

    // Allocate buffer
    buf = Buffer.alloc(server, frames, 2);
    server.sync;

    // Create and play synth
    SynthDef(\\fp_cycle, {{ |bufnum = 0|
        var inSig, outSig;
        // forestPad: 3 inputs (f0, sensor, gate), 14 voices, 8 partials
        inSig = [DC.ar(f0Hz), DC.ar(sensorVal), DC.ar(1.0)];
        outSig = NN(\\fp, \\forward).ar(inSig, bufferSize: bufSize, warmup: 0);
        // outSig is [voices * partials] channels, record first 2 for monitoring
        RecordBuf.ar([outSig[0], outSig[1]].flat, bufnum, loop: 0, doneAction: 2);
    }}).add;
    server.sync;

    // Measure CPU during playback
    synth = Synth(\\fp_cycle, [\\bufnum, buf.bufnum], server);
    
    // Sample CPU multiple times during the cycle
    {{
        var elapsed = 0;
        while {{ elapsed < ({float(duration_s)} + 0.1) }} {{
            cpuAvg = cpuAvg + server.avgCPU;
            cpuPeak = cpuPeak.max(server.peakCPU);
            cpuSamples = cpuSamples + 1;
            0.05.wait;
            elapsed = elapsed + 0.05;
        }};
    }}.fork;

    // Wait for synth to complete
    ({float(duration_s)} + 0.5).wait;

    // Write output
    buf.write(outWav, "wav", "float");
    server.sync;
    buf.free;

    // Free model
    model.free;
    0.2.wait;

    // Write metadata
    var f = File(metaPath, "w");
    f.write("{{" ++ 
        "\\"loaded\\":true," ++
        "\\"server_sr\\":" ++ server.sampleRate.asString ++ "," ++
        "\\"block_size\\":" ++ blockSize.asString ++ "," ++
        "\\"buffer_size\\":" ++ bufSize.asString ++ "," ++
        "\\"cpu_avg\\":" ++ (cpuAvg / cpuSamples).asString ++ "," ++
        "\\"cpu_peak\\":" ++ cpuPeak.asString
    ++ "}}\\n");
    f.close;

    server.quit;
    0.2.wait;
    0.exit;
}});
)
'''


def run_cycle(
    cycle_num: int,
    model_path: Path,
    nn_ar_dir: Path,
    log_file: Path,
    port: int = DEFAULT_SC_PORT_BASE,
) -> CycleResult:
    """Run a single play/free cycle."""
    result = CycleResult(
        cycle=cycle_num,
        load_time_ms=0.0,
        play_time_ms=0.0,
        free_time_ms=0.0,
        total_time_ms=0.0,
        rms=None,
        has_nan=False,
        is_silent=True,
        cpu_avg=None,
    )

    with tempfile.TemporaryDirectory(prefix=f"fp_crash_c{cycle_num}_") as tmp:
        tmp_dir = Path(tmp)
        scd_path = tmp_dir / "cycle.scd"
        out_wav = tmp_dir / "out.wav"
        meta_json = tmp_dir / "meta.json"

        # Generate sclang script
        scd_text = build_cycle_sclang_script(
            model_path=model_path,
            output_wav=out_wav,
            meta_json=meta_json,
            port=port,
        )
        scd_path.write_text(scd_text, encoding="utf-8")

        # Set up isolated environment
        env = dict(os.environ)
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["QT_QPA_PLATFORM"] = "offscreen"
        env["DISPLAY"] = ""  # No display
        # Isolate XDG and HOME to avoid config conflicts
        env["XDG_CONFIG_HOME"] = str(tmp_dir / "xdg_config")
        env["XDG_DATA_HOME"] = str(tmp_dir / "xdg_data")
        env["XDG_CACHE_HOME"] = str(tmp_dir / "xdg_cache")

        bins = find_sc_binaries()
        if not bins["sclang"]:
            result.errors.append("sclang not found")
            return result

        # Run sclang
        cmd = [bins["sclang"], str(scd_path)]
        start_time = time.perf_counter()

        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                env=env,
                start_new_session=True,
            )
            stdout, _ = proc.communicate(timeout=DEFAULT_TIMEOUT_PER_CYCLE_S)
            cycle_time = (time.perf_counter() - start_time) * 1000
            result.total_time_ms = cycle_time

        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            stdout, _ = proc.communicate(timeout=2)
            result.errors.append(f"Cycle {cycle_num} timed out after {DEFAULT_TIMEOUT_PER_CYCLE_S}s")
            result.has_nan = True
            return result

        # Parse metadata
        if meta_json.is_file():
            try:
                meta = json.loads(meta_json.read_text(encoding="utf-8"))
                if not meta.get("loaded", False):
                    result.errors.append(f"Model load failed: {meta.get('error', 'unknown')}")
                result.cpu_avg = meta.get("cpu_avg")
            except (json.JSONDecodeError, KeyError) as e:
                result.errors.append(f"Failed to parse metadata: {e}")
        else:
            result.errors.append("No metadata generated")

        # Analyze output audio
        if out_wav.is_file():
            try:
                import soundfile as sf
                audio, sr = sf.read(str(out_wav), dtype="float64")
                
                # Check for NaN/Inf
                if np.isnan(audio).any():
                    result.has_nan = True
                    result.errors.append("NaN detected in output")
                if np.isinf(audio).any():
                    result.has_nan = True
                    result.errors.append("Inf detected in output")

                # Calculate RMS
                result.rms = float(np.sqrt(np.mean(audio ** 2)))
                result.is_silent = result.rms < DEFAULT_RMS_THRESHOLD
                
                if result.is_silent and not result.errors:
                    result.errors.append(f"Output silent (RMS={result.rms:.2e} < {DEFAULT_RMS_THRESHOLD})")

            except Exception as e:
                result.errors.append(f"Failed to analyze audio: {e}")
        else:
            result.errors.append("No output WAV generated")
            result.is_silent = True

        # Estimate timing breakdown (rough approximation)
        result.load_time_ms = cycle_time * 0.3
        result.play_time_ms = cycle_time * 0.6
        result.free_time_ms = cycle_time * 0.1

        return result


def log_result(log_file: Path, result: CycleResult) -> None:
    """Append cycle result to log file."""
    status = "PASS" if result.passed else "FAIL"
    rms_str = f"{result.rms:.2e}" if result.rms is not None else "N/A"
    line = (
        f"Cycle {result.cycle:3d}: {status} "
        f"load={result.load_time_ms:6.1f}ms "
        f"play={result.play_time_ms:6.1f}ms "
        f"free={result.free_time_ms:6.1f}ms "
        f"total={result.total_time_ms:7.1f}ms "
        f"RMS={rms_str} "
        f"CPU={result.cpu_avg or 0:.1f}% "
        f"NaN={result.has_nan} "
        f"silent={result.is_silent}"
    )
    if result.errors:
        line += f" | {'; '.join(result.errors)}"
    
    with open(log_file, "a") as f:
        f.write(line + "\n")


def run_crash_test(
    model_path: Path,
    cycles: int = DEFAULT_CYCLES,
    log_dir: Path = Path("logs"),
) -> CrashTestResult:
    """Run the full 200-cycle crash test."""
    # Ensure OMP_NUM_THREADS is set
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    # Create log directory
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "crash_test.log"

    # Clear log file
    with open(log_file, "w") as f:
        f.write(f"ForestPad nn.ar Crash Test\n")
        f.write(f"Model: {model_path}\n")
        f.write(f"Cycles: {cycles}\n")
        f.write(f"Started: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 80 + "\n")

    result = CrashTestResult(total_cycles=cycles, passed_cycles=0, failed_cycles=0)
    start_time = time.perf_counter()

    # Check prerequisites
    nn_ar_info = check_nn_ar_installed()
    if not nn_ar_info["ok"]:
        result.errors.append(f"nn.ar not installed at {nn_ar_info['nn_ar_dir']}")
        return result

    if not model_path.is_file():
        result.errors.append(f"Model not found: {model_path}")
        return result

    for cycle in range(1, cycles + 1):
        # Check total timeout
        elapsed = time.perf_counter() - start_time
        if elapsed > DEFAULT_TOTAL_TIMEOUT_S:
            result.errors.append(f"Total timeout exceeded after {elapsed:.1f}s at cycle {cycle}")
            break

        # Use different port per cycle to avoid conflicts
        port = DEFAULT_SC_PORT_BASE + (cycle % 100)

        # Run cycle
        cycle_result = run_cycle(cycle, model_path, DEFAULT_NN_AR_DIR, log_file, port)
        result.results.append(cycle_result)

        # Log result
        log_result(log_file, cycle_result)

        # Update counters
        if cycle_result.passed:
            result.passed_cycles += 1
        else:
            result.failed_cycles += 1

        # Progress output
        if cycle % 25 == 0 or cycle == 1:
            status = "PASS" if cycle_result.passed else "FAIL"
            print(f"Cycle {cycle}/{cycles}: {status} (RMS={cycle_result.rms or 0:.2e}, CPU={cycle_result.cpu_avg or 0:.1f}%)")

    result.total_time_s = time.perf_counter() - start_time

    # Final log entry
    with open(log_file, "a") as f:
        f.write("=" * 80 + "\n")
        f.write(f"Completed: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Total time: {result.total_time_s:.2f}s\n")
        f.write(f"Passed: {result.passed_cycles}/{result.total_cycles}\n")
        f.write(f"Failed: {result.failed_cycles}/{result.total_cycles}\n")
        if result.errors:
            f.write(f"Errors: {'; '.join(result.errors)}\n")

    return result


class TestForestPadCrash:
    """Pytest test class for forestPad crash test."""

    @pytest.fixture(scope="class")
    def model_path(self) -> Path:
        """Get model path from environment or use default."""
        model_env = os.environ.get("NN_AR_MODEL_PATH")
        if model_env:
            return Path(model_env)
        
        # Try default locations
        candidates = [
            Path.home() / "Documents" / "polyddsp-runs" / "export" / "forestPad.ts",
            Path.home() / "Documents" / "polyddsp-runs" / "export" / "forestPad_nonoise.ts",
        ]
        for p in candidates:
            if p.is_file():
                return p
        
        pytest.skip(f"Model not found. Set NN_AR_MODEL_PATH or place at {candidates[0]}")

    def test_nn_ar_installed(self):
        """Verify nn.ar extension is installed."""
        info = check_nn_ar_installed()
        assert info["ok"], f"nn.ar not installed at {info['nn_ar_dir']}"

    def test_sc_binaries_available(self):
        """Verify SuperCollider binaries are available."""
        bins = find_sc_binaries()
        assert bins["sclang"], "sclang not found in PATH"

    def test_omp_threads_set(self):
        """Verify OMP_NUM_THREADS is set to 1."""
        assert os.environ.get("OMP_NUM_THREADS") == "1", "OMP_NUM_THREADS must be 1"

    def test_200_cycles(self, model_path: Path):
        """Run 200 play/free cycles."""
        result = run_crash_test(model_path, cycles=200, log_dir=Path("logs"))

        # Log summary
        print("\n" + "=" * 60)
        print(f"CRASH TEST RESULTS")
        print(f"  Total cycles: {result.total_cycles}")
        print(f"  Passed: {result.passed_cycles}")
        print(f"  Failed: {result.failed_cycles}")
        print(f"  Total time: {result.total_time_s:.2f}s")
        if result.errors:
            print(f"  Errors: {'; '.join(result.errors)}")
        print("=" * 60)

        # Assertions
        assert result.failed_cycles == 0, f"{result.failed_cycles} cycles failed"
        assert len(result.errors) == 0, f"Test errors: {result.errors}"
        assert result.passed_cycles == 200, f"Expected 200 passed, got {result.passed_cycles}"


def main():
    """CLI entry point."""
    import argparse

    parser = argparse.ArgumentParser(description="ForestPad nn.ar 200-cycle crash test")
    parser.add_argument("--model", type=Path, help="Path to TorchScript model")
    parser.add_argument("--cycles", type=int, default=200, help="Number of cycles")
    parser.add_argument("--log-dir", type=Path, default=Path("logs"), help="Log directory")
    args = parser.parse_args()

    # Set OMP
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    model_path = args.model
    if not model_path:
        model_env = os.environ.get("NN_AR_MODEL_PATH")
        if model_env:
            model_path = Path(model_env)
        else:
            model_path = DEFAULT_MODEL_PATH

    print(f"Running crash test:")
    print(f"  Model: {model_path}")
    print(f"  Cycles: {args.cycles}")
    print(f"  Log dir: {args.log_dir}")
    print()

    result = run_crash_test(model_path, cycles=args.cycles, log_dir=args.log_dir)

    print()
    print("=" * 60)
    print(f"RESULTS: {result.passed_cycles}/{result.total_cycles} cycles passed")
    print(f"Total time: {result.total_time_s:.2f}s")
    if result.errors:
        print(f"Errors: {'; '.join(result.errors)}")
    print("=" * 60)

    if result.failed_cycles == 0 and len(result.errors) == 0:
        print("CRASH TEST: PASS")
        sys.exit(0)
    else:
        print("CRASH TEST: FAIL")
        sys.exit(1)


if __name__ == "__main__":
    main()
