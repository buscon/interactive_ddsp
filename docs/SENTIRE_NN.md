# Sentire NN DDSP Integration (`nn.ar` in Live Sentire)

This guide explains how to export a trained `SensorDDSP` checkpoint to a SuperCollider `nn.ar` TorchScript (`.ts`) archive and run it as selectable `SentireSoundEnvironment`s inside a live Sentire session (GUI or headless).

## Overview & Signal Architecture

`sc/sentire_nn.scd` loads a single exported TorchScript model via `NN.load` **before** constructing any sound environment, then registers 5 selectable `SentireSoundEnvironment`s matching the 5 trained sounds in `runs/bakeoff_ddsp_poc/stageB_v8c_b/state_final.pth`:

| SentireSoundEnvironment | `sound_id` | Training Sound | Scale / Base `f0` |
| :--- | :---: | :--- | :--- |
| `\nnCanopy` | `0` | `01_canopy` | Minor pentatonic, `110 Hz` |
| `\nnForestPad` | `1` | `02_forestPad` | Minor pentatonic, `210 Hz` |
| `\nnHarmonicSwarm` | `2` | `03_harmonicSwarm` | Minor pentatonic, `100 Hz` |
| `\nnModularPercussions` | `3` | `04_modularPercussions` | Minor pentatonic, `200 Hz` |
| `\nnMossAndMist` | `4` | `05_moss_and_mist` | Minor pentatonic, `110 Hz` |

### Signal Chain Inside Sentire

```
rawSignal -> proximityDetection -> SentireSoundEnvironment (\nn*) -> gain -> effects -> master
                │                          │
                ├─ proximity (0..1) ──────> SentireEnvelope([0, 1], \lin) ──> NN ch 0 (sensor)
                └─ touch (> 0.98) ────────> Demand(minorPentatonic) ───────> NN ch 2 (note_hz)
                                            DC(sound_id) ──────────────────> NN ch 1 (sound_id)
                                            K2A(Trig1(\t_reset + Impulse(0), ControlDur.ir)) -> NN ch 3 (reset)
                                                     │
                                            NN(\sentireNN, \forward).ar (mono, 1 instance)
                                                     │
                                            Sanitize -> LeakDC -> * nnGain -> Limiter(0.85) -> Pan2(0.0)
```

Key design properties:
- **Strictly one model instance/state**: `touchSource` is `nil` (avoiding `SentireSoundEnvironment`'s 5-voice touch proxy duplication), and `SentireSignalFlow` ends the previous environment when switching to a new one.
- **Real raw proximity**: Uses `SentireEnvelope([0, 1], \lin)` so `SentireSoundEnvironment.<<>` routes Sentire's real `proximityDetection` signal (`0..1`) linearly without the nonlinear warping applied by the procedural SC sounds.
- **Preserves Sentire musical notes & touch**: A function mapping receives `\touch.ar` from `proximityDetection.touch` and advances `Demand.ar` over each sound's minor pentatonic scale on touch transitions, feeding `note_hz` (can be toggled to fixed `f0_base` via `~sentireNN[\setUseNote].value(0)`).
- **Reset pulse (never held)**: Uses `Trig1.kr(\t_reset.tr(0) + Impulse.kr(0), ControlDur.ir)` so reset fires for one control block on synth start or manual trigger (`~sentireNN[\reset].value`) and immediately returns to `0`.
- **Output level protection**: `Sanitize.ar` -> `LeakDC.ar` -> `nnGain` (default `0.85`, clamped `0..2`) -> `Limiter.ar(0.85, 0.01)` -> `Pan2.ar(mono, 0.0)` before Sentire's own `gain` and `effects` stages.

---

## Step-by-Step Setup

### 1. Export the TorchScript Model (`.ts`)

Generated `.ts` model artifacts are **not committed to git**. Export the checkpoint to an explicit path (e.g., `/tmp/opencode/sentire_v8c_b.ts`):

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 scripts/export_sentire_nn.py \
  --run /home/marcello/Documents/interactive_ddsp/runs/bakeoff_ddsp_poc/stageB_v8c_b \
  --ckpt state_final.pth \
  --output /tmp/opencode/sentire_v8c_b.ts
```

Verified ABI: `sr = 48000`, `methods = ['forward']`, `attributes = ['reset']`, `forward_params = [4, 64, 1, 1]` (`minBufferSize = 64`).

### 2. Launch SuperCollider / Sentire with `OMP_NUM_THREADS=1`

**Important:** Set `OMP_NUM_THREADS=1` (and `MKL_NUM_THREADS=1`) **before** starting `scide` / `sclang` / `scsynth`. With default 24 OpenMP threads, libtorch thrashes on small `(1, 1, 512)` matmuls (`p95 = 38.7 ms`), whereas with `OMP_NUM_THREADS=1` each 480-sample (10 ms) DDSP block takes `~0.60 ms` mean (`0.66 ms` max).

```bash
# With SuperCollider IDE (GUI):
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 pw-jack scide

# Or directly with sclang (GUI):
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 pw-jack sclang ~/sentire/main.scd
```

### 3. Boot Sentire and Load `sc/sentire_nn.scd`

1. In SuperCollider, boot Sentire (`~/sentire/main.scd`) and wait for Sentire's GUI and built-in sounds to finish loading (`s.latency` returns to `0.4`).
2. Set the explicit model path and load `sc/sentire_nn.scd`:

```supercollider
~sentireNNModelPath = "/tmp/opencode/sentire_v8c_b.ts";
"/home/marcello/Documents/interactive_ddsp/sc/sentire_nn.scd".load;
```

3. Once `sentire_nn: registered 5 SentireSoundEnvironments: [...]` appears in the Post window, select `\nnCanopy`, `\nnForestPad`, `\nnHarmonicSwarm`, `\nnModularPercussions`, or `\nnMossAndMist` directly from the **Sentire GUI SoundEnvironment dropdown**, or from code:

```supercollider
g.controller.soundEnvironmentSelector.selected = \nnCanopy;
```

Optional runtime helpers:
- `~sentireNN[\reset].value;` — sends a single-block reset pulse to the active NN environment.
- `~sentireNN[\setGain].value(0.85);` — adjusts pre-limiter gain (`0.0..2.0`).
- `~sentireNN[\setUseNote].value(1);` — `1` uses Sentire touch-driven scale notes, `0` uses model `f0_base`.

Optional configuration before loading (`~sentireNNConfig`):
```supercollider
~sentireNNConfig = (
    modelPath: "/tmp/opencode/sentire_v8c_b.ts",
    bufferSize: 0,     // 0 = sync (default, recommended); or >= driverBlockSize (e.g. 1024)
    gain: 0.85,
    useNote: 1,
    expectedTouchThreshold: 0.98
);
```

---

## Input Profile & Sensor Validation (Wired vs Wireless)

- **Validated profile — Wired (`u192` / `p68c`)**:
  - `Config/config.scd`: `proximitySensor: \wired`, `sampleRate: 48000`, `blockSize: 64`, `thresholdTouch: 0.98`.
  - Both `proximityDetection.proximity` (`0..1`) and `proximityDetection.touch` (`> 0.98`) derive from the same `SentireSignalProcessingWithTouch` chain, matching the exported model's `touch_threshold = 0.98`.
- **Not validated — Wireless (`u192_wireless`)**:
  - `Config/config.scd`: `proximitySensor: \wireless`, `thresholdTouch: 0.85`, `blockSize: 32`.
  - `SentireWirelessProximityDetection` computes `touchProxy` from a separate `touchAverage` signal (`> 0.85`), independent of `proximity >= 0.98`. Because `SentireNN` detects touch internally from `sensor >= 0.98`, wireless touch transitions will **not** align with the model's internal touch timer unless the model is re-exported with a matching `--touch-threshold` and wireless proximity routing is explicitly validated.
  - `sc/sentire_nn.scd` inspects `g.config` at load time and emits an explicit warning if `\wireless` or `thresholdTouch != 0.98` is detected.

---

## Automated Verification Harness

Run the headless integration test against real Sentire (`~/sentire/main-headless.scd`) and `scsynth`:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
SENTIRE_NN_MODEL_PATH=/tmp/opencode/sentire_v8c_b.ts \
env -u DISPLAY QT_QPA_PLATFORM=offscreen pw-jack \
sclang -u 57135 sc/test_sentire_nn.scd
```

The harness fails visibly (exit code `1`) if prerequisites are missing or any check fails. It verifies:
1. Real Sentire headless boot (`48 kHz`, `blockSize = 64`, wired `thresholdTouch = 0.98`).
2. `NN.load` before environment construction and registration of all 5 `\nn*` environments.
3. Visibility of all 5 `\nn*` environments in `SentireSoundEnvironmentSelector`.
4. Idle (`sensor = 0.0`) silence and unwarped linear raw proximity (`0.5` -> `~0.5`) through Sentire's real chain.
5. Sustained touch (`sensor = 1.0 >= 0.98`) producing finite, non-silent, level-protected stereo audio through `signalFlow.master`.
6. Reset pulse (`\t_reset`) is not held and audio remains finite/non-silent.
7. Clean environment switching (`\nnCanopy` -> `\nnHarmonicSwarm` -> `\noSound` -> `\nnForestPad`).

---

## Limitations & Known Shortcomings

1. **Parity scope**: Exported TorchScript numerical parity (`< 1e-5`) is proven against `realtime_ddsp.py` (`StreamingSensorDDSP`), **not** against offline training semantics (non-causal training STFT/reverb or dataset alignment offsets).
2. **Async `bufferSize` vs JACK driver block size**: Under `pw-jack` with a `1024`-sample driver block size, async `bufferSize: 512` underruns and produces silence/dropouts. Use synchronous `bufferSize: 0` (default, validated at SC `blockSize = 64`) or async `bufferSize >= driverBlockSize` (e.g. `1024`).
3. **Sample rate & block size**: Strictly requires `48000 Hz`. Sync mode (`bufferSize: 0`) requires SC `blockSize <= 64` (model `minBufferSize = 64`).
4. **Mono-to-stereo & single-instance**: `SentireNN` enforces `B == 1` (mono streaming state) and outputs centered stereo (`Pan2.ar(mono, 0.0)`). Multi-voice polyphony is intentionally disabled (`touchSource: nil`).
5. **Requires live user listening & hardware validation**: Automated headless tests use `simulateProximityCustomFunction` (`DC.ar`) on `pw-jack` and cannot validate subjective timbral/musical quality, physical capacitive sensor feel/calibration on `u192`/`p68c` hardware, or interactive Sentire GUI responsiveness.
