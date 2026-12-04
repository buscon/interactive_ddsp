# Forest DDSP: nn.ar Deployment

**Date:** 2026-12-04
**Status:** exported and verified in scsynth (headless, Linux, SC 3.13.0, elgiano/nn.ar). Not yet
listened to, and not yet tested on macOS.

## 1. Export (nn~ ABI)

```bash
python3 scripts/forest/export_forest_nn.py \
  --ckpt /tmp/opencode/forest-ddsp-training/forest_pilot_v1/checkpoints/state_best.pth \
  --config configs/forest_ddsp_v1.yaml \
  --output /tmp/opencode/forest-ddsp-export/forest_trained_nnar.ts \
  --parity-npz /tmp/opencode/forest-ddsp-data/prepared/val_822960_110.0.npz
```

This reuses `SentireNN` from `scripts/export_sentire_nn.py` (scripted, streaming, nn~ ABI) with
`touch_mode=1`, `noise_history=False` and `hold_controls=True`, so that the streaming model reproduces
the forest training forward pass exactly. The parity check compares the exported model against
`SensorDDSP` as built by the trainer. Measured on 100 frames each of val/test/train segments: max abs
diff 0.9–1.4e-6, for both `step_block` and the nn.ar `forward()` FIFO path.

> The older `forest_trained.ts` / `forest_uninitialized.ts` (from `test_forest_export.py`) are plain
> `torch.jit.trace` exports. nn.ar loads them with **no methods and sampleRate 0**, so they cannot play.
> Do not use them.

## 2. ABI

`NN(\forest, \forward)`: 4 inputs, 1 output, 48 kHz, minBufferSize 64, attribute `reset`.

| Input | Meaning |
|---|---|
| 0 `sensor` | 0..1, the intensity proxy the model was trained on |
| 1 `sound_id` | 0=822797, 1=822812, 2=830641, 3=830645 (ids 4, 5 were never trained) |
| 2 `note_hz` | 0 = base f0 (110 Hz, as in training) |
| 3 `reset` | > 0.5 resets GRU/phase/reverb state. Send one-block pulses, never a held value |

## 3. SuperCollider usage

```supercollider
s.options.sampleRate = 48000;
s.waitForBoot {
    NN.load(\forest, "/abs/path/forest_trained_nnar.ts");   // waits inside the Routine
    NN(\forest).describe;   // must list "- method forward: 4 ins, 1 outs"

    SynthDef(\forestNN, { |out = 0, sensor = 0.3, soundId = 0, gainDb = 36, t_reset = 0|
        var sig, resetTrig;
        resetTrig = Trig1.kr(t_reset + Impulse.kr(0), ControlDur.ir);
        sig = NN(\forest, \forward).ar(
            [K2A.ar(sensor.lag(0.05)), DC.ar(soundId), DC.ar(0), K2A.ar(resetTrig)],
            bufferSize: 0   // sync: requires server blockSize (64) <= minBufferSize (64)
        );
        sig = Sanitize.ar(sig, 0.0);
        sig = LeakDC.ar(sig) * gainDb.dbamp;
        sig = Limiter.ar(sig, 0.85, 0.01);
        Out.ar(out, sig ! 2);
    }).add;
};
)
x = Synth(\forestNN, [\sensor, 0.3, \soundId, 0]);
x.set(\sensor, 0.8);
x.free;
```

- The raw output is quiet (about −55 to −60 dBFS RMS, because the training audio was not
  gain-normalised), so add roughly +36 dB.
- Start scsynth/the IDE with `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`.
- If you use `bufferSize > 0`, it must be ≥ the audio driver's block size.

## 4. Test

`sc/test_forest_trained_nn.scd` runs 14 checks: file, load, ABI, finite and non-silent audio, sensor
response, and sound ids 0–3.

```bash
# headless (exit 0 = all pass). On Linux, unset DISPLAY: with an X display, sclang hangs at
# "compiling class library..."
env -u DISPLAY QT_QPA_PLATFORM=offscreen OMP_NUM_THREADS=1 FOREST_NN_EXIT=1 \
  FOREST_NN_MODEL=/abs/path/forest_trained_nnar.ts sclang sc/test_forest_trained_nn.scd
```

In the IDE, set `~forestModelPath = "/abs/path/forest_trained_nnar.ts";`, then evaluate the file. Listen
with `x = ~forestPlay.(0.3, 0, 36);`.

Result on 2026-12-04 (Linux, pw-jack): **14/14 PASS**. The RMS levels were: sensor 0.0 → −56.7 dBFS,
sensor 0.6 → −57.9 dBFS; sound ids 0–3 → −60.3 / −60.5 / −56.5 / −55.6 dBFS.

## 5. Known limitations (pilot model)

- **Weak sensor response:** the level changes by only about 1 dB between sensor 0 and 0.6, and it moves
  slightly *down*. The training sensor range was small (for example, the val segment covers 0–0.22). The
  model works as an ambient texture generator, not yet as an expressive controller.
- `sound_id` mapping comes from the trainer's per-dataset id map. Val/test segments were evaluated with id 0.
- The quality has not been judged by listening yet.

## Credits

Dataset: Sensing the Forest (AHRC AH/X011585/2), Zenodo Part 2, DOI 10.5281/zenodo.18911328, CC BY 4.0.
