# The trained sounds inside Sentire

`sc/sentire/06_ddsp_models.scd` adds four sound environments to
Sentire that play the trained models instead of the
original SuperCollider sounds: `ddsp_forestPad`, `ddsp_harmonicSwarm`,
`ddsp_mossAndMist` and `ddsp_whisperingCanopy`. Sentire's code is not changed
and the original sounds stay.

How this was built and tested: `SENTIRE_WORK.md`. The patch is under GPLv3
(`../sc/sentire/LICENSE`).

## Requirements

- [nn.ar](https://github.com/elgiano/nn.ar) installed in SuperCollider.
- A sample rate of 48000 Hz.
- An audio driver block no larger than `bufferSize` (1024, set at the top of the
  file).
- The environment variable `OMP_NUM_THREADS=1`, set before the server boots.
  Without it the models use many processor cores for no benefit. Set it in the
  shell that starts SuperCollider, or put `"OMP_NUM_THREADS".setenv("1");` at the
  top of the launcher.

## Install

1. Put the model files in `~/sentire-models/`:
   `forestPad.ts`, `harmonicSwarm.ts`, `mossAndMist.ts`, `whisperingCanopy.ts`.
   The models are not in git. To use another folder, set the environment
   variable `SENTIRE_DDSP_MODELS`.
2. Copy `06_ddsp_models.scd` into Sentire's `Sounds/` folder.
3. Start Sentire.

If nn.ar or a model file is missing, the sound is left out with a warning and
Sentire starts as usual. How to make the model files: `NNAR_EXPORT.md`.

After replacing any model file, restart Sentire.

## Switch sounds

Choose them in Sentire's sound environment selector, like any other sound, or
send an OSC message:

```
/sentire/soundEnvironment ddsp_forestPad
```

Selecting a sound loads and restarts its model, so it starts after a short pause
and the model's touch timer begins at 0.

To restart the model of the selected sound by hand, set its `reset` control to 1
and then back to 0, for example:

```supercollider
~env = SentireSoundEnvironment(\ddsp_forestPad).prGetProxies[0];
~env.set(\reset, 1);
~env.set(\reset, 0);   // run a moment later, not in the same block
```

It only acts when the value changes, so it must go back to 0 before it can reset
again. Wait longer than one `bufferSize` block (21 ms at 1024) between the two,
or the model may not see the 1.

## Differences from the originals

- **Mono.** The same signal goes to both channels.
- **Delay.** At `bufferSize` 1024, about 49 to 53 ms plus the delay of the audio
  driver:

  | Part | ms |
  |---|---|
  | nn.ar, `bufferSize` 1024 (about 20 ms at 512) | 41 |
  | Fixed delay of the model file | 4 |
  | Sensor: timbre and loudness controls inside the model | 4 to 8 |
  | Touch: delay added by this file to line it up with the sensor | 4 |

  The last two rows belong to different inputs and do not add up. The nn.ar
  figures were measured on one computer with an earlier version of the exporter
  (see `NNAR_EXPORT.md`).
- **Proximity curve.** It is part of the model.
- **whisperingCanopy.** As in the original, the root has no fallback note. On a
  normal start a first note is already chosen before any touch, so the sound can
  be heard when you approach.

The patch was tested on a silent test server with a simulated sensor. All four
sounds were later run on macOS with an audio buffer of 128 samples and judged by
ear to work well. The sensor used is not recorded, and dropouts and long sessions
were not measured.

## The sound disappears (fixed in the forestPad sound)

Sentire's master output could become invalid (NaN) and stay silent, also for the
models. One cause was found: the original `forestPad` starts with a frequency of
0 Hz for a moment, its noise filter `BPF` then outputs NaN, and the shared effects
keep it. Sentire's `Sounds/02_forestPad.scd` now keeps the filter at 20 Hz or more.
On Linux the unchanged sound produced NaN in 5 of 5 captures, the fixed one in 0 of 2.

Other causes are not ruled out. To recover, restart Sentire's effects:

```supercollider
fork { g.controller.effects.proxy.free; 2.wait; g.controller.effects.proxy.send }
```
