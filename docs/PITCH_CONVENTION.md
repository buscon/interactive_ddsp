# Pitch convention

**Status: agreed, not implemented yet.** Today `make_dataset.py` refuses control values
outside 0 to 1, and the model sets its own tone from a fixed rule (about 440 to 540 Hz).

## Principle

The system being modelled already knows which frequency it plays. It hands that value to us
in one agreed form. We do not estimate pitch from the audio, and we do not need the system's
source code.

## Format

| What you have | What you record |
|---|---|
| One pitched sound | a column `pitch_hz` next to the controls |
| Several notes at once | `pitch_hz_1`, `pitch_hz_2`, ... |
| A silent moment | `0` |
| No pitch (noise, texture) | no pitch column |

- **Unit:** Hz only. Convert MIDI notes or scale degrees before recording.
- **Sounding value:** send the frequency you hear, after any glide or vibrato.
- **Same clock:** pitch is recorded together with the audio, like every other control.
- **Live:** the matching OSC message is planned as `/ddsp/pitch <Hz>`.

```
time,pitch_hz,distance
0.000,220.0,0.81
0.050,220.0,0.79
0.100,246.9,0.74
```

## What has to change

| Step | Part | Change |
|---|---|---|
| 1 | `make_dataset.py` | accept `pitch_hz` in Hz; other controls stay 0 to 1 |
| 2 | `engine_ddsp/generic_ddsp.py` | drive the oscillators with `pitch_hz`, in both `forward` and `realtime_forward`; feed the network a scaled copy, not raw Hz; no tones when it is 0 |
| 3 | Test | a generated melody, checked on a take not used for training |
| 4 | Recorder and SuperCollider example | so users add one line where their synth sets the frequency |
| 5 | Several notes | one set of oscillators per pitch column |

Material without a pitch column keeps the current behaviour, so existing models still load.

## Open limits

- **Bells and gongs:** their overtones are not whole multiples of the base pitch. The model
  cannot learn such ratios yet.
- **Live playback:** the training guide does not cover it, so `/ddsp/pitch` has no receiver yet.
