# Similarity of original and clone: measurement specification

Written before any measurement. A change made after results were seen is listed under
"Changes" with its reason. The score describes sound, not whether people hear a
difference. It is not a statistical confidence level. There is no pass mark.

## 1. Pairs

| pair | original | clones |
|---|---|---|
| forestPad | Sentire `02_forestPad.scd` | `forestPad-20261227.ts` (current), `forestPad.ts` (older) |
| harmonicSwarm | Sentire `03_harmonicSwarm.scd` | `harmonicSwarm.ts` |
| mossAndMist | Sentire `05_moss_and_mist.scd` | `mossAndMist.ts` |
| whisperingCanopy | Sentire `01_canopy.scd` | `whisperingCanopy.ts` |
| contact | uwb_synth `dance_contact.scd` + gong D | `shared.ts` new (`899825d5`), old (`ca7c66bf`, wrong bass notes) |
| voice0, voice1 | uwb_synth `dance_voices.scd` | `voice0.ts`, `voice1.ts` |

Model files are identified by SHA-256 in every manifest.

## 2. Rendering

- Originals: SuperCollider offline (NRT), 48 kHz, control block 64, from the unmodified
  source files (loaded, not retyped). Clones: the exported TorchScript, offline, state reset.
- Both get the same control script. Notes that the original picks at random are scripted.
- Signal compared: the target the clone was trained on (same downmix, gain and point in
  the chain, before shared effects). Mono; stereo clones and originals use (L+R)/2.
- No level matching. Level differences are part of the result.
- Fixed declared latencies are removed (clone and original limiter look-ahead). The
  remaining delay is measured and reported, not removed.
- Runs: original set A 4 seeds, original set B 4 other seeds, each clone 4 seeds. If two
  seeds of an original are identical, it is deterministic and one run per set is enough.
- Fidelity check of the offline original: drive it with the controls of one existing
  development recording per sound and compare with that recording. Sealed takes
  D1 025-030 are never opened, listed, globbed or hashed.

## 3. Scenarios (same order everywhere)

Sentire sounds: controls are root (Hz), raw sensor 0..1, touch gate = sensor > 0.98.

| scenario | content |
|---|---|
| `levels` | 21 levels 0..1 step 0.05 plus 0.979, 0.980, 0.981. Each: 1 s at 0, 4 s settle, 6 s analysed. Base root. Gate is on only for 0.981 and 1.0 |
| `sweep` | sensor alone, never touching: triangles 0-0.98-0 of 20 s, 8 s and 3 s, each followed by 2 s at 0 |
| `touch` | jumps 0 to 1 held 0.2, 1, 3 and 6 s, 5 s at 0 between; then five 1 s touches on the five notes of the sound's scale, 4 s apart |
| `gesture` | both together: scripted approach, near movement, touch, release; 60 s; notes change at touches |

contact: control is distance in m at 20 Hz through the original's own tracker.

| scenario | content |
|---|---|
| `levels` | 21 distances 6.4..1.2 m, plus 0.1, 0.3, 0.68, 0.72, 1.15, 1.25, 1.45, 1.55, 1.6, 1.7, 1.75, 3.0. Each preceded by 3 s at 6.4 m; 9 s settle, 6 s analysed |
| `sweep` | triangles 6.4-0.8-6.4 m of 20 s, 8 s and 4 s (never arms the gong) |
| `touch` | gong: hold 0.5 m for 0.5, 1 and 3 s, leave to 2 m for 8 s; one 1 s dropout of the tags |
| `gesture` | scripted walk of 60 s with one gong |

voices: zone weights, x, y, speed, active.

| scenario | content |
|---|---|
| `levels` | 8 scale steps in x (centres), each of the 4 zones alone; 1 s inactive, 3 s settle, 4 s analysed |
| `sweep` | x across the room and back, then y, then speed 0..2.5 m/s, others fixed |
| `touch` | dancer appears and disappears: active 0.5, 1 and 3 s, 3 s between |
| `gesture` | scripted walk of 60 s |

## 4. Features

Frames: 4096-point Hann window, hop 2400 (50 ms). One playback calibration per pair: the
loudest analysed `levels` hold of original A is set to 70 dB SPL; the same gain is used
for every render of the pair.

| feature | definition | scenarios |
|---|---|---|
| spectrum | log-mel, 64 bands 30 Hz-16 kHz, dB, floor 60 dB below the loudest band of A | all |
| timbre | MFCC 1-13 from that log-mel (0 left out, so overall level does not count) | all |
| loudness | Zwicker, sone (ISO 532-1) | all |
| sharpness | DIN 45692, acum; only where A is louder than 0.5 sone | all |
| roughness | Daniel and Weber, asper | levels |
| notes | level (dB) of each main partial, see below | levels |
| movement | standard deviation over time, inside each hold, of each log-mel band | levels |

`levels`: each feature is averaged over the 6 s (voices 4 s) window, one value per level.
Other scenarios: one value per 50 ms frame. Then values are averaged over the 4 seeds.

notes: per level, partials are the up to 8 strongest spectral peaks within 40 dB of the
strongest, taken from A and, separately, from the compared sound; the union is used, so
missing and added notes both count. Level = energy within +-70 cents in a long-window
spectrum, floored 60 dB below the strongest. The frequency difference of matched partials
is reported in cents, not scored.

## 5. Score

D(X) = root mean square difference between X and A over all levels or frames and bands.

    score = 100 * clip((D(null) - D(clone)) / (D(null) - D(B)), 0, 1)

- **100**: the clone differs from the original no more than a second set of runs of the
  original does. For a deterministic original D(B) = 0, so 100 means identical.
- **0**: as far off as a sound that ignores the control: A averaged over the scenario.
- If D(B) > 0.8 D(null), the original's own randomness hides its response. The feature is
  "not testable" in that scenario and is left out, and the report says so.
- D is stored in physical units next to every score, with the unclipped score.
- Feature score = mean over its scenarios. **Overall score** = mean over feature scores,
  always shown with them. Equal weights are a convention, not a perceptual result.
- Seed spread: overall score recomputed leaving out one seed at a time (min and max).

Reported beside the score: level difference (dB), delay (ms) and correlation of the
loudness curve in `sweep` and `gesture`, matched-partial error in cents, touch or gong
events missed or added, and curves of loudness, sharpness and centroid over the control.

## 6. Checks of the score itself

1. A copy of A scores 100. Original B scores 100 by construction (sanity check only).
2. Render of the clone with the control reversed scores clearly lower.
3. The old contact model scores lower on `notes` than the new one.
4. Level offset of 6 dB lowers loudness and spectrum, not timbre.
5. A one-semitone shift lowers `notes`.
6. An independent implementation recomputes scores from the audio.

If a check fails, it is reported and the score is not presented as valid.

## 7. Files (outside git: `~/similarity-runs/`)

    <pair>/manifest.json
    <pair>/controls/<scenario>.npz
    <pair>/audio/<source>/<scenario>_s<seed>.wav     mono float32 48 kHz

`source` is `original_A`, `original_B`, `clone_<name>` or `reversed_<name>`.
`manifest.json`: `{"pair", "original": {"file","sha256"}, "deterministic": bool,
"control": {"name","unit"}, "clones": {"<name>": {"file","sha256","label"}},
"scenarios": {"<scenario>": {"duration_s", "events": [{"t","kind"}],
"holds": [{"value","label","start_s","end_s"}]}}, "sources": {"<source>": [seeds]}}`.
Only `levels` has holds; `start_s..end_s` is the analysed window. Control `.npz` holds
`t` (100 Hz) and one array per control. All sources of a scenario have equal length.

## Changes

- Before measurement: the ceiling from repeated originals went into the formula. The plan
  shown to the user listed it separately. Without it, random sounds could not be compared
  with deterministic ones in one overview.
- Before measurement: the two dancer voices were added, because the user asked for all
  cloned models.
