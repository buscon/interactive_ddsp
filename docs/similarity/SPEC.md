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

- Originals: SuperCollider offline (NRT), 48 kHz, control block 64 (contact and voices: 32, as
  in their training recordings), from the unmodified
  source files (loaded, not retyped). Clones: the exported TorchScript, offline, state reset.
- Both get the same control script, defined by sample-indexed transitions. Notes that the
  original picks at random are scripted.
- Signal compared: the target the clone was trained on (same downmix, gain and point in
  the chain, before shared effects). Everything is a **mono-downmix similarity**, (L+R)/2:
  panning and stereo image are not tested.
- No level matching. Level differences are part of the result.
- Declared latencies are removed per path: a limiter look-ahead only from the layer that
  passes through that limiter, the clone latency only from the clone. The remaining delay
  is measured and reported, not removed.
- Runs: original A 8 seeds (1-8), original B 4 other seeds (9-12, only to check the score),
  each clone 4 seeds (101-104). Four clone seeds are a limitation.
- A source counts as deterministic only if its code has no random generator, or if a
  different seed is shown to reach the generators and the output is still identical.
  A deterministic source has one run. The seed mechanism is written in the manifest.
- Fidelity check of the offline original: drive it with the controls of one existing
  development recording per sound and compare with that recording. Held-out Sentire takes
  and contact takes D1 025-030 are never opened, listed, globbed or hashed.
- whisperingCanopy: the fidelity of the offline original is **not confirmed**, especially for
  the touch layer. Started at age 0, it differs from development take 004 by more than two seeds
  differ from each other (continuous envelope correlation 0.75 against 0.97; touch level
  +1.3 dB). With a fitted start age, take 011 is inconclusive (ambiguous age, 0.9 s of active
  touch) and take 017 fails (touch level error 2.1 dB, limit 0.5; sum correlation deficit 0.053,
  limit 0.05). Its scores compare the clone with this offline render, not with a confirmed copy
  of the live sound.

Sentire sounds: the original gets the proximity mapped by its own mapping, its own touch
timer and its five touch voices. The gate and root follow the sensor with the sample lags
found in the training recordings (gate 64 samples after the sensor, whisperingCanopy 128;
root, touch trigger and timer a further 64 samples after the gate), so controls are kept at
sample resolution. The clone gets root, raw sensor and gate exactly as in training.

contact: distance goes through the original tracker at 20 Hz with scripted times. The clone
gets `proximity = 1 - d/10` (0 if invalid), `valid`, and `gong` = 1 on the single 10 ms frame
`ceil(sample/480)` of the strike that the tracker fires. Gong D.

voices: roots 130.81 and 261.63 Hz, pan -0.15 and +0.15, brightness 0.5, space 0.3. Both
heartbeats (`t_seen`, `t_motion`) are refreshed at 20 Hz while the dancer is present. The
clone gets speed as `clip(speed, 0, 2.5) / 2.5`.

The voice controls are not written directly. One scripted position (or none) per tick goes
through the installation's own `positions.py` (`Room`, `TagTrack`, `room.json`), so zone
weights, smoothed x and y and speed are what the room can produce. The first fix is fed one
tick early, so the voice starts on the scripted tick; absence is `invalid_range`, so nothing
is held. While the dancer is absent the original gets `active` 0 and the weights (all zero)
without a motion message, and the clone gets 8 zeros. Both voices run the same programme.

## 3. Scenarios (same order everywhere)

Sentire sounds: root (Hz), raw sensor 0..1, touch gate = sensor > 0.98.

| scenario | content |
|---|---|
| `levels` | 21 levels 0..1 step 0.05 plus 0.979, 0.980, 0.981. Each: 1 s at 0, 4 s settle, 6 s analysed. Base root. Gate is on only for 0.981 and 1.0 |
| `sweep` | sensor alone, never touching: triangles 0-0.98-0 of 20 s, 8 s and 3 s, each followed by 2 s at 0 |
| `touch` | jumps 0 to 1 held 0.2, 1, 3 and 6 s, 5 s at 0 between; then 1 s touches on every note of the sound's scale (harmonicSwarm 15, others 5), 4 s apart |
| `long_touch` | one touch of 45 s, then 5 s at 0 (reaches the 20 s and 40 s timer ranges of mossAndMist and whisperingCanopy) |
| `gesture` | both together: scripted approach, near movement, touch, release; 60 s; notes change at touches |

contact: distance in m.

| scenario | content |
|---|---|
| `levels` | 21 distances 6.4..1.2 m, plus 0.1, 0.3, 0.68, 0.72, 1.15, 1.25, 1.45, 1.55, 1.6, 1.7, 1.75, 3.0. Each: 3 s at 6.4 m, 9 s settle, 6 s analysed |
| `sweep` | triangles 6.4-0.8-6.4 m of 20 s, 8 s and 4 s (never arms the gong) |
| `touch` | hold 0.5 m for 0.5, 1 and 3 s, each left to 2 m for 12 s (gong D rings 9.35 s); two frames at 0.5 m (must not arm); hold 1 s, one frame at 2 m, back for 1 s, then leave (one gong only); one 1 s dropout of the tags |
| `gesture` | scripted walk of 60 s with one gong |

voices: one position per tick, x and y as a fraction of the 8 x 6 m room. x is never held on a
multiple of 1/8 (a scale step boundary).

| scenario | content |
|---|---|
| `levels` | 32 holds, each 1 s absent, 3 s settle, 4 s analysed. 16 single zones: y 0.25 and 0.75 with x 0.0625, 0.1875, 0.3125, 0.40, 0.60, 0.6875, 0.8125, 0.9375. 8 two-zone: y 0.5, the same x. 4 two-zone: x 0.47 and 0.53, y 0.25 and 0.75. 4 four-zone: x and y each 0.47 and 0.53 |
| `sweep` | 103 s: walks in x and y between the quadrants, a 20 s circle of 0.9 m radius with speed 0-2-0 m/s, then the zone crossfades between adjacent quadrants |
| `touch` | dancer appears and disappears at (0.1875, 0.25): active 0.5, 1 and 3 s, 3 s between |
| `gesture` | scripted walk of 60 s with two absences |

## 4. Features

**Calibration.** One gain per pair turns samples into Pa:
`gain = 20e-6 * 10^(70/20) / R`. R is the largest RMS of the analysed `levels` holds of
original A, with the power of each hold averaged over the seeds. It is applied to every
render of the pair, so the loudest hold is 70 dB SPL.

**Frames.** 4096-point Hann window, centred, hop 2400 (50 ms). `levels`: power is averaged
over the analysed window before taking dB, and only frames lying completely inside a hold are
used. Other scenarios: one value per frame.

**Mel filters.** librosa's default (Slaney scale and Slaney normalisation).

**Absolute floor.** One per pair and per feature, 60 dB below the loudest band of original A
over all seed-averaged `levels` holds, frozen and used for all sources and scenarios.

**Active frames.** Frames where the median loudness of A over the seeds is above 0.5 sone.
The mask comes from A only.

| feature | definition | scenarios |
|---|---|---|
| spectrum | log-mel, 64 bands 30 Hz-16 kHz, dB, absolute floor | all |
| timbre | MFCC 1-13 of the log-mel with a floor 60 dB below the loudest band of the **same** frame or hold (so a gain change has no effect); active frames only; a silent frame of the compared sound is all zeros | all |
| loudness | Zwicker, sone: `loudness_zwtv` run over the whole file, averaged into the 50 ms bins or holds | all |
| sharpness | DIN 45692 from the specific loudness of that same run, acum; active frames only, 0 where the compared sound is silent or below 0.1 sone | all |
| roughness | Daniel and Weber, asper: `roughness_dw` over each complete hold, averaged | levels |
| notes | level (dB) in semitone bands, see below | levels |
| movement | standard deviation over time, inside each hold, of each log-mel band (dB) | levels |

Silent means a peak below 1e-6 of full scale. An active-frame mask that is empty makes the
cell "not testable".

**notes.** A fixed bank of adjacent semitone bands (+-50 cents, no overlap), both edges of each
band within 30 Hz-5 kHz, tuned to the sound: 440 Hz for contact, otherwise the base root. Spectrum: one Hann
window over the analysed hold, zero-padded to at least 2^19 points. All bands are scored for
every source. A band that is at the floor in both sounds adds nothing, so no peaks have to be
selected, and missing and added notes both count. Reported, not scored: for peaks of A within
40 dB of its strongest, the nearest peak of the clone within 50 cents and its error in cents;
otherwise "missing".

## 5. Score

Distance between two sets of runs, per coordinate (band or coefficient) at each hold or
frame (energy distance):

    E(A,X) = 2 mean|Ai - Xj| - mean(i!=j)|Ai - Aj| - mean(i!=j)|Xi - Xj|

A set with one run has a within-term of 0. E is averaged over holds or frames and coordinates.
It is 0 on average when X behaves like another set of runs of the original, and also counts
wrong variability.

    score = 100 * (1 - E(A, clone) / E(null))

- **100**: like the original, including its randomness.
- **0**: as far off as a sound that draws from everything the original does in that scenario,
  ignoring the control.
- E(null): split A into P (seeds 1-4) and Q (5-8). Per coordinate

      E(null) = mean(i in P, j in Q) [ mean(t,u)|Ai,t - Aj,u| - mean(t)|Ai,t - Aj,t| ]

  where t and u range independently over all eligible holds or frames, including t = u.
  Average over coordinates. For a deterministic original P = Q = {1}, and the second term
  is 0. The pooled differences are computed by sorting, not subsampled.
- **Not testable**: E(null) <= 0, or the root mean square of E over the 35 half-splits of A
  (expected 0) is more than 0.1 of E(null). For a deterministic original that root mean
  square is 0. The errors are still reported, and excluded cells are listed prominently.
- The raw score is always stored and can be below 0 or slightly above 100. For display and
  averaging, each cell (feature x scenario) is clipped to 0..100.
- Feature score = mean over its testable scenarios. **Overall score** = mean over feature
  scores, always shown with them and with the number of cells used. Equal weights are a
  convention, not a perceptual result. A feature with no testable scenario is left out; with
  none left there is no overall score. The unclipped aggregates are stored too.
- The testable cells depend on the original only, so clones of the same original are
  comparable. Overall scores of different originals with different cells are not ranked.
- Seed spread: overall score leaving out one clone seed at a time (min and max); skipped for
  a deterministic clone.

Reported beside every cell: E in physical units, and the mean absolute difference between the
seed means, which separates a wrong average from wrong variability.

Reported beside the score:
- level difference (dB) over `levels`;
- delay (ms): lag of the cross-correlation peak of the loudness curves (seed means), up to
  +-500 ms, and the correlation there, in `sweep` and `gesture`;
- events: a scripted touch or gong is found if loudness rises, from the mean of the 0.25 s
  before to the maximum of the 0.5 s after, by at least half of the median rise in A. An event
  whose rise in A is below 0.5 sone is "not detectable". Added event: such a rise of at least
  half the smallest detectable rise in A, more than 1 s from any scripted transition, where A
  has none;
- curves of loudness, sharpness and spectral centroid over the control;
- the control map, below.

**Control map** (reported, not scored). For each clone, every `levels` hold against every
feature: where in the control range the clone differs, and by how much.
- Value: mean over the coordinates of the absolute difference between the seed means of
  clone and A, in the unit of the feature (dB, sone, acum, asper; MFCC units for timbre).
  No 0-100 score per hold: one hold is too little data for it.
- Signed difference (clone minus A, mean over the coordinates) for all features except
  timbre, so that "too loud" and "too quiet" can be told apart.
- Reference: the same value between the two halves of A, averaged over the 35 half-splits.
  It shows how much the original differs from itself at that hold. It uses 4 against 4 seeds,
  so it is slightly larger than a perfect clone would give. 0 for a deterministic original.
- Holds are in the order of the control value and labelled with it. For the voices the label
  is the sounding zone or zones, x and y. Holds outside the active mask are left blank for timbre and
  sharpness, never shown as 0. Cells of features that are not testable in `levels` are
  shown and marked.
- Files: `control_map` in `scores.json`, and one figure per clone. Each feature has its own
  colour scale, shared by all clones of the same original.

## 6. Checks of the score itself

Validity conditions (a failure means the score is not presented as valid):
1. A copy of A as a deterministic pair scores 100. Original B scores 100 within 10 points
   overall.
2. The clone rendered with the control reversed scores lower than the clone in `levels`.
3. 6 dB gain lowers loudness and spectrum and leaves timbre unchanged (synthetic test).
4. A one-semitone shift, a removed partial and an added partial each lower `notes`
   (synthetic tests).
5. An independent implementation recomputes the scores from the audio.

Hypothesis, not a condition: the old contact model scores lower on `notes` than the new one.

## 7. Files (outside git: `~/similarity-runs/`)

    <pair>/manifest.json
    <pair>/controls/<scenario>.npz
    <pair>/audio/<source>/<scenario>_s<seed>.wav     mono float32 48 kHz

`source` is `original_A`, `original_B`, `clone_<name>` or `reversed_<name>`. Reversed is
rendered for `levels` only, with the same seeds and number of runs as the forward clone: the
order of the control values is reversed, the hold timing is kept. Forward and reversed use
identical scoring and testability masks. A deterministic
original has no `original_B`.

`manifest.json`: `{"pair", "original": {"file","sha256","dependencies": [{"file","sha256"}]},
"deterministic": bool, "seed_mechanism": str, "tuning_hz": float,
"control": {"name","unit"}, "clones": {"<name>": {"file","sha256","label"}},
"latency_removed": {"<source or layer>": samples},
"scenarios": {"<scenario>": {"duration_s", "transitions": [{"sample", "<control>": value}],
"events": [{"sample","kind"}], "holds": [{"value","label","start_s","end_s"}]}},
"sources": {"<source>": [seeds]}}`.

Only `levels` has holds; `start_s..end_s` is the analysed window. `transitions` are the
breakpoints from which the controls are built, complete for every scenario; their values are
rounded to 6 decimals as manifest summaries. The control `.npz` holds the exact tick data:
`t` (100 Hz) and one array per control. All sources of a scenario have equal length.

## Changes

- Before measurement: contact and voices originals use control block 32, not 64. The training
  recordings were made with 32; against take 019 the residual is -77 to -115 dB at block 32
  and -8 to -32 dB at block 64.
- Before measurement: the ceiling from repeated originals went into the formula. The plan
  shown to the user listed it separately. Without it, random sounds could not be compared
  with deterministic ones in one overview.
- Before measurement: the two dancer voices were added, because the user asked for all
  cloned models.
- Before measurement, after review 1 (gpt-6.3-astra, REJECT): the ceiling score was replaced
  by an energy distance, because it could favour a less faithful clone. In a simulation with
  known answers (24 levels, 20 bands, response spread twice the noise) a replica scores 100,
  a replica with an offset 93, half the response 62, and a sound ignoring the control -2.
  Feature definitions, note bands, rendering, long touches, failed gong attempts and the
  manifest were made exact. The old-contact ranking became a hypothesis.
- Before measurement, after review 2 (gpt-6.3-astra, PASS WITH CHANGES): E(null) no longer
  treats neighbouring frames of one seed as independent, which biased it for few holds; the
  reversed clone gets as many seeds as the forward one, because E depends on that number.
- Before any result was seen: the control map was added to section 5, at the user's wish to
  see similarity per control step and feature. It changes no score.
- After results were seen: section 2 now states the sample lags exactly (whisperingCanopy gate
  128 samples, not 64; root, touch trigger and timer 64 samples after the gate). The renders
  already used these lags.
- After results were seen: section 2 now states that the fidelity of the offline
  whisperingCanopy original is not confirmed.
- After results were seen: section 4 now states what the code already did (mel filters, complete
  frames, floor from seed-averaged holds, note band edges, sharpness below 0.1 sone). No score
  changes.

- After results were seen: the voice programmes of sections 2 and 3 were replaced. The old ones
  set zone weights independently of x and y, so most `levels` holds were inputs the room cannot
  produce. Controls now come from the installation's tracker and room; `levels` labels are zone
  or zones, x and y. The models and `compare.py` are unchanged, so the change of the voice
  scores is not a model improvement. No longer covered: single zones on the wrong side or at
  y 0.5, direct pad-pulse and glass-reed fades, speed without movement, speeds above about
  1.9 m/s. Added: two- and four-zone holds and real silence. The contact programmes are
  unchanged.

## Review results

Independent review, 2026-12-30: the synthetic checks of section 6 (a copy scores 100, +-6 dB
gain, semitone shift, removed and added partial) passed, and an independent recomputation from
the audio reproduced the overall scores within 0.2.
