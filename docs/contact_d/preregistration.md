# Contact D preregistration

Fixed before any training of this model. Implemented in
`scripts/contact_d/evaluate.py` (`THRESHOLDS`); binding context is `INTERFACE.md`.
A change after training starts must be recorded here as a deviation, with the reason,
and results under the original rule must still be reported.

## Evidence scope

All data are synthetic development takes. The 12 validation takes also select the
checkpoint, so results are optimistic and are not held-out evidence. D1 025-030 stay
sealed. Passing the gates permits listening to the render; it does not establish
perceptual fidelity, live behaviour, or transfer to real recordings.

## Selection score (lower is better)

Per take: mean over STFT sizes 256, 1024, 4096 (Hann, hop size/4, magnitude divided
by the window sum, floored at 1e-5, natural log) of the mean absolute log-magnitude
difference, **plus** the mean absolute difference of the 20 ms RMS envelopes
(dB, floor -80 dBFS) divided by 20. `selection_score` is the unweighted mean over all
12 validation takes, and `inf` if any value is non-finite. `best.pt` is the minimum.
Noise is the seed-0 evaluation noise of the contract.

## Success gates (all must pass, per variant)

| gate | rule | justification |
|---|---|---|
| `finite_non_silent` | every take finite; RMS > -60 dBFS and >= target RMS - 12 dB | the pilot take 019 was 1.1 dB below target; 12 dB (a quarter of the amplitude) only rejects collapse |
| `pause` | pooled 20 ms frames: `both_paused_fraction > 0`; pause recall >= 0.50; false-pause fraction <= 0.10 (paused = <= -60 dBFS) | the pilot had 2.7 % target pause frames and reproduced none; recall 0.5 means most pauses are reproduced, the false-pause limit stops a mostly silent model from passing |
| `control_responsiveness` | against each of `time_shifted`, `fixed`, `donor`: mean score at least 5 % lower with aligned controls, and lower on >= 10 of 12 takes | 10/12 has one-sided sign-test p = 0.019 (9/12: 0.073); the 5 % floor excludes consistent but negligible differences. It is a chosen minimum, not an estimated effect |
| `streaming_equals_offline` | max abs difference <= 1e-5, on CPU and on the evaluation device, chunk sizes 1, 3, 10, 50, 137 frames repeating | the contract tolerance |
| `beats_mean_spectrum_baseline` | score at least 10 % lower than the baseline, and lower on >= 10 of 12 takes | the pilot's 20 ms envelope MAE was 34 % below a constant-level predictor (4.30 vs 6.48 dB), so 10 % on the combined score is a low bar |

If no target frame in validation is paused, `pause` fails (nothing was demonstrated).

## Baseline

`mean_spectrum`: seed-0 noise filtered to the mean power spectrum (4096-point Hann,
hop 2048) and mean-square level of the **train** takes. It ignores controls. The
per-take constant-level envelope MAE is reported for information only.

## Control interventions

Targets and noise are unchanged; only the model controls change.

- `time_shifted`: all columns rolled circularly by 500 frames (5 s).
- `fixed`: constant train-mean proximity, train-majority validity, gong 0.
- `donor`: controls of the next validation take (cyclic, sorted by id) from a different family.
- `gong_removed` (3ch only): gong column zeroed. Reported, not gated; no claim that the
  gong input helps is made from the gates alone.

## Variants and claims

- **2ch** is the only variant compared with the earlier 2ch pilot, and only on take
  `contactD_curve_019` (the pilot's single render): 20/50 ms envelope correlation and
  MAE, 20 ms both-paused fraction, 50 ms envelope range, energy >= 1250 Hz. Pilot numbers
  are frozen in `PILOT_2CH`. One take: descriptive, no significance claim, not a gate.
- **3ch** (primary per the contract) is gated and reported separately, with no pilot comparison.
- Pilot audio is never offered as a candidate.

## Listening excerpts

Chosen from 3ch validation **controls only**, identical for both variants. Windows of
500 frames (5 s) starting every 100 frames. Categories are filled in this order, no
window overlapping an earlier choice; ties go to the lowest take id, then earliest start:

1. `gong_strikes`: most gong frames.
2. `pause_dropout`: largest fraction of invalid-tracking frames.
3. `movement`: largest summed absolute proximity change between consecutive valid frames.
4. `sustained_hold`: fully valid window with the smallest proximity standard deviation.

A category whose value is zero everywhere is reported as absent, not substituted.
`pause_dropout` is a control dropout; it need not coincide with an audio pause.

## Disclosure: grey-box prior (added before any training, from the T4 review)

- `ContactModel` is instrument-specific. Oscillator pitches, gong ratios, the
  distance to pulse-rate curve, zone edges and the 20 Hz dropout median/hold are
  fixed priors from the instrument's synth source, stored in `model_config`.
  Amplitudes, bell widths, pulse offset and 2-channel strike excitation are learned.
  Good pulse timing is therefore built in, not evidence of learning.
- The descriptive 2-channel comparison with the `contact-d-mse-20261221` pilot is
  not equal-prior: the pilot has weaker priors.
- Transfer to other instruments or rates requires changing these priors.

## Deviation 1 (post hoc, 2026-12-22): float64 recurrence for streaming stability

Made **after** training and after seeing the 3ch gate fail. No threshold, gate, split,
checkpoint or parameter changed, and nothing was retrained.

**Original result (stands as the preregistered result of the trained float32 model):**
3ch FAILED `streaming_equals_offline`: max abs difference 2.78e-5 on CUDA (> 1e-5),
4.62e-6 on CPU (`eval-3ch.json`). 2ch passed (7.5e-7 CUDA, 1.3e-6 CPU).

**Diagnosis:** only `contactD_curve_023` exceeded the limit. After the 5.25 s gong the
learned GRU briefly amplified float32 rounding differences between chunk lengths
(from about 1e-6 to 8e-4 within 0.8 s); with cuDNN disabled the maximum was 7.5e-6.

**Change (`scripts/contact_d/model.py`):** the encoder and GRU are evaluated in float64;
`state["hidden"]` is float64 (a float32 state is still accepted). Weights and
`state_dict` are unchanged; the decoder and audio path stay float32. The now unneeded
TF32 context manager was removed.

**Re-evaluation** of the same checkpoints on the same 12 validation takes, CUDA
(`eval-{3ch,2ch}-streamfix.json`, written beside the old reports; `model.py` sha256
`73f6d428e25e65f8186953baa0f5da23012b682f10df956d2371e26fc23d607b`):

| | 3ch before | 3ch after | 2ch before | 2ch after |
|---|---|---|---|---|
| streaming max diff, CUDA | 2.78e-5 (FAIL) | 4.77e-7 | 7.5e-7 | 5.36e-7 |
| streaming max diff, CPU | 4.62e-6 | 2.83e-7 | 1.3e-6 | 4.02e-7 |
| selection score | 0.1320995 | 0.1320995 | 0.1490273 | 0.1490276 |
| all gates | FAIL | pass | pass | pass |

Offline audio against the earlier renders (`listen-3ch`, `listen-2ch`, full takes):
largest sample difference 8.6e-5 (3ch, take 037) and 1.9e-5 (2ch); difference energy at
least 84 dB below the signal on every take. The earlier renders were not replaced.

**Limits:** the passing 3ch result is post hoc on the same development data. float64
makes the seed error much smaller; it is not a proof that no weights or inputs can
amplify it past the tolerance. TorchScript was checked with torch 2.15 only, not
libtorch 2.3.0 or nn.ar. A CUDA training step (batch 4, 20 s segments) takes about
0.18 s instead of 0.008 s in this measurement.

## Deviation 2 (2026-12-29): note levels and start phases, new 3ch training

Fixed **before** the new training, but after seeing the first 3ch result fail on pitch.
The earlier result and checkpoint stand unchanged.

**Problem:** the first 3ch model (step 12000, score 0.1321) passes all earlier gates but
plays wrong bass notes: beyond about 2.3 m, 69 Hz is about 20 dB too quiet and 82 Hz up
to 26 dB too loud. The longest STFT window (85 ms) cannot separate notes 13 Hz apart, and
the fixed start phases of the oscillators did not match the data.

**Changes**
- *Note error:* peak-amplitude level (full-scale sine = 0 dB, floor -60 dB) of the seven
  note fundamentals (69-247 Hz) in 0.75 s Hann windows every 0.25 s; mean absolute
  difference in dB over notes, windows and takes (`evaluate.note_error`).
- *Training loss and checkpoint selection:* score as above + 0.1 * note error / 20.
  `selection_score` itself is unchanged and reported separately.
- *Start phases* of six note fundamentals, fitted on the 36 **train** takes only
  (`note_phases` in `configs/contact_d.yaml`). 247 Hz keeps its default: the third partial
  of 82 Hz lies 0.28 Hz away. Without the key a model is identical to before.
- *New gate `bass_notes`* (12 validation takes pooled, from 0.5 s): (a) in at most 2 % of
  windows the model has 82 Hz above 69 Hz while the target has not, counted where the
  model's 82 Hz is above -50 dB, so that inaudible residue in pauses does not count (the
  fraction at any level is reported too); (b) median absolute level error at most 3 dB for
  each note, over windows where the target is above -50 dB; notes with fewer than 20 such
  windows are reported only.
- *Run criteria:* one-batch overfit test: note error after 300 steps at most half of the
  first step. Full run: all gates pass and `selection_score` at most 0.139.
- *Attempts:* seed 0, 20000 steps. At most one further attempt, with note weight 0.3,
  reported as a second attempt.

**Limits:** the same 12 takes select the checkpoint and judge it, and they revealed the
problem, so the result is optimistic. The sealed takes stay sealed.
