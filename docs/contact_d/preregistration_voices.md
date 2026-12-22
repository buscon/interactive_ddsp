# Contact D participant voices: preregistration

Written on 2026-12-22, before any training of a voice model on real data. Implemented
in `scripts/contact_d/voice_evaluate.py` (`THRESHOLDS`); binding context is
`INTERFACE_VOICES.md`. A change after training starts must be recorded here as a
deviation, with the reason, and results under the original rule must still be reported.

## Scope of the evidence

Synthetic simulated data. The 12 validation takes per voice also select the
checkpoint, so results are optimistic and are **not held-out**. Offline renders, not
live (no libtorch or nn.ar test), not perceptual. D1 025-030 stay sealed.
`/uwb/strike` (bell, gong) and the installation's mixer limiter are not modelled.

## Grey-box priors (disclosed here and in render provenance)

Fixed, from `dance_voices.scd` (uwb_synth 811bca4) or chosen structurally: root per
voice (130.81 / 261.63 Hz), the eight scale degrees selected by `x`, the partial
ratios of the four instruments, the pitch glide, the LFO rates and which instrument
each acts on, the control-memory time constants, the rest x/y before the first motion
message. Learned: partial balance and phase, levels, envelopes, filters, tremolo
depth, stereo image, the 2 s reverb impulse response and its amount. Correct pitch,
partials and modulation rates are built in and are **not evidence of learning**.

## Models, training and checkpoint selection

One model per voice (0 and 1), stereo 48 kHz, 36 train takes, no fitted
normalization. Seed 0, deterministic, whole 20 s takes, batch 4, Adam, cosine
schedule, 30000 steps (bounds 50000 steps and 6 h per voice). Measured on synthetic
input on an RTX 5090: 0.106 s/step, 7.8 GiB, about 1 h per voice. The loss is the
score below with soft floors, applied to each channel.

`best.pt` is the checkpoint with the lowest selection score over the 12 validation
takes, checked at step 1, every 500 steps and at the last step. Non-finite loss,
gradient or validation output aborts the run.

## Score (lower is better)

Per take: the mean over the two channels of `evaluate.take_score` (multi-resolution
log-magnitude STFT L1 at 256, 1024, 4096, plus 20 ms RMS envelope dB L1 / 20).
Selection score: unweighted mean over the 12 validation takes; `inf` if non-finite.

## Gates, per voice

Each gate is `pass`, `fail` or `not_testable`. **`not_testable` counts as not passed.**
The overall verdict is "passed" only if every gate passes. The evaluation of record
runs with `--device cuda`.

| gate | rule |
|---|---|
| `finite_non_silent` | every take and **each channel**: finite, RMS > -60 dBFS and >= target channel RMS - 12 dB. If a target channel is at or below -60 dBFS, the model channel must be too |
| `silent_before_activation` | output exactly 0 on both channels before the first active frame of each take. Not testable if every take is active from frame 0 |
| `pause` | 20 ms frames of both channels **from the first activation on**, pooled: target paused = <= -60 dBFS; pause recall >= 0.50 and false-pause fraction <= 0.10. Not testable with fewer than 50 target paused frames |
| `stereo_image` | 20 ms left-minus-right level difference (dB), on frames where the target is audible in either channel: pooled mean absolute error <= 3 dB, **and** per-take mean-difference error <= 1.5 dB on >= 10 of 12 takes. Not testable if a centred mono output would pass the same rule |
| `control_responsiveness` | against each of `time_shifted`, `fixed`, `donor`: mean score >= 5 % lower with aligned controls, and lower on >= 10 of 12 takes |
| `streaming_equals_offline` | max abs difference <= 1e-5, both channels, CPU and device, chunks of 1, 3, 10, 50, 137 frames repeating |
| `beats_mean_spectrum_baseline` | score >= 10 % lower than the baseline, and lower on >= 10 of 12 takes |

Thresholds shared with the shared-sound model are those of `preregistration.md`, with
the same justification. The stereo limits are chosen minima, not measured perceptual
limits; 3 dB allows for a learned reverb tail that is not sample-matched to the synth's.

### Pause behaviour

The voices are active in about 99.5 % of frames and the only inactive frames seen so
far are at take start. Silence there is guaranteed by the model's construction, so
`silent_before_activation` checks the implementation only, and those frames are
excluded from `pause`. **`pause` is therefore expected to be `not_testable`, and no
pause, release or re-activation behaviour may be claimed to be validated.** With that
expectation the overall verdict cannot be "passed"; the render is then marked
`GATES_FAILED.txt`, listing the gate as not testable rather than failed.

### Zones

Validation is skewed (voice 0: 54 % of val frames in the pad zone; voice 1: 56 % in
the pulse zone). The gates pool all takes and are **not** applied per zone, so a pass
is a statement about that mixture and is dominated by the largest zone. Reported, not
gated, per dominant zone (argmax of the zone weights on active frames): the score
pooled over takes and channels for model and baseline, the frame fraction in val and
train, `sparsely_tested` (val fraction < 0.10) and `beats_baseline`. A zone that is
sparsely tested or does not beat the baseline is named in the render `README.txt` and
must be named with any result. No claim is made for such a zone.

## Baseline

Seed-0 noise filtered to the mean train power spectrum and level, fitted per channel
(train takes only). It ignores controls.

## Control interventions

Targets and noise are unchanged; only model controls change.

- `time_shifted`: all columns rolled circularly by 500 frames (5 s).
- `fixed`: constant train-mean controls, `active` set to the train majority.
- `donor`: controls of the next validation take (cyclic, sorted by id) from another family.

## What a failure means

- `finite_non_silent`, `control_responsiveness`, `beats_mean_spectrum_baseline` or
  `stereo_image` fails: the model is not a usable emulation of that voice. It may be
  listened to for diagnosis only, labelled as failed.
- `streaming_equals_offline` or `silent_before_activation` fails: implementation or
  numerical defect; no live use until fixed. Offline numbers stay as measured.
- A gate is `not_testable`: the property is unvalidated. It is not a model failure and
  not a pass.
- No retraining with changed settings, thresholds or splits without a recorded
  deviation. Each voice is reported separately; one voice passing says nothing about
  the other.

## Differences from `INTERFACE_VOICES.md` section 7

All add strictness; none relaxes a contract gate: `silent_before_activation` and
`stereo_image` are added; `finite_non_silent` is applied per channel; `pause` ignores
the frames before activation and needs 50 paused frames.

## Listening set

Layout of `INTERFACE_VOICES.md` section 8, written by `voice_render.py`. Windows are
chosen from controls only. For `05_zone_change`, a change is counted between two
consecutive frames that both lie inside the window.
