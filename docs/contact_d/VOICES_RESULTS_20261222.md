# Contact D: participant voices and live export (2026-12-22)

Local branch `orch/contact-d-voices-live`. Not pushed, not merged.

## Voices (two stereo models, 30000 steps each, seed 0, training commit 00d5614)

| | voice0 | voice1 |
|---|---|---|
| Val score (lower is better) | 0.0120 (step 29500) | 0.0160 (step 26000) |
| Train-only mean-spectrum baseline | 0.327 | 0.411 |
| Priors plus fitted constant timbre (1500-step ablation, upper bound) | 0.152 | 0.251 |
| Untrained, with priors | 1.06 | 1.57 |
| `best.pt` SHA-256 | `36b04887…` | `7eb324b2…` |
| pause gate | not testable (9 frames) | not testable (38 frames) |
| stereo_image gate | not testable | pass |
| Overall | NOT a passing candidate | NOT a passing candidate |

Control responsiveness, streaming and baseline gates pass for both. Scores, stereo error,
control interventions and CUDA streaming were reproduced independently (CPU streaming,
finite/non-silent and silent-before-activation gates were not re-run). No leakage found.

### Read the scores with care
- The voices come from a deterministic synth without noise, and the model has nearly the same
  structure and input stream. This is close to system identification.
- Pitches, scale, partial ratios, glide and LFO rates are built in. With a fitted constant
  timbre alone the priors already beat the baseline by 53 % / 39 %.
- Pairs 033/034, 037/038 and 053/054 have nearly identical controls: about 9 distinct val
  cases from 5 families, and these takes also selected the checkpoints.
- `/uwb/strike` bell and gong are not modelled; mixes have no limiter.

## 3-channel shared model
- Streaming fix (float64 recurrence) is post hoc: preregistration.md, Deviation 1.
- nn.ar export runs in real scsynth (libtorch 2.3.0): see `live.md`. Not tested with real
  speakers or sensors, under packet jitter or in long sessions.

## Files (outside the repository, under `/home/marcello/contact-d-v3-runs/`)
| Path | Content |
|---|---|
| `train-voice0/`, `train-voice1/` | checkpoints and logs |
| `eval-voice0.json`, `eval-voice1.json` | gate reports |
| `listen-voices/` | full val takes, each stream alone and mixed |
| `selection-voices/` | short excerpts to audit; start with `README.txt` |
| `export-3ch/contact_d_3ch.ts` | nn.ar model, SHA-256 `ca7c66bf…` |
| `selection-live/` | same excerpts rendered through scsynth |

D1 takes 025-030 remain sealed.
