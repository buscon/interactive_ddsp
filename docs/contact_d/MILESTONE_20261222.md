# Milestone 2026-12-22: first DDSP model of a non-Sentire instrument

A DDSP model trained on paired recordings of the Contact D shared sound of
`uwb_synth` (Eman's UWB instrument, synth source frozen at commit `811bca4`).
The recordings are offline renders of simulated movements, not live performances.

## Scope

| Item | State |
|---|---|
| Shared Contact D sound (mono) | trained |
| Each participant's own voice (`danceZoneVoice`, four zone timbres) | not trained |
| Legacy bell and gong triggered by `/uwb/strike` | not trained, not in the recordings |
| Contact gongs J, A, B, C | not trained, only D was recorded |
| Mixer, limiter, reverb | not modelled |

The unused per-participant audio is already in the development `raw/*/stems.wav`
files (channels tag0 L/R, tag1 L/R, shared L/R).

## Data

36 training and 12 validation takes of 20 s (D1 001-024, D2 031-054).
D1 025-030 are sealed test takes; see `INCIDENTS.md`. The datasets are not in this
repository.

## Models

| | 2ch | 3ch |
|---|---|---|
| Controls (100 Hz) | proximity, tracking validity | plus gong impulse |
| Best step of 20000 | 19000 | 12000 |
| Validation score (mean-spectrum baseline 0.7216) | 0.1490 | 0.1321 |
| Preregistered gates | all pass | **fails** `streaming_equals_offline` |
| Gong strikes reproduced (of 13) | 12, plus 1 false | 13 |

3ch streaming difference on CUDA is 2.78e-5 (limit 1e-5; CPU 4.6e-6). The trained GRU
amplifies float32 rounding after the gong in take 023. It needs a new run before live use.
The threshold was not changed.

Both models are weak at 2.5-5 kHz. Pitches and bell pulse rate are fixed priors taken
from the synth source, so correct bell timing is not evidence of learning.
The validation takes also selected the checkpoints: these are not held-out results.

## Listening verdict (Marcello, 2026-12-22)

"the sounds is very close to the original and it reacts properly to the control signal".
The 3ch gong sounds like the original. In 2ch the gong in take 023 is almost missing and
take 037 has a gong that is not in the original. Silences are reproduced.

The listening clips cover the shared sound only and predate the listening-file rule in
`AGENTS.md` (all streams and sounds, together and separately).

## Files

Published here, in `milestone-20261222/`:

- `eval/`: gate results and provenance for both models
- `SHA256SUMS`: checksums of the full milestone set, including the files below

Not published: the two checkpoints and the listening clips. They derive from Eman's
instrument and are kept locally until Eman agrees to their publication.

## Reproduce

Training ran at commit `7779ec4`. Set `D1` and `D2` to the dataset folders; `--out`
must not exist and must be outside the repository.

```bash
python3 scripts/contact_d/train.py    --d1 "$D1" --d2 "$D2" --variant 3ch --out "$OUT/train-3ch"
python3 scripts/contact_d/evaluate.py --d1 "$D1" --d2 "$D2" --checkpoint "$OUT/train-3ch/best.pt" --out "$OUT/eval-3ch.json" --device cuda
python3 scripts/contact_d/render.py   --d1 "$D1" --d2 "$D2" --checkpoint "$OUT/train-3ch/best.pt" --out "$OUT/listen-3ch" --device cuda
```

## Not done

No live or SuperCollider export, nothing sent to Sentire or to Eman, sealed test not opened.
