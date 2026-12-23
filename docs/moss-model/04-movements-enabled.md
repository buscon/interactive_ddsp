# Moss and Mist: the three movements switched on

**Status:** enabled in `third_party/polyddsp/configs/multivoice/mossAndMist.yaml`, exported and checked offline. No training was done. The final judgement is by listening.

## What was enabled

`pitch_drift`, `noise_flutter` and `slow_breathing`, the combination accepted in [03-sustained-touch-ablation-results.md](03-sustained-touch-ablation-results.md). They are applied to the existing checkpoint (step 14,000, SHA-256 `b396bec850036010512407676f5415325ef02cb395775e5409925be8e1140f33`).

**They are not random.** All three are fixed-rate sine LFOs with fixed starting phases. They restart from each reset, so the same controls give the same movement every time. The original patch uses slowly varying noise, so the model's movement does not rise and fall at the same moments as a recording.

| Movement | Acts on | Depth (p = mapped proximity, t = seconds of touch) | Rates (Hz) |
|---|---|---|---|
| pitch drift | pitch of the five continuous voices | p × (0.01 + 0.006 t), at most 0.15 (ratio) | 0.11, 0.17, 0.23, 0.31, 0.41 |
| noise flutter | level of the continuous noise (gain kept in 0.35 to 1.65) | three terms of 0.18 p each | 2.3, 3.7, 5.9 |
| slow breathing | level of the whole continuous layer (gain at least 0.25) | 0.175 p | 0.2 |

The touch layer is unchanged: its renders are sample-identical with the movements on and off.

The config is also the training config. A new training run with it would train **with** the movements on. The checkpoint above was trained with them off; to reproduce that run, remove the three lines.

This export deliberately differs from the rule in NNAR_EXPORT.md to use the training config: the movements add no weights.

## Limits and results

The limits were fixed before the export. Validation takes are curves 004, 011 and 017; test takes 007, 014 and 020 were not opened. CPU, seed 0.

| Measure | Limit | Movements off | Movements on | Result |
|---|---|---|---|---|
| validation loss | at most 8.1210 (5 % above 7.7343) | 7.7356 | 7.9659 (+3.0 % on 7.7343) | pass |
| loudness correlation | at least 0.948 | 0.9582 | 0.9563 | pass |
| missed onsets (12 isolated touches) | none | 0 | 0 | pass |
| level movement closer to the recording on every long hold | yes | see below | see below | pass |
| export against Python, largest sample difference, PyTorch 2.3.1 | at most 1e-4 | | 6.0e-07 | pass |

The loudness error (median) rises from 1.19 to 1.39 dB. The median absolute onset error stays at 0.125 ms.

### Movement on the longest hold of each validation take

The level result also holds on the 5.7 s hold in take 017 (recording 1.16 dB, off 0.14, on 0.74).

Measured from 2 s after the touch starts to its end. Level: standard deviation of the 250 ms RMS level of the mix. Pitch: standard deviation, in cents, of the strongest spectral peak near the root (H1) and near twice the root (H2) of the continuous layer, in 0.5 s windows every 0.25 s.

| Take (hold) | | Recording | Off | On |
|---|---|---|---|---|
| 004 (11.1 s) | level, dB | 1.12 | 0.41 | 1.23 |
| | H1 pitch, cents | 48 | 0 | 60 |
| | H2 pitch, cents | 18 | 0 | 63 |
| 011 (17.8 s) | level, dB | 1.28 | 0.25 | 1.04 |
| | H1 pitch, cents | 105 | 0 | 96 |
| | H2 pitch, cents | 40 | 0 | 88 |
| 017 (26.7 s) | level, dB | 1.21 | 0.36 | 1.05 |
| | H1 pitch, cents | 123 | 0 | 128 |
| | H2 pitch, cents | 105 | 0 | 127 |

The size of the H1 movement is near the recording's. H2 moves more than in the recording on all three holds, by up to about 3.5 times (take 004). These figures measure how much the pitch moves, not whether it moves at the same moments.

## Other checks

- Export with noise, same random numbers as Python: difference 0. Noise level per octave over 32 runs: within 0.06 dB.
- The noise-free export inside scsynth (offline, buffer sizes 64, 512 and 2048): largest difference 4.8e-07.
- Tests: 188 passed and 45 skipped in the export environment (including the export tests); 151 passed and 44 skipped in the training environment.

## Not verified

- Live playback with `nn.ar` and a physical controller.
- The exported file with noise inside SuperCollider (the offline check takes only noise-free files).
- Anything on the test takes.
- The upper-harmonic safeguard noted in the earlier documents.
