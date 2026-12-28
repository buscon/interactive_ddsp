# V2 Wild export and matched V2 / Wild listening set (2026-12-28)

**Verdict: PASS (exit code 0)** for model `v2-wild-20261228c` (Wild output
offset -4 dB): 149 of 176 checks pass and 27 are informational (V2 headroom).
The headroom PASS holds for one seed (1234567) only, see Limitations. These are
signal measurements, not a judgement of the sound; nobody has listened. They say
nothing about real-time or forestPad behaviour. Do not deploy.

The user approved lowering Wild by 1 dB, from a -3 dB to a -4 dB output offset,
to reduce the clipping risk with other seeds (commit `7a096bf`). The -3 dB
outputs (`…20261228b`, model `82ed7962…`) are **superseded but kept**. The
failed first export (`candidates/` and `listening/v2-wild-20261228`, model
`ee0a9ee4…`, 4 Wild headroom checks failed) is superseded and is being deleted
at the user's request.

Source commit: `7a096bfe24c5628ddfd3a80a9453ee0a2a079855` (worktree clean during
export and comparison). Torch 2.3.1+cpu.

## Commands

Run from the repository root, with the trusted-writer precondition that the user
approved (see `seawaves/WILD_MODEL.md`).

```sh
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/home/marcello/data/seawaves_ddsp/venv-export/bin/python

$PY -m seawaves.export.build_wild --trusted-writer \
  --output-dir /home/marcello/data/seawaves_ddsp/candidates/v2-wild-20261228c

$PY -m seawaves.eval.compare_wild \
  --candidate /home/marcello/data/seawaves_ddsp/candidates/v2-wild-20261228c/seaWaves_wild.ts \
  --candidate-sha256 6b2e6b5026ddcc5f98b1addb14a691bb24f3dbf224f219dd9f293186184f96a5 \
  --output-dir /home/marcello/data/seawaves_ddsp/listening/v2-wild-20261228c \
  --trusted-writer
```

The export exited 0. The comparison exited 0 after 233 s.

## SHA-256

| File (under `/home/marcello/data/seawaves_ddsp/` unless stated) | SHA-256 |
|---|---|
| `candidates/v2-wild-20261228c/seaWaves_wild.ts` | `6b2e6b5026ddcc5f98b1addb14a691bb24f3dbf224f219dd9f293186184f96a5` |
| `candidates/v2-wild-20261228c/manifest.json` | `9a17dc1b4b9e5e44f1a325250a689046fd233c5b66f9f7c47d215fe1756dd2ad` |
| `candidates/v2-wild-20261228c/ATTRIBUTION.md` | `106f18a141433fe5e4e628b3de6c607077c23d337212705b83d397d76c3dd395` |
| input `candidates/v2-20261224/seaWaves_v2.ts` | `9b036ba60bfe0cf0f6aec9c423769d6e84743fc700a27c48fbced73da0d614fb` |
| input `bank.pt` | `e731dcaa50672a61ad874fc81ddc4b3feeb60744cedb5d09ad6c464e78ee4e10` |
| input `stats.json` | `229da30e1345ad710038e1398c12a304fdbfb82c7e2b54d280fddc9eed1937f4` |
| input `models/seaWaves.ts` | `31cc8782263479990d5ad604e91f58615c235141b94971f4d841f2b5fa09874a` |
| input repository `seawaves/design.json` | `ef966db15d41a88514bf1c670ead24fd8350fcab818965120e9fa99619f2b995` |
| `listening/v2-wild-20261228c/key.json` | `efca27f0489761eb04de9f54b33221ea09dbd011ad154cff0e9724e84f4f766f` |
| `listening/v2-wild-20261228c/metrics.json` | `eda23f952b678fca9eb3fd063d501d2e967b6df47014bc7eedc31f5fba06f1b1` |
| `listening/v2-wild-20261228c/completion.json` | `efa0b96cda0186196c6d1e9612445bfffd4528093d0f744410d4dcb155315a3e` |
| `listening/v2-wild-20261228c-v2-minus4dB/SHA256SUMS` | `dddba3b8d527d6d99f2ab50180c77f55839b47ed9c65dac34a5ca2e904662ce9` |

Seed 1234567, 48 kHz, callbacks of 1024 samples, latency 192 samples, gain
+1.7575876641916413 dB.

## Measurements from the new WAVs

Own script, not `compare_wild` functions; windows are control time plus 192
samples. "-3 dB set" means `v2-wild-20261228b`. Scripts and logs of this run:
`/home/marcello/data/seawaves_ddsp/records/20261228-task6/task6-scratch/`.

All 87 Wild audio files equal the -3 dB files times 10^(-1/20) (largest sample
difference 9.1e-7; RMS differs by -1.00000 dB in each of the 58 non-silent
files). The V2 samples are identical to those of the -3 dB set.

### Peaks

174 audio WAVs (CONTROL files excluded). **No sample is over -1 dBFS in any.**

* Highest Wild mix: -2.716 dBFS (`shortlist/6_continuous_hold_WILD.wav`, the
  same signal as `09_continuous_hold/both`; -3 dB set: -1.716). Margin to
  -1 dBFS: 1.72 dB.
* Highest Wild stem: -2.467 dBFS
  (`09_continuous_hold/touch_only/wild__waves.wav`; -3 dB set: -1.467).
* Highest V2 file: -1.708 dBFS (`shortlist/4_release_while_near_V2.wav`).

| Scenario | Stream | V2 mix peak dBFS | Wild mix peak dBFS |
|---|---|---|---|
| 01_far | all three | silent | silent |
| 02_near | both, proximity_only | -11.05 | -15.05 |
| 02_near | touch_only | silent | silent |
| 03_approach_withdraw | both, proximity_only | -11.79 | -15.78 |
| 03_approach_withdraw | touch_only | silent | silent |
| 04_touch_only | both, touch_only | -6.96 | -5.35 |
| 04_touch_only | proximity_only | -9.10 | -13.10 |
| 05_combined | both | -1.71 | -4.01 |
| 05_combined | proximity_only | -9.22 | -13.22 |
| 05_combined | touch_only | -6.43 | -4.58 |
| 06_interaction_scripted | both | -4.63 | -5.56 |
| 06_interaction_scripted | proximity_only | -10.60 | -14.60 |
| 06_interaction_scripted | touch_only | -9.78 | -6.53 |
| 07_long_hold | both, touch_only | -4.69 | -6.08 |
| 07_long_hold | proximity_only | -11.07 | -15.07 |
| 08_low_proximity_steps | both, proximity_only | -21.76 | -25.64 |
| 08_low_proximity_steps | touch_only | silent | silent |
| 09_continuous_hold | both, touch_only | -4.69 | -2.72 |
| 09_continuous_hold | proximity_only | -6.89 | -10.89 |

### Impact over a hold (`09_continuous_hold/both` wave stem)

RMS of the first 100 ms of each wave (dB), averaged per 10 s of the hold. Wave
start times are computed from the schedule in `seawaves/WILD_MODEL.md`. The
review's criterion is a rise of at least 1.5 dB from the first window to the
last.

| Window | 0-10 s | 10-20 s | 20-30 s | 30-40 s | Rise |
|---|---|---|---|---|---|
| Waves | 6 | 10 | 14 | 16 | |
| This set (-4 dB) | -16.63 | -15.93 | -15.49 | -14.91 | **+1.72 dB** (met) |
| -3 dB set | -15.63 | -14.93 | -14.49 | -13.91 | +1.72 dB |

The reviewer predicted a mean rise of 2.23 dB over 24 other seeds with the same
mapper code (prediction, not measured here).

### Attack and decay (`04_touch_only/both` wave stem)

Levels are wave RMS minus the RMS of the same model's background stem over the
touch. Decay times are from onset to where 20 dB and 40 dB of the energy remain
below (backward-integrated energy, V2 up to 6 s, Wild up to 2.2 s).

| Touch (s) | Model | 0-5 ms | 0-20 ms | 0-100 ms | -20 dB | -40 dB |
|---|---|---|---|---|---|---|
| 1.0-1.2 | V2 | -60.9 dB | -38.4 dB | -5.7 dB | 0.36 s (*) | 0.39 s (*) |
| 1.0-1.2 | Wild | +12.3 dB | +17.8 dB | +21.8 dB | 0.31 s (*) | 0.38 s (*) |
| 11-14 | V2 | -67.8 dB | -46.6 dB | -17.1 dB | 3.05 s (*) | 3.17 s (*) |
| 11-14 | Wild | +9.7 dB | +9.3 dB | +10.9 dB | 0.71 s | 0.87 s |
| 19.5-20.5 | V2 | -54.3 dB | -38.6 dB | -10.8 dB | 1.09 s (*) | 1.18 s (*) |
| 19.5-20.5 | Wild | +9.7 dB | +15.9 dB | +17.6 dB | 0.67 s | 0.88 s |

(*) Cut off by the 200 ms master release after the touch ends; not the wave's
own decay.

* Wild is above the background in the first 5 ms; V2 is far below it.
* With a 20 ms envelope, the two uncut Wild waves reach -40 dB 805-849 ms after
  their maximum (82-132 ms after onset).
* The single V2 wave of scenario 09 (no release) has its maximum 0.60 s after
  onset and reaches -40 dB 4.03 s after that.
* A 0.2 s tap is silent after about 0.4 s in both models.
* All values in this table and these points are the same as in the -3 dB set:
  wave and background both moved by 1 dB.

### Proximity steps (`08_low_proximity_steps/both` mix)

Energy share at or above 1 kHz. The difference in dB is
10 log10(Wild share / V2 share).

| Proximity | V2 level dBFS | Wild level dBFS | V2 share | Wild share | Wild - V2 |
|---|---|---|---|---|---|
| 0.1 | -45.33 | -49.33 | 0.79 % | 0.27 % | **-4.70 dB** (-0.52 pp) |
| 0.2 | -43.72 | -47.72 | 0.72 % | 0.50 % | **-1.60 dB** (-0.22 pp) |
| 0.3 | -36.39 | -40.41 | 0.41 % | 0.54 % | +1.19 dB (+0.13 pp) |
| 0.4 | -40.66 | -44.64 | 1.10 % | 2.39 % | +3.36 dB (+1.29 pp) |
| 0.5 | -35.97 | -39.97 | 1.19 % | 4.11 % | +5.40 dB (+2.93 pp) |

* From 0.1 to 0.5 the share rises about 11.8 dB in Wild and 1.8 dB in V2.
* Against V2, Wild has less energy above 1 kHz at 0.1 and 0.2 and more from 0.3
  up. The absolute shares stay small.
* Wild is 4 dB quieter than V2 here (the output offset); the shares are the same
  as in the -3 dB set. The levels do not rise
  monotonically because the source recording moves. The level response to
  proximity alone is in `wild_proximity_levels` (2.15-2.27 dB per step).

### Continuous hold, other quantities (`09_continuous_hold` wave stem)

| Quantity | V2 | Wild early | Wild late |
|---|---|---|---|
| Stem RMS, 2-12 s and 32-42 s | -24.55 dB early, silent late | -23.14 dB | -17.54 dB |
| Energy above 1 kHz, same windows | 8.76 % early | 8.71 % | 15.61 % |
| Stem peak, same windows | -4.63 dB | -6.32 dB | -2.66 dB |
| Per wave, first 100 ms, share above 1 kHz (hold 0-10 s and 30-40 s) | | 5.85 % | 12.52 % |
| Mean wave interval (same) | one wave only | 1.742 s | 0.625 s |

My audio onset detector (20 ms power jump above 6 dB) finds 3, 3, 5, 5, 7, 7,
8, 8 Wild waves per 5 s from 2 s (46, as `wild_rendered_hold_events`). The
count depends on the threshold (3 dB gives 60, 9 dB gives 42). The V2 stem is
exactly zero in the late windows: V2 does not repeat waves during a hold.

### Roughness and the 30 s cap

Not re-measured on this set. Measured by the Opus check of the **-3 dB set**
(same mapper code, output offset 1 dB higher). Roughness slope in dB over the
hold:

| Window | 0-10 s | 10-20 s | 20-30 s | 30-40 s |
|---|---|---|---|---|
| Above 1 kHz | 0.05 | 0.77 | 0.94 | 1.44 |
| Full band | -0.01 | 0.41 | 0.80 | 0.99 |
| Design | 0.21 | 0.70 | 1.23 | 1.53 |

The growth is present but subtle. After 30 s the wave interval stays at 156-157
frames (about 0.625 s). In that set the level difference from the first export
stayed at -1.32 dB and brightness within about 0.1 dB of it.

### Onset level

Weakest Wild onset (`weakest_onset_db_re_near`): +8.96 dB
(`06_interaction_scripted/touch_only`); the other reported values are +10.64 to
+11.09 dB. The check's minimum is -10 dB.

## Listening layout

`/home/marcello/data/seawaves_ddsp/listening/v2-wild-20261228c/`:

* `<scenario>/<stream>/` with `v2.wav`, `wild.wav`, `v2__background.wav`,
  `wild__background.wav`, `v2__waves.wav`, `wild__waves.wav`.
* Scenarios: `01_far`, `02_near`, `03_approach_withdraw`, `04_touch_only`,
  `05_combined`, `06_interaction_scripted`, `07_long_hold`,
  `08_low_proximity_steps`, `09_continuous_hold`. Streams: `both`,
  `proximity_only`, `touch_only`.
* `shortlist/` with `_V2.wav`, `_WILD.wav` and `_CONTROL.wav` for
  `1_proximity` (03), `2_touch_decay` (04), `3_long_hold_and_release` (07),
  `4_release_while_near` (05), `5_low_proximity_steps` (08),
  `6_continuous_hold` (09), all from stream `both`.
* `key.json`, `metrics.json`, `completion.json`, `ATTRIBUTION.md`,
  `ATTRIBUTION_WILD.md`, `POLYDDSP_LICENSE.txt`.

`/home/marcello/data/seawaves_ddsp/listening/v2-wild-20261228c-v2-minus4dB/`:
level-matched V2 for listening, since the Wild outputs are 4 dB lower. It holds
the 81 `v2*.wav` files of the scenario folders and the 6 V2 shortlist files,
same relative paths and names, each sample times 10^(-4/20), float32 WAV. No
RMS matching, no CONTROL files; with `README.txt`, `ATTRIBUTION_WILD.md` and
`SHA256SUMS`. All 87 copies were read back and equal float32(source x gain).

## Limitations

* **`_CONTROL.wav` files are control signals. Do not play them on speakers.**
* **The headroom PASS holds for seed 1234567 only.** In the reviewer's
  in-memory test of scenarios 05 and 09 (stream `both`) at -4 dB, Wild exceeded
  -1 dBFS in 3 of 24 other seeds and clipped in none (V2: 5 and 2).
* Some historical `both` clips violate the rule "touch iff proximity > 0.98":
  `key.json` of this set gives 20.0 s in `02_near`, 6.4 s in
  `03_approach_withdraw`, 31.6 s in `05_combined` and 3.8 s in
  `06_interaction_scripted`. It also flags `proximity_only` streams, which are
  counterfactual by design.
* `proximity_only` and `touch_only` are counterfactual isolated controls.
* **A touch dropout restarts the 30 s build-up.** One 4 ms frame with proximity
  at or below 0.98 resets the hold; the rule has no hysteresis. Whether the real
  sensor dips like this during a hold has not been tested.
* A new touch within 0.5 s of the last wave starts no wave; if it is then held,
  the next wave comes after about 2.25 s.
* The export relies on the trusted-writer precondition; it does not protect
  against another process of the same user.
