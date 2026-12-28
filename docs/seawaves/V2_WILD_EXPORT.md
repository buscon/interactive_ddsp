# V2 Wild export and matched V2 / Wild listening set (2026-12-28)

**Verdict: FAIL (exit code 1).** 4 of 176 checks fail, all of them Wild
headroom (target: pre-clamp peak at or below -1 dBFS). 145 pass and 27 are
informational (V2 headroom). No code, gain, threshold or input was changed and
nothing was rerun. These are signal measurements, not a judgement of the sound,
and say nothing about real-time or forestPad behaviour. Do not deploy.

Source commit: `739fd8cb97ccf4f8bdd4634bc11691bb1e5366fe` (worktree clean
during export and comparison). Torch 2.3.1+cpu.

## Commands

Run from the repository root. Both used the trusted-writer precondition that
the user approved (see `seawaves/WILD_MODEL.md`).

```sh
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/home/marcello/data/seawaves_ddsp/venv-export/bin/python

$PY -m seawaves.export.build_wild --trusted-writer \
  --output-dir /home/marcello/data/seawaves_ddsp/candidates/v2-wild-20261228

$PY -m seawaves.eval.compare_wild \
  --candidate /home/marcello/data/seawaves_ddsp/candidates/v2-wild-20261228/seaWaves_wild.ts \
  --candidate-sha256 ee0a9ee4f45504106f7783bbd72b7a66534dc6b1890b7ac9c06afd06bc671c4e \
  --output-dir /home/marcello/data/seawaves_ddsp/listening/v2-wild-20261228 \
  --trusted-writer
```

The export exited 0. The comparison exited 1 after 232 s.

## SHA-256

| File (under `/home/marcello/data/seawaves_ddsp/` unless stated) | SHA-256 |
|---|---|
| `candidates/v2-wild-20261228/seaWaves_wild.ts` | `ee0a9ee4f45504106f7783bbd72b7a66534dc6b1890b7ac9c06afd06bc671c4e` |
| `candidates/v2-wild-20261228/manifest.json` | `177d8448237e0b701ae20658f9038d190e851e20a5b59e61faf6b5ba556fb35d` |
| `candidates/v2-wild-20261228/ATTRIBUTION.md` | `6e766f63f18f0f1e47081827f3b73e70531bdde20f89693982068f16befd41e6` |
| input `candidates/v2-20261224/seaWaves_v2.ts` | `9b036ba60bfe0cf0f6aec9c423769d6e84743fc700a27c48fbced73da0d614fb` |
| input `bank.pt` | `e731dcaa50672a61ad874fc81ddc4b3feeb60744cedb5d09ad6c464e78ee4e10` |
| input `stats.json` | `229da30e1345ad710038e1398c12a304fdbfb82c7e2b54d280fddc9eed1937f4` |
| input `models/seaWaves.ts` | `31cc8782263479990d5ad604e91f58615c235141b94971f4d841f2b5fa09874a` |
| input repository `seawaves/design.json` | `ef966db15d41a88514bf1c670ead24fd8350fcab818965120e9fa99619f2b995` |
| `listening/v2-wild-20261228/key.json` | `39e6d2c99866ca593752fbc23c27f8c307a5f360f4d48073cde3400729a6e137` |
| `listening/v2-wild-20261228/metrics.json` | `a2c9e81902c31304ea2a36872c6aa41f5d1e5dd48c928781cd978340ada0ed6d` |
| `listening/v2-wild-20261228/completion.json` | `cdcebbdc5a6e09f5f9ce2d6831c4db1f077576a9599fce719568a0e14b6890de` |

Seed 1234567, 48 kHz, callbacks of 1024 samples, latency 192 samples, gain
+1.7575876641916413 dB.

## Failing checks (from `metrics.json`)

| Check | Pre-clamp peak | dBFS | Clipped samples |
|---|---|---|---|
| `05_combined/both/wild/headroom` | 0.9990409 | -0.008 | 0 |
| `05_combined/touch_only/wild/headroom` | 0.9353611 | -0.580 | 0 |
| `09_continuous_hold/both/wild/headroom` | 0.9863092 | -0.120 | 0 |
| `09_continuous_hold/touch_only/wild/headroom` | 0.9863092 | -0.120 | 0 |

## Independent measurements from the WAVs

Own script, not `compare_wild` functions; windows are control time plus 192
samples. Scripts and logs: `/home/marcello/data/seawaves_ddsp/tmp/task4/` (to
be copied by the leader).

### a. Proximity steps (scenario 08 `both`, mix; background stem is identical)

| Proximity | V2 RMS dBFS | Wild RMS dBFS | V2 energy >1 kHz | Wild energy >1 kHz | Wild - V2 |
|---|---|---|---|---|---|
| 0.1 | -45.33 | -45.33 | 0.79 % | 0.27 % | -0.52 pp |
| 0.2 | -43.72 | -43.72 | 0.72 % | 0.50 % | -0.22 pp |
| 0.3 | -36.39 | -36.41 | 0.41 % | 0.54 % | +0.13 pp |
| 0.4 | -40.66 | -40.64 | 1.10 % | 2.38 % | +1.29 pp |
| 0.5 | -35.97 | -35.97 | 1.18 % | 4.10 % | +2.92 pp |

* Wild's share rises with each step; V2's does not.
* **Weak or no support for a stronger timbral response at 0.1-0.3:** Wild has
  less energy above 1 kHz than V2 at 0.1 and 0.2, and only 0.13 pp more at 0.3.
  The clear difference is at 0.4 and 0.5, and the absolute shares stay small.
* Wild does not differ from V2 in level. The levels do not rise monotonically
  (0.4 is below 0.3) because the source recording moves. The level response to
  proximity alone is in the check `wild_proximity_levels` (2.15-2.27 dB per
  step), which was not re-measured here.

### b. Touch wave (`04_touch_only` wave stem; `both` and `touch_only` agree)

Envelope: centred moving RMS, 20 ms window (so times near onset are uncertain by
about 10 ms). Noise-based sound, so the position of the maximum fluctuates.

| Touch (s) | Model | First sample > 1e-4 | RMS 0-20 ms | Onset to max | Max to -20 dB | Max to -40 dB |
|---|---|---|---|---|---|---|
| 19.5-20.5 | V2 | 4.2 ms | -68.8 dB | 848 ms | 325 ms (*) | 352 ms (*) |
| 19.5-20.5 | Wild | 0.0 ms | -14.2 dB | 132 ms | 616 ms | 805 ms |
| 11-14 | V2 | 8.2 ms | -71.3 dB | 1447 ms | 1728 ms (*) | 1755 ms (*) |
| 11-14 | Wild | 0.0 ms | -15.4 dB | 82 ms | 700 ms | 849 ms |
| 1.0-1.2 | V2 | 5.4 ms | -73.1 dB | 227 ms (*) | 157 ms (*) | 176 ms (*) |
| 1.0-1.2 | Wild | 0.0 ms | -16.9 dB | 28 ms | 331 ms (*) | 371 ms (*) |

(*) Cut off by the 200 ms master release after the touch ends; this is not the
wave's own decay.

The V2 wave's own decay, from the single V2 wave in scenario 09 (touch held, so
no release): maximum 0.60 s after onset, -20 dB 3.46 s and -40 dB 4.03 s after
the maximum, last sample > 1e-4 at 4.78 s.

* Immediate attack is supported: Wild is at full strength in the first 20 ms,
  where V2 is more than 50 dB lower.
* A decay of about 1 s is supported for the 19.5 s and 11 s waves: -40 dB is
  reached about 0.9 s after onset (V2's own: about 4.6 s).
* A short tap (0.2 s) is silent after 400 ms in both models, so it never plays
  the whole 1 s decay.

### c. 40 s continuous hold (`09_continuous_hold` wave stem)

| Quantity | V2 | Wild early | Wild late |
|---|---|---|---|
| Waves per 5 s (from 2 s) | 1, then none | 3, 3 | after 30 s: 7, 8 |
| Stem RMS (early 2-12 s, late 32-42 s) | -24.55 dB early, silent late | -19.32 dB | -14.73 dB |
| Energy >1 kHz, same windows | 8.76 % early | 8.71 % | 15.82 % |
| Stem peak, same windows | -4.63 dB | -2.78 dB | +0.34 dB |

* Wild waves per 5 s from my audio onset detector (20 ms power jump above
  6 dB): 3, 3, 5, 5, 7, 7, 7, 8 (45 waves). It misses one: the model's mapper
  trace (not independent) and the check `wild_rendered_hold_events` give 46,
  with 3, 3, 5, 5, 7, 7, 8, 8. The threshold matters (3 dB gives 60, 9 dB
  gives 41). Mean interval: 1.742 s before 12 s, 0.625 s after 32 s.
* Per wave (using the trace's start times), early to late: RMS of the first
  100 ms -12.89 to -12.60 dB (**only +0.3 dB**), first-100 ms energy above 1 kHz
  5.62 % to 12.65 %, mean 1 s peak -3.10 to -1.38 dBFS (late waves overlap the
  previous tail). **Stronger individual impacts are only weakly supported by
  the onset level**; the rise in stem RMS comes largely from the higher rate.
* Roughness and the exact 30 s cap were not measured independently here.
* The V2 stem is exactly zero in the late windows: V2 does not repeat waves
  during a hold.

### d. Peaks and onset level

174 audio WAVs checked (CONTROL files excluded), all finite.

Mix peaks in dBFS:

| Scenario | Stream | V2 | Wild |
|---|---|---|---|
| 01_far | both | silent | silent |
| 01_far | proximity_only | silent | silent |
| 01_far | touch_only | silent | silent |
| 02_near | both | -11.05 | -11.05 |
| 02_near | proximity_only | -11.05 | -11.05 |
| 02_near | touch_only | silent | silent |
| 03_approach_withdraw | both | -11.79 | -11.78 |
| 03_approach_withdraw | proximity_only | -11.79 | -11.78 |
| 03_approach_withdraw | touch_only | silent | silent |
| 04_touch_only | both | -6.96 | -1.35 |
| 04_touch_only | proximity_only | -9.10 | -9.10 |
| 04_touch_only | touch_only | -6.96 | -1.35 |
| 05_combined | both | -1.71 | **-0.01** |
| 05_combined | proximity_only | -9.22 | -9.22 |
| 05_combined | touch_only | -6.43 | **-0.58** |
| 06_interaction_scripted | both | -4.63 | -1.56 |
| 06_interaction_scripted | proximity_only | -10.60 | -10.60 |
| 06_interaction_scripted | touch_only | -9.78 | -2.53 |
| 07_long_hold | both | -4.69 | -2.37 |
| 07_long_hold | proximity_only | -11.07 | -11.07 |
| 07_long_hold | touch_only | -4.69 | -2.37 |
| 08_low_proximity_steps | both | -21.76 | -21.64 |
| 08_low_proximity_steps | proximity_only | -21.76 | -21.64 |
| 08_low_proximity_steps | touch_only | silent | silent |
| 09_continuous_hold | both | -4.69 | **-0.12** |
| 09_continuous_hold | proximity_only | -6.89 | -6.89 |
| 09_continuous_hold | touch_only | -4.69 | **-0.12** |

Files over -1 dBFS (all Wild):

| File | Peak dBFS | Samples over -1 dBFS |
|---|---|---|
| `05_combined/both/wild.wav` | -0.008 | 20 |
| `05_combined/both/wild__waves.wav` | -0.803 | 10 |
| `05_combined/touch_only/wild.wav` | -0.580 | 13 |
| `05_combined/touch_only/wild__waves.wav` | -0.803 | 10 |
| `09_continuous_hold/both/wild.wav` | -0.120 | 50 |
| `09_continuous_hold/both/wild__waves.wav` | **+0.338** | 41 |
| `09_continuous_hold/touch_only/wild.wav` | -0.120 | 50 |
| `09_continuous_hold/touch_only/wild__waves.wav` | **+0.338** | 41 |
| `shortlist/4_release_while_near_WILD.wav` | -0.008 | 20 |
| `shortlist/6_continuous_hold_WILD.wav` | -0.120 | 50 |

No mix reaches full scale. The two `09` Wild wave stems have 4 samples each at
or above 1.0 (maximum 1.0397); they are float files and would clip if converted
to integer audio.

Weakest Wild onset (`weakest_onset_db_re_near`, from `metrics.json`): +8.96 dB
(`06_interaction_scripted/touch_only`), then +9.45 dB (`09`); the other
reported values are +10.68 to +10.90 dB. The check's minimum is -10 dB; the
nominal design is 11-13 dB.

## Listening layout

`/home/marcello/data/seawaves_ddsp/listening/v2-wild-20261228/` (about 1.1 GB):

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
  `POLYDDSP_LICENSE.txt`.

## Limitations

* **`_CONTROL.wav` files are control signals. Do not play them on speakers.**
* `05` and `09` Wild files come close to full scale; start listening at a low
  volume.
* Some historical `both` clips violate the rule "touch iff proximity > 0.98":
  `key.json` gives 20.0 s in `02_near`, 6.4 s in `03_approach_withdraw`, 31.6 s
  in `05_combined`, 3.8 s in `06_interaction_scripted`.
* `proximity_only` and `touch_only` are counterfactual isolated controls.
* The export relies on the trusted-writer precondition; it does not protect
  against another process of the same user.
