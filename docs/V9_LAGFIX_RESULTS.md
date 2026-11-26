# V9 Attack-Lag Fix: Results

**Date:** 2026-11-24
**Branch:** `orch/v9lagfix` (from `orch/v9data-fix` @ `d0bd9d2`)
**Verdict:** **helps** by the criteria fixed in advance, but only partly. Nothing passes the
strict check yet.

## Listening feedback: priorities for the next run (added 2026-11-26)

Feedback from listening to the rendered clips. **These three points must be addressed first in
the next run**, ahead of further attack work. They replace the order under "Suggested next
steps" below.

1. **Attack: no longer a major issue.** Consider it fixed for now. It could still be improved.
   This is a listening judgement; the strict numeric check below is still not met.
2. **Dynamic range: the main issue.** The dynamic range is very squashed in the `pred` files.
3. **`03_harmonicSwarm`: modulation starts at the touch moment.** The modulation that belongs to
   staying in touch is present immediately, which is wrong. The other sounds do not have this
   problem.

### Notes for the next run

These come from code, checkpoint and eval checks, not from listening.

**Point 2 (dynamics)**
- Re-running the eval on `lagfix_s0` (val) with the `orch/v9step5` script gave a crest factor of
  10.6 dB for pred and 18.7 dB for target. That script overrides the swarm LFO buffer, which
  slightly changes the swarm renders.
- The new envelope-range metric reads about 104 dB (pred) and 105 dB (target), so it does not
  show the squashing. It is probably dominated by near-silent frames. Fix it before using it as
  a success criterion.

**Point 3 (swarm modulation)**
- Both lag-fix checkpoints hold `lfo_depth_mul_base = 0.3` for swarm, although the config says 0.
  The old trainer ignored the config value.
- In the code, this multiplicative depth is switched on by touch alone, with no time ramp. The
  model comment describes the SuperCollider depth as `(0.3+0.8t)%` and the rate as
  `0.1+0.03t` Hz. The code uses a constant fraction (0.3 means 30 %, plus a learned offset) and
  the canopy rate formula. Check this against the SuperCollider source.
- `orch/v9step5` applies depth 0 and freezes it. That should remove the instant modulation, but
  also any multiplicative build-up during a long touch. A time-ramped depth is the likely proper
  fix.

## Change

`attack_lag_s`: [0.38, 0.38, 0.42, 0.39] → **[0.023, 0.026, 0.065, 0.025]** s, in the four
4-sound v9 configs and in the model's default buffer. The 0.4 s values came from the v8 dataset
(server latency). The new values are the v6 touch-layer onset plus the 21.3 ms limiter delay,
from `V9_LAG_MEASUREMENT.md`.

Training repeated the baseline exactly:

```
python3 train_sensor_ddsp_v5.py --config config_sensor_v9_stageB_fixed.yaml \
  --name v9_stageB_lagfix_s{0,1} --root $R --steps 2000 --seed {0,1}
python3 eval_stageB_v5.py --run $R/<run> --ckpt state_final.pth --out $R/<eval> --split val
```

`R = ~/sentire/Recordings/Dataset_v6_20261122_aligned/runs/v9_stageB_fixed`.

Provenance was checked by the leader and by Sonnet. The only config differences between
baseline and new runs are `name`, `git_hash` and `attack_lag_s`, and each checkpoint's lag
buffer matches its config. Every eval log names the right checkpoint. There is no NaN or error
in the training logs.

## Results (val split, 76 onsets per run)

| Run | lag | dpk (dB) | dtpk (ms) | \|dtpk\| (ms) | p_bump (dB) |
|---|---|---|---|---|---|
| `fixed_s0` | 0.4 s | −10.86 | 155 | 160 | 1.41 |
| `fixed_s1` | 0.4 s | −12.92 | 148 | 148 | 2.95 |
| `lagfix_s0` | v6 | **−8.14** | **97** | **97** | 2.41 |
| `lagfix_s1` | v6 | **−8.82** | **128** | **128** | 2.70 |
| **mean, old → new** | | −11.89 → **−8.48** (+3.4) | | 154 → **112.5** (−41.5) | 2.18 → 2.56 |

**Criteria fixed in advance:** mean |dtpk| improves by at least 30 ms (it improved by 41.5 ms),
and dpk is no worse by more than 1 dB (it improved by 3.4 dB). → **helps**.
Strict pass (|dpk| ≤ 4 dB and |dtpk| ≤ 20 ms): **0/4 sounds** in every run.

**Per seed pair:** all 4 new-vs-old pairs improve on both measures. On timing the gain is
−20 to −63 ms, so one pair misses the 30 ms bar. On level the gain is +2.0 to +4.8 dB.
The two new seeds are 31 ms apart.

### Per sound (2-seed mean |dtpk|, ms)

| Sound | old lag | new lag | Seed pairs | dpk old → new (dB) |
|---|---|---|---|---|
| canopy | 155.0 | 129.8 | 3 of 4 better | −10.6 → −8.2 |
| forestPad | 172.8 | **221.8 (worse)** | 4 of 4 worse | −6.2 → −6.3 |
| harmonicSwarm | 151.0 | 112.5 | 4 of 4 better | −14.9 → −12.0 |
| moss_and_mist | 128.8 | **64.5** | 4 of 4 better | −11.9 → −8.5 |

### The attack path is now used

Sonnet measured how much `fast_head` (the touch-gated attack path) adds. It compared the
0-300 ms onset peak with and without `fast_head` zeroed at inference:

| Run | canopy | forestPad | swarm | moss |
|---|---|---|---|---|
| `fixed_s0` | −0.09 | +0.03 | +0.01 | −0.13 |
| `fixed_s1` | −0.03 | −0.19 | +0.31 | +0.26 |
| `lagfix_s0` | **+3.08** | **+2.64** | **+3.43** | **+2.38** |
| `lagfix_s1` | +0.79 | +1.00 | +1.27 | +0.73 |

With the 0.4 s lag, the attack path did nothing (< 0.5 dB). With the v6 lag it adds 0.7-3.4 dB.
The difference between seeds here (2.9 vs 0.9 dB) roughly matches the difference in their attack
results.

### Dynamics

Spot-checked on 4 files: crest factor and envelope range. The envelope range is unchanged to
+3 dB. Crest factor is unchanged for seed 0 but drops by 1-4 dB in three seed-1 files
(forestPad −4.3 dB). Both old and new runs remain well below the target, by 5-10 dB in crest
and 25-30 dB in range. These are proxies, so listen to confirm.

## Caveats

- Only 2 seeds. The gain (−41.5 ms) is about as large as the spread between the new seeds (31 ms).
- forestPad timing got worse in every seed pair, from 173 to 222 ms. Its lag (26 ms) is close to
  canopy's, so the lag alone doesn't explain it. Not investigated.
- The attack is still about 112 ms late and 8.5 dB too quiet, so the lag is only part of the
  problem. See `V9_STATUS_AND_NEXT_STEPS.md` §3.1 for the earlier A4 comparison.
- `silence_loss` is identical across runs. It depends only on the target, so this is expected.

## Listening

`listening_v9_lagfix/` holds the seed-0 renders (16 val curves). Compare each curve with
`listening_v9_best/` (old lag).

## Suggested next steps

1. **Keep the v6 lag.** Run a third seed if the timing gain needs firmer support.
2. **forestPad:** look at its onsets. Compare the target touch-layer onset with the pred peak for
   curves 003, 007, 013 and 014.
3. **Make the attack path stronger:** it is now used but is still weak, and seed 1 barely uses
   it. Options: sound-conditioned `fast_head`, a higher `w_attack`, or the touch-layer
   auxiliary target (status doc §4 step 5).
4. The LFO-embedding freeze (step 2) and the pitch fix (step 3) from the status doc are still
   open.

## Follow-up findings and draft plan (added 2026-11-26)

Nothing in this section has been implemented, and no Step 5 training has been run.

### State of Step 5

- Code is merged on `orch/v9step5` (worktree `/tmp/opencode/wt-v9step5`). The two stale-test
  fixes are committed as `e68ac73`. Nothing is pushed or merged.
- Four of the six test scripts pass. `test_onset_weighting.py` and `test_v8c.py` fail, and also
  fail on the lag-fix baseline. The Opus review judged one flaky and the other outdated.

### Corrections to how the results above should be read

| Finding | Effect |
|---|---|
| The baseline trained with `w_rms` = 1 and `w_attack` = 0, although its config says 10 and 0.1. | The intended loss settings were not applied. |
| The baseline ran at batch 1 (per the Opus review of the run's `config.yaml`) with constant LR. | Step 5 plans batch 8 with cosine LR, which is a further change. |
| The checkpoints hold swarm `lfo_depth_mul_base` = 0.3, although the config says 0. | The swarm LFO fix never took effect in these runs. |
| The `orch/v9step5` eval overwrites the checkpoint LFO buffers with config values. | Old checkpoints are evaluated differently from how they were trained. Seed 1 val \|dtpk\| reads 158.5 ms instead of 128 ms. |
| Eval results shift slightly between runs (forestPad seed 0: 205 vs 198 ms). Unseeded synth noise is the likely cause, not confirmed. | Small differences are not meaningful. |

### Opus plan review of Step 5: GO WITH REQUIRED CHANGES

The measurements are from the review and have not been independently verified, except where
they match the findings above.

| # | Problem | Required change |
|---|---|---|
| R1 | The touch layer in the master is about 1.1-2.0 times louder than in channels 2/3. | Add a per-sound gain where the touch branch joins the master (canopy 1.24, forestPad 1.97, swarm 1.97, moss 1.14; the forestPad fit is poor, 61 % residual). |
| R2 | Time-stretch changes pitch but not `note_hz`, and holds the last sample at the chunk end. | Set `time_stretch_prob: 0`. |
| R3 | Batch 1 to 8 is not listed as a change. | List it and run a control arm. |
| R4 | The touch branch gets 10 times the learning rate. | Keep 10 times for `fast_head` only. |
| R5 | The sound-conditioned `fast_head` can add an offset in silence. | Set `fast_head_sound_cond: false`. |
| R6 | Eval overrides checkpoint LFO buffers. | Stop overriding; re-run the baseline test-split evals. |
| R7 | The trainer can restart with another seed after a collapse. | Check the logs and report restarts. |

### Draft plan for the next run (not approved)

Reordered around the listening priorities above.

1. **Dynamics (main goal).** Fix the envelope-range metric, then use it with crest factor as the
   primary measure. The cause of the squashing has not been established.
2. **Swarm modulation.** Check the SuperCollider source, then ramp the depth with touch time
   instead of switching it on at touch.
3. **Attack (guard only).** Report dpk and dtpk and require that they do not get clearly worse
   than the documented baseline (-8.48 dB, 112.5 ms).
4. **Other fixes before training.** R1, R2, R4-R6, seeded eval noise, and the two failing tests.
5. **Arms.** 2 seeds each, 2000 steps, batch 8.
   - A (control): Step 5 config with `touch_branch`, `fast_head_sound_cond`, onset sampling and
     time-stretch off.
   - B: A plus the touch branch (with gain) and onset sampling.
6. **Before and after.** Fix the success thresholds in advance, have Opus review the revised
   plan, and have Opus verify the results from the raw artifacts. Listening is part of the verdict.
