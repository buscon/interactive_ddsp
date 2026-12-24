# Record: the trained models inside Sentire (December 2026)

Goal: use the trained models inside Sentire and swap them in the same way as a
sound environment. How to install and use the result: `SENTIRE.md`.

## Result

`sc/sentire/06_ddsp_models.scd` adds `ddsp_forestPad`, `ddsp_harmonicSwarm`,
`ddsp_mossAndMist` and `ddsp_whisperingCanopy` to Sentire's selector and OSC
interface. Sentire's code is unchanged and the original sounds stay. The same
file, with a short guide (`DDSP_MODELS.md`), is in the Sentire repository on
branch `feature/sendOSC` (commits `5aa639d`, `deb6527`).

The model files are not in git. These are the ones that were tested:

| File in `~/sentire-models/` | Model | SHA-256 |
|---|---|---|
| `forestPad.ts` | reproduction retrain, seed 0 | `40f22ae38e6a279a94d7412c9a385367057a35ea0070b220a76dcd13635ef9f7` |
| `harmonicSwarm.ts` | reproduction retrain, seed 0 | `9febdf7c30e4babfed0fdac9c1e2186787ecc7c98fd5f3917cc811a37a803087` |
| `mossAndMist.ts` | three slow movements switched on | `44bbc5ff33836402e96a3bb21caf7e04d53bf4cdcdb9c2a336d1f7bb4138e89f` |
| `whisperingCanopy.ts` | retrain after the noise fix, step 7000 | `866978e88e2d428e04736aefd0bdcfb3b900dab64cb3a31fca609be3608274e3` |

## Milestone: the clones work in Sentire (24 December 2026)

The author ran all four model sounds on a second computer (macOS, audio buffer of
128 samples) and judged them by ear: it works pretty well, "an excellent clone".
This is the first listening judgement of the models playing inside Sentire. It is
one person's informal test. The sensor used is not recorded.

In the Sentire repository the models are now read from `sentire-models/` inside
the Sentire folder. The copy of the patch in this repository still reads
`~/sentire-models/`. Both accept `SENTIRE_DDSP_MODELS`.

## A model of the UwbSynth contact sound (24 December 2026)

A fifth sound, `ddsp_uwbContact`, puts the model of the UwbSynth "contact" sound
into Sentire: the sensor moves through its drone and bell, and a touch strikes
the gong. The model is the one already trained on the UwbSynth design frozen at
commit `811bca4` (`docs/contact_d/` in this repository): the three-channel
variant, step 12000, SHA-256
`ca7c66bfb8b418910883b673ece21b8397b0c227092e9e4d0999ff077b5210d8`. The model
file is not published. The milestone record there says this variant fails a
streaming check and needs a new run before live use. The check passed after a
later change to the numerical precision of the model code, made after the
failure was seen, with the same weights. That change is not in this repository
yet.

The sound file, `Sounds/07_uwb_models.scd`, is in the Sentire repository on
branch `feature/sendOSC` and is not copied here. Neither is the export script
that turned the checkpoint into the `.ts` file.

How it is wired:

- The model's proximity input is 0.36 with the hand away and 0.95 with the hand
  on the sensor, inside the range it was trained on.
- The model learned the gong when two people move apart. In Sentire it is struck
  on touch, at most once per second. An option strikes it when the touch ends.
- The model's tracking-validity input is always on here, so it keeps playing at its
  far position. SuperCollider mutes it while the hand is away, except for a fade of
  about 7 s after a strike.

On a silent Linux test server with a simulated sensor, the live output was
identical to the model run offline on the recorded inputs at periods 128, 256 and
1024. It used 7 to 8.5 % of one core.

The author then ran it on macOS with the real proximity sensor and with mouse
simulation, and reported that it works and that everything feels perfect. The
gong and the ring-out were not commented on separately. One person's informal
test; audio buffer size not recorded.

### Set aside

The request was first read as playing the models inside UwbSynth itself. That
work is kept locally and is not published: a file that swaps original and model
sounds inside `uwb_synth` (review fixes not applied, measured test incomplete)
and an nn.ar export of the two participant voice models, which do not count as
passed because some of their checks could not be tested.

## How it is wired

- **Sensor:** the signal before the sound's proximity curve, which the model
  applies itself.
- **Touch gate and root:** as in the training recordings, the sensor and the gate
  reach the model equally late (256 samples) and the root changes 64 samples
  after the gate. The file delays the gate by 192 samples (the mapping block adds
  64) and the root by 256.
- **Root notes:** the same note-picking code as each original sound.
- **Output:** the mono signal goes to both channels, then through Sentire's
  effects.
- **Safety:** if nn.ar or a model file is missing, or a file does not fit, that
  sound is left out and Sentire starts as usual.

## Test

Run on a private, silent JACK dummy server, with a copy of Sentire and a
simulated sensor. Limits were fixed before the test and were not changed after.

| Check | Result |
|---|---|
| Live output against offline render, noise-free models (limit -40 dB) | pass: -120 to -151 dB |
| Same, installed models with noise (band difference up to 1 dB, envelope r >= 0.99) | one fail: mossAndMist, 1.16 dB in a weak band at 31 Hz; envelopes r >= 0.998 |
| Timing of sensor, gate and root | fail as worded, because the wording left out one 64-sample block; timing matches training |
| End to end from Sentire's own signals | pass: no leftover lag, -114 to -136 dB (noise-free models) |
| Loudness against the originals (flag above 3 dB) | forestPad -1.2, harmonicSwarm +2.1, mossAndMist -1.2, whisperingCanopy -0.3 dB |
| 100 sound switches | no invalid values from any sound, no growth in running synths after warm-up; master output was NaN in the 100-switch runs that included original sounds, not in the one with models only |
| Time to first sound after selecting | about 190 ms (originals 66 to 90 ms), plus 0.4 s server latency |
| CPU, share of one core | models 23 to 32 %, originals 4 to 7 % |
| Missing or unfit model files | pass: sound left out, Sentire starts |

On mossAndMist: the model's own noise differs between renders by more than the
failed amount.

Signal, timing, loudness, switching and CPU numbers come from the first version
of the file. A later fix changed only the model check and cleanup, and
was tested for loading and with a short run.

Test files: `sc/sentire/test_sentire_ddsp.scd` and
`scripts/check_sentire_patch.py`. The analysis scripts for loudness, switching
and CPU, and the recordings, stay on the test computer.

## Found on the way

- Sentire's master output can become invalid (NaN) and stay silent when the
  original sounds are used, also without this file. Workaround: `SENTIRE.md`.
  The source is not known.
- The original mossAndMist exceeds full scale before the effects (peak 1.85).
- The models respond about 50 ms later than the originals.
- nn.ar keeps about 8 MB of virtual memory per model selection; real memory use
  stayed flat.
- A model file that loaded but did not fit stays rejected until Sentire is
  restarted (restart not tested).
- Buffer dropouts on the test server varied too much between identical runs to
  say anything about real hardware.

## Diagrams

Self-contained HTML; open in a browser (`sentire-diagrams/all.html` has all
four).

1. `sentire-diagrams/1-ddsp-comparison.html`: DDSP, PolyDDSP and this work.
   "Added by us" means new compared with the PolyDDSP code this started from. It
   is not a claim of research novelty.
2. `sentire-diagrams/2-training-workflow.html`: recording, training, export and
   test.
3. `sentire-diagrams/3-sentire-signal-chain.html`: Sentire from sensor to output.
4. `sentire-diagrams/4-sentire-mapping.html`: mapping in an original sound and in
   a model sound.

## Not done

- Measured tests on real hardware: dropouts, long sessions and more audio buffer
  sizes.
- Listening to the whisperingCanopy and mossAndMist comparison sets.
