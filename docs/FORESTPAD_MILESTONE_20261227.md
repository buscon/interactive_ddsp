# Milestone: forestPad as a DDSP model in Sentire, 27 December 2026

A forestPad model was trained from recordings of the Sentire sound and plays inside
Sentire. One listener found it very good and reacting like the original sound.

## How to repeat it

- One command from data to a model in Sentire: `third_party/polyddsp/docs/TOOL.md`.
- Recording a Sentire sound in the training format:
  `third_party/polyddsp/docs/RECORDING.md`.
- Control rules: `docs/FORESTPAD_CONTROL_SEMANTICS.md`.

Recordings and model files are not in git.

## Data and training

- Real Sentire audio driven by a simulated sensor: 14 training and 3 validation
  takes of about 66 s. Inputs: `[root_hz, raw_sensor, gate]`.
- 1,000-step pilot, then 20,000 steps on a GPU. Best checkpoint: step 16,000,
  validation loss 4.024. The validation takes chose the checkpoint, so their score
  is not independent.
- Three held-out takes were not opened in this work. An earlier audit of the dataset
  had read their levels, so they are not completely unseen.

| Model | SHA-256 |
|---|---|
| Production | `305c74c9b5e125638266b82dd881e71de66d33306a168ce66c08761c83e9a653` |
| Noise-free (for checks) | `1ec5b13f995ee192b584b7d1121ecd1f91ccadb05a98542b55c7f83fc4f2c78f` |

Python against TorchScript with noise off: maximum error 3.0e-7 (limit 1e-4). The
noise-free offline SuperCollider check passed at block sizes 64, 512 and 2048.

## Tests in Sentire on Linux

Isolated copy of Sentire, private dummy JACK server, 48 kHz, 128 samples.

- Control timing is correct: sensor and gate 256 samples, root note 320 samples.
- The noise-free model matches its offline render (-139 to -120 dB, limit -40).
- Without realtime JACK, two of the noise-free runs had many dropouts (605 and 58).
  With realtime JACK and the audio thread above nn.ar, six runs had none. This
  supports, but does not prove, that thread priority caused them. **Run JACK in
  realtime mode.**
- A silencing bug in the original forestPad was found and fixed in Sentire: a noise
  filter at 0 Hz produced invalid values that the shared effects kept. The unchanged
  sound failed in 5 of 5 captures, the fixed one in 0 of 2.

## Listening test on macOS

Arturia MiniFuse 4, 128 samples, the new model, without the real sensor. One
listener, informal: no audible problem, and it reacts the same way as the original
sound. Dropouts, invalid values and duration were not measured.

Second test, 28 December, same listener, on their Mac: "sounds great, everything is
perfect, really it sounds like the original, I cannot tell the difference." The
listener calls this a major milestone. Informal, not a blind comparison. Model
checksum, sensor, audio settings and duration were not reported for this run.

## One processor thread

The model run in Python on a 24-core Linux computer, 940 blocks of 1024 samples
paced in real time, two rounds (not inside nn.ar, not on a Mac):

| Threads | Typical block | Slowest 1 % | Cores used |
|---|---|---|---|
| 1 | 4.9 ms | 5.7 to 7.7 ms | 0.23 |
| 4 | 4.1 ms | 4.9 to 5.7 ms | about 1.1 |
| Default (24) | 2.4 ms | about 340 ms | about 22 |

A block lasts 21 ms. Use `OMP_NUM_THREADS=1`.

## Open

- **The strict noise check fails.** Live and offline output of the production model
  differed by more than 1 dB at 31 to 62 Hz in 5 of 6 diagnostic runs and in the
  first integration run. The band is 47 to 59 dB below the total and is mostly model
  noise, but two of six live values fell outside 80 offline renders. Cause unknown.
- A few dropouts with the original forestPad, without nn.ar, are unexplained.
- Not tested: the real sensor with the new model, long sessions, external OSC,
  sound switching under measurement.
- Full listening sets for all interaction scenarios have not been produced.
- The repository has no root licence.
