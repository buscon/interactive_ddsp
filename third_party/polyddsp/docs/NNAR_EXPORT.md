# Playing a trained sound in SuperCollider

The trainer (`README_MULTIVOICE.md`) produces a checkpoint, `best.pt`. This page
turns it into one `.ts` file that the SuperCollider extension
[nn.ar](https://github.com/elgiano/nn.ar) can play in real time.

The `.ts` file has three inputs and one mono output, at 48000 Hz only:

| Input | Content |
|---|---|
| 1 | root frequency in Hz (0 or less means silent) |
| 2 | sensor value, 0 to 1 |
| 3 | touch gate, 0 or 1 |

Everything else (sensor curve, touch envelopes, delays, synthesis) is inside.
Setting the attribute `reset` above 0.5 returns the model to its start state.

## Install

nn.ar contains an older PyTorch (2.3.0) and cannot read files written by a newer
one. The export therefore needs its own environment, separate from the trainer's:

```bash
cd third_party/polyddsp
python3.12 -m venv .venv-export
source .venv-export/bin/activate
pip install -r requirements-multivoice-export.txt
```

## Export

```bash
python scripts/export_nnar.py --checkpoint runs/forestPad_1/best.pt \
    --config configs/multivoice/forestPad.yaml --out runs/forestPad_1/forestPad.ts
```

**Use the config the model was trained with.** The checkpoint does not contain
every setting. For example, harmonicSwarm is trained without noise
(`use_noise: false`), but its checkpoint also loads into a model with noise, and
no error would tell you.

If the sound has noise, a second file `forestPad_nonoise.ts` is written. It is only
for the checks below. Existing files are never overwritten.

## Check

```bash
python scripts/check_nnar_parity.py --checkpoint runs/forestPad_1/best.pt \
    --config configs/multivoice/forestPad.yaml --ts runs/forestPad_1/forestPad.ts
```

This compares the exported file with the Python model, for many block sizes:

- without noise, no sample may differ by more than 0.0001;
- with noise and the same random numbers on both sides, the same limit;
- with different random numbers, the noise level in each octave must agree within
  1 dB, averaged over 32 runs. This level check uses test controls that never
  mute the root, and skips octaves quieter than -140 dB.

It takes a few minutes. `--data-root my_data` also uses the controls of your val
takes, `--report file.json` saves the numbers, and without `--ts` the model is
exported to a temporary folder first.

If SuperCollider and nn.ar are installed, you can also test the file inside
SuperCollider's own audio engine. This runs offline and uses no audio device.
It only takes files without noise, so noise is not tested inside SuperCollider:

```bash
python scripts/check_nnar_scsynth.py --ts runs/forestPad_1/forestPad_nonoise.ts
```

## Play

Open `sc/play_nnar.scd` in SuperCollider, set the path and run the block. The
mouse position is the sensor and the mouse button is the touch.

Start SuperCollider with the environment variable `OMP_NUM_THREADS=1`. Without it
the model uses many processor cores for no benefit.

**bufferSize.** nn.ar computes in the background, `bufferSize` samples at a time.
If it is too slow, it drops audio **without any message**. Use a power of two that
is at least the block size of the audio driver. 1024 is a good start; use 2048 on a
busy machine. 64 is too small for real time.

### Delay

| Part | Samples | ms |
|---|---|---|
| Fixed delay of the exported file | 192 | 4 |
| Timbre and loudness controls inside the model | 192 to 384 | 4 to 8 |
| Touch to touch envelope, as in the original sound | 64 | 1.3 |
| nn.ar in real time, `bufferSize` 1024 | 1984 | 41 |
| nn.ar in real time, `bufferSize` 2048 | 4032 | 84 |

The nn.ar values are 2 x `bufferSize` - 64. They were measured on one computer with
an earlier version of this exporter. The audio driver adds its own delay.

## Max and Pure Data

The file follows the conventions of nn~, but this has **not been tested**. nn~ must
be built with PyTorch 2.3 or newer, and the host must run at 48000 Hz.

## Tests

In the export environment:

```bash
python -m pytest tests/test_export_nnar.py
```

They use random weights and artificial data. One test is skipped unless you name a
trained model in `NNAR_CHECKPOINT` and its config in `NNAR_CONFIG`.

The folder `sc_nn_ar/` belongs to the original PolyDDSP code and is not used here.
