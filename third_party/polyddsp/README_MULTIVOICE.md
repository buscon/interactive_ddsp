# Multi-voice trainer: teach a computer one of the Sentire sounds

## What this is

A *Sentire sound* is a small synthesizer program that reacts to a hand near a
sensor and to touches. This trainer makes a neural network imitate one such
sound: you give it recordings of the sound together with the controls that
produced them, and it learns to make the same audio from the controls alone.

The method is called DDSP. In short: the computer keeps a simple synthesizer (a
set of tones plus filtered noise, several "voices" at once), and a small neural
network learns how loud each part should be at every moment. Which voices and
tones a sound has, and how their pitches follow the root frequency, is written
down by hand for each sound in `polyddsp/model/sounds/`.

## What you can and cannot do with it

- **You can** run the whole chain (make data, train, score, listen) on the
  artificial example below. It needs no recordings.
- **You cannot** reproduce the original trained models. They were trained on the
  author's private recordings, which are not published.
- **Your own recordings** of one of the four sounds work if they follow the
  format below.
- **A new sound** needs a new sound description in `polyddsp/model/sounds/` (see
  the end of this page). The trainer cannot work it out from audio.

## Install

You need Linux and Python 3.12. An NVIDIA graphics card is used if present;
without one everything runs on the processor, which is slow for real training.

All commands are typed in the `third_party/polyddsp` folder.

```bash
cd third_party/polyddsp
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-multivoice-train.txt
```

The download is several gigabytes (PyTorch with CUDA 13.2).

## Run the example

```bash
python scripts/multivoice_make_example.py example_data
python -m polyddsp.train_multivoice --config configs/multivoice/forestPad.yaml \
    --data-root example_data --out-dir runs/example \
    --steps 300 --val-every 100 --ckpt-every 100
python scripts/multivoice_render.py --checkpoint runs/example/best.pt \
    --config configs/multivoice/forestPad.yaml --data-root example_data \
    --out-dir listen/example
```

Then open `listen/example/`. A few hundred steps only show that everything
works; the result will not sound finished.

The example "recordings" are made by the sound's own built-in synthesizer with
no neural network and no noise. They are not the real sound.

## Recording format

One folder per sound. Every take is two files with the same name, plus one
`splits.json` for the folder:

```
my_data/
  splits.json
  02_forestPad_curve_001.aiff    02_forestPad_curve_001.json
  02_forestPad_curve_002.aiff    02_forestPad_curve_002.json
  ...
```

### Audio file (`.aiff`)

48000 Hz, 32-bit float, **13 channels**, all recorded on the same sample clock:

| Channel (from 0) | Content |
|---|---|
| 0, 1 | final output, left and right (not used) |
| 2, 3 | the sound before effects; **must equal channels 4+6 and 5+7** |
| 4, 5 | continuous layer (what plays while no one touches) |
| 6, 7 | touch layer (what a touch triggers) |
| 8 | sensor value, 0 to 1 |
| 9 | touch gate, 0 or 1 |
| 10 | root frequency in Hz (0 or less means silent) |
| 11 | sensor value after the sound's mapping curve |
| 12 | seconds since the current touch started |

The loader refuses a take if channels 2/3 differ from the sum of the two layers
by more than -60 dB. Left and right are averaged: the model is mono. Channels 11
and 12 are loaded but the model computes these values itself.

Each take must be at least 6 seconds long for training. The first 0.5 s of
training takes is skipped.

### Sidecar (`.json`)

```json
{"sound": "02_forestPad", "split": "train", "sampleRate_Hz": 48000, "n_channels": 13}
```

All keys are optional, but the file must exist (`{}` is enough). Keys that are
present are checked: `sound` must be the patch name of the sound being trained
(`01_canopy`, `02_forestPad`, `03_harmonicSwarm`, `05_moss_and_mist`), and
`split` must agree with `splits.json`. Other keys are ignored.

### `splits.json`

```json
{"train": ["curve_001", "curve_002", "curve_003"],
 "val":   ["curve_004"],
 "test":  ["curve_007"]}
```

- **train** takes are learned from.
- **val** takes measure progress. They also **select `best.pt`**, so their score
  is not an independent measure of quality.
- **test** takes are for a final check that you do yourself. These tools never
  open their files: the split is decided from the file name and `splits.json`
  before anything is read. Without `splits.json` they refuse to run.

An entry is either a curve number (`curve_001`, `001` or `1`), which matches
every file ending in `curve_001`, or a whole file name without extension, which
matches only that file. `train` and `val` must be present, `test` is optional and
no other keys are allowed. Every train and val entry must match a file. Files
listed nowhere are ignored.

Any folder or file path containing a folder called `test`, or the reserved id
`830737`, is refused.

### `phases.json` (only whisperingCanopy)

This sound has slow movements (LFOs) and three slightly detuned tones that beat
against each other. They run freely, so the same controls give a different result
depending on when a recording was started. If the model starts them at the wrong
point, even a perfect model scores badly. This file gives the starting points:

```json
{"sound": "01_canopy",
 "takes": {"01_canopy_curve_001":
   {"origin_s": 16.2, "theta": 3.4, "vibrato": 2.1, "harmonic": 0.6}}}
```

All values hold at the first sample of the audio file. `origin_s`: seconds since
the 0.1, 0.05 and 0.03 Hz LFOs were all at phase 0 (they repeat together every
100 s; the 0.05 Hz one is the panning, so it can be read from left and right).
The others are phases in radians: `theta` of the 1.01 x root tone relative to the
root tone (the 0.99 x tone has minus that), `vibrato` and `harmonic` of the two
vibrato LFOs. Every train and val take needs an entry. Do not set the val entries
from val audio, or the val score is no longer a fair test. Without the file
training still runs, with a warning.

In live use (nn.ar) everything starts at phase 0, like the original patch.

## Train

```bash
python -m polyddsp.train_multivoice --config configs/multivoice/forestPad.yaml \
    --data-root my_data --out-dir runs/forestPad_1
```

The default is 20000 steps. Training stops earlier if the val score gets worse
three times in a row. Useful options: `--steps`, `--batch-size` (default 4; use
less if the graphics card runs out of memory), `--device cpu`, `--seed`.
Each run needs a new `--out-dir`.

| File in the run folder | Content |
|---|---|
| `best.pt` | model with the lowest val loss |
| `last.pt`, `ckpt_*.pt` | model at the end / along the way |
| `train_log.csv`, `val_log.csv` | numbers per step / per check |
| `oracle.json` | score of the synthesizer *without* the network, for comparison |
| `val_renders/` | wav files; `*_matched.wav` are made equally loud as the recording |

## Score and listen

```bash
python scripts/multivoice_render.py --checkpoint runs/forestPad_1/best.pt \
    --config configs/multivoice/forestPad.yaml --data-root my_data \
    --out-dir listen/forestPad_1
```

For every val take you get the recording and the model, for the full mix, the
continuous layer and the touch layer:
`<take>_<mix|continuous|touch>_<recording|model>.wav`. They are float files and
are not made louder or quieter. "recording" is the training target: the layers
are moved earlier to remove the delay of the sound's limiter.

`metrics.json` holds the same numbers the trainer computes. Lower is better for
the losses (`val_loss` and its three parts) and the errors; `loudness_corr` is
best at 1. The noise part depends on the device, so compare numbers computed on
the same kind of device. Timing numbers are `NaN` if no touch could be measured.

For whisperingCanopy, `scripts/canopy_gates.py` measures more: loudness, movement
in long holds, onsets and, with `--patch`, a comparison with the original patch
rendered offline (needs SuperCollider and the patch file, which is not published).

## Use it in SuperCollider

See [docs/NNAR_EXPORT.md](docs/NNAR_EXPORT.md) to export a trained model for
nn.ar, check it and play it.

## Adding a new sound

This needs programming and knowledge of the synthesizer program:

1. a file in `polyddsp/model/sounds/` describing voices, partials, pitches,
   levels and touch envelopes, registered in `sounds/__init__.py`;
2. its sensor mapping curve in `polyddsp/model/sentire_envelope.py`;
3. a config in `configs/multivoice/`, including the limiter `delays`.

## Tests

The supported tests for this trainer are these five files:

```bash
python -m pytest tests/test_multivoice.py tests/test_sounds.py \
    tests/test_moss_ablation.py tests/test_multivoice_tools.py \
    tests/test_noise_gpu.py
```

Skipped tests are expected: they need private recordings, the original
SuperCollider patch files (not published) or a second PyTorch installation. The
other files in `tests/` belong to the original PolyDDSP code, which has its own,
much larger list of dependencies (see `README.md`).

The stored reference outputs in `tests/fixtures/reference/` catch unintended
changes of behaviour: `moss_baseline.npz` reproduces the outputs of commit
`6c772803` and `forestpad_unchanged.npz` those of commit `ced920c` (both from the
original development history, which is not part of this repository). After an intended change, regenerate them with
`python tests/test_moss_ablation.py` and
`cd tests && python -c "import numpy as np, test_sounds as t; np.savez_compressed(t.REFERENCE, **t.forestpad_outputs())"`.
