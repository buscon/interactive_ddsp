# Train your own sound model (DDSP)

This repository teaches a computer to imitate **your** sound from the way you control it.

You record a sound together with the movements or values that shape it (distance, speed,
pressure, a slider ...). Training produces a model that takes new control values and makes
the matching sound. The method is called DDSP: a small neural network that steers a simple
synthesizer (tones plus filtered noise).

**What it suits, and what it does not.** The model learns from seconds to minutes of
material. It can follow loudness, brightness and texture, including noisy sounds.

**Its pitch is very restricted.** The model cannot learn the pitch of your sound. Its tone
is fixed by a rule: the average of your control values gives a fundamental between about
440 and 540 Hz, plus harmonics of that. Melodies, drones at other pitches and bass will not
be reproduced correctly. It also cannot guess anything your controls do not describe.
Support for passing your own pitch is planned: see the
[pitch convention](docs/PITCH_CONVENTION.md).

## Also here: the multi-voice Sentire trainer

A second, separate trainer for sounds with several voices (continuous layer plus
touch layer) lives in `third_party/polyddsp`. It has an artificial example you
can run; the original recordings are private. See
[third_party/polyddsp/README_MULTIVOICE.md](third_party/polyddsp/README_MULTIVOICE.md).

## What you need

- Linux and Python 3.10 or newer (other systems are untested)
- An NVIDIA graphics card (training on the processor alone is far too slow for real use)
- Your recordings, or nothing: an example is included

```bash
git clone https://github.com/buscon/interactive_ddsp.git
cd interactive_ddsp
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If training later prints `Training on cpu` although you have an NVIDIA card, install the
PyTorch build for your card as described on https://pytorch.org.

All commands below are typed inside the `interactive_ddsp` folder.

## Try it with the example (do this first)

```bash
python3 make_example_material.py example_material
python3 make_dataset.py example_material example_data
python3 train_paired_ddsp.py --config example_data/config.yaml --name first --root runs
python3 render_paired.py runs/first/best.pt example_listen
```

Training takes 10000 steps (about 17 minutes on an RTX 5090; longer on smaller cards). For a quick check that everything runs, add
`--steps 500`; it will not sound good yet.

Then open `example_listen/`. Each take comes as `..._1_original.wav` and `..._2_model.wav`.
If that works, your computer is set up.

## Use your own material

### 1. Record pairs

Put them in one folder, two files per take, with the same name:

```
my_material/
  rain_001.wav    rain_001.csv
  rain_002.wav    rain_002.csv
  rain_003.wav    rain_003.csv
```

- **Name:** `sound_number`. The part before `_` names the sound (letters, digits, `-`).
- **Audio:** WAV at 48000 Hz. Stereo is mixed down to mono.
- **Controls:** a text table. The first column is `time` in seconds from the start of the
  audio. Every other column is one control, scaled between 0 and 1.
  The rows must cover the whole recording (within 1 s at each end).

```
time,distance,speed
0.000,0.81,0.00
0.050,0.79,0.12
0.100,0.74,0.20
```

- Audio and controls must be recorded **together**, on the same clock.
- A value counts until the next row. Write 20 to 50 evenly spaced rows per second. Two
  different rows closer than 10 ms apart are refused.
- All takes need the same columns in the same order, and each take at least 10 seconds.
  The score uses whole 10-second blocks, so 20 or 30 s takes waste nothing.
- Each sound needs at least two takes. More takes, covering everything you want the model
  to do (including silence and pauses), matter more than long ones.

### 2. Prepare

```bash
python3 make_dataset.py my_material my_data
```

The highest-numbered take of each sound is kept aside to check the model (**validation**).
To choose others: `--val rain_002`.

### 3. Train

```bash
python3 train_paired_ddsp.py --config my_data/config.yaml --name my_run --root runs
```

The terminal shows `val_loss`: the difference between model and original on the takes
kept aside. Lower is better. It should fall well below `silence_loss`, which is what you
would get by playing nothing. The best model so far is saved as `runs/my_run/best.pt`.

To watch it as a graph: `tensorboard --logdir runs`.

### 4. Listen

```bash
python3 render_paired.py runs/my_run/best.pt my_listen
```

Your ears decide. A low number does not guarantee that the sound is right. The validation
take also selected `best.pt`, so for a fair test, record one more take afterwards.

## If something fails

| Message | Meaning |
|---|---|
| `must be 48000 Hz` | Convert the audio, e.g. `ffmpeg -i in.wav -ar 48000 out.wav` |
| `needs at least 10 s` | Record a longer take |
| `needs at least two takes` | Record another take of that sound |
| `already exists` or `already holds a model` | Choose a new folder or `--name` |
| `Unrepresentable off-grid event` | Two rows of your control table are closer than 10 ms |
| `CUDA out of memory` | Add `--batch 4` to the training command |
| The model is nearly silent or a plain buzz | More takes, more steps (`--steps 20000`), or material outside what it suits |

## Going further

- [Technical reference](docs/REFERENCE.md): all settings
- [Take format](docs/paired_take_v1.md): other control-log formats, separate clocks
- This guide ends with audio files. Playing a model live in SuperCollider is not covered.
