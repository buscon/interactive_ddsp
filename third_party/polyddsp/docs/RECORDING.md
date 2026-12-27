# Record your own Sentire sound

This records a Sentire sound in the 13-channel format that the multi-voice
trainer reads (`third_party/polyddsp/README_MULTIVOICE.md`). The sensor is
simulated, so no hardware is needed, and nothing is sent to the speakers.

Tested only on Linux, with a simulated sensor and a JACK dummy driver. It has
not been tried with a real sensor, a sound card, PipeWire (`pw-jack`), macOS or
a Raspberry Pi.

Works for `02_forestPad`, `03_harmonicSwarm` and `05_moss_and_mist`.
**whisperingCanopy (`01_canopy`) is not supported:** its training also needs
`phases.json` (the positions of its free-running oscillators), which this
recorder cannot write, so it refuses the sound.

## What you need

- A Sentire checkout. The recorder uses its `main-headless.scd`, its `Sounds/`
  folder and its classes.
- SuperCollider (tested with 3.13.0) with JACK.
- Sentire's classes in the SuperCollider class library: link
  `<Sentire>/Extensions` as `Extensions/Sentire` as in Sentire's readme. This
  includes `SystemOverwrites/RecNodeProxy.sc`, which adds the two recording
  methods the recorder calls. Use the classes of the same checkout.
- The quarks Sentire asks for: JITLibExtensions, SenseWorld, wslib (with their
  dependencies, such as MathLib).
- Sentire's web front end starts with `main-headless.scd`; it needs `ws2udp` and
  `qr` (`pip install ws2udp "qrcode[pil]"`) and opens a web server on port 8720.
- `sha256sum` (GNU coreutils).
- A JACK server at **48000 Hz**. Sentire's settings give a block size of 64 and
  a server latency of 0.4 s; the recorder stops if they differ.

## Record

Run from the repository root. Without a sound card, start a dummy JACK server
first:

```bash
jackd -n rec -d dummy -r 48000 -p 128 &
export JACK_DEFAULT_SERVER=rec JACK_NO_START_SERVER=1

third_party/polyddsp/sc/sentire/record_sentire.sh ~/sentire ~/recordings/forestPad
```

On PipeWire, put `pw-jack` in front of the command instead (untested).

The first argument is the Sentire folder, the second the output folder. Use one
folder per sound, outside the Sentire folder, with no folder called `test` in
its path (the trainer refuses those).

| Variable | Meaning | Default |
|---|---|---|
| `RECORD_SOUND` | file in `Sounds/`, without `.scd` | `02_forestPad` |
| `RECORD_KEY` | name of its `SentireSoundEnvironment` (only for other sounds) | known for the three above |
| `RECORD_TAKES` | number of takes, at least 2 | 20 |
| `RECORD_SECONDS` | length of each take's curve, a whole number, at least 30 | 60 |
| `RECORD_PORT` | SuperCollider server port | 57131 |

Each take lasts about 15 s longer than its curve, so the default needs about
25 minutes. A finished take is not recorded again: run the same command to
continue an interrupted run. To change the settings, use a new folder.

Takes 4, 11 and 17 are **val** takes (with fewer than 4 takes, the last one),
7, 14 and 20 are **test** takes, the rest are **train** takes. `splits.json`
lists only takes that were recorded.

The output is one `.aiff` and one `.json` per take, `splits.json`, and the
sensor curves in `proximity_curves/`.

## Verify

Needs Python with `numpy` and `soundfile` (the training environment has both).

```bash
python third_party/polyddsp/sc/sentire/verify_recording.py ~/recordings/forestPad
```

It fails on takes that are cut short or clipped at the output, that have a
silent channel or a gap in one master channel, whose root note never changes, or
whose sensor, touch gate and sound are not in step. Test takes are only opened with
`--include-test`. The thresholds were tried on the three sounds above. The check
of the touch sound against the gate has some slack: a sound that is off by less
than about 0.15 s can pass.

Not checked, so listen to some takes yourself:

- gaps in the master shorter than 0.2 s, or while the sound before the effects
  is silent or nearly silent (RMS below 1e-4);
- whether the root frequency is the right note, or stops changing part way
  through a take;
- for sounds other than the three above, whether the root changes at all.

The three sounds draw their notes at random, so in rare cases a good take keeps
one note and is rejected. Delete its `.aiff` and `.json` and record it again.

## Train

Install the trainer as in `third_party/polyddsp/README_MULTIVOICE.md`, then:

```bash
cd third_party/polyddsp
python -m polyddsp.train_multivoice --config configs/multivoice/forestPad.yaml \
    --data-root ~/recordings/forestPad --out-dir runs/forestPad_1
```

Use `harmonicSwarm.yaml` or `mossAndMist.yaml` for the other sounds. A sound
that is not one of these can be recorded with `RECORD_KEY`, but training it
needs a new sound description (see "Adding a new sound" in the same README).

## Licence

The recorder, its launcher and the verifier in `third_party/polyddsp/sc/sentire/` are GPL-3.0-only
(see `LICENSE` there), because the recorder uses the Sentire classes.
