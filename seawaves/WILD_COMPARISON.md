# V2 / Wild offline comparison

This tool compares an exported Wild TorchScript model against the pinned V2
artifact. It is not a candidate exporter, a deployment tool, a hardware test,
or a substitute for listening. The tool and its results require independent
review before use.

## Tests

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
/home/marcello/data/seawaves_ddsp/venv-export/bin/python -m pytest \
  -p no:cacheprovider seawaves/tests/test_compare_wild.py
```

The full-length end-to-end test (about 4 minutes and 1.1 GB per run) is skipped
unless `SEAWAVES_FULL_TEST=1` is set.

## Trust and invocation

The user must ensure no other process able to write the listening root or its
ancestors interferes for the entire comparison, including same-UID and
effective-group writers. The `--trusted-writer` flag asserts this precondition;
it does not establish it. Directories and ACLs are inspected, writes use
exclusive descriptor-relative creation, identities are checked, and
publication uses no-replace rename. Uncooperative transient substitutions are
outside this assumption. Incomplete hidden staging folders are never deleted
automatically. Inspect and handle them manually if a run fails.

After separately exporting and reviewing a candidate, provide its actual SHA-256:

Run from the repository root with the export interpreter:

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
/home/marcello/data/seawaves_ddsp/venv-export/bin/python -m seawaves.eval.compare_wild \
  --candidate /absolute/path/to/seaWaves_wild.ts \
  --candidate-sha256 CANDIDATE_SHA256 \
  --output-dir /home/marcello/data/seawaves_ddsp/listening/NEW_NAME \
  --trusted-writer
```

Keep both thread variables: with the default of one thread per core (24 here)
the run is about 8 times slower, which also widens the time in which a new file
in the repository aborts it.

The output must be a fresh direct child of the pinned listening root. V2, the
original source, the bank, stats, design and historical control key are hashed
against pinned inputs; the Wild export manifest is checked against those input
hashes and the supplied candidate hash. Model bytes, filesystem identities,
the manifest, source state and protected inputs are checked for drift before
publication. **Do not add or change any file anywhere in the repository during
a run**: the source state includes the names of untracked files, so the run
would fail at the end. A full run takes about 4 minutes, 0.9 GB of memory and
1.1 GB of output (reviewer measurement on synthetic models). The `key.json` source and candidate manifest document provenance;
they are not an independent review.

`completion.json` is written only after the drift checks and the rename, with
the hashes of `key.json` and `metrics.json`. **A folder without it is
incomplete.** Published output can have `FAIL` or `NOT_MEASURED` acceptance:
the CLI exits 0 for PASS, 1 for FAIL, 2 for NOT_MEASURED. A failed operation
can leave staging material. The verdict fails closed: an unknown check or
status fails, and a missing required check is `NOT_MEASURED`. A PASS only covers the stated
numeric offline checks; it does not prove that the audio is pleasant, safe to
listen to, real-time capable, or correct on a forestPad.

## Controls and audio

All model renders use 48 kHz, seed 1234567, 1024-sample callbacks and native
gain +1.7575876641916413 dB without separate normalization. Each mix and stem
pass starts with a fresh instance. Files retain the 192-sample transport FIFO
and original scenario duration. Analysis windows shift control time by 192
samples. Controls are not delayed; gate pooling takes the maximum within a
192-sample hop and sensor pooling uses the final sample.

The seven historical scenarios and their three control-stream hashes match the
existing full-set key. `08_low_proximity_steps` adds five four-second levels
0.1–0.5 between two-second silences. `09_continuous_hold` holds proximity and
touch high from 2–42 s, then releases for four seconds. The latter physical
gate is generated from float32 mapped proximity strictly greater than 0.98;
equality is off.

Every `<scenario>/<stream>/` contains `v2.wav`, `wild.wav`, and their
`__background` and `__waves` stems. Historical `both` trajectories are
preserved even where proximity/gate combinations violate the strict physical
rule. `proximity_only` and `touch_only` are counterfactual isolated controls.
Touch-only includes contact background; the wave stem isolates wave audio.
The `shortlist` preserves scenarios 03, 04, 07, 05 in that order, followed by
08 and 09. `_CONTROL.wav` contains two control channels, **not speaker audio**.

`key.json` flags, per scenario and stream, any contradiction of the rule
"touch iff mapped float32 proximity > 0.98", with its duration in seconds. For
`both` this is 20.0 s in 02, 6.4 s in 03, 31.6 s in 05, 3.8 s in 06 and zero
elsewhere. It records the source scenario and hashes of the 18 shortlist files.
Float WAV files hold a time stamp, so compare runs with `samples_sha256` (raw
float32 samples), not the file `sha256`.

## Required checks on rendered audio

These are derived from the controls, for every scenario, stream and model.
Control frame k is heard from output sample (k+1)·192. "Sound" means any
nonzero sample; magnitude thresholds are used only where stated.

* Mix and both stems are exactly zero without controls, from 51 frames after
  the last active frame (50-frame master fade).
* No wave before the first touch (Wild: exactly zero; V2, whose wave stem is a
  subtraction: at most 1e-4).
* V2: a touch after 0.5 s without touch gives wave sound within 0.5 s.
* Wild: every wave of the schedule computed from the gate (touch onsets and the
  repeats of a hold) has, in its first 0.1 s, an RMS of at least −10 dB relative
  to the near background (nominally it is 11–14 dB above it).
* Wild: the wave stem is exactly zero outside 270 frames from each scheduled
  start (250-frame voice and 20-frame filter tail).
* Wild: the background rises by at least 1 dB at each step of proximity
  0.1, 0.2, 0.3, 0.4, 0.5 (nominally 2.2 dB). This is a probe holding each level
  for 1 s from a fresh instance. Scenario 08 itself is not used: the recording's
  own level changes more over its 24 s than one step, so its plateau levels and
  ratios need not rise and are descriptive only.
* While proximity is at least 0.1 for 0.5 s or more, every 0.1 s of the
  background stem has sound.
* Latency probe: after silence, the first sound of a touch is exactly at
  onset+192 samples; after release the output is exactly zero within 51·192
  samples.

They show presence, silence, coarse levels and timing, not that the sound is
right.

## Stems and measurements

Wild's public forward and `forward_stems` use separate pristine instances;
stems carry gain and master envelope but precede the output clamp. V2 uses
separate diagnostic instances at 1/64 gain, then restores scale: background
uses `silent_db=+inf`, and wave is unclamped mix minus background. It is
independently checked against a background-bank-muted render with its
background-and-wave-muted floor subtracted. Diagnostic saturation and
nonfinite samples are rejected. The largest errors, muted-floor peak, and mix
identity are recorded. The fixed 1e-4 full-scale tolerance (−80 dBFS) allows
float32 subtraction and independent rendering roundoff; it is an engineering
tolerance, not evidence of perceptual equivalence.

The report includes pre-clamp peak and clipping counts, sample and 4x
oversampled peaks, full and matched-control-window RMS, relative mix-level
changes, onset-boundary differences, early and decay RMS, 1–1.1 s tail,
high-frequency fraction (energy at 6 kHz and above, of the total) and
first-difference roughness proxies. Low-proximity
levels use the last 1.5 s of each four-second step, after smoothing settles.
The 05 release window keeps proximity on after touch; 04 taps may be
master-muted 200 ms after release. These proxies are descriptive rather than
perceptual verdicts. The Wild acceptance target is pre-clamp peak at or below
−1 dBFS and zero clipped samples; V2 headroom is reported separately.
The headroom check covers one seed only (1234567). In a reviewer's in-memory
test of scenarios 05 and 09 (stream `both`) with the −3 dB output offset, Wild
exceeded −1 dBFS in 16 of 24 other seeds and clipped a few samples in 3 of them
(V2: 5 and 2). A headroom PASS therefore need not hold for other seeds.

Irregular-callback equivalence, re-entry, partial-hop reset fade and seed
change are checked separately. Reset fades V2's pending clamped mix, whereas
Wild fades its separate pending stems before clamp. The 10001-frame mapper
trace records starts and captured intensity through the 30 s plateau; it
checks 31 starts through frame 7500, 46 through frame 9999, and event 47 at
frame 10000. The 40-second rendered hold separately checks its event count.
