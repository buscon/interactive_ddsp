# Generic paired-take pilot

This offline smoke test pairs two synthetic performances with their controls,
then runs one training step. Run the Bash blocks in order from the repository
root, in the same shell, with Python 3 and the dependencies in `requirements.txt`.

**Alignment produces two files, not three.** The README Quick Start lists
`audio.wav` alongside the alignment outputs. At `c66e5bb`, the aligner writes
only `aligned_controls.npz` and `alignment_manifest.json`. You supply the WAV
separately before training.

## 0. Work around the startup error at `c66e5bb`

Both CLIs import `engine_ddsp`, whose `__init__.py` imports missing legacy
modules (`model` and `data`). In this revision the README commands stop at
`ModuleNotFoundError: No module named 'engine_ddsp.model'`. For this pilot,
copy just the required modules into a fresh temporary directory with an empty
package initializer. The checkout stays intact. The trainer may print a Git
diagnostic there and record `git_hash: unknown`; keep the source revision
with your run notes.

```bash
code=$(mktemp -d)
mkdir "$code/engine_ddsp"
touch "$code/engine_ddsp/__init__.py"
cp engine_ddsp/{paired_data,paired_take,generic_ddsp,synth}.py "$code/engine_ddsp/"
cp prepare_paired_take.py train_paired_ddsp.py config_paired_v1.yaml "$code/"
cd "$code"
```

## 1. Make two raw takes

See [the raw `paired_take_v1` schema](paired_take_v1.md) for the manifest,
CSV formats, clock mapping and gap rules. Here both streams start at zero on
the same clock. Each CSV row sets two states that persist until the next row.
The validation performance uses a different sequence, not a crop of training.

```bash
export PILOT="$code/pilot"
python3 - <<'PY'
import os, wave
from pathlib import Path
import numpy as np
import yaml

root = Path(os.environ["PILOT"])
for split, levels in [("train", [0.2, 0.6]), ("val", [0.5, 0.3])]:
    d = root / "raw" / split
    d.mkdir(parents=True)
    rows = ["timestamp,level,colour"]
    parts = []
    for i, level in enumerate(levels):
        colour = 1 - level
        rows.append(f"{i / 2},{level},{colour}")
        t = np.arange(24000) / 48000
        parts.append(level * np.sin(2 * np.pi * (400 + 100 * colour) * t))
    with wave.open(str(d / "tone.wav"), "wb") as w:
        w.setparams((1, 2, 48000, 0, "NONE", "not compressed"))
        w.writeframes((32767 * np.concatenate(parts)).astype("<i2").tobytes())
    (d / "states.csv").write_text("\n".join(rows) + "\n")
    take = dict(
        schema_version="paired_take_v1", take_id=split, profile="mono_48k_100hz_v1",
        audio=dict(path="tone.wav"),
        controls=dict(path="states.csv", format="wide_periodic_csv",
                      timestamp_column="timestamp", timestamp_unit="seconds",
                      timestamp_origin="sample_zero", timestamp_meaning="state_change"),
        channels=[dict(name=n, osc_address="/pilot/" + n, osc_arg_index=0,
                       unit="normalized", semantics="state", initial_value=None)
                  for n in ("level", "colour")],
        clock=dict(mode="shared_clock", offset_s=0.0),
        alignment=dict(partial_frame_policy="reject", require_full_coverage=True))
    (d / "take.yaml").write_text(yaml.safe_dump(take))

cfg = yaml.safe_load(Path("config_paired_v1.yaml").read_text())
cfg["data"].update(root=str(root / "takes"), chunk_s=1.0)
(root / "pilot.yaml").write_text(yaml.safe_dump(cfg))
PY
```

## 2. Align, then supply the matching audio

```bash
for split in train val; do
  src="$PILOT/raw/$split"
  dst="$PILOT/takes/tone_curve_$split"
  python3 prepare_paired_take.py --manifest "$src/take.yaml" --out "$dst" || break
  cp "$src/tone.wav" "$dst/audio.wav" || break
done
```

Use fresh output directories. The copy works here because each source already
meets the trainer's stricter requirements:

- **Mono 48 kHz PCM16.** The loader reads samples as `int16` without checking
  the sample width. It defaults to `audio.wav` beside the aligned manifest.
- **Full coverage from sample zero.** For `F` frames, check that both sets of
  `audio_sample_bounds` equal `[0, F * 480]` and the WAV contains exactly
  `F * 480` samples. The loader slices from zero without applying the window
  offset. Do not pair a later alignment window with the full source WAV.
- **Every control valid and finite.** Check `valid_mask.all()` and
  `np.isfinite(controls).all()` in each NPZ. Masking the loss cannot prevent
  invalid inputs from entering the model.
- **At least one complete chunk per take.** A chunk needs `int(chunk_s * 100)`
  frames. This example has 100 frames and 48,000 samples per take; the stock
  10-second setting needs 1,000 frames. Validation counts only full chunks.

## 3. Check identity and order before training

`PairedTakeDataset` scans immediate subdirectories of `data.root`. Here
`tone_curve_train` and `tone_curve_val` share the sound ID for `tone`. An
aligned manifest's `split` takes precedence; otherwise a directory name
containing `val` or `test` (case-insensitive) selects validation, and all
others select training. Check both split assignments in `takes/index.json`
after the first load. **Remove the generated `index.json` and rebuild by
loading again after any changes**: the cache checks directory count only.

Manually compare each manifest's ordered channels with its NPZ `channel_names`
and the index. Expect `level`, then `colour`, with distinct addresses
`/pilot/level` and `/pilot/colour`, both at argument zero. Verify units and
the meaning of each column across both performances.

Why this matters: the raw schema permits different arguments at one address.
The index instead keys the first accepted take's channels by **OSC address
alone**, collapsing repeated addresses, then sorts by argument index
(`osc_arg_index` stored as `arg_index`). Equal indices preserve insertion
order. The loader reads control columns **positionally**, without reordering
them or cross-checking each take's channel identities against the first.
Matching counts alone cannot detect swapped controls. Use distinct addresses
and identical column order consistent with that sort in every take.

## 4. Run the pilot

```bash
python3 train_paired_ddsp.py --config "$PILOT/pilot.yaml" \
  --root "$PILOT/runs" --name smoke --steps 1 --batch 1 --eval_every 1
```

`--root` selects the output location; `data.root` selects the takes. Look for
one file and one chunk in each split, the expected channel order, finite
training and validation losses in `$PILOT/runs/smoke/train_log.csv` at step
zero, and `final.pt` in that run directory. A checkpoint alone does not prove
an update occurred: non-finite losses can cause skipped steps.

**Keep generated artifacts private.** This pilot writes absolute local paths
to `takes/index.json`, `runs/smoke/config.yaml` and `runs/smoke/log.json`.
TensorBoard event filenames can include the hostname. Before sharing copies,
inspect both filenames and contents and remove local paths and identifiers.

This checks the pipeline, not sound quality. `GenericControlDDSP` uses an
experimental pitch proxy, `220 + 440 * sigmoid(mean(controls))` Hz per frame.
In this example the mean stays constant even as the target pitch changes.
A generic training checkpoint is not automatically compatible with a real-time
host; model loading, control mapping and streaming behaviour need separate checks.
