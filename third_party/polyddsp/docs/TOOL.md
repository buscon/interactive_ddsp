# From data to a model in Sentire

`scripts/ddsp_tool.py` runs the whole path with one command line:

    example or record -> train -> render -> export -> verify -> install

It only starts the other scripts of this folder, each in the right Python
environment. It prints every command it runs.

## What you need

- Linux (x86-64) for training.
- Python 3.12 with `venv`, and git.
- About 8 GB of disk space, most of it PyTorch.
- An NVIDIA card with a driver new enough for CUDA 13.2. Without one, training
  runs on the processor, which is far too slow for a real model.
- Free memory on the card: the example run reserved 7.15 GiB.
- To play the model: SuperCollider, [nn.ar](https://github.com/elgiano/nn.ar)
  and Sentire.

## Set up, once

```bash
git clone <repository URL> ddsp
cd ddsp/third_party/polyddsp
python3.12 -m venv .venv
.venv/bin/pip install -r requirements-multivoice-train.txt
python3.12 -m venv .venv-export
.venv-export/bin/pip install -r requirements-multivoice-export.txt
python3 scripts/ddsp_tool.py check
```

There are two environments because the trainer needs a new PyTorch, while nn.ar
contains PyTorch 2.3.0 and cannot read files written by a newer one. You do not
need to activate either.

If they are somewhere else, name them with `--train-python` and
`--export-python`, or with the variables `DDSP_TRAIN_PYTHON` and
`DDSP_EXPORT_PYTHON`. Each takes a python executable or a venv folder.

## Try it on artificial data

All commands are typed in `third_party/polyddsp`.

```bash
python3 scripts/ddsp_tool.py example --out example_data
python3 scripts/ddsp_tool.py train --data example_data --out runs/example \
    --steps 300 --val-every 100 --ckpt-every 100
python3 scripts/ddsp_tool.py render --run runs/example --data example_data \
    --out listen/example
python3 scripts/ddsp_tool.py export --run runs/example
python3 scripts/ddsp_tool.py verify --run runs/example
python3 scripts/ddsp_tool.py install --run runs/example --dest ~/sentire-models
```

**The last line puts a practice model where Sentire looks.** 300 steps show that
the tools work; the model does not sound finished. To only try it, use another
folder, for example `--dest /tmp/ddsp-models`.

The default sound is `forestPad`. For another one, add `--sound` to `example`
and `train`. The later commands read it from the run folder.

## With your own recordings

1. Record: [RECORDING.md](RECORDING.md). Its commands run from the repository
   root; the commands on this page run from `third_party/polyddsp`.
   whisperingCanopy cannot be recorded. The file format is described in
   [../README_MULTIVOICE.md](../README_MULTIVOICE.md).
2. Train, without `--steps` (the default is 20000):

   ```bash
   python3 scripts/ddsp_tool.py train --sound forestPad --data my_data \
       --out runs/forestPad_1
   ```

3. `render`, `export`, `verify` and `install` as above, with
   `--run runs/forestPad_1`. Listen to the files from `render` before you
   install.

`render` never opens test takes. Paths that contain a folder named `test` are
refused.

## The commands

| Command | What it does | Main options |
|---|---|---|
| `check` | says what is present and missing; exit code 1 if an environment is not usable | |
| `example` | writes artificial data | `--out`, `--sound`, `--seconds`, `--seed` |
| `train` | trains; writes `best.pt` into a new run folder | `--data`, `--out`, `--sound`, `--steps`, `--batch-size`, `--device` |
| `render` | scores the val takes, writes wav files | `--run`, `--data`, `--out`, `--device` |
| `export` | writes `<run>/<sound>.ts` | `--run`, `--checkpoint`, `--out` |
| `verify` | compares the `.ts` file with the Python model | `--run`, `--data`, `--report`, `--threads`, `--timeout` |
| `install` | copies the model to the folder Sentire reads | `--run` or `--ts` with `--sound`, `--dest`, `--force` |

`python3 scripts/ddsp_tool.py <command> --help` lists all options.

### verify

Run it before `install`; `install` does not check this for you. It passes only if
it ends with `PASSED` and exit code 0.

It takes several minutes (7 minutes on a 24-core computer that was also doing
other work), because it feeds the model blocks as small as one sample and
averages the noise over 32 runs. It gives up after one hour (`--timeout`, in
seconds); that counts as a failure. `--data my_data` also checks with the
controls of your val takes and takes longer.

`--seconds` shortens the test controls (default 20). Use the default for a model
you want to keep.

It runs on the processor. The model does many very small calculations. On idle
cores, 4 threads are about twice as fast (`--threads 4`), but when the cores are
busy with other programs they are several times slower than 1 thread.

### Threads

Every command runs its step with **1 processor thread**. To change that, set
`OMP_NUM_THREADS` and `MKL_NUM_THREADS`; the tool keeps your values. `verify` also
takes `--threads`. When you run scripts or tests of this folder without the tool,
set both to 1 yourself.

### install

`--dest` is always given by you:

- the Sentire patch of this repository reads `~/sentire-models`, or the folder in
  the variable `SENTIRE_DDSP_MODELS`;
- if your copy of Sentire keeps its models in its own `sentire-models` folder,
  give that one.

The file gets the name the patch loads (`forestPad.ts`, `harmonicSwarm.ts`,
`mossAndMist.ts`, `whisperingCanopy.ts`), and its checksum is written to
`SHA256SUMS` in the same folder. A different model with the same name is only
replaced with `--force`.

Then copy `sc/sentire/06_ddsp_models.scd` into Sentire's `Sounds/` folder, once,
and restart Sentire: [SENTIRE.md](SENTIRE.md).

## Limits

- **Training works on Linux only.**
- **Four built-in sounds.** A new sound needs Python code in
  `polyddsp/model/sounds`, a sensor curve and a yaml file in `configs/multivoice`
  (see the end of [../README_MULTIVOICE.md](../README_MULTIVOICE.md)), and also
  an entry in the Sentire patch.
- **The original models cannot be reproduced.** The private recordings they were
  trained on are not included.
- **The UwbSynth contact model was not made with this tool.** Its exporter is not
  published.

## Licence

MIT, except the files in `sc/sentire/` marked GPL-3.0-only.
