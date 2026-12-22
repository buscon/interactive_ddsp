# forestPad strict-load preflight

**Status: synthetic checks only.** Neither real checkpoint has been deserialized
for this task. The [provenance note](01-provenance.md) supplies the expected
file hashes. SHA-256 checks agreement with those values, not authenticity.
Even a pass cannot establish which source, configuration or runtime trained
the files. It says nothing about audio quality, streaming or deployment.

## Before any real load

Independently verify the isolation and dependencies first. Use a disposable,
unprivileged, network-disabled container with a trusted immutable image, no
GPU or audio devices, credentials, host sockets or writable host mounts.
Enforce CPU, memory, process, temporary storage and wall-time limits externally.
Mount only the reviewed script, source subset and two input files read-only.
Use regular files without symlinks. Allow memory for both serialized files,
decoded tensors, copies and model state. The script is **not a sandbox**:
`-I`, hashes and restricted unpickling cannot prevent resource exhaustion or
library vulnerabilities.

Use an independently reviewed, pinned and patched CPU-only PyTorch build
with `weights_only` and `get_safe_globals`, PyYAML and trusted Python 3.10+
dependencies available under `python -I`. Verify image and package provenance
outside the run. No installation, fetching or network access during preflight.
If the runtime has extra safe globals, missing dependencies or unsupported
APIs, stop. Do not relax the loader, allowlist classes or retry with pickle.

Use a reviewed export of `polyddsp-fork` commit
`ced920c27a216a8ec467f98122bf6563a33102dd`. Never add an untrusted checkout
to the import path. The script pins the bytes of both package initializers,
`losses.py`, `model/{decoder,noise,sentire_envelope,multivoice}.py` and
`configs/multivoice/forestPad.yaml`. These are the required paths relative
to the export root (Python files under `polyddsp/`). It checks all hashes
before executing the in-memory source bytes, rejects preloaded `polyddsp`
modules and uses empty package search paths. It does not check unrelated
files or Git HEAD. The constructor follows `train_multivoice.build_model`:

```text
SentireMultiVoiceDDSP(sr=48000, frame_hop=192, n_voices=14, n_continuous=8,
  n_harmonics=8, noise_bands=129, voice_embedding_dim=8, z_dim=16,
  gru_hidden=256, mlp_hidden=256, mlp_layers=3)
```

The omitted defaults must be `envelope_name="forestPad"` and `use_noise=True`.

## Commands

Synthetic tests from the project root (pytest and dependencies already present):

```sh
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -B -m pytest -q -p no:cacheprovider \
  --noconftest tests/forestpad_investigation/test_preflight.py
```

Only inside the separately verified container, with `best.pt` and
`ckpt_014000.pt` under `/inputs/run`:

```sh
python3 -I -B /tools/preflight.py --source /inputs/source --run /inputs/run
```

Require exit zero and the final pass line. Record the image digest, package
versions, script revision, output and exit status. Both checkpoint hashes
must match before either verified byte buffer reaches
`torch.load(weights_only=True, map_location="cpu")`. The script requires
nonempty plain tensor mappings, compares the pair, rejects state-method
overrides and hooks throughout each fresh model, checks the schema before
`strict=True`, then compares loaded state against independent input tensors.
Comparisons cover key sets, shapes, dtypes, strided CPU layout and logical
element bytes in contiguous order, including signed zeros and NaN payloads.
They do not compare storage aliasing, strides or archive metadata, or certify
finite values. Any error or interrupted run leaves compatibility unverified.
