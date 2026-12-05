# Latent-space sonification: offline mapping and live Sentire

This repository contains two related but distinct workflows:

1. **Offline reproduction/adaptation** — map a CSV to latent trajectories and
   decode them with a user-supplied TorchScript model using Python.
2. **Live Sentire adaptation** — map Sentire proximity and touch signals to a
   RAVE decoder in SuperCollider. This is a live-control adaptation, not the
   paper's dataset standardization/PCA-ranked trajectory procedure.

The paper is Stötzner & Nürnberger, “Exploring Latent Space Audio Generation
for Data Sonification” (SMC 2026, CC BY 3.0). The author notebook and its model
are separate materials; this project does not include them.

## Requirements and model files

The Python CLI requires Python 3, NumPy, and PyTorch (`torch`); the project
`requirements.txt` also lists other packages used elsewhere in the repository.
Run commands from the repository root. No model is bundled. Supply a local
TorchScript RAVE model that exposes `decode` and the metadata needed to
determine its latent input width (`decode_params` or `latent_size`).

For example, `/tmp/opencode/n-tuc-latent-ref/RAVEmodels/artificialmusic.ts`
was present in the development environment used for implementation and review.
That path is only an example and is not expected to exist on another computer.
Before copying or downloading any model or notebook, check its source and
license and confirm that you are authorized to use it. The upstream author
repository has no license grant identified in the project review; do not
redistribute its notebook or model, and do not infer permission from this
documentation.

## Offline Python CLI

Check the current command syntax with:

```sh
python3 -m sentire_latent.cli --help
```

The input is a headerless numeric CSV by default. A time series must have
exactly one column. An instance CSV has one instance per row, with columns in
this order: petal length, sepal width, sepal length, petal width. Standardization
uses sample standard deviation (`--ddof 1`) by default; change it explicitly if
your data require a different convention.

Example: decode a four-row single-column series with the **paper** time-series
preset. Replace the model path with a model you are authorized to use.

```sh
cat > /tmp/latent-series.csv <<'EOF'
value
100
120
130
150
EOF

python3 -m sentire_latent.cli /tmp/latent-series.csv \
  --skip-header \
  --kind timeseries \
  --preset paper \
  --model-path /path/to/authorized-model.ts \
  --output /tmp/latent-series.npy \
  --seed 0
```

`--skip-header` skips exactly one row. The output is a NumPy `.npy` waveform,
not a WAV file; the command prints model metadata, normalization statistics,
trajectory/output shapes, and sample rate when available. `--dimensions`
defaults to 4, and extra model input channels are zero-padded by default.

The `paper` and `notebook` presets intentionally differ. For time series,
`paper` places the standardized values in latent dimension 0; `notebook`
multiplies that dimension by 1.8 and sets dimension 1 to the series minimum.
For instances, the paper preset uses the documented sign-flip scheme with
deterministic implementation choices; the notebook preset additionally clamps
latents to ±3 and truncates the decoded waveform to half length. These are
explicit preset behaviors, not claims that the notebook is licensed for
redistribution or that every model will sound alike.

## Live Sentire / SuperCollider

Live mode requires a running Sentire installation and audio server, the
SuperCollider `nn.ar` extension, and a compatible local TorchScript model.
Start Sentire and its audio server first. Set the model path either in the
configuration or in the environment:

```sh
export SENTIRE_LATENT_MODEL_PATH="/path/to/authorized-model.ts"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
```

Then, in SuperCollider, configure **before** loading `sc/sentire_latent.scd`:

```supercollider
~sentireLatentConfig = (
    modelPath: "/path/to/authorized-model.ts",
    allowSampleRateMismatch: false,
    idleGate: true,
    gain: 0.05,
    latentHopSamples: 2048, // only if validated for this exact model
    driverBlockSize: 1024,  // set to the actual audio-driver callback size
    bufferSize: nil
);
"/absolute/path/to/interactive_ddsp/sc/sentire_latent.scd".load;
```

`modelPath` can be omitted when `SENTIRE_LATENT_MODEL_PATH` is set. Other
supported settings are `server`, `modelKey`, `zScale`, and `onReady`. The
decoder frame hop is required: `nn.ar` metadata in the installed ABI does not
reliably expose it. Do not copy the example value blindly; supply the hop
validated for the chosen model. `driverBlockSize` is an explicit driver
callback-size estimate, not SuperCollider's control block size. With
`bufferSize: nil`, the script chooses the greater of the model's minimum buffer
size and configured driver block size. A smaller async buffer can underrun;
buffer size zero is synchronous and may block the audio thread.

When loading succeeds, the script registers `latentContinuous` and
`latentInstance` in Sentire's sound-environment selector. Select one in the
Sentire interface, or from the SuperCollider interpreter:

```supercollider
~sentireLatent[\select].value(\latentContinuous);
// or
~sentireLatent[\select].value(\latentInstance);
```

`latentContinuous` maps smoothed proximity to latent dimension 0, proximity
velocity to dimension 1, and touch to dimension 2. `latentInstance` applies a
proximity-dependent polarity-flip pattern to the first two dimensions.
Remaining decoder inputs are zero-filled. The live mapping is calibrated for
wired raw proximity; the wireless profile uses a separate touch average and
has not been validated for this mapping. Sentire's touch threshold is a
separate sensor setting, not a threshold configured by this script.

## Calibration, level safety, and sample rate

Begin with a low `gain` (for example `0.05`) and headphones or monitors turned
down. `gain` is clipped to `[0, 0.5]`; the signal is also sanitized, DC-blocked,
gated at idle by default, and passed through an output limiter. These safeguards
do not replace conservative interface/monitor levels. Raise gain gradually
after checking the model's output. A zero latent input may itself decode to
audible sound, so do not disable `idleGate` unless a continuous drone is
intended.

First verify the physical proximity signal through Sentire's normal sensor
calibration and observe its range/response before listening at normal level.
The supplied headless test injects simulated proximity values; it does not
calibrate or test a physical sensor. Adjust sensor setup using Sentire's own
configuration rather than assuming a particular hardware range. Touch behavior
and wireless operation also need an on-device check.

The model's sample rate is compared with the audio server's rate. A mismatch
fails by default; `allowSampleRateMismatch: true` opts in and emits a warning.
For example, a 44.1 kHz model on a 48 kHz server changes playback pitch and
speed. Prefer a model matching the server rate where possible; opting in is
not resampling or rate conversion.

RAVE inference can take longer than a short audio callback. Keep
`OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1` for more predictable inference
cost, use an appropriate asynchronous buffer, and listen for dropouts. The
actual latency depends on the model, machine, audio driver, and buffer
configuration; no universal latency is promised.

## Listening check on a Mac

On the target Mac, first install/configure Sentire, SuperCollider, `nn.ar`,
and the audio driver as required by those projects. Obtain a model only from a
source whose terms permit your intended use; verify permission before copying
it to the Mac. Set the model path and thread-count environment variables in the
environment from which SuperCollider is launched, configure the validated
model hop and driver block size, then start Sentire and load the SC file as
shown above.

Start with gain low and output volume down. Confirm the selected environment,
move proximity slowly through its available range, then test touch and compare
the two environments. Listen for idle sound, clipping, dropouts, abrupt
transitions, and whether the 44.1/48 kHz rate choice is acceptable. Stop
playback and lower output before changing models or server settings.

The automated integration harness is headless and uses simulated proximity.
It is not a Mac test, a physical-sensor calibration, or a perceptual evaluation.
Timbre quality, perceived naturalness, hardware feel, and acceptable latency
must be assessed by listening on the intended setup; this documentation makes
no claims that those checks have been performed on a Mac.
