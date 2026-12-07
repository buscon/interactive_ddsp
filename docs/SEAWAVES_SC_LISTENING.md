# SEAWAVES SC LISTENING — standalone SuperCollider patch

Standalone, Sentire-free listening patch for the Task-4 RAVE pilot model
(`step_15000_streaming.ts`, v2 causal, 48 kHz, streaming export of
`pilot_20261205_162106`). Headless-verified on Linux (JACK, TCP 57116); the
macOS/CoreAudio path is NOT yet tested (see Limitations). The model file lives
OUTSIDE git.

## Files (owned by this task)

- `sc/seawaves_standalone.scd` — interactive patch (setup / load / play / change / free)
- `sc/test_seawaves_standalone.scd` — bounded headless test (isolated process, alternate port)
- `docs/SEAWAVES_SC_LISTENING.md` — this file

## Model path

Default (Mac): `~/Documents/Bamberg/interactive_ddsp/models/step_15000_streaming.ts`
Override: env `SEAWAVES_MODEL_PATH` or `~seawavesConfig = (modelPath: ...)`.
A missing model is a clean error ("model file not found: ..."), never a crash.
Copy e.g. from
`/home/marcello/data/seawaves_rave/training/pilot_20261205_162106/exports/step_15000_streaming.ts`.

## Usage (interactive sclang, evaluate line by line)

```supercollider
"~/Documents/Bamberg/interactive_ddsp/sc/seawaves_standalone.scd".standardizePath.load;
~seawavesSetup.value;      // boots server at 48 kHz ONLY if not already running; never kills/reboots a running server
~seawavesLoad.value;       // async NN.load; validates 4-in/1-out decode at 48 kHz; sets ~seawaves[\ready]
~seawavesPlay.value(0.5);  // start: u=0.5, gain 0.1 (conservative default)
~seawavesSetU.value(1.0);  // sweep u 0..1 live (lagged 0.08 s, clipped)
~seawavesSetGain.value(2.0); // raise gain gradually; hard ceiling 8.0
~seawavesFree.value;       // stop (idempotent)
```

The patch contains no `0.exit` and never quits/kills the server — safe to load
in a long-running interactive session. If the server is already running at a
non-48 kHz rate, setup throws an actionable message
(`s.options.sampleRate = 48000; s.reboot;`) instead of rebooting for you.

## Sound chain

`u.clip(0,1).lag(0.08).linlin(0,1, -3.2766, 6.0826)` -> latent dim 0
(train-only 5th/95th percentile, `pilot_20261205_162106` control metadata);
dims 1..3 fixed at train mean `[-0.2328, -0.3741, -1.6585]`;
`NN(\seawavesRave, \decode).ar(inputs, bufferSize: max(minBufferSize, driverBlockSize))`
-> `Sanitize` -> `LeakDC` -> `* gain.clip(0,8)` -> `Limiter.ar(sig.clip2(0.85), 0.85, 0.01)` -> `Pan2`.
Output is strictly peak-safe (<= 0.85), but the limiter does NOT guarantee a
safe perceived volume: start at gain 0.1 and raise gradually (max 8).

## Headless test (Linux CI / this machine)

```bash
env -u DISPLAY -u WAYLAND_DISPLAY QT_QPA_PLATFORM=offscreen \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TMPDIR=/home/marcello/data/seawaves_rave/tmp \
  SEAWAVES_MODEL_PATH=/home/marcello/data/seawaves_rave/training/pilot_20261205_162106/exports/step_15000_streaming.ts \
  SEAWAVES_TEST_PORT=57116 \
  SEAWAVES_TEST_LOG_DIR=/home/marcello/data/seawaves_rave/training/sc_test_<unique> \
  timeout 180 pw-jack sclang sc/test_seawaves_standalone.scd < /dev/null
```

Uses TCP port 57116 (avoids 57110/57120/57220/57221) and refuses to run if a
default server is already up, so it never disturbs user sc processes. Checks:
48 kHz boot, decode 4 in / 1 out at 48000, play, u in {0.0, 0.5, 1.0} each
finite / non-zero RMS / peak <= 0.85 / RMS varies across u, free -> silence,
clean quit. Results land in `SEAWAVES_TEST_LOG_DIR/results.txt`. Objective
measurements only — no perceptual claims.

## Limitations

- Headless test evidence is Linux/JACK only (TCP 57116, 48 kHz boot, real model,
  u sweep, free-silence). The macOS/CoreAudio 48 kHz boot path is UNTESTED —
  first run on the Mac may need `s.options.sampleRate = 48000; s.reboot;` if the
  device opens at another rate (the patch reports this and never reboots for you).
- `"~/...".load` does not expand `~` in SC — always use `.standardizePath.load`.
- Measurements are objective RMS/peak only; no perceptual claims.
- Gain 0.1 is deliberately quiet; raise gradually (max 8), the limiter caps
  peaks at 0.85 but does not guarantee safe perceived volume.

## Attribution / licenses

- Source recordings: EigenScape, CC BY 4.0.
- Model: trained with acids-rave 2.4.0 @ aa586ae (MIT); inference via nn.ar /
  nn-tilde 1.5.2 — CC BY-NC 4.0 (non-commercial). The `.ts` weights are not
  committed to git.
