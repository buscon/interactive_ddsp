# Moss and Mist: sustained-touch ablation results

**Status:** Listening milestone accepted by the user; experimental, not deployment-validated. This note follows the historical records in [01-capture.md](01-capture.md) and [02-experiment-handoff.md](02-experiment-handoff.md). Their earlier unresolved listening assessment predates the ablation below.

## Chronology

1. Experimental training produced a best checkpoint at step **14,000**, validation loss **7.7343**, SHA-256 `b396bec850036010512407676f5415325ef02cb395775e5409925be8e1140f33`. The upper-harmonic safeguard remained unverified; training was explicitly authorized as an experiment.
2. The initial examples sounded good to the user but lacked sustained-touch modulation. In the subsequent matched long-touch comparison, the user's verdict was: "the original has a modulation which is not there in both the baseline and the optional-modulation version".
3. Exploratory, single-seed CPU band diagnostics informed three independently switchable, zero-shot interventions: `pitch_drift`, `noise_flutter`, and `slow_breathing`. All default to `false`; the single-factor renders enable one at a time, and `ABC` enables all three. No additional training was performed for these interventions.
4. The render manifest identifies code revision `1859d937c42b477f8774d59c79e556c304b4934c`, based on `6c772803`; the local integration revision is `06878ff`. These identifiers record provenance, not a promise that the historical local environment or artifacts are publicly available.
5. After listening, the user said exactly: **"the most noticeable is the pitch drift only, but we can also use all three combined. good job! with this we are done with moss and mist."**

## Matched listening set

The local, non-public directory `/home/marcello/Documents/polyddsp-runs/moss-single-factor-20261215/` contains six mono WAVs and matching plots:

| File | Comparison |
|---|---|
| `original_ch2_3_mono.wav` | Original pre-FX channels 2/3 mixed to mono; no model modulation applied |
| `baseline_model.wav` | All three flags off |
| `pitch_only.wav` | Pitch drift only |
| `noise_only.wav` | Noise flutter only |
| `slow_only.wav` | Slow breathing only |
| `ABC.wav` | All three enabled |

The same captured controls were used for the model renders. The captured active hold was **20.089729 s**; files are **33.012 s** at 48 kHz, with the original capture trimmed by 64 samples. All six share gain **0.4727865853602428**. The seed was reset to **0** before each CPU render. The original comparison is the captured signal, not modified by the interventions; mono conversion, trimming and shared gain are rendering operations.

The local provenance record is `manifest.json` in that directory, with file checksums in `SHA256SUMS`. The manifest identifies the capture, checkpoint, code revision, renderer and configuration hashes, flags, gain, seed, device, and per-variant outputs. It does not claim stochastic equivalence across chunk sizes. These paths point to local artifacts and are not public downloads; this note is not a standalone reproduction package.

The original renderer is archived locally beside the run artifacts at `/home/marcello/Documents/polyddsp-runs/moss-single-factor-20261215/moss_single_factor_render.py`. Its presence and SHA-256 `84e3969be2a10a9b3e46597a8ccc6a212cb26dce144b808fe00b5c0a7db7b525` were verified against the manifest. It is not portable and is not included in the public repository.

The moss validator extension remains local on `orch/moss-model` at `22fdd92` and is not included in the selective public branch. The vendored `third_party/polyddsp/tests/test_moss_ablation.py` uses `git archive 6c772803`; this requires the source repository containing that revision, not the outer repository. The test is excluded by root pytest and is not a self-contained public-repository test.

## Interpretation and limits

Exploratory band diagnostics reported an original spectral-centroid range of **21.12 Hz**, versus **23.40 Hz** for pitch-only, and high-band 2–8 Hz modulation power of **0.0997** for the original versus **0.1615** for noise-only. Slow breathing was exploratory. These descriptive comparisons and the user's listening judgment do not establish the physical cause of the original modulation or generalize beyond this example. The band diagnostic values are not in the render manifest; they are recorded here as reported exploratory observations.

This is **one captured example and one seed**, not a population evaluation. The older baseline was rendered on CUDA, whereas this set used CPU; the manifest reports that the baselines are not sample-exact, so their differences must not be attributed solely to the interventions.

The moss upper-harmonic safeguard is still unverified. Held-out test curves `007`, `014`, `020` and recording `830737` remain unopened. There has been no physical-controller or live `nn.ar` validation, and this listening acceptance does not demonstrate training improvements, generalization, or deployment safety. `forestPad` is a separate sound and its sustained-touch question should not be assumed resolved by this result.
