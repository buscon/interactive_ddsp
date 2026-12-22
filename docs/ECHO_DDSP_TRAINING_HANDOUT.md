# Echo / UWB DDSP training handout

**Audience:** Echo / `uwb_synth` team, including t2x.  
**Status:** guidance and proposed gates, not a verified runnable recipe or an
authorization to start a new training run. Check the current Contact D code,
data, model and user approvals before choosing commands or parameters.

## Aim

Learn the relationship between Echo's recorded controls and the corresponding
sound, then test both (1) reconstruction of the source mapping and (2) whether
the mapping responds meaningfully to new gestures. A good spectral loss or a
convincing static example alone does not demonstrate interactive fidelity.

The existing Sentire models and Echo's Contact D model are different systems.
Do **not** substitute Sentire's root-frequency / sensor / touch inputs for
Echo inputs, or presume their model architecture or data layout is the same.
In particular, **tracking validity is not a touch gate**. A touch signal
derived from a proximity threshold is a new, explicit transformation; it is not
the captured validity signal. Use it only with an interface and evaluation plan
appropriate to the specific trained model.

## 1. Inventory and freeze the experiment

1. Identify the exact Echo sound or stem and model to train: source version,
   trainer, existing checkpoint (if continuing), audio target, control names,
   order, units, ranges, rates, preprocessing and validity/event semantics.
   Ask t2x to check the actual Contact D run artifacts rather than infer them
   from this handout.
2. Keep original recordings immutable. Record file hashes, source/config
   revisions, dependencies and capture provenance. Distinguish synthetic/demo
   from physical tracking data; document which domain the model is meant for.
3. Freeze disjoint **whole-take** training, validation and final test splits
   before model selection. Keep the final test set untouched until the plan
   permits evaluation. Separate related sessions or participants where needed
   to prevent leakage; don't call previously inspected material held out.
4. Confirm enough varied examples for the intended task: control range, slow
   and fast movement, long holds, transitions, silence, tracking dropout and
   event types. Duration is not a universal substitute for coverage.

## 2. Establish paired audio and controls

- For the documented Echo capture, `ticks.jsonl` contains observations and
  outgoing OSC; `stems.wav.sync.csv` maps sync sequence numbers to audio-server
  frames. Join and validate them, checking missing, duplicate and out-of-order
  markers, coverage, clock drift and uncertainty. Server-block marker timing
  and OSC scheduling are not sample-accurate audible-onset measurements.
- Check the actual capture version and selected stem rather than assuming all
  recordings use the same schema. The documented standard capture contains two
  tag stereo pairs and a shared stereo pair; mono exports are separate files.
  Confirm sample rate, channel order, duration, finite samples, levels and
  clipping; listen to safe mono exports, not raw multichannel control captures.
  Compare mono with the stereo source where appropriate: downmixing effects or
  spatial sound can cause phase cancellation.
- Plot **aligned audio level and each input against time** for several takes.
  Check selected events against recorded sync evidence and measure any lag,
  smoothing, attack and tail rather than optimizing alignment against model
  output. Document the sign, method and uncertainty of any correction.
- Preserve state versus discrete events. For example, a strike trigger must not
  silently disappear in a zero-order-held control grid. Define handling of
  validity, stale tracking, gaps, dropout hold, initial state and release.
  Do not convert a missing value to a meaningful zero without justification.

### Existing converter is only a possible starting point

`/home/marcello/Documents/uwb_synth/docs/ECHO_PILOT_CONVERTER.md` describes a
specific **tag-1 pilot**, not a generic Contact D training pipeline. It selects
five tag/motion state channels, resamples marked controls to a 100 Hz grid and
uses mono 48 kHz audio; it does not establish an event-capable Contact D dataset.
It warns that normal trainer imports were broken when documented. Recheck
current code and environment rather than assuming the warning is either fixed
or still current.

`docs/paired_take_v1.md` specifies a portable alignment format, not a
trainer-ready Sentire dataset: its current profile requires mono 48 kHz PCM and
100 Hz controls, and it rejects trigger semantics. Do not copy the older
manifest example in `docs/DDSP_PIPELINE_HANDOVER.md` in place of that schema.
The loader's cached index and physically cropped audio requirement also need
verification when using that path. These restrictions are properties of that
particular pipeline, not universal DDSP requirements.

## 3. Choose and test the training pipeline

1. Compare the chosen target's sound with the model's representational capacity:
   polyphonic chords, inharmonic strikes, effects and separate stems may need
   different treatment. Do not assume a monophonic harmonic-plus-noise model
   will reproduce them. Decide explicitly whether to model one mix, individual
   stems, dry sound plus effects, or another design.
2. Specify input normalization from **training data only** and apply the same
   transform and channel order at validation, inference and live use. Record
   rate conversion and interpolation; avoid future-data leakage.
3. Before a full run, independently review the plan and run an authorized
   small smoke test: data loading, shapes, sample/control alignment, forward
   and backward pass, finite loss and gradients, non-silent output where
   expected, checkpoint save/reload and short validation render. Verify the
   actual trainer imports and device/dependency versions. A process exit code
   or a checkpoint alone is not a pass.
4. For the full run, use a fresh output directory and record exact command,
   commit, configuration, seed, split manifest, hashes and environment. Save
   periodic training/validation logs and checkpoints. Select the best checkpoint
   by a predeclared validation criterion, not necessarily the final step.
   Inspect raw logs and artifacts independently; stop on NaNs, unexplained
   silence, data leakage or invalid alignment.

Exact steps, chunk lengths, batch sizes, loss terms, early stopping and compute
limits must be chosen for the **actual** Echo data and model after inspection;
Sentire's 20,000-step setup is not a universal recipe.

## 4. Evaluate what matters

- Compare source and model on the same recorded controls and aligned time
  interval; disclose gain matching and preserve unnormalized versions.
  Include original, model audio and same-basename control plots. Compare
  onsets, continuous response, sustained holds/modulation, release, quiet
  segments, event timing and sound character. Check multiple pitches or
  gestures as applicable.
- Review metrics as diagnostics (e.g. spectral error, level, onset timing,
  dropout and finite output), not as a substitute for listening. Test long
  holds separately: mossAndMist sounded good overall but its long-touch
  modulation was missing even when metrics improved.
- After model selection, evaluate the reserved test takes under the agreed
  protocol. Keep development examples, synthetic tests and final test results
  clearly labelled.
- Separately test response to real controller trajectories and only then
  consider a monitored live deployment test. A rendered WAV, offline inference,
  or a silent passing test does not establish real-time or crash stability.
  Use the existing audio server without reconfiguration; live tests require
  their own reviewed routing and authorization.

## 5. Handoff back to Marcello

Provide the run folder, best checkpoint and step, config and split provenance,
raw train/validation logs, exact evaluation files and control plots, and a
short list of failures and uncertainties. Distinguish recorded evidence from
claims still awaiting independent high-level review. Ask Marcello to assess
sound and interaction before declaring readiness.

### Decisions for t2x

- Which current Contact D checkpoint/training code and dataset are in use?
- What do its actual control channels mean, including tracking validity?
- Are strike events and long holds represented faithfully in the intended
  dataset and model?
- Which target stem and which train/validation/test takes are appropriate?
- Is the requested Sentire-derived proximity curve only an inference test, or
  is a separately designed Echo-compatible training dataset intended?

References: `docs/FORESTPAD_QUARANTINE_REPORT.md`,
`docs/HANDOFF_20261216.md`, `docs/paired_take_v1.md`, and
`/home/marcello/Documents/uwb_synth/docs/interactive-ddsp-echo-meeting-briefing.md`.
