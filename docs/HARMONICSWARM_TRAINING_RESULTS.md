# harmonicSwarm multivoice training: results and future examples

## Outcome and listening feedback

Marcello listened to the validation examples and said: **“the sound is
excellent and even the modulation of the staying in touch is clearly and
nicely there.”** This is his subjective assessment of these examples, not a
held-out test or a live-controller or deployment validation. It does not
establish why sustained-touch modulation was less audible in forestPad.

## Training and verification

- Training source: `/home/marcello/Documents/polyddsp-fork-wt-sounds`, branch
  `multivoice-sounds`, commit `6c77280372283eeec7c68f86f00019fc74ce5920`.
  The source checkout was unchanged by this work.
- The v7 dataset had 14 train and three validation takes validated on CPU;
  held-out test takes 007, 014 and 020 and ID 830737 were not opened. A
  separately copied, hash-verified train/validation-only view avoided the
  unmodified loader's sidecar scan of test takes.
- Hydrogen (Herdr `t12`) implemented the standalone validator. Its initial
  test-ID exclusion flaw was caught in review and fixed before real data
  validation. The synthetic tests passed and Neon (`t15`) independently
  reviewed the code, dataset measurements and checksums. Validator integration:
  local merge `8fe923b79b84a12b951d8df8d89d3320fc2ede79`.
- A 100-step GPU smoke test passed. The full run used an RTX 5090, batch size
  4 and seed 0. It exited successfully at step **11,000**, early-stopped after
  three consecutive validation-loss increases, rather than reaching the
  planned 20,000 steps. Peak allocated GPU memory was 6.73 GiB.
- The lowest validation loss was **4.669952 at step 6,000**; the logged oracle
  baseline was approximately 6.0352. `best.pt` SHA-256:
  `89efe508306df61cb221d89cd0d692a75f4b84b2424b4d2e7ca06386b0852645`.
  These metrics are not a perceptual quality or generalization guarantee.
- Neon independently checked the raw logs, checkpoint lineage, the nine WAVs
  and control plots. No shared JACK server manipulation or playback was
  required. The protected starting branch was not merged.

## Artifacts

- Run, logs, checkpoints and detailed results:
  `/home/marcello/Documents/polyddsp-runs/harmonicSwarm_20k_20261214/`.
- Validation report and checksums:
  `/home/marcello/Documents/polyddsp-runs/harmonicswarm-data-validation-20261214/`.
- Verified train/validation-only copy:
  `/home/marcello/Documents/polyddsp-runs/harmonicswarm-trainval-view-20261214/`.
- Derived training config:
  `/home/marcello/Documents/polyddsp-runs/harmonicswarm_trainval_20261214.yaml`.
- Three generated, three RMS-matched and three original-reference mono WAVs,
  with manifest and checksums:
  `/home/marcello/Documents/polyddsp-runs/harmonicSwarm_examples_20261214/`.
- Three corresponding plots with manifest and checksums:
  `/home/marcello/Documents/polyddsp-runs/harmonicSwarm_examples_controls_20261214/`.
  Plotting script is preserved in the run directory as
  `plot_swarm_val_controls.py`, SHA-256
  `05a6614f1cd26cd6b079308d6daa3eb06a80ad35fae782e4c46eaa76ecf1552d`.

The existing examples use validation curves 004, 011 and 017, and last about
66 seconds each. `model_matched` uses RMS gain matching; all WAVs are saved as
mono 48 kHz PCM-16 after clipping. Start playback at low volume. The plots show
frequency, raw sensor and touch gate (model inputs) and the recorded Sentire
timer (not a separate model input). They mark the nominal 1,920-frame / 40 ms
target delay compensation relative to the unshifted recorded reference and the
0.5-second evaluation preroll. This is not a calibrated audible alignment.

## Standing format for future results

Marcello requests **three approximately 20-second sound files and three
corresponding control plots**, with each plot sharing its sound file's
basename:

1. **0–5 seconds:** three individual touches.
2. **5–10 seconds:** a proximity sweep from 0 to 1.
3. **10–20 seconds:** touch begins and remains active for ten seconds.

The exact timing and duration of the first three touches, pitch choices, bit
depth and offline versus live rendering are not yet specified; settle these in
a separately reviewed plan. Preserve historical controls, and do not add
touch/proximity relationship checks. The existing 66-second validation
examples do **not** implement this new format.

## Remaining boundaries and workflow

The held-out test, physical-controller validation and live/export stability
remain unestablished. Investigate forestPad modulation separately; its cause
remains unknown. Do not start, stop or reconfigure shared JACK, and never play
raw multichannel control captures.

For future tasks Marcello prohibits SAIA; normally prioritize local models and
use OpenAI as fallback. For GPU-training work use OpenAI rather than local GPU
inference; Neon `t15` independently reviews, Hydrogen `t12` handles suitable
programming, and Claude requires explicit prior approval. Save task/model plans
at the start of phases and outcomes and issues at the end. Work remains local;
do not push or merge into the protected starting branch without authorization.
