# forestPad Phase 3: validation and audio-format design

Status: design and observations, not authorization for live work or code
changes. Phase 2 completed at `4359403`; Phase 3 integration baseline is
`848a8fd20f0a0ac79c01403be177a78ca7b6f331`. Runtime stability PASS remains
disabled until calibration and independent review.

## Training, output and collaborator formats

The following are distinct stages, not interchangeable file contracts:

1. **Training source takes:** the associated forestPad configuration specifies
   `/home/marcello/sentire/Recordings/Dataset_v7_13ch_20261210` at 48 kHz.
   The verified `curve_001`–`curve_003` AIFF files have 13 channels and
   32-bit floating-point samples. These takes use scripted injected
   controls; they are not physical-controller validation.
2. **Training targets:** `polyddsp/data_v7.py` in
   `/home/marcello/Documents/polyddsp-fork-wt-export/` reads the 13-channel
   recordings as float32 and combines stereo audio stems into mono float32
   targets at 48 kHz. The loader expects its multichannel input and sidecar
   metadata, not an arbitrary standalone mono WAV.
3. **Offline validation exports:** `polyddsp/train_multivoice.py` writes
   mono 48 kHz PCM-16 WAV. The six files in
   `/home/marcello/Documents/polyddsp-runs/forestPad_20k/val_renders/step_014000/`
   were checked and match this format.
4. **Real-time generation:** `polyddsp/export/nnar.py` describes a mono
   float32 output tensor at 48 kHz. The recorder determines file format:
   the Phase 3 raw capture is five-channel FLOAT WAV; the safe listening
   extraction is mono 48 kHz PCM-24 WAV.
5. **Suggested collaborator interchange:** mono, 48 kHz, 32-bit float WAV
   matches the internal target's channel count, sample rate and precision.
   It is a proposed interchange format, **not** a direct input contract for
   the existing 13-channel AIFF/JSON loader. The earlier proposed PCM-16
   collaborator target is superseded by Marcello's decision to follow the
   training audio.

Source code and headers support these distinctions, but no retained manifest
proves that `/home/marcello/Documents/polyddsp-runs/export/forestPad.ts`
(SHA-256 `2d61e6704596a864a5505173cbfb8fdbdbd8afc5c410d31cbf199125ec3bdcf0`)
derives from a particular `forestPad_20k` checkpoint.

## Evidence and limits

- Phase 2's offline characterization and 211 passing offline tests are
  documented in `FORESTPAD_PHASE2_RESULTS.md`.
- The two-cycle synthetic diagnostic is archived at
  `/home/marcello/Documents/polyddsp-runs/forestpad-phase3-diag-20261214/`.
  The original 30-second synthetic diagnostic is at
  `/home/marcello/Documents/polyddsp-runs/forestpad-phase3-cont30-20261214/`;
  its control plot is in the sibling `forestpad-phase3-cont30-controls-20261214/`.
- The corrected 30-second synthetic ramp and touch test, its source diff,
  listening file, controls graph, results and checksums are at
  `/home/marcello/Documents/polyddsp-runs/forestpad-phase3-ramp30-20261214/`.
  It was a user-authorized one-off fixture, not a change to historic controls.
  Its gate matched the specified proximity threshold across all 1,441,024
  recorded frames.
- These diagnostics returned **INCONCLUSIVE**, not a stability pass. They do
  not establish physical-controller performance, 200-cycle or ten-minute
  stability, leak freedom, clock drift, or absence of transient routes.
- Marcello found the corrected audio very good and very close to the original.
  He expected modulation after approximately three seconds of sustained touch
  but heard very little. This is important but not currently blocking; the
  root cause is uninvestigated. Compare the original and model in a separately
  reviewed future follow-up.
- Never play the raw five-channel capture: it includes an unscaled frequency
  control. Listen only to the extracted mono audio, initially at low volume.

## Existing source references

- The handoff exists in the protected checkout at
  `/home/marcello/Documents/interactive_ddsp/docs/FORESTPAD_HANDOFF_20261214.md`,
  SHA-256 `55362002acf26568edd345400fda5b6904947b72ad860704261e309d8d147319`;
  it is not absent merely because it is untracked in BASE.
- `sc/verify_dataset_v7.py` is a historical script, not a missing document:
  Git commit `ea8564c` contains blob
  `f28d321bf0a28d92b5fa3ae812c810ab11fbb8c8`.
- The untracked `tests/record_osc.py` in BASE is a generic OSC logger, not
  proof of a physical-controller capture. `scripts/measure_alignment.py`
  targets its documented six- and seven-channel layouts, not the five-channel
  Phase 3 capture without separate reviewed adaptation.

## Candidate next tracks

1. **Physical controller:** design capture of actual controller messages and
   synchronized audio, identify clock domains and an explicit synchronization
   event, and preserve recorded controls unchanged. Do not treat synthetic
   fixtures as physical evidence.
2. **Instrumentation:** separately design and review bounded RSS time-series
   and synth-count baselines, monotonic heartbeat checks, meaningful paired
   timing boundaries, and a strategy for sensitivity to unrelated events on
   the shared JACK graph. Current RSS maximum and sample count cannot establish
   growth; the observer is best effort.
3. **Calibration and stability:** separately design calibrated marker, timing,
   signal and resource criteria before 200-cycle and ten-minute tests. Thresholds
   are not established by these short diagnostics. Preserve raw outputs,
   provenance, checksums and independent review.

Each future live session requires its own independently reviewed plan and
explicit user authorization. Harness or verifier changes require a separately
reviewed implementation plan. This document authorizes neither.
