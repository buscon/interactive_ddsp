# Multivoice Sentire: training readiness and execution design

**Status:** planning only. No dataset validation, recording, code change,
training, evaluation, export or live use is authorized by this document.
The first objective is to develop the remaining Sentire environments;
physical-controller validation may follow later.

## Evidence from the read-only inventory

| Environment | Current evidence | Readiness |
|---|---|---|
| harmonicSwarm | `~/sentire/Recordings/Dataset_v7_13ch_harmonicSwarm` contains 20 AIFF/JSON filename pairs. Its split file lists 14 train, 3 validation and 3 test. | Candidate first; contents and compatibility not validated. |
| mossAndMist | `~/sentire/Recordings/Dataset_v7_13ch_mossAndMist_20261211` contains four filename pairs and `05_moss_and_mist_curve_005.aiff.part`; its 14/3/3 split is a plan, not completed inventory. | Not ready; preserve the partial file and establish how to complete the dataset. |
| whisperingCanopy | No v7 canopy dataset was identified in the locations searched. The v6 dataset lists 20 pairs; its metadata describes a seven-channel format. | Not ready; establish whether suitable v7 data exists before proposing recording. |

File counts and metadata descriptions do not establish format, integrity,
coverage, stem residuals, split correctness or usable training data.
`~/sentire/Recordings/Dataset_v6_20261122` lists 20 pairs for each of the
three sounds; do not assume these seven-channel files substitute for v7
training data. The search did not establish the absence of other datasets or
models everywhere.

The clean `multivoice-sounds` polyddsp worktree is at
`6c77280372283eeec7c68f86f00019fc74ce5920` and includes all three sound
implementations and configurations. The separate `multivoice-export`
worktree at `4d32d91352cb2e0fda18e5f591143f39ea3d5907` lists only the
forestPad configuration. Compatibility between training and export is not
established. The moss configuration's data root differs from the inventoried
directory, and the canopy configuration points to a v7 directory not found in
the inventory; neither is authorization to modify configurations.

The three Sentire source files contain internal touch-timer mappings. This is
source evidence, not proof of what a model will reproduce. ForestPad's limited
audible sustained-touch modulation remains unexplained and non-blocking.

## Sequence and gates

### 1. harmonicSwarm: first candidate, not an approved run

Prepare a separately reviewed, explicitly authorized validation plan for
available train and validation files. Establish file/sidecar integrity,
actual sample format and channel layout, provenance, split assignments, stem
residuals, coverage and loader compatibility, with reproducible thresholds
and failure reporting. Preserve source files and controls. Do not inspect or
tune on held-out ID `830737` or test-split content; the swarm split lists test
takes 007, 014 and 020. Inspect test labels and counts only during readiness.
Any uncertainty in split provenance blocks training.

Inspect the sound-specific training implementation and forestPad run
configuration and raw logs for a defensible starting point; their existence
does not prove a successful or transferable run. Resolve train/export
compatibility through a separately reviewed plan. If programming is needed,
scope a future Hydrogen `t12` task to an exact repository, branch and files,
with explicit authorization; do not assume a code change is necessary.

Only after evidence passes review, propose a sound-specific GPU training plan
identifying immutable code/config/data provenance, train and validation splits,
compute and storage budget, checkpoint schedule, monitoring, stop conditions,
failure handling and validation-based checkpoint selection. Obtain independent
high-level review and explicit user authorization before starting. Train one
sound at a time; verify logs and checkpoint artifacts independently.

### 2. mossAndMist

Determine the status of the partial fifth take without altering it. A
separately reviewed and explicitly authorized recording plan is required if
additional v7 recordings are needed. Do not resume, overwrite, rename or
remove the partial file as part of this phase. Resolve the data-root mismatch
under its own authorized plan. Apply the same readiness and training gates
once sufficient data are available.

### 3. whisperingCanopy

Check whether a suitable v7 dataset exists beyond the inventory. If not, a
separately reviewed and authorized recording plan may be needed. Evaluate
whether older recordings can serve as references without assuming they meet
the current loader requirements. Apply the same readiness and training gates.

## Evaluation and release

For each sound, predefine a separately reviewed and authorized evaluation:
held-out testing only after checkpoint selection, matched original/model
trajectories and safe mono listening, including sustained touch. Record
uncertainty and avoid treating audible modulation alone as proof of overall
model fidelity. Export and live use require separate reviewed plans and
authorization. Never play raw multichannel control files or start, stop or
reconfigure shared JACK. Preserve recorded controls unchanged; do not add
touch/proximity relationship checks.

Stop and ask Marcello before assuming or investigating a new apparent
contradiction. Maintain local-only writer branches and obtain independent
review and user proof approval before each local integration merge.
