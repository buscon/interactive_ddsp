# forestPad Phase 4: candidate validation protocols

**Status:** design only; no live session, playback, code change or training is
authorized. All proposed procedures below are unexecuted and require a
separately reviewed implementation/session plan. Runtime stability PASS remains
disabled. Do not assume that a physical controller is connected.

Phase 3 completed locally at `90b2f0ca6cde20e03847e713efd42ed192eaa863`.
The approved Phase 4 plan was merged locally at
`728aa6cd3caf90dd422c47a542fe4c8980cd9cae`.

## Evidence and boundaries

- The completed Phase 3 captures used **synthetic controls**. They are not
  evidence of physical-controller validation; see
  `docs/FORESTPAD_PHASE3_RESULTS.md`. No physical-controller capture has been
  established by this investigation.
- The preserved synthetic harness records five channels: generated audio,
  frequency control, sensor control, gate and marker. This does not imply
  that a physical-controller capture path already exists.
- `/home/marcello/Documents/interactive_ddsp/tests/record_osc.py:1-72`
  is a generic OSC-to-CSV logger using a monotonic clock. It is a tool, not
  evidence of a recorded physical-controller session. Relevant actual OSC
  addresses, message semantics, transport and hardware remain to be established.
- Marcello clarified that the expected modulation after about three seconds of
  sustained touch is handled internally by each Sentire sound environment,
  not by an OSC stream. He prefers to proceed without this feature for now if
  it is not readily solvable and investigate it later.
- In `/home/marcello/sentire/Sounds/02_forestPad.scd:12,32,36,78,119-122,152-160`,
  timer and proximity-related behavior appears in the original implementation;
  its mapping uses `Sweep.ar` on touch. In the associated export,
  `/home/marcello/Documents/polyddsp-fork-wt-export/polyddsp/export/nnar.py:3-4,32,89-93`,
  the model interface accepts root frequency, raw sensor and gate and returns
  mono audio; it has no separate timer input. The v7 loader records a timer
  channel among other source channels and reconstructs frontend history
  (`polyddsp/data_v7.py:43-47,137-169`).
- The cause of the limited modulation heard in the generated ramp30 file is
  **uninvestigated**. Neither the absence of a separate timer input nor the
  listening observation proves that modeling this behavior is impossible.

## Track A: physical-controller validation — proposal

The purpose is to establish what controls arrive from the real controller and
how the model responds, while preserving recorded controls unchanged. It is
not a 200-cycle or ten-minute stability test.

### Design prerequisites

1. Establish the controller, Sentire and model mapping from actual
   documentation and, during a separately authorized session, observed
   messages. Record message names, units, timing and provenance; do not invent
   an OSC timer or assume a particular hardware connection.
2. Select a capture architecture and specify channel mapping and clock
   domains before execution. A single-clock SuperCollider capture may avoid
   cross-device alignment only if all required streams really are captured
   on that clock; demonstrate that in the separately reviewed plan.
3. If independent OSC and audio clocks are used, design a common synchronization
   event visible in **both** streams. An audio-only marker is insufficient.
   Consider anchors at start and end, record their detection uncertainty and
   assess offset and potential drift; do not claim precise alignment without
   evidence. The existing logger and harness have not been established to
   implement this combined procedure.
4. Any routing, recording, observer, logging or analysis adaptation needs its
   own reviewed implementation plan. Preserve the existing controls and raw
   files; do not add control-relationship checks.

### Candidate session safeguards

- Require independent review and explicit user authorization for the
  particular session. Verify model identity against SHA-256
  `2d61e6704596a864a5505173cbfb8fdbdbd8afc5c410d31cbf199125ec3bdcf0`
  where that model is selected.
- If reusing the preserved harness, verify its native observer adapter and
  compile-only preflight, and check the existing default JACK configuration
  at 48 kHz / 256 frames. Use `JACK_NO_START_SERVER=1` and the harness's
  `SC_JACK_DEFAULT_INPUTS/OUTPUTS` safeguards as applicable. Never start, stop,
  or reconfigure the shared JACK server as part of this proposal.
- The observer is best effort, snapshots are non-atomic, and transient routes
  cannot be ruled out. Its shared-server connection callback can abort on
  unrelated graph changes; a quiet graph is a precaution, not proof.
- Specify fail-closed stop conditions and identify and clean up **only
  processes owned by the session**, using the reviewed harness's identity
  safeguards where applicable. Do not terminate unrelated processes.
- Preserve raw capture and control logs in a fresh durable directory under
  `/home/marcello/Documents/polyddsp-runs/`, with source/version information,
  clock and synchronization evidence, manifest and `SHA256SUMS`. Verify
  checksums independently. Numeric acceptance criteria remain uncalibrated.
- Never play a raw five-channel capture: it may contain unscaled controls.
  For listening, separately extract audio channel 0 only, at unity gain;
  reject non-finite samples and peaks above 1.0 before PCM conversion, verify
  the mono file against source, and start playback at low volume.

## Track B: sustained-touch comparison — deferred

This is important but **not a prerequisite for proceeding** with the core
controller-validation design. The Phase 3 listening feedback and relevant
audio remain in
`/home/marcello/Documents/polyddsp-runs/forestpad-phase3-ramp30-20261214/`.

A future separately reviewed and explicitly authorized plan could compare
the original sound and the model using a documented matched trajectory,
captured controls, justified alignment, safe mono listening files and
predefined exploratory modulation measurements. It should report uncertainty
and limitations rather than infer a cause from a single listening impression.
Potential model or training changes require their own reviewed plan. No such
comparison or change is authorized by this document.

## Handoff and next gates

The design and resulting artifacts require independent high-level review and
user proof approval before local integration. Any future live work needs a
separate session-specific approval. No push, PR, merge to the protected
starting branch, or control modification is authorized. Record results,
delegation, the draft-review issues and remaining uncertainties in the Phase 4
results document.
