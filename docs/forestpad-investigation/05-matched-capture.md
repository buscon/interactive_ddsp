# forestPad matched capture — design only

Compare the original pre-effects sound with a baseline driven by the **same
recorded controls**. This proposal establishes neither availability nor
feasibility. It covers synthetic input, not physical-controller validation.
The earlier design (`4564367:scripts/sustained_touch/forestpad_reference/README.md`)
does not authorize this run. Require separate explicit capture authorization
and independent review of the implementation, trajectory, routing and safety
before any live work. Stop on unknowns.

## Two distinct requests

| Take | Required recorded timeline, relative to the programme start |
| --- | --- |
| Standard example | `[0,5)` s: three distinct touches with gate-off gaps. `[5,10)` s: proximity sweep with no touch. `[10,20)` s: a separate sustained touch. Export exactly 960,000 frames per version at 48 kHz. |
| Extended comparison | Separate take with a verified off interval, onset, **at least 960,000 consecutive active samples**, release and off margin. For review: retain the first two phases, then hold from 10 to 31 s before release. |

Agree on exact short-touch boundaries, sweep shape and margins before
implementation. Log planned and observed sample indices. Check count, order,
gaps and duration independently of the minimum-hold validator. The standard
hold is ten seconds; never concatenate, stretch, replace or silently extend
it to pass the long-hold check. Seek approval for any schedule change.

## Conditions for a future run

1. Review [provenance](01-provenance.md) and [preflight](02-preflight.md).
   Pin patch identity, code, configuration, dependencies, device, seeds and
   checkpoint by version/hash. Require independently verified provenance and
   successful strict load of the intended baseline before capture.
2. Design a dedicated single-take recorder. **Never run or source**
   `d8ecda9:sc/record_dataset_v7.scd`, even with a selection filter: it builds
   all 20 curves before selection (including held-out identifiers), writes
   metadata, deletes partial files and can overwrite outputs (lines 621–629,
   741–765, 816). Allow only a newly specified input. No dataset discovery,
   held-out data or metadata access, alias lookup or historical curve generation.
3. Use a fresh private durable directory per attempt, created exclusively
   under a verified parent. Reject symlinks and collisions; exclusive-create
   every file, including partials, logs and manifests. Publish without
   replacement. Preserve failed attempts as incomplete; never resume or delete.
4. Require verified isolation before launch and throughout recording. Settings
   such as `SC_JACK_DEFAULT_INPUTS=none:none`, `SC_JACK_DEFAULT_OUTPUTS=none:none`
   and `JACK_NO_START_SERVER=1` are **not proof**. Review actual backend,
   server identity, ports, auto-connect policy and graph; require no hardware,
   monitor or unrelated connections. No shared JACK changes, including server
   start/stop, configuration or disconnections. Abort on uncertainty or
   unexpected routing; clean up only verified session-owned resources.
5. Reset instrument, detector, buffers and model state independently per take.
   Record from a known reset, including zero-input warmup (propose 4 s),
   quiet lead (1 s), release and tail (5 s). Verify settling and gate-off
   margins. Replay the entire recorded history through the model before
   cropping; no hidden priming, resets at onset or state loss between chunks.
   Use whole 192-sample hops, logging any discarded trailing remainder outside
   the analysis interval.

## Capture contract and acceptance

Use one 48 kHz sample clock and one interleaved float recorder. Verify tap
identity, node order, block size, units and common start/end sample anchors.
Record frame counters and check drift, gaps, duplicated blocks, overruns and
dropouts. Reject missing or inconsistent timing evidence; wall-clock launch
times and audio correlation alone do not synchronize controls.

Historical zero-based map (`d8ecda9:sc/record_dataset_v7.scd:10–27,775–783`):

| Channels | Meaning |
| --- | --- |
| 0–1 | Master after effects; excluded from comparison |
| 2–3 | Original stereo pre-FX mix |
| 4–5, 6–7 | Continuous and touch stereo stems respectively |
| 8, 9, 10 | Raw injected sensor (0–1), binary gate, root Hz |
| 11, 12 | Mapped proximity and timer (seconds), diagnostics |

At `polyddsp-fork@ced920c`, `polyddsp/train_multivoice.py:43,277` and
`polyddsp/model/multivoice.py:429–459,517–545` require **[root Hz, raw sensor,
gate] = [10, 8, 9]**. Hash and verify exact sample equality at model input.
Never substitute ch11, planned values or regenerated controls.

For **new synthetic takes only**, follow [03-trajectory](03-trajectory.md):
check binary ch9, active at ≥0.5, intervals `[first active, first inactive)`.
Require ch11 exactly 1 at every active sample, including both edges of every
touch. Proximity without touch is valid. The recorder's planned 0.98 crossing
is not detector evidence. Verify attack, release, hysteresis, smoothing and
tap timing independently. Whether both edges can satisfy coupling is unresolved.
Stop if uncertain or violated; no grace, shifting, clamping or repair.
Do not judge or modify historical controls.

Reject unequal lengths, wrong rate, nonfinite values, invalid control ranges,
unexpected silence, clipping or unexplained discontinuities. Inspect audio
peaks, flat tops and overload flags before gain; distinguish floating-point
headroom from actual saturation. Keep control channels out of audio peak tests.

## Timing and bounded comparisons

Define positive delay `d` as an event at `i` appearing downstream at `i+d`.
Before accepting any correction, verify the sign with a known-index delayed
impulse fixture and independently confirm path timing with synchronized
edge/tap evidence. Predeclare a diagnostic search bound (proposed ±1,200
samples at 48 kHz), report residuals and uncertainty across edges, and reject
ambiguous or boundary estimates. Never optimize alignment against model output.

| Historical delay | Interpretation and handling |
| --- | --- |
| 64 samples (1.33 ms) | Gate to trigger/timer under the recorder's node order; check timer and applicable root changes. Model handles delayed gate features internally. |
| 256 samples (5.33 ms) | Sensor delay in the model's proximity path before frame averaging and mapping. Check against mapped diagnostics accounting for smoothing, not as a pure ch11 copy. |
| 960 samples (20 ms) | Continuous-layer limiter delay only. Advance that stem once for the training-target reconstruction. |

These are historical conventions, not additive offsets or measurements of a
new run (`polyddsp/model/multivoice.py:18–28,57–65`; `polyddsp/data_v7.py:12–18,105–125`).
Do not pre-delay inputs. Verify unshifted stereo mix minus both stems at
≤−60 dB residual power relative to non-silent mix power. Investigate any
mismatch before proceeding. Downmix each stereo pair as `(L+R)/2`.
For `N` frames, preserve raw mix `M[i]` and construct `C[i+960] + T[i]`
only for `0 ≤ i < N−960`. An impulse at continuous index 1960 must land at
1000; touch at 1000 stays there. Use common valid support including model
hop limits, log crop indices, and never wrap, pad or shift the entire mix.
If stems are unavailable, explicitly document the reduced comparison:
raw pre-FX versus baseline only, with unresolved relative delay. Require
review of that fallback; no invented reconstruction or third export.

## Review package

For the standard example propose **three 20 s mono WAVs and three matching
plots**: raw original pre-FX, reconstructed original and baseline. Use the
same programme crop and axes; show waveform, level, root, sensor, gate and
mapped proximity with phase markers. Keep extended outputs separate.
For the extended hold compare RMS and modulation of 50 ms RMS frames in
fixed `[1,3)`, `[7,9)` and `[17,19)` s windows relative to recorded gate
onset. Report timing uncertainty and restrict conclusions to those windows
and takes; no causal or long-term stability inference.

Apply one common attenuation across listening exports (cap the largest
absolute peak at −3 dBFS, never boost). No per-file normalization. Recheck
finite samples, peaks, duration and clipping after encoding. **Never play raw
multichannel files.** Only reviewed mono exports qualify for low-volume
listening. Keep raw material, private source, paths and identifiers private;
commit no audio, checkpoints or private artifacts.

Retain an access-controlled manifest with authorization and review references,
source identities, reset/warmup and state history, routing evidence, intended
and recorded traces, channel/clock checks, edge indices, delays, exclusions,
gain, windows and output hashes. Independently verify SHA-256 checksums of
raw inputs, manifest and derivatives against a separate non-self-hashing list.
