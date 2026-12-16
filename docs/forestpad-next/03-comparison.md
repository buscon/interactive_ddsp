# forestPad: matched original and model comparison

Design only. The question is how the original pre-effects sound and the
baseline differ under **one recorded control history per take**. The design
extends `ba2a1d6:docs/forestpad-investigation/{03-trajectory,05-matched-capture}.md`.
It does not establish capture feasibility or validate a physical controller.

## Two takes, two acceptance criteria

Use half-open intervals on a 48,000 Hz clock, relative to a logged programme
start sample. Freeze exact short-touch edges, the sweep curve and margins
before capture. Check observed edges, phase order, gaps and sweep against that
plan separately from the longest-run test.

| Take | Required recorded sequence | Review output |
| --- | --- | --- |
| Standard | `[0,5)` s: three distinct touches separated by off gaps. `[5,10)` s: proximity sweep, gate off. `[10,20)` s: fourth, sustained touch. | Exactly 960,000 samples per version, excluding warmup and tail. |
| Extended | Separate reset and recording. Propose the same first two phases, then `[10,31)` s active, release and quiet tail. Require verified off margins and at least 960,000 consecutive active samples in the intended hold. | Matched original and model over the same uninterrupted hold, with release retained separately from the hold measurements. |

The standard hold lasts 480,000 samples. Never stretch, concatenate or
substitute takes. One inactive sample splits a run.

## Control and state contract

Use a single synchronized interleaved recording. Verify tap identity, units,
node order and block size against the reviewed patch. Historical zero-based
channels (`d8ecda9:sc/record_dataset_v7.scd`, `polyddsp-fork@ced920c`):

| Channels | Use |
| --- | --- |
| 10, 8, 9 **in this order** | Model input: root Hz, raw injected sensor, binary gate. |
| 11, 12 | Mapped proximity and timer in seconds, diagnostics only. |
| 2–3, 4–5, 6–7 | Stereo pre-FX mix, continuous stem and touch stem, respectively. Exclude post-FX channels 0–1. |

Compare the actual model input sample for sample with the recorded triplet
and retain hashes. Never substitute channel 11, regenerate the plan or
pre-delay inputs. Require equal lengths, finite values, positive root Hz,
sensor and mapped values in `[0,1]`, and gate in `{0,1}`.

For **new synthetic takes only**, read gate ≥0.5 as active after checking
binarity. For each `[first active, first inactive)` interval, channel 11 must
equal exactly 1 throughout, including the first and last active samples.
Proximity without touch is valid. The planned 0.98 sensor crossing does not
establish detector timing. Attack, hysteresis, release, smoothing and tap
order may prevent coupling at either edge. Verify independently; stop on
uncertainty or mismatch. No grace samples, shifts, clamps or repairs. Draw
no conclusion about historical controls.

Reset instrument, buffers, detector and model independently for each take.
Record from reset; propose 4 s zero-input warmup, 1 s settled off lead and
5 s post-release tail. Replay the full recorded history from reset before
cropping, preserving state across chunks and phases. Plan whole 192-sample
hops; log any unused final partial hop outside the required support. Reject
unverified settling, missing history or insufficient support.

## Synchronization and reconstruction

Require common start/end sample anchors, continuous frame counters and no
drift, duplicated blocks, gaps, overruns or dropouts. Wall time alone is
insufficient. Before examining model output, fix the diagnostic search to
±1,200 samples: `d = downstream index − source index`, so positive means
late. Verify both signs with known markers. Require independent synchronized
tap evidence across edges; report residuals and uncertainty. Reject ambiguous,
boundary or out-of-range estimates. Never tune alignment against model output.

These are **independent historical conventions**, neither measured delays
for a new take nor terms to add:

| Samples | Path and check |
| ---: | --- |
| 64 | Gate to trigger/timer under historical node order. Check timer and applicable root changes; delayed gate features are internal to the model. |
| 256 | Raw sensor path before frame averaging and mapping. Account for smoothing; channel 11 is not a delayed copy. |
| 960 | Continuous-layer limiter only. Verify this path before advancing the continuous stem once for reconstruction. |

With stems, check the unshifted stereo residual `M − (C + T)` before
downmixing: require nonzero mix power and residual power ≤ `10⁻⁶` times mix
power (−60 dB). Stop on mismatch. Downmix each pair as `(L+R)/2`. Keep raw
`M[i]` unchanged. For `N` recorded frames reconstruct `C[i+960] + T[i]`
only on `[0,N−960)`. A continuous marker at 1960 lands at 1000; a touch at
1000 stays there. Never wrap, pad or shift the mix. Intersect valid support
with complete model hops and log absolute crop indices; require the entire
requested crop. If either stem is missing, omit reconstruction and seek
review for raw pre-FX versus model only, explicitly noting unresolved delay.

## Review package

For the standard take, plan **three mono WAVs and three matching plots**:
raw pre-FX, reconstructed original and model. With missing stems provide
only the reviewed pair. Use identical crop, axes and phase markers; show
waveform, level, root, raw sensor, gate and mapped proximity. The standard
hold lasts only 10 s, so it cannot support the `[17,19)` s window.

**Extended take only:** after verifying at least 20 s of uninterrupted touch,
measure `[1,3)`, `[7,9)` and `[17,19)` s from the recorded hold onset. Require
each complete window to lie within the active hold and common valid support
of all compared versions. Reject incomplete windows; never extend into release
or tail. For each version and window, report unscaled RMS and the standard
deviation of non-overlapping 50 ms linear RMS frames. Report timing uncertainty
and limit conclusions to these windows on the extended take.

Inspect audio separately from controls for unexpected silence, discontinuities,
flat tops and overload before gain. Distinguish float headroom from clipping.
Use one attenuation across all listening exports: for finite nonzero global
absolute peak `P`, gain `min(1, 10^(−3/20)/P)`. Verify encoded lengths, rate,
finite samples, peaks and clipping. Never audition raw multichannel files;
only reviewed mono derivatives qualify for low-volume listening.

## Separate authorization and safety gate

Before any live work require explicit capture authorization and independent
review of implementation, trajectory, routing and safety. Verify provenance,
strict baseline load, patch and configuration identities. Use only a dedicated
single-take design for new synthetic input; exclude legacy dataset recorders,
discovery and held-out material. Verify actual server, ports, auto-connect
policy and isolated graph before and throughout capture. Settings alone
cannot prove isolation. No hardware, monitor or unrelated connections, or
shared JACK changes. Stop on unknowns or routing changes.

Use exclusive creation under a verified private parent, reject symlinks and
collisions, preserve incomplete attempts and never overwrite. Retain private
authorization, routing evidence, versions, seeds, reset history, intended and
observed traces, clock checks, edges, offsets, exclusions, crops, gain and
measurements. Independently verify inputs, derivatives and manifest against
a separate SHA-256 list. Keep private artifacts out of version control.

`tests/forestpad_next/test_comparison_fixtures.py` exercises sample arithmetic
and synthetic control rules only. It cannot establish detector feasibility,
channel identity, routing, actual latency or model behaviour.
