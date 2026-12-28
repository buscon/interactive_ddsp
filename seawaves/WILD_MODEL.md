# V2-derived wild waves

**Export threat model:** The user must ensure that no other process able to
modify the candidates parent or any ancestor interferes for the entire export,
including processes under the same UID. The explicit `--trusted-writer` flag
asserts this precondition; it is not established by the code. Without it,
do not export.

This is a separate derivative of the historical V2 model; the V2 implementation
and artifact remain unchanged. See `ATTRIBUTION.md`, `POLYDDSP_LICENSE.txt`, and
`V2_PROVENANCE.md`. The numerical choices below are engineering proxies, not
evidence of perceived quality, safe listening levels, or hardware behavior.

## Interface and timing

`seawaves.export.nnar_wild.SeaWavesWild(bank, template, gain_db)` scripts as an
nn.ar-compatible `forward(x)` with shape `(1, 3, T)` to `(1, 1, T)`, 48 kHz,
and 192 samples of transport FIFO latency. Inputs are seed, mapped proximity,
and gate. Sentire must generate the real gate as **mapped proximity > 0.98**;
the model accepts gate > 0.5 as an independent control. Isolated or mismatched
gate tests are counterfactual, not a physical sensor claim. The last proximity
sample and maximum gate in each 192-sample frame are used; a sub-hop gate
interruption can be hidden.

`forward_stems(x)` advances the same instance and returns `(1, 2, T)` for
background and wave after gain/master envelope but before final clamp. Call it
**instead of**, not in addition to, `forward` on a given block. Separate
identically initialized instances allow comparisons. The public sum is clamped
to ±1, not dynamically normalized. Reset fades the pending two-channel FIFO
over one hop and clears the synthesis state; it changes the seed sequence as
in V2. Dry runs restore mapper, master, noise tails, and quiet state.

## Controls

The V2 200 ms sensor smoother, gain/distance attenuation, background source
motion, noise streams, and gain of +1.7575876641916413 dB are retained.
The Wild mapper adds −3 dB to both of its outputs (background and wave band
levels, after the power floor), so both are 3 dB below the powers described
here. The gain constant and V2 are unchanged.
After distance attenuation, power-preserving background spectral tilts in dB
are `[0,0,-3,-6]` through proximity 0.1, `[-1.5,0,4,5]` at 0.5, and
`[0,0,0,0]` at 1, linearly interpolated.

For each source wave, the crest is the earliest maximum of mean broadband power
over the centered frame interval `[i-10,i+10)`, truncated to valid samples,
with the denominator equal to the actual count. The bank's padding is excluded.
Band power proportions from crest to last valid frame are linearly resampled to
250 frames; a one-frame remainder is repeated.

Accepted onsets have full intended amplitude and crest spectrum immediately,
with no intentional attack ramp. `E(a)=cos²(pi*a/500)` for frame age 0–249;
the event is zero at age 250. The nominal peak-to-zero duration is 1 s;
amplitude reaches −20 dB at approximately 795 ms and −40 dB at approximately
936 ms. Actual output can have a filter tail and depends on the master release.
At onset the master opens to unity from the beginning of the pooled frame, even
from established silence. Proximity-only opening and the 200 ms master release
retain V2 behavior. A short tap can therefore be master-muted before the nominal
event completes. The master opening and onset are potential transient/click
risks, and zero attack is not zero end-to-end latency.

Hold age `j` counts consecutive high pooled frames and saturates at 7500
(30 s); `h=j/7500` is captured per event. From an unsuppressed rising edge,
the integer phase adds `30000+12*j` per subsequent high frame, subtracting
`18750000` when starting an event; low resets phase/age. A rising edge within
125 frames of the last accepted onset is discarded. Silence retirement removes
voices/tails, but does not bypass this refractory interval. Two slots suffice.
The continuous-hold oracle starts at frames 0, 562, …, 2500, 5000 and 7500;
31 starts occur through 7500 and 47 through 10000.

Limitation: the gate has no hysteresis, so one low pooled frame (4 ms) resets
the hold age and the 30 s build-up starts again. With a dropout every 2 s the
hold would hardly get wilder. This needs a live check with the real sensor.

`design.json` still holds V2 values that Wild does not use, such as
`wave_peak_over_near_bg_db` and the wave fades.

`C=.6*cos(2*pi*31*a/250)+.4*cos(2*pi*47*a/250)`,
`R=1-.15*h*(1-C)*min(a/25,1)`, `A=E*R`; total band power, before the −3 dB
offset, is near-background median `Pnear * 10**((11+3*h)/10) * A²`. The
roughness therefore ramps in over the first 25 frames (100 ms) of each wave. Wave band proportions receive normalized
`[0,0,3*h,6*h]` dB tilt. `R(0,h)=1`: no peak normalization is used.
The rising event rate, tilt, modulation depth and target onset power plateau
after 30 s. These parameters are not a perceptual validation.

Mapper float64 state columns are seed, frame position, smoothed control, last
gate, last onset, event count, prior wave index, two triples of onset/index/h,
source whole position, source fractional position, and the four int64
scheduler values stored exactly as float64: hold age, phase, previous gate,
frames since onset. Scheduler calculations use int64. Source increments use
2³² ticks per frame, and the smoother is evaluated sequentially to avoid
chunk-dependent rounding. The wrapper processes at most 256 frames per
synthesis chunk; no realtime performance is promised.

## Export

`python -m seawaves.export.build_wild --trusted-writer --output-dir
/home/marcello/data/seawaves_ddsp/candidates/NEW_NAME` accepts only a fresh
direct child of that pinned, existing parent. It rejects protected paths and
aliases, inspects ownership, mode and effective access/default ACLs for every
ancestor, and fails closed if they cannot be assessed. Writable group entries
are accepted only for the process's effective group; opting in also asserts
that other group writers do not interfere. Root-owned directories are accepted.
Named writable ACL users are restricted to root or the effective UID; writable
named groups are restricted to the effective group. World-writable entries
are rejected. This is not a proof of group membership or process cooperation.

An advisory exclusive lock on the pinned parent serializes cooperating
exporters; it cannot stop uncooperative writers. The exporter creates new
directories and private files exclusively and without following symlinks,
rewalks and checks identities, and writes the manifest last. It never
automatically removes anything on failure: inspect the reported attempted path
and any relocated incomplete directory manually. A same-UID writer can swap
the new directory before its first identity check; an expected-failure
regression preserves this known limitation. Persistent swaps are detected, but
transient swaps and malicious same-UID activity are outside the approved
precondition.

Reference V2, original model, bank, stats and design hashes are pinned;
the exact verified bank, stats and design bytes are parsed, and input hashes
and source status are checked for drift. It scripts and reloads in memory
before writing. The
production export, its comparison results and limits are recorded in
`docs/seawaves/V2_WILD_EXPORT.md`. Nothing is deployed.

Synthetic tests cannot establish the true candidate's headroom. The −1 dBFS
pre-clamp target and zero clipping are measured on the actual bank by the export
comparison. That check covers one seed only (1234567): in a reviewer's in-memory
test of scenarios 05 and 09 (stream `both`) with the −3 dB output offset, Wild
exceeded −1 dBFS in 16 of 24 other seeds and clipped a few samples in 3 of them
(V2: 5 and 2). Immediate onset, filter ringing and reset continuation need
listening evaluation, particularly clicks and loudness.
