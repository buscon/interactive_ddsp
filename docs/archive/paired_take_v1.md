# Paired Take Portable Data Contract (`paired_take_v1`)

> **Scope notice:** This document specifies a **portable paired-take interchange and offline alignment format** (`paired_take_v1`). Its aligned output is an intermediate, model-agnostic artifact (`[frames, channels]` + sample bounds + validity + provenance). **It is NOT a trainer-ready Sentire dataset** and does not alter any existing Sentire data loader, model, or training script.

---

## 1. Purpose and Design Principles

A paired take pairs one raw audio recording (WAV) with one raw control log (CSV) captured during the same performance/gesture take, described by a versioned YAML/JSON manifest (`take.yaml` or `take.json`).

Core invariants:

1. **Preserve raw inputs:** Raw audio and raw control logs are treated as immutable inputs and are never modified or overwritten.
2. **No silent guessing:** Units, timestamp origins/meanings, clock relationships, partial-frame handling, initial states, and gaps must be declared explicitly. Unsupported configurations are rejected with actionable errors.
3. **No hidden resampling:** The initial profile (`mono_48k_100hz_v1`) requires mono 48,000 Hz PCM WAV audio and 100 Hz control alignment (`block_size = 480` samples = `10 ms`). Audio with any other channel count or sample rate is rejected.
4. **No silent event dropping:** Trigger semantics and unrepresentable off-grid sub-frame state pulses are rejected rather than silently discarded.
5. **Safe filesystem behavior:** Relative source paths must remain inside the take root directory (path traversal and escaping symlinks are rejected). Output paths are never overwritten, and failed runs produce no output artifacts.

---

## 2. Manifest Schema (`paired_take_v1`)

```yaml
schema_version: paired_take_v1
take_id: collab_take_001
profile: mono_48k_100hz_v1

audio:
  path: raw/audio.wav

controls:
  path: raw/controls.csv
  format: sparse_event_csv          # "sparse_event_csv" | "wide_periodic_csv"
  timestamp_column: timestamp       # default: "timestamp"
  timestamp_unit: seconds           # "seconds" | "milliseconds"
  timestamp_origin: recording_start # explicit non-empty string
  timestamp_meaning: osc_receipt_time # explicit non-empty string
  same_time_policy: last_wins       # "last_wins" (default) | "reject"
  unrepresentable_event_policy: reject # "reject" (default)
  max_gap_s: null                   # null (indefinite ZOH) or positive float (seconds)

channels:
  - name: proximity
    osc_address: /sensor/proximity
    osc_arg_index: 0
    unit: normalized
    semantics: state                # MUST be "state"; "trigger" is rejected
    initial_value: 0.0              # finite float or null
  - name: pressure
    osc_address: /sensor/pressure
    osc_arg_index: 1
    unit: newtons
    semantics: state
    initial_value: null

clock:
  mode: shared_clock                # "shared_clock" | "independent_clocks"
  offset_s: 0.0                     # required for shared_clock: t_audio = t_ctrl_s + offset_s

alignment:
  partial_frame_policy: reject      # "reject" | "drop_trailing_partial"
  window_s: null                    # optional [start_s, end_s]; defaults to [0.0, audio_duration_s]
  require_full_coverage: false      # if true, every [frame, channel] must be valid
  reject_gaps: false                # if true, any frame exceeding max_gap_s fails validation
```

### 2.1 Top-Level Fields

| Field | Requirement |
|---|---|
| `schema_version` | Must be `"paired_take_v1"`. |
| `take_id` | Non-empty string matching `^[A-Za-z0-9._-]+$` (no path separators or `..`). |
| `profile` | Must be `"mono_48k_100hz_v1"` (mono, 48,000 Hz PCM WAV, 100 Hz frame grid, 480 samples/frame). |

### 2.2 Channels

`channels` must be a non-empty ordered list. The aligned output column order matches this list exactly.

Each channel requires:
- `name`: unique non-empty string.
- `osc_address`: string starting with `"/"`.
- `osc_arg_index`: integer `>= 0`. The pair `(osc_address, osc_arg_index)` must be unique across channels.
- `unit`: explicit non-empty string (e.g., `"normalized"`, `"hz"`, `"seconds"`, `"db"`, `"dimensionless"`).
- `semantics`: must be `"state"`. `"trigger"` (and any other value) is **rejected** because instantaneous impulses cannot be represented faithfully on a ZOH state grid.
- `initial_value`: finite float (state known before first event) or `null` (unknown until first event).
- `column` *(optional, `wide_periodic_csv` only)*: CSV column name; defaults to `name`.

### 2.3 Control CSV Formats

#### `sparse_event_csv`
Required columns:
- `<timestamp_column>` (default `timestamp`): finite float in `timestamp_unit`.
- `osc_address`: string matching a declared channel's `osc_address`.
- `osc_arg_index`: non-negative integer matching a declared channel's `osc_arg_index`.
- `value`: finite float.

Rules:
- Events referencing an undeclared `(osc_address, osc_arg_index)` are **rejected** (never silently dropped).
- Events are grouped per channel. Within each channel, timestamps must be **non-decreasing** (`t[i] >= t[i-1]`). Decreasing timestamps within a channel are rejected. Different channels may be interleaved in any row order.

#### `wide_periodic_csv`
Required columns:
- `<timestamp_column>` (default `timestamp`): finite float in `timestamp_unit`, non-decreasing across rows.
- One column per declared channel (matching `channel.column` or `channel.name`), each containing a finite float.

---

## 3. Clock Relationship (`clock`)

The audio/control clock relationship must be declared explicitly:

### 3.1 `shared_clock`
Audio and controls share one hardware/software clock without drift:
$$t_{\text{audio}} = t_{\text{ctrl,s}} + \text{offset\_s}$$
Requires finite `clock.offset_s`.

### 3.2 `independent_clocks`
Audio and controls come from independent clocks related by an affine map:
$$t_{\text{audio}} = a \cdot t_{\text{ctrl,s}} + b, \quad a > 0$$

Required fields:
- `fit_anchors`: list of **at least 2** `{control_time, audio_time_s}` objects (in `controls.timestamp_unit` and audio seconds respectively), with at least 2 distinct timestamps and strictly positive fitted slope `a > 0`.
- `verification_marker`: a **separate** held-out `{control_time, audio_time_s}` object (must not coincide with any fit anchor).
- `max_verification_residual_s`: finite positive float tolerance.

Validation rules:
1. Fit `(a, b)` by ordinary least squares on `fit_anchors` (exact line for 2 anchors).
2. Compute residual $r = |a \cdot t_{\text{ctrl,verif,s}} + b - t_{\text{audio,verif}}|$. Reject if $r > \text{max\_verification\_residual\_s}$.
3. **No unsupported extrapolation:** Let $[t_{\min}, t_{\max}]$ be the audio-time span of `fit_anchors`. The alignment window `[window_start_s, window_end_s]` must lie within $[t_{\min}, t_{\max}]$ (within `1e-9 s` numerical slack). Any request extending outside the anchor span is **rejected** rather than extrapolated.

---

## 4. Frame-Sampling Convention, ZOH State, Ordering, and Gaps

### 4.1 Frame Grid (`mono_48k_100hz_v1`)
- Audio sample rate: $f_s = 48{,}000\text{ Hz}$, mono, PCM WAV.
- Frame hop / block size: $B = 480$ samples ($10\text{ ms}$, $100\text{ Hz}$).
- Alignment window sample bounds: `[start_sample, end_sample]` where `start_sample = round(window_start_s * 48000)` and `raw_end_sample = round(window_end_s * 48000)` (default `[0, n_audio_samples]`).
- **Final partial frame policy (`alignment.partial_frame_policy`):**
  - `"reject"`: fails if `(raw_end_sample - start_sample) % 480 != 0`.
  - `"drop_trailing_partial"`: sets `n_frames = (raw_end_sample - start_sample) // 480`, `end_sample = start_sample + n_frames * 480`, and records `dropped_trailing_samples = raw_end_sample - end_sample`.
- **Frame-start sampling convention:** Frame $k \in \{0, \dots, N_{\text{frames}} - 1\}$ covers audio samples `[start_sample + k*480, start_sample + (k+1)*480)` and is evaluated at **frame start time**:
  $$t_{\text{frame}}[k] = \frac{\text{start\_sample} + k \cdot 480}{48000.0}$$

### 4.2 Zero-Order Hold (ZOH) and Initial Values
For each channel $c$ and frame $k$:
- Select the latest event for channel $c$ with mapped audio time $t_e \le t_{\text{frame}}[k]$.
- If such an event exists, `controls[k, c]` takes that event's value (subject to gap check below) and `valid_mask[k, c] = True`.
- If no event has $t_e \le t_{\text{frame}}[k]$:
  - If `initial_value` is a finite float: `controls[k, c] = initial_value` and `valid_mask[k, c] = True`.
  - If `initial_value` is `null`: `controls[k, c] = NaN` and `valid_mask[k, c] = False`.

### 4.3 Deterministic Same-Time Ordering
If multiple events for the same channel share the exact same timestamp (after mapping to seconds within exact equality):
- Under `same_time_policy: "last_wins"` (default): events are ordered deterministically by their **CSV row index**; the last row at that timestamp defines the ZOH state, and the overwrite count is recorded in provenance.
- Under `same_time_policy: "reject"`: duplicate timestamps on the same channel are rejected.

### 4.4 Unrepresentable Off-Grid Events
If a channel receives two or more events at **strictly distinct timestamps** $t_a < t_b$ that both fall strictly inside the same inter-frame interval $(t_{\text{frame}}[k-1], t_{\text{frame}}[k]]$ (or both $\le t_{\text{frame}}[0]$ for $k = 0$) with different values ($v_a \ne v_b$), then $v_a$ is never observed at any frame sample point. Under `unrepresentable_event_policy: "reject"` (the only supported policy in v1), validation **rejects** the take rather than silently dropping the intermediate state.

### 4.5 Gap Behavior (`max_gap_s`)
- If `max_gap_s` is `null`: ZOH state remains valid indefinitely after the last event.
- If `max_gap_s` is a finite positive float: for any frame $k$ where $t_{\text{frame}}[k] - t_{\text{last\_event}} > \text{max\_gap\_s}$, `valid_mask[k, c]` is set to `False` and `controls[k, c]` is set to `NaN` (and counted in `gap_stale_frames`). If `alignment.reject_gaps: true` or `alignment.require_full_coverage: true`, validation fails.

---

## 5. Aligned Output Bundle

Running `prepare_paired_take.py --manifest <take.yaml> --out <out_dir>` writes two files into `<out_dir>` (never overwriting existing files):

1. `aligned_controls.npz`:
   - `controls`: `float32[N_frames, N_channels]` (`NaN` where `valid_mask` is `False`).
   - `valid_mask`: `bool[N_frames, N_channels]`.
   - `frame_times_s`: `float64[N_frames]`.
   - `channel_names`: `str[N_channels]`.
   - `audio_sample_bounds`: `int64[2]` (`[start_sample, end_sample]`).
2. `alignment_manifest.json`:
   - `schema_version`: `"paired_take_aligned_v1"`
   - `dataset_role`: `"portable_paired_take_aligned_v1_not_sentire_trainer_ready"`
   - `take_id`, `profile`, `sample_rate_hz`, `frame_rate_hz`, `block_size_samples`, `frame_sampling_convention`: `"frame_start_zoh"`
   - `n_frames`, `n_channels`, `channels` (full declared channel metadata)
   - `audio_sample_bounds`, `raw_audio_samples`, `dropped_trailing_samples`, `partial_frame_policy`
   - `clock` (mode, affine fit parameters, verification residual, anchor bounds)
   - `validity` (per-channel valid counts/fractions, initial-filled counts, gap-stale counts, same-time overwrite counts)
   - `source_provenance` (relative paths and SHA-256 hashes of manifest, raw audio, and raw controls)
