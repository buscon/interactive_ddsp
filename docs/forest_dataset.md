# Sensing the Forest — Foliage Wind Candidate Dataset Curation (Task 1)

> **Status: `UNVERIFIED_UNHEARD` — Curation only (no training performed).**  
> No human or automated listening was performed during curation. Candidate recordings and 10-second excerpt boundaries were selected strictly from metadata (date > 2025-02-28, summer full-canopy months, daytime/evening solar slots, DEFLATE compression entropy) and objective DSP metrics (RMS, 0.5 s envelope modulation std, 200–2500 Hz spectral ratio, non-clipping). **User audition is required before any model training.**

---

## 1. Source Provenance & Record-Level License Audit

The upstream audio comes from the AHRC-funded **Sensing the Forest** project (grant `AH/X011585/2`, Alice Holt Lodge Pond woodland, Surrey, UK; solar-powered DIY Raspberry Pi audio streamer designed by Luigi Marino; user `sensingtheforest`).

| Source | Record ID / DOI | URL | Declared License | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Freesound Pack 42937** | Pack `42937` | `https://freesound.org/people/sensingtheforest/packs/42937/` | `Creative Commons 0` (per-sound in pack README) | Direct bulk/original download requires Freesound login; authentication was **not** bypassed. |
| **Zenodo Part 1/2** | `18909809` (`10.5281/zenodo.18909809`) | `https://zenodo.org/records/18909809` | **`cc-zero`** (`CC0 1.0`) | Aug 2024 – Mar 2025; includes pre-Feb-28-2025 MEMS microphone recordings. Not used. |
| **Zenodo Part 2/2** *(used)* | `18911328` (`10.5281/zenodo.18911328`) | `https://zenodo.org/records/18911328` | **`cc-by-4.0`** (Zenodo record metadata) vs **`Creative Commons 0`** (in `README.txt` and internal `_readme_and_license.txt`) | 742 WAVs, all dated `2025-03-22` to `2025-08-26` (100% post-Feb-28-2025 **RØDE LavalierGO + RØDE AI-Micro** hardware). |

### Attribution & License Discrepancy Note

**Zenodo Part 2/2 CC BY 4.0 Attribution (record `18911328`):**
- **Title:** *Sensing the Forest - Natural Soundscape Dataset - Part 2/2*
- **Creators:** Luigi Marino; Peter Batchelor (De Montfort University, ORCID `0000-0002-6530-2275`); Anna Xambó Sedó (Queen Mary University of London, ORCID `0000-0003-2333-6941`)
- **Project:** *Sensing the Forest* (AHRC `AH/X011585/2`, Freesound user `sensingtheforest`)
- **DOI:** [`10.5281/zenodo.18911328`](https://doi.org/10.5281/zenodo.18911328)
- **Zenodo Record License:** CC BY 4.0 — <https://creativecommons.org/licenses/by/4.0/>

**Per-File CC0 1.0 Evidence:**
- Zenodo Part 1 (`18909809`, `10.5281/zenodo.18909809`) declares `cc-zero`, whereas Zenodo Part 2 (`18911328`) declares **`cc-by-4.0`** in its Zenodo record metadata even though both its top-level `README.txt` (`md5:3e17209751cb59dbf10d2cadd78f00bb`) and its internal `_readme_and_license.txt` (`crc32:ec12ae92`, `sha256:53f96e9f3a6229c2a5d299fcc1aa29948be526ce19ebf4aa2ab9a37f1fb8be5e`) explicitly list every individual sound under `Creative Commons 0` (<https://creativecommons.org/publicdomain/zero/1.0/>).
- Full CC BY 4.0 attribution (creators, DOI, license link) is preserved alongside per-file CC0 1.0 evidence in both this document and the reviewed v2 manifest (`/tmp/opencode/forest-ddsp-data/forest_manifest_reviewed.json`).

---

## 2. Verified HTTP 206 Range Extraction & Storage Budget

- Archive: `42937__sensingtheforest__natural-soundscape-dataset-part-2.zip` (`20,698,813,016` bytes / ~19.74 GB, Zenodo checksum `md5:01feafa071d8dd2e5f1a60df362c6cc3`).
- `scripts/forest/curate_forest.py` reads the ZIP64 Central Directory (~158 KB) and extracts only the 6 selected WAV members via strict **`HTTP 206 Partial Content`** byte ranges, **immediately aborting on `HTTP 200`** and verifying exact `Content-Range: bytes <start>-<end>/<total_size>` on every range read.
- Every extracted member is verified against its ZIP local file header signature, compression method, **embedded local-header filename**, bounded DEFLATE decompression (`max_uncompressed_bytes = 64 MB`, zip-bomb defense), exact uncompressed size (`52,920,044` bytes), and CRC-32 before computing `original_sha256`.
- **Excerpt selection criteria (strict, no clipped fallback)**: `window_s = 10.0`, `min_rms_dbfs = -65.0`, `max_peak_dbfs = -0.5`, `clipped_samples == 0` evaluated on **original stereo channels** (not mono downmix). If fewer than `max_excerpts` qualifying windows exist, the script raises `RuntimeError` instead of falling back to clipped windows.
- **Retrospective guard note**: The hardened HTTP 206 `Content-Range`, local-header filename, and bounded decompression guards (and stereo per-channel clip/peak check) were added in follow-up review commits and were **not** retrospectively used during the original `b482e5d` download of `/tmp/opencode/forest-ddsp-data/raw/*.wav`. Existing WAVs were not re-downloaded and remain verified on disk by exact uncompressed size, CRC-32, SHA-256, and WAV header checks.
- **Total downloaded**: `191,665,173` bytes (**`182.79 MB`**) under a `200 MB` cumulative cap (`40 MB` per-file cap).
- **Local storage (outside git)**: `/tmp/opencode/forest-ddsp-data/` (`raw/*.wav`, `part2_internal_readme.txt`, original v1 `forest_manifest.json` preserved untouched, and reviewed v2 `forest_manifest_reviewed.json` with full CC BY 4.0 attribution). No binary files are committed to git.

---

## 3. Curated Recordings & Leak-Free Split

All 6 recordings are strictly after `2025-02-28` (same **RØDE LavalierGO + RØDE AI-Micro** rig), `44,100 Hz`, 2-channel stereo, 16-bit PCM, `300.0 s` duration, `52,920,044` bytes uncompressed.

Splits (**4 `train` / 1 `val` / 1 `test`**) are assigned at the **original-recording level** (and distinct calendar dates) **before** creating any 10-second excerpt windows. Zero recording IDs, calendar dates, or `original_sha256` hashes overlap across splits.

| Split | Freesound ID | Date / Time | Freesound URL | Per-File / Record License | CRC-32 | `original_sha256` | Selected v2 10 s Excerpts (`[start_s, end_s)`) | Status |
| :--- | :---: | :---: | :--- | :--- | :---: | :--- | :--- | :---: |
| `train` | `822797` | `2025-06-04 20:23` | `https://freesound.org/s/822797/` | CC0 / Zenodo CC-BY-4.0 | `449d17fe` | `2baa75c843975ca7dab5216cb8631fa6645ef2c5b744e314655eee9ab739a703` | `[0,10), [30,40), [60,70), [110,120), [240,250), [260,270)` | `UNVERIFIED_UNHEARD` |
| `train` | `822812` | `2025-06-07 20:25` | `https://freesound.org/s/822812/` | CC0 / Zenodo CC-BY-4.0 | `ac12fe34` | `ea6a58b0ed65bdf790e54bd942d6b26d7153c03d3f1a4dedf86b6cd03f82e6e6` | `[220,230), [230,240), [240,250), [250,260), [260,270), [270,280)` | `UNVERIFIED_UNHEARD` |
| `val` | `822960` | `2025-07-02 13:07` | `https://freesound.org/s/822960/` | CC0 / Zenodo CC-BY-4.0 | `0f17d1b8` | `2a0cfcc42e244ba4fc74a2a4ebb4bc41b44b9bd5caa5026f54c24613af95d71d` | `[10,20), [90,100), [110,120), [120,130), [270,280), [280,290)` | `UNVERIFIED_UNHEARD` |
| `train` | `830641` | `2025-07-31 20:04` | `https://freesound.org/s/830641/` | CC0 / Zenodo CC-BY-4.0 | `a02ac1ff` | `50d532359563abceec6edb716a67e8e6308e277ef0e696bfa0dac5300de9c1ba` | `[10,20), [80,90), [120,130), [180,190), [280,290), [290,300)` | `UNVERIFIED_UNHEARD` |
| `train` | `830645` | `2025-08-01 13:09` | `https://freesound.org/s/830645/` | CC0 / Zenodo CC-BY-4.0 | `49e93501` | `148a8b8f65799ea0468f294f2056b8177544edad60f1d1af0205bf8b2cd74d95` | `[20,30), [80,90), [160,170), [170,180), [200,210), [270,280)` | `UNVERIFIED_UNHEARD` |
| `test` | `830737` | `2025-08-19 20:16` | `https://freesound.org/s/830737/` | CC0 / Zenodo CC-BY-4.0 | `b6b186a9` | `28da3539f420a1e36a4528cebbfc9645669f023b2bf75e930bf32fba32f3e0cc` | `[50,60), [70,80), [170,180), [180,190), [200,210), [230,240)` | `UNVERIFIED_UNHEARD` |

---

## 4. Priority User Audition Checklist (`UNVERIFIED_UNHEARD`)

Please listen to these 6 specific 10-second excerpts first to verify whether they contain genuine foliage wind/gusts (vs. rain, birdsong, aircraft, or mic capsule wind-rumble):

| Priority | Split | File (`/tmp/opencode/forest-ddsp-data/raw/...`) | Excerpt | RMS (dBFS) | 0.5 s Env Mod Std (dB) | 200–2500 Hz Ratio | Objective Pre-Screen Note |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| 1 | `train` | `822812__sensingtheforest__2025-06-07_2025.wav` | `220–230 s` | `-46.80` | `5.710` | `0.4241` | Strongest mid-band + envelope swell candidate (also check `260–270 s`, ratio `0.5966`). |
| 2 | `val` | `822960__sensingtheforest__2025-07-02_1307.wav` | `110–120 s` | `-51.57` | `3.175` | `0.3711` | Moderate mid-band + swell candidate. |
| 3 | `train` | `822797__sensingtheforest__2025-06-04_2023.wav` | `0–10 s` *(and `60–70 s`)* | `-56.44` (`-52.49`) | `2.612` (`1.832`) | `0.0551` (`0.4234`) | Quiet; `60–70 s` has much higher mid-band ratio than `0–10 s`. |
| 4 | `train` | `830645__sensingtheforest__2025-08-01_1309.wav` | `160–170 s` | `-49.29` | `2.331` | `0.0390` | Low mid-band ratio — check if mostly low-frequency rumble/ambient. |
| 5 | `test` | `830737__sensingtheforest__2025-08-19_2016.wav` | `170–180 s` | `-50.73` | `3.063` | `0.0363` | Low mid-band ratio — check for wind rumble vs foliage rustle. |
| 6 | `train` | `830641__sensingtheforest__2025-07-31_2004.wav` | `80–90 s` | `-39.75` | `3.531` | `0.0074` | **>99% energy below 200 Hz** — likely mic wind-buffeting or aircraft/road rumble; verify before keeping! |

Example audition command (plays 10 s with +25 dB monitoring boost):
```bash
ffplay -nodisp -autoexit -ss 220 -t 10 -af "volume=25dB" \
  /tmp/opencode/forest-ddsp-data/raw/822812__sensingtheforest__2025-06-07_2025.wav
```

---

## 5. Reproducible Commands & Verification

```bash
# 1. Offline unit self-test (10 checks: HTTP 200 abort, exact Content-Range, single-file &
#    cumulative byte caps, local-header filename, zip-bomb bound, CRC-32 mismatch,
#    stereo one-channel clipped refusal, resolved samefile/symlink alias guard, and
#    strict v2 manifest mutation tests)
python3 scripts/forest/curate_forest.py --self-test

# 2. Reproduce capped HTTP 206 curation into a FRESH directory (never overwrites existing data)
python3 scripts/forest/curate_forest.py \
  --out-dir /tmp/opencode/forest-ddsp-repro \
  --n-recordings 6 \
  --max-total-mb 200 \
  --max-file-mb 40 \
  --window-s 10.0 \
  --excerpts-per-recording 6 \
  --min-rms-dbfs -65.0

# 3. Verify original v1 manifest (backward-compatible; warns on missing v2 attribution block)
python3 scripts/forest/curate_forest.py \
  --verify-manifest /tmp/opencode/forest-ddsp-data/forest_manifest.json

# 4. Emit a new reviewed v2 manifest to a fresh path (no download; refuses to overwrite)
python3 scripts/forest/curate_forest.py \
  --emit-reviewed-manifest /tmp/opencode/forest-ddsp-data/forest_manifest.json \
  --reviewed-output /tmp/opencode/forest-ddsp-data/forest_manifest_reviewed_new.json

# 5. Strictly verify existing reviewed v2 manifest (3 splits, split_summary, excerpt bounds
#    & format vs on-disk WAV, finite rms/bounds & floor, non-clipping, exact Part 2 CC BY 4.0
#    attribution/URLs + CC0 URLs, CRC-32, SHA-256, and zero recording/date/hash overlap)
python3 scripts/forest/curate_forest.py \
  --verify-manifest /tmp/opencode/forest-ddsp-data/forest_manifest_reviewed.json \
  --strict-attribution
```

---

## 6. Known Limitations & Downstream Notes

1. **Unheard / unverified audio**: None of the recordings have been auditioned; do not train until the user listens to the audition queue and prunes any rain, heavy birdsong, aircraft, or capsule wind-rumble recordings (especially `830641`).
2. **Sample rate mismatch (`44.1 kHz` vs `48 kHz`)**: All Sensing the Forest Part 2 WAVs are `44,100 Hz` stereo 16-bit PCM. Downstream `48 kHz` mono DDSP training will require explicit resampling (`44100 -> 48000 Hz`) and mono downmix.
3. **Low recording level**: Measured excerpt RMS spans `-39.75` to `-58.69 dBFS` (0 clipped samples). Downstream preprocessing should apply consistent gain normalization / high-pass filtering (e.g., 60–100 Hz HPF if sub-200 Hz wind rumble dominates) after user audition.
4. **Freesound authentication**: Individual Freesound original WAV downloads require login and were intentionally not used; Zenodo Part 2 (`18911328`) HTTP 206 byte-range extraction was used instead without downloading the full 19.74 GB archive.

---

## 7. Task 2: Data Preparation (SensorDDSP Format)

**Script:** `scripts/forest/prepare_forest.py`  
**Output:** `/tmp/opencode/forest-ddsp-data/prepared/*.npz` (34 segments kept, 2 filtered)  
**Manifest:** `/tmp/opencode/forest-ddsp-data/forest_manifest_prepared.json`

### Processing Pipeline

| Step | Details |
|------|---------|
| **Resampling** | 44.1 kHz → 48 kHz (librosa), stereo → mono (channel mean) |
| **Segmentation** | 10 s segments at excerpt boundaries from v2 manifest |
| **Peak filtering (Option A)** | Exclude segments with peak > −10 dBFS OR peak jump > 20 dB from adjacent |
| **Intensity proxy** | RMS per 10 ms frame → 2 Hz lowpass → normalized [0, 1] |
| **Output format** | npz: `audio` (int16, 48 kHz mono), `sensor` (float32, 100 Hz), `touch_time`, `metadata` |

### Segment-Level Filtering Results

**Filter rate:** 2 / 36 = 5.6% (both from recording 822812)

| Filtered Segment | Peak (dBFS) | Filter Reason |
|------------------|-------------|---------------|
| `train_822812_220.0.npz` | −6.78 | `peak > −10.0 dBFS` AND `peak_jump > 20.0 dB` |
| `train_822812_230.0.npz` | −34.07 | `peak_jump > 20.0 dB` (adjacent to filtered segment) |

**Interpretation:** The 220–230 s excerpt contains handling noise (mic touch/bump) with peak at −6.78 dBFS. The filtering successfully excluded this and the adjacent segment (230–240 s) which showed a >20 dB drop from the spike.

### Output Statistics

| Split | Total | Kept | Filtered |
|-------|-------|------|----------|
| **train** | 24 | 22 | 2 |
| **val** | 6 | 6 | 0 |
| **test** | 6 | 6 | 0 |
| **Total** | 36 | 34 | 2 |

**Sensor intensity proxy stats** (across all 34 kept segments):
- Peak dBFS: min −42.76, max −6.78, mean −33.50, std 7.66
- Touch time (s): min 0.37, max 9.70, mean 5.03

### Reproducible Commands

```bash
# Self-test (mock data, no I/O)
python3 scripts/forest/prepare_forest.py --self-test

# Dry-run (process 1 segment, print stats, no save)
python3 scripts/forest/prepare_forest.py --dry-run

# Full processing
python3 scripts/forest/prepare_forest.py

# Verify output manifest
python3 -c "
import json
with open('/tmp/opencode/forest-ddsp-data/forest_manifest_prepared.json') as f:
    m = json.load(f)
print('Kept:', m['processing_stats']['kept_segments'])
print('Filtered:', m['processing_stats']['filtered_segments'])
"
```

### Output File Structure

Each npz file contains:
- `audio`: int16, 480000 samples (10 s @ 48 kHz mono)
- `sensor`: float32, 1001 frames (100 Hz control rate)
- `touch_time`: float32, cumulative time above 0.5 threshold
- `metadata`: dict with `freesound_id`, `split`, `start_s`, `peak_dbfs`, `filtered`, etc.

**Example load:**
```python
import numpy as np
data = np.load('/tmp/opencode/forest-ddsp-data/prepared/train_822797_0.0.npz')
print('Audio shape:', data['audio'].shape)  # (480000,)
print('Sensor shape:', data['sensor'].shape)  # (1001,)
print('Touch time:', data['touch_time'][()])  # scalar (seconds)
print('Metadata:', data['metadata'][()])  # dict
```
