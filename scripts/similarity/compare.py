#!/usr/bin/env python3
"""Compare original sounds with their DDSP clones, as defined in docs/similarity/SPEC.md.

    python3 scripts/similarity/compare.py <pair_dir> [<pair_dir> ...] --out <dir>
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"  # one process per file; before numpy is imported

import argparse
import hashlib
import json
import sys
import warnings
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from itertools import combinations
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from scipy.fft import dct
from scipy.signal import find_peaks

FEATURE_VERSION = 2  # 2: fixed 25-sample loudness bins, no cap on note peaks
SR, NFFT, HOP = 48000, 4096, 2400
LOUD_HOP = 96  # loudness_zwtv returns one value per 2 ms
SILENT = 1e-6
FEATURES = ["spectrum", "timbre", "loudness", "sharpness", "roughness", "notes", "movement"]
LEVELS_ONLY = {"roughness", "notes", "movement"}
MASKED = {"timbre", "sharpness"}
UNITS = dict(spectrum="dB", timbre="MFCC", loudness="sone", sharpness="acum",
             roughness="asper", notes="dB", movement="dB")
CAVEATS = (
    "The scores have **no pass mark**. They describe sound, not whether people hear a difference. "
    "Everything is a **mono** (L+R)/2 comparison: panning and stereo image are not tested. "
    "Equal weights of features and scenarios are a convention, not a perceptual result. "
    "Overall scores of **different originals are not ranked**, because their testable cells differ. "
    "100 = like the original including its randomness; 0 = as far off as ignoring the control."
)


class DataError(Exception):
    pass


# --------------------------------------------------------------------------- features

def note_edges(ref):
    """(low, high) of the adjacent semitone bands around `ref` that lie inside 30 Hz..5 kHz."""
    k = np.arange(-120, 121)
    f = ref * 2.0 ** (k / 12)
    lo, hi = f * 2 ** (-1 / 24), f * 2 ** (1 / 24)
    keep = (lo >= 30) & (hi <= 5000)
    return lo[keep], hi[keep]


def note_analysis(x, ref):
    """Band powers in the semitone bank and all spectral peaks (Hz, power) of one hold:
    30 Hz..5 kHz, at least 1 Hz apart, within 60 dB of the strongest. No limit on their number."""
    nfft = max(1 << 19, 1 << int(np.ceil(np.log2(len(x)))))
    w = np.hanning(len(x))
    p = np.abs(np.fft.rfft(x * w, nfft)) ** 2 / (nfft * np.sum(w ** 2) / 2)
    df = SR / nfft
    lo, hi = note_edges(ref)
    cum = np.concatenate([[0], np.cumsum(p)])
    bands = cum[np.ceil(hi / df).astype(int)] - cum[np.ceil(lo / df).astype(int)]
    peaks = np.zeros((0, 2))
    if p.max() > 0:
        # 1 Hz minimum distance removes the Hann side lobes of a partial
        idx, _ = find_peaks(p, distance=max(1, int(1.0 / df)), height=p.max() * 1e-6)
        idx = idx[(idx * df >= 30) & (idx * df <= 5000)]
        y = np.log(np.maximum(p[np.array([idx - 1, idx, idx + 1])], 1e-300))
        curv = y[0] - 2 * y[1] + y[2]
        off = np.where(curv < 0, 0.5 * (y[0] - y[2]) / np.where(curv == 0, 1, curv), 0)
        peaks = np.stack([(idx + off) * df, p[idx]], 1)
    return bands, peaks


def frame_bins(v, n_frames):
    """Mean of a 2 ms curve (value k is at sample k * LOUD_HOP) in the 50 ms bin of each frame:
    the 25 values 25i-12 .. 25i+12 around frame centre i. Adjacent bins neither overlap nor leave
    a gap. The first bin starts at 0; values after the last bin belong to no frame."""
    n = HOP // LOUD_HOP
    return np.array([v[max(0, i * n - n // 2):i * n + n // 2 + 1].mean() for i in range(n_frames)])


def _spectra(frames):
    w = np.hanning(NFFT + 1)[:-1]
    return np.abs(np.fft.rfft(frames * w, axis=-1)) ** 2 / (np.sum(w ** 2) * NFFT / 2)


def extract(path, gain, holds, ref, cache_file):
    """All raw (unfloored) features of one render, in Pa units; cached as npz."""
    from mosqito.sq_metrics import loudness_zwtv, roughness_dw, sharpness_din_from_loudness

    warnings.filterwarnings("ignore")
    x = sf.read(path, dtype="float64")[0]
    pa = x * gain
    mel_fb = librosa.filters.mel(sr=SR, n_fft=NFFT, n_mels=64, fmin=30, fmax=16000)
    freqs = np.fft.rfftfreq(NFFT, 1 / SR)

    n_frames = max(1, len(x) // HOP)
    padded = np.pad(pa, NFFT // 2 + HOP)[HOP:]
    raw = np.pad(np.abs(x), NFFT // 2 + HOP)[HOP:]
    mel = np.zeros((n_frames, 64), np.float32)
    cent, peak = np.zeros(n_frames), np.zeros(n_frames)
    for a in range(0, n_frames, 512):
        idx = np.arange(a, min(a + 512, n_frames))[:, None] * HOP + np.arange(NFFT)
        p = _spectra(padded[idx])
        i = slice(a, a + len(idx))
        mel[i] = p @ mel_fb.T
        cent[i] = (p @ freqs) / np.maximum(p.sum(1), 1e-30)
        peak[i] = raw[idx].max(1)

    n2, spec, _, _ = loudness_zwtv(pa, SR)
    with np.errstate(all="ignore"):
        sharp2 = np.nan_to_num(sharpness_din_from_loudness(n2, spec), posinf=0.0, neginf=0.0)
    del spec

    def bin_mean(v, start, stop):
        a, b = int(round(start * SR / LOUD_HOP)), int(round(stop * SR / LOUD_HOP))
        a = max(0, min(a, len(v) - 1))
        return float(v[a:max(b, a + 1)].mean())

    loud, sharp = frame_bins(n2, n_frames), frame_bins(sharp2, n_frames)
    out = dict(mel=mel, loud=loud, sharp=sharp, cent=cent, peak=peak, loud2=n2.astype(np.float32))

    h = {k: [] for k in ("mel", "loud", "sharp", "cent", "peak", "pow", "rough", "notes", "peaks", "frames")}
    for start, end in holds:
        a, b = int(round(start * SR)), int(round(end * SR))
        seg = pa[a:b]
        # frames lying completely inside the analysed window
        first = int(np.ceil((a + NFFT / 2) / HOP))
        last = int((b - NFFT / 2) // HOP)
        if last < first:
            raise DataError(f"{path}: hold {start}-{end} s is shorter than one {NFFT}-sample frame")
        idx = np.arange(first, last + 1)[:, None] * HOP - NFFT // 2 + np.arange(NFFT)
        p = _spectra(pa[idx]).mean(0)
        h["frames"].append((first, last + 1))
        h["mel"].append(p @ mel_fb.T)
        h["cent"].append((p @ freqs) / max(p.sum(), 1e-30))
        h["loud"].append(bin_mean(n2, start, end))
        h["sharp"].append(bin_mean(sharp2, start, end))
        h["peak"].append(np.abs(x[a:b]).max())
        h["pow"].append(np.mean(x[a:b] ** 2))
        if np.abs(x[a:b]).max() < SILENT:
            h["rough"].append(0.0)
        else:
            with np.errstate(all="ignore"):
                h["rough"].append(float(np.mean(np.nan_to_num(roughness_dw(seg, SR, overlap=0.5)[0]))))
        bands, peaks = note_analysis(seg, ref)
        h["notes"].append(bands)
        h["peaks"].append(peaks)
    if holds:
        out.update({"h_" + k: np.array(v) for k, v in h.items() if k != "peaks"})
        # one row per peak (hold index, Hz, power): the number differs from hold to hold
        out["h_peaks"] = np.concatenate([np.column_stack([np.full(len(v), i), v]) for i, v in enumerate(h["peaks"])])

    tmp = Path(str(cache_file) + f".{os.getpid()}.tmp.npz")
    np.savez(tmp, **out)
    os.replace(tmp, cache_file)


# --------------------------------------------------------------------------- distances

def _within(x):
    """mean over i != j of |x_i - x_j|, per coordinate; 0 for one run."""
    n = len(x)
    if n < 2:
        return np.zeros(x.shape[1:])
    return sum(np.abs(x[i] - x[j]) for i, j in combinations(range(n), 2)) * 2 / (n * (n - 1))


def energy(a, x):
    """Energy distance of two sets of runs [runs, holds or frames, coordinates]."""
    cross = sum(np.abs(a[i] - x[j]) for i in range(len(a)) for j in range(len(x))) / (len(a) * len(x))
    return float((2 * cross - _within(a) - _within(x)).mean())


def null_distance(a):
    """E(null) of SPEC section 5: all (t, u) pairs of P against Q by sorting, minus the t = u term."""
    half = len(a) // 2
    p, q = (a[:half], a[half:]) if len(a) > 1 else (a, a)
    total = 0.0
    for c in range(a.shape[2]):
        for bj in q[:, :, c]:
            s = np.sort(bj)
            cum = np.concatenate([[0], np.cumsum(s)])
            m = len(s)
            for ai in p[:, :, c]:
                k = np.searchsorted(s, ai)
                pooled = np.sum(ai * (2 * k - m) + cum[m] - 2 * cum[k]) / (m * m)
                total += pooled - np.mean(np.abs(ai - bj))
    return float(total / (len(p) * len(q) * a.shape[2]))


def half_splits(n):
    for c in combinations(range(n), n // 2):
        if 0 in c:
            yield list(c), [i for i in range(n) if i not in c]


def split_rms(a):
    if len(a) < 2:
        return 0.0
    return float(np.sqrt(np.mean([energy(a[p], a[q]) ** 2 for p, q in half_splits(len(a))])))


def make_cell(a, x):
    """One feature x scenario cell; a and x are [runs, holds or frames, coordinates]."""
    cell = dict(raw=None, clipped=None, E_clone=None, E_null=None, split_rms=None,
                testable=False, reason="", mean_abs_diff=None)
    if a.shape[1] == 0:
        cell["reason"] = "no active frames"
        return cell
    null, rms, e = null_distance(a), split_rms(a), energy(a, x)
    cell.update(E_clone=e, E_null=null, split_rms=rms,
                mean_abs_diff=float(np.abs(x.mean(0) - a.mean(0)).mean()))
    if null <= 1e-9:  # <= 0 up to rounding
        cell["reason"] = "E(null) <= 0: the original does not vary in this scenario"
        return cell
    cell["raw"] = 100 * (1 - e / null)
    if rms > 0.1 * null:
        cell["reason"] = f"split RMS is {rms / null:.2f} of E(null), limit 0.1"
        return cell
    cell["testable"] = True
    cell["clipped"] = float(np.clip(cell["raw"], 0, 100))
    return cell


def aggregate(cells):
    """Feature scores (mean over testable scenarios) and their mean, clipped and unclipped."""
    feats = {}
    for f in FEATURES:
        used = [c for c in cells if c["feature"] == f and c["testable"]]
        if used:
            feats[f] = dict(score=float(np.mean([c["clipped"] for c in used])),
                            unclipped=float(np.mean([c["raw"] for c in used])), cells=len(used))
    mean = lambda k: float(np.mean([v[k] for v in feats.values()])) if feats else None
    return dict(features=feats, overall=mean("score"), overall_unclipped=mean("unclipped"),
                cells_used=sum(v["cells"] for v in feats.values()))


# --------------------------------------------------------------------------- loading

def load_pair(pair_dir):
    """Read and validate the manifest and every audio file it lists."""
    d = Path(pair_dir)
    mf = d / "manifest.json"
    if not mf.is_file():
        raise DataError(f"{mf} is missing")
    m = json.loads(mf.read_text())
    for key in ("pair", "deterministic", "tuning_hz", "clones", "scenarios", "sources"):
        if key not in m:
            raise DataError(f"{mf}: key '{key}' is missing")
    need = ["original_A"] + [f"clone_{n}" for n in m["clones"]]
    if not m["deterministic"]:
        need.append("original_B")
    for s in need:
        if not m["sources"].get(s):
            raise DataError(f"{mf}: source '{s}' with its seeds is not listed")
    if not m["deterministic"] and len(m["sources"]["original_A"]) < 2:
        raise DataError(f"{mf}: a non-deterministic original_A needs at least 2 seeds")
    if "levels" not in m["scenarios"] or not m["scenarios"]["levels"].get("holds"):
        raise DataError(f"{mf}: scenario 'levels' with holds is required (calibration)")

    files, lengths = {}, {}
    for source, seeds in m["sources"].items():
        scenarios = ["levels"] if source.startswith("reversed_") else list(m["scenarios"])
        for sc in scenarios:
            for seed in seeds:
                path = d / "audio" / source / f"{sc}_s{seed}.wav"
                if not path.is_file():
                    raise DataError(f"{path} is missing")
                info = sf.info(str(path))
                if info.samplerate != SR:
                    raise DataError(f"{path}: sample rate {info.samplerate}, expected {SR}")
                if info.channels != 1:
                    raise DataError(f"{path}: {info.channels} channels, expected mono")
                if not np.isfinite(sf.read(str(path), dtype="float32")[0]).all():
                    raise DataError(f"{path}: non-finite samples")
                if lengths.setdefault(sc, info.frames) != info.frames:
                    raise DataError(f"{path}: {info.frames} samples, other '{sc}' files have {lengths[sc]}")
                files[source, sc, seed] = path
    for h in m["scenarios"]["levels"]["holds"]:
        if not 0 <= h["start_s"] < h["end_s"] <= lengths["levels"] / SR + 1e-9:
            raise DataError(f"{mf}: hold {h} lies outside the levels audio")
    return dict(dir=d, manifest=m, files=files, lengths=lengths)


def calibration(pair):
    """gain = 20e-6 * 10^(70/20) / R, R = loudest levels hold of original_A (seed-mean power)."""
    m = pair["manifest"]
    holds = m["scenarios"]["levels"]["holds"]
    power = np.zeros(len(holds))
    seeds = m["sources"]["original_A"]
    for seed in seeds:
        x = sf.read(str(pair["files"]["original_A", "levels", seed]), dtype="float64")[0]
        power += [np.mean(x[int(round(h["start_s"] * SR)):int(round(h["end_s"] * SR))] ** 2) for h in holds]
    r = np.sqrt(power.max() / len(seeds))
    if not r > 0:
        raise DataError(f"{pair['dir']}: original_A is silent in all levels holds")
    return float(20e-6 * 10 ** (70 / 20) / r)


def _available_bytes():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable"):
            return int(line.split()[1]) * 1024
    return 8 << 30


def run_jobs(jobs, workers):
    """jobs: (seconds of audio, args of extract). Limits parallelism by memory:
    loudness_zwtv peaks near 55 MB per second of audio."""
    todo = sorted(jobs, key=lambda j: j[0])
    budget, used, running, done = 0.7 * _available_bytes(), 0.0, {}, 0
    with ProcessPoolExecutor(workers, max_tasks_per_child=1) as pool:
        while todo or running:
            while todo and len(running) < workers:
                need = 0.5e9 + 55e6 * todo[-1][0]
                if running and used + need > budget:
                    break
                running[pool.submit(extract, *todo.pop()[1])] = need
                used += need
            finished, _ = wait(running, return_when=FIRST_COMPLETED)
            for f in finished:
                used -= running.pop(f)
                f.result()
                done += 1
                print(f"  features {done}/{len(jobs)}", file=sys.stderr, flush=True)


def plan_features(pair, out):
    m = pair["manifest"]
    cache = out / m["pair"] / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    pair["gain"] = gain = calibration(pair)
    pair["cache"], jobs = {}, []
    for key, path in pair["files"].items():
        sc = key[1]
        holds = [(h["start_s"], h["end_s"]) for h in m["scenarios"][sc].get("holds", [])] if sc == "levels" else []
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        par = hashlib.sha256(json.dumps([gain, holds, m["tuning_hz"]]).encode()).hexdigest()[:12]
        cf = cache / f"{sha}_v{FEATURE_VERSION}_{par}.npz"
        pair["cache"][key] = cf
        if not cf.exists():
            jobs.append((pair["lengths"][sc] / SR, (str(path), gain, holds, m["tuning_hz"], cf)))
    # identical renders (same hash) share one job
    return list({j[1][4]: j for j in jobs}.values())


# --------------------------------------------------------------------------- scoring

def db(power, floor):
    return 10 * np.log10(np.maximum(power, max(floor, 1e-30)))


def mfcc(mel_power, silent):
    """MFCC 1-13 with a floor 60 dB below the loudest band of the same frame or hold."""
    lm = 10 * np.log10(np.maximum(mel_power, np.maximum(mel_power.max(1, keepdims=True) * 1e-6, 1e-30)))
    c = dct(lm, type=2, norm="ortho", axis=1)[:, 1:14]
    c[silent] = 0
    return c


class Pair:
    def __init__(self, pair):
        self.m, self.cache, self.gain = pair["manifest"], pair["cache"], pair["gain"]
        self.dir, self.files = pair["dir"], pair["files"]
        self.name = self.m["pair"]
        self.seeds = self.m["sources"]
        self.holds = self.m["scenarios"]["levels"]["holds"]
        self.scenarios = list(self.m["scenarios"])
        self._npz = {}
        a = [self.raw("original_A", "levels", s) for s in self.seeds["original_A"]]
        mean = lambda k: np.mean([f[k] for f in a], 0)
        self.floor_mel = mean("h_mel").max() * 1e-6
        self.floor_notes = mean("h_notes").max() * 1e-6
        self.active = {}
        for sc in self.scenarios:
            k = "h_loud" if sc == "levels" else "loud"
            self.active[sc] = np.median([self.raw("original_A", sc, s)[k] for s in self.seeds["original_A"]], 0) > 0.5

    def raw(self, source, sc, seed):
        key = source, sc, seed
        if key not in self._npz:
            with np.load(self.cache[key]) as z:
                self._npz[key] = {k: z[k] for k in z.files}
        return self._npz[key]

    def values(self, source, sc):
        """feature -> [runs, holds or frames, coordinates]"""
        runs = []
        for seed in self.seeds[source]:
            f = self.raw(source, sc, seed)
            pre = "h_" if sc == "levels" else ""
            silent = f[pre + "peak"] < SILENT
            v = dict(spectrum=db(f[pre + "mel"], self.floor_mel),
                     timbre=mfcc(f[pre + "mel"].astype(float), silent),
                     loudness=f[pre + "loud"][:, None],
                     sharpness=np.where(silent, 0, f[pre + "sharp"])[:, None])
            if sc == "levels":
                frames = db(f["mel"], self.floor_mel)
                v.update(roughness=f["h_rough"][:, None],
                         notes=db(f["h_notes"], self.floor_notes),
                         movement=np.stack([frames[a:b].std(0) for a, b in f["h_frames"]]))
            runs.append(v)
        return {k: np.stack([r[k] for r in runs]).astype(float) for k in runs[0]}

    def compare(self, source, scenarios=None):
        """All cells of one source against original_A."""
        cells = []
        for sc in scenarios or self.scenarios:
            a, x = self.a_values[sc], self.values(source, sc)
            for f in FEATURES:
                if f not in a:
                    continue
                mask = self.active[sc] if f in MASKED else slice(None)
                cells.append(dict(feature=f, scenario=sc, unit=UNITS[f],
                                  **make_cell(a[f][:, mask], x[f][:, mask])))
        return cells

    def control_map(self, source, cells):
        """SPEC section 5, control map: reported per levels hold, not scored."""
        a, x = self.a_values["levels"], self.values(source, "levels")
        testable = {c["feature"]: c["testable"] for c in cells if c["scenario"] == "levels"}
        out = {}
        for f in FEATURES:
            diff = x[f].mean(0) - a[f].mean(0)
            n = len(a[f])
            ref = np.zeros(len(self.holds))
            if n > 1:
                ref = np.mean([np.abs(a[f][p].mean(0) - a[f][q].mean(0)).mean(1)
                               for p, q in half_splits(n)], 0)
            blank = ~self.active["levels"] if f in MASKED else np.zeros(len(self.holds), bool)
            col = lambda v: [None if b else float(t) for t, b in zip(v, blank)]
            out[f] = dict(unit=UNITS[f], testable=testable.get(f, False),
                          value=[h["value"] for h in self.holds], label=[h["label"] for h in self.holds],
                          mean_abs_diff=col(np.abs(diff).mean(1)),
                          signed_diff=None if f == "timbre" else col(diff.mean(1)),
                          reference=col(ref))
        return out

    def loud_curve(self, source, sc):
        return np.mean([self.raw(source, sc, s)["loud2"] for s in self.seeds[source]], 0, dtype=float)


def delay(a, b, max_ms=500):
    """Lag (ms, positive: b is later than a) of the best correlation of two 2 ms curves."""
    step = LOUD_HOP / SR * 1000
    best = None
    for lag in range(-int(max_ms / step), int(max_ms / step) + 1):
        u, v = (a[:len(a) - lag], b[lag:]) if lag >= 0 else (a[-lag:], b[:lag])
        if len(u) < 2 or u.std() < 1e-9 or v.std() < 1e-9:
            continue
        r = float(np.corrcoef(u, v)[0, 1])
        if best is None or r > best["correlation"]:
            best = dict(delay_ms=lag * step, correlation=r)
    return best or dict(delay_ms=None, correlation=None)


def rises(curves, at):
    """Median over runs of max(0.5 s after) - mean(0.25 s before), at the given indices."""
    pre, post = int(.25 * SR / LOUD_HOP), int(.5 * SR / LOUD_HOP)
    out = []
    for i in at:
        i = int(i)
        out.append(np.median([c[i:i + post].max() - (c[max(0, i - pre):i].mean() if i else 0.0)
                              for c in curves if i < len(c)] or [0.0]))
    return np.array(out)


def events(pair, clone):
    """Found/missed scripted touches and gongs, and added events."""
    curves, listed = {}, {}
    for sc in pair.scenarios:
        curves[sc] = [[pair.raw(s, sc, seed)["loud2"].astype(float) for seed in pair.seeds[s]]
                      for s in ("original_A", clone)]
        ev = pair.m["scenarios"][sc].get("events", [])
        at = [e["sample"] // LOUD_HOP for e in ev]
        for e, ra, rx in zip(ev, rises(curves[sc][0], at), rises(curves[sc][1], at)):
            detectable = ra >= 0.5
            listed.setdefault(sc, []).append(dict(
                sample=e["sample"], kind=e["kind"], rise_original=float(ra), rise_clone=float(rx),
                status="not detectable" if not detectable else "found" if rx >= 0.5 * ra else "missed"))
    flat = [e for v in listed.values() for e in v]
    detectable = [e["rise_original"] for e in flat if e["status"] != "not detectable"]
    added = []
    if detectable:
        thr = 0.5 * min(detectable)
        step = 5  # 10 ms
        for sc, (a, x) in curves.items():
            s = pair.m["scenarios"][sc]
            scripted = [t["sample"] / SR for t in s.get("transitions", []) + s.get("events", [])]
            at = np.arange(0, len(x[0]), step)
            t = at * LOUD_HOP / SR
            far = np.ones(len(at), bool)
            for u in scripted:
                far &= np.abs(t - u) > 1.0
            at = at[far]
            rx = rises(x, at)
            hits = at[rx >= thr]
            if not len(hits):
                continue
            near = 0.5 * SR / LOUD_HOP
            groups = np.split(hits, np.flatnonzero(np.diff(hits) > near) + 1)
            for g in groups:
                around = np.arange(max(0, g[0] - near), min(len(a[0]), g[-1] + near), step)
                if rises(a, around).max() < thr:
                    r = rises(x, g)
                    added.append(dict(scenario=sc, time_s=float(g[r.argmax()] * LOUD_HOP / SR),
                                      rise_clone=float(r.max())))
    count = lambda st: sum(e["status"] == st for e in flat)
    return dict(found=count("found"), missed=count("missed"), not_detectable=count("not detectable"),
                added=len(added), added_events=added, scripted=listed)


def note_table(pair, clone):
    """Peaks of original_A (first seed) within 40 dB of the strongest and the clone's error in cents."""
    a = pair.raw("original_A", "levels", pair.seeds["original_A"][0])["h_peaks"]
    x = pair.raw(clone, "levels", pair.seeds[clone][0])["h_peaks"]
    table = []
    for i, h in enumerate(pair.holds):
        pa, px = a[a[:, 0] == i, 1:], x[x[:, 0] == i, 1:]
        if not len(pa):
            continue
        px = px[px[:, 1] >= px[:, 1].max() * 1e-6] if len(px) else px
        rows = []
        for f, p in pa[pa[:, 1] >= pa[:, 1].max() * 1e-4]:
            cents = 1200 * np.log2(px[:, 0] / f) if len(px) else np.array([])
            near = cents[np.abs(cents) <= 50]
            rows.append(dict(hz=float(f), level_db=float(10 * np.log10(p / pa[:, 1].max())),
                             cents=float(near[np.abs(near).argmin()]) if len(near) else "missing"))
        table.append(dict(hold=h["label"], peaks=sorted(rows, key=lambda r: r["hz"])))
    return table


def validity(checks):
    """'failed' if a check failed, 'incomplete' if one did not run; only otherwise 'passed'."""
    failed = [k for k, v in checks.items() if v["passed"] is False]
    not_run = [k for k, v in checks.items() if v["passed"] is None and not v.get("not_applicable")]
    return dict(status="failed" if failed else "incomplete" if not_run else "passed",
                failed=failed, not_run=not_run)


def score_pair(pair):
    m = pair.m
    pair.a_values = {sc: pair.values("original_A", sc) for sc in pair.scenarios}
    res = dict(pair=pair.name, deterministic=m["deterministic"], gain_pa_per_unit=pair.gain,
               feature_version=FEATURE_VERSION,
               manifest_sha256=hashlib.sha256((pair.dir / "manifest.json").read_bytes()).hexdigest(),
               active_fraction={sc: float(v.mean()) for sc, v in pair.active.items()},
               clones={}, checks={}, reversed={})
    pow_a = np.mean([pair.raw("original_A", "levels", s)["h_pow"] for s in pair.seeds["original_A"]], 0)
    for name, info in m["clones"].items():
        src = f"clone_{name}"
        cells = pair.compare(src)
        c = dict(label=info.get("label", name), model_sha256=info.get("sha256"), seeds=pair.seeds[src],
                 cells=cells, **aggregate(cells))
        c["excluded"] = [dict(feature=x["feature"], scenario=x["scenario"], reason=x["reason"])
                         for x in cells if not x["testable"]]
        seeds = pair.seeds[src]
        c["seed_spread"] = None
        if len(seeds) > 1 and c["overall"] is not None:
            vals = []
            for drop in seeds:
                pair.seeds[src] = [s for s in seeds if s != drop]
                vals.append(aggregate(pair.compare(src))["overall"])
            pair.seeds[src] = seeds
            c["seed_spread"] = dict(min=min(vals), max=max(vals))
        pow_x = np.mean([pair.raw(src, "levels", s)["h_pow"] for s in seeds], 0)
        c["level_difference_db"] = float(10 * np.log10(max(pow_x.mean(), 1e-30) / max(pow_a.mean(), 1e-30)))
        c["delay"] = {sc: delay(pair.loud_curve("original_A", sc), pair.loud_curve(src, sc))
                      for sc in ("sweep", "gesture") if sc in pair.scenarios}
        c["events"] = events(pair, src)
        c["notes"] = note_table(pair, src)
        c["control_map"] = pair.control_map(src, cells)
        res["clones"][name] = c

        rev = f"reversed_{name}"
        if rev in pair.seeds:
            rcells = pair.compare(rev, ["levels"])
            r = aggregate(rcells)
            fwd = aggregate([x for x in cells if x["scenario"] == "levels"])
            res["reversed"][name] = dict(cells=rcells, control_map=pair.control_map(rev, rcells), **r)
            res["checks"][f"reversed_{name}"] = dict(
                forward_levels=fwd["overall"], reversed_levels=r["overall"],
                passed=None if fwd["overall"] is None else bool(r["overall"] < fwd["overall"]))
        else:
            res["checks"][f"reversed_{name}"] = dict(passed=None, note="no reversed render")
    if "original_B" in pair.seeds:
        cells = pair.compare("original_B")
        b = aggregate(cells)
        res["original_B"] = dict(cells=cells, **b)
        res["checks"]["original_B"] = dict(
            overall=b["overall"], overall_unclipped=b["overall_unclipped"],
            passed=None if b["overall"] is None else bool(abs(100 - b["overall"]) <= 10))
    else:
        res["checks"]["original_B"] = dict(passed=None, not_applicable=True, note="deterministic original")
    res["checks"].update({k: dict(passed=None, note=v) for k, v in NOT_RUN_HERE.items()})
    res["validity"] = validity(res["checks"])
    return res


# --------------------------------------------------------------------------- output

# SPEC section 6 conditions that this program cannot run on the renders
NOT_RUN_HERE = {
    "copy_of_original": "SPEC 6.1: a copy of A scores 100 (synthetic test only, its result is not read)",
    "gain_6db": "SPEC 6.3: 6 dB gain (synthetic test only, its result is not read)",
    "notes_changes": "SPEC 6.4: semitone shift, removed and added partial (synthetic tests only, not read)",
    "independent_recomputation": "SPEC 6.5: independent implementation recomputes the scores",
}

def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.generic):
        o = o.item()
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


def hold_order(holds):
    """Indices of the holds in control order (grouped by a non-numeric label such as a zone)."""
    def key(i):
        label, value = str(holds[i]["label"]), holds[i]["value"]
        word = label.split()[0] if label.split() else ""
        try:
            float(word)
            word = ""
        except ValueError:
            pass
        return word, value if isinstance(value, (int, float)) else i
    return sorted(range(len(holds)), key=key)


def plot_logmel(plt, pair, name, sc, path):
    a = pair.raw("original_A", sc, pair.seeds["original_A"][0])["mel"]
    x = pair.raw(f"clone_{name}", sc, pair.seeds[f"clone_{name}"][0])["mel"]
    a, x = db(a, pair.floor_mel).T, db(x, pair.floor_mel).T
    dur = a.shape[1] * HOP / SR
    fig, ax = plt.subplots(2, 3, figsize=(18, 6), height_ratios=[1, 3], sharex=True, layout="constrained")
    control = pair.dir / "controls" / f"{sc}.npz"
    for axis in ax[0]:
        if control.is_file():
            with np.load(control) as z:
                for k in z.files:
                    if k != "t":
                        axis.plot(z["t"], z[k], label=k, lw=.8)
            axis.legend(fontsize=6, loc="upper right")
        else:
            axis.text(.5, .5, "no control file", transform=axis.transAxes, ha="center")
    centres = librosa.mel_frequencies(66, fmin=30, fmax=16000)[1:-1]
    ticks = list(range(0, 64, 9))
    vmin, vmax = db(np.array(0.0), pair.floor_mel), a.max()
    for axis, img, title, kw in zip(
            ax[1], (a, x, x - a), ("original (one seed)", f"clone {name} (one seed)", "clone - original"),
            (dict(vmin=vmin, vmax=vmax), dict(vmin=vmin, vmax=vmax), dict(vmin=-30, vmax=30, cmap="RdBu_r"))):
        im = axis.imshow(img, origin="lower", aspect="auto", extent=(0, dur, -.5, 63.5),
                         interpolation="nearest", **kw)
        axis.set_title(title)
        axis.set_xlabel("s")
        axis.set_yticks(ticks, [f"{centres[i]:.0f}" for i in ticks])
        fig.colorbar(im, ax=axis, label="dB")
    ax[1, 0].set_ylabel("Hz (mel)")
    fig.suptitle(f"{pair.name} / {name} / {sc}")
    fig.savefig(path, dpi=100)
    plt.close(fig)


def plot_curves(plt, pair, name, path):
    order = hold_order(pair.holds)
    ticks = np.arange(len(order))
    fig, ax = plt.subplots(3, 1, figsize=(12, 9), sharex=True, layout="constrained")
    for axis, key, label in zip(ax, ("h_loud", "h_sharp", "h_cent"),
                                ("loudness (sone)", "sharpness (acum)", "spectral centroid (Hz)")):
        for source, text in (("original_A", "original"), (f"clone_{name}", f"clone {name}")):
            v = np.stack([pair.raw(source, "levels", s)[key] for s in pair.seeds[source]])[:, order]
            line, = axis.plot(ticks, v.mean(0), ".-", label=f"{text} mean")
            if source == "original_A":
                axis.fill_between(ticks, v.min(0), v.max(0), alpha=.3, color=line.get_color(),
                                  label="original seed range")
        axis.set_ylabel(label)
    ax[0].legend()
    ax[-1].set_xticks(ticks, [str(pair.holds[i]["label"]) for i in order], rotation=90, fontsize=7)
    ax[-1].set_xlabel(f"control ({pair.m.get('control', {}).get('name', '')}), levels holds")
    fig.suptitle(f"{pair.name} / {name}: over the control")
    fig.savefig(path, dpi=100)
    plt.close(fig)


def plot_control_maps(plt, pair, res, out):
    order = hold_order(pair.holds)
    maps = {n: c["control_map"] for n, c in res["clones"].items()}
    nums = lambda v: np.array([np.nan if t is None else t for t in v], float)[order]
    scale = {}
    for f in FEATURES:  # one colour scale per feature, shared by all clones of this original
        v = np.concatenate([nums(m[f][k]) for m in maps.values() for k in ("mean_abs_diff", "reference")])
        v = v[np.isfinite(v)]
        scale[f] = float(v.max()) if len(v) and v.max() > 0 else 1.0
    cmap = plt.get_cmap("viridis").with_extremes(bad="white")
    for name, cmap_data in maps.items():
        fig, ax = plt.subplots(len(FEATURES), 1, figsize=(max(10, .35 * len(order) + 4), 11),
                               sharex=True, layout="constrained")
        for axis, f in zip(ax, FEATURES):
            d = cmap_data[f]
            img = np.ma.masked_invalid(np.stack([nums(d["reference"]), nums(d["mean_abs_diff"])]))
            axis.patch.set(facecolor="white", hatch="////", edgecolor="0.5")
            im = axis.imshow(img, aspect="auto", cmap=cmap, vmin=0, vmax=scale[f], interpolation="nearest")
            for row, col in zip(*np.nonzero(img.mask)):  # hatch: blank is not zero
                axis.add_patch(plt.Rectangle((col - .5, row - .5), 1, 1, fc="white", ec="0.6", hatch="////", lw=0))
            axis.set_yticks([0, 1], ["original vs itself", "clone vs original"], fontsize=7)
            axis.set_title(f"{f} ({d['unit']})" + ("" if d["testable"] else "  -- NOT TESTABLE in levels"),
                           fontsize=9, loc="left", color="black" if d["testable"] else "crimson")
            fig.colorbar(im, ax=axis, pad=.01)
        ax[-1].set_xticks(range(len(order)), [str(pair.holds[i]["label"]) for i in order], rotation=90, fontsize=7)
        ax[-1].set_xlabel("levels holds in control order; hatched = outside the active mask")
        fig.suptitle(f"{pair.name} / {name}: control map (mean absolute difference of seed means)")
        fig.savefig(out / f"{name}_control_map.png", dpi=100)
        plt.close(fig)


def plot_overview(plt, results, path):
    rows = [(f"{r['pair']} / {n}", c) for r in results for n, c in r["clones"].items()]
    cols = FEATURES + ["overall"]
    v = np.array([[c["features"].get(f, {}).get("score", np.nan) for f in FEATURES]
                  + [np.nan if c["overall"] is None else c["overall"]] for _, c in rows], float)
    fig, ax = plt.subplots(figsize=(11, 1.6 + .5 * len(rows)), layout="constrained")
    ax.patch.set(facecolor="0.85")
    im = ax.imshow(np.ma.masked_invalid(v), aspect="auto", vmin=0, vmax=100, cmap="viridis")
    for (i, j), val in np.ndenumerate(v):
        ax.text(j, i, "excl." if np.isnan(val) else f"{val:.0f}", ha="center", va="center",
                color="black" if np.isnan(val) or val > 55 else "white", fontsize=9)
    ax.set_xticks(range(len(cols)), cols)
    ax.set_yticks(range(len(rows)), [r for r, _ in rows])
    ax.axvline(len(FEATURES) - .5, color="white", lw=4)
    ax.set_title("Feature scores (0-100, no pass mark; overall is not ranked across originals)")
    fig.colorbar(im, ax=ax)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fmt(v, digits=1):
    return "-" if v is None else f"{v:.{digits}f}"


def markdown(results):
    md = ["# Similarity of originals and clones", "", CAVEATS, "",
          "| pair | clone | overall | unclipped | cells | " + " | ".join(FEATURES) + " | SPEC 6 checks |",
          "|" + "---|" * (6 + len(FEATURES))]
    for r in results:
        for n, c in r["clones"].items():
            md.append(f"| {r['pair']} | {n} | **{fmt(c['overall'])}** | {fmt(c['overall_unclipped'])} | "
                      f"{c['cells_used']}/{len(c['cells'])} | "
                      + " | ".join(fmt(c["features"].get(f, {}).get("score")) for f in FEATURES)
                      + f" | **{r['validity']['status']}** |")
    md += ["", "![feature scores](overview.png)", "", "## Excluded cells (not testable, not averaged)", ""]
    for r in results:
        first = next(iter(r["clones"].values()))  # testability depends on the original only
        ex = first["excluded"]
        md.append(f"- **{r['pair']}**: " + ("none" if not ex else
                  "; ".join(f"**{e['feature']} x {e['scenario']}** ({e['reason']})" for e in ex)))
    for r in results:
        p = r["pair"]
        md += ["", f"## {p}", ""]
        v = r["validity"]
        if v["status"] == "failed":
            md += [f"**Failed checks: {', '.join(v['failed'])}. The scores of this pair are not presented "
                   "as valid.**", ""]
        if v["not_run"]:
            md += [f"**Validity is not established: not run: {', '.join(v['not_run'])}.**", ""]
        for name, chk in r["checks"].items():
            state = {True: "passed", False: "**FAILED**", None: "not run"}[chk["passed"]]
            if chk.get("not_applicable"):
                state = "not applicable"
            detail = ", ".join(f"{k} {fmt(v) if isinstance(v, float) else v}"
                               for k, v in chk.items() if k not in ("passed", "not_applicable") and v is not None)
            md.append(f"- check {name}: {state} ({detail})")
        for n, c in r["clones"].items():
            sp = c["seed_spread"]
            ev = c["events"]
            peaks = [q["cents"] for h in c["notes"] for q in h["peaks"]]
            cents = [abs(q) for q in peaks if q != "missing"]
            md += ["", f"### {p} / {n} ({c['label']})", "",
                   f"- overall {fmt(c['overall'])}, " + (f"leaving out one clone seed: {fmt(sp['min'])} to {fmt(sp['max'])}"
                                                         if sp else "no seed spread (one run)"),
                   f"- level difference over levels: {fmt(c['level_difference_db'])} dB",
                   *[f"- delay in {sc}: {fmt(d['delay_ms'], 0)} ms (correlation {fmt(d['correlation'], 2)})"
                     for sc, d in c["delay"].items()],
                   f"- events: {ev['found']} found, {ev['missed']} missed, {ev['not_detectable']} not detectable, "
                   f"{ev['added']} added",
                   f"- notes: {len(peaks)} peaks of the original, {peaks.count('missing')} missing in the clone, "
                   f"median error of the others {fmt(float(np.median(cents)) if cents else None)} cents "
                   "(full table in scores.json)",
                   "", "| feature | scenario | raw | clipped | E(clone) | E(null) | split RMS | mean abs diff | note |",
                   "|" + "---|" * 9]
            for x in c["cells"]:
                md.append(f"| {x['feature']} | {x['scenario']} | {fmt(x['raw'])} | {fmt(x['clipped'])} | "
                          f"{fmt(x['E_clone'], 3)} | {fmt(x['E_null'], 3)} | {fmt(x['split_rms'], 3)} | "
                          f"{fmt(x['mean_abs_diff'], 3)} {x['unit']} | "
                          f"{'' if x['testable'] else '**excluded**: ' + x['reason']} |")
            md += ["", f"![control map]({p}/{n}_control_map.png)", "", f"![curves]({p}/{n}_curves.png)"]
            md += [f"\n![{sc}]({p}/{n}_logmel_{sc}.png)" for sc in ("levels", "sweep", "gesture") if sc in r["active_fraction"]]
    return "\n".join(md) + "\n"


def run(pair_dirs, out, workers=None):
    out = Path(out).resolve()
    pairs = [load_pair(d) for d in pair_dirs]
    names = [p["manifest"]["pair"] for p in pairs]
    if len(set(names)) != len(names):
        raise DataError(f"pair names are not unique: {names}")
    for p in pairs:
        if out == p["dir"].resolve() or p["dir"].resolve() in out.parents:
            raise DataError("--out must not lie inside a pair directory")
    jobs = list({j[1][4]: j for p in pairs for j in plan_features(p, out)}.values())
    run_jobs(jobs, workers or os.cpu_count())

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    results = []
    for p in pairs:
        pair = Pair(p)
        res = score_pair(pair)
        d = out / pair.name
        d.mkdir(parents=True, exist_ok=True)
        (d / "scores.json").write_text(json.dumps(clean(res), indent=1, allow_nan=False))
        plot_control_maps(plt, pair, res, d)
        for name in res["clones"]:
            plot_curves(plt, pair, name, d / f"{name}_curves.png")
            for sc in ("levels", "sweep", "gesture"):
                if sc in pair.scenarios:
                    plot_logmel(plt, pair, name, sc, d / f"{name}_logmel_{sc}.png")
        results.append(clean(res))
    plot_overview(plt, results, out / "overview.png")
    overview = [dict(pair=r["pair"], validity=r["validity"], checks=r["checks"],
                     clones={n: {k: c[k] for k in ("label", "overall", "overall_unclipped", "features",
                                                   "cells_used", "excluded", "seed_spread",
                                                   "level_difference_db")}
                             for n, c in r["clones"].items()}) for r in results]
    (out / "overview.json").write_text(json.dumps(overview, indent=1))
    (out / "overview.md").write_text(markdown(results))
    return results


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("pair_dirs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, help="default: all cores, fewer if memory requires it")
    args = ap.parse_args(argv)
    try:
        run(args.pair_dirs, args.out, args.workers)
    except DataError as e:
        sys.exit(f"error: {e}")
    print(Path(args.out).resolve() / "overview.md")


if __name__ == "__main__":
    main()
