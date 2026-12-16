# PolyDDSP Adaptation Plan

## Executive Summary

**PolyDDSP** (CMMR 2023, https://github.com/TeeJayBaker/PolyDDSP) implements ~70% of our polyphonic DDSP design. The voice bank architecture is production-ready, but the system is **not streamable** due to Basic Pitch's timing drift (~0.3s/minute).

**Recommendation:** Fork PolyDDSP, replace Basic Pitch with streaming polyphonic f0 detector, add TorchScript export and nn.ar wrapper.

**Effort:** 3-4 months vs. 6-9 months from-scratch  
**Publication:** Streaming polyphonic f0 + DDSP voice bank = NIME/ICMC/DAFx paper

---

## What PolyDDSP Solves (Adopt As-Is)

### 1. Voice Bank Architecture ✅
```python
# MonoDecoder folds V voices into batch dim → shared weights
feat_in = _stack_voice_features(pitch, vel_in, loudness, z)  # (B*V, T, in_dim)
gru_out, _ = self.gru(cat)  # (B*V, T, gru_hidden)
# Single GRU → joint head prevents "IR-as-amplifier" degeneracy
```

**Key insight:** One shared decoder forces gradient coupling between voices, preventing one voice from collapsing while another hogs the IR.

### 2. Phase Accumulation ✅
```python
# angular_cumsum() with chunked mod-2π, fp64 carry
# Split-invariant: block-by-block render = whole-file numerically
phase = torch.cumsum(chunks, dim=2)  # Within chunk
ends = phase[:, :, -1].double() % TWO_PI  # fp64 inter-chunk offset
```

**Why it matters:** fp32 cumsum loses precision over long files (~2e-3 rad at 6s/16kHz for 1.2kHz partial). Mod-2π between chunks keeps resolution constant.

### 3. Block Rendering ✅
```python
# PolyDDSP.render() blocks expensive stages, carries state:
# - Conditioning runs once (O(T) memory, not O(T*V*H))
# - Decoder + harmonic synth block with phase carry
# - Filtered noise runs once on accumulated magnitudes
# - Reverb applied once to full dry mix (LTI)
```

**Result:** 5-minute render uses ~2GB vs. tens of GB for whole-file synth.

### 4. Voice Allocation ✅
```python
# FIFO + lowest-mean-velocity eviction
# Sort by start time, pick free slot, else steal quietest
for ev in sorted(note_events):
    chosen = first_free_slot() or steal_quietest()
```

### 5. Training Pipeline ✅
- Hydra configs
- MSS loss (multi-scale spectral)
- CLAP-FD, FAD, multipitch MSE metrics
- WandB logging
- Top-K checkpoint saving

---

## What's Missing (Our Contribution)

### 🔴 1. Streaming Polyphonic Pitch Detector (CRITICAL)

**Problem:** Basic Pitch is NOT streamable:
- Windowed CNN with 30-frame overlap
- Note extraction is whole-file sequential numpy
- Timing drifts ~0.3s/minute

**Their code (pitch.py:forward_windowed):**
```python
# Slice into 2-s windows with 30-frame overlap
# Run CNN on each window
# Unwrap and concatenate
# Note extraction: output_to_notes_polyphonic() is sequential
```

**Our solution needed:**
- Streaming polyphonic f0 estimator (e.g., multi-pitch CREPE variant)
- Frame-synchronous note onset detection
- Voice allocation that works incrementally (not whole-file)

**Novelty:** This is the key research contribution — no streaming polyphonic pitch detector exists for DDSP.

---

### 🔴 2. TorchScript Export

**Problem:** PyTorch only, no real-time export

**Their architecture actually supports it:**
- `PitchEncoder` has `source="cached_basic_pitch"` mode (no in-loop pitch model)
- `MonoDecoder` is pure PyTorch
- `AdditiveSynth` is differentiable ops only

**Our adaptation:**
- Follow ddsp_pytorch pattern for TorchScript export
- Remove Python dependencies (note extraction numpy)
- Ensure `torch.jit.script()` compatibility

---

### 🔴 3. nn.ar Wrapper (SuperCollider)

**Problem:** No SuperCollider integration

**Our adaptation:**
- Export TorchScript model
- Write `nn.ar` UGen wrapper (like ddsp_pytorch's Pd external)
- Handle OSC `/note/on`, `/note/off` messages

---

### 🔴 4. 48 kHz Support

**Current:** Trained at 16 kHz only

**Changes needed:**
- `sr=16000` → `sr=48000` in config
- `n_harmonics` may need adjustment (more partials audible at 48k)
- `reverb_len` scales with sample rate (48k → 3x longer IR)

---

### 🔴 5. Streaming Voice Allocator

**Current:** `allocate_to_voices()` needs entire timeline upfront

**Our adaptation:**
- Incremental allocation (note events arrive in real-time)
- Voice state machine (active, releasing, free)
- Handle overlapping notes, voice stealing

---

## File-by-File Adaptation Plan

| PolyDDSP File | Status | Our Changes |
|---------------|--------|-------------|
| `model/polyddsp.py` | ✅ Adopt | Add `render_streaming()` method |
| `model/decoder.py` | ✅ Adopt | TorchScript compatibility check |
| `model/additive.py` | ✅ Adopt | Already streaming-ready |
| `model/pitch.py` | 🔴 Replace | Remove Basic Pitch, add streaming f0 |
| `model/voice_allocation.py` | 🔴 Adapt | Incremental allocation |
| `model/loudness.py` | ✅ Adopt | |
| `model/noise.py` | ✅ Adopt | |
| `model/reverb.py` | ✅ Adopt | |
| `preprocess.py` | 🔴 Adapt | Streaming note logging |
| `data.py` | ✅ Adopt | |
| `train.py` | ✅ Adopt | |
| `infer.py` | 🔴 Rewrite | Streaming inference |

---

## Technical Decisions

### 1. Pitch Source Architecture

**Option A: Replace entirely**
- Remove `PitchEncoder` class
- Add `StreamingF0Encoder` with our detector
- Pros: Clean separation. Cons: More work

**Option B: Extend**
- Add `source="streaming"` to `PitchEncoder`
- Keep Basic Pitch for `source="basic_pitch"` (offline evaluation)
- Pros: Backward compatible. Cons: Legacy code

**Recommendation:** Option B — keep Basic Pitch for evaluation against their results.

---

### 2. Voice Allocation State Machine

**Current:** Whole-file allocation
```python
pitch = torch.zeros(n_voices, target_frames)
for ev in sorted_events:
    # Allocate to slot, write entire note trajectory
```

**Streaming needed:**
```python
class StreamingVoiceAllocator:
    def __init__(self, n_voices):
        self.voice_state = {v: FREE for v in range(n_voices)}
        self.voice_pitch = torch.zeros(n_voices)
        self.voice_vel = torch.zeros(n_voices)
    
    def note_on(self, voice_id, freq, vel):
        # Activate voice, reset phase
        pass
    
    def note_off(self, voice_id):
        # Release voice with tail
        pass
    
    def get_state(self):
        # Return (pitch, vel) tensors for current frame
        return self.voice_pitch, self.voice_vel
```

---

### 3. Training Strategy

**Phase 1: Verify PolyDDSP works**
- Train on their GuitarSet subset
- Reproduce their metrics (MSS 0.642)
- Confirm voice bank trains correctly

**Phase 2: Replace pitch detector**
- Train with our streaming f0 (cached initially)
- Compare MSS to Phase 1 (should match)

**Phase 3: Streaming training**
- In-loop streaming f0 during training
- Real-time inference test

---

## Effort Estimate

| Task | Effort | Dependencies |
|------|--------|--------------|
| Fork + verify training | 1 week | None |
| Streaming f0 detector | 6-8 weeks | Research |
| TorchScript export | 2-3 weeks | f0 detector |
| nn.ar wrapper | 2-3 weeks | TorchScript |
| Streaming voice allocator | 2-3 weeks | f0 detector |
| 48 kHz support | 1 week | None |
| Integration + testing | 2-3 weeks | All above |
| **Total** | **~14-19 weeks (3-4 months)** | |

---

## Publication Path

**Title:** "Streaming Polyphonic DDSP: Real-Time Differentiable Synthesis with Learned Voice Allocation"

**Venues:**
- NIME (New Interfaces for Musical Expression) — best fit for real-time aspect
- ICMC (International Computer Music Conference) — traditional venue
- DAFx (Digital Audio Effects) — if emphasizing synthesis quality

**Novel contributions:**
1. Streaming polyphonic f0 detector for DDSP
2. Real-time voice allocation with phase continuity
3. TorchScript export for polyphonic DDSP
4. nn.ar integration for SuperCollider

---

## Next Steps

1. **Clone and verify** — Run their training on GuitarSet, confirm metrics
2. **Design streaming f0** — Literature review (CREPE, SPICE, multi-pitch)
3. **Prototype voice allocator** — Incremental state machine
4. **Decision gate** — After steps 1-3, decide: fork or from-scratch

---

## Appendix: Key Code Locations

| Component | File | Lines |
|-----------|------|-------|
| Voice bank | `model/polyddsp.py` | 1-250 |
| Decoder | `model/decoder.py` | 1-120 |
| Phase accum | `model/additive.py` | 1-250 (`angular_cumsum`) |
| Pitch (Basic Pitch) | `model/pitch.py` | 1-350 |
| Voice alloc | `model/voice_allocation.py` | 1-100 |
| Training | `train.py` | 1-350 |
| Data | `data.py` | 1-144 |

---

*Generated: 2026-12-10*  
*Based on PolyDDSP commit: main branch, 1 commit*
