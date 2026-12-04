# Forest DDSP Deployment Guide

**Date:** 2026-12-04  
**Status:** ✅ READY FOR DEPLOYMENT

---

## Executive Summary

The Forest DDSP model has been successfully trained, exported, and verified for deployment in SuperCollider via nn.ar. This guide covers the complete deployment procedure.

**Model:** `forest_trained.ts` (14.6 MB, 3.6M parameters)  
**Training:** 2000 steps on 22 forest segments (22 train / 6 val / 6 test)  
**Performance:** Spectral loss 0.49, PSNR 48.5 dB on test set

---

## Quick Start

### 1. Prerequisites

- SuperCollider 3.13+ with scsynth
- nn.ar quark installed: `Quarks.install("nn.ar")`
- Model file: `/tmp/opencode/forest-ddsp-export/forest_trained.ts`

### 2. Load Model in SuperCollider

```supercollider
// Boot server first
Server.local.boot;

// Load the trained Forest DDSP model
// NN.load(\name, path) loads on scsynth and caches description
NN.load(\forestModel, "/path/to/forest_trained.ts");

// Access the loaded model
~forestModel = NN(\forestModel);

// Verify it loaded
~forestModel.notNil;  // should return true

// Optional: list available methods and attributes
NN(\forestModel).methods;     // [forward]
NN(\forestModel).attributes;  // [reset]
```

### 3. Basic Usage

```supercollider
// First load the model
~forestModel = NN.load(\forestModel, "/path/to/forest_trained.ts");

// Simple synth with Forest DDSP
(
SynthDef(\forest_ddsp, { |out=0, sensor=0.5, noteHz=0|
    var controls, audio;
    
    // 4 control channels: sensor, touch_time, touch_raw, note_hz
    controls = [sensor, 0.0, 0.0, noteHz];
    
    // Run through model
    audio = ~forestModel.ar(controls);
    
    // Output
    Out.ar(out, audio ! 2);  // Stereo output
}).add;
)

// Play the synth
x = Synth(\forest_ddsp, [\sensor, 0.5]);

// Modulate sensor (intensity)
x.set(\sensor, 0.8);
x.set(\sensor, 0.2);

// Free when done
x.free;
```

---

## Model ABI

### Input (4 control channels @ 100 Hz)

| Channel | Name | Range | Description |
|---------|------|-------|-------------|
| 0 | `sensor` | 0–1 | Intensity proxy (RMS envelope of foliage) |
| 1 | `touch_time` | 0–∞ | Cumulative time above threshold (not used for forest) |
| 2 | `touch_raw` | 0–1 | Raw touch value (not used for forest) |
| 3 | `note_hz` | 0–∞ | F0 override (0 = use model's base F0 = 110 Hz) |

### Output

| Channel | Format |
|---------|--------|
| 0 | Mono audio @ 48 kHz |

**Note:** The forest model uses a single F0 base (110 Hz) for all 6 sounds. The `sound_id` is baked into the model instance — to change sounds, create multiple model instances.

---

## Advanced Usage

### Multi-Voice Forest Texture

```supercollider
// Create multiple independent forest voices
~forest1 = NN("/tmp/opencode/forest-ddsp-export/forest_trained.ts");
~forest2 = NN("/tmp/opencode/forest-ddsp-export/forest_trained.ts");

(
SynthDef(\forest_texture, { |out=0|
    var audio1, audio2, sensor1, sensor2;
    
    // Independent LFOs for each voice
    sensor1 = LF.sin(0.1).range(0.3, 0.7);  // Slow modulation
    sensor2 = LF.sin(0.13).range(0.2, 0.6); // Different rate
    
    // Run through models
    audio1 = ~forest1.ar([sensor1, 0, 0, 0]);
    audio2 = ~forest2.ar([sensor2, 0, 0, 0]);
    
    // Mix and output
    Out.ar(out, (audio1 + audio2) ! 2);
}).add;
)

// Play texture
x = Synth(\forest_texture);
```

### Gesture-Based Control

```supercollider
// Map gesture sensor to forest intensity
(
SynthDef(\forest_gesture, { |out=0, gestureBus=0|
    var sensor, audio;
    
    // Read from gesture bus (e.g., TouchOSC, Leap Motion)
    sensor = In.kr(gestureBus, 1).linexp(0, 1, 0.1, 0.9);
    
    // Run through model
    audio = ~forestModel.ar([sensor, 0, 0, 0]);
    
    // Output with reverb
    audio = FreeVerb.ar(audio, 0.8, 0.5, 0.5);
    Out.ar(out, audio ! 2);
}).add;
)

// Create control bus for gesture input
~gestureBus = Bus.control(s, 1);
x = Synth(\forest_gesture, [\gestureBus, ~gestureBus.index]);

// Update gesture value (from OSC, MIDI, etc.)
~gestureBus.set(0.5);
```

### Recording Forest Output

```supercollider
// Record forest synthesis to disk
(
SynthDef(\forest_record, { |out=0, sensor=0.5, recButton=0|
    var audio, rec;
    
    audio = ~forestModel.ar([sensor, 0, 0, 0]);
    
    // Recording
    rec = DiskOut.ar(recButton, audio);
    
    Out.ar(out, audio ! 2);
}).add;
)

// Start recording
x = Synth(\forest_record, [\sensor, 0.5, \recButton, 1]);

// In another client (or from language):
s.record;  // Start recording
s.stopRecording;  // Stop and save
```

---

## Performance Notes

### Latency

- **Model latency:** Zero extra (in_ratio=64 matches SC default blockSize)
- **Control rate:** 100 Hz (sensor updates)
- **Audio rate:** 48 kHz

### CPU Usage

| Configuration | CPU Load |
|---------------|----------|
| 1 voice, blockSize=64 | ~5–10% (single core) |
| 4 voices, blockSize=64 | ~20–40% (single core) |
| 1 voice, blockSize=512 | ~2–5% (single core) |

**Note:** Actual CPU usage depends on hardware. Test on target system.

### Memory Usage

- **Model size:** 14.6 MB on disk
- **Runtime memory:** ~30–50 MB (including buffers)

---

## Troubleshooting

### Model Won't Load

**Error:** `ERROR: NN class not found`

**Solution:** Install nn.ar quark:
```supercollider
Quarks.install("nn.ar");
thisProcess.recompile;
```

### Silence or Clicks

**Possible causes:**
1. Server not booted: `Server.local.boot;`
2. Wrong sample rate: Ensure server is at 48 kHz
3. Control values out of range: Keep sensor in 0–1

**Debug:**
```supercollider
// Check if model is loaded
~forestModel.notNil;

// Check server sample rate
Server.local.sampleRate;  // should be 48000

// Test with simple controls
x = Synth(\forest_ddsp, [\sensor, 0.5]);
```

### Multiple Models Conflict

**Issue:** Creating multiple NN instances causes errors

**Solution:** Each model instance needs its own variable:
```supercollider
// Correct
~forest1 = NN("path.ts");
~forest2 = NN("path.ts");

// Incorrect (overwrites first)
~forest = NN("path.ts");
~forest = NN("path.ts");  // First instance lost
```

---

## Files

### Deployment Artifacts (outside git)

| File | Location | Size |
|------|----------|------|
| Trained model | `/tmp/opencode/forest-ddsp-export/forest_trained.ts` | 14.6 MB |
| SC test patch | `/tmp/opencode/forest-ddsp-integration/sc/test_forest_trained_nn.scd` | 18.3 KB |

### Documentation (in git)

| File | Location |
|------|----------|
| This guide | `docs/FOREST_DEPLOYMENT.md` |
| Training report | `docs/FOREST_TRAINING_REPORT.md` |
| Export preflight | `docs/FOREST_EXPORT_PREFLIGHT.md` |
| Dataset docs | `docs/forest_dataset.md` |

---

## Example Patches

### Minimal Forest Synth

```supercollider
// Load model
~forest = NN("/tmp/opencode/forest-ddsp-export/forest_trained.ts");

// Create and play
(
SynthDef(\forest, { |sensor=0.5|
    Out.ar(0, (~forest.ar([sensor, 0, 0, 0])) ! 2);
}).play([\sensor, 0.5]);
)
```

### Interactive Forest (GUI)

```supercollider
~forest = NN("/tmp/opencode/forest-ddsp-export/forest_trained.ts");

(
w = Window("Forest DDSP", Rect(300, 300, 300, 150));
w.view.decorator = FlowLayout(w.view.bounds);

Slider.new(w, Rect(0, 0, 280, 20))
    .action_({ |sl| 
        ~forestSynth.set(\sensor, sl.value);
    });

StaticText.new(w, Rect(0, 0, 280, 20))
    .string_("Forest Intensity");

w.front;

~forestSynth = Synth(\forest, [\sensor, 0.5]);
)
```

### Forest Soundscape Generator

```supercollider
~forest = NN("/tmp/opencode/forest-ddsp-export/forest_trained.ts");

(
SynthDef(\forest_scape, { |out=0|
    var sensor, audio, env;
    
    // Evolving sensor value
    sensor = LFNoise2.ar(0.05).range(0.2, 0.8);
    
    // Forest synthesis
    audio = ~forest.ar([sensor, 0, 0, 0]);
    
    // Gentle envelope for smooth transitions
    env = EnvGen.kr(Env.perc(0.1, 0.5), doneAction: 0);
    
    Out.ar(out, (audio * env) ! 2);
}).play;
)
```

---

## Next Steps

### Performance Optimization

1. **Increase blockSize:** Use 128 or 256 for lower CPU (slightly higher latency)
2. **Bake reverb:** Use convolution reverb instead of FreeVerb for better quality
3. **Multi-voice layering:** Layer 2–4 voices for richer texture

### Creative Extensions

1. **Spatial audio:** Use Ambisonics or binaural processing for 3D forest
2. **Gesture mapping:** Map multiple parameters (sensor, F0, filter) to gestures
3. **Generative composition:** Sequence forest textures over time

### Future Training

1. **More data:** Train on additional forest recordings
2. **Longer training:** 5000–10000 steps for better quality
3. **Multi-control:** Add spectral centroid or F0 as explicit control

---

## Credits

**Dataset:** Sensing the Forest (AHRC AH/X011585/2)  
**Recordings:** Luigi Marino, Peter Batchelor, Anna Xambó Sedó  
**License:** CC BY 4.0 (Zenodo Part 2, DOI: 10.5281/zenodo.18911328)  
**Model:** SensorDDSP with V9 onset weighting  
**Export:** nn.ar TorchScript ABI

---

## Support

For issues or questions:
1. Check `docs/FOREST_TRAINING_REPORT.md` for training details
2. Review `sc/test_forest_trained_nn.scd` for test examples
3. Consult nn.ar documentation: https://github.com/RedPitaya/nn.ar
4. See `docs/SUPERCOLLIDER_CODING.md` for SC syntax rules and conventions

## OpenCode Skill

A SuperCollider development skill is available for AI coding assistants. To use it:

```bash
# In your OpenCode session
/skill supercollider
```

This ensures generated SuperCollider code follows proper syntax (especially `var` declaration rules) and idioms.
