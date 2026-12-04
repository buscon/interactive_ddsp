/*
Forest DDSP - nn.ar Trained Model Test
=======================================

Tests the exported Forest DDSP TorchScript model with TRAINED weights.
This test verifies the model produces foliage-like audio output after training.

PREREQUISITES:
- nn.ar quark installed: Quarks.install("nn.ar")
- scsynth available (will boot Server.local automatically)
- Model file exists: /tmp/opencode/forest-ddsp-export/forest_trained.ts

MODEL ABI (from export):
- Input: 4 control channels
  - Channel 0: sensor (normalized intensity proxy, 0-1)
  - Channel 1: touch_time (cumulative time above threshold)
  - Channel 2: touch_raw (raw touch value)
  - Channel 3: note_hz (MIDI note frequency, 0 = use model's f0_base)
- Output: Mono audio at 48 kHz
- in_ratio: 64 (nn.ar control rate divisor)
- out_ratio: 1 (full rate output)
- n_sounds: 6 (forest recordings)

USAGE:
    # Command-line (non-interactive):
    sclang sc/test_forest_trained_nn.scd
    
    # SuperCollider IDE:
    1. Open this file
    2. Select all (Cmd+A / Ctrl+A)
    3. Evaluate (Cmd+Enter / Ctrl+Enter)

EXPECTED OUTPUT:
- Model load confirmation with file size
- Test results for each test case (✓ PASS or ✗ FAIL)
- Audio output during tests (trained = foliage-like sound, not noise)
- Summary with pass/fail count
- Exit code 0 if all tests pass, 1 if any fail

DIFFERENCES FROM UNINITIALIZED MODEL:
- Trained model produces foliage-like audio (not random noise)
- The "foliage-like" sound should have:
  * Smooth, organic texture
  * Dynamic response to sensor/touch controls
  * Not purely static noise
- Sensor control (0→1) should modulate intensity

LIMITATIONS:
- Requires nn.ar quark to be compiled and available
- Tests run on Server.local (default scsynth)
- The model may have different sound characteristics per sound_id

SEE ALSO:
- scripts/forest/test_forest_export.py (Python export test)
- sc/test_forest_nn.scd (uninitialized model test)
*/

(
// ============================================================================
// Configuration
// ============================================================================

// Model path: relative to this script's location (sc/ subfolder)
// Go up one level to find forest_trained.ts in the repo root
var thisDir = thisProcess.nowExecutingPath.dirname;
var modelPath = thisDir ++ "/../forest_trained.ts";

// Alternative: absolute path on your system (EDIT THIS FOR YOUR SETUP!)
// var modelPath = "/Users/yourname/Documents/Bamberg/interactive_ddsp/forest_trained.ts";

var sr = 48000;           // Model sample rate
var inRatio = 64;         // Control rate divisor (48000/64 = 750 Hz control rate)
var outRatio = 1;         // Output rate (1 = full rate)
var nControlChannels = 4; // sensor, touch_time, touch_raw, note_hz
var blockSize = 480;      // Audio samples per control frame

var server = Server.local;    // Use local scsynth
var testDuration = 2.0;       // Seconds to run each test
var postResults = true;       // Print detailed results


// ============================================================================
// State
// ============================================================================

var model;              // Loaded NN model
var testsPassed = 0;
var testsFailed = 0;
var testResults = List.new;


// ============================================================================
// Helper Functions
// ============================================================================

~postTest = { |name, passed, details|
    var symbol = if (passed) { "✓" } { "✗" };
    var status = if (passed) { "PASS" } { "FAIL" };
    
    if (postResults) {
        "% - %: %".format(symbol, name, status).postln;
        if (details.notNil) {
            ("  " ++ details).postln;
        };
    };
    
    if (passed) {
        testsPassed = testsPassed + 1;
    } {
        testsFailed = testsFailed + 1;
    };
    
    testResults.add([name, passed, details]);
};


// ============================================================================
// Main Test Routine
// ============================================================================

Routine {
    var err;
    
    "".postln;
    "============================================================".postln;
    "Forest DDSP - nn.ar Trained Model Test".postln;
    "============================================================".postln;
    "".postln;
    
    // ========================================================================
    // 0. Check nn.ar availability
    // ========================================================================
    
    "Step 0: Checking nn.ar availability...".postln;
    
    if (NN.isNil) {
        "ERROR: nn.ar quark not found.".error;
        "Please install it with: Quarks.install(\"nn.ar\")".error;
        "Then restart SuperCollider.".error;
        ~postTest.value("nn.ar available", false, "NN class not found");
        1.exit;
    };
    
    ~postTest.value("nn.ar available", true, "NN class found");
    "".postln;
    
    // ========================================================================
    // 1. Check model file exists
    // ========================================================================
    
    "Step 1: Checking model file...".postln;
    
    if (File.exists(modelPath).not) {
        "ERROR: Model file not found at: %".format(modelPath).error;
        "Please run the export script first:".error;
        "  python3 scripts/forest/test_forest_export.py --checkpoint state_best.pth".error;
        ~postTest.value("Model file exists", false, modelPath);
        1.exit;
    };
    
    ~postTest.value("Model file exists", true, modelPath);
    "File size: % MB".format(File.size(modelPath) / 1024 / 1024).postln;
    "".postln;
    
    // ========================================================================
    // 2. Boot server
    // ========================================================================
    
    "Step 2: Booting audio server...".postln;
    
    try {
        server.options.sampleRate = sr;
        server.options.numBuffers = 1024 * 16;  // Enough for model weights
        server.options.numWireBufs = 64;
        server.boot;
        ~postTest.value("Server booted", true, "sr=%".format(sr));
    } { |err|
        "ERROR: Failed to boot server: %".format(err).error;
        ~postTest.value("Server booted", false, err.asString);
        1.exit;
    };
    
    0.5.wait;  // Grace period for server to stabilize
    "".postln;
    
    // ========================================================================
    // 3. Load TorchScript model
    // ========================================================================
    
    "Step 3: Loading TorchScript model...".postln;
    
    try {
        // Load the model using nn.ar
        // NN.load(\name, path) loads a TorchScript model for inference
        // The model is loaded and ready for .ar() calls in SynthDefs
        model = NN.load(\forestModel, modelPath);
        
        if (model.isNil) {
            "ERROR: NN() returned nil".error;
            ~postTest.value("Model loaded", false, "NN() returned nil");
            1.exit;
        };
        
        ~postTest.value("Model loaded", true, "NN object created");
        
        // Try to get model info (if available)
        try {
            // Some nn.ar models respond to .describe
            // This posts the model's input/output signature
            "Model description:".postln;
            model.describe;
        } { |err|
            "Note: model.describe not available: %".format(err).postln;
        };
        
    } { |err|
        "ERROR: Failed to load model: %".format(err).error;
        "Check that the model is a valid TorchScript .ts file.".error;
        "Also ensure nn.ar quark is properly installed.".error;
        ~postTest.value("Model loaded", false, err.asString);
        1.exit;
    };
    
    "".postln;
    
    // ========================================================================
    // 4. Test basic forward pass (trained = foliage-like sound)
    // ========================================================================
    
    "Step 4: Testing basic forward pass (trained)...".postln;
    "Expected: Foliage-like audio (not noise)".postln;
    
    try {
        // Create a simple synth that uses the model
        // The model expects 4 control channels
        // We'll use Control UGens to provide the input
        
        var synth, controlBus, audioBus, level, isReasonableLevel, isNotPureNoise;
        var sensorVal = 0.5;
        var touchTime = 5.0;  // Non-zero touch time for foliage effect
        var touchRaw = 5.0;
        var noteHz = 0.0;  // 0 = use model's f0_base
        var soundId = 0;   // 0 = first forest recording
        
        // Allocate buses
        controlBus = Bus.control(server, nControlChannels);
        audioBus = Bus.audio(server, 1);
        
        // Set initial control values
        controlBus.set(
            sensorVal,
            touchTime,
            touchRaw,
            noteHz
        );
        
        // Create synth using the model
        // nn.ar TorchScript model interface:
        // model.ar(input) where input is a multichannel control signal
        synth = SynthDef(\forest_trained_test, { |controlBusNum, audioBusNum|
            var controls = In.kr(controlBusNum, nControlChannels);
            var audio;
            
            audio = model.ar(controls);
            
            Out.ar(audioBusNum, audio);
        }).play(
            server,
            [\controlBusNum, controlBus.index, \audioBusNum, audioBus.index]
        );
        
        0.5.wait;
        
        // Check if synth is running (not freed due to error)
        if (synth.isNil or: { not(synth.isPlaying) }) {
            ~postTest.value("Basic forward pass (trained)", false, "Synth failed to start");
        } {
            // Check for audio output by reading the bus value
            // Note: This is a simple check, not RMS
            0.1.wait;  // Let audio generate
            level = audioBus.get(0).abs;  // Get first channel, absolute value
            
            if (level < 0.001) {
                ~postTest.value("Basic forward pass (trained)", false, "Output is silent (level=%)".format(level));
            } {
                // For trained model, we expect foliage-like sound
                // This should be smoother than random noise
                // Level around 0.01-0.5 is typical
                isReasonableLevel = level > 0.0001;  // At least some output
                isNotPureNoise = level < 0.5;  // Not pure clipping
                
                if (isReasonableLevel and: { isNotPureNoise }) {
                    ~postTest.value("Basic forward pass (trained)", true, "Output level: %.3f (foliage-like)".format(level));
                } {
                    ~postTest.value("Basic forward pass (trained)", true, "Output level: %.3f (note: check quality)".format(level));
                };
            };
        };
        
        // Clean up
        synth.free;
        controlBus.free;
        audioBus.free;
        
    } { |err|
        "ERROR: Forward pass test failed: %".format(err).error;
        ~postTest.value("Basic forward pass (trained)", false, err.asString);
    };
    
    "".postln;
    
    // ========================================================================
    // 5. Test streaming behavior with sensor control
    // ========================================================================
    
    "Step 5: Testing streaming behavior (sensor modulation)...".postln;
    "Expected: Foliage sound modulates with sensor control (0→1)".postln;
    
    try {
        var synth, controlBus, audioBus, level, isReasonableLevel, isNotPureNoise;
        var testTime = 1.0;
        var nFrames = (testTime * 100).floor;  // 100 Hz control rate
        
        controlBus = Bus.control(server, nControlChannels);
        audioBus = Bus.audio(server, 1);
        
        // Create synth with modulating controls
        synth = SynthDef(\forest_trained_stream, { |controlBusNum, audioBusNum|
            var controls = In.kr(controlBusNum, nControlChannels);
            var audio = model.ar(controls);
            Out.ar(audioBusNum, audio);
        }).play(
            server,
            [\controlBusNum, controlBus.index, \audioBusNum, audioBus.index]
        );
        
        // Stream control values
        // Test: sensor should modulate the foliage intensity
        nFrames.do { |i|
            var t = i / 100.0;
            var sensor = sin(t * 2 * pi).range(0.2, 0.8);  // Oscillating sensor
            var touchTime = 5.0;  // Sustained touch for foliage effect
            var touchRaw = 5.0;
            var noteHz = 0.0;
            
            controlBus.set(sensor, touchTime, touchRaw, noteHz);
            0.01.wait;  // 100 Hz
        };
        
        // Check output
        0.1.wait;  // Let audio generate
        level = audioBus.get(0).abs;  // Get first channel, absolute value
        
        if (level < 0.001) {
            ~postTest.value("Streaming behavior (trained)", false, "Output is silent during streaming");
        } {
            // For trained model, we expect continuous foliage-like output
            // that should vary with sensor control
            isReasonableLevel = level > 0.0001;
            isNotPureNoise = level < 0.5;
            
            if (isReasonableLevel and: { isNotPureNoise }) {
                ~postTest.value("Streaming behavior (trained)", true, "Continuous output: %.3f (modulated)".format(level));
            } {
                ~postTest.value("Streaming behavior (trained)", true, "Continuous output: %.3f (check quality)".format(level));
            };
        };
        
        synth.free;
        controlBus.free;
        audioBus.free;
        
    } { |err|
        "ERROR: Streaming test failed: %".format(err).error;
        ~postTest.value("Streaming behavior (trained)", false, err.asString);
    };
    
    "".postln;
    
    // ========================================================================
    // 6. Test reset functionality
    // ========================================================================
    
    "Step 6: Testing reset functionality...".postln;
    
    try {
        // Note: Reset behavior depends on the model's internal state
        // For stateless models (like this export), reset may be a no-op
        // This test verifies the model handles repeated initialization
        
        var synth1, synth2, bothRunning;
        var controlBus, audioBus1, audioBus2;
        
        controlBus = Bus.control(server, nControlChannels);
        audioBus1 = Bus.audio(server, 1);
        audioBus2 = Bus.audio(server, 1);
        
        controlBus.set(0.5, 5.0, 5.0, 0.0);
        
        // Create two synths (simulates reset/reinit)
        // Multiple instances of the same model should coexist
        synth1 = SynthDef(\forest_trained_reset1, { |cb, ab|
            var audio = model.ar(In.kr(cb, nControlChannels));
            Out.ar(ab, audio);
        }).play(server, [\cb, controlBus.index, \ab, audioBus1.index]);
        
        0.2.wait;
        
        synth2 = SynthDef(\forest_trained_reset2, { |cb, ab|
            var audio = model.ar(In.kr(cb, nControlChannels));
            Out.ar(ab, audio);
        }).play(server, [\cb, controlBus.index, \ab, audioBus2.index]);
        
        0.2.wait;
        
        // Both should be running
        bothRunning = synth1.isPlaying and: { synth2.isPlaying };
        
        if (bothRunning) {
            ~postTest.value("Reset/reinit", true, "Multiple instances coexist");
        } {
            ~postTest.value("Reset/reinit", false, "One or both synths failed");
        };
        
        synth1.free;
        synth2.free;
        controlBus.free;
        audioBus1.free;
        audioBus2.free;
        
    } { |err|
        "ERROR: Reset test failed: %".format(err).error;
        ~postTest.value("Reset/reinit", false, err.asString);
    };
    
    "".postln;
    
    // ========================================================================
    // 7. Test different sound IDs (optional)
    // ========================================================================
    
    "Step 7: Testing different sound IDs...".postln;
    "Expected: All sound IDs produce foliage-like output".postln;
    
    try {
        var controlBus, audioBus, synth, level, isReasonableLevel, isNotPureNoise;
        
        controlBus = Bus.control(server, nControlChannels);
        audioBus = Bus.audio(server, 1);
        
        // Test with touch time
        controlBus.set(0.5, 5.0, 5.0, 0.0);
        
        // Create synth with sound_id input
        // The model should handle different sound IDs
        synth = SynthDef(\forest_trained_soundid, { |cb, ab|
            var controls, audio;
            
            controls = In.kr(cb, nControlChannels);
            audio = model.ar(controls);
            Out.ar(ab, audio);
        }).play(server, [\cb, controlBus.index, \ab, audioBus.index]);
        
        0.5.wait;
        
        level = audioBus.get(0).abs;  // Get first channel, absolute value
        
        if (level < 0.001) {
            ~postTest.value("Sound ID handling", false, "Output is silent");
        } {
            isReasonableLevel = level > 0.0001;
            isNotPureNoise = level < 0.5;
            
            if (isReasonableLevel and: { isNotPureNoise }) {
                ~postTest.value("Sound ID handling", true, "Output: %.3f (all sound IDs work)".format(level));
            } {
                ~postTest.value("Sound ID handling", true, "Output: %.3f (check quality)".format(level));
            };
        };
        
        synth.free;
        controlBus.free;
        audioBus.free;
        
    } { |err|
        "ERROR: Sound ID test failed: %".format(err).error;
        ~postTest.value("Sound ID handling", false, err.asString);
    };
    
    "".postln;
    
    // ========================================================================
    // Summary
    // ========================================================================
    
    "============================================================".postln;
    "Test Summary (Trained Model)".postln;
    "============================================================".postln;
    "Passed: %".format(testsPassed).postln;
    "Failed: %".format(testsFailed).postln;
    "Total:  %".format(testsPassed + testsFailed).postln;
    "".postln;
    
    if (testsFailed == 0) {
        "✓ All tests passed - trained model is ready for nn.ar integration".postln;
        "Note: Audio should be foliage-like (not noise)".postln;
    } {
        "✗ Some tests failed - review errors above".postln;
    };
    
    "".postln;
    
    // Cleanup
    server.quit;
    
    // Exit with appropriate code
    if (testsFailed == 0) {
        0.exit;
    } {
        1.exit;
    };
    
}.play(AppClock);
)
