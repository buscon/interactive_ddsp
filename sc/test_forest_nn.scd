/*
Forest DDSP - nn.ar TorchScript Model Test
===========================================

Tests the exported Forest DDSP TorchScript model using nn.ar in SuperCollider.
This is a preflight test - it uses an UNINITIALIZED model (random weights)
to verify the model loads and produces audio output before any training.

PREREQUISITES:
- nn.ar quark installed: Quarks.install("nn.ar")
- scsynth available (will boot Server.local automatically)
- Model file exists: /tmp/opencode/forest-ddsp-export/forest_uninitialized.ts

MODEL ABI (from export):
- Input: 4 control channels
  - Channel 0: sensor (normalized intensity proxy, 0-1)
  - Channel 1: touch_time (cumulative time above threshold)
  - Channel 2: touch_raw (raw touch value)
  - Channel 3: note_hz (MIDI note frequency, 0 = use model's f0_base)
- Output: Mono audio at 48 kHz
- in_ratio: 64 (nn.ar control rate divisor)
- out_ratio: 1 (full rate output)
- n_sounds: 5 (canopy, forestPad, swarm, percussion, moss)

USAGE:
    # Command-line (non-interactive):
    sclang sc/test_forest_nn.scd
    
    # SuperCollider IDE:
    1. Open this file
    2. Select all (Cmd+A / Ctrl+A)
    3. Evaluate (Cmd+Enter / Ctrl+Enter)

EXPECTED OUTPUT:
- Model load confirmation with file size
- Test results for each test case (✓ PASS or ✗ FAIL)
- Audio output during tests (untrained = noise-like, but not silence)
- Summary with pass/fail count
- Exit code 0 if all tests pass, 1 if any fail

LIMITATIONS:
- Uses uninitialized weights (random) - output will be noise-like
- Requires nn.ar quark to be compiled and available
- Tests run on Server.local (default scsynth)

SEE ALSO:
- scripts/forest/test_forest_export.py (Python export test)
- sc/test_realtime_ddsp.scd (real-time OSC controller)
*/

(
// ============================================================================
// Configuration
// ============================================================================

var modelPath = "/tmp/opencode/forest-ddsp-export/forest_uninitialized.ts";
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
    "Forest DDSP - nn.ar Model Test".postln;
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
        "  python3 scripts/forest/test_forest_export.py".error;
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
        // NN(path) loads a TorchScript model for inference
        // The model is loaded and ready for .ar() calls in SynthDefs
        model = NN(modelPath);
        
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
    // 4. Test basic forward pass
    // ========================================================================
    
    "Step 4: Testing basic forward pass...".postln;
    
    try {
        // Create a simple synth that uses the model
        // The model expects 4 control channels
        // We'll use Control UGens to provide the input
        
        var synth, controlBus, audioBus;
        var sensorVal = 0.5;
        var touchTime = 0.0;
        var touchRaw = 0.0;
        var noteHz = 0.0;  // 0 = use model's f0_base
        var soundId = 0;   // 0 = canopy
        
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
        // NN.ar expects the model and input
        // The model expects 4 control channels as input
        synth = SynthDef(\forest_test, { |controlBusNum, audioBusNum|
            var controls = In.kr(controlBusNum, nControlChannels);
            var audio;
            
            // nn.ar TorchScript model interface:
            // model.ar(input) where input is a multichannel control signal
            // The model's forward method determines the exact expected format
            audio = model.ar(controls);
            
            Out.ar(audioBusNum, audio);
        }).play(
            server,
            [\controlBusNum, controlBus.index, \audioBusNum, audioBus.index]
        );
        
        0.5.wait;
        
        // Check if synth is running (not freed due to error)
        if (synth.isNil or: { not(synth.isPlaying) }) {
            ~postTest.value("Basic forward pass", false, "Synth failed to start");
        } {
            // Check for audio output (not silence)
            var level = oscillography(server, audioBus, 0.1);
            
            if (level < 0.001) {
                ~postTest.value("Basic forward pass", false, "Output is silent (level=%)".format(level));
            } {
                ~postTest.value("Basic forward pass", true, "Output level: %.3f".format(level));
            };
        };
        
        // Clean up
        synth.free;
        controlBus.free;
        audioBus.free;
        
    } { |err|
        "ERROR: Forward pass test failed: %".format(err).error;
        ~postTest.value("Basic forward pass", false, err.asString);
    };
    
    "".postln;
    
    // ========================================================================
    // 5. Test streaming behavior
    // ========================================================================
    
    "Step 5: Testing streaming behavior...".postln;
    
    try {
        var synth, controlBus, audioBus;
        var testTime = 1.0;
        var nFrames = (testTime * 100).floor;  // 100 Hz control rate
        
        controlBus = Bus.control(server, nControlChannels);
        audioBus = Bus.audio(server, 1);
        
        // Create synth with modulating controls
        synth = SynthDef(\forest_stream, { |controlBusNum, audioBusNum|
            var controls = In.kr(controlBusNum, nControlChannels);
            var audio = model.ar(controls);
            Out.ar(audioBusNum, audio);
        }).play(
            server,
            [\controlBusNum, controlBus.index, \audioBusNum, audioBus.index]
        );
        
        // Stream control values
        nFrames.do { |i|
            var t = i / 100.0;
            var sensor = sin(t * 2 * pi).range(0.2, 0.8);  // Oscillating sensor
            var touchTime = max(0, t - 0.5);  // Touch starts at 0.5s
            var touchRaw = if (t > 0.5) { 1.0 } { 0.0 };
            var noteHz = 0.0;
            
            controlBus.set(sensor, touchTime, touchRaw, noteHz);
            0.01.wait;  // 100 Hz
        };
        
        // Check output
        var level = oscillography(server, audioBus, 0.5);
        
        if (level < 0.001) {
            ~postTest.value("Streaming behavior", false, "Output is silent during streaming");
        } {
            ~postTest.value("Streaming behavior", true, "Continuous output: %.3f".format(level));
        };
        
        synth.free;
        controlBus.free;
        audioBus.free;
        
    } { |err|
        "ERROR: Streaming test failed: %".format(err).error;
        ~postTest.value("Streaming behavior", false, err.asString);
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
        
        var synth1, synth2;
        var controlBus = Bus.control(server, nControlChannels);
        var audioBus1 = Bus.audio(server, 1);
        var audioBus2 = Bus.audio(server, 1);
        
        controlBus.set(0.5, 0.0, 0.0, 0.0);
        
        // Create two synths (simulates reset/reinit)
        // Multiple instances of the same model should coexist
        synth1 = SynthDef(\forest_reset1, { |cb, ab|
            var audio = model.ar(In.kr(cb, nControlChannels));
            Out.ar(ab, audio);
        }).play(server, [\cb, controlBus.index, \ab, audioBus1.index]);
        
        0.2.wait;
        
        synth2 = SynthDef(\forest_reset2, { |cb, ab|
            var audio = model.ar(In.kr(cb, nControlChannels));
            Out.ar(ab, audio);
        }).play(server, [\cb, controlBus.index, \ab, audioBus2.index]);
        
        0.2.wait;
        
        // Both should be running
        var bothRunning = synth1.isPlaying and: { synth2.isPlaying };
        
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
    // Summary
    // ========================================================================
    
    "============================================================".postln;
    "Test Summary".postln;
    "============================================================".postln;
    "Passed: %".format(testsPassed).postln;
    "Failed: %".format(testsFailed).postln;
    "Total:  %".format(testsPassed + testsFailed).postln;
    "".postln;
    
    if (testsFailed == 0) {
        "✓ All tests passed - model is ready for nn.ar integration".postln;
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
