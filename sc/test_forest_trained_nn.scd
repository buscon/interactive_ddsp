/*
Forest DDSP - nn.ar test for the trained model (forest_trained_nnar.ts)

The model must be exported with scripts/forest/export_forest_nn.py (nn~ ABI).
The earlier forest_trained.ts / forest_uninitialized.ts were plain torch.jit.trace
exports: nn.ar loads them with NO methods and sampleRate 0, so they cannot play.

Model ABI (NN(\forest, \forward)): 4 inputs, 1 output, 48 kHz
  0: sensor   0..1   (intensity proxy the model was trained on)
  1: sound_id        0=822797, 1=822812, 2=830641, 3=830645 (4,5 untrained)
  2: note_hz         0 = base f0 (110 Hz, as in training)
  3: reset           > 0.5 resets GRU/phase/reverb state (send one-block pulses)

Model path (first that is set wins):
  ~forestModelPath, env FOREST_NN_MODEL, or ../forest_trained_nnar.ts next to this sc/ folder.

Run:
  IDE:       open this file, Cmd/Ctrl+A, Cmd/Ctrl+Enter (stays running; ~forestPlay to listen)
  headless:  OMP_NUM_THREADS=1 FOREST_NN_EXIT=1 sclang sc/test_forest_trained_nn.scd
             (exit code 0 = all tests passed, 1 = failure)

Launch scsynth with OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 to avoid OpenMP thread thrashing.
*/
(
var s, modelPath, scriptDir, exitWhenDone, bufferSize, results, check, measure;

s = Server.default;
exitWhenDone = "FOREST_NN_EXIT".getenv.notNil;
bufferSize = 0;   // sync; needs server blockSize (64) <= model minBufferSize (64)
results = List.new;

scriptDir = thisProcess.nowExecutingPath !? { |p| p.dirname };
modelPath = ~forestModelPath
    ?? { "FOREST_NN_MODEL".getenv }
    ?? { scriptDir !? { |d| (d +/+ "../forest_trained_nnar.ts").standardizePath } };

check = { |name, ok, detail = ""|
    results.add([name, ok]);
    "% %: %".format(if(ok) { "PASS" } { "FAIL" }, name, detail).postln;
    ok
};

// Play the model with a constant sensor value for `dur` seconds and report
// RMS (dBFS) of the raw model output and whether any non-finite sample occurred.
// Measurement runs on the server: SendReply -> OSCFunc (Bus.get can't read audio).
measure = { |sensor = 0.5, soundId = 0, dur = 1.5|
    var rmsVals = List.new, bad = 0, synth, osc;
    osc = OSCFunc({ |msg|
        rmsVals.add(msg[3]);
        bad = max(bad, msg[4]);
    }, '/forestLvl', s.addr);
    synth = {
        var sig, resetTrig;
        resetTrig = Trig1.kr(Impulse.kr(0), ControlDur.ir);   // one-block reset pulse at start
        sig = NN(\forest, \forward).ar(
            [K2A.ar(sensor), DC.ar(soundId), DC.ar(0), K2A.ar(resetTrig)],
            bufferSize: bufferSize
        );
        SendReply.kr(Impulse.kr(10), '/forestLvl',
            [RunningSum.rms(sig, 4800), CheckBadValues.ar(sig, 0, 0)]);
        Silent.ar;   // tests are silent; use ~forestPlay to listen
    }.play(s);
    dur.wait;
    synth.free;
    osc.free;
    s.sync;
    // skip the first 0.3 s (reset + RMS window fill)
    rmsVals = rmsVals.drop(3);
    (rms: if(rmsVals.isEmpty) { 0 } { rmsVals.mean }, bad: bad, n: rmsVals.size)
};

// Listening SynthDef \forestNN, added after NN.load (the def needs the loaded model).
// Output is ~ -60 dBFS raw (training audio was not gain-normalised): default +36 dB.
~forestAddDef = {
    SynthDef(\forestNN, { |out = 0, sensor = 0.3, soundId = 0, gainDb = 36, t_reset = 0, amp = 1|
        var sig, resetTrig;
        resetTrig = Trig1.kr(t_reset + Impulse.kr(0), ControlDur.ir);
        sig = NN(\forest, \forward).ar(
            [K2A.ar(sensor.lag(0.05)), DC.ar(soundId), DC.ar(0), K2A.ar(resetTrig)],
            bufferSize: bufferSize
        );
        sig = Sanitize.ar(sig, 0.0);
        sig = LeakDC.ar(sig) * gainDb.dbamp * amp;
        sig = Limiter.ar(sig, 0.85, 0.01);
        Out.ar(out, sig ! 2);
    }).add;
};

// Listening helper, callable directly from the IDE (no Routine needed):
// x = ~forestPlay.(sensor, soundId, gainDb);  x.set(\sensor, 0.8);  x.free;
~forestPlay = { |sensor = 0.3, soundId = 0, gainDb = 36|
    Synth(\forestNN, [\sensor, sensor, \soundId, soundId, \gainDb, gainDb]);
};

s.options.sampleRate = 48000;

s.waitForBoot {
    var model, fwd, lvl, lo, hi, failed;

    "\n=== Forest DDSP nn.ar test ===".postln;

    // 1. model file
    if (check.("model path set", modelPath.notNil, modelPath.asString).not
        or: { check.("model file exists", File.exists(modelPath), modelPath).not }) {
        "Set ~forestModelPath = \"/abs/path/forest_trained_nnar.ts\" and re-run.".error;
        if (exitWhenDone) { 1.exit };
    } {
        check.("model file size", File.fileSize(modelPath) > 1e6,
            "% MB".format((File.fileSize(modelPath) / 1e6).round(0.1)));

        // 2. load (NN.load waits inside this Routine)
        NN.load(\forest, modelPath);
        model = NN(\forest);
        model.describe;
        if (model.method(\forward).notNil) { ~forestAddDef.value; s.sync };

        // 3. ABI checks
        fwd = model.method(\forward);
        check.("has forward method", fwd.notNil,
            "methods: %".format(model.methods.collect(_.name)));
        if (fwd.notNil) {
            check.("forward: 4 in / 1 out", fwd.numInputs == 4 and: { fwd.numOutputs == 1 },
                "% in / % out".format(fwd.numInputs, fwd.numOutputs));
            check.("model sampleRate == server", model.info.sampleRate == s.sampleRate,
                "% vs %".format(model.info.sampleRate, s.sampleRate));
            check.("sync bufferSize ok", s.options.blockSize <= model.minBufferSize,
                "blockSize % <= minBufferSize %".format(s.options.blockSize, model.minBufferSize));

            // 4. audio: non-silent and finite at a mid sensor value
            lvl = measure.(0.5, 0);
            check.("audio finite (no NaN/inf)", lvl[\bad] == 0, "CheckBadValues max %".format(lvl[\bad]));
            check.("audio non-silent", lvl[\rms] > 1e-6,
                "RMS % dBFS over % readings".format(lvl[\rms].ampdb.round(0.1), lvl[\n]));

            // 5. sensor control changes the output level
            lo = measure.(0.0, 0);
            hi = measure.(0.6, 0);
            check.("sensor changes level", (hi[\rms].ampdb - lo[\rms].ampdb).abs > 1.0,
                "sensor 0.0: % dBFS, 0.6: % dBFS".format(
                    lo[\rms].ampdb.round(0.1), hi[\rms].ampdb.round(0.1)));

            // 6. every trained sound id plays
            4.do { |id|
                var r = measure.(0.3, id, 1.0);
                check.("sound_id % plays".format(id), r[\rms] > 1e-6 and: { r[\bad] == 0 },
                    "RMS % dBFS".format(r[\rms].ampdb.round(0.1)));
            };
        };

        failed = results.count { |r| r[1].not };
        "\n=== % / % passed ===".format(results.size - failed, results.size).postln;
        if (exitWhenDone) {
            s.quit;
            if (failed == 0) { 0.exit } { 1.exit };
        } {
            "Listen: x = ~forestPlay.(0.3, 0, 36);  x.set(\\sensor, 0.8);  x.free;".postln;
        };
    };
};
)
