// EXPERIMENTAL ONLY. Runtime sample semantics are uncalibrated; never self-report PASS.
(
var mode, nCycles, duration, modelPath, outDir, port, sr, blockSize, bufSize;
var warmup, jackName, jackServer, server, model, loaded, probeFailed, bus, diskBuf, recorder;
var activeSynth, probePath, progressPath, progressFile, metaPath, metaFile;
var fail, writeMeta, syncLive, fixture, cycleDef, continuousDef, recorderDef;
var startTime;

mode = "FP_STAB_MODE".getenv ? "cycle";
nCycles = ("FP_STAB_CYCLES".getenv ? "200").asInteger;
duration = ("FP_STAB_DURATION".getenv ? "600").asInteger;
modelPath = "FP_STAB_MODEL".getenv ? "";
outDir = "FP_STAB_OUT".getenv ? ".";
port = ("FP_STAB_PORT".getenv ? "57800").asInteger;
sr = ("FP_STAB_SR".getenv ? "48000").asInteger;
blockSize = ("FP_STAB_BLOCKSIZE".getenv ? "256").asInteger;
bufSize = ("FP_STAB_BUFSIZE".getenv ? "1024").asInteger;
warmup = ("FP_STAB_WARMUP".getenv ? "4").asInteger;
jackName = "FP_STAB_JACK_NAME".getenv ? "";
jackServer = "FP_STAB_JACK_SERVER".getenv ? "";
probePath = outDir +/+ "capture.wav";
progressPath = outDir +/+ "progress.txt";
metaPath = outDir +/+ "meta.json";
loaded = false;
probeFailed = false;
activeSynth = nil;
recorder = nil;
diskBuf = nil;
bus = nil;

File.mkdir(outDir);
progressFile = File(progressPath, "w");
progressFile.write("starting\n");
progressFile.flush;

writeMeta = { |ok, message = ""|
    message = message.replace("\"", "'").replace("\n", " ");
    metaFile = File(metaPath, "w");
    metaFile.write("{\"probe_completed\": " ++ (if(ok) {"true"} {"false"}) ++
        ", \"message\": \"" ++ message ++ "\", \"port\": " ++ port ++
        ", \"mode\": \"" ++ mode ++ "\", \"jack_name\": \"" ++ jackName ++
        "\", \"server_pid\": " ++ (if(server.notNil and: {server.pid.notNil}) {
            server.pid.asString
        } {"null"}) ++ "}\n");
    metaFile.close;
};

fail = { |message|
    probeFailed = true;
    ("PROBE_FAIL: " ++ message).postln;
    progressFile.write("FAIL " ++ message ++ "\n");
    progressFile.flush;
    writeMeta.value(false, message);
};
syncLive = {
    if (server.notNil and: { server.serverRunning }) {
        server.sync;
        server.serverRunning
    } {
        false
    }
};

fixture = { |busIndex, markerRate, cycleMode = false|
    var f0kr, senskr, gatekr, markkr, f0a, sensa, gatea, marka, output;
    f0kr = DC.kr(220.0);
    senskr = Line.kr(0.2, 0.9, (duration - 30).max(5));
    gatekr = if(cycleMode) {
        Line.kr(0, 1, 0.2) >= 0.5
    } {
        LFPulse.kr(0.05, 0.5, 0.5)
    };
    markkr = Impulse.kr(markerRate);
    f0a = K2A.ar(f0kr);
    sensa = K2A.ar(senskr);
    gatea = K2A.ar(gatekr);
    marka = K2A.ar(markkr);
    output = NN(\fp, \forward).ar(
        [f0a, sensa, gatea], bufferSize: bufSize, warmup: warmup
    );
    Out.ar(busIndex, [output, f0a, sensa, gatea, marka]);
};

server = Server(\fp_stab, NetAddr("127.0.0.1", port));
server.options.sampleRate = sr;
server.options.blockSize = blockSize;
server.options.device = jackServer ++ ":" ++ jackName;
server.options.numOutputBusChannels = 2;
server.options.numInputBusChannels = 2;
server.options.memSize = 65536;

"JACK_START_SERVER".unsetenv;
if (jackName.isEmpty or: { jackServer.isEmpty } or:
    { "JACK_DEFAULT_SERVER".getenv != jackServer } or:
    { "JACK_NO_START_SERVER".getenv != "1" } or:
    { "JACK_START_SERVER".getenv.notNil } or:
    { "SC_JACK_DEFAULT_INPUTS".getenv != "" } or:
    { "SC_JACK_DEFAULT_OUTPUTS".getenv != "" }) {
    fail.value("unsafe JACK environment before boot");
    progressFile.close;
    1.exit;
} {
server.waitForBoot({
    var loadDeadline;
    fork {
    progressFile.write("booted\n");
    progressFile.flush;
    writeMeta.value(false, "server booted; model load pending");
    if (jackName.isEmpty or: { jackServer.isEmpty }) {
        fail.value("selected JACK server or unique client name missing");
    };
    if (server.sampleRate != sr or: { server.options.blockSize != blockSize }) {
        fail.value("SuperCollider runtime sample rate/block size mismatch");
    };
    if (probeFailed.not) {
        try {
            NN.load(\fp, modelPath, server: server, action: { |m|
                model = m;
                loaded = true;
            });
        } { |error|
            fail.value("NN.load raised: " ++ error.asString);
        };
        loadDeadline = Main.elapsedTime + 60;
        while {
            loaded.not and: { probeFailed.not } and: { server.serverRunning } and:
            { Main.elapsedTime < loadDeadline }
        } {
            0.1.wait;
        };
        if (loaded.not and: { probeFailed.not }) {
            fail.value(if(server.serverRunning) {
                "NN.load action did not complete within 60 seconds"
            } {"scsynth exited during NN.load"});
        };
    };
    if (probeFailed.not) {
        try {
            if (model.isNil or: { model.info.isNil } or:
                { model.info.sampleRate != sr } or:
                { NN(\fp, \forward).numInputs != 3 } or:
                { NN(\fp, \forward).numOutputs != 1 }) {
                fail.value("model info/sample rate/method dimensions are invalid");
            };
        } { |error|
            fail.value("model validation raised: " ++ error.asString);
        };
    };
    if (probeFailed.not) {
        try {
            cycleDef = SynthDef(\fp_stab_cycle, { |busnum|
                var sig;
                sig = fixture.value(busnum, 0, true);
            });
            continuousDef = SynthDef(\fp_stab_continuous, { |busnum|
                var sig;
                sig = fixture.value(busnum, 1 / 60);
            });
            recorderDef = SynthDef(\fp_stab_recorder, { |bufnum, busnum|
                DiskOut.ar(bufnum, In.ar(busnum, 5));
            });
        } { |error|
            fail.value("SynthDef graph construction raised: " ++ error.asString);
        };
    };
    if (probeFailed.not) {
        progressFile.write("model_loaded\n");
        progressFile.flush;
        bus = Bus.audio(server, 5);
        if (bus.isNil or: { bus.server != server } or: { bus.numChannels != 5 } or:
            { bus.index < server.options.firstPrivateBus } or:
            { bus.index + bus.numChannels > server.options.numAudioBusChannels }) {
            fail.value("invalid private capture bus");
        };
    };
    if (probeFailed.not) {
        diskBuf = Buffer.alloc(server, 65536, 5);
        if (syncLive.value.not) { fail.value("scsynth exited during buffer allocation"); };
        if (probeFailed.not) { diskBuf.write(probePath, "wav", "float", 0, 0, true); };
        if (probeFailed.not and: { syncLive.value.not }) {
            fail.value("scsynth exited while opening capture");
        };
        if (probeFailed.not) {
            recorderDef.add;
            cycleDef.add;
            continuousDef.add;
            if (syncLive.value.not) { fail.value("scsynth exited while adding synthdefs"); };
        };
        if (probeFailed.not) {
            recorder = Synth(\fp_stab_recorder,
                [\bufnum, diskBuf.bufnum, \busnum, bus.index], server, \addToTail);
            if (syncLive.value.not) { fail.value("scsynth exited while starting recorder"); };
        };
    };
    if (probeFailed.not) {
        progressFile.write("recording\n");
        progressFile.flush;
        startTime = Main.elapsedTime;
    };

    if (probeFailed.not and: { mode == "cycle" }) {
        nCycles.do { |cycle|
            if (probeFailed.not) {
                if (server.serverRunning.not) {
                    fail.value("scsynth exited during cycle loop");
                } {
                    activeSynth = Synth(\fp_stab_cycle, [\busnum, bus.index], server);
                    1.0.wait;
                    if (server.serverRunning) {
                        activeSynth.free;
                        activeSynth = nil;
                        if (syncLive.value) {
                            progressFile.write("cycle " ++ cycle ++ "\n");
                            progressFile.flush;
                        } {
                            fail.value("scsynth exited while synchronizing cycle");
                        };
                    } {
                        fail.value("scsynth exited during cycle");
                    };
                };
            };
        };
    };
    if (probeFailed.not and: { mode == "continuous" }) {
        if (server.serverRunning) {
            activeSynth = Synth(\fp_stab_continuous, [\busnum, bus.index], server);
            duration.do { |second|
                if (probeFailed.not and: { server.serverRunning }) { 1.0.wait; };
                if ((second % 5) == 4) {
                    progressFile.write("heartbeat elapsed=" ++ (second + 1) ++ "\n");
                    progressFile.flush;
                };
            };
            if (server.serverRunning) {
                activeSynth.free;
                activeSynth = nil;
                if (syncLive.value.not) { fail.value("scsynth exited while closing continuous synth"); };
            } {
                fail.value("scsynth exited during continuous capture");
            };
        } {
            fail.value("scsynth unavailable before continuous capture");
        };
    };
    if (probeFailed.not and: { mode != "cycle" and: { mode != "continuous" } }) {
        fail.value("invalid mode");
    };

    if (probeFailed.not and: { server.serverRunning }) {
        if (activeSynth.notNil) { activeSynth.free; activeSynth = nil; };
        if (recorder.notNil) { recorder.free; recorder = nil; };
        if (syncLive.value.not) { fail.value("scsynth exited during recorder cleanup"); };
        if (probeFailed.not and: { server.serverRunning } and: { diskBuf.notNil }) {
            diskBuf.close;
            if (syncLive.value) {
                diskBuf.free;
                diskBuf = nil;
            } {
                fail.value("scsynth exited while closing capture file");
            };
        };
        if (probeFailed.not and: { server.serverRunning } and: { bus.notNil }) { bus.free; };
    } {
        if (probeFailed.not) { fail.value("server died before orderly capture close"); };
    };
    if (probeFailed.not) {
        writeMeta.value(true, "probe_completed; capture requires external validation");
        progressFile.write("capture_closed wall=" ++ (Main.elapsedTime - startTime) ++ "\n");
        progressFile.flush;
        server.quit;
        1.0.wait;
        progressFile.close;
        "PROBE_CAPTURE_CLOSED".postln;
        0.exit;
    } {
        if (server.notNil and: { server.serverRunning }) { server.quit; };
        progressFile.close;
        1.exit;
    };
    };
}, onFailure: {
    fail.value("scsynth failed to boot");
    progressFile.close;
    1.exit;
});
};
)
