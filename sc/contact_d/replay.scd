// Drive the model from the recorded controls of one take, then exit.
//   CONTACT_D_MODEL     exported .ts
//   CONTACT_D_CONTROLS  float WAV, channels proximity/valid/gong, one frame per 10 ms
//                       (written by render_selection.py)
//   CONTACT_D_RECORD    result: float WAV [model, proximity, valid, gong]
//   CONTACT_D_MODE      live (default: real-time server, also audible) or nrt
//   CONTACT_D_BUFFER    nn.ar buffer size, default 512
//   CONTACT_D_PORT      scsynth UDP port, default 57110
(
var lib = "contact_d.scd".resolveRelative.load;
var env = { |key, default| ("CONTACT_D_" ++ key).getenv ? default };
var path = env.("MODEL"), controls = env.("CONTROLS"), record = env.("RECORD");
var bufferSize = env.("BUFFER", "512").asInteger;
var delay = 3.0;  // loading and warming up the model must fit in here
var frames = SoundFile.use(controls) { |f| f.numFrames };
var tail = 0.1;
var s, info, score;

if(env.("MODE", "live") == "nrt") {
    // Offline there is no server to ask, so describe the exported model here.
    info = PathName.tmp +/+ "contact_d_%.yaml".format(UniqueID.next + 1000000.rand);
    File.use(info, "w") { |f|
        f.write(("- idx: 0\n  modelPath: %\n  minBufferSize: 1\n  sampleRate: 48000\n  methods:\n"
            "    - name: forward\n      inDim: 3\n      inRatio: 1\n      outDim: 1\n      outRatio: 1\n"
            "  attributes:\n    - reset\n").format(path));
    };
    s = Server(\contactDNRT, options: ServerOptions().sampleRate_(48000)
        .numInputBusChannels_(0).numOutputBusChannels_(4).memSize_(65536));
    Environment[\nn_nrt -> NNNRTEnv()].use {
        var model;
        NN.prReadInfoFile(info);
        model = NNModel.fromInfo(NN.prGetCachedInfo(path), 0);
        NN.prPutModel(\contactD, model);
        score = Score([
            [0.0, model.loadMsg],
            [0.0, ['/b_allocRead', 0, controls]],
            [0.0, ['/d_recv', lib[\replayDef].(bufferSize, true).asBytes]],
            [0.0, ['/s_new', \contactDReplay, 1000, 0, 0, \controls, 0]],
            [(frames / 100) + tail, [\c_set, 0, 0]]
        ]);
    };
    File.delete(info);
    score.recordNRT(outputFilePath: record, sampleRate: 48000, headerFormat: "WAV",
        sampleFormat: "float", options: s.options,
        action: { "REPLAY_DONE nrt".postln; 0.exit });
} {
    s = Server(\contactDReplay, NetAddr("127.0.0.1", env.("PORT", "57110").asInteger));
    s.options.sampleRate = 48000;
    s.options.numInputBusChannels = 0;
    s.waitForBoot {
        var input, output, cpu = List[], seconds = delay + (frames / 100) + tail;
        lib[\load].(s, path);
        input = Buffer.read(s, controls);
        output = Buffer.alloc(s, (seconds * 48000).asInteger, 4);
        lib[\replayDef].(bufferSize).send(s);
        s.sync;
        "REPLAY_START".postln;
        Synth(\contactDReplay, [\controls, input, \record, output, \delay, delay], s);
        (seconds + 0.2 * 5).ceil.asInteger.do { 0.2.wait; cpu.add([s.avgCPU, s.peakCPU]) };
        "SERVER_CPU mean % peak %".format(cpu.flop[0].mean, cpu.flop[1].maxItem).postln;
        output.write(record, "wav", "float");
        s.sync;
        "REPLAY_DONE live".postln;
        s.quit;
        0.5.wait;
        0.exit;
    };
};
)
