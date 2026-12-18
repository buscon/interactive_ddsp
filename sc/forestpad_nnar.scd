// Experimental ForestPad DDSP player for wired Sentire and nn.ar.
// Start Sentire normally at 48 kHz, select forestPad, and evaluate this block.
// Replace the path with the private forestPad.ts file on this computer.
// Set OMP_NUM_THREADS=1 before starting the audio server.
// Start quietly; the original Sentire sound may also be audible.
// Model inputs are historical [root Hz, raw sensor, gate], not mapped proximity.
// The sensor tap follows Sentire's mouse simulation and physical input. Mouse
// simulation can range from 0 to 2; no clipping or remapping is applied.
// Tested live routing, long-term stability and macOS compatibility are unknown.
(
var path = "/absolute/path/to/forestPad.ts"; // EDIT on your computer
var server = Server.default;
var detection = g.controller.signalFlow.proximityDetection;
var processing = detection.sensorProcessing;
var root = SentireSoundEnvironment.all[\forestPad].instVarAt(\mappingNodes)[\freq];
// Wired Sentire pass-through after the optional simulated input, before clipping.
var sensor = processing.touchDetectionSignal.proxy;
var gate = detection.touchProxy.proxy;

fork {
    NN.load(\forestDDSP, path);
    server.sync;
    ~ddsp = { |amp = 0.1|
        var sig = NN(\forestDDSP, \forward).ar(
            [In.ar(root.bus.index), In.ar(sensor.bus.index), In.ar(gate.bus.index)],
            bufferSize: 1024,
            warmup: 4,
            attributes: [reset: \reset.kr(0)]
        );
        sig = Limiter.ar(Sanitize.ar(sig) * amp, 0.95);
        sig ! 2;
    }.play(server.defaultGroup, addAction: \addToTail);
    "DDSP ForestPad playing; ~ddsp.free to stop".postln;
};
)
