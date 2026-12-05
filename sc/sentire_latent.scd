/*
Sentire live RAVE latent-space adaptation (not the paper's offline reproduction).

The paper maps standardized dataset trajectories to PCA-ranked latent channels.
Here, live proximity/touch are mapped to the first four decoder inputs instead;
remaining decoder channels are zero-padded. No author code or weights are bundled.

Configure before loading:
  ~sentireLatentConfig = (
    modelPath: "/path/to/nn.ar-compatible-rave.ts",
    allowSampleRateMismatch: false, // opt in to pitch/speed mismatch
    idleGate: true,                 // z=0 may decode to audible audio
    gain: 0.15,                     // clipped to [0, 0.5]
    latentHopSamples: 2048,          // required: decoder frame hop; nn.ar ABI omits this
    driverBlockSize: 1024,           // conservative JACK/PipeWire default; set for your driver
    bufferSize: nil                  // default max(model minimum, driverBlockSize)
  );
  "/path/to/sc/sentire_latent.scd".load;

Select \latentContinuous or \latentInstance from Sentire's environment selector.
*/

(
var cfg = (~sentireLatentConfig ? ()).copy;
var server = cfg[\server] ? Server.default;
var path = cfg[\modelPath] ?? { ~sentireLatentModelPath } ?? { "SENTIRE_LATENT_MODEL_PATH".getenv };
var key = (cfg[\modelKey] ? \sentireLatentRave).asSymbol;
var gain = (cfg[\gain] ? 0.15).asFloat.clip(0.0, 0.5);
var gateEnabled = cfg[\idleGate] ?? { true };
var zScale = (cfg[\zScale] ? 2.0).asFloat.clip(0.0, 3.0);
var allowMismatch = cfg[\allowSampleRateMismatch] ? false;
var latentHopSamples = cfg[\latentHopSamples];
var driverBlockSize = (cfg[\driverBlockSize] ? 1024).asInteger;
var onReady = cfg[\onReady];

if (server.serverRunning.not) {
	Error("sentire_latent: start Sentire and its audio server before loading this file.").throw;
};
if (path.isNil or: { path.isKindOf(String).not } or: { path.isEmpty }) {
	Error("sentire_latent: set modelPath or SENTIRE_LATENT_MODEL_PATH to an nn.ar TorchScript model.").throw;
};
path = path.standardizePath;
if (File.exists(path).not) {
	Error("sentire_latent: model file not found: %".format(path)).throw;
};

~sentireLatent = (
	ready: false, model: nil, environments: IdentityDictionary.new,
	modelPath: path, modelKey: key, gain: gain, idleGate: gateEnabled
);
~sentireLatent[\setGain] = { |value = 0.15|
	var safe = value.asFloat.clip(0.0, 0.5);
	~sentireLatent[\gain] = safe;
	~sentireLatent[\environments].values.do { |env| env.prGetProxies[0].set(\latentGain, safe) };
	safe
};
~sentireLatent[\select] = { |envKey = \latentContinuous|
	if (g.notNil and: { g.controller.notNil }) {
		g.controller.soundEnvironmentSelector.selected = envKey.asSymbol;
	} {
		Error("sentire_latent: Sentire controller is not initialized.").throw;
	}
};

NN.load(key, path, server: server, action: { |model|
	var decode = model.method(\decode);
	var nInputs, nOutputs, modelRate, minSize, bufferSize, specs;

	if (decode.isNil) {
		Error("sentire_latent: model has no \\decode method.").throw;
	};
	nInputs = decode.numInputs;
	nOutputs = decode.numOutputs;
	modelRate = model.info.sampleRate;
	minSize = model.info.minBufferSize.max(1);
	// NNModelMethod exposes only input/output counts in the installed nn.ar ABI.
	// Neither minBufferSize nor server blockSize is a decoder frame hop. Require
	// an explicit model-validated hop when that metadata is unavailable.
	if (latentHopSamples.isNil and: { model.info.respondsTo(\latentHopSamples) }) {
		latentHopSamples = model.info.perform(\latentHopSamples);
	};
	if (latentHopSamples.isNil or: { latentHopSamples.asInteger <= 0 }) {
		Error("sentire_latent: decoder frame hop is not present in NN metadata. Set latentHopSamples to the model's validated input hop (e.g. 2048 only for models verified to use it).").throw;
	};
	latentHopSamples = latentHopSamples.asInteger;
	if (driverBlockSize <= 0) {
		Error("sentire_latent: driverBlockSize must be a positive configured estimate.").throw;
	};
	if (nInputs < 1 or: { nOutputs < 1 }) {
		Error("sentire_latent: invalid decode dimensions % inputs / % outputs.".format(nInputs, nOutputs)).throw;
	};
	if (modelRate > 0 and: { modelRate != server.sampleRate }) {
		if (allowMismatch.not) {
			"sentire_latent: sample-rate mismatch (% Hz model, % Hz server). Set allowSampleRateMismatch: true to opt in; playback pitch/speed will differ.".format(modelRate, server.sampleRate).warn;
			Error("sentire_latent: mismatch requires explicit opt-in.").throw;
		} {
			"sentire_latent: OPTED IN to sample-rate mismatch (% Hz model vs % Hz server); pitch/speed shift is expected.".format(modelRate, server.sampleRate).warn;
		};
	};

	// nn.ar metadata does not expose the driver callback size; driverBlockSize is
	// an explicit estimate, not server.options.blockSize (the SC control block).
	bufferSize = cfg[\bufferSize] ? minSize.max(driverBlockSize);
	bufferSize = bufferSize.asInteger;
	if (bufferSize == 0) {
		"sentire_latent: bufferSize=0 is synchronous and may block the audio thread; RAVE decode can exceed a control-block deadline.".warn;
	};
	if (bufferSize > 0 and: { bufferSize < minSize }) {
		Error("sentire_latent: bufferSize % is below model minBufferSize %.".format(bufferSize, minSize)).throw;
	};
	if (bufferSize > 0 and: { bufferSize < driverBlockSize }) {
		"sentire_latent: bufferSize % is below configured driverBlockSize %; async decode may underrun or emit silence.".format(bufferSize, driverBlockSize).warn;
	};
	if ("OMP_NUM_THREADS".getenv != "1") {
		"sentire_latent: set OMP_NUM_THREADS=1 (and MKL_NUM_THREADS=1) for predictable inference cost.".warn;
	};
	if (nInputs < 4) {
		"sentire_latent: decoder has only % inputs; live control dims beyond this are omitted.".format(nInputs).warn;
	};
	if (nOutputs != 1) {
		"sentire_latent: decoder has % outputs; only output channel 0 is used.".format(nOutputs).warn;
	};
	if (g.notNil and: { g.config.notNil }) {
		var proximityMode = g.config[\proximitySensor];
		var audioInterface = g.config.audioInterface;
		var touchThreshold = if (audioInterface.notNil) { audioInterface[\thresholdTouch] } { nil };
		if (proximityMode == \wireless) {
			"sentire_latent: wireless profile uses a separate touch average (thresholdTouch=%); this live latent mapping is calibrated for wired raw proximity and wireless behavior is unvalidated.".format(touchThreshold).warn;
		};
	};

	~sentireLatent[\model] = model;
	~sentireLatent[\latentHopSamples] = latentHopSamples;
	~sentireLatent[\driverBlockSize] = driverBlockSize;
	~sentireLatent[\bufferSize] = bufferSize;
	// Proximity increases flip speed: step = max(1, round(maxSteps * (1-prox))).
	// Phasor rate is cycles/sample: a [0,2) wrap yields one polarity toggle per
	// step*hop samples, i.e. at model frame rate / step.
	~sentireLatent[\instancePolarity] = { |proximity, hop, maxSteps|
		var step = ((1 - Sanitize.ar(proximity, 0).clip(0, 1)) * maxSteps).round.max(1);
		var phase = Phasor.ar(0, 1 / (step * hop), 0, 2);
		Select.ar(phase < 1, [DC.ar(-1), DC.ar(1)])
	};
	specs = [\latentContinuous, \latentInstance];
	specs.do { |envKey|
		var env = SentireSoundEnvironment(
			envKey,
			source: {
				// Sentire's wired proximity NodeChain emits two audio channels
				// (the normalized sensor value is channel 0; channel 1 may be zero).
				// Select one channel before building the NN input array, otherwise
				// multichannel expansion creates accidental decoder batches.
				var rawProximity = Sanitize.ar(\proximity.ar(0), 0);
				var prox = Select.ar(0, rawProximity.asArray).clip(0, 1).lag(0.08);
				var touch = Sanitize.ar(\touch.ar(0), 0).clip(0, 1).lag(0.05);
				var velocity = Slope.ar(prox).clip(-2, 2);
				var polarity = if (envKey == \latentInstance) {
					~sentireLatent[\instancePolarity].value(prox, latentHopSamples, 10)
				} { DC.ar(1) };
				var controls = [
					(prox * 2 - 1) * zScale * polarity,
					velocity * polarity,
					touch * zScale,
					DC.ar(0)
				];
				var inputs, decoded, gate;
				controls = controls.collect { |sig| Sanitize.ar(sig, 0).clip(-3, 3) };
				inputs = Array.fill(nInputs, { |i| if (i < controls.size) { controls[i] } { DC.ar(0) } });
				decoded = NN(key, \decode).ar(inputs, bufferSize: bufferSize);
				// MultiOutUGen outputs can be nested arrays in SynthDef graph
				// construction. Flatten first; otherwise Pan2 receives a multichannel
				// array, creating nested stereo outputs that NodeProxy wraps/silences.
				decoded = Sanitize.ar(decoded.asArray.flat[0], 0);
				decoded = LeakDC.ar(decoded);
				gate = if (gateEnabled) { prox.max(touch).linlin(0.02, 0.12, 0, 1).clip(0, 1).lag(0.08) } { DC.ar(1) };
				decoded = Limiter.ar((decoded * \latentGain.kr(gain).clip(0, 0.5) * gate).clip2(0.85), 0.85, 0.01);
				Pan2.ar(decoded, 0)
			},
			touchSource: nil,
			mapping: (
				proximity: SentireEnvelope([0, 1], \lin, server: server),
				touch: { \touch.ar(0).clip(0, 1) }
			),
			server: server,
			numChannels: 2
		);
		~sentireLatent[\environments][envKey] = env;
	};
	// SentireEnvelope.asNodeProxy initializes its mapping source in a fork.
	// Do not signal ready until those asynchronously-created mapping nodes have
	// had a scheduling turn and their server graph changes are acknowledged.
	server.sync;
	0.1.wait;
	server.sync;
	// If registration happens while Sentire's selector is already running,
	// NodeChain replacement can race an asynchronously-created SentireEnvelope
	// proxy. Re-apply the current proximity-detection route once both mapping
	// graphs exist; this is idempotent and avoids relying on a later reselection.
	if (g.notNil and: { g.controller.notNil } and: { g.controller.signalFlow.notNil }) {
		var detector = g.controller.signalFlow.proximityDetection;
		~sentireLatent[\environments].values.do { |environment| environment.set(\in, detector) };
		server.sync;
	};
	~sentireLatent[\ready] = true;
	"sentire_latent: registered %; decode % in / % out, model rate % Hz, minBufferSize %, latentHopSamples %, configured driverBlockSize %, bufferSize %.".format(specs, nInputs, nOutputs, modelRate, minSize, latentHopSamples, driverBlockSize, bufferSize).postln;
	if (onReady.notNil) { onReady.value(~sentireLatent) };
});

~sentireLatent
)
