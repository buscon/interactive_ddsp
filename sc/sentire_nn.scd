/*
Sentire NN DDSP SoundEnvironment Integration (Task 2)

Registers selectable SentireSoundEnvironment instances backed by a single
SuperCollider nn.ar TorchScript SensorDDSP model (exported by
scripts/export_sentire_nn.py), so users can select and play the NN model
directly inside a running Sentire session (GUI or headless).

Registered SentireSoundEnvironments (5 trained sounds in stageB_v8c_b):
  - \nnCanopy             (sound_id = 0, baseFreq = 110 Hz)
  - \nnForestPad          (sound_id = 1, baseFreq = 210 Hz)
  - \nnHarmonicSwarm      (sound_id = 2, baseFreq = 100 Hz)
  - \nnModularPercussions (sound_id = 3, baseFreq = 200 Hz)
  - \nnMossAndMist        (sound_id = 4, baseFreq = 110 Hz)

Prerequisites BEFORE booting scsynth / Sentire:
  1. Export the TorchScript (.ts) model (not committed to git), e.g.:
       python3 scripts/export_sentire_nn.py \
         --run /home/marcello/Documents/interactive_ddsp/runs/bakeoff_ddsp_poc/stageB_v8c_b \
         --ckpt state_final.pth \
         --output /tmp/opencode/sentire_v8c_b.ts
  2. Launch SuperCollider / Sentire with OMP_NUM_THREADS=1 (and MKL_NUM_THREADS=1)
     so libtorch does not thrash OpenMP threads on small 1x512 matmuls:
       OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 pw-jack scide
  3. Boot Sentire (~/sentire/main.scd or ~/sentire/main-headless.scd) at 48 kHz.

Usage in a running Sentire session:
  ~sentireNNModelPath = "/tmp/opencode/sentire_v8c_b.ts";
  "/path/to/interactive_ddsp/sc/sentire_nn.scd".load;
  // Then pick \nnCanopy .. \nnMossAndMist in the Sentire GUI dropdown, or:
  //   g.controller.soundEnvironmentSelector.selected = \nnCanopy;

Optional configuration overrides before loading (via ~sentireNNConfig):
  ~sentireNNConfig = (
      modelPath: "/tmp/opencode/sentire_v8c_b.ts", // or set ~sentireNNModelPath / env SENTIRE_NN_MODEL_PATH
      modelKey: \sentireNN,                        // NN registry key
      bufferSize: 0,                               // 0 = sync (recommended at blockSize<=64); or >= driverBlockSize (e.g. 1024)
      gain: 0.85,                                  // post-model gain before Limiter(0.85)
      useNote: 1,                                  // 1 = pass Sentire touch-driven scale note to note_hz, 0 = model f0_base
      expectedTouchThreshold: 0.98,                // must match exported model --touch-threshold
      onReady: { |nnState| "NN ready!".postln }    // optional callback after NN.load & registration
  );
*/

(
var cfg = (~sentireNNConfig ? ()).copy;
var server = cfg[\server] ? Server.default;
var modelPath = cfg[\modelPath] ?? { ~sentireNNModelPath } ?? { "SENTIRE_NN_MODEL_PATH".getenv };
var modelKey = (cfg[\modelKey] ? \sentireNN).asSymbol;
var bufferSize = cfg[\bufferSize] ? 0;
var defaultGain = (cfg[\gain] ? 0.85).asFloat;
var defaultUseNote = (cfg[\useNote] ? 1).asFloat;
var expectedTouchThreshold = (cfg[\expectedTouchThreshold] ? 0.98).asFloat;
var onReady = cfg[\onReady];
var ompThreads = "OMP_NUM_THREADS".getenv;
var soundSpecs;

// --- 1. Pre-flight environment & sensor-profile validation ---
if (server.serverRunning.not) {
	Error("sentire_nn.scd: SuperCollider server '%' is not running. Boot Sentire first.".format(server.name)).throw;
};

if (modelPath.isNil or: { modelPath.isKindOf(String).not } or: { modelPath.isEmpty }) {
	Error(
		"sentire_nn.scd: No model path configured. Set ~sentireNNModelPath, "
		"~sentireNNConfig[\\modelPath], or env SENTIRE_NN_MODEL_PATH to an exported .ts file."
	).throw;
};
modelPath = modelPath.standardizePath;
if (File.exists(modelPath).not) {
	Error("sentire_nn.scd: TorchScript model file not found at '%'.".format(modelPath)).throw;
};

if (server.sampleRate != 48000) {
	Error(
		"sentire_nn.scd: SentireNN requires 48000 Hz sampleRate, got % Hz."
		.format(server.sampleRate)
	).throw;
};

if (ompThreads != "1") {
	"sentire_nn.scd: WARNING: OMP_NUM_THREADS is '%' (expected '1'). Launch scsynth/scide with OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 to avoid OpenMP thread thrashing (~38 ms p95 vs ~0.6 ms).".format(ompThreads).warn;
};

if (bufferSize > 0 and: { bufferSize < 1024 }) {
	"sentire_nn.scd: WARNING: async bufferSize=% can underrun/output silence when JACK/PipeWire driver block size is 1024. Use bufferSize: 0 (sync, default) or bufferSize >= driver block size (e.g. 1024).".format(bufferSize).warn;
};

// Inspect active Sentire config if present (wired vs wireless & touch threshold check)
if (g.notNil and: { g.config.notNil }) {
	var proxMode = g.config[\proximitySensor];
	var audioIf = try { g.config.audioInterface } { nil };
	var touchThresh = if (audioIf.notNil) { audioIf[\thresholdTouch] } { nil };

	if (proxMode == \wireless) {
		"sentire_nn.scd: WARNING: Sentire is configured for wireless proximity (proximitySensor = \\wireless). Wireless uses a separate touchAverage channel and thresholdTouch=% (typically 0.85), whereas the exported SensorDDSP model triggers touch internally on raw proximity >= %. Wireless touch behaviour is NOT validated; wired mode (u192/p68c, thresholdTouch = 0.98) is the validated profile.".format(touchThresh, expectedTouchThreshold).warn;
	};

	if (touchThresh.notNil and: { (touchThresh - expectedTouchThreshold).abs > 0.005 }) {
		"sentire_nn.scd: WARNING: Sentire thresholdTouch (%) differs from exported model touch_threshold (%). Model touch timer and Sentire note-trigger threshold will not align unless re-exported with matching --touch-threshold.".format(touchThresh, expectedTouchThreshold).warn;
	};
};

// Sound definitions matching stageB_v8c_b checkpoint order (5 sounds) and Sentire scales
soundSpecs = [
	(key: \nnCanopy,             soundId: 0, baseFreq: 110.0, scale: Scale.minorPentatonic, label: "01_canopy"),
	(key: \nnForestPad,          soundId: 1, baseFreq: 210.0, scale: Scale.minorPentatonic, label: "02_forestPad"),
	(key: \nnHarmonicSwarm,      soundId: 2, baseFreq: 100.0, scale: Scale.minorPentatonic, label: "03_harmonicSwarm"),
	(key: \nnModularPercussions, soundId: 3, baseFreq: 200.0, scale: Scale.minorPentatonic, label: "04_modularPercussions"),
	(key: \nnMossAndMist,        soundId: 4, baseFreq: 110.0, scale: Scale.minorPentatonic, label: "05_moss_and_mist"),
];

~sentireNN = (
	modelKey: modelKey,
	modelPath: modelPath,
	bufferSize: bufferSize,
	gain: defaultGain,
	useNote: defaultUseNote,
	expectedTouchThreshold: expectedTouchThreshold,
	soundSpecs: soundSpecs,
	environments: IdentityDictionary.new,
	ready: false,
	model: nil
);

// Helper to pulse reset on the currently active NN environment (never held)
~sentireNN[\reset] = {
	var activeEnv = if (g.notNil and: { g.controller.notNil } and: { g.controller.signalFlow.notNil }) {
		g.controller.signalFlow.soundEnvironment
	} { nil };
	if (activeEnv.notNil and: { ~sentireNN[\environments].includesKey(activeEnv.key) }) {
		activeEnv.prGetProxies[0].set(\t_reset, 1);
		"sentire_nn: pulsed \\t_reset on %".format(activeEnv.key).postln;
	} {
		~sentireNN[\environments].values.do { |env|
			env.prGetProxies[0].set(\t_reset, 1);
		};
		"sentire_nn: pulsed \\t_reset on all registered NN environments".postln;
	};
};

~sentireNN[\setGain] = { |val = 0.85|
	~sentireNN[\gain] = val.asFloat.clip(0.0, 2.0);
	~sentireNN[\environments].values.do { |env|
		env.prGetProxies[0].set(\nnGain, ~sentireNN[\gain]);
	};
};

~sentireNN[\setUseNote] = { |flag = 1|
	~sentireNN[\useNote] = if (flag.asBoolean) { 1.0 } { 0.0 };
	~sentireNN[\environments].values.do { |env|
		env.prGetProxies[0].set(\useNote, ~sentireNN[\useNote]);
	};
};

~sentireNN[\select] = { |envKey = \nnCanopy|
	if (g.notNil and: { g.controller.notNil }) {
		g.controller.soundEnvironmentSelector.selected = envKey.asSymbol;
	} {
		Error("sentire_nn: g.controller is not initialized; cannot select '%'.".format(envKey)).throw;
	};
};

// --- 2. Load TorchScript model via NN.load BEFORE constructing any SentireSoundEnvironment ---
("sentire_nn: loading TorchScript model '" ++ modelPath ++ "' as NN(\\" ++ modelKey ++ ")...").postln;

NN.load(modelKey, modelPath, server: server, action: { |loadedModel|
	var fwdMethod = loadedModel.method(\forward);

	if (fwdMethod.isNil) {
		Error("sentire_nn: loaded NNModel '%' has no \\forward method.".format(modelKey)).throw;
	};
	if (loadedModel.info.sampleRate != 48000) {
		Error("sentire_nn: model sampleRate is % Hz, expected 48000 Hz.".format(loadedModel.info.sampleRate)).throw;
	};
	if (fwdMethod.numInputs != 4 or: { fwdMethod.numOutputs != 1 }) {
		Error("sentire_nn: expected \\forward with 4 ins / 1 out, got % ins / % outs.".format(
			fwdMethod.numInputs, fwdMethod.numOutputs
		)).throw;
	};
	if (bufferSize == 0 and: { server.options.blockSize > loadedModel.info.minBufferSize }) {
		Error("sentire_nn: sync bufferSize: 0 requires server blockSize (%) <= model minBufferSize (%).".format(
			server.options.blockSize, loadedModel.info.minBufferSize
		)).throw;
	};

	~sentireNN[\model] = loadedModel;

	// Register one SentireSoundEnvironment per trained sound.
	// - touchSource is nil so Sentire never spawns 5 parallel voice copies of the NN model.
	// - Only one SentireSoundEnvironment runs at a time in SentireSignalFlow -> strictly one NN UGen instance.
	soundSpecs.do { |spec|
		var envKey = spec[\key];
		var sid = spec[\soundId].asFloat;
		var baseFreq = spec[\baseFreq].asFloat;
		var scaleFreqs = spec[\scale].degrees.collect { |deg| baseFreq * (2 ** (deg / 12)) };
		var envObj;

		envObj = SentireSoundEnvironment(
			envKey,
			source: {
				// Raw linear 0..1 proximity passed via SentireEnvelope([0, 1], \lin)
				var proximity = \proximity.ar(0).clip(0.0, 1.0);
				// Musical note selected on Sentire touch transitions (or baseFreq before first touch)
				var noteFreq = \freq.ar(baseFreq);
				var useNote = \useNote.kr(defaultUseNote);
				var noteHzSig = Select.ar(useNote > 0.5, [DC.ar(0.0), noteFreq]);
				var soundIdSig = DC.ar(sid);
				// One-block reset pulse on synth start or manual \t_reset trigger (never held)
				var resetTrig = Trig1.kr(\t_reset.tr(0) + Impulse.kr(0), ControlDur.ir);
				var resetSig = K2A.ar(resetTrig);
				var mono;

				mono = NN(modelKey, \forward).ar(
					[proximity, soundIdSig, noteHzSig, resetSig],
					bufferSize: bufferSize
				);

				// Output safety chain: sanitize non-finite values, remove DC, gain, limit, mono->stereo
				mono = Sanitize.ar(mono, 0.0);
				mono = LeakDC.ar(mono);
				mono = mono * \nnGain.kr(defaultGain).clip(0.0, 2.0);
				mono = Limiter.ar(mono, 0.85, 0.01);
				Pan2.ar(mono, 0.0);
			},
			touchSource: nil,
			mapping: (
				// Identity linear envelope so SentireSoundEnvironment.<<> connects raw proximityDetection (0..1)
				proximity: SentireEnvelope([0, 1], \lin, server: server),
				// Function mapping receives \touch from proximityDetection.touch; preserves Sentire scale notes
				freq: {
					var f = Demand.ar(
						\touch.ar(0),
						0,
						Dseq([
							Dxrand(scaleFreqs, 3),
							Dstutter(Drand([1, 2, 3], 1), Drand(scaleFreqs, 1))
						], inf)
					);
					Select.ar(f > 1.0, [K2A.ar(scaleFreqs[0]), f]);
				}
			),
			server: server,
			numChannels: 2
		);

		~sentireNN[\environments][envKey] = envObj;
	};

	~sentireNN[\ready] = true;
	"sentire_nn: registered % SentireSoundEnvironments: % (bufferSize: %, gain: %)".format(
		soundSpecs.size,
		soundSpecs.collect(_[\key]),
		bufferSize,
		defaultGain
	).postln;

	if (onReady.notNil) {
		onReady.value(~sentireNN);
	};
});

~sentireNN;
)
