/*
Standalone Seawaves RAVE listening patch — NO Sentire dependency.

Plays the Task-4 RAVE pilot model (v2 causal, 48 kHz, streaming .ts) as a
standalone SuperCollider synth. The single control `u` (0..1) sweeps latent
dimension 0 between the train-only 5th/95th percentiles; latent dims 1..3 are
fixed at the train-only mean (calibration from training run
pilot_20261205_162106, control/control_metadata.json — EigenScape Beach
train recordings 1,2,3,4,5,7).

Model file is NOT in git. Default path (Mac):
  ~/Documents/Bamberg/interactive_ddsp/models/step_15000_streaming.ts
Override with the SEAWAVES_MODEL_PATH env var or ~seawavesConfig.modelPath.

Attribution / licenses:
  - source recordings: EigenScape dataset, CC BY 4.0
  - model weights: trained in Task 4 with acids-rave (MIT); inference via
    nn.ar / nn-tilde 1.5.2, CC BY-NC 4.0 (non-commercial)
  - this patch: same terms as the project; do not distribute the .ts with it

Usage — evaluate line by line in an interactive sclang (never kills your session;
there is intentionally no 0.exit / server kill anywhere in this file):

  "~/Documents/Bamberg/interactive_ddsp/sc/seawaves_standalone.scd".standardizePath.load; // 1. define interface (standardizePath expands ~ on Mac)
  ~seawavesSetup.value;    // 2. SETUP: boot server at 48 kHz only if not already running
  ~seawavesLoad.value;     // 3. LOAD: async NN.load + SynthDef; sets ~seawaves[\ready]
  ~seawavesPlay.value(0.5); // 4. START: u=0.5, conservative initial gain 0.1 (max 8)
  ~seawavesSetU.value(1.0);   // 5. CHANGE: sweep u live (lagged, clipped 0..1)
  ~seawavesSetGain.value(2.0); // 5b. CHANGE gain — raise gradually; the limiter
                              //     caps peaks at 0.85 but does NOT guarantee a safe
                              //     perceived volume on every speaker. Start low.
  ~seawavesFree.value;     // 6. FREE: stop the synth (idempotent)

Optional config before step 3:
  ~seawavesConfig = (modelPath: "/path/to/step_15000_streaming.ts", gain: 0.1,
                     driverBlockSize: 1024, onReady: { |state| "ready".postln });
*/

(
var cfg = (~seawavesConfig ? ()).copy;
var server = Server.default;
var defaultPath = Platform.userHomeDir +/+ "Documents/Bamberg/interactive_ddsp/models/step_15000_streaming.ts";
var path = (cfg[\modelPath] ?? { "SEAWAVES_MODEL_PATH".getenv }) ?? { defaultPath };
var key = \seawavesRave;
var gain = (cfg[\gain] ? 0.1).asFloat.clip(0.0, 8.0); // conservative initial gain; raise manually
var maxGain = 8.0;                                     // hard ceiling as reviewed
var driverBlockSize = (cfg[\driverBlockSize] ? 1024).asInteger;
var onReady = cfg[\onReady];
// Train-only calibration constants (pilot_20261205_162106 control metadata):
var z0Lo = -3.2766;  // 5th percentile of latent dim 0 over train recordings
var z0Hi = 6.0826;   // 95th percentile of latent dim 0 over train recordings
var zBase = [-0.2328, -0.3741, -1.6585]; // train mean of latent dims 1..3

~seawaves = (
	ready: false, model: nil, synth: nil,
	modelPath: path, key: key, gain: gain, maxGain: maxGain,
	z0Lo: z0Lo, z0Hi: z0Hi, zBase: zBase
);

// 2. SETUP — boot at 48 kHz only if the server is not already running.
// If it IS running we never reboot or kill it; a rate mismatch throws an
// actionable message instead.
~seawaves[\setup] = {
	if (server.serverRunning) {
		if (server.sampleRate != 48000) {
			Error("seawaves: server already running at % Hz but the model needs 48000 Hz. Fix manually: s.options.sampleRate = 48000; s.reboot; (this patch never reboots for you)".format(server.sampleRate)).throw;
		};
		"seawaves setup: server already running at % Hz".format(server.sampleRate).postln;
	} {
		server.options.sampleRate = 48000; // on macOS CoreAudio this opens the device at 48 kHz
		server.boot;
		Routine {
			var start = Main.elapsedTime;
			while { server.serverRunning.not and: { (Main.elapsedTime - start) < 30 } } { 0.1.wait };
			if (server.serverRunning) {
				"seawaves setup: booted at % Hz".format(server.sampleRate).postln;
			} {
				Error("seawaves: server did not boot in 30 s").throw;
			};
		}.play(AppClock);
	};
};

// 3. LOAD — asynchronous NN.load; the action callback body runs in a fork so
// s.sync is legal; ~seawaves[\ready] is set only after validation + s.sync.
~seawaves[\load] = {
	// Re-read ~seawavesConfig at CALL time (falling back to the values captured
	// when this file was loaded), so the config works both before step 1
	// (".standardizePath.load") and before step 3 (~seawavesLoad.value).
	var cfgNow = (~seawavesConfig ? ()).copy;
	var effPath = (cfgNow[\modelPath] ?? { "SEAWAVES_MODEL_PATH".getenv }) ?? { path };
	var effGain = (cfgNow[\gain] ? gain).asFloat.clip(0.0, maxGain);
	var effDriver = (cfgNow[\driverBlockSize] ? driverBlockSize).asInteger;
	var effBuffer = cfgNow[\bufferSize];
	var effOnReady = cfgNow[\onReady] ? onReady;
	if (effPath.isNil or: { effPath.isKindOf(String).not } or: { effPath.isEmpty }) {
		Error("seawaves: set ~seawavesConfig.modelPath or SEAWAVES_MODEL_PATH to the .ts model").throw;
	};
	effPath = effPath.standardizePath;
	if (File.exists(effPath).not) {
		Error("seawaves: model file not found: % (expected default: %)".format(effPath, defaultPath)).throw;
	};
	if (server.serverRunning.not) {
		Error("seawaves: server not running — evaluate ~seawavesSetup.value first").throw;
	};
	if (server.sampleRate != 48000) {
		Error("seawaves: server is % Hz, model requires 48000 Hz — fix manually (see setup error above)".format(server.sampleRate)).throw;
	};
	~seawaves[\modelPath] = effPath;
	~seawaves[\gain] = effGain;
	NN.load(key, effPath, server: server, action: { |model|
		fork {
			var decode = model.method(\decode);
			var nIn, nOut, modelRate, minSize, bufferSize;
			if (decode.isNil) { Error("seawaves: model has no \decode method").throw };
			nIn = decode.numInputs;
			nOut = decode.numOutputs;
			modelRate = model.info.sampleRate;
			minSize = model.info.minBufferSize.max(1);
			if (nIn != 4 or: { nOut != 1 }) {
				Error("seawaves: expected decode 4 in / 1 out, got % in / % out".format(nIn, nOut)).throw;
			};
			if (modelRate != 48000) {
				Error("seawaves: model sample rate % Hz != 48000".format(modelRate)).throw;
			};
			if (modelRate != server.sampleRate) {
				Error("seawaves: model % Hz vs server % Hz".format(modelRate, server.sampleRate)).throw;
			};
			// nn.ar metadata does not expose the driver callback size;
			// bufferSize = max(model minimum, configured driver block).
			bufferSize = (effBuffer ? minSize.max(effDriver)).asInteger;
			if (bufferSize < minSize) {
				Error("seawaves: bufferSize % < minBufferSize %".format(bufferSize, minSize)).throw;
			};
			SynthDef(\seawavesStandalone, { |out = 0, u = 0.5, gain = 0.1|
				var z0 = K2A.ar(u.clip(0, 1).lag(0.08).linlin(0, 1, z0Lo, z0Hi)); // ar: nn.ar needs audio-rate inputs
				var inputs = [z0, DC.ar(zBase[0]), DC.ar(zBase[1]), DC.ar(zBase[2])];
				var decoded = NN(key, \decode).ar(inputs, bufferSize: bufferSize);
				// flatten: MultiOutUGen arrays nest in graph construction
				var sig = Sanitize.ar(decoded.asArray.flat[0], 0);
				sig = LeakDC.ar(sig);
				sig = sig * gain.clip(0.0, maxGain); // limiter below does not guarantee safe volume — keep gain low
				sig = Limiter.ar(sig.clip2(0.85), 0.85, 0.01);
				Out.ar(out, Pan2.ar(sig, 0));
			}).add;
			server.sync; // legal here: we are inside a fork
			~seawaves[\model] = model;
			~seawaves[\bufferSize] = bufferSize;
			~seawaves[\ready] = true;
			"seawaves: ready — decode % in / % out, model % Hz, server % Hz, bufferSize %".format(nIn, nOut, modelRate, server.sampleRate, bufferSize).postln;
			if (effOnReady.notNil) { effOnReady.value(~seawaves) };
		}
	});
};

// 4. START — idempotent: frees any existing synth first (no stacked synths).
~seawaves[\play] = { |u = 0.5, gain = nil, out = 0|
	var synth;
	if (~seawaves[\ready].not) {
		Error("seawaves: not ready — evaluate ~seawavesSetup.value and ~seawavesLoad.value first").throw;
	};
	if (server.serverRunning.not) {
		Error("seawaves: server not running").throw;
	};
	if (~seawaves[\synth].notNil) { ~seawaves[\synth].free };
	if (gain.notNil) { ~seawaves[\gain] = gain.asFloat.clip(0.0, maxGain) };
	synth = Synth(\seawavesStandalone, [\out, out, \u, u.clip(0, 1), \gain, ~seawaves[\gain]]);
	~seawaves[\synth] = synth;
	"seawaves: playing u=% gain=%".format(u.clip(0, 1), ~seawaves[\gain]).postln;
	synth
};

// 5. CHANGE control u live (0..1).
~seawaves[\setU] = { |u|
	if (~seawaves[\synth].isNil) { Error("seawaves: no synth — call ~seawavesPlay.value first").throw };
	~seawaves[\synth].set(\u, u.clip(0, 1));
};

// 5b. CHANGE gain live; clipped to [0, maxGain=8]. Raise gradually from 0.1.
~seawaves[\setGain] = { |g|
	var safe = g.asFloat.clip(0.0, maxGain);
	~seawaves[\gain] = safe;
	if (~seawaves[\synth].notNil) { ~seawaves[\synth].set(\gain, safe) };
	"seawaves: gain=%".format(safe).postln;
	safe
};

// 6. FREE — stop the synth; safe to call repeatedly.
~seawaves[\free] = {
	if (~seawaves[\synth].notNil) {
		~seawaves[\synth].free;
		~seawaves[\synth] = nil;
		"seawaves: stopped".postln;
	} {
		"seawaves: nothing playing".postln;
	};
};

// convenience top-level names: ~seawavesSetup, ~seawavesLoad, ~seawavesPlay, ...
~seawavesSetup = ~seawaves[\setup];
~seawavesLoad = ~seawaves[\load];
~seawavesPlay = ~seawaves[\play];
~seawavesSetU = ~seawaves[\setU];
~seawavesSetGain = ~seawaves[\setGain];
~seawavesFree = ~seawaves[\free];

"seawaves_standalone loaded — model path: %".format(path.standardizePath).postln;
"evaluate: ~seawavesSetup.value; ~seawavesLoad.value; ~seawavesPlay.value(0.5);".postln;
~seawaves
)
