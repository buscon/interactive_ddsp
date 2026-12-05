/*
Required bounded headless integration/regression test. Run in an isolated process:
  env -u DISPLAY -u WAYLAND_DISPLAY QT_QPA_PLATFORM=offscreen \
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 timeout 120 pw-jack sclang sc/test_sentire_latent.scd < /dev/null
Requires Sentire at /home/marcello/sentire and SENTIRE_LATENT_MODEL_PATH, or the
local artificialmusic.ts model. Missing requirements are FAIL (exit 1), not skip.
The test refuses to proceed if its process already has a running default server.
*/
(
var modelPath = "SENTIRE_LATENT_MODEL_PATH".getenv;
var sentireRoot = "/home/marcello/sentire";
var configPath = sentireRoot +/+ "Config/config.scd";
var scFile = thisProcess.nowExecutingPath.dirname +/+ "sentire_latent.scd";
var wasRunning = Server.default.serverRunning;
var finished = false;
var failed = false;
var fail = { |message| ("FAIL: " ++ message).postln; failed = true };
var candidate, sentireConfig;

candidate = "/tmp/opencode/n-tuc-latent-ref/RAVEmodels/artificialmusic.ts";
if (modelPath.isNil and: { File.exists(candidate) }) { modelPath = candidate };
if (wasRunning) {
	fail.value("default server is already running; refusing to alter it.");
	1.exit;
};
if (modelPath.isNil or: { File.exists(modelPath).not }) {
	fail.value("required TorchScript model missing; set SENTIRE_LATENT_MODEL_PATH.");
	1.exit;
};
if (File.exists(configPath).not
	or: { File.exists(sentireRoot +/+ "Extensions/classes/Sentire.sc").not }) {
	fail.value("required Sentire installation missing under " ++ sentireRoot);
	1.exit;
};
sentireConfig = configPath.load.value;
sentireConfig.sentireFolder = sentireRoot;
sentireConfig.soundEnvironments = "__sentire_latent_test_no_environment_folder__";
sentireConfig.enableOSCInterface = false;
sentireConfig.recording.putAll((
	video: false, rawSignal: false, audioInput: false, master: false,
	proximityDetection: false, folder: "/tmp/opencode/sentire-latent-sc-artifacts/"
));
sentireConfig.loadServerOptions(Server.default);
Server.default.options.protocol = \tcp;

~sentireLatentConfig = (
	modelPath: modelPath,
	allowSampleRateMismatch: true,
	idleGate: true,
	gain: 0.1,
	latentHopSamples: 2048, // validated for artificialmusic.ts; override for a different model
	driverBlockSize: 1024,  // this machine's JACK callback size; configure for your driver
	onReady: { |state|
		Routine {
			var server = Server.default;
			var selector = g.controller.soundEnvironmentSelector;
			var bus, meter, measurements, readValues, gotValues;
			var sensor = g.controller.signalFlow.proximityDetection;
			var inputValues = [0.0, 0.25, 0.5, 1.0];
			var reading, maxPeak, minRms, maxRms;
			var flipResponder, flipCount, fastCount, slowCount, flipSynth;
			var waitStart;
			var allFinite = { |values| values.every { |v| v.isNaN.not and: { v.abs < 1e6 } } };

			"MODEL: decode % in / % out, sampleRate %, minBufferSize %; latentHopSamples explicitly configured as %.".format(
				state[\model].method(\decode).numInputs,
				state[\model].method(\decode).numOutputs,
				state[\model].info.sampleRate,
				state[\model].info.minBufferSize,
				state[\latentHopSamples]
			).postln;
			selector.all.postln;
			if (selector.all.includes(\latentContinuous).not
				or: { selector.all.includes(\latentInstance).not }) {
				fail.value("both latent environments were not registered in Sentire selector.");
			};
			if (state[\model].method(\decode).numInputs > 4
				and: { state[\model].method(\decode).numInputs != 16 }) {
				"NOTE: decoder has >4 channels; unused channels are zero-padded dynamically.".postln;
			};

			bus = Bus.control(server, 4);
			SynthDef(\sentireLatentTestMeter, { |busIndex = 0|
				var sig = In.ar(0, 2);
				Out.kr(busIndex, [
					Amplitude.kr(sig[0], 0.01, 0.1),
					Amplitude.kr(sig[1], 0.01, 0.1),
					Peak.kr(sig[0], Impulse.kr(4)),
					Peak.kr(sig[1], Impulse.kr(4))
				]);
			}).add;
			server.sync;
			meter = Synth.tail(server, \sentireLatentTestMeter, [\busIndex, bus.index]);
			server.sync;
			// Inject deterministic test controls at Sentire's proximity/touch
			// detector outputs; this exercises the actual environment routing but
			// deliberately does not emulate or claim hardware sensor calibration.
			sensor.proximity.proxy.source = { K2A.ar(\testProximity.kr(0).clip(0, 1)) };
			sensor.touch.proxy.source = { K2A.ar(\testTouch.kr(0).clip(0, 1)) };
			sensor.proximity.proxy.set(\testProximity, 0.0);
			sensor.touch.proxy.set(\testTouch, 0.0);
			server.sync;

			readValues = { |proximity|
				measurements = nil;
				gotValues = false;
				sensor.proximity.proxy.set(\testProximity, proximity);
				sensor.touch.proxy.set(\testTouch, if (proximity >= 0.98) { 1.0 } { 0.0 });
				server.sync;
				1.25.wait;
				bus.get { |values| measurements = values; gotValues = true };
				waitStart = Main.elapsedTime;
				while { gotValues.not and: { (Main.elapsedTime - waitStart) < 3 } } { 0.05.wait };
				if (gotValues.not) {
					fail.value("timed out reading output meter.");
					[0, 0, 0, 0]
				} { measurements }
			};

			// Exercise actual Sentire selector activation, idle gate, and the level
			// safety path while changing the real proximity mapping input.
			selector.selected = \latentContinuous;
			server.sync;
			reading = readValues.value(0.0);
			("AUDIO latentContinuous prox=0: rmsL/R %, peakL/R %".format(reading[0..1], reading[2..3])).postln;
			if (allFinite.value(reading).not
				or: { reading[0].max(reading[1]) > 0.001 }
				or: { reading[2].max(reading[3]) > 0.01 }) {
				fail.value("idle gate did not produce finite near-silence.");
			};

			minRms = 1e9;
			maxRms = 0;
			maxPeak = 0;
			inputValues[1..].do { |prox|
				reading = readValues.value(prox);
				("AUDIO latentContinuous prox=%: rmsL/R %, peakL/R %".format(prox, reading[0..1], reading[2..3])).postln;
				if (allFinite.value(reading).not) {
					fail.value("non-finite output at proximity %.".format(prox));
				};
				minRms = minRms.min(reading[0].max(reading[1]));
				maxRms = maxRms.max(reading[0].max(reading[1]));
				maxPeak = maxPeak.max(reading[2].max(reading[3]));
			};
			if (maxRms <= 0.0001 or: { (maxRms - minRms) <= 0.00001 }) {
				fail.value("active proximity did not produce measurable, varying audio.");
			};
			if (maxPeak > 0.90) { fail.value("output peak exceeded 0.90: %".format(maxPeak)) };

			selector.selected = \latentInstance;
			server.sync;
			reading = readValues.value(0.5);
			("AUDIO latentInstance prox=0.5: rmsL/R %, peakL/R %".format(reading[0..1], reading[2..3])).postln;
			if (allFinite.value(reading).not
				or: { reading[0].max(reading[1]) <= 0.0001 }
				or: { reading[2].max(reading[3]) > 0.90 }) {
				fail.value("instance environment activation/audio safety check failed.");
			};

			// Measure actual polarity transitions from the same UGen builder used
			// by latentInstance. With maxSteps=10, prox=.9 -> step 1 and prox=0 -> 10.
			SynthDef(\sentireLatentFlipCounter, { |prox = 0.9, replyID = 0|
				var polarity = state[\instancePolarity].value(DC.ar(prox), state[\latentHopSamples], 10);
				var transitions = PulseCount.kr(Changed.kr(A2K.kr(polarity)));
				SendReply.kr(Impulse.kr(1), '/sentireLatentFlipCount', [transitions], replyID);
				Silent.ar
			}).add;
			server.sync;
			flipResponder = OSCFunc({ |msg|
				flipCount = msg[3].asInteger;
			}, '/sentireLatentFlipCount', server.addr);
			flipCount = 0;
			flipSynth = Synth.head(server, \sentireLatentFlipCounter, [\prox, 0.9, \replyID, 201]);
			2.2.wait;
			fastCount = flipCount;
			flipSynth.free;
			server.sync;
			flipCount = 0;
			flipSynth = Synth.head(server, \sentireLatentFlipCounter, [\prox, 0.0, \replyID, 202]);
			2.2.wait;
			slowCount = flipCount;
			flipSynth.free;
			flipResponder.free;
			("OBSERVED polarity transitions/second: prox=.9 step=1 %, prox=0 step=10 %".format(fastCount, slowCount)).postln;
			if (fastCount < 20 or: { slowCount < 2 } or: { fastCount <= (slowCount * 3) }) {
				fail.value("measured polarity transition counts do not reflect the expected step-dependent rate.");
			};

			selector.selected = \latentContinuous;
			server.sync;
			meter.free;
			bus.free;
			g.controller.clear;
			server.freeAll;
			server.sync;
			server.quit;
			waitStart = Main.elapsedTime;
			while { server.serverRunning and: { (Main.elapsedTime - waitStart) < 3 } } { 0.1.wait };
			finished = true;
		}.play(SystemClock);
	}
);

Routine {
	var start = Main.elapsedTime;
	var initialized = false;
	g = g ? ();
	g.config = sentireConfig;
	Server.default.boot;
	while { Server.default.serverRunning.not and: { (Main.elapsedTime - start) < 20 } } { 0.1.wait };
	if (Server.default.serverRunning.not) {
		fail.value("scsynth did not boot in 20 seconds.");
	} {
		g.controller = Sentire.new(sentireConfig);
		while { (g.isNil or: { g.controller.isNil }) and: { (Main.elapsedTime - start) < 35 } } { 0.1.wait };
		initialized = g.notNil and: { g.controller.notNil };
		if (initialized.not) { fail.value("Sentire controller did not initialize in 35 seconds.") };
		if (initialized) {
			scFile.load;
			while { finished.not and: { failed.not } and: { (Main.elapsedTime - start) < 105 } } { 0.1.wait };
			if (finished.not and: { failed.not }) { fail.value("model load/audio test exceeded 105 seconds.") };
		};
	};
	// This is an isolated test-owned scsynth. Do not send /quit here: language
	// exit owns process teardown and the explicit quit path can stall OSC cleanup.
	if (failed or: { finished.not }) { 1.exit } { "PASS: Sentire RAVE latent integration checks completed.".postln; 0.exit };
}.play(SystemClock);
)
