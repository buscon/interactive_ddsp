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
	proximityDetection: false,
	folder: PathName.tmp +/+ "opencode/sentire-latent-sc-artifacts/"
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
			var bus, meter, measurements, readValues, gotValues, sensorBus, sensorSource;
			var sensor = g.controller.signalFlow.proximityDetection;
			var inputValues = [0.0, 0.25, 0.5, 1.0];
			var reading, maxPeak, minRms, maxRms, maxMasterRms, environmentBus, envSourceBus, outputBus;
			var flipResponder, flipCount, fastCount, slowCount, flipSynth;
			var measurementWindow = 2.0, fastExpected, slowExpected;
			var fastMin, fastMax, slowMin, slowMax;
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

			bus = Bus.control(server, 16);
			sensorBus = Bus.audio(server, 1);
			SynthDef(\sentireLatentSensorConstant, { |out = 0, prox = 0|
				Out.ar(out, K2A.ar(prox.clip(0, 1)))
			}).add;
			SynthDef(\sentireLatentTestMeter, { |busIndex = 0, sourceIndex = 0, sensorIndex = 0, envSourceIndex = 0, environmentIndex = 0, outputIndex = 0|
				var sourceSig = In.ar(sourceIndex, 1);
				var sensorSig = In.ar(sensorIndex, 2);
				var envSourceSig = In.ar(envSourceIndex, 2);
				var envSig = In.ar(environmentIndex, 2);
				var outSig = In.ar(outputIndex, 2);
				var trig = Impulse.kr(4);
				Out.kr(busIndex, [
					Amplitude.kr(sourceSig, 0.01, 0.1),
					Peak.kr(sourceSig, trig),
					Amplitude.kr(sensorSig[0], 0.01, 0.1),
					Amplitude.kr(sensorSig[1], 0.01, 0.1),
					Amplitude.kr(envSourceSig[0], 0.01, 0.1),
					Amplitude.kr(envSourceSig[1], 0.01, 0.1),
					Peak.kr(envSourceSig[0], trig),
					Peak.kr(envSourceSig[1], trig),
					Amplitude.kr(envSig[0], 0.01, 0.1),
					Amplitude.kr(envSig[1], 0.01, 0.1),
					Peak.kr(envSig[0], trig),
					Peak.kr(envSig[1], trig),
					Amplitude.kr(outSig[0], 0.01, 0.1),
					Amplitude.kr(outSig[1], 0.01, 0.1),
					Peak.kr(outSig[0], trig),
					Peak.kr(outSig[1], trig)
				]);
			}).add;
			server.sync;
			envSourceBus = state[\environments][\latentContinuous].prGetProxies[0].bus.index;
			environmentBus = state[\environments][\latentContinuous].prGetProxies[2].bus.index;
			outputBus = g.controller.master.bus.index;
			"BUS MAP: sourceBus=% sensorNodeChainBus=% continuousSourceBus=% environmentProxyBus=% SentireMasterBus=%".format(
				sensorBus.index, sensor.proxy.bus.index, envSourceBus, environmentBus, outputBus
			).postln;
			meter = Synth.tail(server, \sentireLatentTestMeter, [
				\busIndex, bus.index,
				\sourceIndex, sensorBus.index,
				\sensorIndex, sensor.proxy.bus.index,
				\envSourceIndex, envSourceBus,
				\environmentIndex, environmentBus,
				\outputIndex, outputBus
			]);
			server.sync;
			sensorSource = Synth.head(server, \sentireLatentSensorConstant, [
				\out, sensorBus.index, \prox, 0
			]);
			// Route deterministic proximity values through Sentire's supported
			// simulated-sensor insertion point. Hardware calibration is not tested.
			g.controller.simulateProximityCustomFunction(\latentTest, { In.ar(sensorBus.index, 1) });
			server.sync;
			"NODE MAP: sensor source nodeID=% source bus=% meter nodeID=%".format(
				sensorSource.nodeID, sensorBus.index, meter.nodeID
			).postln;
			"ROUTING: selected=% signalFlowEnv=% sensorProxyMonitoring=%".format(
				selector.selected,
				g.controller.signalFlow.soundEnvironment.key,
				g.controller.isMonitoring
			).postln;
			"ROUTING: proxProxy=% touchProxy=%".format(
				sensor.proximity.proxy,
				sensor.touch.proxy
			).postln;
			server.sync;

			readValues = { |proximity, settle = 1.25|
				measurements = nil;
				gotValues = false;
				settle.wait;
				bus.get { |values| measurements = values; gotValues = true };
				waitStart = Main.elapsedTime;
				while { gotValues.not and: { (Main.elapsedTime - waitStart) < 3 } } { 0.05.wait };
				if (gotValues.not) {
					fail.value("timed out reading output meter.");
					Array.fill(16, 0)
				} { measurements }
			};

			// Exercise actual Sentire selector activation, idle gate, and the level
			// safety path while changing the real proximity mapping input.
			// Prime both asynchronously-built NodeProxy graphs and input routes before
			// measuring. In headless startup the first route can otherwise be read
			// before Sentire's NodeChain replacement has finished wiring its proxies.
			selector.selected = \latentInstance;
			server.sync;
			0.5.wait;
			selector.selected = \latentContinuous;
			server.sync;
			0.5.wait;
			"ROUTING after select: selected=% signalFlowEnv=%".format(
				selector.selected, g.controller.signalFlow.soundEnvironment.key
			).postln;
			"ENV awake state continuous proxies=%".format(
				state[\environments][\latentContinuous].prGetProxies.collect(_.awake)
			).postln;
			reading = readValues.value(0.0);
			("AUDIO prox=0 input rms/peak %, sensor chain rms %, selected env source rms/peak %, env output rms/peak %, master rms/peak %".format(reading[0..1], reading[2..3], reading[4..7], reading[8..11], reading[12..15])).postln;
			if (allFinite.value(reading).not
				or: { reading[8].max(reading[9]) > 0.001 }
				or: { reading[10].max(reading[11]) > 0.01 }
				or: { reading[14].max(reading[15]) > 0.01 }) {
				fail.value("idle gate did not produce finite near-silence.");
			};

			// Use a live selectable environment for the active sweep after the
			// continuous idle-gate check; this avoids measuring an unselected
			// environment proxy or mistaking its private bus for Sentire's output.
			selector.selected = \latentInstance;
			server.sync;
			envSourceBus = state[\environments][\latentInstance].prGetProxies[0].bus.index;
			environmentBus = state[\environments][\latentInstance].prGetProxies[2].bus.index;
			meter.set(\envSourceIndex, envSourceBus, \environmentIndex, environmentBus);
			server.sync;
			0.5.wait;
			minRms = 1e9;
			maxRms = 0;
			maxMasterRms = 0;
			maxPeak = 0;
			inputValues[1..].do { |prox|
				sensorSource.free;
				server.sync;
				sensorSource = Synth.head(server, \sentireLatentSensorConstant, [
					\out, sensorBus.index, \prox, prox
				]);
				server.sync;
				reading = readValues.value(prox);
				("AUDIO prox=% input rms/peak %, sensor chain rms %, selected env source rms/peak %, env output rms/peak %, master rms/peak %".format(prox, reading[0..1], reading[2..3], reading[4..7], reading[8..11], reading[12..15])).postln;
				if (allFinite.value(reading).not) {
					fail.value("non-finite output at proximity %.".format(prox));
				};
				minRms = minRms.min(reading[4].max(reading[5]));
				maxRms = maxRms.max(reading[4].max(reading[5]));
				maxMasterRms = maxMasterRms.max(reading[12].max(reading[13]));
				maxPeak = maxPeak.max(reading[14].max(reading[15]));
			};
			if (maxRms <= 0.0001 or: { (maxRms - minRms) <= 0.00001 }
				or: { maxMasterRms <= 0.0001 }) {
				fail.value("active proximity did not produce measurable, varying audio.");
			};
			if (maxPeak > 0.90) { fail.value("output peak exceeded 0.90: %".format(maxPeak)) };

			// Isolate NNUGen output from Sentire mapping/routing. This probe uses an
			// internal bus (never a hardware output) and selects noSound first so
			// only the probe decoder is active during this measurement.
			selector.selected = \noSound;
			server.sync;
			{
				var probeAudio = Bus.audio(server, 1);
				var probeLevel = Bus.control(server, 2);
				var probeSynth, probeMeter, probeValues, probeDone;
				SynthDef(\sentireLatentDirectDecodeProbe, { |out = 0|
					var ins = Array.fill(state[\model].method(\decode).numInputs, { DC.ar(0) });
					var sig = NN(state[\modelKey], \decode).ar(ins, bufferSize: state[\bufferSize]);
					Out.ar(out, Sanitize.ar(sig.asArray.flat[0], 0) * 0.1)
				}).add;
				SynthDef(\sentireLatentDirectDecodeMeter, { |in = 0, out = 0|
					var sig = In.ar(in, 1);
					Out.kr(out, [Amplitude.kr(sig, 0.01, 0.1), Peak.kr(sig, Impulse.kr(4))])
				}).add;
				server.sync;
				probeSynth = Synth.head(server, \sentireLatentDirectDecodeProbe, [\out, probeAudio.index]);
				probeMeter = Synth.tail(server, \sentireLatentDirectDecodeMeter, [
					\in, probeAudio.index, \out, probeLevel.index
				]);
				server.sync;
				1.5.wait;
				probeValues = nil;
				probeDone = false;
				probeLevel.get { |values| probeValues = values; probeDone = true };
				waitStart = Main.elapsedTime;
				while { probeDone.not and: { (Main.elapsedTime - waitStart) < 2 } } { 0.05.wait };
				if (probeDone) {
					("DIAGNOSTIC direct NN decode zeros: rms %, peak % (internal-only bus)".format(probeValues[0], probeValues[1])).postln;
					if (probeValues.any { |v| v.isNaN or: { v.abs > 1e6 } }) {
						fail.value("direct NN decode returned non-finite output.");
					};
				} {
					fail.value("direct NN decode meter timed out.");
				};
				probeSynth.free;
				probeMeter.free;
				probeAudio.free;
				probeLevel.free;
				server.sync;
			}.value;

			selector.selected = \latentInstance;
			sensorSource.free;
			server.sync;
			sensorSource = Synth.head(server, \sentireLatentSensorConstant, [
				\out, sensorBus.index, \prox, 0.5
			]);
			server.sync;
			envSourceBus = state[\environments][\latentInstance].prGetProxies[0].bus.index;
			environmentBus = state[\environments][\latentInstance].prGetProxies[2].bus.index;
			meter.set(\envSourceIndex, envSourceBus, \environmentIndex, environmentBus);
			server.sync;
			reading = readValues.value(0.5);
			("AUDIO latentInstance prox=0.5 input rms/peak %, sensor chain rms %, selected env source rms/peak %, env output rms/peak %, master rms/peak %".format(reading[0..1], reading[2..3], reading[4..7], reading[8..11], reading[12..15])).postln;
			if (allFinite.value(reading).not
				or: { reading[4].max(reading[5]) <= 0.0001 }
				or: { reading[8].max(reading[9]) <= 0.0001 }
				or: { reading[12].max(reading[13]) <= 0.0001 }
				or: { reading[14].max(reading[15]) > 0.90 }) {
				fail.value("instance environment source, output, or SentireMaster was silent, non-finite, or unsafe.");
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
			fastExpected = measurementWindow * server.sampleRate / state[\latentHopSamples];
			slowExpected = fastExpected / 10;
			// Allow ±25% around the theoretical fast count and a wider
			// [50%, 175%] window for the low-rate count, including phase edges.
			fastMin = (fastExpected * 0.75).floor;
			fastMax = (fastExpected * 1.25).ceil;
			slowMin = (slowExpected * 0.5).floor;
			slowMax = (slowExpected * 1.75).ceil;
			flipCount = 0;
			flipSynth = Synth.head(server, \sentireLatentFlipCounter, [\prox, 0.9, \replyID, 201]);
			(measurementWindow + 0.2).wait;
			fastCount = flipCount;
			flipSynth.free;
			server.sync;
			flipCount = 0;
			flipSynth = Synth.head(server, \sentireLatentFlipCounter, [\prox, 0.0, \replyID, 202]);
			(measurementWindow + 0.2).wait;
			slowCount = flipCount;
			flipSynth.free;
			flipResponder.free;
			("OBSERVED polarity transitions in 2s window: prox=.9 step=1 % (expected %, bounds [%..%]); prox=0 step=10 % (expected %, bounds [%..%])".format(
				fastCount, fastExpected, fastMin, fastMax,
				slowCount, slowExpected, slowMin, slowMax
			)).postln;
			if (fastCount < fastMin or: { fastCount > fastMax }
				or: { slowCount < slowMin } or: { slowCount > slowMax }) {
				fail.value("polarity transition counts are outside two-sided bounds derived from sample rate, hop, and 2s measurement window.");
			};

			selector.selected = \latentContinuous;
			envSourceBus = state[\environments][\latentContinuous].prGetProxies[0].bus.index;
			environmentBus = state[\environments][\latentContinuous].prGetProxies[2].bus.index;
			meter.set(\envSourceIndex, envSourceBus, \environmentIndex, environmentBus);
			server.sync;
			[0.5, 1.0].do { |prox|
				sensorSource.free;
				server.sync;
				sensorSource = Synth.head(server, \sentireLatentSensorConstant, [
					\out, sensorBus.index, \prox, prox
				]);
				server.sync;
				reading = readValues.value(prox);
				("AUDIO latentContinuous switch-back prox=% selected source rms/peak %, env output rms/peak %, SentireMaster rms/peak %".format(
					prox, reading[4..7], reading[8..11], reading[12..15]
				)).postln;
				if (allFinite.value(reading).not
					or: { reading[4].max(reading[5]) <= 0.0001 }
					or: { reading[8].max(reading[9]) <= 0.0001 }
					or: { reading[12].max(reading[13]) <= 0.0001 }
					or: { reading[14].max(reading[15]) > 0.90 }) {
					fail.value("continuous environment sweep at prox % had silent/non-finite source, environment output, or SentireMaster, or an unsafe peak.".format(prox));
				};
			};
			server.sync;
			meter.free;
			sensorSource.free;
			sensorBus.free;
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
		g.controller.play;
		while { (g.isNil or: { g.controller.isNil }) and: { (Main.elapsedTime - start) < 35 } } { 0.1.wait };
		initialized = g.notNil and: { g.controller.notNil };
		if (initialized.not) { fail.value("Sentire controller did not initialize in 35 seconds.") };
		if (initialized) {
			scFile.load;
			while { finished.not and: { (Main.elapsedTime - start) < 105 } } { 0.1.wait };
			if (finished.not and: { failed.not }) { fail.value("model load/audio test exceeded 105 seconds.") };
		};
	};
	// This is an isolated test-owned scsynth; teardown above explicitly quits it.
	if (failed or: { finished.not }) { 1.exit } { "PASS: Sentire RAVE latent integration checks completed.".postln; 0.exit };
}.play(SystemClock);
)
