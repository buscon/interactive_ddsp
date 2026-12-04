/*
End-to-end test harness for Sentire NN SoundEnvironment integration (Task 2).

Boots real Sentire headless (~/sentire/main-headless.scd), loads sc/sentire_nn.scd,
and verifies:
  1. NN.load + 5 SentireSoundEnvironment registrations in SentireSoundEnvironmentSelector
  2. Real Sentire signal chain (proximityDetection -> soundEnvironment -> gain -> effects -> master)
  3. Raw proximity pass-through (idle 0.0 vs touch 1.0) and touch gate (> 0.98)
  4. Non-silent, finite, level-protected stereo audio on sustained touch
  5. Reset pulse (\t_reset) is not held and model continues producing finite non-silent audio
  6. Environment switching (\nnCanopy -> \nnHarmonicSwarm -> \noSound -> \nnForestPad)

Fails visibly (exit code 1) on any missing prerequisite or failed assertion.

Usage:
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  SENTIRE_NN_MODEL_PATH=/tmp/opencode/sentire_v8c_b.ts \
  env -u DISPLAY QT_QPA_PLATFORM=offscreen pw-jack \
  sclang -u 57135 /tmp/opencode/sentire-nn-player/sc/test_sentire_nn.scd
*/

(
var scriptDir = thisProcess.nowExecutingPath.dirname;
var sentireNnScript = scriptDir +/+ "sentire_nn.scd";
var sentireFolder = ("SENTIRE_FOLDER".getenv ?? { "~/sentire" }).standardizePath;
var mainHeadless = sentireFolder +/+ "main-headless.scd";
var modelPath = ("SENTIRE_NN_MODEL_PATH".getenv ?? { ~sentireNNModelPath } ?? { "/tmp/opencode/sentire_v8c_b.ts" }).standardizePath;
var failures = List.new;
var results = List.new;

var recordResult = { |name, ok, detail = ""|
	results.add([name, ok, detail]);
	if (ok) {
		"PASS: % %".format(name, detail).postln;
	} {
		failures.add("%: %".format(name, detail));
		"FAIL: % %".format(name, detail).postln;
	};
};

var captureNodeStereo = { |nodeProxy, dur = 0.4, server|
	var cond = CondVar();
	var captured = nil;
	{
		nodeProxy.ar(2)
	}.loadToFloatArray(dur, server, { |arr|
		captured = arr;
		cond.signalOne;
	});
	cond.waitFor(dur + 5.0) { captured.notNil };
	if (captured.isNil) {
		Error("captureNodeStereo timed out after % s".format(dur)).throw;
	};
	captured;
};

var captureNodeMono = { |nodeProxy, dur = 0.1, server|
	var cond = CondVar();
	var captured = nil;
	{
		nodeProxy.ar(1)
	}.loadToFloatArray(dur, server, { |arr|
		captured = arr;
		cond.signalOne;
	});
	cond.waitFor(dur + 5.0) { captured.notNil };
	if (captured.isNil) {
		Error("captureNodeMono timed out after % s".format(dur)).throw;
	};
	captured;
};

var stereoStats = { |interleaved|
	var nFrames = interleaved.size.div(2);
	var left = FloatArray.newClear(nFrames);
	var right = FloatArray.newClear(nFrames);
	var bad = false;
	var peakL = 0.0, peakR = 0.0, sumSqL = 0.0, sumSqR = 0.0, maxLRDiff = 0.0;
	nFrames.do { |i|
		var l = interleaved[2 * i];
		var r = interleaved[(2 * i) + 1];
		if (l.isNaN or: { r.isNaN } or: { l == inf } or: { l == -inf } or: { r == inf } or: { r == -inf }) {
			bad = true;
		} {
			left[i] = l;
			right[i] = r;
			if (l.abs > peakL) { peakL = l.abs };
			if (r.abs > peakR) { peakR = r.abs };
			sumSqL = sumSqL + (l * l);
			sumSqR = sumSqR + (r * r);
			if ((l - r).abs > maxLRDiff) { maxLRDiff = (l - r).abs };
		};
	};
	(
		frames: nFrames,
		bad: bad,
		peakL: peakL,
		peakR: peakR,
		rmsL: (sumSqL / max(1, nFrames)).sqrt,
		rmsR: (sumSqR / max(1, nFrames)).sqrt,
		maxLRDiff: maxLRDiff
	);
};

// Hard global timeout so test never hangs silently
AppClock.sched(45, {
	"FAIL: GLOBAL TIMEOUT (45s) in test_sentire_nn.scd".postln;
	try { s.quit };
	1.exit;
});

"=== Sentire NN Integration Test Harness ===".postln;
"  sentire_nn.scd : %".format(sentireNnScript).postln;
"  Sentire folder : %".format(sentireFolder).postln;
"  Model path     : %".format(modelPath).postln;
"  OMP_NUM_THREADS: %".format("OMP_NUM_THREADS".getenv).postln;

// Fail visibly if prerequisites are missing (never silently skip)
if (File.exists(sentireNnScript).not) {
	"FAIL: Missing %".format(sentireNnScript).postln;
	1.exit;
};
if (File.exists(mainHeadless).not) {
	"FAIL: Missing Sentire main-headless.scd at %".format(mainHeadless).postln;
	1.exit;
};
if (File.exists(modelPath).not) {
	"FAIL: Exported TorchScript model not found at %. Run scripts/export_sentire_nn.py first.".format(modelPath).postln;
	1.exit;
};

// Boot real Sentire headless
mainHeadless.load;

Routine({
	var waited = 0.0;
	var nnReady = false;
	var expectedEnvs = [\nnCanopy, \nnForestPad, \nnHarmonicSwarm, \nnModularPercussions, \nnMossAndMist];
	var allSelectorKeys, st, proxArr, touchArr;

	// 1. Wait for Sentire full boot + sound environment loading to complete
	while {
		(g.isNil or: { g.controller.isNil } or: { g.controller.isReady.not } or: { s.latency >= 1.0 })
		and: { waited < 25.0 }
	} {
		0.25.wait;
		waited = waited + 0.25;
	};

	if (g.isNil or: { g.controller.isNil } or: { g.controller.isReady.not }) {
		recordResult.("Sentire headless boot", false, "not ready after % s".format(waited));
		try { s.quit };
		1.exit;
	};
	recordResult.("Sentire headless boot", true,
		"(sr=%, blockSize=%, prox=%, touchThresh=%)".format(
			s.sampleRate, s.options.blockSize, g.config[\proximitySensor], g.config.audioInterface[\thresholdTouch]
		)
	);

	// 2. Load sc/sentire_nn.scd
	~sentireNNConfig = (
		modelPath: modelPath,
		bufferSize: 0,
		gain: 0.85,
		useNote: 1,
		onReady: { |state| nnReady = true }
	);
	try {
		sentireNnScript.load;
	} { |err|
		recordResult.("Load sentire_nn.scd", false, err.errorString);
		try { s.quit };
		1.exit;
	};

	waited = 0.0;
	while { nnReady.not and: { waited < 10.0 } } {
		0.1.wait;
		waited = waited + 0.1;
	};
	recordResult.("NN.load & registration", nnReady and: { ~sentireNN[\ready] == true },
		"(ready=%, model=%)".format(nnReady, ~sentireNN[\model])
	);
	if (nnReady.not) {
		try { s.quit };
		1.exit;
	};
	s.sync;
	0.3.wait; // allow SentireEnvelope forked prResetProxy to sync

	// 3. Verify all 5 NN environments are selectable in SentireSoundEnvironmentSelector
	allSelectorKeys = g.controller.soundEnvironmentSelector.all;
	recordResult.(
		"Selector lists all 5 NN environments",
		expectedEnvs.every({ |k| allSelectorKeys.includes(k) }),
		"(selector keys=%)".format(allSelectorKeys)
	);

	// 4. Select \nnCanopy and test idle (sensor=0.0) through real Sentire chain
	g.controller.soundEnvironmentSelector.selected = \nnCanopy;
	g.controller.simulateProximityCustomFunction(\nnTestIdle, { DC.ar(0.0) });
	s.sync;
	(s.latency + 0.25).wait;

	proxArr = captureNodeMono.(g.controller.signalFlow.proximityDetection.proximity.proxy, 0.05, s);
	touchArr = captureNodeMono.(g.controller.signalFlow.proximityDetection.touch.proxy, 0.05, s);
	st = stereoStats.(captureNodeStereo.(g.controller.signalFlow.master, 0.25, s));
	recordResult.(
		"Idle sensor=0.0 through Sentire chain",
		(st[\bad].not) and: { proxArr.mean.abs < 0.02 } and: { touchArr.mean.abs < 0.02 } and: { st[\rmsL] < 0.01 },
		"(proxMean=%, touchMean=%, rmsL=%, rmsR=%, peakL=%)".format(
			proxArr.mean.round(0.0001), touchArr.mean.round(0.0001),
			st[\rmsL].round(0.00001), st[\rmsR].round(0.00001), st[\peakL].round(0.0001)
		)
	);

	// 4b. Verify linear unwarped raw proximity pass-through at 0.5 via SentireEnvelope([0, 1], \lin)
	g.controller.simulateProximityCustomFunction(\nnTestMid, { DC.ar(0.5) });
	s.sync;
	(s.latency + 0.25).wait;
	proxArr = captureNodeMono.(~sentireNN[\environments][\nnCanopy].mapping[\proximity].asNodeProxy, 0.05, s);
	recordResult.(
		"Raw proximity 0.5 passes linearly unwarped to NN",
		(proxArr.mean - 0.5).abs < 0.02,
		"(mappedProxMean=%)".format(proxArr.mean.round(0.0001))
	);

	// 5. Sustained touch (sensor=1.0 >= 0.98) through real Sentire chain -> verify non-silent stereo + limiter
	g.controller.simulateProximityCustomFunction(\nnTestTouch, { DC.ar(1.0) });
	s.sync;
	(s.latency + 0.25).wait;

	proxArr = captureNodeMono.(~sentireNN[\environments][\nnCanopy].mapping[\proximity].asNodeProxy, 0.05, s);
	touchArr = captureNodeMono.(g.controller.signalFlow.proximityDetection.touch.proxy, 0.05, s);
	st = stereoStats.(captureNodeStereo.(g.controller.signalFlow.master, 0.6, s));
	recordResult.(
		"Sustained touch=1.0 non-silent stereo + level protection",
		(st[\bad].not)
		and: { proxArr.mean >= 0.98 }
		and: { touchArr.mean > 0.5 }
		and: { st[\rmsL] > 0.005 }
		and: { st[\rmsR] > 0.005 }
		and: { st[\peakL] <= 0.95 }
		and: { st[\peakR] <= 0.95 },
		"(mappedProxMean=%, touchMean=%, rmsL=%, rmsR=%, peakL=%, peakR=%, maxLRDiff=%)".format(
			proxArr.mean.round(0.0001), touchArr.mean.round(0.0001),
			st[\rmsL].round(0.0001), st[\rmsR].round(0.0001),
			st[\peakL].round(0.0001), st[\peakR].round(0.0001),
			st[\maxLRDiff].round(0.0001)
		)
	);

	// 6. Reset pulse is NOT held: trigger reset during touch and verify finite non-silent audio continues
	~sentireNN[\reset].value;
	(s.latency + 0.15).wait;
	st = stereoStats.(captureNodeStereo.(g.controller.signalFlow.master, 0.4, s));
	recordResult.(
		"Reset pulse not held (recovers non-silent audio)",
		(st[\bad].not) and: { st[\rmsL] > 0.005 } and: { st[\rmsR] > 0.005 },
		"(rmsL=%, rmsR=%, peakL=%)".format(
			st[\rmsL].round(0.0001), st[\rmsR].round(0.0001), st[\peakL].round(0.0001)
		)
	);

	// 7. Environment switching: \nnCanopy -> \nnHarmonicSwarm -> \noSound -> \nnForestPad
	g.controller.soundEnvironmentSelector.selected = \nnHarmonicSwarm;
	s.sync;
	(s.latency + 0.25).wait;
	st = stereoStats.(captureNodeStereo.(g.controller.signalFlow.master, 0.4, s));
	recordResult.(
		"Switch to \\nnHarmonicSwarm produces non-silent stereo",
		(st[\bad].not) and: { st[\rmsL] > 0.002 } and: { st[\rmsR] > 0.002 },
		"(rmsL=%, rmsR=%, peakL=%)".format(
			st[\rmsL].round(0.0001), st[\rmsR].round(0.0001), st[\peakL].round(0.0001)
		)
	);

	g.controller.soundEnvironmentSelector.selected = \noSound;
	s.sync;
	(s.latency + 0.25).wait;
	st = stereoStats.(captureNodeStereo.(g.controller.signalFlow.master, 0.2, s));
	recordResult.(
		"Switch to \\noSound silences NN output",
		(st[\bad].not) and: { st[\rmsL] < 0.001 } and: { st[\rmsR] < 0.001 },
		"(rmsL=%, rmsR=%)".format(st[\rmsL].round(0.00001), st[\rmsR].round(0.00001))
	);

	g.controller.soundEnvironmentSelector.selected = \nnForestPad;
	s.sync;
	(s.latency + 0.25).wait;
	st = stereoStats.(captureNodeStereo.(g.controller.signalFlow.master, 0.4, s));
	recordResult.(
		"Switch back to \\nnForestPad produces non-silent stereo",
		(st[\bad].not) and: { st[\rmsL] > 0.005 } and: { st[\rmsR] > 0.005 },
		"(rmsL=%, rmsR=%, peakL=%)".format(
			st[\rmsL].round(0.0001), st[\rmsR].round(0.0001), st[\peakL].round(0.0001)
		)
	);

	// Cleanup
	try { g.controller.resetSignalSource };
	try { g.controller.soundEnvironmentSelector.selected = \noSound };
	try { g.controller.clear };
	s.sync;

	"".postln;
	"============================================================".postln;
	"Sentire NN Integration Test Summary: %/% passed".format(
		results.count({ |r| r[1] }), results.size
	).postln;
	"============================================================".postln;

	s.quit;
	0.3.wait;
	if (failures.isEmpty) {
		0.exit;
	} {
		"FAILURES:".postln;
		failures.do { |f| ("  - " ++ f).postln };
		1.exit;
	};
}).play(AppClock);
)
