/*
Bounded headless integration check. Run in an isolated process:
  env -u DISPLAY -u WAYLAND_DISPLAY QT_QPA_PLATFORM=offscreen \
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 timeout 120 sclang sc/test_sentire_latent.scd
Requires ~/sentire/main-headless.scd and SENTIRE_LATENT_MODEL_PATH (or the
local artificialmusic.ts model). Missing dependencies exit 2 with SKIP.
This script does not quit a server that was already running in its process.
*/
(
var modelPath = "SENTIRE_LATENT_MODEL_PATH".getenv;
var sentireMain = "/home/marcello/sentire/main-headless.scd";
var scFile = (thisProcess.nowExecutingPath.dirname +/+ "sentire_latent.scd");
var wasRunning = Server.default.serverRunning;
var completed = false;
var failed = false;

if (modelPath.isNil) {
	var candidate = "/tmp/opencode/n-tuc-latent-ref/RAVEmodels/artificialmusic.ts";
	modelPath = if (File.exists(candidate)) { candidate } { nil };
};
if (modelPath.isNil or: { File.exists(modelPath).not } or: { File.exists(sentireMain).not }) {
	"SKIP: model or Sentire headless installation unavailable; no integration claim made.".postln;
	2.exit;
};

~sentireLatentConfig = (
	modelPath: modelPath,
	allowSampleRateMismatch: true,
	idleGate: true,
	gain: 0.1,
	onReady: { |state|
		var ok = state[\ready]
			and: { state[\environments].includesKey(\latentContinuous) }
			and: { state[\environments].includesKey(\latentInstance) }
			and: { state[\model].method(\decode).numInputs > 0 };
		("CHECK selectable environments + dynamic decode input count: " ++ if(ok) { "PASS" } { "FAIL" }).postln;
		failed = ok.not;
		completed = true;
	}
);

if (wasRunning.not) {
	// Sentire owns boot; this test process is isolated and exits only its own server.
	sentireMain.load;
	Server.default.boot;
} {
	"SKIP: default server already running; refusing to alter or quit a pre-existing server.".postln;
	2.exit;
};

Routine {
	var start = Main.elapsedTime;
	while { g.isNil or: { g.controller.isNil } } {
		if ((Main.elapsedTime - start) > 20) {
			"FAIL: Sentire controller did not initialize within 20 seconds.".postln;
			failed = true;
			completed = true;
			break;
		};
		0.1.wait;
	};
	if (completed.not) {
		scFile.load;
		while { completed.not and: { (Main.elapsedTime - start) < 90 } } { 0.1.wait };
	};
	if (completed.not) {
		"FAIL: asynchronous NN.load/registration timed out.".postln;
		failed = true;
	};
	if (wasRunning.not and: { Server.default.serverRunning }) { Server.default.quit };
	if (failed) { 1.exit } { 0.exit };
}.play(SystemClock);
)
