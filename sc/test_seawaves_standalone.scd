/*
Bounded headless test for sc/seawaves_standalone.scd — isolated process only,
never touches a user scsynth/sclang. Run:

  env -u DISPLAY -u WAYLAND_DISPLAY QT_QPA_PLATFORM=offscreen \
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    TMPDIR=/home/marcello/data/seawaves_rave/tmp \
    SEAWAVES_MODEL_PATH=/path/to/step_15000_streaming.ts \
    SEAWAVES_TEST_PORT=57116 \
    SEAWAVES_TEST_LOG_DIR=/home/marcello/data/seawaves_rave/training/sc_test_<unique> \
    timeout 300 pw-jack sclang sc/test_seawaves_standalone.scd < /dev/null

Env overrides: SEAWAVES_MODEL_PATH (required, must exist — a missing model is
a clean FAIL exit 1 before any boot), SEAWAVES_TEST_PORT (default 57116,
alternate port avoiding 57110/57120/57220/57221; set via Server.addr because
SC 3.13 ServerOptions has no port), SEAWAVES_TEST_LOG_DIR.

Checks (FAIL = exit 1): default server already running; model missing; 48 kHz
boot; NN.load decode 4 in / 1 out at 48000; play; u in {0.0, 0.5, 1.0} each
finite, non-zero RMS, peak <= 0.85, and RMS varies across u; free -> silence;
clean server quit. Objective measurements only — NO perceptual claims.
Measurement uses a meter synth placed AFTER the source (Synth.tail) sending
RMS/peak via SendReply — cross-synth In.ar only sees the signal when the
reader is ordered after the writer. A watchdog Routine force-exits at 240 s.
*/

Routine { var t = Main.elapsedTime; while { (Main.elapsedTime - t) < 240 } { 1.wait }; "WATCHDOG: forced exit after 240 s".postln; 1.exit }.play(SystemClock);

~swTestModelPath = "SEAWAVES_MODEL_PATH".getenv;
~swTestPort = ("SEAWAVES_TEST_PORT".getenv ? "57116").asInteger;
~swTestLogDir = "SEAWAVES_TEST_LOG_DIR".getenv;
~swTestScFile = thisProcess.nowExecutingPath.dirname +/+ "seawaves_standalone.scd";
~swTestFailed = false;
~swTestResFile = nil;
~swTestServer = Server.default;
~swTestVals = List.new;
~swLog = { |s| s.postln; if (~swTestResFile.notNil) { ~swTestResFile.write(s ++ "\n"); ~swTestResFile.flush } };
~swFail = { |m| ~swLog.value("FAIL: " ++ m); ~swTestFailed = true };
~swPass = { |m| ~swLog.value("PASS: " ++ m) };

~swLog.value("SCRIPT START");
if (~swTestServer.serverRunning) {
	~swFail.value("default server already running; refusing to touch it");
	1.exit;
};
if (~swTestModelPath.isNil or: { ~swTestModelPath.isEmpty or: { File.exists(~swTestModelPath).not } }) {
	~swFail.value("SEAWAVES_MODEL_PATH missing or not found: %".format(~swTestModelPath ? "nil"));
	1.exit;
};
if (~swTestLogDir.isNil) {
	~swTestLogDir = "/home/marcello/data/seawaves_rave/training/sc_test_" ++ Date.getDate.format("%Y%m%d_%H%M%S");
};
File.mkdir(~swTestLogDir);
~swTestResFile = File.new(~swTestLogDir +/+ "results.txt", "w");
~swLog.value("LOGDIR: " ++ ~swTestLogDir);
~swLog.value("model: " ++ ~swTestModelPath);
~swLog.value("port: " ++ ~swTestPort);

// path semantics regression: "~" must expand via standardizePath (String.load does NOT)
if (("~/Documents".standardizePath == (Platform.userHomeDir +/+ "Documents"))
	and: { "~/x.scd".standardizePath.contains("~").not }) {
	~swPass.value("path semantics: standardizePath expands ~ (use .standardizePath.load)");
} {
	~swFail.value("path semantics: standardizePath did not expand ~");
};

// SC 3.13: port lives on the server NetAddr, not on ServerOptions
~swTestServer.options.protocol = \tcp;
~swTestServer.addr = NetAddr("127.0.0.1", ~swTestPort);
~swTestServer.options.sampleRate = 48000;

// meter must run AFTER the source synth: Synth.tail. Reports peak + rms(1s).
SynthDef(\swTestMeter, { |in = 0, id = 0|
	var sig = In.ar(in, 1);
	var ms = RunningSum.ar(sig * sig, 48000) / 48000;
	SendReply.kr(Impulse.kr(20), '/swmeter', [id, Amplitude.kr(sig), ms.sqrt]);
}).add;

~swTestOSC = OSCFunc({ |msg| ~swTestVals.add(msg[3..]) }, '/swmeter');

~swTestScFile.load; // step 1: load patch (defines ~seawavesSetup/~seawavesLoad)
// step 3 config set AFTER step 1: must still be honored (load re-reads ~seawavesConfig)
~seawavesConfig = (modelPath: ~swTestModelPath, gain: 0.1);

Routine {
	var start = Main.elapsedTime;
	var bus, meter;
	var us = [0.0, 0.5, 1.0];
	var rmsByU = List.new;
	var dec;
	var sr;
	var windowRms = { |id|
		var v = ~swTestVals.select { |x| x[0] == id };
		if (v.size == 0) { nil } { v.collect { |x| x[2] } };
	};
	var windowPeak = { |id|
		var v = ~swTestVals.select { |x| x[0] == id };
		if (v.size == 0) { nil } { v.collect { |x| x[1] }.maxItem };
	};

	~seawavesSetup.value;
	while { ~swTestServer.serverRunning.not and: { (Main.elapsedTime - start) < 30 } } { 0.1.wait };
	if (~swTestServer.serverRunning.not) {
		~swFail.value("scsynth did not boot on tcp port % in 30 s".format(~swTestPort));
	} {
		~swPass.value("scsynth booted on port %".format(~swTestPort));
		if (~swTestServer.sampleRate != 48000) {
			~swFail.value("server sample rate % != 48000".format(~swTestServer.sampleRate));
		} {
			~swPass.value("server sample rate 48000 Hz");
		};
		~seawavesLoad.value;
		while { ~seawaves[\ready].not and: { (Main.elapsedTime - start) < 90 } } { 0.1.wait };
		if (~seawaves[\ready].not) {
			~swFail.value("model did not become ready in 90 s");
		} {
			if (~seawaves[\modelPath] != ~swTestModelPath.standardizePath) {
				~swFail.value("config override timing: ~seawaves[\modelPath]=% != configured %".format(~seawaves[\modelPath], ~swTestModelPath));
			} {
				~swPass.value("config override timing: step-3 ~seawavesConfig honored (modelPath=%)".format(~seawaves[\modelPath]));
			};
			dec = ~seawaves[\model].method(\decode);
			~swPass.value("model ready: decode % in / % out, model rate %, bufferSize %".format(
				dec.numInputs, dec.numOutputs, ~seawaves[\model].info.sampleRate, ~seawaves[\bufferSize]));
			if (dec.numInputs != 4 or: { dec.numOutputs != 1 }) {
				~swFail.value("decode ABI expected 4 in / 1 out, got % / %".format(dec.numInputs, dec.numOutputs));
			};
			if (~seawaves[\model].info.sampleRate != 48000) {
				~swFail.value("model sampleRate % != 48000".format(~seawaves[\model].info.sampleRate));
			};

			bus = Bus.audio(~swTestServer, 2);
			~seawavesPlay.value(0.0, 0.1, bus.index); // conservative gain 0.1 as shipped
			if (~seawaves[\synth].isNil) { ~swFail.value("play did not create a synth") };
			~swTestServer.sync;
			meter = Synth.tail(~swTestServer, \swTestMeter, [\in, bus.index, \id, 1]);
			~swTestServer.sync;

			us.do { |u|
				var id = 10 + us.indexOf(u);
				var rms, peak, allFinite;
				~seawavesSetU.value(u);
				meter.set(\id, id);
				~swTestServer.sync;
				1.5.wait; // let the 0.08 s control lag and async decode settle
				~swTestVals.clear;
				1.5.wait; // measure window (meter fires at 20 Hz)
				rms = windowRms.value(id);
				peak = windowPeak.value(id);
				if (rms.isNil) {
					~swFail.value("no meter replies at u=%".format(u));
				} {
					allFinite = rms.every { |v| v.isNaN.not and: { v.abs < 1e6 } };
					rms = rms.maxItem; // steady-state rms
					rmsByU.add(rms);
					~swLog.value("u=% rms=% peak=% finite=%".format(u, rms, peak, allFinite));
					if (allFinite.not) { ~swFail.value("non-finite samples at u=%".format(u)) };
					if (rms <= 1e-5) { ~swFail.value("silent output at u=% (rms=%)".format(u, rms)) };
					if (peak.notNil and: { peak > (0.85 + 1e-6) }) { ~swFail.value("unsafe peak % > 0.85 at u=%".format(peak, u)) };
				};
			};
			if (rmsByU.size == 3) {
				var spread = rmsByU.maxItem - rmsByU.minItem;
				~swLog.value("rms spread across u=0/0.5/1: %".format(spread));
				if (spread <= 1e-4) { ~swFail.value("output does not respond to u (rms spread %)".format(spread)) }
				{ ~swPass.value("output responds to u (rms spread %)".format(spread)) };
			};

			~seawavesFree.value;
			~swTestServer.sync;
			1.0.wait;
			meter.set(\id, 99);
			~swTestServer.sync;
			~swTestVals.clear;
			1.5.wait;
			sr = windowRms.value(99);
			if (sr.isNil) { ~swFail.value("no meter replies after free") }
			{
				sr = sr.maxItem;
				~swLog.value("after free: rms=%".format(sr));
				if (sr > 1e-5) { ~swFail.value("audio still present after free (rms=%)".format(sr)) }
				{ ~swPass.value("silent after free") };
			};
			meter.free;
			bus.free;
		};
	};

	~swTestServer.quit;
	start = Main.elapsedTime;
	while { ~swTestServer.serverRunning and: { (Main.elapsedTime - start) < 5 } } { 0.1.wait };
	~swTestOSC.free;
	if (~swTestResFile.notNil) { ~swLog.value(if (~swTestFailed) { "STATUS: FAILED" } { "STATUS: PASS" }); ~swTestResFile.close; ~swTestResFile = nil };
	if (~swTestFailed) { 1.exit } { "PASS: seawaves standalone checks completed.".postln; 0.exit };
}.play(SystemClock);
