// Headless test of the DDSP sound environments inside Sentire.
// Started by scripts/check_sentire_patch.py, which provides a private dummy JACK
// server, a copy of Sentire with the patch in Sounds/, and the variables below.
//   T_SENTIRE  Sentire copy      T_OUT   output folder    T_PORT  scsynth port
//   T_MODE     taps | orig | switch | cpu | boot | after (lags after switches)
//   T_SOUNDS   space separated sound keys (taps, orig, cpu); keys to mix (switch)
//   T_SEED     random seed of the switch order in the after mode
//   T_GOOD     boot: copy these model files over SENTIRE_DDSP_MODELS (a test
//              folder), load the patch again and check once more
//   T_EXTRA    1: record ddsp_whisperingCanopy before the first touch (taps)
//   T_EXTRA_KEY  another sound to record instead, e.g. the original canopy
//   T_RELOAD   1: with T_EXTRA, load the patch file again and record once more
//
// Channels of the taps / orig recordings:
//   0,1 environment L/R  2,3 master L/R  4 raw sensor  5 raw touch gate
//   6,7,8 what the sound synth reads: ddsp sensor, touchGate, root
//                                     original proximity, timer, freq
//   9 continuous layer L  10 touch layer L  11 root (orig: freq) mapping node  12 marker
(
var folder = "T_SENTIRE".getenv, out = "T_OUT".getenv, mode = "T_MODE".getenv.asSymbol;
var port = "T_PORT".getenv.asInteger;
var sounds = ("T_SOUNDS".getenv ? "").split($ ).reject { |x| x.isEmpty }.collect(_.asSymbol);
var extra = "T_EXTRA".getenv == "1";
var extraKey = ("T_EXTRA_KEY".getenv ? "ddsp_whisperingCanopy").asSymbol;

Server.default = s = Server(\ddsptest, NetAddr("127.0.0.1", port));
(folder +/+ "main-headless.scd").load;

Routine {
	var sentire, flow, prox, ctl, gateProxy, silent, gestureBuf, gesture, gestureDur, rate = 100;
	var waited = 0, makeBuf, play, select, record, stopRec, nodes, write, now, cpuLog;
	var controlFunction;

	try {
		while { (g.isNil or: { g.controller.isNil } or: { s.latency != 0.4 }) and: { waited < 150 } } {
			0.5.wait; waited = waited + 0.5;
		};
		if (waited >= 150) { Error("Sentire did not finish loading").throw };
		sentire = g.controller;
		flow = sentire.signalFlow;
		3.wait;
		"TEST LOADED after % s".format(waited).postln;
		"TEST ENVIRONMENTS %".format(SentireSoundEnvironment.all.keys.asArray.sort).postln;
		"TEST SELECTED % latency % rate % block %".format(sentire.soundEnvironmentSelector.selected,
			s.latency, s.sampleRate, s.options.blockSize).postln;

		now = { "date +%s.%N".unixCmdGetStdOut.stripWhiteSpace };

		// the same simulated sensor as the dataset recorder
		controlFunction = {
			var trig = \t_go.tr(0);
			var buf = \buf.kr(0);
			var r = \rate.kr(100);
			var pos = Sweep.kr(trig, r).clip(0, BufFrames.kr(buf) - 1);
			K2A.ar(BufRd.kr(1, buf, pos, 0, 2));
		};

		makeBuf = { |segments|
			var levels = [0.0], times = [], env, dur, n, buf;
			segments.do { |seg| times = times.add(seg[0]); levels = levels.add(seg[1]) };
			env = Env(levels, times, \lin);
			dur = times.sum;
			n = (dur * rate).round.asInteger;
			buf = Buffer.sendCollection(s, FloatArray.fill(n, { |i| env.at(i / rate) }) ++ FloatArray[levels.last], 1);
			[buf, dur]
		};

		SynthDef(\tProbe, { |a = 0, b = 0, c = 0, outBus = 0|
			Out.ar(outBus, [InFeedback.ar(a), InFeedback.ar(b), InFeedback.ar(c)]);
		}).add;
		SynthDef(\tRec, { |buf = 0, marker = 0|
			var b = \buses.ir(0 ! 12);
			DiskOut.ar(buf, b.collect { |x| InFeedback.ar(x) } ++ [K2A.ar(marker)]);
		}).add;
		SynthDef(\tRecSwitch, { |buf = 0, marker = 0|
			var envs = \envs.ir(0 ! 16).clump(2).collect { |p| (InFeedback.ar(p[0]) + InFeedback.ar(p[1])) * 0.5 };
			var other = \other.ir(0 ! 4).collect { |x| InFeedback.ar(x) };
			DiskOut.ar(buf, envs ++ other ++ [K2A.ar(marker)]);
		}).add;
		s.sync;

		sentire.simulateProximityCustomFunction(\ddspTest, controlFunction);
		s.sync; 1.wait;
		prox = flow.proximityDetection;
		ctl = prox.sensorProcessing.customSignal.proxy;
		gateProxy = prox.touchProxy.proxy;
		silent = Buffer.sendCollection(s, FloatArray[0, 0], 1);
		s.sync;
		ctl.set(\buf, silent.bufnum, \rate, rate, \t_go, 1);

		play = { |buf, rec|
			var messages = [["/n_set", ctl.nodeID, \buf, buf.bufnum, \rate, rate, \t_go, 1]];
			if (rec.notNil) { messages = messages.add(rec.setMsg(\marker, 2)) };
			s.sendBundle(s.latency, *messages);
		};

		select = { |key|
			sentire.soundEnvironmentSelector.selected = key;
			4.wait;
			s.sync;
		};

		// probe (just before the sound's synth) and recorder (tail) for one environment
		record = { |key, path|
			var env = SentireSoundEnvironment.all[key], maps = env.instVarAt(\mappingNodes);
			var isDdsp = key.asString.beginsWith("ddsp_");
			var names = if (isDdsp) { [\sensor, \touchGate, \root] } { [\proximity, \timer, \freq] };
			var probeBus = Bus.audio(s, 3), disk = Buffer.alloc(s, 262144, 13), probe, rec, buses, envBus;
			s.sync;
			disk.write(path, "wav", "float", 0, 0, true);
			s.sync;
			probe = Synth(\tProbe, [\a, maps[names[0]].bus.index, \b, maps[names[1]].bus.index,
				\c, maps[names[2]].bus.index, \outBus, probeBus.index], env.prGetProxies[0].group, \addBefore);
			envBus = env.prGetProxies[2].bus.index;
			buses = [envBus, envBus + 1, flow.master.bus.index, flow.master.bus.index + 1,
				ctl.bus.index, gateProxy.bus.index, probeBus.index, probeBus.index + 1, probeBus.index + 2,
				env.prGetProxies[0].bus.index, env.prGetProxies[1].bus.index, maps[names[2]].bus.index];
			rec = Synth(\tRec, [\buf, disk.bufnum, \buses, buses], s.defaultGroup, \addToTail);
			s.sync;
			"TEST NODES % probe % rec % buses % mapping % groups %".format(key, probe.nodeID, rec.nodeID, buses,
				names.collect { |n| n -> maps[n].nodeID },
				(cont: env.prGetProxies[0].nodeID, gate: gateProxy.nodeID, custom: ctl.nodeID)).postln;
			s.queryAllNodes;
			0.5.wait;
			(rec: rec, probe: probe, disk: disk, bus: probeBus, env: env)
		};

		stopRec = { |h|
			h[\rec].free; h[\probe].free;
			s.sync;
			h[\disk].close; s.sync;
			h[\disk].free; h[\bus].free;
		};

		// rest, proximity without touch, touches and releases [duration s, level]
		gesture = [
			[3.0, 0], [2.0, 0.6], [2.0, 0.6], [1.0, 0.95], [1.0, 0.95], [1.5, 0.1], [1.0, 0.1],
			[0.1, 1], [1.5, 1], [0.1, 0.5], [2.0, 0.5], [0.1, 1], [0.5, 1], [0.3, 0], [2.0, 0],
			[0.1, 1], [6.0, 1], [0.3, 0], [1.5, 0],
			[0.1, 1], [0.3, 1], [0.1, 0], [0.5, 0], [0.1, 1], [0.3, 1], [0.1, 0], [0.5, 0],
			[0.1, 1], [0.3, 1], [0.1, 0], [1.0, 0],
			[3.0, 0.7], [1.0, 0.7], [0.1, 1], [2.0, 1], [0.5, 0], [3.0, 0]
		];
		#gestureBuf, gestureDur = makeBuf.(gesture);
		s.sync;

		case
		{ (mode == \taps) or: { mode == \orig } } {
			if (extra) {
				var h, a, b;
				sentire.soundEnvironmentSelector.selected = extraKey;
				4.wait; s.sync;
				h = record.(extraKey, out +/+ "extra_canopy_before_touch.wav");
				4.wait;
				#a, b = makeBuf.([[1.0, 0.6], [4.0, 0.6], [0.5, 0], [1.0, 0]]);
				s.sync;
				play.(a, h[\rec]);
				(b + 1).wait;
				stopRec.(h);
				if ("T_RELOAD".getenv == "1") {
					(folder +/+ "Sounds/06_ddsp_models.scd").load;
					3.wait; s.sync;
					"TEST RELOADED".postln;
					select.(\noSound);
					select.(extraKey);
					h = record.(extraKey, out +/+ "extra_canopy_after_reload.wav");
					4.wait;
					play.(a, h[\rec]);
					(b + 1).wait;
					stopRec.(h);
				};
			};
			sounds.do { |key|
				var h;
				select.(\noSound);
				select.(key);
				ctl.set(\buf, silent.bufnum, \t_go, 1);
				h = record.(key, out +/+ "%_%.wav".format(mode, key));
				1.wait;
				play.(gestureBuf, h[\rec]);
				if (mode == \taps) {
					1.wait;
					h[\env].prGetProxies[0].set(\reset, 1);
					s.sendBundle(s.latency, h[\rec].setMsg(\marker, 3));
					0.5.wait;
					h[\env].prGetProxies[0].set(\reset, 0);
					"TEST RESET % controls %".format(key, h[\env].prGetProxies[0].controlKeys).postln;
					(gestureDur - 1.5 + 1).wait;
				} {
					(gestureDur + 1).wait;
				};
				stopRec.(h);
				"TEST RECORDED %".format(key).postln;
			};
		}
		{ mode == \cpu } {
			sounds.do { |key|
				var cpu = List[], t0, t1, sampler;
				select.(\noSound);
				select.(key);
				t0 = now.();
				play.(gestureBuf);
				sampler = fork { loop { cpu.add([s.avgCPU, s.peakCPU]); 0.5.wait } };
				gestureDur.wait;
				sampler.stop;
				t1 = now.();
				"TEST CPU % % % avg % peak %".format(key, t0, t1,
					cpu.collect(_[0]).mean, cpu.collect(_[1]).maxItem).postln;
			};
		}
		{ mode == \switch } {
			var keys = sounds, all, disk, rec, dwell, dwellDur, sequence = List[], previous, buses, count;
			var baseline, warm, after, padded;
			all = [\forestPad, \harmonicSwarm, \mossAndMist, \whisperingCanopy,
				\ddsp_forestPad, \ddsp_harmonicSwarm, \ddsp_mossAndMist, \ddsp_whisperingCanopy];
			count = { s.sync; 1.wait; [s.numSynths, s.numGroups, s.numUGens] };
			#dwell, dwellDur = makeBuf.([[0.1, 0.6], [0.8, 0.6], [0.1, 1], [0.6, 1], [0.1, 0.6], [0.6, 0.6]]);
			s.sync;
			5.wait;
			baseline = count.();
			keys.do { |k| select.(k) };
			select.(\noSound);
			4.wait;
			warm = count.();
			"TEST PROC before".postln;
			2.wait;
			disk = Buffer.alloc(s, 262144, 13);
			s.sync;
			disk.write(out +/+ "switch.wav", "wav", "float", 0, 0, true);
			s.sync;
			buses = all.collect { |k|
				var i = SentireSoundEnvironment.all[k].prGetProxies[2].bus.index; [i, i + 1]
			}.flat;
			rec = Synth(\tRecSwitch, [\buf, disk.bufnum, \envs, buses,
				\other, [flow.master.bus.index, flow.master.bus.index + 1, ctl.bus.index, gateProxy.bus.index]],
				s.defaultGroup, \addToTail);
			s.sync; 1.wait;
			thisThread.randSeed = 7;
			previous = \noSound;
			100.do { |n|
				var key = keys.reject { |k| k == previous }.choose;
				previous = key;
				sequence.add(key);
				s.sendBundle(s.latency, rec.setMsg(\marker, n + 1),
					["/n_set", ctl.nodeID, \buf, dwell.bufnum, \rate, rate, \t_go, 1]);
				sentire.soundEnvironmentSelector.selected = key;
				"TEST SWITCH % % synths % at %".format(n + 1, key, s.numSynths, now.()).postln;
				(dwellDur + 0.2).wait;
			};
			1.wait;
			rec.free; s.sync; disk.close; s.sync;
			select.(\noSound);
			8.wait;
			after = count.();
			"TEST PROC after".postln;
			"TEST COUNTS baseline % warm % after % [synths, groups, ugens]".format(baseline, warm, after).postln;
			File.use(out +/+ "switch_sequence.txt", "w", { |f| sequence.do { |k| f.write(k.asString ++ "\n") } });
			2.wait;
		}
		// timing at the synth inputs after switches have reordered the nodes
		{ mode == \after } {
			var all = [\forestPad, \harmonicSwarm, \mossAndMist, \whisperingCanopy, \noSound,
				\ddsp_forestPad, \ddsp_harmonicSwarm, \ddsp_mossAndMist, \ddsp_whisperingCanopy];
			var short, shortDur, previous = \noSound, n = 0;
			#short, shortDur = makeBuf.([[0.5, 0], [1.0, 0.6], [1.0, 0.6]] ++
				(5.collect { [[0.1, 1], [0.8, 1], [0.3, 0.2], [0.7, 0.2]] }.flatten(1)) ++ [[1.0, 0]]);
			s.sync;
			thisThread.randSeed = ("T_SEED".getenv ? "1").asInteger;
			sounds.do { |key|
				var h, path;
				12.do {
					previous = all.reject { |k| (k == previous) or: { k == key } }.choose;
					sentire.soundEnvironmentSelector.selected = previous;
					n = n + 1;
					1.0.wait;
				};
				sentire.soundEnvironmentSelector.selected = key;
				previous = key;
				n = n + 1;
				4.wait; s.sync;
				h = record.(key, out +/+ "after_%.wav".format(key));
				1.wait;
				play.(short, h[\rec]);
				(shortDur + 1).wait;
				stopRec.(h);
				"TEST RECORDED % after % switches".format(key, n).postln;
			};
		}
		{ mode == \boot } {
			var good = "T_GOOD".getenv, models = "SENTIRE_DDSP_MODELS".getenv;
			var check = { |label|
				var listed = sentire.soundEnvironmentSelector.all.select { |k| k.asString.beginsWith("ddsp_") };
				"TEST SELECTOR % %".format(label, listed).postln;
				listed.do { |key|
					select.(key);
					"TEST CHECK % % selected % nodes %".format(label, key, sentire.soundEnvironmentSelector.selected,
						SentireSoundEnvironment.all[key].prGetProxies.collect(_.isPlaying)).postln;
				};
			};
			check.("first");
			if (good.notNil) {
				// replace the bad files (in the test's own folder) and load the patch again
				["forestPad", "harmonicSwarm", "mossAndMist", "whisperingCanopy"].do { |name|
					("cp % %".format((good +/+ name ++ ".ts").quote, (models +/+ name ++ ".ts").quote)).unixCmdGetStdOut;
				};
				select.(\noSound);
				(folder +/+ "Sounds/06_ddsp_models.scd").load;
				3.wait; s.sync;
				check.("reload");
				select.(\noSound);
			};
			SentireSoundEnvironment.all.keys.asArray.sort.select { |k| k.asString.beginsWith("ddsp_") }.do { |key|
				var h;
				select.(key);
				h = record.(key, out +/+ "boot_%.wav".format(key));
				play.(gestureBuf, h[\rec]);
				12.wait;
				stopRec.(h);
			};
		};
		"TEST DONE".postln;
	} { |error|
		error.reportError;
		"TEST FAILED %".format(error.errorString).postln;
	};
	try { g.controller.oscInterface.stopFrontend };
	1.wait;
	Server.default.quit;
	3.wait;
	0.exit;
}.play(AppClock);
)
