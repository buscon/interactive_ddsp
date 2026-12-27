// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) the Sentire contributors
// This file uses the Sentire classes (GPLv3) and is under GPLv3 (see LICENSE
// next to it). third_party/polyddsp is MIT, except the files in sc/sentire/
// marked GPL-3.0-only.
//
// Records a Sentire sound in the 13-channel format of README_MULTIVOICE.md,
// driven by a simulated proximity sensor. Start it with record_sentire.sh;
// how to use it: docs/RECORDING.md.
//
//   SENTIRE_DIR     Sentire checkout (required)
//   RECORD_FOLDER   output folder, absolute, one per sound (required)
//   RECORD_SOUND    file name in Sounds/ without .scd (default 02_forestPad)
//   RECORD_KEY      key of its SentireSoundEnvironment (known for the three
//                   sounds below)
//   RECORD_TAKES    number of takes, at least 2 (default 20)
//   RECORD_SECONDS  length of the curve of a take, at least 30 (default 60)
//   RECORD_PORT     scsynth port (default 57131)
//
// A take is one sensor curve: a fixed block of probe touches and a random part
// (holds, ramps, touches), seeded by the take number. Val takes are 4, 11, 17
// (the last take if there are fewer than 4), test takes 7, 14, 20, the others
// train. A take is recorded to .aiff.part, renamed, and its .json is written
// last; takes that have both are not recorded again.
//
// sclang exits with 0 on success and 1 on failure.
(
var soundKeys = (
	'02_forestPad': \forestPad,
	'03_harmonicSwarm': \harmonicSwarm,
	'05_moss_and_mist': \mossAndMist
);
var env = { arg name, default;
	var value = name.getenv;
	if (value.isNil or: { value.isEmpty }) { default } { value };
};
var sentireDir = env.("SENTIRE_DIR");
var folder = env.("RECORD_FOLDER");
var stem = env.("RECORD_SOUND", "02_forestPad");
var key = env.("RECORD_KEY") ?? { soundKeys[stem.asSymbol] };
var nTakes = env.("RECORD_TAKES", "20").asInteger;
var seconds = env.("RECORD_SECONDS", "60").asFloat;
var port = env.("RECORD_PORT", "57131").asInteger;

var sampleRate = 48000, blockSize = 64, serverLatency = 0.4, nChannels = 13;
var controlRate = 100, baseSeed = 3000;
var settle = 4, lead = 1, tail = 5;
var silentPeak = 0.001, touchThreshold = 0.98, touchRise = 0.1;
var channelMap = "0,1 master L/R | 2,3 sound environment L/R before effects (continuous+touch) | 4,5 continuous L/R | 6,7 touch L/R | 8 sensor 0..1 | 9 touch gate 0/1 | 10 root Hz | 11 mapped proximity | 12 timer s";

var sentire, server, privateServer, rec, controlFunction;
var takeName, splitOf, pieceDur, probePieces, drawRandom, randomPieces, makeCurve;
var sidecarsIn, writeSplits, peaks;

takeName = { arg num; "curve_%".format(num.asString.padLeft(3, "0")) };

splitOf = { arg num;
	var val = [4, 11, 17].select { arg n; n <= nTakes };
	if (val.isEmpty) { val = [nTakes] };
	if (val.includes(num)) { "val" } {
		if ([7, 14, 20].includes(num)) { "test" } { "train" }
	};
};

// A piece is [type, segments, long touch]; a segment is [duration s, target level].
pieceDur = { arg piece; piece[1].sum { arg seg; seg[0] } };

// the same for every take; even takes end it with a touch from level 0.6,
// odd takes with a step that stays below the touch threshold
probePieces = { arg withLevel;
	var touch = { arg hold; ["touch", [[touchRise, 1.0], [hold, 1.0], [touchRise, 0.0]], false] };
	var rest = { arg dur; ["rest", [[dur, 0.0]], false] };
	[rest.(3.5), touch.(0.5), rest.(2.5), touch.(1.5), rest.(2.5),
		if (withLevel) {
			["touch", [[0.5, 0.6], [2.0, 0.6], [0.1, 1.0], [1.0, 1.0], [0.1, 0.0]], false]
		} {
			["step", [[0.05, 0.9], [1.5, 0.9], [0.05, 0.0]], false]
		}
	];
};

drawRandom = { arg level;
	var target, hold;
	switch ([\hold, \ramp, \touch].wchoose([0.3, 0.5, 0.2]))
	{ \hold } { ["hold", [[exprand(0.5, 6.0), level]], false] }
	{ \ramp } {
		target = if (0.15.coin) { 0.0 } { rrand(0.0, 0.95) };
		["ramp", [[exprand(0.3, 10.0), target]], false];
	}
	{ \touch } {
		hold = if (0.5.coin) { rrand(5.0, 40.0) } { rrand(0.3, 3.0) };
		["random_touch", [[touchRise, 1.0], [hold, 1.0], [touchRise, 0.0]], hold >= 5.0];
	};
};

// random pieces filling `dur` seconds and ending at 0, or nil if they do not
// hold 2 touches (and, where asked, one of at least 5 s)
randomPieces = { arg dur, needLong;
	var pieces = List[], t = 0.0, level = 0.0, piece, tries, candidate;
	var stuck = false;
	while { ((dur - 1.0) - t) > 0.001 and: { stuck.not } } {
		piece = nil;
		tries = 0;
		while { piece.isNil and: { tries < 50 } } {
			candidate = drawRandom.(level);
			if (pieceDur.(candidate) <= ((dur - 1.0) - t)) { piece = candidate };
			tries = tries + 1;
		};
		if (piece.isNil) { stuck = true } {
			pieces.add(piece);
			level = piece[1].last[1];
			t = t + pieceDur.(piece);
		};
	};
	pieces.add(["ramp", [[dur - t, 0.0]], false]);
	if ((pieces.count { arg p; p[0] == "random_touch" } >= 2)
		and: { needLong.not or: { pieces.any { arg p; p[2] } } }) { pieces } { nil };
};

// sensor values of one take at controlRate. Sets the seed of the running thread.
makeCurve = { arg num;
	var withLevel = num.even, probe, bodyDur, needLong, random, attempt = 0, seed;
	var levels = List[0.0], times = List[], envelope, values, hash = 0, firstTouch = 3.5;
	var rest = ["rest", [[2.5, 0.0]], false], pieces;

	probe = probePieces.(withLevel);
	bodyDur = seconds - probe.sum { arg p; pieceDur.(p) } - pieceDur.(rest);
	needLong = (splitOf.(num) != "train") and: { bodyDur >= 8 };
	while { random.isNil and: { attempt < 500 } } {
		seed = baseSeed + num + (100 * attempt);
		thisThread.randSeed = seed;
		random = randomPieces.(bodyDur, needLong);
		attempt = attempt + 1;
	};
	if (random.isNil) { Error("no valid curve for take %; use longer takes".format(num)).throw };

	pieces = if (withLevel) {
		probe ++ [rest] ++ random.asArray
	} {
		firstTouch = seconds - probe.sum { arg p; pieceDur.(p) } + 3.5;
		[rest] ++ random.asArray ++ probe
	};
	pieces.do { arg piece;
		piece[1].do { arg seg; times.add(seg[0]); levels.add(seg[1]) };
	};
	envelope = Env(levels.asArray, times.asArray, \lin);
	values = FloatArray.fill((seconds * controlRate).round.asInteger, { arg i;
		envelope.at(i / controlRate)
	});
	values.do { arg v; hash = (hash * 31 + (v * 10000).round.asInteger) % 2147483647 };
	(num: num, name: takeName.(num), split: splitOf.(num), seed: seed, values: values,
		hash: hash.asString, firstTouch: firstTouch);
};

// the finished takes in the folder, as parsed sidecars
sidecarsIn = {
	(folder +/+ "*.json").pathMatch
	.reject { arg p; ["splits.json", "phases.json"].includesEqual(p.basename) }
	.select { arg p; File.exists(p.splitext[0] ++ ".aiff") }
	.collect { arg p; File.readAllString(p).parseYAML };
};

// splits.json lists only takes that have been recorded
writeSplits = {
	var done = sidecarsIn.value, lists = ();
	["train", "val", "test"].do { arg split;
		lists[split.asSymbol] = done.select { arg j; j["split"] == split }
			.collect { arg j; j["curve"] }.sort;
	};
	File.use(folder +/+ "splits.json", "w", { arg file;
		file.write("{\n" ++ ["train", "val", "test"].collect { arg split;
			"  %: [%]".format(split.quote,
				lists[split.asSymbol].collect(_.quote).join(", "));
		}.join(",\n") ++ "\n}\n");
	});
	lists;
};

// peaks of master, continuous and touch layer between two times
peaks = { arg path, from, to;
	var sf = SoundFile.openRead(path), res = [0.0, 0.0, 0.0], remaining, frames, chunk;
	if (sf.isNil) { Error("cannot read %".format(path)).throw };
	sf.seek((from * sampleRate).asInteger, 0);
	remaining = ((to - from) * sampleRate).asInteger;
	while { remaining > 0 } {
		frames = sampleRate.min(remaining);
		chunk = FloatArray.newClear(frames * sf.numChannels);
		sf.readData(chunk);
		(chunk.size div: sf.numChannels).do { arg i;
			[0, 4, 6].do { arg ch, k;
				var j = i * sf.numChannels + ch;
				var v = chunk[j].abs.max(chunk[j + 1].abs);
				if (v.isNaN) { Error("NaN in %".format(path)).throw };
				res[k] = res[k].max(v);
			};
		};
		remaining = remaining - frames;
	};
	sf.close;
	res;
};

// plays a buffer of sensor values when t_go is set; holds the last value
controlFunction = {
	var buf = \buf.kr(0);
	var rate = \rate.kr(100);
	var pos = Sweep.kr(\t_go.tr(0), rate).clip(0, BufFrames.kr(buf) - 1);
	K2A.ar(BufRd.kr(1, buf, pos, 0, 2));
};

Routine {
	var code = 0;
	try {
		var waited = 0, soundFile, soundHash, curves, silentBuf, processing, ctl;
		var environment, contLayer, touchLayer, envSum, mapNodes, fq, proxNode, timerNode;
		var touchGate, masterOut, lists;

		if (sentireDir.isNil or: { folder.isNil }) {
			Error("set SENTIRE_DIR and RECORD_FOLDER").throw;
		};
		if (stem == "01_canopy" or: { key.asString == "whisperingCanopy" }) {
			Error("whisperingCanopy is not supported: its training also needs phases.json, which this recorder cannot write").throw;
		};
		if (key.isNil) { Error("set RECORD_KEY for the sound %".format(stem)).throw };
		key = key.asSymbol;
		soundFile = sentireDir +/+ "Sounds" +/+ (stem ++ ".scd");
		if (File.exists(sentireDir +/+ "main-headless.scd").not) {
			Error("no main-headless.scd in %".format(sentireDir)).throw;
		};
		if (File.exists(soundFile).not) { Error("% not found".format(soundFile)).throw };
		if (nTakes < 2) { Error("RECORD_TAKES must be at least 2").throw };
		if (seconds < 30) { Error("RECORD_SECONDS must be at least 30").throw };
		if (folder.split($/).any { arg part; part.toLower == "test" or: { part == "830737" } }) {
			Error("the training loader refuses this folder name: %".format(folder)).throw;
		};
		// nothing is written before the takes already in the folder are checked
		curves = (1..nTakes).collect { arg num; makeCurve.(num) };
		// takes of an earlier run must belong to the same recording
		sidecarsIn.value.do { arg j;
			var curve = curves.detect { arg c; c[\name] == j["curve"] };
			if (j["sound"] != stem) {
				Error("% holds takes of another sound; use a new folder".format(folder)).throw;
			};
			if (curve.notNil and: { curve[\hash] != j["curve_hash"] or: { curve[\split] != j["split"] } }) {
				Error("% was recorded with other settings; use a new folder".format(j["curve"])).throw;
			};
		};
		// makeCurve leaves a fixed seed behind; Sentire draws its front-end id
		// (a folder in /tmp) from the same generator
		thisThread.randSeed = Date.getDate.rawSeconds.asInteger;

		File.mkdir(folder +/+ "proximity_curves");

		// a private server, so other SuperCollider instances are not touched
		privateServer = Server(\recordSentire, NetAddr("127.0.0.1", port));
		Server.default = s = privateServer;
		(sentireDir +/+ "main-headless.scd").load;
		while { (g.isNil or: { g.controller.isNil }) and: { waited < 60 } } {
			0.5.wait;
			waited = waited + 0.5;
		};
		if (g.isNil or: { g.controller.isNil }) { Error("Sentire not ready after 60 s").throw };
		sentire = g.controller;
		server = Server.default;

		// Sentire loads the sounds in the background and sets server.latency
		// back to its own value only when that is finished
		waited = 0;
		while {
			(server.latency != serverLatency
				or: { SentireSoundEnvironment.all.isNil }
				or: { SentireSoundEnvironment.all[key].isNil })
			and: { waited < 90 }
		} {
			0.5.wait;
			waited = waited + 0.5;
		};
		if (server.sampleRate != sampleRate) {
			Error("the server runs at % Hz, % is needed".format(server.sampleRate, sampleRate)).throw;
		};
		if (server.latency != serverLatency) {
			Error("server.latency is %, expected %".format(server.latency, serverLatency)).throw;
		};
		if (server.options.blockSize != blockSize) {
			Error("blockSize is %, expected %".format(server.options.blockSize, blockSize)).throw;
		};

		// load the sound file again while not selected: other files in Sounds/
		// may have redefined the same key
		sentire.soundEnvironmentSelector.selected = \noSound;
		2.wait;
		soundFile.load;
		2.wait;
		server.sync;
		if (SentireSoundEnvironment.all[key].isNil) {
			Error("% does not define the sound %".format(soundFile, key)).throw;
		};
		sentire.soundEnvironmentSelector.selected = key;
		2.wait;
		server.sync;
		// switching sounds can leave a NaN in the effects chain: restart it
		sentire.effects.proxy.free;
		2.wait;
		sentire.effects.proxy.send;
		3.wait;
		server.sync;

		soundHash = ("sha256sum " ++ soundFile.shellQuote).unixCmdGetStdOut.split($ )[0];
		if (soundHash.size != 64) { Error("sha256sum failed for %".format(soundFile)).throw };

		curves.do { arg c;
			File.use(folder +/+ "proximity_curves" +/+ (c[\name] ++ ".csv"), "w", { arg file;
				file.write("time_s,sensor\n");
				c[\values].do { arg v, i;
					file.write("%,%\n".format((i / controlRate).round(0.0001), v.round(0.0001)));
				};
			});
			c[\buffer] = Buffer.sendCollection(server, c[\values] ++ FloatArray[0.0], 1);
		};

		silentBuf = Buffer.sendCollection(server, FloatArray[0, 0], 1);
		server.sync;
		sentire.simulateProximityCustomFunction(\soundSeries, controlFunction);
		server.sync;
		processing = sentire.signalFlow.proximityDetection.sensorProcessing;
		ctl = processing.customSignal.proxy;
		ctl.set(\buf, silentBuf.bufnum, \rate, controlRate, \t_go, 1);

		environment = SentireSoundEnvironment.all[key];
		// prGetProxies = [continuous, touch, their sum]
		contLayer = environment.prGetProxies[0];
		touchLayer = environment.prGetProxies[1];
		envSum = environment.prGetProxies[2];
		mapNodes = environment.instVarAt(\mappingNodes);  // has no accessor
		fq = mapNodes[\freq];
		proxNode = mapNodes[\proximity];
		timerNode = mapNodes[\timer];
		touchGate = sentire.signalFlow.proximityDetection.touchProxy.proxy;
		masterOut = sentire.signalFlow.master;
		if ([contLayer, touchLayer, envSum, fq, proxNode, timerNode, touchGate, masterOut, ctl]
			.any(_.isNil)) {
			Error("the sound needs a touch source and the mappings proximity, freq and timer").throw;
		};

		// fix the node order, so that the delay between channels is the same
		// in every session (Sentire leaves the place of the touch gate open)
		proxNode.group.moveToHead(server.defaultGroup);
		touchLayer.group.moveBefore(envSum.group);
		contLayer.group.moveBefore(touchLayer.group);
		timerNode.group.moveBefore(contLayer.group);
		fq.group.moveBefore(timerNode.group);
		// the gate comes one block after the sensor when the recorded sensor and
		// then the gate are at the tail, behind Sentire's touch detection
		ctl.group.moveToTail(server.defaultGroup);
		touchGate.group.moveToTail(server.defaultGroup);
		server.sync;
		1.wait;

		curves.do { arg curve;
			var base = "%_%".format(stem, curve[\name]);
			var path = folder +/+ base ++ ".aiff";
			var partPath = path ++ ".part";
			var sidecar = folder +/+ base ++ ".json";
			var prepared = false, waitedRec = 0, t0, curveStart, recEnd, peak;

			if (File.exists(path) and: { File.exists(sidecar) }) {
				"record: % already recorded".format(base).postln;
			} {
				"record: % (%)".format(base, curve[\split]).postln;
				[partPath, path, sidecar].do { arg p; if (File.exists(p)) { File.delete(p) } };

				ctl.set(\buf, silentBuf.bufnum, \t_go, 1);
				settle.wait;

				// one recorder node for all channels: they share the sample clock
				rec = RecNodeProxy.audio(server, nChannels);
				rec.source = {
					[
						masterOut.ar(2),
						envSum.ar(2),
						contLayer.ar(2),
						touchLayer.ar(2),
						ctl.ar(1),
						touchGate.ar(1),
						fq.ar(1),
						proxNode.ar(1),
						timerNode.ar(1)
					].flat
				};
				2.wait;
				server.sync;
				rec.group.moveToTail(server.defaultGroup);
				server.sync;
				// these two methods are added by Sentire (Extensions/SystemOverwrites)
				rec.openWithCallback(partPath, "aiff", "float", {
					rec.recordNoSchedWithCallback(true, { prepared = true });
				});
				while { prepared.not and: { waitedRec < 10 } } {
					0.1.wait;
					waitedRec = waitedRec + 0.1;
				};
				if (prepared.not) { Error("the recorder did not start").throw };

				rec.resume;
				t0 = SystemClock.seconds;
				lead.wait;
				curveStart = (SystemClock.seconds - t0).round(0.001);
				ctl.set(\buf, curve[\buffer].bufnum, \rate, controlRate, \t_go, 1);
				seconds.wait;
				tail.wait;
				recEnd = (SystemClock.seconds - t0).round(0.001);
				rec.close;
				1.wait;
				rec.clear;
				rec = nil;
				ctl.set(\buf, silentBuf.bufnum, \t_go, 1);

				// returns only when mv has finished
				("mv -f " ++ partPath.shellQuote ++ " " ++ path.shellQuote).unixCmdGetStdOut;
				if (File.exists(path).not) { Error("could not rename %".format(partPath)).throw };

				// from the first probe touch, long enough for a delayed onset
				peak = peaks.(path, curveStart + curve[\firstTouch], curveStart + curve[\firstTouch] + 2.5);
				if (peak.any { arg p; p < silentPeak }) {
					Error("% is silent (peaks of master, continuous, touch: %)".format(base, peak)).throw;
				};
				"record: % done, peaks of master, continuous, touch: %".format(base, peak).postln;

				File.use(sidecar, "w", { arg file;
					var pairs = [
						["sound", stem.quote],
						["curve", curve[\name].quote],
						["split", curve[\split].quote],
						["seed", curve[\seed]],
						["curve_hash", curve[\hash].quote],
						["curve_start_s", curveStart],
						["curve_dur_s", seconds],
						["recording_end_s", recEnd],
						["sampleRate_Hz", sampleRate],
						["blockSize", blockSize],
						["serverLatency_s", serverLatency],
						["rangeScale", sentire.rangeScale],
						["sound_file_sha256", soundHash.quote],
						["n_channels", nChannels],
						["channels", channelMap.quote]
					];
					file.write("{\n" ++ pairs.collect { arg p;
						"  %: %".format(p[0].quote, p[1]);
					}.join(",\n") ++ "\n}\n");
				});
				writeSplits.value;
			};
		};

		lists = writeSplits.value;
		if (lists[\train].isEmpty or: { lists[\val].isEmpty }) {
			Error("there is no train or no val take in %".format(folder)).throw;
		};
		"record: done, files are in %".format(folder).postln;
	} { arg error;
		code = 1;
		error.reportError;
		"record: FAILED".error;
	};

	if (rec.notNil) { try { rec.close; rec.clear } };
	if (sentire.notNil) {
		try { sentire.oscInterface.stopFrontend };
	};
	// not Server.default: before the private server exists that is another one
	if (privateServer.notNil) { try { privateServer.quit } };
	2.wait;
	code.exit;
}.play(AppClock);
)
