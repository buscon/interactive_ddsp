// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) the Sentire contributors
// The note-picking code comes from the Sentire sounds (GPLv3). It was adapted
// in December 2026 to feed DDSP models. This file is under GPLv3 (see LICENSE
// next to it). third_party/polyddsp is MIT, except the files in sc/sentire/
// marked GPL-3.0-only.
//
// Trained DDSP models as Sentire sound environments.
//
// Copy this file into Sentire's Sounds/ folder. It adds \ddsp_forestPad,
// \ddsp_harmonicSwarm, \ddsp_mossAndMist and \ddsp_whisperingCanopy.
// The models are read from ~/sentire-models/, or from the folder named by the
// environment variable SENTIRE_DDSP_MODELS. See docs/SENTIRE.md.
(
var bufferSize = 1024;      // nn.ar block: a power of two, at least the driver block
var alignDelay = 192;       // D: touch gate delay in samples, to line up with the sensor
var rootExtraDelay = 64;    // the root changes this many samples after the touch gate
var sampleRate = 48000;     // the only rate the models support

// forkIfNeeded: NN.load has to wait for the server. Inside Sentire's loader
// this runs in place, so the sounds exist when the file has been loaded.
forkIfNeeded {
	try {
		var nnClass = \NN.asClass;  // no direct reference: parses without nn.ar
		var folder, delayed, pentatonic, demandRoot, sounds;

		folder = "SENTIRE_DDSP_MODELS".getenv;
		if (folder.isNil or: { folder.isEmpty }) {
			folder = Platform.userHomeDir +/+ "sentire-models";
		};
		folder = folder.standardizePath;

		delayed = { arg signal, samples;
			DelayN.ar(signal, (samples + 1) / sampleRate, (samples + 0.5) / sampleRate)
		};

		pentatonic = { arg baseFreq;
			Scale.minorPentatonic.degrees.collect { arg degree; baseFreq * (2 ** (degree / 12)) }
		};

		// the note sequence of the original sounds: a new note at every touch
		demandRoot = { arg scaleFreqs;
			Demand.ar(
				\touch.ar(1), 0,
				Dseq([Dxrand(scaleFreqs, 3)] ++
					[Dstutter(Drand([1, 2, 3], 1), Drand(scaleFreqs, 1))], inf)
			)
		};

		// [environment key, model file, function building the root frequency]
		sounds = [
			[\ddsp_forestPad, "forestPad.ts", {
				var scaleFreqs = pentatonic.(210);
				var freq = demandRoot.(scaleFreqs);
				Select.ar(freq > 1.0, [K2A.ar(scaleFreqs[0]), freq]);
			}],
			[\ddsp_harmonicSwarm, "harmonicSwarm.ts", {
				var baseFreqs = pentatonic.(100);
				var scaleFreqs = (baseFreqs * 1.5) ++ baseFreqs ++ (baseFreqs * 2);
				var freq = demandRoot.(scaleFreqs);
				Select.ar(freq > 1.0, [K2A.ar(scaleFreqs[scaleFreqs.size / 3]), freq]);
			}],
			[\ddsp_mossAndMist, "mossAndMist.ts", {
				var scaleFreqs = pentatonic.(110);
				var freq = demandRoot.(scaleFreqs);
				Select.ar(freq > 1.0, [K2A.ar(scaleFreqs[0]), freq]);
			}],
			// as the original whisperingCanopy: no fallback note
			[\ddsp_whisperingCanopy, "whisperingCanopy.ts", {
				demandRoot.(pentatonic.(110));
			}]
		];

		case
		{ nnClass.isNil } {
			"Sentire DDSP: nn.ar is not installed, no DDSP sounds added".warn;
		}
		{ Server.default.sampleRate.notNil and: { Server.default.sampleRate != sampleRate } } {
			"Sentire DDSP: the models need % Hz, no DDSP sounds added".format(sampleRate).warn;
		}
		{
			sounds.do { arg sound;
				var key = sound[0], path = folder +/+ sound[1], rootFunc = sound[2];
				var modelKey = ("sentire_" ++ key).asSymbol;
				var isDefined = {
					SentireSoundEnvironment.all.notNil
					and: { SentireSoundEnvironment.all[key].notNil }
				};
				var wasDefined = isDefined.value;

				if (File.exists(path).not) {
					"Sentire DDSP: % not added, model file % not found".format(key, path).warn;
				} {
					try {
						// loaded every time: sclang remembers models across server reboots
						nnClass.load(modelKey, path);

						// check first: the environment is registered before its
						// source is built, so a wrong model would leave it broken
						// (NN throws here if there is no forward method)
						if (nnClass.new(modelKey, \forward).numInputs != 3
							or: { nnClass.new(modelKey, \forward).numOutputs != 1 }
							or: { nnClass.new(modelKey).attrIdx(\reset).isNil }) {
							Error("% needs forward with 3 inputs and 1 output, and the attribute reset"
								.format(path)).throw;
						};

						SentireSoundEnvironment(key,
							source: {
								var sensor = \sensor.ar(0);
								var touchGate = \touchGate.ar(0);
								var root = \root.ar(0);
								var mono = nnClass.new(modelKey, \forward).ar(
									[root, sensor, touchGate],
									bufferSize,
									attributes: [reset: \reset.kr(0)]  // > 0.5 restarts the model
								);
								mono ! 2;
							},
							mapping: (
								// identity: the sensor before the sound's own proximity curve
								sensor: SentireEnvelope([0, 1], \lin),
								touchGate: { delayed.(\touch.ar(0), alignDelay) },
								root: { delayed.(rootFunc.value, alignDelay + rootExtraDelay) }
							)
						);
						"Sentire DDSP: added %".format(key).postln;
					} { arg error;
						"Sentire DDSP: % not added: %".format(key, error.errorString).warn;
						// drop a half-built entry, but never one that existed before
						if (wasDefined.not and: { isDefined.value }) {
							SentireSoundEnvironment.all.removeAt(key);
							SentireSoundEnvironment.changed;
						};
					};
				};
			};
		};
	} { arg error;
		"Sentire DDSP: no DDSP sounds added: %".format(error.errorString).warn;
	};
};
)
