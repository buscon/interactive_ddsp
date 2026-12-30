// Compile the NRT SynthDefs from the unmodified Sentire sound files (loaded, not retyped).
// Needs the Sentire classes in sclang's class path. No server is booted.
(
var out = "SIM_OUT".getenv, sounds = "SIM_SOUNDS".getenv.split($ );
~capture = { |key, source, touchSource, mapping|
	(src: source, tch: touchSource, env: mapping[\proximity].slotAt(\warp).env)
};
try { sounds.do { |entry|
	var name, path, text, parts, notes, stem, ctl;
	#name, path = entry.split($:);
	text = File.readAllString(path);
	// the only change: the constructor call returns its arguments instead of making proxies
	text = text.replace("SentireSoundEnvironment(", "~capture.(");
	~scaleFreq = nil; ~scaleFreqs = nil;
	parts = text.interpret;
	notes = ~scaleFreqs ?? { ~scaleFreq };
	("NOTES " ++ name ++ " " ++ notes.collect(_.asString).join(" ")).postln;

	// control signals of one scenario -> audio buses 10..13; buses 2, 3: proximity, timer
	SynthDef((name ++ "_ctl").asSymbol, {
		var sensor, root, touch, prox, timer;
		#sensor, root, touch = PlayBuf.ar(3, \buf.ir(0), 1);
		prox = IEnvGen.ar(parts[\env], sensor);
		timer = Sweep.ar(touch) * touch;
		Out.ar(10, [prox, timer, root, touch]);
		Out.ar(2, [prox, timer]);
	}).writeDefFile(out);

	[\continuous, \touch].do { |which|
		SynthDef((name ++ "_" ++ which).asSymbol, {
			var sig;
			RandSeed.ir(1, \seed.ir(1)); // first, so that every generator of the synth follows it
			sig = if(which == \continuous) {
				parts[\src].value
			} {
				// Sentire's own five-voice wrapper
				SentireSoundEnvironment.newCopyArgs.prCreateTouchProxySource(parts[\tch]).value
			};
			sig = sig.asArray.flat;
			// as ProxySynthDef folds a nested signal to the proxy's two channels
			if(sig.size > 2) { sig = NumChannels.ar(sig, 2, true) };
			Out.ar(0, sig);
		}).writeDefFile(out);
	};
};
"DEFS_WRITTEN".postln;
} { |error| error.reportError; 1.exit };
0.exit;
)
