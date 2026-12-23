// Runs an exported model inside scsynth, without real time and without any audio
// device (scsynth -N). Started by scripts/check_nnar_scsynth.py, which makes the
// input file and compares the output with Python.
//
// Environment variables, all absolute paths:
//   NNAR_TS   the model
//   NNAR_IN   48 kHz float file, 3 channels: root Hz, sensor 0..1, touch gate
//   NNAR_OUT  output folder; one raw float32 file per buffer size is written
//   NNAR_BUFFERS  buffer sizes, for example "64 512 2048"
(
var ts = "NNAR_TS".getenv, input = "NNAR_IN".getenv, outDir = "NNAR_OUT".getenv;
var sizes = ("NNAR_BUFFERS".getenv ? "64").split($ ).collect(_.asInteger);
var info = outDir +/+ "model_info.yaml";
var seconds = SoundFile.use(input, { |f| f.duration });
var render = { |score, out|
	var done = Condition.new, code;
	score.recordNRT(
		oscFilePath: outDir +/+ "score.osc", outputFilePath: out, inputFilePath: input,
		sampleRate: 48000, headerFormat: "raw", sampleFormat: "float",
		options: ServerOptions.new.numInputBusChannels_(3).numOutputBusChannels_(1)
			.sampleRate_(48000).blockSize_(64).memSize_(65536),
		action: { |result| code = result; done.unhang });
	done.hang;
	if (code != 0) { "NNAR TEST FAILED: scsynth exit code %".format(code).postln; 1.exit };
};

fork {
	// First run: only load the model, so that nn.ar describes it in a file.
	// (nn.ar crashes scsynth if /nn_load is sent without a file name for this.)
	render.(Score([
		[0.0, ["/cmd", "/nn_load", 0, ts, info]],
		[0.1, ["/c_set", 0, 0]]
	]), outDir +/+ "load.raw");
	if (File.exists(info).not) { "NNAR TEST FAILED: the model did not load".postln; 1.exit };

	sizes.do { |size|
		var def, load;
		NN.nrt(info) {
			var model = NN.load(\model, ts), method = NN(\model, \forward);
			"model: % inputs, % output, % Hz".format(method.numInputs,
				method.numOutputs, model.info.sampleRate).postln;
			load = model.loadMsg(infoFile: outDir +/+ "model_info_%.yaml".format(size));
			def = SynthDef(\nnar_nrt, {
				Out.ar(0, method.ar(SoundIn.ar([0, 1, 2]), bufferSize: size));
			});
		};
		render.(Score([
			[0.0, load],
			[0.0, ["/d_recv", def.asBytes]],
			[0.0, ["/s_new", "nnar_nrt", 1000, 0, 0]],
			[seconds, ["/c_set", 0, 0]]
		]), outDir +/+ "out_%.raw".format(size));
	};
	"NNAR TEST DONE".postln;
	0.exit;
};
)
