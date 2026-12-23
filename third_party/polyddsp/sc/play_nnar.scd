// Play an exported model with the mouse.
//
// Needs SuperCollider with the nn.ar extension. Start SuperCollider with the
// environment variable OMP_NUM_THREADS=1; otherwise the model uses many cores.
//
// Left-right: distance of the hand (sensor). Mouse button: touch; every touch
// moves to the next root pitch.
(
var path = "/path/to/forestPad.ts";     // <- your exported file
s.options.sampleRate = 48000;           // the only rate the model supports
s.waitForBoot {
	NN.load(\ddsp, path);
	s.sync;
	~ddsp = { |amp = 0.5|
		var gate = K2A.ar(MouseButton.kr(0, 1, 0));
		var sensor = K2A.ar(MouseX.kr(0, 1));
		var root = Select.ar(PulseCount.ar(gate) % 4, DC.ar([130.81, 146.83, 174.61, 196]));
		// The root changes about 2 ms before the touch starts, because K2A ramps
		// the gate and the model delays it. In the recordings both change together.
		var sig = NN(\ddsp, \forward).ar(
			[root, sensor, gate],
			bufferSize: 1024,           // a power of two, at least the audio driver block
			warmup: 4,
			attributes: [reset: \reset.kr(0)]   // ~ddsp.set(\reset, 1), then 0
		);
		Limiter.ar(Sanitize.ar(sig) * amp, 0.95) ! 2;
	}.play;
	"playing; ~ddsp.free to stop".postln;
};
)
