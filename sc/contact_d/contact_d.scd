// Contact D, 3-channel model in nn.ar: shared parts of live.scd, replay.scd and
// test_live.scd. Evaluating this file returns an Event; it starts nothing itself.
// Use lib[\load].(...), not lib.load(...): an Event would pass itself as first argument.
// Usage and limits: docs/contact_d/live.md
(
var block = 480;     // model frame, samples at 48 kHz
var timeout = 0.20;  // seconds without a packet before tracking counts as lost
var hold, tracker, load, liveDef, replayDef, listen;

// Control rate to audio rate WITHOUT interpolation, one control block late.
// A plain K2A ramps, and the model would read a distance that was never measured.
// All three inputs must be audio rate: nn.ar decides the rate from the first one.
hold = { |x| Latch.ar(K2A.ar(x), Impulse.ar(ControlRate.ir)) };

// Gong rule of the installation, rewritten from the behaviour of dance_contact.scd
// (uwb_synth commit 811bca4): three consecutive readings <= 0.70 m arm it, then two
// consecutive readings above 0.70 m fire it once. An invalid reading or a gap of
// 0.20 s or more disarms it. /uwb/strike is NOT used: it follows a different rule.
// Returns { |distance, now| [valid, proximity, fire] }, called once per packet.
tracker = {
    var near = 0, far = 0, armed = false, last;
    { |distance, now|
        var ok = distance.isNumber and: { distance >= 0 } and: { distance < inf };
        var fire = false;
        if(ok.not or: { last.isNil } or: { (now - last) >= timeout }) {
            near = 0; far = 0; armed = false;
        };
        last = if(ok, now, nil);
        if(ok) {
            if(distance <= 0.70) { near = near + 1; far = 0 } { far = far + 1; near = 0 };
            if(armed) {
                if(far >= 2) { fire = true; armed = false };
            } {
                armed = near >= 3;
            };
        };
        [ok, if(ok, { 1 - (distance.min(10) / 10) }, 0), fire]
    }
};

load = { |server, path|  // call inside a Routine
    if(server.sampleRate != 48000) { Error("Contact D needs a 48 kHz server").throw };
    NN.load(\contactD, path, server: server);
    if(NN(\contactD, \forward).numInputs != 3) { Error("not a 3-channel model").throw };
};

// bufferSize: power of two, >= server block size. Smaller = less latency
// (2 * bufferSize - blockSize samples). It is fixed when the SynthDef is built.
// warmup compiles the TorchScript graph before audio starts; setting `reset` at the
// start then clears the frames that the warm-up consumed.
liveDef = { |bufferSize = 512|
    SynthDef(\contactDLive, { |out = 0, gain = 1, proximity = 0, valid = 0,
            t_frame = 0, t_gong = 0, t_reset = 0|
        var alive = valid * (Sweep.kr(t_frame, 1) < timeout);
        var sig = NN(\contactD, \forward).ar(
            [hold.(proximity * alive), hold.(alive), hold.(t_gong)],
            bufferSize, warmup: 8,
            attributes: [\reset, PulseCount.kr(t_reset)]);  // a count cannot be missed
        sig = Sanitize.ar(sig.asArray[0]);
        Out.ar(out, (sig * gain).clip2(1) ! 2);
    })
};

// Sample-accurate replay of recorded controls. `controls`: 3-channel buffer, one
// buffer frame per 10 ms. Starts after `delay` seconds. The bell pulse of an idle
// model runs at 1.15 Hz, so the reset is placed one pulse cycle (87 frames) earlier and
// the take starts with the bell in phase, as in an offline render. nn.ar applies a reset
// at its next buffer, hence the 432 samples (chosen for buffer 512).
// Writes [model, proximity, valid, gong] to `record`, or, if nrt, to bus 0-3.
replayDef = { |bufferSize = 512, nrt = false|
    SynthDef(\contactDReplay, { |out = 0, gain = 1, controls = 0, record = 0, delay = 0|
        var n = Phasor.ar(0, 1, delay.neg * SampleRate.ir, 1e7);
        var frame = ((n + 0.5) / block).floor;  // + 0.5: safe against rounding
        var on = (n >= 0) * (frame < BufFrames.ir(controls));
        var c = BufRd.ar(3, controls, frame.max(0), 0, 1) * on;
        var in = [c[0], c[1], c[2] * ((n - (frame * block)) < 0.5)];  // gong: one sample
        var sig = NN(\contactD, \forward).ar(in, bufferSize, warmup: 8,
            attributes: [\reset, A2K.kr(n) > (432 - (87 * block))]).asArray[0];
        if(nrt) {
            Out.ar(out, [sig] ++ in);
        } {
            RecordBuf.ar([sig] ++ in, record, loop: 0);
            Out.ar(out, (Sanitize.ar(sig) * gain).clip2(1) ! 2);
        };
    })
};

// Drive a \contactDLive node from /uwb/pair [mode, distance_m] (about 20 Hz, -1 = no
// valid pair). Everything of one packet is set in one message, so the gong and its
// distance reach the model together. Returns the OSCdef.
listen = { |node, onGong|
    var update = tracker.value;
    OSCdef(\contactDPair, { |msg, time, addr|
        var valid, proximity, fire;
        if(addr.ip == "127.0.0.1") {
            #valid, proximity, fire = update.(if(msg.size == 3) { msg[2] }, Main.elapsedTime);
            // t_gong is sent only for a strike: a 0 arriving in the same control block
            // (packets in a burst) would cancel it.
            node.set(*([\proximity, proximity, \valid, valid.binaryValue, \t_frame, 1]
                ++ if(fire, [\t_gong, 1], [])));
            if(fire) { onGong.value };
        };
    }, '/uwb/pair')
};

(tracker: tracker, load: load, liveDef: liveDef, replayDef: replayDef, listen: listen)
)
