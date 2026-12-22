// Headless check of the live path: /uwb/pair -> tracker -> contactDLive -> nn.ar.
// Run it against a private dummy JACK server (docs/contact_d/live.md), never a shared one.
// CONTACT_D_MODEL, CONTACT_D_CONTROLS as in replay.scd; the take must contain a gong.
// CONTACT_D_RECORD optional. Exit code 0 = all checks passed. Takes about 35 s.
(
var lib = "contact_d.scd".resolveRelative.load;
var s = Server(\contactDTest, NetAddr("127.0.0.1", 57342));
var controls, ticks, gongs, failed = 0, check;
var updateOffline = lib[\tracker].(), fired = List[], first = 100, last = 299;

check = { |name, ok, detail = ""|
    "% % %".format(if(ok, "PASS", "FAIL"), name, detail).postln;
    if(ok.not) { failed = failed + 1 };
};
SoundFile.use("CONTACT_D_CONTROLS".getenv) { |f|
    controls = FloatArray.newClear(f.numFrames * 3);
    f.readData(controls);
};
controls = controls.as(Array).clump(3);
ticks = controls.clump(5).collect { |g| if(g[0][1] > 0.5, { (1 - g[0][0]) * 10 }, { -1.0 }) };
gongs = controls.selectIndices { |c| c[2] > 0.5 };

// 1. Tracker rule against the gongs recorded in the take, one reading per 50 ms.
ticks.do { |d, i| if(updateOffline.(d, i * 0.05)[2]) { fired.add(i * 5) } };
check.("tracker finds the recorded gongs", (fired.size == gongs.size) and: {
    fired.every { |f, i| (gongs[i] - f).inclusivelyBetween(0, 10) } },
    "tracker frames % recorded %".format(fired.asArray, gongs));

s.options.sampleRate = 48000;
s.options.numInputBusChannels = 0;
s.waitForBoot {
    var node, buffer, t0, now, heard = List[], samples, rms, send, stamp = (), expected, levels;
    var me = NetAddr("127.0.0.1", NetAddr.langPort), done = false;
    NN.pluginVersion(s);
    lib[\load].(s, "CONTACT_D_MODEL".getenv);
    NN(\contactD).describe;
    lib[\liveDef].(512).send(s);
    buffer = Buffer.alloc(s, 48000 * 30, 2);
    s.sync;
    node = Synth(\contactDLive, target: s);
    lib[\listen].(node, { heard.add(Main.elapsedTime - t0) });
    1.5.wait;
    // Second channel: above 2 kHz, where a steady position is quiet and a gong is not.
    { var x = In.ar(0); RecordBuf.ar([x, HPF.ar(HPF.ar(x, 2000), 2000)], buffer, loop: 0);
        Silent.ar }.play(s, addAction: \addToTail);
    s.sync;
    t0 = Main.elapsedTime;
    now = { Main.elapsedTime - t0 };
    send = { |distance, seconds| (seconds * 20).asInteger.do {
        me.sendMsg('/uwb/pair', 0, distance); 0.05.wait } };

    // 2. Part of the take, sent as real OSC packets.
    (first..last).do { |i| me.sendMsg('/uwb/pair', 0, ticks[i].asFloat); 0.05.wait };
    expected = gongs.count { |f| (f > (first * 5)) and: { f < (last * 5) } };
    check.("gongs through OSC", heard.size == expected,
        "% of %, at % s".format(heard.size, expected, heard.asArray.round(0.01)));
    // 3. Packets stop: tracking is lost after 0.2 s and the shared sound must stop.
    stamp[\lost] = now.();
    5.wait;
    // 4. Steady distance, one gong, then a second gong that is cut by a reset.
    send.(2.0, 2);
    stamp[\before] = now.(); node.set(\t_gong, 1); send.(2.0, 1);
    send.(2.0, 5);
    stamp[\second] = now.(); node.set(\t_gong, 1); send.(2.0, 0.5);
    node.set(\t_reset, 1); stamp[\reset] = now.(); send.(2.0, 1);

    buffer.loadToFloatArray(action: { |a| samples = a.as(Array).clump(2).flop; done = true });
    while { done.not } { 0.1.wait };
    rms = { |from, seconds, channel = 0|
        samples[channel].copyRange((from * 48000).asInteger, ((from + seconds) * 48000).asInteger)
            .squared.mean.sqrt.ampdb.round(0.1) };
    check.("finite", samples.flat.every { |x| x.abs < inf });
    check.("take not silent", rms.(1, 9) > -50, "% dBFS".format(rms.(1, 9)));
    check.("silence without packets", rms.(stamp[\lost] + 4, 0.9) < -60,
        "% dBFS".format(rms.(stamp[\lost] + 4, 0.9)));
    levels = [stamp[\before] - 0.4, stamp[\before] + 0.05, stamp[\reset] - 0.3, stamp[\reset] + 0.1]
        .collect { |from| rms.(from, 0.25, 1) };
    check.("gong audible", (levels[1] - levels[0]) > 20,
        "above 2 kHz: before % after % dBFS".format(*levels[0..1]));
    check.("reset cuts the gong", (levels[2] - levels[3]) > 20,
        "above 2 kHz: before % after % dBFS".format(*levels[2..3]));
    "CONTACT_D_RECORD".getenv !? { |p| buffer.write(p, "wav", "float"); s.sync };
    "TEST_DONE % failed".format(failed).postln;
    s.quit;
    0.5.wait;
    failed.min(1).exit;
};
)
