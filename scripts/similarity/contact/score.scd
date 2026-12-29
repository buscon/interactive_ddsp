// Writes one NRT score per job from the unmodified installation sources.
// env: SIM_SRC (live-plot folder), SIM_DIR (holds jobs.txt and <name>.ticks).
// Each tick line is one 20 Hz packet: a distance (contact) or a voice row.
// Synths start at 0, tick 0 at 10 ms, as in the training recorder (contact_score.scd):
// their free-running oscillators and the bell have that head start.
(
try {
    var src = "SIM_SRC".getenv, dir = "SIM_DIR".getenv;
    var lines = { |path| File.readAllString(path).split($\n).reject(_.isEmpty) };
    var contact, voices;
    ~danceGongChoice = "D";
    contact = (src +/+ "dance_contact.scd").load;
    voices = (src +/+ "dance_voices.scd").load.value(false);
    lines.(dir +/+ "jobs.txt").do { |job|
        var name, kind, end, rows, score = List.new, tracker, states;
        #name, kind, end = job.split($ );
        rows = lines.(dir +/+ name ++ ".ticks").collect(_.interpret);
        if(kind == "contact") {
            tracker = contact[\tracker].value;
            states = File(dir +/+ name ++ ".states", "w");
            contact[\defs].do { |def| score.add([0, [\d_recv, def.asBytes]]) };
            score.add([0, [\s_new, \danceContactPair, 103, 0, 0, \out, 0]]);
            rows.do { |d, i|
                var now = i / 20, state = tracker.(d, now), bundle = List[now + 0.01];
                if(state[0]) {
                    // Same order as attach: set the pair, then place the gong before it.
                    bundle.add([\n_set, 103, \distance, state[3], \valid, 1, \t_frame, 1, \tension, state[2]]);
                    if(state[1]) { bundle.add([\s_new, \danceContactGong, -1, 2, 103, \out, 0]) };
                } {
                    bundle.add([\n_set, 103, \valid, 0]);
                };
                states.write("%\n".format(state[1].asInteger));
                score.add(bundle.asArray);
            };
            states.close;
        } {
            var args = if(kind == "voice0") { [\pan, -0.15, \root, 130.81] } { [\pan, 0.15, \root, 261.63] };
            score.add([0, [\d_recv, voices[0].asBytes]]);
            score.add([0, [\s_new, \danceZoneVoice, 101, 0, 0, \out, 0] ++ args]);
            rows.do { |v, i|
                var bundle = List[(i / 20) + 0.01, [\n_set, 101, \t_seen, 1, \active, v[4],
                    \reed, v[0], \pad, v[1], \pulse, v[2], \glass, v[3]]];
                if(v.size > 5) { bundle.add([\n_set, 101, \t_motion, 1, \x, v[5], \y, v[6], \speed, v[7]]) };
                score.add(bundle.asArray);
            };
        };
        score.add([end.asFloat, [0]]);
        Score(score.asArray).write(dir +/+ name ++ ".osc");
    };
    "SCORES_WRITTEN".postln;
    0.exit
} { |err| err.reportError; 1.exit };
)
