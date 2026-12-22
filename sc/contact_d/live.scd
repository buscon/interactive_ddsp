// Play the Contact D model live from /uwb/pair (UDP 57120, the sclang default port).
//   CONTACT_D_MODEL=/path/contact_d_3ch.ts OMP_NUM_THREADS=1 sclang live.scd
// In the IDE: open the saved file, set ~contactModel first, evaluate the block.
// Do not run it next to dance_contact.scd on the same machine: both need port 57120.
// ~contactNode.set(\t_reset, 1) starts a new take; ~contactNode.set(\gain, 0.5).
(
var lib = "contact_d.scd".resolveRelative.load;
var path = ~contactModel ?? { "CONTACT_D_MODEL".getenv };
var bufferSize = ("CONTACT_D_BUFFER".getenv ? "512").asInteger;
var s = Server.default;
if(path.isNil) { Error("Set CONTACT_D_MODEL or ~contactModel to the .ts file").throw };
if(NetAddr.langPort != 57120) {
    "sclang listens on port %, not 57120: /uwb/pair will not arrive".format(NetAddr.langPort).warn;
};
s.options.sampleRate = 48000;
s.options.numInputBusChannels = 0;
s.waitForBoot {
    lib[\load].(s, path);
    lib[\liveDef].(bufferSize).add;
    s.sync;
    ~contactNode = Synth(\contactDLive);
    lib[\listen].(~contactNode, { "gong".postln });
    CmdPeriod.doOnce { OSCdef(\contactDPair).free };
    "Contact D is running, buffer %".format(bufferSize).postln;
};
)
