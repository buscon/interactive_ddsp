"""Offline (scsynth NRT) renders of the patch copies in this directory.

sclang only compiles the SynthDefs and writes one OSC score per render;
``scsynth -N`` renders them. No server is booted and no port is opened.

Output channels: 0, 1 the stem as the patch plays it; ``2 + i`` tap ``i``.
The touch trigger is a step at sample ``trig`` (the framework hands the patch
the gate delayed by one 64-sample block; that delay is not part of the patch).
"""
import os
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
SR = 48000
N_TAPS = 62
PATCH_FILES = {
    "forestPad": "02_forestPad.scd",
    "whisperingCanopy": "01_canopy.scd",
    "mossAndMist": "05_moss_and_mist.scd",
    "harmonicSwarm": "03_harmonicSwarm.scd",
}


def available():
    return bool(shutil.which("sclang") and shutil.which("scsynth"))


def render(jobs, out_dir, timeout=300):
    """``jobs``: list of dicts with ``name``, ``sound``, ``stem`` ("continuous"
    or "touch"), ``dur`` seconds and ``args`` (control values; ``trig`` is the
    trigger sample of a touch job, ``impSample`` >= 0 switches the impulse test
    on). Returns {name: (n, 2 + N_TAPS) float32 array}."""
    import soundfile as sf

    out_dir = Path(out_dir).resolve()
    sounds = sorted({(j["sound"], j["stem"]) for j in jobs})
    lines = ["(", "var tap, inj, defs = ();",
             f"tap = {{ |i, sig| Out.ar(2 + i, sig) }};",
             "inj = { |sig|",
             "    var at = \\impSample.ir(-1);",
             "    var imp = (Phasor.ar(0, 1, 0, 1e9) - at).abs < 0.5;",
             "    if (sig.isArray) {",
             "        sig.collect { |x| Select.ar(at >= 0, [x, imp]) }",
             "    } { Select.ar(at >= 0, [sig, imp]) };",
             "};"]
    for sound, stem in sounds:
        key = f"{sound}_{stem}"
        lines.append(f'defs[\\{key}] = SynthDef(\\{key}, {{')
        lines.append("    var parts, trig, sig;")
        # same noise in every render
        lines.append("    RandSeed.ir(1, 1234);")
        lines.append(f'    parts = "{HERE / (sound + ".scd")}".load.value(tap, inj);')
        if stem == "continuous":
            lines.append("    sig = parts[\\source].value;")
        else:
            lines.append("    trig = Phasor.ar(0, 1, 0, 1e9) >= (\\trig.ir(4800) - 0.5);")
            lines.append("    sig = parts[\\touchSource].value(trig);")
        # canopy's touch signal is a nested 2 x 2 array; the NodeProxy folds it
        lines.append("    if (sig.rank > 1) { sig = sig.sum };")
        lines.append("    Out.ar(0, sig);")
        lines.append("});")
        lines.append(f'defs[\\{key}].writeDefFile("{out_dir}");')
    for j in jobs:
        key = f"{j['sound']}_{j['stem']}"
        args = ", ".join(f"\\{k}, {v}" for k, v in j.get("args", {}).items())
        lines.append("Score([")
        lines.append(f'    [0.0, ["/d_load", "{out_dir}/{key}.scsyndef"]],')
        lines.append(f"    [0.0, [\\s_new, \\{key}, 1000, 0, 0, {args}]],")
        lines.append(f"    [{j['dur']}, [\\c_set, 0, 0]]")
        lines.append(f']).write("{out_dir}/{j["name"]}.osc");')
    lines += ['"NRT_SCORES_WRITTEN".postln;', "0.exit;", ")"]
    script = out_dir / "scores.scd"
    script.write_text("\n".join(lines) + "\n")

    env = {k: v for k, v in os.environ.items() if k not in ("DISPLAY", "WAYLAND_DISPLAY")}
    env["QT_QPA_PLATFORM"] = "offscreen"
    run = subprocess.run(["sclang", str(script)], env=env, capture_output=True,
                         text=True, timeout=timeout, stdin=subprocess.DEVNULL)
    if "NRT_SCORES_WRITTEN" not in run.stdout or "ERROR" in run.stdout:
        raise RuntimeError("sclang failed:\n" + run.stdout[-4000:])

    out = {}
    for j in jobs:
        wav = out_dir / f"{j['name']}.wav"
        run = subprocess.run(
            ["scsynth", "-N", str(out_dir / f"{j['name']}.osc"), "_", str(wav),
             str(SR), "WAV", "float", "-o", str(2 + N_TAPS), "-i", "0", "-w", "1024",
             "-m", "65536"],
            env=env, capture_output=True, text=True, timeout=timeout)
        if run.returncode or "FAILURE" in run.stdout or not wav.is_file():
            raise RuntimeError(f"scsynth failed on {j['name']}:\n{run.stdout[-2000:]}")
        out[j["name"]] = sf.read(str(wav), dtype="float32", always_2d=True)[0]
        wav.unlink()
    return out
