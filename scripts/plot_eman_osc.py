"""Plot the OSC streams of Eman's UWB system and what the two dance patches make of them.

Usage: python3 scripts/plot_eman_osc.py <uwb_synth folder> <output folder> [seconds] [scenario.json]
Runs positions.py on a private port and records its real messages. The model
inputs are recalculated here with the rules of the .scd files.
"""
import random
import socket
import struct
import subprocess
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

STREAMS = ("/uwb/tag", "/uwb/motion", "/uwb/pair", "/uwb/strike", "/uwb/sync")


def decode(data):
    """One OSC message with int32 and float32 arguments."""
    def text(i):
        end = data.index(b"\0", i)
        return data[i:end].decode(), (end // 4 + 1) * 4
    address, i = text(0)
    tags, i = text(i)
    return address, list(struct.unpack_from(">" + tags[1:], data, i))


def record(folder, seconds, scenario):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", 0))
    sock.settimeout(0.5)
    source = ["--scenario", scenario] if scenario else ["--demo"]
    sender = subprocess.Popen([sys.executable, "positions.py", *source, "--osc-port",
                               str(sock.getsockname()[1])], cwd=folder, stdout=subprocess.DEVNULL)
    out, start = {name: [] for name in STREAMS}, None
    try:
        begun = time.monotonic()
        while time.monotonic() - (start or begun + 5) < seconds:
            try:
                address, args = decode(sock.recv(4096))
            except socket.timeout:
                if sender.poll() is not None:
                    break
                continue
            now = time.monotonic()
            start = start or now
            out[address].append([now - start, *args])
    finally:
        sender.terminate()
        sender.wait()
    assert out["/uwb/pair"], "no OSC messages received"
    return {name: np.array(rows, float) for name, rows in out.items()}


def ddsp_inputs(pair):
    """dance_ddsp.scd: proximity, valid, gong (armed by 3 readings <= 0.70 m, fired by 2 above)."""
    near = far = 0
    armed, last, prox, valid, gongs = False, None, [], [], []
    for t, _, d in pair:
        ok = d >= 0
        if not ok or last is None or t - last >= 0.20:
            near, far, armed = 0, 0, False
        last = t if ok else None
        if ok:
            near, far = (near + 1, 0) if d <= 0.70 else (0, far + 1)
            if armed and far >= 2:
                gongs.append(t)
                armed = False
            elif not armed:
                armed = near >= 3
        prox.append(1 - min(d, 10) / 10 if ok else 0)
        valid.append(ok)
    return np.array(prox), np.array(valid, float), gongs


def sentire_inputs(pair, seconds, rate=1000):
    """dance_sentire.scd: smoothed sensor and touch gate (the 64/128 sample delays are < 3 ms)."""
    touching, last, targets = False, -1, []
    for t, _, d in pair:
        if d < 0 or t - last >= 0.20:
            touching = False
        if d >= 0:
            last = t
            touching = d < 0.80 if touching else d <= 0.70
        targets.append(1 if touching else np.interp(d, [0.70, 3.0], [0.95, 0]) if d >= 0 else 0)
    time_s = np.arange(0, seconds, 1 / rate)
    index = np.searchsorted(pair[:, 0], time_s, "right") - 1
    fresh = (index >= 0) & (time_s - pair[index, 0] < 0.20)
    target = np.where(fresh, np.array(targets)[index], 0)
    sensor, value, step = np.zeros_like(target), 0.0, 1 - 0.001 ** (1 / (0.12 * rate))
    for i, x in enumerate(target):
        value += step * (x - value)
        sensor[i] = value
    return time_s, sensor, sensor > 0.98


def notes(count):
    """Example of Sentire's random note sequence (Hz), one note per touch."""
    rng, scale, out = random.Random(1), [210 * 2 ** (n / 12) for n in (0, 3, 5, 7, 10)], []
    out += rng.sample(scale, 3)
    while len(out) < count:
        out += [rng.choice(scale)] * rng.choice([1, 2, 3])
    return scale[0], out[:count]


def raw_panels(axes, data):
    tag, motion, pair, strike = (data[n] for n in STREAMS[:4])
    for ax, who in zip(axes[:2], np.unique(tag[:, 1])):
        rows = tag[tag[:, 1] == who]
        for k, name in enumerate(("reed", "pad", "pulse", "glass")):
            ax.plot(rows[:, 0], rows[:, 4 + k], label=name)
        ax.set_title(f"/uwb/tag, tag {who:.0f}: weights of the four sound zones "
                     "(the message also holds x, y in metres and active)")
        ax.set_ylim(-0.05, 1.05)
    for who, colour in zip(np.unique(motion[:, 1]), ("C0", "C1")):
        rows = motion[motion[:, 1] == who]
        axes[2].plot(rows[:, 0], rows[:, 2], colour, label=f"tag {who:.0f} x")
        axes[2].plot(rows[:, 0], rows[:, 3], colour, ls="--", label=f"tag {who:.0f} y")
        axes[3].plot(rows[:, 0], rows[:, 4], colour, label=f"tag {who:.0f}")
    axes[2].set_title("/uwb/motion: position in the room, 0 to 1")
    axes[2].set_ylim(-0.05, 1.05)
    axes[3].set_title("/uwb/motion: speed (m/s)")
    axes[4].plot(pair[:, 0], np.where(pair[:, 2] < 0, np.nan, pair[:, 2]), "k", label="distance (m)")
    axes[4].step(pair[:, 0], pair[:, 1], "C2", where="post", alpha=.7, label="mode: 0 far, 1 bell, 2 gong")
    for i, row in enumerate(strike):
        axes[4].axvline(row[0], color="C4", ls=":", label=None if i else "/uwb/strike (not used by these patches)")
    axes[4].axhline(0.70, color="C3", lw=.8, label="0.70 m")
    axes[4].set_title("/uwb/pair: distance between the two dancers, and mode")


def figure(data, seconds, extra, title, path):
    fig, axes = plt.subplots(5 + extra, 1, figsize=(13, 2.05 * (5 + extra)), sharex=True)
    raw_panels(axes, data)
    for ax in axes[5:]:
        ax.set_facecolor("#fff6e8")
    fig.suptitle(title, fontsize=14)
    return fig, axes[5:], path


def finish(fig, path, seconds):
    for ax in fig.axes:
        ax.grid(alpha=.3)
        ax.title.set_fontsize(10)
        ax.set_xlim(0, seconds)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc="center left", bbox_to_anchor=(1.005, .5), fontsize=8)
    fig.axes[-1].set_xlabel("time (s)")
    fig.tight_layout(rect=(0, 0, 1, .985))
    fig.savefig(path, dpi=130)


def main():
    folder, output = Path(sys.argv[1]), Path(sys.argv[2])
    seconds = float(sys.argv[3]) if len(sys.argv) > 3 else 36
    data = record(folder, seconds, str(Path(sys.argv[4]).resolve()) if len(sys.argv) > 4 else None)
    pair = data["/uwb/pair"]
    seconds = min(seconds, pair[-1, 0])

    prox, valid, gongs = ddsp_inputs(pair)
    fig, ax, path = figure(data, seconds, 2, "Eman's OSC streams and the inputs of dance_ddsp.scd "
                           "(orange panels: model inputs)", output / "eman_osc_dance_ddsp.png")
    ax[0].plot(pair[:, 0], prox, "C0", label="proximity")
    ax[0].set_title("Input 1 of shared.ts: proximity = 1 - distance / 10 m")
    ax[0].set_ylim(-0.05, 1.05)
    ax[1].step(pair[:, 0], valid, "C2", where="post", label="valid")
    if gongs:
        ax[1].vlines(gongs, 0, 1, "C3", lw=2, label="gong")
    ax[1].set_title("Inputs 2 and 3 of shared.ts: signal valid, and the gong when the dancers separate")
    finish(fig, path, seconds)

    t, sensor, gate = sentire_inputs(pair, seconds)
    starts = t[1:][gate[1:] & ~gate[:-1]]
    ends = t[1:][~gate[1:] & gate[:-1]]
    first, sequence = notes(len(starts))
    fig, ax, path = figure(data, seconds, 3, "Eman's OSC streams and the inputs of dance_sentire.scd "
                           "(orange panels: model inputs)", output / "eman_osc_dance_sentire.png")
    ax[0].step([0, *starts, seconds], [first, *sequence, (sequence or [first])[-1]], "C4", where="post", label="note (Hz)")
    ax[0].set_title("Input 1 of forestPad.ts: note, new at every touch (example, the real sequence is random)")
    ax[1].plot(t, sensor, "C0", label="sensor")
    ax[1].axhline(0.98, color="C3", lw=.8, label="touch limit 0.98")
    ax[1].set_title("Input 2 of forestPad.ts: sensor, 0 at 3 m, 0.95 just outside touch, 1 in touch")
    ax[1].set_ylim(-0.05, 1.05)
    ax[2].fill_between(t, gate, step="post", color="C1", alpha=.6, label="touch")
    ax[2].set_title("Input 3 of forestPad.ts: touch, starts at 0.70 m and ends at 0.80 m")
    finish(fig, path, seconds)

    print("messages", {k: len(v) for k, v in data.items()}, "over", round(seconds, 1), "s")
    print("distance", pair[:, 2].min().round(2), "to", pair[:, 2].max().round(2), "m")
    print("gongs", np.round(gongs, 2), "touch", starts.round(2), "to", ends.round(2))


if __name__ == "__main__":
    main()
