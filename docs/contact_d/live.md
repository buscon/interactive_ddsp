# Contact D live in SuperCollider (nn.ar)

The 3-channel shared-sound model as a TorchScript file for `nn.ar`. Inputs
`[proximity, valid, gong]`, one mono output, 48 kHz.

## Run

Export (weights are copied unchanged; `--out` must be new and outside the repository):

```bash
python3 scripts/contact_d/export.py --checkpoint best.pt --out /path/contact_d_3ch.ts
```

Live, from `/uwb/pair` on UDP 57120 (set the paths, start the sender separately):

```bash
CONTACT_D_MODEL=/path/contact_d_3ch.ts OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 sclang sc/contact_d/live.scd
```

- Do not run it next to `dance_contact.scd`: both need port 57120.
- `~contactNode.set(\t_reset, 1)` starts a new take, `\gain` sets the level.
- `CONTACT_D_BUFFER` sets the nn.ar buffer (default 512; power of two, at least the
  server block size, otherwise nn.ar outputs silence).
- `replay.scd` plays recorded controls, in real time or offline (NRT). Settings are
  listed at the top of the file. `render_selection.py` makes the listening set.

Headless runs must use their own JACK server, never a running one:

```bash
jackd --no-realtime --name contactd_test -d dummy -r 48000 -p 256 &   # note the PID
env -u DISPLAY -u WAYLAND_DISPLAY QT_QPA_PLATFORM=offscreen OMP_NUM_THREADS=1 \
  JACK_DEFAULT_SERVER=contactd_test JACK_NO_START_SERVER=1 \
  CONTACT_D_MODEL=... CONTACT_D_CONTROLS=take_with_gong.wav \
  timeout 90 sclang sc/contact_d/test_live.scd < /dev/null
```

## Input rules

- **Frames.** One frame is 480 samples, counted from the last reset. Proximity and
  valid are read at the first sample of the frame. The host buffer can have any size.
- **Gong.** A rising edge through 0.5 is stored until the next frame start, so one sample
  is enough and none is missed. It sounds from frame `ceil(sample / 480)`, the rule of
  the training data. A held gate strikes once. Two edges within one frame are one strike.
- **Audio rate.** All three inputs must be audio rate. Do not use plain `K2A`: it ramps, and
  the model would read distances that were never measured. `contact_d.scd` holds instead.
- **Tracker.** The gong comes from the `/uwb/pair` distance: three readings <= 0.70 m arm it,
  two above fire it, an invalid reading or a 0.20 s gap disarms it. The rule is rewritten
  from `dance_contact.scd` (uwb_synth `811bca4`). `/uwb/strike` is not used.
- **Lost tracking.** `valid` drops to 0 after 0.20 s without a packet. `dance.scd` also
  requires fresh position packets from both tags; here `/uwb/pair` = -1 has to signal that.
- **Reset.** Attribute `reset` (int) restarts the take whenever its value changes. A counter
  is used because nn.ar polls attributes and could miss a trigger.
- **Bell phase.** The bell pulse runs freely from the last reset, also without tracking
  (1.15 Hz), as in the synth. A live bell therefore does not hit at the same moment as in a
  render of the same take. `replay.scd` resets one pulse cycle before the take to line
  them up; a remainder below one frame (10 ms) stays.
- **Noise.** Uniform noise from a hash (splitmix64) of the sample number and a fixed seed, not
  the torch generator. It is the same after every reset and in every instance, so two
  instances have identical noise. Use a different `--seed` for a second one.

## Latency

| part | samples at 48 kHz | ms |
|---|---|---|
| model adapter | 0 | 0 |
| nn.ar, real time: `2 * buffer - block` (block 64) | 448 / **960** / 1984 for 256 / **512** / 1024 | 9.3 / **20** / 41.3 |
| control hold in `contactDLive` | 64 | 1.3 |
| wait for the next frame start | 0-480 | 0-10 |

The audio driver and the 50 ms sensor interval come on top. Offline (NRT), nn.ar adds
`buffer - block`.

## Measured (2026-12-22, Core Ultra 9 285K, OMP_NUM_THREADS=1)

nn.ar v0.0.8-alpha, libtorch 2.3.0, SuperCollider 3.13.0, real-time scsynth on a private
dummy JACK server (period 256, not real-time scheduled).

- Scripted model against `ContactModel` with the same noise, 12 validation takes of 20 s,
  buffers 64, 256, 480, 512, 1024 and mixed: largest difference 3.0e-7 (limit 1e-4).
- scsynth output against the Python adapter on the recorded inputs, six takes in real time:
  largest difference 2.8e-7. A missed deadline would show here; there was none.
- Six takes at buffer 512: the model thread used 3-9 % of one core, the whole scsynth
  process 4-10 %. That is 0.32-0.93 ms per 10.7 ms buffer on average.
- One take at buffers 256 / 512 / 1024: 0.57 / 1.04 / 1.73 ms per buffer, 8-11 % of a core.
- Server audio thread (`avgCPU`): about 3 %; `peakCPU` 3-11 %, but about
  50 % in 2 of 12 runs, cause not examined.
- Worst single buffer: not measurable inside nn.ar. In Python (torch 2.15), buffer 512:
  median 0.22 ms, 99 % 0.41 ms, max 0.97 ms.
- The float64 GRU runs in libtorch 2.3.0 without problems.
- Tracker: the same gong frames as recorded in 48 of 48 development takes (36 gongs).
- `test_live.scd`, real OSC packets: 2 of 2 gongs, a strike raises the level above 2 kHz from
  -72 to -39 dBFS, a reset removes it, and the sound stops when packets stop.
- 300 s offline in scsynth: finite, same output as Python.

## Limits

- Trained on synthetic takes only. The 12 validation takes also chose the checkpoint, so none
  of this is held-out evidence.
- Grey-box model: pitches, bell pulse rate, zone edges and dropout handling are fixed from the
  synth source. Correct bell timing is not evidence of learning.
- Not heard through real speakers and not driven by the real sensors. Real packets have
  jitter; the model was trained on exact 50 ms steps, and its three-reading median looks
  back 50 and 100 ms.
- Real-time runs lasted about 25 s each. Longer live stability and slower computers are untested.
- Output is mono, copied to two channels, clipped at full scale, without limiter or mixer.
- One voice per UGen. The first 8 buffers after `Synth(...)` are warm-up; loading takes
  a moment during which the output is silent.
