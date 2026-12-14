# sc_nn_ar — SuperCollider `nn.ar` skeleton for streaming PolyDDSP

Status: **skeleton, never compiled.** No SuperCollider headers or `sclang` were
available where this was written. Everything below the UGen shell — the exact
`SCUnit` API, string-input access, array-rate inputs, plugin build flags — has to
be checked against the SuperCollider version it is built for before any of it is
believed. What *is* verified is the Python side: the TorchScript export traces,
saves, reloads, and reproduces `PolyDDSP.render` block for block
(`tests/test_torchscript.py`).

## Files

| file | role |
| --- | --- |
| `generate_cpp.py` | reads `stream.metadata.json` from `PolyDDSP.export_stream_pt`, validates it, emits `nn_ar.cpp` with the constants baked in |
| `nn_ar.cpp` | generated wrapper (this file is `generate_cpp.py`'s own output for `metadata.example.json`) |
| `metadata.example.json` | metadata for the `configs/experiment/guitarset.yaml` geometry: 6 voices, 100 harmonics, `gru_hidden` 512, 16 kHz / hop 64, 8-frame blocks |

## The exported graph

`PolyDDSP.to_ts_script()` traces `_StreamingCore`, which is one iteration of
`PolyDDSP.render`'s block loop flattened. It is the stateful synthesis path:

    pitch/velocity/loudness (per frame)
        -> MonoDecoder GRU (hidden state threaded across calls)
        -> AdditiveSynth (oscillator phase threaded across calls, mod 2*pi)
        -> audio, block_frames * frame_hop samples

Basic Pitch is **not** in the graph. `PitchEncoder` runs a frozen nnAudio CQT
plus Python-loop note extraction; neither survives TorchScript, and a live host
has its own pitch source. The host supplies per-voice pitch in Hz.

`FilteredNoise` is **not** in the graph either — see "Known blockers".

### I/O contract (shape-pinned, `block_frames = 8`, 16 kHz):

| tensor | shape | meaning |
| --- | --- | --- |
| `pitch` | `(1, V, block_frames + 2)` | Hz; one look-behind frame, the block, one look-ahead frame |
| `velocity` | `(1, V, block_frames + 1)` | `[0, 1]`; block + look-ahead |
| `loudness` | `(1, block_frames + 1)` | normalised; block + look-ahead |
| `z` | `(1, block_frames + 1, z_dim)` | ignored unless the model was trained with `use_z` |
| `h` | `(1, V, gru_hidden)` | GRU state after the previously emitted frame |
| `phase` | `(1, 1, V * n_harmonics)` | oscillator phase, radians mod 2π |
| `tail_harm` | `(1, V, n_harmonics)` | decoder output for the look-behind frame |
| `tail_amp` | `(1, V)` | decoder amplitude for the look-behind frame |
| → `audio` | `(1, block_frames * frame_hop)` | linear |
| → `h`, `phase`, `tail_harm`, `tail_amp` | as above | state for the next call |

Both context frames are required: `AdditiveSynth`'s linear harmonic-frequency
upsampler reaches one frame back and its Hann amplitude upsampler one frame
forward (`AdditiveSynth.keep_frames`). A host therefore needs one frame of
conditioning in hand before it can emit the samples for the frame it just
received. `declared_latency_samples = frame_hop` records that look-ahead as
bookkeeping, **not** as a measured round-trip latency.

A stream's first call has no history: pass the block's own first pitch frame in
the look-behind slot and zeros for `tail_harm` / `tail_amp`. That reproduces
`render`'s first block exactly (pinned by
`test_streamed_blocks_match_render`).

### Block size: 480 is not representable

SuperCollider's `nn.ar` example pattern feeds 480-sample buffers. The synth works
on whole frames, so a host block must be a multiple of `frame_hop`; at 16 kHz /
hop 64, 480 samples is 7.5 frames and `to_ts_script(block_samples=480)` raises.
Use 512 samples (8 frames, 32 ms) or 448 (7 frames, 28 ms), and re-export for the
block size you actually run — the graph is pinned to it.

## Building

1. Export the model:

   ```python
   from polyddsp.model.polyddsp import PolyDDSP
   model = PolyDDSP.from_cfg(cfg)
   model.load_state_dict(torch.load(ckpt, map_location="cpu")["model"])
   model.export_stream_pt("outputs/run/stream.pt", block_frames=8, use_noise=False)
   ```

2. Generate the wrapper:

   ```bash
   python sc_nn_ar/generate_cpp.py \
       --metadata outputs/run/stream.metadata.json \
       --pt "$(realpath outputs/run/stream.pt)" \
       --out sc_nn_ar/nn_ar.cpp
   ```

3. Build against SuperCollider's plugin headers. SuperCollider ships static
   extensions; `CMakeLists.txt` is not included because the include/library paths
   are machine-specific. What is needed:

   - `SC_PlugIn.hpp` / `SC_PlugIn.h` from the SC source tree (`include/plugin_interface`)
   - `InterfaceTable`, `World`, plugin entry points from `SC_Plugin` (link against `libscsynth` on Linux)
   - LibTorch (`torch/script.h`), matching the PyTorch version that produced the `.pt`

   ```bash
   c++ -O2 -shared -fPIC -std=c++17 \
       -I"$SC_SRC/include/plugin_interface" -I"$SC_SRC/include/common" \
       -I"$(python -c 'import torch,os;print(os.path.dirname(torch.__file__))')/include" \
       -I"$(python -c 'import torch,os;print(os.path.dirname(torch.__file__))')/include/torch/csrc/api/include" \
       -L"$(python -c 'import torch,os;print(os.path.dirname(torch.__file__))')/lib" -ltorch -ltorch_cpu -lc10 \
       sc_nn_ar/nn_ar.cpp -o nn_ar.so
   ```

4. From `sclang`, with the plugin in `Extensions`:

   ```supercollider
   SynthDef(\poly, {
       var pitch = \freq.kr(220) ! 6;         // per-voice Hz
       var vel   = \vel.kr(0.7) ! 6;
       var loud  = \loud.kr(0.0);
       var out   = nn.ar(/* num_inputs */ 13, pitch ++ vel ++ [loud], \reset.kr(0));
       Out.ar(0, out * \amp.kr(0.3));
   }).add;
   ```

   The model path comes from `NN_AR_MODEL_PATH` or from `--pt` at generation
   time. The `nn.ar` argument order above is this skeleton's own invention; it is
   not the `ddsp_pytorch` `nn.ar` signature.

## Known blockers

1. **`FilteredNoise` cannot be traced in this torch build.** `noise.py` sizes its
   FFT with `_next_pow2(ir.shape[-1])`, and under `torch.jit.trace` here every
   `Tensor.shape` element is a 0-dim Tensor, so `bit_length()` raises
   `AttributeError`. `to_ts_script(use_noise=True)` therefore raises instead of
   exporting a model with the noise stem silently missing. The fix is one line in
   `polyddsp/model/noise.py` (`1 << (int(n) - 1).bit_length()`), which is outside
   this change's scope. **Consequence:** models trained with `use_noise=True`
   (`configs/experiment/guitarset.yaml` does not set it, so it defaults to true)
   will sound different through this export until that line is patched.
   `metadata.example.json` is the guitarset geometry with `use_noise` false.
2. **The C++ has never been compiled or loaded by `scsynth`.** Treat it as a
   starting point, not a plugin. The first build will need the API fixes listed
   at the top of this file; the "loads in SC" half of the Week 1 gate is
   therefore not met.
3. **Reverb export is approximate.** `Reverb.forward` picks its FFT size with a
   Python `while` loop, so tracing freezes it at one block length and truncates
   the IR tail per block. `use_reverb` defaults to false; `PolyDDSP.render` is
   the faithful path.
