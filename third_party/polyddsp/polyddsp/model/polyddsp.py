"""Top-level PolyDDSP model."""
from __future__ import annotations


from typing import List, Tuple

import torch
import torch.nn as nn
from omegaconf import DictConfig

from polyddsp.model.additive import AdditiveSynth
from polyddsp.model.decoder import MonoDecoder
from polyddsp.model.loudness import LoudnessExtractor
from polyddsp.model.noise import FilteredNoise
from polyddsp.model.pitch import PitchEncoder
from polyddsp.model.reverb import Reverb


class PolyDDSP(nn.Module):
    """End-to-end polyphonic DDSP model.

    For V=1 (solo) the chain reduces to DDSP's solo_instrument recipe: one
    decoder emits joint (amp, harm_dist, noise_mags); harmonic + filtered-noise
    synths run; mix passes through a single learnable reverb IR.

    For V>1 the same decoder weights run on every voice slot via batch fold,
    so each voice gets its own (harm + noise) stem; stems sum into mix before
    reverb. The shared decoder forces gradient coupling between heads — both
    within a voice (amp/harm/noise share hidden state) and across voices (same
    weights) — which prevents the IR-as-amplifier degeneracy that an earlier
    design with one independent decoder per output head exhibited.
    """

    def __init__(
        self,
        sr: int = 16_000,
        frame_hop: int = 64,
        n_harmonics: int = 100,
        z_dim: int = 16,
        noise_bands: int = 65,
        noise_window: int = 0,
        reverb_len: int = 48_000,
        loudness_n_fft: int = 512,
        gru_hidden: int = 512,
        mlp_hidden: int = 512,
        mlp_layers: int = 3,
        n_voices: int = 1,
        use_z: bool = False,
        use_reverb: bool = True,
        use_noise: bool = True,
        pitch_source: str = "basic_pitch",
    ) -> None:
        super().__init__()
        self.sr = sr
        self.frame_hop = frame_hop
        self.n_voices = n_voices
        self.use_z = use_z
        self.use_reverb = use_reverb
        self.use_noise = use_noise

        self.pitch_encoder = PitchEncoder(
            sr=sr,
            n_voices=n_voices,
            target_frame_hop=frame_hop,
            source=pitch_source,
        )
        self.loudness = LoudnessExtractor(
            sr=sr,
            frame_hop=frame_hop,
            n_fft=loudness_n_fft,
        )
        # Imported here rather than at module scope: `z.py` imports torchaudio,
        # which the conditioning + synthesis path never touches, and an
        # unconditional import would make this module unimportable in a
        # torchaudio-less environment.
        if use_z:
            from polyddsp.model.z import ZEncoder

            self.z_encoder = ZEncoder(sr=sr, frame_hop=frame_hop, z_dim=z_dim)
        else:
            self.z_encoder = None
        self.z_dim = z_dim
        # Solo (n_voices=1): velocity is constant 1.0, drop the input stream
        # to match DDSP's `RnnFcDecoder.input_keys = ('ld_scaled', 'f0_scaled')`.
        # Poly: per-voice velocity from BP `y_n[freq_idx]` is load-bearing.
        use_velocity = n_voices > 1
        self.decoder = MonoDecoder(
            z_dim=z_dim,
            n_harmonics=n_harmonics,
            n_bands=noise_bands,
            gru_hidden=gru_hidden,
            mlp_hidden=mlp_hidden,
            mlp_layers=mlp_layers,
            use_z=use_z,
            use_velocity=use_velocity,
        )
        self.additive = AdditiveSynth(
            sr=sr,
            frame_hop=frame_hop,
            n_harmonics=n_harmonics,
        )
        # Stateless — one instance reused across voices via batch fold.
        self.noise_synth = FilteredNoise(
            frame_hop=frame_hop, n_bands=noise_bands, window_size=noise_window
        )
        self.reverb = Reverb(reverb_len=reverb_len) if use_reverb else None

    @classmethod
    def from_cfg(cls, cfg: DictConfig) -> "PolyDDSP":
        exp = cfg.experiment.model
        n_harmonics = exp.get("n_harmonics", cfg.model.n_harmonics)
        return cls(
            sr=cfg.model.sr,
            frame_hop=cfg.model.frame_hop,
            n_harmonics=n_harmonics,
            z_dim=cfg.model.z_dim,
            noise_bands=cfg.model.noise_bands,
            noise_window=cfg.model.noise_window,
            reverb_len=cfg.model.reverb_len,
            loudness_n_fft=cfg.model.get("loudness_n_fft", 512),
            gru_hidden=cfg.model.gru_hidden,
            mlp_hidden=cfg.model.mlp_hidden,
            mlp_layers=cfg.model.mlp_layers,
            n_voices=exp.n_voices,
            use_z=exp.use_z,
            use_reverb=exp.use_reverb,
            use_noise=exp.get("use_noise", True),
            pitch_source=exp.get("pitch_source", "basic_pitch"),
        )

    def _synthesise(
        self,
        pitch: torch.Tensor,
        velocity: torch.Tensor,
        loudness: torch.Tensor,
        z: torch.Tensor | None,
    ) -> tuple[torch.Tensor, dict]:
        """Decoder and synthesisers for a block of frames, before reverb.

        Args:
            pitch:    (B, V, T_frames) fundamental frequency in Hz (0 = silence)
            velocity: (B, V, T_frames) in [0, 1]
            loudness: (B, T_frames) normalised A-weighted loudness
            z:        (B, T_frames, z_dim) or None when `use_z=False`

        Returns `(mix, parts)` where `mix` is the dry harmonic+noise sum
        `(B, T_frames * frame_hop)` and `parts` holds the intermediates that
        `forward`'s aux dict reports.

        This is the whole-file path used by `forward` (training / evaluation on
        clips). `render` does not call it: rendering a whole recording has to
        block the oscillator bank, which means threading decoder and oscillator
        state across blocks — see `_decode_block` and `render`.
        """
        from polyddsp.model.parity_ops import scale_f0_hz

        # Decoder always sees a perceptually-linear pitch axis (hz_to_midi/127).
        # Synth always sees raw f0 in Hz so harmonic frequencies are correct.
        pitch_for_decoder = scale_f0_hz(pitch)

        harm_dist, amp_v, noise_mags = self.decoder(pitch_for_decoder, velocity, loudness, z)

        # Per-voice harmonic synth (already vectorised across V).
        audio_harm = self.additive(pitch=pitch, harm_dist=harm_dist, amp_v=amp_v)

        # Per-voice noise: batch-fold V into batch dim, run one stateless synth,
        # sum the V independent realisations in time — matches the data-generating
        # process for synthetic poly mixes (V independent solo recordings summed)
        # and reduces to standard DDSP noise for V=1.
        if self.use_noise:
            B, V, T_frames, n_bands = noise_mags.shape
            noise_v = self.noise_synth(noise_mags.reshape(B * V, T_frames, n_bands))
            T_samples = noise_v.shape[-1]
            audio_noise = noise_v.reshape(B, V, T_samples).sum(dim=1)
            audio_noise = audio_noise[..., : audio_harm.shape[-1]]
        else:
            audio_noise = torch.zeros_like(audio_harm)

        mix = audio_harm + audio_noise
        parts = dict(
            noise_mags=noise_mags,
            harm_dist=harm_dist,
            amp_v=amp_v,
            audio_harm=audio_harm,
            audio_noise=audio_noise,
        )
        return mix, parts

    def _decode_block(
        self,
        pitch_scaled: torch.Tensor,
        velocity: torch.Tensor,
        loudness: torch.Tensor,
        z: torch.Tensor | None,
        h_0: torch.Tensor | None,
        n_core: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """`MonoDecoder.forward` with the GRU's hidden state threaded through.

        `MonoDecoder.forward` drops the GRU's final hidden state (`gru_out, _ =
        self.gru(cat)`), so calling it once per block would silently restart the
        recurrence at every block boundary — the decoder outputs would then
        differ from a whole-file pass no matter how exact the oscillator is.
        Rather than change `decoder.py` (whose `forward` signature is what
        training and the parity tests are written against), this method runs the
        decoder's own submodules in exactly the order `MonoDecoder.forward` does
        and threads `h_0` / `h_n` through `self.decoder.gru` itself. Everything
        except the GRU is frame-wise, so nothing else needs state.
        `tests/test_infer.py::test_decode_block_matches_mono_decoder` pins the
        two paths together.

        `n_core` frames are the block proper; any frames beyond that are the
        one-frame look-ahead `AdditiveSynth`'s amplitude upsampler needs. The
        returned `h_n` is the state *after* frame `n_core - 1`, so the next
        block resumes on a contiguous frame grid — the look-ahead frame is
        computed from `h_n` but does not advance it. A GRU is strictly causal, so
        its output at the look-ahead frame is the whole-file output there.

        Returns `(harm_dist, amp_v, noise_mags, h_n)` over *all* supplied frames.
        """
        from polyddsp.model.decoder import _modified_sigmoid, _stack_voice_features

        dec = self.decoder
        B, V, T = pitch_scaled.shape
        vel_in = velocity if dec.use_velocity else None
        feat_in = _stack_voice_features(pitch_scaled, vel_in, loudness, z if dec.use_z else None)

        idx = 0
        feats = [dec.f0_mlp(feat_in[..., idx:idx + 1])]
        idx += 1
        if dec.use_velocity:
            feats.append(dec.vel_mlp(feat_in[..., idx:idx + 1]))
            idx += 1
        feats.append(dec.loud_mlp(feat_in[..., idx:idx + 1]))
        idx += 1
        if dec.use_z:
            feats.append(dec.z_mlp(feat_in[..., idx:]))
        cat = torch.cat(feats, dim=-1)

        gru_core, h_n = dec.gru(cat[:, :n_core], h_0)
        if T > n_core:
            gru_ahead, _ = dec.gru(cat[:, n_core:], h_n)
            gru_out = torch.cat([gru_core, gru_ahead], dim=1)
        else:
            gru_out = gru_core
        post = dec.post_mlp(torch.cat([cat, gru_out], dim=-1))
        head_out = dec.head(post)  # (B*V, T, 1+H+n_bands)

        amp_v = _modified_sigmoid(head_out[..., 0]).reshape(B, V, T)
        harm_dist = head_out[..., 1:1 + dec.n_harmonics].reshape(B, V, T, dec.n_harmonics)
        noise_mags = head_out[..., 1 + dec.n_harmonics:].reshape(B, V, T, dec.n_bands)
        return harm_dist, amp_v, noise_mags, h_n

    def _conditioning(
        self,
        audio: torch.Tensor,
        pitch: torch.Tensor | None,
        velocity: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, dict]:
        """Pitch / loudness / z over the whole input, trimmed to a common frame count."""
        pitch_out = self.pitch_encoder(
            audio, pitch_hint=pitch, velocity_hint=velocity,
        )
        loudness = self.loudness(audio, normalise=True)
        z = self.z_encoder(audio) if self.use_z else None

        target_frames = audio.shape[-1] // self.frame_hop
        pitch = pitch_out["pitch"][..., :target_frames]
        velocity = pitch_out["velocity"][..., :target_frames]
        loudness = loudness[..., :target_frames]
        if z is not None:
            z = z[:, :target_frames, :]
        return pitch, velocity, loudness, z, pitch_out["bp_post"]

    def forward(
        self,
        audio: torch.Tensor,
        pitch: torch.Tensor | None = None,
        velocity: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict]:
        pitch, velocity, loudness, z, bp_post = self._conditioning(audio, pitch, velocity)

        mix, parts = self._synthesise(pitch, velocity, loudness, z)

        out = self.reverb(mix) if self.use_reverb else mix
        out = out[..., : audio.shape[-1]]

        aux = dict(
            bp_post=bp_post,
            pitch=pitch,
            velocity=velocity,
            loudness=loudness,
            z=z,
            **parts,
        )
        return out, aux

    @torch.no_grad()
    def render(
        self,
        audio: torch.Tensor,
        pitch: torch.Tensor | None = None,
        velocity: torch.Tensor | None = None,
        chunk_frames: int = 1000,
    ) -> torch.Tensor:
        """Resynthesise arbitrary-length audio without a whole-file synth pass.

        `forward` is fine for training clips but cannot render a whole recording:
        `AdditiveSynth` holds several `(B, V*n_harmonics, T_samples)` fp32
        tensors, ~16 kB of working set per audio sample at V=10 / H=100, so a
        few minutes of audio needs tens of GB. `render` splits the chain by cost
        and blocks only the expensive stage, carrying exact state across blocks
        so the result matches a whole-file `forward` numerically rather than
        approximately:

        * **Conditioning** (pitch encoder, loudness, z) runs once over the whole
          input, exactly as `forward` does, so note timing and the loudness
          envelope stay globally consistent instead of restarting per block.
          This is still O(T) memory — a very long input needs a couple of GB —
          just with a far smaller constant than the oscillator bank.
        * **Decoder + harmonic synth** run on consecutive blocks of
          `chunk_frames` frames. The decoder GRU's hidden state is threaded from
          block to block (`_decode_block`) and the oscillator phase is carried as
          `initial_phase` / `final_phase` (`AdditiveSynth`, mod 2π so fp32 does
          not lose resolution over a long file). Each block is handed one frame
          of look-behind and one of look-ahead — `AdditiveSynth.keep_frames`
          explains why the two upsamplers need them — and returns exactly its
          own `chunk_frames * frame_hop` samples, identical to a whole-file
          pass.
        * **Filtered noise** runs *once*, whole-file, after the loop: only the
          small `(B, V, T_frames, n_bands)` magnitudes are accumulated per block.
          `FilteredNoise` is `(B*V, T_frames, frame_hop)`-shaped internally
          (~192 MB at V=10 for five minutes, so it fits), and running it once
          avoids per-frame overlap-add seams at the block joins entirely.
        * **Reverb** is applied once to the fully assembled dry mix. `Reverb` is
          LTI, so one FFT convolution over the whole dry signal is exactly a
          whole-file pass, whereas per-block reverb would truncate each block's
          3-second IR tail at the block boundary.

        `FilteredNoise` draws fresh uniform noise on every call, so with
        `use_noise=True` a render equals `forward` only statistically. With
        `use_noise=False` — and, for `use_noise=True`, against another `render`
        under the same RNG seed — the match is numerical: block-vs-whole-file
        differences are ~1e-6 peak, from fp32 rounding in the phase carry and in
        splitting the GRU scan, not from any seam.

        Args:
            audio: (B, T) input at `self.sr`.
            pitch, velocity: (B, V, T_frames) conditioning, required when
                `pitch_source="cached_basic_pitch"`.
            chunk_frames: frames of audio synthesised per block. The default
                1000 frames is 4 s at 16 kHz / hop 64 — the training horizon.
        Returns:
            (B, T) — the same length as `audio`. Because synthesis works on whole
            frames, a trailing partial frame (`T % frame_hop`) is emitted as
            zeros; feed frame-aligned audio if that matters.
        """
        if chunk_frames < 1:
            raise ValueError(f"chunk_frames must be >= 1, got {chunk_frames}")

        from polyddsp.model.parity_ops import scale_f0_hz

        pitch, velocity, loudness, z, _ = self._conditioning(audio, pitch, velocity)
        pitch_scaled = scale_f0_hz(pitch)
        total_frames = pitch.shape[-1]
        hop = self.frame_hop
        B = audio.shape[0]
        T_out = total_frames * hop

        dry = audio.new_zeros(B, T_out)
        noise_mag_blocks: list[torch.Tensor] = []
        h: torch.Tensor | None = None
        phase: torch.Tensor | None = None
        tail: tuple[torch.Tensor, torch.Tensor] | None = None  # decoder out at frame `start-1`

        for start in range(0, total_frames, chunk_frames):
            end = min(start + chunk_frames, total_frames)
            n_core = end - start
            ahead = min(end + 1, total_frames)  # one look-ahead frame for the amp lattice

            z_blk = z[:, start:ahead, :] if z is not None else None
            harm_dist, amp_v, noise_mags, h = self._decode_block(
                pitch_scaled[..., start:ahead],
                velocity[..., start:ahead],
                loudness[..., start:ahead],
                z_blk,
                h,
                n_core,
            )
            noise_mag_blocks.append(noise_mags[:, :, :n_core, :])
            # Stash frame `end-1` before prepending: it is the next block's look-behind.
            next_tail = (harm_dist[:, :, n_core - 1:n_core, :], amp_v[:, :, n_core - 1:n_core])

            if tail is not None:
                harm_dist = torch.cat([tail[0], harm_dist], dim=2)
                amp_v = torch.cat([tail[1], amp_v], dim=2)
                lo = start - 1
            else:
                lo = start
            i0 = start - lo
            block, phase = self.additive(
                pitch=pitch[..., lo:ahead],
                harm_dist=harm_dist,
                amp_v=amp_v,
                initial_phase=phase,
                return_phase=True,
                keep_frames=(i0, i0 + n_core),
            )
            dry[:, start * hop : end * hop] = block
            tail = next_tail

        if self.use_noise and noise_mag_blocks:
            noise_mags = torch.cat(noise_mag_blocks, dim=2)
            _, V, T_frames, n_bands = noise_mags.shape
            noise_v = self.noise_synth(noise_mags.reshape(B * V, T_frames, n_bands))
            audio_noise = noise_v.reshape(B, V, -1).sum(dim=1)
            dry = dry + audio_noise[..., :T_out]

        out = self.reverb(dry) if self.use_reverb else dry
        T_in = audio.shape[-1]
        if out.shape[-1] < T_in:
            out = torch.cat([out, out.new_zeros(B, T_in - out.shape[-1])], dim=-1)
        return out[..., :T_in]

    # ------------------------------------------------------------------
    # Streaming export (nn~ TorchScript for SuperCollider `nn.ar`)
    # ------------------------------------------------------------------

    def to_nn_tilde(
        self,
        *,
        sample_rate: int = 48_000,
        frames_per_block: int = 4,
        frame_rate: float = 250.0,
    ) -> torch.jit.ScriptModule:
        """Script the synthesis path in the `nn~` format `nn.ar` loads.

        `nn.ar` moves audio channels only: it cannot call a tracker, so Basic
        Pitch is out and the host feeds the conditioning itself. It also cannot
        pass state in or out, so the recurrent state lives *inside* the module as
        registered buffers.

        The graph is the harmonic synthesis path of `render`, rebuilt at
        `sample_rate`: the decoder is frame-rate, so its weights and its 250 Hz
        control rate are unchanged and only the oscillator/upsampler lengths
        scale (`sr=48000, hop=192` instead of `sr=16000, hop=64`). Both are 4 ms
        frames, so a checkpoint trained at 16 kHz streams at 48 kHz without
        resampling the audio path.

        Args:
            sample_rate: host sample rate.
            frames_per_block: frames per `forward` call (4 frames = 16 ms at the
                250 Hz frame rate).
            frame_rate: control rate of the training config
                (`sr / frame_hop`); must match, or the decoder sees a different
                pitch/velocity cadence.

        Not exported, and why:

        * the filtered-noise stem — `FilteredNoise.forward` derives its FFT size
          from a Python int (`_next_pow2(ir.shape[-1])`), which TorchScript
          cannot type, so scripting it is blocked on that file;
        * reverb — `Reverb` convolves a whole signal, and a per-block
          convolution would truncate the IR tail at every block boundary;
        * Basic Pitch and `ZEncoder` — neither scripts (nnAudio CQT plus
          Python-loop note extraction; torchaudio MFCC).
        """
        if not self.decoder.use_velocity:
            raise ValueError(
                "nn~ export needs per-voice velocity, i.e. n_voices > 1; this model "
                f"has n_voices={self.n_voices} and the decoder drops the velocity stream"
            )
        if self.decoder.use_z:
            raise ValueError("nn~ export does not carry the z stream (use_z=True)")
        hop = int(round(sample_rate / frame_rate))
        if frames_per_block < 2:
            raise ValueError("frames_per_block must be >= 2 (one frame is held back as look-ahead)")

        dec = self.decoder
        core = NNTildeStream(
            dec.f0_mlp,
            dec.vel_mlp,
            dec.loud_mlp,
            dec.gru,
            dec.post_mlp,
            dec.head,
            n_voices=self.n_voices,
            n_harmonics=dec.n_harmonics,
            sample_rate=sample_rate,
            hop=hop,
            frames_per_block=frames_per_block,
        )
        core.eval()
        return torch.jit.script(core)


def _exp_sigmoid(x: torch.Tensor) -> torch.Tensor:
    """`noise.exp_sigmoid` with its constants inlined, for the scripted path."""
    return 2.0 * torch.sigmoid(x).pow(2.302585092994046) + 1e-7


def _modified_sigmoid(x: torch.Tensor) -> torch.Tensor:
    """`decoder._modified_sigmoid`, renamed for the scripted path."""
    return 2.0 * torch.sigmoid(x).pow(2.302585092994046) + 1e-7


def _upsample_with_windows(x: torch.Tensor, n_timesteps: int) -> torch.Tensor:
    """`parity_ops.upsample_with_windows(..., add_endpoint=False)`, scriptable.

    Same Hann constant-overlap-add and the same hop-sized trim at both ends,
    written without the Python-only validation the eager helper carries.
    """
    n_frames = x.shape[1]
    n_intervals = n_frames - 1
    hop_size = n_timesteps // n_intervals
    window_length = 2 * hop_size
    window = torch.hann_window(window_length, dtype=x.dtype, device=x.device)
    b, t, c = x.shape
    flat = x.permute(0, 2, 1).reshape(b * c, 1, t)
    kernel = window.view(1, 1, window_length)
    out = torch.nn.functional.conv_transpose1d(flat, kernel, stride=hop_size, padding=0)
    out = out[..., hop_size:-hop_size]
    return out.reshape(b, c, -1).permute(0, 2, 1).contiguous()


def _angular_cumsum(
    omegas: torch.Tensor,
    chunk_size: int,
    initial_phase: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """`additive.angular_cumsum(..., return_final=True)`, scriptable.

    Same construction: per-chunk fp32 cumsum, inter-chunk offsets carried in
    fp64 and reduced mod 2π, so the accumulator stays bounded and split-invariant
    at every chunk boundary.
    """
    two_pi = 6.283185307179586
    n_batch = omegas.shape[0]
    n_time = omegas.shape[1]
    n_chan = omegas.shape[2]
    n_chunks = n_time // chunk_size

    chunks = omegas.reshape(n_batch, n_chunks, chunk_size, n_chan)
    phase = torch.cumsum(chunks, dim=2)

    ends = phase[:, :, -1].double() % two_pi
    incl = torch.cumsum(ends, dim=1)
    excl = torch.cat([torch.zeros_like(incl[:, :1]), incl[:, :-1]], dim=1)
    excl = excl + initial_phase.double()
    excl = excl % two_pi

    phase = phase + excl.unsqueeze(2).to(phase.dtype)
    phase = phase.remainder(two_pi)
    phase = phase.reshape(n_batch, n_time, n_chan)

    final = (incl[:, -1:] + initial_phase.double()) % two_pi
    return phase, final.to(omegas.dtype)


class NNTildeStream(nn.Module):
    """`nn~` streaming module: conditioning channels in, one audio channel out.

    Written for `torch.jit.script`, so it carries no shape-derived Python control
    flow and no `nn~`-invisible state: everything the block loop in
    `PolyDDSP.render` threads between blocks lives in registered buffers, because
    an `nn.ar` model can neither receive nor return state.

    ## Channels

    Input `(2 * n_voices + 1, n)` at `sample_rate`: `n_voices` pitch channels in
    Hz, then `n_voices` velocity channels in `[0, 1]`, then one loudness channel.
    Output `(1, n)`, with `n == frames_per_block * hop`.

    ## Latency and look-ahead

    A block's samples cannot be rendered until the frame *after* the block exists:
    the Hann amplitude upsampler needs one frame of look-ahead, and the linear
    frequency interpolator one frame of look-behind. So each call renders the
    *previous* call's frames — it holds them in `pending_*` buffers, uses this
    call's first frame as their look-ahead, and returns their audio. The first
    call after `reset()` therefore returns one block of zeros; latency is
    `frames_per_block * hop` samples (16 ms at 48 kHz / 4 frames). The look-behind
    of the first rendered block repeats that block's own first frame, which is
    what `render` clamps to, so the samples agree with `render` from the start
    (pinned by `tests/test_torchscript.py`).

    ## State buffers

    `h` (GRU), `phase` (oscillator, mod 2π), `tail_harm`/`tail_amp` (decoder
    outputs of the look-behind frame), `prev_pitch`, and the `pending_*` frames.
    `reset()` clears all of them.
    """

    def __init__(
        self,
        f0_mlp: nn.Module,
        vel_mlp: nn.Module,
        loud_mlp: nn.Module,
        gru: nn.Module,
        post_mlp: nn.Module,
        head: nn.Module,
        *,
        n_voices: int,
        n_harmonics: int,
        sample_rate: int,
        hop: int,
        frames_per_block: int,
    ) -> None:
        super().__init__()
        # The decoder's individual pieces, not the `MonoDecoder`: its forward
        # branches on `self.z_mlp` / `self.vel_mlp`, which TorchScript cannot
        # compile when those attributes are absent, and `torch.jit.script`
        # compiles every submodule method whether it is called or not.
        self.parts = _DecoderParts(f0_mlp, vel_mlp, loud_mlp, gru, post_mlp, head)
        self.n_voices = n_voices
        self.n_harmonics = n_harmonics
        self.sr = sample_rate
        self.hop = hop
        self.frames_per_block = frames_per_block

        self.register_buffer("h", torch.zeros(1, n_voices, gru.hidden_size))
        self.register_buffer("phase", torch.zeros(1, 1, n_voices * n_harmonics))
        self.register_buffer("tail_harm", torch.zeros(1, n_voices, n_harmonics))
        self.register_buffer("tail_amp", torch.zeros(1, n_voices))
        self.register_buffer("prev_pitch", torch.zeros(n_voices))
        self.register_buffer("pending_pitch", torch.zeros(1, n_voices, frames_per_block))
        self.register_buffer("pending_vel", torch.zeros(1, n_voices, frames_per_block))
        self.register_buffer("pending_loud", torch.zeros(1, frames_per_block))
        self.register_buffer("primed", torch.zeros(1, dtype=torch.int64))

        # nn~ metadata: the model advertises the methods nn.ar may call as a
        # string list (see NNModel.sc and the nnar test model). Only `forward`:
        # nn.ar probes each listed method's input/output arity, and `reset` takes
        # no tensor argument, so listing it drops the whole list.
        self._methods = ["forward"]

    @torch.jit.export
    def get_methods(self) -> List[str]:
        return self._methods

    @torch.jit.export
    def get_attributes(self) -> List[str]:
        # No settable attributes: the state buffers are driven by `forward`, and
        # nn~'s attribute mechanism is only for user-poked parameters.
        return torch.jit.annotate(List[str], [])

    @torch.jit.export
    def reset(self) -> None:
        """Clear the recurrent state, the oscillator phase and the pending frames."""
        self.h = torch.zeros_like(self.h)
        self.phase = torch.zeros_like(self.phase)
        self.tail_harm = torch.zeros_like(self.tail_harm)
        self.tail_amp = torch.zeros_like(self.tail_amp)
        self.prev_pitch = torch.zeros_like(self.prev_pitch)
        self.pending_pitch = torch.zeros_like(self.pending_pitch)
        self.pending_vel = torch.zeros_like(self.pending_vel)
        self.pending_loud = torch.zeros_like(self.pending_loud)
        self.primed = torch.zeros_like(self.primed)

    @torch.jit.export
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n_voices = self.n_voices
        hop = self.hop
        frames = self.frames_per_block
        n = x.size(1)
        if n < 2 * hop or n % hop != 0 or n != frames * hop:
            # nn.ar probes a model by calling it with tiny buffers before it
            # commits to a buffer size, so short or unaligned calls must not
            # raise: answer with silence and leave the state untouched. Live
            # calls come in at exactly frames_per_block * hop (the bufferSize
            # the host passes).
            return torch.zeros(1, n, dtype=x.dtype)

        controls = x.reshape(2 * n_voices + 1, frames, hop)
        pitch = controls[0:n_voices, :, 0].unsqueeze(0)  # (1, V, frames)
        velocity = controls[n_voices: 2 * n_voices, :, 0].unsqueeze(0)
        loudness = controls[2 * n_voices: 2 * n_voices + 1, :, 0]  # (1, frames)

        if int(self.primed.item()) == 0:
            # Nothing to render yet: park this block and wait for the frame that
            # will be its look-ahead. The look-behind for the first rendered
            # block repeats its own first frame, which is what `render` clamps to.
            self.pending_pitch = pitch
            self.pending_vel = velocity
            self.pending_loud = loudness
            self.prev_pitch = pitch[:, :, 0].squeeze(0)
            self.primed = torch.ones_like(self.primed)
            return torch.zeros(1, n, dtype=x.dtype)

        # This block's first frame is the pending block's look-ahead frame.
        ahead_pitch = pitch[:, :, 0:1]
        pitch_window = torch.cat(
            [self.prev_pitch.unsqueeze(0).unsqueeze(2), self.pending_pitch, ahead_pitch],
            dim=2,
        )  # (1, V, frames + 2)

        harm_blk, amp_blk, ahead_harm, ahead_amp, h_new = _stream_decode(
            self.parts,
            self.h,
            self.pending_pitch,
            self.pending_vel,
            self.pending_loud,
            ahead_pitch,
            velocity[:, :, 0:1],
            loudness[:, 0:1],
            n_voices,
            self.n_harmonics,
        )
        self.h = h_new

        harm_dist = torch.cat([self.tail_harm.unsqueeze(2), harm_blk, ahead_harm], dim=2)
        amp_v = torch.cat([self.tail_amp.unsqueeze(2), amp_blk, ahead_amp], dim=2)

        audio, phase_new = _stream_synthesise(
            pitch_window,
            harm_dist,
            amp_v,
            self.phase,
            self.sr,
            hop,
            n_voices,
            self.n_harmonics,
        )
        self.phase = phase_new

        self.tail_harm = harm_blk[:, :, frames - 1]
        self.tail_amp = amp_blk[:, :, frames - 1]
        self.prev_pitch = self.pending_pitch[:, :, frames - 1].squeeze(0)
        self.pending_pitch = pitch
        self.pending_vel = velocity
        self.pending_loud = loudness
        return audio

class _DecoderParts(nn.Module):
    """Plain holder for the decoder's pieces.

    A scripted *function* cannot take `nn.Module` parameters (TorchScript has no
    module interface here), but it can take a concrete module class, and holding
    the pieces this way keeps them out of `NNTildeStream`'s own method list —
    which is what `nn.ar` enumerates.
    """

    def __init__(
        self,
        f0_mlp: nn.Module,
        vel_mlp: nn.Module,
        loud_mlp: nn.Module,
        gru: nn.Module,
        post_mlp: nn.Module,
        head: nn.Module,
    ) -> None:
        super().__init__()
        self.f0_mlp = f0_mlp
        self.vel_mlp = vel_mlp
        self.loud_mlp = loud_mlp
        self.gru = gru
        self.post_mlp = post_mlp
        self.head = head


def _stream_decode(
    parts: _DecoderParts,
    h: torch.Tensor,
    pitch: torch.Tensor,
    velocity: torch.Tensor,
    loudness: torch.Tensor,
    ahead_pitch: torch.Tensor,
    ahead_velocity: torch.Tensor,
    ahead_loudness: torch.Tensor,
    n_voices: int,
    n_harm: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decoder for one block plus its look-ahead frame, scripted.

    Module-level rather than a method of `NNTildeStream`: `torch.jit.script`
    turns every private method into a callable method of the module, and `nn.ar`
    probes each advertised method by calling it, so helper methods that cannot
    take a raw audio buffer break its method enumeration.

    The GRU advances over the whole block (so its state matches `render`'s after
    the block), then decodes the look-ahead frame from that state without
    advancing it — `render`'s `_decode_block` split.
    """
    frames = pitch.size(2)

    pitch_all = torch.cat([pitch, ahead_pitch], dim=2)
    vel_all = torch.cat([velocity, ahead_velocity], dim=2)
    loud_all = torch.cat([loudness, ahead_loudness], dim=1)  # (1, frames + 1)

    # Hz -> MIDI/127, DDSP's perceptually-linear pitch axis for the decoder.
    psc = 12.0 * (torch.log2(pitch_all.clamp_min(1e-10)) - 8.78135971352472) + 69.0
    psc = torch.where(pitch_all <= 0.0, torch.zeros_like(psc), psc) / 127.0

    # Voice slots fold into the batch dim, as `_stack_voice_features` does for
    # `MonoDecoder` (voice-major reshape, no transpose).
    pitch_flat = psc.reshape(n_voices, frames + 1, 1)
    vel_flat = vel_all.reshape(n_voices, frames + 1, 1)
    loud_flat = loud_all.expand(n_voices, frames + 1).unsqueeze(-1)

    cat = torch.cat(
        [parts.f0_mlp(pitch_flat), parts.vel_mlp(vel_flat), parts.loud_mlp(loud_flat)],
        dim=-1,
    )

    gru_core, h_new = parts.gru(cat.narrow(1, 0, frames), h)
    gru_ahead, _ = parts.gru(cat.narrow(1, frames, 1), h_new)
    gru_out = torch.cat([gru_core, gru_ahead], dim=1)

    post = parts.post_mlp(torch.cat([cat, gru_out], dim=-1))
    head_out = parts.head(post)

    amp = _modified_sigmoid(head_out[..., 0]).reshape(1, n_voices, frames + 1)
    harm = head_out[..., 1: 1 + n_harm].reshape(1, n_voices, frames + 1, n_harm)
    return (
        harm.narrow(2, 0, frames),
        amp.narrow(2, 0, frames),
        harm.narrow(2, frames, 1),
        amp.narrow(2, frames, 1),
        h_new,
    )


def _stream_synthesise(
    pitch: torch.Tensor,
    harm_dist: torch.Tensor,
    amp_v: torch.Tensor,
    phase0: torch.Tensor,
    sr: int,
    hop: int,
    n_voices: int,
    n_harm: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Harmonic bank over `pitch`'s frames, emitting all but the outer two.

    Mirrors `AdditiveSynth.forward(..., keep_frames=(1, 1 + n_keep))`: the first
    frame is look-behind context for the linear frequency interpolator, the last
    is look-ahead context for the Hann amplitude upsampler. Module-level for the
    same reason as `_stream_decode`.
    """
    n_chan = n_voices * n_harm
    n_window = pitch.size(2)
    n_keep = n_window - 2
    t_samples = n_keep * hop
    nyquist = float(sr) / 2.0

    hd = _exp_sigmoid(harm_dist)
    ratios = torch.arange(1, n_harm + 1, dtype=pitch.dtype, device=pitch.device)
    harm_freqs = pitch.unsqueeze(-1) * ratios  # (1, V, window, H)
    hd = torch.where(harm_freqs >= nyquist, torch.zeros_like(hd), hd)
    denom = hd.sum(dim=-1, keepdim=True)
    denom = torch.where(denom == 0.0, torch.full_like(denom, 1e-7), denom)
    hd = hd / denom

    amp_per_h = amp_v.unsqueeze(-1) * hd  # (1, V, window, H)

    # Harmonic frequencies: linear upsample across every supplied frame, then
    # drop the look-behind frame's samples.
    hf = harm_freqs.permute(0, 1, 3, 2).reshape(1, n_chan, n_window)
    hf_s = torch.nn.functional.interpolate(
        hf, size=n_window * hop, mode="linear", align_corners=False
    )
    harm_freqs_s = hf_s.narrow(2, hop, t_samples)  # (1, chan, T_samples)

    # Amplitudes: Hann constant-overlap-add over the block plus its look-ahead
    # frame, then the sample-rate Nyquist mask.
    amp_sl = amp_per_h.narrow(2, 1, n_keep + 1).permute(0, 1, 3, 2).reshape(
        1, n_chan, n_keep + 1
    )
    amp_s = _upsample_with_windows(amp_sl.transpose(1, 2), t_samples)
    amp_s = amp_s.transpose(1, 2)  # (1, chan, T_samples)
    amp_s = torch.where(harm_freqs_s >= nyquist, torch.zeros_like(amp_s), amp_s)

    omegas = harm_freqs_s * (6.283185307179586 / float(sr))
    phase, final_phase = _angular_cumsum(omegas.transpose(1, 2), hop, phase0)
    audio = (torch.sin(phase) * amp_s.transpose(1, 2)).sum(dim=-1)
    return audio, final_phase
