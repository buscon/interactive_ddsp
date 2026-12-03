"""
GenericControlDDSP: a harmonic+noise differentiable synthesizer conditioned on
N arbitrary control channels from a paired-take manifest (not hardcoded f0/rpm/torque).

Unlike EngineDDSP, this model:
- Accepts N control channels instead of fixed 3 (f0, rpm, torque)
- Does NOT use f0-driven phase accumulation (generic controls, not engine order)
- Uses sound conditioning via embedding (same as EngineDDSP pattern)
- All controls are encoded via per-channel MLPs and concatenated

Depends only on .synth (pure PyTorch) -- no third-party DDSP/RAVE package required.
"""
import math
import torch
import torch.nn as nn
from .synth import (mlp, gru, scale_function, remove_above_nyquist, upsample,
                     harmonic_synth, amp_to_impulse_response, fft_convolve,
                     Reverb)


class GenericControlDDSP(nn.Module):
    """
    Generic DDSP model for N control channels.
    
    Architecture:
    1. Per-channel MLP encoding: n_controls separate MLPs, each mlp(1, hidden_size, 3)
    2. Sound embedding: nn.Embedding(n_sounds, sound_emb_dim)
    3. GRU: Input = concatenated controls + sound_emb; output = (batch, seq_len, hidden_size)
    4. Output MLP: mlp(hidden_size + n_controls + sound_emb_dim, hidden_size, 3)
    5. Projection heads:
       - Harmonic: Linear(hidden_size, n_harmonic + 1) → amplitudes + total_amp
       - Noise: Linear(hidden_size, n_bands) → filtered noise bands
    6. Reverb: Same Reverb from engine_ddsp.synth
    """
    
    def __init__(
        self,
        n_controls: int,
        channel_names: list[str] | None = None,
        hidden_size: int = 512,
        n_harmonic: int = 100,
        n_bands: int = 65,
        sampling_rate: int = 48000,
        block_size: int = 480,
        sound_emb_dim: int = 16,
        n_sounds: int = 5,
        f0_base_hz_override: list[float] | None = None,
    ):
        super().__init__()
        
        self.n_controls = n_controls
        self.channel_names = channel_names or [f"ch{i}" for i in range(n_controls)]
        self.hidden_size = hidden_size
        self.n_harmonic = n_harmonic
        self.n_bands = n_bands
        self.sampling_rate = sampling_rate
        self.block_size = block_size
        self.sound_emb_dim = sound_emb_dim
        self.n_sounds = n_sounds
        self.f0_base_hz_override = f0_base_hz_override
        
        # Register buffers
        self.register_buffer("sampling_rate_buf", torch.tensor(sampling_rate))
        self.register_buffer("block_size_buf", torch.tensor(block_size))
        
        # Per-channel MLP encoding (like EngineDDSP's in_mlps)
        self.in_mlps = nn.ModuleList(
            [mlp(1, hidden_size, 3) for _ in range(n_controls)]
        )
        
        # Sound embedding
        self.sound_emb = nn.Embedding(n_sounds, sound_emb_dim)
        
        # GRU: input = n_controls * hidden_size (encoded controls) + sound_emb_dim
        # Note: We use nn.GRU directly since the gru() helper assumes input = n_inputs * hidden_size
        gru_input_size = n_controls * hidden_size + sound_emb_dim
        self.gru = nn.GRU(gru_input_size, hidden_size, batch_first=True)
        
        # Output MLP: input = hidden_size (gru out) + n_controls (raw controls) + sound_emb_dim
        out_mlp_input = hidden_size + n_controls + sound_emb_dim
        self.out_mlp = mlp(out_mlp_input, hidden_size, 3)
        
        # Projection heads
        self.proj_matrices = nn.ModuleList([
            nn.Linear(hidden_size, n_harmonic + 1),  # harmonic: amplitudes + total_amp
            nn.Linear(hidden_size, n_bands),         # noise: filtered noise bands
        ])
        
        # Reverb
        self.reverb = Reverb(sampling_rate, sampling_rate)
        
        # Realtime cache buffers
        # GRU hidden state: (num_layers=1, batch, hidden_size)
        self.register_buffer("cache_gru", torch.zeros(1, 1, hidden_size))
        self.register_buffer("phase", torch.zeros(1))
        
        # Print model summary
        self._print_summary()
    
    def _print_summary(self):
        """Print model architecture summary."""
        n_params = sum(p.numel() for p in self.parameters())
        print(f"GenericControlDDSP:")
        print(f"  n_controls: {self.n_controls}")
        print(f"  channel_names: {self.channel_names}")
        print(f"  hidden_size: {self.hidden_size}")
        print(f"  n_harmonic: {self.n_harmonic}")
        print(f"  n_bands: {self.n_bands}")
        print(f"  sampling_rate: {self.sampling_rate}")
        print(f"  block_size: {self.block_size}")
        print(f"  sound_emb_dim: {self.sound_emb_dim}")
        print(f"  n_sounds: {self.n_sounds}")
        if self.f0_base_hz_override is not None:
            print(f"  f0_base_hz_override: {self.f0_base_hz_override}")
        print(f"  Total parameters: {n_params:,}")
    
    def forward(
        self,
        controls: torch.Tensor,    # (batch, seq_len, n_controls)
        sound_id: torch.Tensor,    # (batch,) long tensor
    ) -> torch.Tensor:             # (batch, seq_len * block_size, 1) audio
        """
        Forward pass.
        
        Args:
            controls: Control matrix (batch, seq_len, n_controls)
            sound_id: Sound indices (batch,)
        
        Returns:
            Audio waveform (batch, seq_len * block_size, 1)
        """
        batch, seq_len, _ = controls.shape
        
        # Per-channel encoding
        encoded_controls = []
        for i in range(self.n_controls):
            ch_input = controls[..., i:i+1]  # (batch, seq_len, 1)
            encoded = self.in_mlps[i](ch_input)  # (batch, seq_len, hidden_size)
            encoded_controls.append(encoded)
        
        # Concatenate encoded controls
        encoded = torch.cat(encoded_controls, dim=-1)  # (batch, seq_len, n_controls * hidden_size)
        
        # Add sound embedding
        sound_emb = self.sound_emb(sound_id)  # (batch, sound_emb_dim)
        sound_emb_expanded = sound_emb.unsqueeze(1).expand(-1, seq_len, -1)  # (batch, seq_len, sound_emb_dim)
        
        # Concatenate for GRU input
        gru_input = torch.cat([encoded, sound_emb_expanded], dim=-1)  # (batch, seq_len, gru_input_size)
        
        # GRU
        gru_out, _ = self.gru(gru_input)  # (batch, seq_len, hidden_size)
        
        # Concatenate for output MLP: gru_out + raw controls + sound_emb
        out_input = torch.cat([gru_out, controls, sound_emb_expanded], dim=-1)
        hidden = self.out_mlp(out_input)  # (batch, seq_len, hidden_size)
        
        # Harmonic projection
        param = scale_function(self.proj_matrices[0](hidden))  # (batch, seq_len, n_harmonic + 1)
        total_amp = param[..., :1]  # (batch, seq_len, 1)
        amplitudes = param[..., 1:]  # (batch, seq_len, n_harmonic)
        
        # For harmonic synth, we need f0. Since we don't have f0 in generic mode,
        # we use a fixed base frequency (e.g., 220 Hz) or derive from first control.
        # Here we use a learned pseudo-f0 from the first control channel as a proxy.
        # This is a design choice: generic controls don't have inherent f0 semantics.
        # We'll use the mean of controls as a rough "activation level" proxy for f0.
        pseudo_f0 = controls.mean(dim=-1, keepdim=True)  # (batch, seq_len, 1)
        pseudo_f0 = 220.0 + 440.0 * torch.sigmoid(pseudo_f0)  # Map to ~220-660 Hz range
        
        amplitudes = remove_above_nyquist(amplitudes, pseudo_f0, self.sampling_rate_buf)
        amplitudes /= amplitudes.sum(-1, keepdim=True)  # Normalize
        amplitudes *= total_amp  # Apply total amplitude
        
        # Upsample to audio rate
        amplitudes_up = upsample(amplitudes, self.block_size)  # (batch, seq_len * block_size, n_harmonic)
        pseudo_f0_up = upsample(pseudo_f0, self.block_size)  # (batch, seq_len * block_size, 1)
        
        # Harmonic synthesis
        harmonic = harmonic_synth(pseudo_f0_up, amplitudes_up, self.sampling_rate_buf)
        
        # Noise projection
        param_noise = scale_function(self.proj_matrices[1](hidden) - 5)  # (batch, seq_len, n_bands)
        impulse = amp_to_impulse_response(param_noise, self.block_size)
        
        # Generate noise and convolve
        noise = torch.rand(
            impulse.shape[0], impulse.shape[1], self.block_size,
        ).to(impulse) * 2 - 1
        noise = fft_convolve(noise, impulse).contiguous()
        noise = noise.reshape(noise.shape[0], -1, 1)
        
        # Combine and apply reverb
        signal = harmonic + noise
        signal = self.reverb(signal)
        
        return signal
    
    def realtime_forward(
        self,
        controls: torch.Tensor,    # (batch, 1, n_controls) - single frame
        sound_id: torch.Tensor,    # (batch,) long tensor
    ) -> torch.Tensor:             # (batch, block_size, 1) audio
        """
        Streaming forward pass for real-time use.
        Maintains internal GRU cache and phase state.
        
        Args:
            controls: Single frame controls (batch, 1, n_controls)
            sound_id: Sound indices (batch,)
        
        Returns:
            Audio block (batch, block_size, 1)
        """
        batch = controls.shape[0]
        
        # Per-channel encoding
        encoded_controls = []
        for i in range(self.n_controls):
            ch_input = controls[..., i:i+1]  # (batch, 1, 1)
            encoded = self.in_mlps[i](ch_input)  # (batch, 1, hidden_size)
            encoded_controls.append(encoded)
        
        # Concatenate encoded controls
        encoded = torch.cat(encoded_controls, dim=-1)  # (batch, 1, n_controls * hidden_size)
        
        # Add sound embedding
        sound_emb = self.sound_emb(sound_id)  # (batch, sound_emb_dim)
        sound_emb_expanded = sound_emb.unsqueeze(1)  # (batch, 1, sound_emb_dim)
        
        # Concatenate for GRU input
        gru_input = torch.cat([encoded, sound_emb_expanded], dim=-1)
        
        # GRU with cache
        gru_out, cache = self.gru(gru_input, self.cache_gru)
        self.cache_gru.copy_(cache)
        
        # Concatenate for output MLP
        out_input = torch.cat([gru_out, controls, sound_emb_expanded], dim=-1)
        hidden = self.out_mlp(out_input)
        
        # Harmonic projection
        param = scale_function(self.proj_matrices[0](hidden))
        total_amp = param[..., :1]
        amplitudes = param[..., 1:]
        
        # Pseudo-f0 from controls
        pseudo_f0 = controls.mean(dim=-1, keepdim=True)
        pseudo_f0 = 220.0 + 440.0 * torch.sigmoid(pseudo_f0)
        
        amplitudes = remove_above_nyquist(amplitudes, pseudo_f0, self.sampling_rate_buf)
        amplitudes /= amplitudes.sum(-1, keepdim=True)
        amplitudes *= total_amp
        
        # Upsample
        amplitudes_up = upsample(amplitudes, self.block_size)
        pseudo_f0_up = upsample(pseudo_f0, self.block_size)
        
        # Harmonic synthesis with phase accumulation
        n_harmonic = amplitudes_up.shape[-1]
        omega = torch.cumsum(2 * math.pi * pseudo_f0_up / self.sampling_rate_buf, 1)
        omega = omega + self.phase
        self.phase.copy_(omega[0, -1, 0] % (2 * math.pi))
        
        omegas = omega * torch.arange(1, n_harmonic + 1).to(omega)
        harmonic = (torch.sin(omegas) * amplitudes_up).sum(-1, keepdim=True)
        
        # Noise projection
        param_noise = scale_function(self.proj_matrices[1](hidden) - 5)
        impulse = amp_to_impulse_response(param_noise, self.block_size)
        
        noise = torch.rand(
            impulse.shape[0], impulse.shape[1], self.block_size,
        ).to(impulse) * 2 - 1
        noise = fft_convolve(noise, impulse).contiguous()
        noise = noise.reshape(noise.shape[0], -1, 1)
        
        return harmonic + noise
    
    def reset_realtime_state(self):
        """Reset realtime caching state (GRU cache and phase)."""
        self.cache_gru.zero_()
        self.phase.zero_()
