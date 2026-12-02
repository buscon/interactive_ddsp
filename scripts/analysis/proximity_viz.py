#!/usr/bin/env python3
"""
Proximity/touch visualization synced with audio playback.

Usage: python3 proximity_viz.py <audio.wav> [--sensor <sensor.npz>] [--sr <sr>]

Plays audio while displaying synchronized plot of:
- Audio waveform (top)
- Proximity signal (bottom, if available) or computed envelope
- Touch threshold line (0.98)
"""
import argparse
import numpy as np
import soundfile as sf
import matplotlib.pyplot as plt

try:
    import sounddevice as sd
    HAS_SD = True
except ImportError:
    HAS_SD = False
    print("Warning: sounddevice not installed. Plot only, no playback.")


def compute_envelope(audio, hop=480):
    """Compute RMS envelope as proxy for proximity signal."""
    n_frames = (len(audio) - hop) // hop + 1
    envelope = np.zeros(n_frames)
    for i in range(n_frames):
        frame = audio[i*hop:(i+1)*hop]
        envelope[i] = np.sqrt(np.mean(frame**2))
    # Normalize to 0-1
    if envelope.max() > 0:
        envelope = envelope / envelope.max()
    return envelope


def load_sensor(sensor_path):
    """Load sensor data from .npz file."""
    with np.load(sensor_path) as data:
        # Try common keys
        for key in ['sensor', 'proximity', 'touch', 'data']:
            if key in data:
                sensor = data[key]
                # Flatten 2D arrays
                if sensor.ndim > 1:
                    sensor = sensor.flatten()
                return sensor
        # Return first array found, flattened if 2D
        for val in data.values():
            if hasattr(val, 'ndim') and val.ndim > 0:
                if val.ndim > 1:
                    val = val.flatten()
                return val
        return list(data.values())[0]


def main():
    p = argparse.ArgumentParser(description='Proximity visualization with audio sync')
    p.add_argument('audio', help='Audio file (.wav)')
    p.add_argument('--sensor', help='Sensor data (.npz)')
    p.add_argument('--sr', type=int, default=None, help='Sample rate override')
    p.add_argument('--no-play', action='store_true', help='Skip playback, plot only')
    args = p.parse_args()
    
    # Load audio
    print(f"Loading {args.audio}...")
    audio, sr = sf.read(args.audio)
    if args.sr:
        sr = args.sr
    
    # Downmix stereo to mono
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    
    print(f"  {len(audio)/sr:.2f}s @ {sr}Hz, {audio.dtype}")
    
    # Load or compute sensor/proximity
    if args.sensor:
        print(f"Loading sensor from {args.sensor}...")
        sensor = load_sensor(args.sensor)
        # Resample to audio length if needed
        if len(sensor) != len(audio):
            sensor = np.interp(np.linspace(0, 1, len(audio)), 
                              np.linspace(0, 1, len(sensor)), sensor)
    else:
        print("Computing envelope as proximity proxy...")
        sensor = compute_envelope(audio)
        # Upsample to audio length
        sensor = np.interp(np.linspace(0, 1, len(audio)), 
                          np.linspace(0, 1, len(sensor)), sensor)
    
    # Downsample for display (prevent matplotlib freeze)
    ds = max(1, len(audio) // 5000)
    
    # Setup plot
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 5), sharex=True)
    
    # Time axis
    t = np.arange(len(audio)) / sr
    
    # Top: audio waveform (downsampled for display)
    ax1.plot(t[::ds], audio[::ds], alpha=0.7, linewidth=0.5, label='Audio')
    ax1.set_ylabel('Amplitude')
    ax1.set_title(f'Proximity Visualization: {args.audio}')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # Bottom: proximity signal (downsampled for display)
    ax2.plot(t[::ds], sensor[::ds], linewidth=1, label='Proximity', color='green')
    ax2.axhline(y=0.98, color='red', linestyle='--', linewidth=2, label='Touch threshold (0.98)')
    ax2.fill_between(t[::ds], sensor[::ds], 0.98, where=(sensor[::ds] >= 0.98), 
                     alpha=0.3, color='green', label='In touch')
    ax2.set_xlabel('Time (s)')
    ax2.set_ylabel('Proximity')
    ax2.set_ylim(-0.1, 1.2)
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    plt.tight_layout()
    
    # Playback with sync
    if HAS_SD and not args.no_play:
        print("\nPlaying audio... Close plot window to stop.")
        
        # Add playhead line
        playhead = ax1.axvline(x=0, color='blue', linestyle='-', linewidth=2, label='Playhead')
        ax1.legend()
        
        def update_playhead(ind):
            playhead.set_xdata([ind / sr, ind / sr])
            fig.canvas.draw_idle()
        
        # Simple playback (blocking)
        sd.play(audio, sr)
        
        # Update playhead during playback (rough sync)
        import time
        start = time.time()
        while sd.get_stream().active:
            elapsed = time.time() - start
            if elapsed < len(audio) / sr:
                update_playhead(int(elapsed * sr))
                plt.pause(0.1)
            else:
                break
        
        sd.wait()
        print("Playback complete.")
    else:
        print("\nPlot only (no playback). Close window to exit.")
    
    plt.show()
    print("Done.")


if __name__ == '__main__':
    main()
