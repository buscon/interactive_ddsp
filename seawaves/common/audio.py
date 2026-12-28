"""Reading recordings and the shared high-pass."""
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt

from seawaves.common.config import SR, load_design

HIGHPASS_ORDER = 4


def load_mono(path, start_s: float = 0.0, dur_s=None) -> np.ndarray:
    """Channel 0 (W of the ambisonic recordings) as 1-D float32 at 48 kHz."""
    with sf.SoundFile(str(path)) as f:
        if f.samplerate != SR:
            raise ValueError(f"{path}: sample rate {f.samplerate}, expected {SR}")
        f.seek(int(round(start_s * SR)))
        n = -1 if dur_s is None else int(round(dur_s * SR))
        return f.read(n, dtype="float32", always_2d=True)[:, 0].copy()


def highpass(x: np.ndarray) -> np.ndarray:
    """Causal Butterworth high-pass at ``design["highpass_hz"]``. Runs in
    float64: in float32 a recursive filter this low is inaccurate."""
    sos = butter(HIGHPASS_ORDER, load_design()["highpass_hz"], "highpass",
                 fs=SR, output="sos")
    return sosfilt(sos, np.asarray(x, dtype=np.float64)).astype(np.float32)
