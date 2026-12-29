# Contact D interface contract (T0)

Binding for T2 (alignment), T3 (data), T4 (model), T5 (evaluate/render), T6 (train).
A change to this file needs a new review.

## 1. Scope and splits

- D1 development takes `contactD_curve_001`-`024`: train 001-018, val 019-024.
- D2 development takes `contactD_curve_031`-`054`: val 033, 034, 037, 038, 053, 054; rest train.
- Totals: 36 train, 12 val. D1 025-030 are sealed: never open, list, glob or hash them.
- Take paths are built from an explicit ID list, never by listing `raw/` or `ddsp/`.
  Splits read from `manifest.json` must equal the table above, otherwise abort.
- Dataset roots come from the CLI (`--d1`, `--d2`). No home paths in source. No writes into datasets.
- `check_study_data.py` and `reproduction/review.py` are never executed.
- Every dataset file is read with `safe_read` from `readiness.py`; NPZ via
  `np.load(io.BytesIO(...), allow_pickle=False)`.

## 2. Time base

- Audio: mono, 48 kHz, PCM16, 960000 samples (`ddsp/<take>/audio.wav`). Float = int16 / 32768.
  No gain, normalization or time shift. The 960 + 480 offset is already applied in this file
  (T2 verifies this against the raw stems before training).
- Frames: 2000 per take at 100 Hz. Frame `k` is audio samples `[480k, 480(k+1))`.
  A control value is the value at the frame start (zero-order hold).

## 3. Control inputs (`float32`, shape `[2000, C]`)

| col | name | definition |
|---|---|---|
| 0 | `proximity` | `1 - distance_m/10` if `valid == 1`, else `0` |
| 1 | `valid` | tracking validity, 0 or 1 |
| 2 | `gong` | 3-channel variant only: 1 on exactly one frame per strike, else 0 |

- `distance_m` and `valid` are columns 0 and 2 of `aligned_controls.npz:controls`
  (order: `distance_m smooth_m valid gate pitch_hz close_hold tension armed gong_decay`).
  Valid frames need `0 <= distance_m <= 10`.
- Columns 0-1 are a 20 Hz hold (five equal frames per observation).
- `valid_mask` is state coverage, not tracking validity and not touch.
  It must be true for `distance_m` and `valid` on all frames.
- Gong: `events.npz:gong_onset` (`uint8`, `[2000]`), from `gong_samples` (relative to
  `audio.wav`) at frame `ceil(sample/480)`. It is an impulse and is never held or repeated.
  Values must be 0 or 1 and every frame index must be in `[0, 2000)`; otherwise abort.
- `gong_decay`, `armed`, `tension`, `close_hold`, `smooth_m`, `gate`, `pitch_hz` are not inputs.
- Variants: `2ch = [proximity, valid]`, `3ch = [proximity, valid, gong]`. Primary: `3ch`.
- Controls are already in [0, 1]; no fitted normalization. Any statistic that is fitted
  (for example the mean-spectrum baseline) uses train takes only.

## 4. `scripts/contact_d/data.py` (T3)

```python
CONTROL_NAMES = {"2ch": ("proximity", "valid"), "3ch": ("proximity", "valid", "gong")}

@dataclass(frozen=True)
class Take:
    take_id: str; package: str; family: str; split: str   # split: "train" | "val"
    controls: np.ndarray   # float32 [2000, C]
    audio: np.ndarray      # float32 [960000]

def load_dev(d1_root, d2_root, variant: str, split: str) -> list[Take]   # sorted by take_id
```

`split` other than `train` or `val` raises. A family present in both splits
(within or across packages) raises.

## 5. `scripts/contact_d/model.py` (T4)

```python
class ContactModel(torch.nn.Module):
    def __init__(self, n_controls: int, **config): ...
    config: dict   # enough to rebuild: ContactModel(**config); includes n_controls
    def forward(self, controls, noise, state=None) -> tuple[Tensor, state]
```

- `controls [B, T, C]`, `noise [B, T*480]` uniform in [-1, 1] supplied by the caller,
  output audio `[B, T*480]`.
- Causal: audio of frame `k` depends only on controls of frames `<= k`.
- Streaming: any chunking in whole frames, passing `state`, equals the offline output
  (max absolute difference <= 1e-5 on CPU and on GPU). `state` carries recurrent state,
  oscillator phase, amplitude ramps and filter tails.
- The model must be able to sustain a gong tail of several seconds after the one-frame impulse.
- Evaluation noise, exactly, one fresh generator per take, then moved to the device:
  `g = torch.Generator().manual_seed(0)`;
  `noise = torch.rand((1, T*480), generator=g, dtype=torch.float32) * 2.0 - 1.0`.
- `state` is `None` or a flat `dict[str, Tensor]`. `forward` never mutates the input state;
  it returns a new dict. The caller may `detach`/`clone` its values freely.

## 6. Checkpoint

`torch.save` of plain types and tensors, loadable with `weights_only=True`:

`schema="contact_d_ckpt_v1"`, `variant`, `control_names` (list), `model_config`,
`state_dict`, `step`, `seed`, `git_commit`, `selection_score`, `training_score` (from
Deviation 2 on),
`train_take_ids`, `val_take_ids`.

## 7. `scripts/contact_d/evaluate.py` and `render.py` (T5)

```python
def selection_score(predictions: np.ndarray, targets: np.ndarray) -> float
# float32 [N, 960000]; lower is better; returns float('inf') if any value is non-finite
```

- `train.py` selects `best.pt` over all 12 val takes by `selection_score` plus the weighted
  note error (preregistration.md, Deviation 2).
- `docs/contact_d/preregistration.md` fixes the score, the success gates, the baselines,
  the control interventions and the listening excerpts before any training.
- The 2ch variant alone is compared with the earlier 2ch pilot. 3ch is reported separately.
- `render.py --checkpoint --d1 --d2 --out` writes matched target and model WAVs
  (mono 48 kHz, `FLOAT` subtype, no normalization), control and envelope plots, and
  `provenance.json`. `--out` must be outside the repository and the dataset roots and
  must not already exist.

## 8. Tests

Synthetic fixtures only. Each module is loaded with
`importlib.util.spec_from_file_location` as in `tests/contact_d/test_readiness.py`;
sibling imports must work both that way and when a script is run directly.
