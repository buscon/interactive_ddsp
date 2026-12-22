# Contact D participant voices: interface contract

Extends `INTERFACE.md`. Everything there (splits, sealed takes, `safe_read`, frame grid,
evaluation noise, test conventions) applies unless this file says otherwise.

## 1. Scope

- One model per participant voice: `voice` 0 (tag slot 0) and 1 (tag slot 1).
- Stereo output, because the synth pans and reverberates each voice.
- Not covered: `/uwb/strike` bell and gong (not recorded in these takes), and the mixer.

## 2. Target audio

- `raw/<take>/stems.wav`: 48 kHz, 6-channel PCM24. Voice `v` is channels `2v, 2v+1`.
- Target = samples `[960, 960 + 960000)`, float32 = int24 / 2^23. No limiter shift: the
  voices do not pass through the limiter (the shared sound does, hence its 1440).
- The first marker in `stems.wav.sync.csv` must be 960, otherwise abort.
- `stems.wav`, `stems.wav.sync.csv` and `ticks.jsonl` must match `SHA256SUMS`.

## 3. Controls (`float32`, `[2000, 8]`)

From `raw/<take>/ticks.jsonl`, `tick["voices"][v]`; 400 ticks with `sequence` 0..399.
Tick `i` fills frames `5i .. 5i+4`.

| col | name | definition |
|---|---|---|
| 0-3 | `reed pad pulse glass` | zone weights as recorded |
| 4 | `active` | 0 or 1 |
| 5-6 | `x y` | room position, 0..1 |
| 7 | `speed` | speed / 2.5 |

An entry may have only the first five values (no `/uwb/motion` yet): `x y speed` are then 0.
Non-finite or out-of-range values abort. No other tick field is a model input.

## 4. `voice_data.py`

```python
CONTROL_NAMES = ("reed","pad","pulse","glass","active","x","y","speed")
@dataclass(frozen=True)
class VoiceTake:
    take_id: str; package: str; family: str; split: str; voice: int
    controls: np.ndarray   # float32 [2000, 8]
    audio: np.ndarray      # float32 [2, 960000]
def load_voice(d1_root, d2_root, voice: int, split: str) -> list[VoiceTake]  # sorted by take_id
def alignment_report(takes_with_raw) -> per take: first audible sample vs 2400*first active tick
```

The alignment report must show, on all 48 dev takes and both voices, that the first
non-zero target sample is within [0, 16] samples of `2400 * first_active_tick`.

## 5. `voice_model.py`

```python
class VoiceModel(torch.nn.Module):
    def __init__(self, voice: int, **config)
    config: dict   # VoiceModel(**config) rebuilds it; includes voice
    def forward(self, controls, noise, state=None) -> tuple[Tensor, dict]
```

- `controls [B,T,8]`, `noise [B,T*480]` in [-1,1], output `[B,2,T*480]`.
- Causal; `state` is `None` (take start) or a flat `dict[str,Tensor]`, never mutated.
- Streaming in any whole-frame chunking equals offline, max abs difference <= 1e-5 on CPU
  and CUDA, also for perturbed (non-initial) weights. The trained shared model failed this
  because a GRU amplified float32 rounding; the design must avoid that by construction.
- Fixed priors from `dance_voices.scd` (uwb commit 811bca4) are allowed: root per voice
  (130.81 / 261.63 Hz), the 8 scale degrees selected by `x`, partial ratios of the four
  instruments, LFO rates. They go in `config` and are disclosed as a grey box. Levels,
  envelopes, filtering, stereo image and reverb are learned.

## 6. Checkpoint

As `INTERFACE.md` section 6 with `schema="contact_d_voice_ckpt_v1"` and `voice` (int)
in place of `variant`.

## 7. Evaluation (fixed before training in `preregistration_voices.md`)

- Per take score: mean over the two channels of `evaluate.take_score`.
- Gates, per voice, thresholds as in `evaluate.THRESHOLDS`: finite and non-silent; pause
  (if validation targets have no paused frame the gate is reported as not testable, and
  counts as not passed); control responsiveness (time_shifted, fixed = train mean with
  majority `active`, donor); streaming equals offline; beats train-only mean-spectrum.
- Reported, not gated: score per dominant zone.
- Validation takes select the checkpoint, so results are not held-out evidence.

## 8. Listening layout (user rule)

One set, fixed pattern, same windows for every stream:

`<out>/<NN_scenario>_take<ID>/{voice0,voice1,shared,all}_{original,model}.wav`

- Scenarios, chosen from controls only: `01_gong`, `02_dropout`, `03_movement`,
  `04_sustained` (the four windows of `evaluate.excerpts`), `05_zone_change` (most changes
  of dominant zone, either voice), 5 s each, plus `full/take<ID>/` 20 s for all 12 val takes.
- `shared_model` is the 3-channel shared model after the streaming fix. All files are
  48 kHz stereo FLOAT; `shared` is duplicated on both channels.
- `all = 0.4875 * (0.67 * 0.72 * (voice0 + voice1) + 0.55 * shared)`, the `danceMixer`
  default gains, without its limiter (disclosed). Solo files are unscaled stems.
- No normalization. `README.txt` states gates passed/failed per stream.
