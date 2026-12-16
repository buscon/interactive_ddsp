# forestPad baseline provenance — 2026-12-16

**Verified from the log:** `forestPad_20k/val_log.csv` records 20 validations
through step 20,000. The minimum `val_loss` is **4.0250487724939985 at step
14,000** (line 15, `best=1`). This identifies the best logged step.

## Verified historical source

At `polyddsp-fork` revision `ced920c27a216a8ec467f98122bf6563a33102dd`,
the training call passes **root Hz, raw sensor, touch gate** in that order
(zero-based recording channels **10, 8, 9**). The loader also reads channel
11 as mapped proximity. The forward path maps the delayed, frame-averaged
sensor internally; channel 11 is not the second model input.

- `polyddsp/data_v7.py:5–6,43–47,121–125` — mapped proximity, channel assignments and loader fields.
- `polyddsp/train_multivoice.py:43,277,298–316` — input order, periodic
  checkpoints and `best.pt` replacement on a lower validation loss.
- `polyddsp/model/multivoice.py:451–454,517–545` — forward, stream and frontend mapping.

## Reported evidence and limits

The prior conversation supplied these SHA-256 values; this text-only
review did not rehash or deserialize either file.

| File | Reported SHA-256 |
| --- | --- |
| `best.pt` | `dab3f490f90e85e908265f4f2daa7017bb228a635c3feaf04edac433f65bf9d8` |
| `ckpt_014000.pt` | `9167bab2fe93c42787693f9db915a4b8e63b0822945b4162466aa3d12a5b35d6` |

The prior conversation reported a checkpoint load with `weights_only=True`
and 86 equal tensors. The comparison could not be independently verified
from the materials reviewed here.
Different file hashes alone do not establish different weights. A strict
model load remains unverified, and no frozen record links these files to
the exact training runtime and source revision.

The local milestone and handoff document acceptance of the corrected
18.02-second mono recording, including an eight-second sustained touch.
This listening result establishes neither long-term stability nor equivalence
under matched conditions. See `docs/FORESTPAD_MILESTONE_20261214.md:5–11`
and `docs/FORESTPAD_HANDOFF_20261214.md:11–12,86–90` in the local
`interactive_ddsp` checkout.

## Reproduce the text checks locally

```sh
: "${run:?Set run to the forestPad_20k directory}"
: "${src:?Set src to the polyddsp-fork checkout}"
rev=ced920c27a216a8ec467f98122bf6563a33102dd
awk -F, 'NR==2 || (NR>2 && $2<m){m=$2;s=$1;b=$NF} END{print NR-1,s,m,b}' "$run/val_log.csv"
git -C "$src" show "$rev:polyddsp/data_v7.py" | nl -ba | sed -n '5,6p;43,47p;121,125p'
git -C "$src" show "$rev:polyddsp/train_multivoice.py" | nl -ba | sed -n '43p;277p;298,316p'
git -C "$src" show "$rev:polyddsp/model/multivoice.py" | nl -ba | sed -n '451,454p;517,545p'
```
