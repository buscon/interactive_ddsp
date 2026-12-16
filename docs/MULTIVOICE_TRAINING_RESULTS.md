# Multivoice training planning: phase results

## Status and scope

Planning and read-only inventory only. No dataset content validation,
recording, model execution, GPU training, evaluation, export, playback or live
controller testing was performed in this phase. A training run requires a
separately reviewed plan and explicit authorization.

The approved phase plan is `docs/MULTIVOICE_TRAINING_PLAN.md`; the approved
design is `docs/MULTIVOICE_TRAINING_DESIGN.md`. The physical-controller
validation planned in forestPad Phase 4 may happen later.

## Findings and remaining work

- harmonicSwarm: 20 v7 AIFF/JSON filename pairs were inventoried under
  `~/sentire/Recordings/Dataset_v7_13ch_harmonicSwarm`. Candidate first for
  training, subject to separately authorized train/validation data checks,
  implementation readiness and a reviewed training plan. Inventory is not
  integrity or readiness validation.
- mossAndMist: four v7 pairs and an incomplete fifth `.aiff.part` were
  inventoried under
  `~/sentire/Recordings/Dataset_v7_13ch_mossAndMist_20261211`. Preserve the
  partial file; establish how to obtain sufficient data separately. Its
  configured data root does not match the inventoried directory.
- whisperingCanopy: 20 older v6 pairs were inventoried; no v7 dataset was
  identified in the locations searched. Verify availability before proposing
  a separately authorized recording. V6 metadata describes seven channels;
  suitability as v7 training input is not established.
- `multivoice-sounds` at `6c77280372283eeec7c68f86f00019fc74ce5920`
  contains sound-specific implementations/configurations. The separate
  `multivoice-export` at `4d32d91352cb2e0fda18e5f591143f39ea3d5907`
  lists only the forestPad configuration. Training/export compatibility is
  unverified. No target-sound trained model was identified in the searched
  runs directory; this is not a global absence claim.
- Each source environment has an internal touch timer, but model behavior
  remains to be evaluated. The cause of forestPad's weak audible sustained
  modulation remains unknown; resolving it is not a prerequisite for this
  planning phase.

## Delegation and review

| Task | Agent / model | Outcome |
|---|---|---|
| Phase plan | Project leader / `openai/gpt-6.1-terra` | Saved and user-approved; locally merged at `85e36d41b911211e888d7d3e31619865f598402a`. |
| Code and worktree inventory | OpenAI investigator / `openai/gpt-6.1-terra` | Read-only report; no model execution. |
| Dataset and Sentire source inventory | OpenAI investigator / `openai/gpt-6.1-terra` | Read-only inventory and source report; no audio content read. |
| Audit independent review | Neon / Herdr `t15` | Verified findings against raw evidence; provider/model ID not exposed by `hc`. |
| Phase design | Project leader / `openai/gpt-6.1-terra` | Neon reviewed; user approved local integration at `1285096d599ed61755fe1d81befa67ab4e1a29ca`. |
| Phase results | Project leader / `openai/gpt-6.1-terra` | This record; independent review and user proof approval pending. |

Hydrogen / Herdr `t12` is reserved for suitable separately reviewed and
authorized programming, but was not dispatched during this phase. No SAIA or
local GPU inference; Claude requires explicit prior approval.

## Limitations and next gates

Protect held-out ID `830737` and test-split content during readiness checks;
split labels and counts alone may be inspected. Preserve existing controls and
partial recordings. Future content-level validation, recording, code changes,
training, evaluation, export and live use each require separately reviewed
plans and explicit user authorization. Keep shared JACK untouched and never
play raw multichannel control captures. Stop and ask Marcello before assuming
or investigating a new apparent contradiction.

Next: independently review this results branch and obtain user proof approval;
then prepare the separately reviewed harmonicSwarm validation plan. Local
branches only: no push, PR or merge into the protected starting checkout.
