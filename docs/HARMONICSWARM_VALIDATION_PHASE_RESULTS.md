# harmonicSwarm validation planning: phase results

## Status

Planning and read-only source, manifest and non-test sidecar inspection only.
No AIFF audio, test sidecar or held-out content was opened. No project code,
tests, dataset validation, recording, playback or GPU training was run.

The approved execution design is
`docs/HARMONICSWARM_VALIDATION_EXECUTION_PLAN.md`, locally merged at
`271f11f0dfd653dc71b9163c4893e04170b4f1ff`. It supersedes the older proposed
uniform 0.5-second residual window: the current trainer uses 0.5 seconds for
train and 0 seconds for validation. These are source facts, not measured audio
results.

## Findings and limitations

- The manifest identifies 14 train, three validation and three test takes.
  The 17 selected non-test sidecars match manifest identity/split and report
  48 kHz, 13 channels and `03_harmonicSwarm`. These observations do not
  establish audio integrity, format, stem residuals or training readiness.
- The existing loader reads per-take JSON before filtering by split; it
  therefore presents a future training-policy decision, although planning
  and the proposed validator need not open test sidecars. Do not assume a
  symlinked AIFF view works: the loader rejects symlinked AIFF files.
- The source loader uses float32 full-file reads. The proposed standalone
  bounded-memory validator uses float64 accumulation; it must not claim
  bitwise equivalence, and near-threshold values need a separately reviewed
  faithful recheck. No suitable standalone validator was identified in the
  inspected locations, not proof of global absence.
- A previously proposed uniform skip could miss a validation-take failure in
  the initial 0.5 seconds. The corrected per-split windows and diagnostic
  windows are specified in the execution design; no data failure was found.

## Delegation

| Task | Agent / model | Outcome |
|---|---|---|
| Phase plan | Project leader / `openai/gpt-6.1-terra` | Reviewed and user-approved; locally merged at `84050769f8933eef9dec50757b80f63d6e6e11fc`. |
| Source/schema inspection | OpenAI investigator / `openai/gpt-6.1-terra` | Read-only, stopped on apparent issues and resumed after user direction. |
| Independent source and plan review | Neon / Herdr `t15` | Checked sidecar policy, actual loader windows, selected metadata and execution design; provider/model ID not exposed by `hc`. |
| Execution design | Project leader / `openai/gpt-6.1-terra` | Neon reviewed; user approved local integration. |
| Phase results | Project leader / `openai/gpt-6.1-terra` | This record; independent review and user proof approval pending. |

Hydrogen / Herdr `t12` has not been dispatched. Potential implementation and
synthetic testing require a separate reviewed plan and explicit authorization;
real train/validation audio access and GPU training each require separate
review and authorization. No SAIA or local GPU inference; Claude only with
explicit approval.

## Next steps and safeguards

Prepare a separately reviewed implementation plan for a CPU streaming
validator if needed. Protect test and `830737` content, preserve source data
and controls, and do not add touch/proximity relationship checks. Stop and ask
Marcello before assuming or investigating any new apparent contradiction.
Keep shared JACK untouched; never play raw multichannel controls. Keep work on
local branches only and preserve the protected starting checkout.
