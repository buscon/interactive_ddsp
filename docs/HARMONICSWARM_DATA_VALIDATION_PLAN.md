# harmonicSwarm: proposed offline data validation

**Status:** proposal only. This document does not authorize implementation,
dataset processing, audio playback, GPU training, evaluation or live audio.
Obtain independent review and explicit session authorization before executing
any validation. Record actual outcomes and issues after execution.

## Goal and ownership

Assess whether the available harmonicSwarm **training and validation**
recordings are suitable for the specified v7 loader; do not conclude that a
training run is ready solely from passing these checks. Inputs are
`/home/marcello/sentire/Recordings/Dataset_v7_13ch_harmonicSwarm` and the
read-only code/config worktree
`/home/marcello/Documents/polyddsp-fork-wt-sounds` at
`6c77280372283eeec7c68f86f00019fc74ce5920`. Recheck code, configuration,
dirty state and split provenance before authorizing execution.

| Task | Agent/model | Ownership and gate |
|---|---|---|
| Validation plan and coordination | Project leader / `openai/gpt-6.1-terra` | This document on isolated branch; Neon review and user proof before merge. |
| Implementation, if necessary | Hydrogen / Herdr `t12` | Exact repository, branch and files to be specified in a separately reviewed plan and explicitly authorized. |
| Future validation execution | OpenAI-assigned operator | Fresh output archive only, after independently reviewed execution plan and explicit authorization. |
| Independent verification | Neon / Herdr `t15` | Read-only check of raw outputs, calculation and source preservation. |

No SAIA or local GPU inference; no Claude without explicit approval. Do not
assume an old validator script runs on this branch. Before any new script or
project-code execution, review actual implementation, dependencies, commands,
resource limits and potential side effects. If no suitable validator exists,
separately plan and authorize its implementation and tests.

## Selection: fail closed before audio access

1. Inspect split manifest and sidecar labels to build an explicit immutable
   train/validation allowlist. The inventory reports 14 train, three
   validation and three test entries; confirm actual file names and labels
   without opening test audio. The listed validation IDs are 004, 011, 017;
   the listed test IDs are 007, 014, 020. Any ambiguity, duplicate, missing
   pair, invalid metadata or split disagreement stops the session.
2. Cross-check `splits.json` against each selected take's sidecar `split`.
   Exclude all test-labelled takes and any path containing held-out identifier
   `830737` or a path component `test` (case-insensitive). Do this **before**
   opening AIFF content. Do not read test-take or 830737 content, including
   hashes of their audio. Split labels and counts alone may be inspected.
3. Reject symlinks for selected files and paths escaping the dataset root;
   use a regular-file allowlist. Preserve source files, other datasets and
   partial files. No touch/proximity relationship checks or changes.

The loader's own guards are in `polyddsp/data_v7.py:36,55-82,105-113`.
Cross-checking the manifest, excluding symlinked sidecars and containment are
additional proposed safeguards, not claims about existing loader behavior.

## Proposed train/validation checks

For each selected pair, record provenance and check actual AIFF header and
sidecar metadata: 48,000 Hz, 13 channels, float subtype, expected sound,
regular file, and sufficient frames after the 0.5 s skip and configured
continuous/touch delays. Stream the selected audio to check all samples are
finite. Do not silently substitute defaults for missing metadata; report
failures and stop. The loader checks sample rate, channel count and selected
metadata but does **not** establish all of these additional checks.

The loader defines `SKIP_S=0.5` and a maximum stem residual of `-60 dB`
(`data_v7.py:37-40,120-132`). After skipping 24,000 frames, using zero-based
stereo channels, reproduce independently:

```
residual = ch[2,3] - ch[4,5] - ch[6,7]
power = mean(ch[2,3] ** 2) + 1e-20
residual_db = 10 * log10(mean(residual ** 2) / power + 1e-20)
```

The loader rejects residuals greater than `-60 dB`; retain per-take measured
values and independently recalculate them. Check the actual configuration for
the reported 1,920-sample delays, and ensure the post-skip segment exceeds the
largest delay. This is a length check, not proof that delay alignment is
correct. Any silence floor, alignment test, coverage criterion or additional
numerical threshold is a **candidate requiring calibration and independent
review**, not a pre-established pass criterion.

## Outputs, stop conditions and decision

After authorization, use a fresh, session-specific durable directory outside
the dataset, for example
`/home/marcello/Documents/polyddsp-runs/harmonicswarm-data-validation-<date>/`.
The execution plan must define non-overwrite creation, process ownership,
bounded CPU/memory/disk usage and cleanup of session-owned temporary files
only. Write a manifest with code/config/split provenance, selected IDs, checks,
measurements, failures, timestamps and limitations, plus `SHA256SUMS` for
output artifacts and selected inputs if explicitly authorized. Never hash
held-out audio. Keep inputs strictly read-only; verify preservation.

Stop on an excluded or ambiguous take, missing/corrupt input, failed check,
unexpected writes, resource exhaustion or new apparent contradiction; ask
Marcello before investigating the contradiction. A failure is not permission
to repair, overwrite or rerecord anything. Neon must independently verify raw
outputs and recalculate results. Report each check as pass, fail or unknown;
do not infer readiness from missing evidence.

Passing this validation is only one prerequisite. A separate reviewed,
explicitly authorized GPU training plan must address code/export compatibility,
provenance, resources, monitoring, checkpoints and validation-based selection.
Never start, stop or reconfigure shared JACK; never play raw multichannel
control captures. No push, PR or protected-branch merge is authorized.
