# Sealed-data incidents (D1 takes 025-030)

## 2026-12-22, T4 model writer (claude-agent/opus)

A recursive `grep` over `*.scd` under `~/Documents`, run while looking for the synth
source, entered D1 `raw/`. It listed and text-searched
`raw/contactD_curve_025/source/dance_contact.scd` and possibly the same file in 026-030.

- Scope as reported by the writer: `.scd` files only; only file names were printed.
  No audio, controls, events or manifests of 025-030 were read.
- The synth source used for the model came from uwb git history (commit `811bca4`).
- Not independently verified beyond the writer's report.
- Later agents: restrict searches to explicit paths, never recurse over the dataset trees.
