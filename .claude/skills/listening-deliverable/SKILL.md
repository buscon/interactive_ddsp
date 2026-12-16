---
name: listening-deliverable
description: Use when rendering audio examples or original/model comparisons for listening in interactive_ddsp (forestPad, mossAndMist, harmonicSwarm).
---

# Listening deliverable

## Default set
Three files of about 20 s, each with a control plot of the same basename.
Each file contains all three phases:
1. three touches in 0–5 s
2. proximity sweep 0→1 in 5–10 s
3. sustained touch in 10–20 s

## Matched original/model comparison
- At least 20 s of sustained touch; identical controls and shared gain.
- One factor changed per file, plus the combination.
- Record seed, device (CPU/GPU), gain, hold length and file durations. Say
  whether baselines are sample-identical.
- Mono listening files only; never play raw multichannel captures.

## Before presenting
- Re-measure durations and the touch window from the rendered files, not from
  the script's intent.
- Write a manifest with SHA-256 checksums beside the files.
- Present the files in chat with their absolute paths.
- Keep audio and plots out of Git.

## Controls
For forestPad, touch implies proximity 1 throughout the touch; proximity
without touch is valid. Verify the coupling in recorded controls. Preserve
historical controls as recorded without judgment. If a requested trajectory
conflicts with the rule, stop and report; do not change it silently.
