---
name: experiment-report
description: Use when writing up or summarising a training run, ablation or listening test in interactive_ddsp.
---

# Experiment report

Separate **verified**, **unverified** and **blocked**.

## Structure
1. Question and decision (what the listener accepted, quoted verbatim).
2. Chronology: data, checkpoint (step, validation loss, SHA-256), diagnostics,
   changes, renders.
3. Evidence: metrics recalculated independently from raw artifacts
   (`train_log.csv`, `metrics.json`, checksums), not from a subagent summary.
4. Provenance: commits, seeds, device, file hashes, local paths marked as
   not publicly available.
5. Limits: single example, zero-shot, exploratory parameters, held-out takes
   unopened, no physical-controller or live/`nn.ar` validation, no claim that
   a cause or remedy transfers to another model.
6. Open items.

## Rules
- "Training completed" requires a checkpoint and a clean log.
- Have an independent high-level model verify result claims against raw
  artifacts before acting on them. Claude models require explicit user approval.
- Descriptive diagnostics are not causal claims.
- Do not include private patch source, audio, or checkpoints.
