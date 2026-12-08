# Archive

This directory contains legacy code, configs, data, and documentation from previous iterations of the project.

## Structure

| Directory | Contents |
|-----------|----------|
| `legacy-code/` | Old training scripts, analysis scripts, SuperCollider code from v5-v9 |
| `legacy-configs/` | Configuration files for v6, v8, v9 sensor_ddsp experiments |
| `legacy-data/` | Dataset directories, listening test results, evaluation outputs |
| `old-docs/` | Project timeline, GitHub guides, sensor sonification plan |

## What's Archived

### Legacy Code
- `train.py`, `train_sensor_ddsp.py`, `train_sensor_ddsp_v5.py` — Old training scripts
- `eval_stageB.py`, `eval_stageB_v5.py` — Stage B evaluation scripts
- `scripts/` — Analysis and render scripts from V8/V9 experiments
- `engine_rave/` — RAVE engine experiments
- Legacy `engine_ddsp/` files: `sensor_data.py`, `sensor_ddsp.py`, `model.py`, `data.py`

### Legacy Configs
- `config_sensor_v6*`, `config_sensor_v8*`, `config_sensor_v9*` — Experiment configs

### Legacy Data
- `Dataset_v6_20261122/` — V6 dataset
- `stageB_eval/`, `stageB_v3_eval/` — Stage B evaluation outputs
- `listening_*` — Listening test directories and results
- `v9_*` — V9 experiment outputs and analysis

### Old Documentation
- `PROJECT_TIMELINE.md` — Historical project timeline
- `SENSOR_SONIFICATION_PLAN.md` — Original sensor sonification plan
- `GITHUB_*` — GitHub project management docs

## Active Code

The current active code is in the root directory:
- `train_paired_ddsp.py` — Generic multi-control DDSP training
- `prepare_paired_take.py` — Paired-take data alignment
- `engine_ddsp/` — Core modules (`generic_ddsp.py`, `paired_data.py`, `paired_take.py`, `synth.py`)
- `config_paired_v1.yaml` — Current training configuration

See the main [README](../README.md) for current usage.
