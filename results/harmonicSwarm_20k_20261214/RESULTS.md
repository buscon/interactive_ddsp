# harmonicSwarm multivoice training results

- Source: polyddsp-fork-wt-sounds commit 6c77280372283eeec7c68f86f00019fc74ce5920; derived config /home/marcello/Documents/polyddsp-runs/harmonicswarm_trainval_20261214.yaml.
- 14 train and 3 validation takes passed CPU validation; excluded test takes were not opened. Validator on local integration branch orch/harmonicswarm-val-exec merge 8fe923b79b84a12b951d8df8d89d3320fc2ede79; Hydrogen t12 implementation, GPT-6.1 Terra coordination, Neon t15 independent reviews. Original validator had test-ID exclusion flaw, corrected before use and independently verified.
- 100-step GPU smoke passed. Full run seed 0, batch 4, planned 20000; exited 0 at step 11000 after three consecutive validation-loss increases. Best validation step 6000, loss 4.669952; oracle baseline 6.0352. best.pt SHA256 89efe508306df61cb221d89cd0d692a75f4b84b2424b4d2e7ca06386b0852645.
- Offline model, RMS-matched and recorded validation examples plus checksums: /home/marcello/Documents/polyddsp-runs/harmonicSwarm_examples_20261214/. All nine were independently checked; begin playback at low volume.
- Validation metrics do not establish perceptual quality, sustained-touch modulation fidelity, held-out generalization, or live/export stability. No shared JACK manipulation, held-out content access, or control-relationship tests.

## Listening feedback and control plots
- Marcello's listening feedback: "the sound is excellent and even the modulation of the staying in touch is clearly and nicely there." This is his subjective assessment of the examples, not a held-out or live validation.
- Control plots for curves 004, 011 and 017, with provenance and checksums: `/home/marcello/Documents/polyddsp-runs/harmonicSwarm_examples_controls_20261214/`. The plots show root frequency, raw sensor and touch gate, plus the recorded Sentire timer, which is not a separate model input. They note the nominal 40 ms target delay compensation and 0.5 s evaluation preroll.
- Plotting script preserved as `plot_swarm_val_controls.py` in this directory; SHA-256 `05a6614f1cd26cd6b079308d6daa3eb06a80ad35fae782e4c46eaa76ecf1552d`.
- The 17-take validation report: `/home/marcello/Documents/polyddsp-runs/harmonicswarm-data-validation-20261214/`; verified regular-copy train/validation view: `/home/marcello/Documents/polyddsp-runs/harmonicswarm-trainval-view-20261214/`. Smoke test: `/tmp/opencode/harmonicswarm-smoke-20261214/` (temporary).
- Planning, implementation and validator history are on local branches `orch/multivoice-train-plan` and `orch/harmonicswarm-val-exec`; the protected starting branch was not merged. The separate source checkout was `polyddsp-fork-wt-sounds` at the commit above.

## Marcello's standing format for future results
- Provide three approximately 20-second sound files and three corresponding control plots with the same basenames: 0–5 s, three individual touches; 5–10 s, proximity sweep from 0 to 1; 10–20 s, touch begins and remains active for ten seconds.
- Exact individual touch timings and durations, pitch choices, bit depth, and offline versus live rendering are not specified. Set those in a separately reviewed future rendering plan; do not alter historical controls or introduce control-relationship checks.
- These existing approximately 66-second validation examples are not the newly requested 20-second protocol.
