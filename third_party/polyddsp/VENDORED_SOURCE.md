# PolyDDSP training source snapshot

This is a snapshot of the `multivoice-sounds` fork at commit
`6c77280372283eeec7c68f86f00019fc74ce5920`, derived from
https://github.com/TeeJayBaker/PolyDDSP.git (upstream base `c68f0e8`).
The original MIT license and copyright notice are preserved in `LICENSE`.

The nn.ar export (`polyddsp/export/`, `scripts/export_nnar.py`,
`tests/test_export_nnar.py`, `docs/NNAR_EXPORT.md`) was ported from the fork's
separate export branch at `4d32d91` and changed: the model is built from the
training config, and the checks and SuperCollider files were rewritten. That
branch's real-time SuperCollider scripts (soak tests, a player for the Sentire
system) are not included.

The Basic Pitch model weights `polyddsp/model/weights/bp_pytorch.pth` are
excluded. The four Sentire `.scd` patch fixtures under
`tests/fixtures/sentire_patches/` are excluded at the owner's request.
Tests or features depending on those files cannot run without separately
obtaining them. No model checkpoints, recordings or rendered audio are
included in this snapshot.
