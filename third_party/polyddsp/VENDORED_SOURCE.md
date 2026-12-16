# PolyDDSP training source snapshot

This is a snapshot of the `multivoice-sounds` fork at commit
`6c77280372283eeec7c68f86f00019fc74ce5920`, derived from
https://github.com/TeeJayBaker/PolyDDSP.git (upstream base `c68f0e8`).
The original MIT license and copyright notice are preserved in `LICENSE`.
The separate export branch at `4d32d91` is not included.

The Basic Pitch model weights `polyddsp/model/weights/bp_pytorch.pth` are
excluded. The four Sentire `.scd` patch fixtures under
`tests/fixtures/sentire_patches/` are excluded at the owner's request.
Tests or features depending on those files cannot run without separately
obtaining them. No model checkpoints, recordings or rendered audio are
included in this snapshot.
