# Sea waves V2 reference

The initial import preserves the V2 exporter, model, their dependencies and
four V2 test modules byte for byte from `f75eb8a00ef68cdb21b87ed38f0d990441f65537`
on `orch/seawaves-v2`. The source's `seawaves/MIGRATION.md` traces the earlier
PolyDDSP work to `orch/seawaves-ddsp` at `c40d532ef8dcf4d2d91547e6e46053d0e658f345`.
`ATTRIBUTION.md` has since gained one line naming the Wild derivative.
Retain `POLYDDSP_LICENSE.txt` and carry `ATTRIBUTION.md` with derived models
and recordings, documenting further changes.

The external reference is `candidates/v2-20261224/seaWaves_v2.ts` under
`~/data/seawaves_ddsp/`. Its manifest records PyTorch `2.3.1+cpu` and
`phase1_v3` gain `1.7575876641916413` dB. SHA-256 values:

| File | SHA-256 |
|---|---|
| `seaWaves_v2.ts` | `9b036ba60bfe0cf0f6aec9c423769d6e84743fc700a27c48fbced73da0d614fb` |
| `bank.pt` | `e731dcaa50672a61ad874fc81ddc4b3feeb60744cedb5d09ad6c464e78ee4e10` |
| `stats.json` | `229da30e1345ad710038e1398c12a304fdbfb82c7e2b54d280fddc9eed1937f4` |
| `design.json` | `ef966db15d41a88514bf1c670ead24fd8350fcab818965120e9fa99619f2b995` |

Keep the reference read-only. The historical `build_v2.py` checks the
original `models/seaWaves.ts` and predates protection for `~/sentire-seawaves-v2`.
Use a separate exporter and fresh destination for derivatives, protecting
both model locations and all Sentire copies.

`common/scenarios.py` supplies the five original gestures. Some gates vary
independently of proximity. Label such comparisons as counterfactual;
Sentire touch requires mapped processed proximity strictly greater than 0.98.
