# PolyDDSP provenance

This copy originates from the `multivoice-sounds` fork at commit
`6c77280372283eeec7c68f86f00019fc74ce5920`, derived from
https://github.com/TeeJayBaker/PolyDDSP.git (upstream base `c68f0e8`).
The moss modulation ablation changes and their test were copied from fork
commit `1859d93`. PolyDDSP is MIT-licensed; see `LICENSE` for the copyright
notice and license terms.

The vendored `tests/test_moss_ablation.py` baseline test runs
`git archive 6c772803` and therefore requires that source commit to be
available in the Git repository in which the test runs. The commit is not
present in the outer repository; run that test in a suitable source checkout
or provide the source Git history. The test is otherwise unmodified.

See `VENDORED_SOURCE.md` for the snapshot's excluded files and associated
limitations.
