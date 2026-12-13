# ForestPad stability-test quarantine report

## Outcome

The two unverified stability tests were moved out of pytest discovery into
`archive/forestpad-unverified/`, retaining their contents and history. This
is a quarantine, **not evidence of successful live nn.ar stability**.
The branch is local and is not merged into the starting branch.

## Evidence and limitations

- The original crash test on `18489ac` timed out during the attempted run.
  The separate revision `fd7675f` reported 155 passing cycles before its
  603.85-second overall timeout at cycle 156. Recorded RMS values were zero,
  and that revision explicitly accepted silence. It did not demonstrate
  audible output or complete 200 cycles.
- The dropout test runs offline TorchScript inference rather than real-time
  SuperCollider nn.ar. Its shorter-than-ten-minute wall-clock execution
  cannot demonstrate ten minutes without real-time dropouts.
- An independent review by Mistral Large 4 accepted the quarantine while
  noting that it removes the only such regression tests from discovery.
  The tests must not be re-enabled as proof without redesign and validation.
- `git diff --check 6eb2de1..HEAD` was clean before this report.
  A system-Python pytest collection on the integration worktree returned
  61 collected tests and 12 collection errors, with no forestPad tests
  collected. The full suite therefore was **not verified**. The errors
  included missing or unresolved Python modules; their causes require
  separate environment investigation.

## Next validation

Design and independently review a real-time nn.ar test with a verified
non-silent control fixture, captured output, finite-sample and meaningful
audibility checks, measured server and audio continuity, and a complete
200-cycle run and ten-minute wall-clock soak. Record the model and environment
identities and define thresholds appropriate to the actual fixture. Establish
why the earlier output was silent before interpreting those results. No such
test or listening render is claimed here.

## Review and delegation log

| Task | Agent | Model | Outcome |
|---|---|---|---|
| Initial quarantine implementation | general subagent | saia/qwen3.5-397b-a17b | Candidate committed; agent later hit request limit |
| High-level quarantine review | Herdr t1d | Mistral Large 4 | PASS for quarantine only; integration branch created outside requested read-only scope |
| Independent git and collection checks | Project leader | GPT-6.1 Terra | Diff clean; pytest collection has 12 errors |
| Candidate audit | Herdr t1c | Terminal label Mistral Medium 3.5; identity unconfirmed | Pending callback at report creation |

The t18 review request was withdrawn when that terminal reported a separate
ongoing assignment. The starting branch and pre-existing dirty files are
protected. No push, merge to the starting branch, capture or training was
performed as part of this remediation.
