# forestPad checkpoint-load sandbox: prerequisites (plan only)

2026-12-16. **Documentation only.** Nothing here was provisioned, run
privileged, or tested by the author. No checkpoint was loaded and no
audio, JACK or held-out data was used. The sandbox gate stays **closed**
until every item below is provisioned by the user and independently
verified.

Sources: `docs/forestpad-investigation/04-sandbox.md` and
`06-synthetic-sandbox.md` on branch `orch/forestpad-runtime-synthetic`
(read via `git show`; neither file exists on this branch). Two facts below
come from outside those files and are labelled as such: the `setgroups`
EPERM result and userns rule (section 1) and the GPU smoke test (section 2).

## 1. Current state (why the gate is closed)

| Area | Observed | Consequence |
|---|---|---|
| Identity | UID 1000 with **13 supplementary groups** (incl. `sudo`, `docker`, `audio`); `setgroups` EPERM (`setpriv --clear-groups` exit 127): **reported (not reproduced here)**; 06 says it came from a supplied host investigation and was not repeated. 06 itself saw the outer process with `setgroups allow`, `gid_map` `0 0 4294967295`, `CapEff` zero | Groups cannot be dropped by the job itself |
| User namespace | 06 records only that GID translation masks retained groups without clearing the list. "Works only with `setgroups deny`" is the kernel rule for unprivileged `gid_map` writes, observed in a separate host investigation reported to the session, **not in 04/06** | Not evidence of group removal |
| cgroup v2 | Job would share a service with 100+ processes; no `cpu.max`; no exclusive delegated subtree | No aggregate CPU/memory/PID/swap bound or whole-job kill |
| Dependencies | No authenticated CPU-only torch closure; local torch builds are CUDA (`2.14.0+cu130`, `2.15.0+cu132`); `requirements.txt` unpinned, no hashes | Runtime provenance unestablished |
| Synthetic bwrap run | Rlimits, tmpfs, seccomp socket denial behaved, but only per-process limits; teardown not independently censused. Two blocking observations from 06: **13 supplementary groups still present inside bwrap**, and **three IPv6 loopback route rows** | Informative only; not approval |

## 2. Separate result: GPU smoke test (not a sandbox)

A separate, bounded GPU smoke test already passed **under the existing
user**: 86 tensors bitwise equal, 128 ms, synthetic data. These figures
are **not in 04 or 06**. They were reported by the orchestrating session
from a separate run (logs under `/tmp/opencode/forest-headers.*/`,
`evidence-cuda.log`; independently rerun by a second reviewer) and were
**not re-verified for this document**. It is **not a
security sandbox** and says nothing about **quality or stability**. It
must not be cited as evidence for any item below.

## 3. Prerequisites the user must provision

No privileged change is made by the author. Each item needs host-operator
action.

### 3.1 Dedicated group-free execution identity
- A non-root account (or equivalent systemd `DynamicUser`) with **zero
  supplementary groups**: not `sudo`, `docker`, `audio`, or any shared group.
- No capabilities, `NoNewPrivs=1`, no sudo/setuid reachability, no access to
  the docker socket, home directory, secrets, or agent sockets.
- Verified from the host side against the live job (not only inside a
  namespace): `/proc/<pid>/status` `Groups:` empty, `CapEff/CapBnd` zero.

### 3.2 Delegated cgroup v2 subtree
- A disposable subtree **exclusively delegated** to this job, with
  `cpu`, `memory`, `pids` enabled through every ancestor
  (`cgroup.subtree_control`). Never reuse the shared service or user-manager tree.
- Supervisor stays **outside** the subtree; the workload cannot migrate or
  write control files.
- Placement happens **before** payload execution. Reviewed numeric budgets,
  verified as effective values:
  - `memory.max` and **`memory.swap.max`** (set to 0 unless swap is justified)
  - `pids.max`
  - `cpu.max` (bandwidth per period only, not lifetime CPU)
- Lifetime CPU: external watchdog tracks `cpu.stat` `usage_usec` delta from
  a pre-launch baseline, plus a monotonic wall deadline.
- Teardown via **`cgroup.kill`** on the whole subtree, tested beforehand.

### 3.3 Network and syscall policy
- Private user/mount/PID/IPC/network/UTS namespaces; no interfaces up and
  no routes (including IPv6 loopback routes); no host devices, sockets or
  inherited descriptors; cleared environment.
- Seccomp **allowlist** (not only a socket denylist) reviewed against the
  loader's actual syscall needs; `no_new_privs` set.
- Review procfs exposure and whether scratch may be executable (noexec).
- Bounded output pipes (capped bytes); size-limited private tmpfs scratch.

### 3.4 Read-only inputs
- Read-only root filesystem from an immutable image.
- Only the exact reviewed inputs, as immutable regular-file snapshots,
  each mounted individually read-only. Reject symlinks and path substitution.
  No host directory binds. Hash inputs before launch and recheck after.

### 3.5 Dependency provenance
- Offline, immutable rootless image with a signed digest checked against an
  independently trusted key; recorded build recipe and architecture.
- Locked transitive dependencies with hashes: Python, **CPU-only patched
  torch**, PyYAML and all native libraries. No host Python, user site,
  package cache, or fallback network pulls.
- Patch status checked separately against security advisories; signatures
  and hashes alone do not show a build is patched.
- Preflight and source bytes reviewed separately against trusted references.
- Launcher, compiler and libc provenance authenticated (not yet).

### 3.6 Teardown verification
- After exit or kill: `cgroup.events` shows `populated 0`; independent
  process census shows no survivors; mounts, tmpfs and temp dirs removed;
  pipes at EOF; cgroup subtree removed or reset.
- Retain raw evidence (launch spec, effective cgroup values, censuses)
  tied to the image digest.

## 4. Abort conditions (any one blocks or stops the job)

- Any supplementary group, capability, or `NoNewPrivs=0` observed on the job.
- Any required cgroup controller missing, limit unset or different from
  the reviewed budget, or workload outside the delegated subtree.
- Memory, swap, PID, wall-time or `usage_usec` budget breached.
- Any network interface up, route present, or socket creation succeeding.
- Input hash mismatch, symlink or non-regular file, unexpected mount.
- Unexpected syscall denial pattern, descriptor leak, or output cap hit.
- `cgroup.kill` fails or `populated` does not reach 0.
- Unsigned or unmatched image, unpinned or CUDA-built dependency, unreviewed patch.
- Missing, ambiguous or non-independent evidence at any step.

## 5. Order of work after provisioning

1. Operator provisions 3.1–3.5 and hands over verification commands.
2. Independent observer inspects identity, cgroup, namespaces and
   network denial with **inert synthetic fixtures only**, in the exact image.
3. Verify CPU build metadata and restricted loader APIs under isolated Python.
4. Teardown test (timeout, descendants, kill) with a census (3.6).
5. Separate independent review and an explicit decision before any real
   checkpoint is loaded. This document does not authorize that.
