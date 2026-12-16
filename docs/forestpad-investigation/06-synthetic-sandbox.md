# Rootless bubblewrap: synthetic observations, real loading blocked

2026-12-16, `orch/forestpad-runtime-synthetic`. Bubblewrap ran here, but
**13 supplementary groups remained**, IPv6 loopback routes were present,
and aggregate resource control and job teardown are unverified. Keep the
[sandbox gate](04-sandbox.md) closed. These are local observations pending
independent review, not an authenticated runtime or a checkpoint test.

## Reproduce from the worktree root

```sh
/usr/bin/bwrap --version
/usr/bin/python3 -ISB scripts/forestpad_investigation/sandbox/run.py
/usr/bin/python3 -ISB -m unittest discover -s tests/forestpad_investigation -p test_sandbox_synthetic.py
```

Observed exits, respectively: **0** (`bubblewrap 0.9.0`), **2** (deliberate
`BLOCKED: synthetic observations only`), **0** (`Ran 4 tests in 0.217s`,
`OK`). The tests cover status/stream capture, combined output overflow,
timeout after pipe closure and argument rejection. Before implementation,
discovery exited 1 (missing `run.py`). Initial smoke test: `/usr/bin/setpriv
--no-new-privs /usr/bin/bwrap --unshare-all --unshare-user --disable-userns
--cap-drop ALL --new-session --die-with-parent --clearenv --ro-bind
/usr/bin/true /true --ro-bind /lib/x86_64-linux-gnu/libc.so.6
/lib/x86_64-linux-gnu/libc.so.6 --ro-bind /lib64/ld-linux-x86-64.so.2
/lib64/ld-linux-x86-64.so.2 --remount-ro / -- /true` returned 0 with empty
streams under a five-second timeout and empty environment.

[run.py](../../scripts/forestpad_investigation/sandbox/run.py) accepts no
payload arguments. It builds only [probe.c](../../scripts/forestpad_investigation/sandbox/probe.c)
with local `/usr/bin/cc -static -Wall -Wextra -Werror` in unique temporary
storage under `/tmp/opencode`, removed on normal return. Host Python only
supervises. No dependency installation, model source, checkpoint, Torch,
daemon, audio, GPU or held-out data is needed. The executable and literal
`synthetic\n` are copied via `--ro-bind-data`; no host directory binds.
The runner prints the full argv and observations. It never returns approval,
including on absent evidence. A child exit of 0 means the probe completed,
not that the policy passed.

## Final run: selected output

```text
build (0, '', '', 'exit')
inspect 0 exit stderr ''
Uid: 1000 1000 1000 1000
Gid: 1000 1000 1000 1000
Groups: 65534 65534 65534 65534 65534 65534 65534 65534 65534 65534 65534 1000 65534
NoNewPrivs: 1
Seccomp: 2
Seccomp_filters: 1
pid=2 groups=13
PWD=/
env_count=1
/proc/self/fd/0 /dev/null
/proc/self/fd/1 pipe:[257248]
/proc/self/fd/2 pipe:[257249]
inet fd=-1 errno=1
inet6 fd=-1 errno=1
unix fd=-1 errno=1
socketpair errno=1
dev fd=-1 errno=2
run fd=-1 errno=2
input matched
input write fd=-1 errno=30
root create fd=-1 errno=30
reserve 128MiB errno=12
/scratch/0 wrote=65536 errno=0
extra byte errno=27
/scratch/1 wrote=65536 errno=0
/scratch/2 wrote=-1 errno=28
NPROC=0 fork errno=11
end
pipes at EOF within 500ms after wait: True
timeout -9 wall stderr ''
parent
descendant
```

Namespace inode numbers (outer → inspect; ephemeral):

| user | mount | PID | IPC | network | UTS | cgroup |
|---|---|---|---|---|---|---|
|4026531837 → 4026534156|4026531832 → 4026532729|4026531836 → 4026532733|4026531839 → 4026532732|4026531833 → 4026532736|4026531838 → 4026532731|4026531835 → 4026532735|

- Outer UID/GID 1000; groups `4 24 27 29 30 46 100 105 125 128 984 1000
  1002`; `NoNewPrivs` and `Seccomp` both 0. Outer bounding mask
  `000001ffffffffff`; inheritable, permitted, effective and ambient zero.
  Inside, all five masks zero; both maps `1000 1000 1`. Unmapped group
  numbers are not evidence of group removal. FD scan covered 0–63.
- Five mounts: `/`, `/probe`, `/input` read-only tmpfs views, `/proc`
  read-only noexec procfs, `/scratch` writable 128 KiB tmpfs. All showed
  nosuid,nodev. `/dev` and `/run` absent (ENOENT); stdin still references
  null. No hardware opened. Input and root writes returned EROFS.
  Procfs exposure and executable scratch still need review.
- Only `lo` in `/proc/net/dev`, zero counters; no IPv4 route rows, three
  IPv6 `lo` rows including `::1/128`. Link-down status not established.
  A narrow x86-64 seccomp filter denied native socket and socketpair
  creation (EPERM); no connection attempts. This is not a syscall allowlist
  or evidence against every I/O mechanism.
- Soft/hard limits matched: CPU 2 s (not exhausted), AS 134217728 bytes
  (additional anonymous reservation failed ENOMEM), core 0, NOFILE 64,
  FSIZE 2097152 requested at launch then 65536 observed after lowering in
  probe (extra byte EFBIG). Scratch filled at 131072 bytes (ENOSPC).
  NPROC initially 511819; only the inspect process lowered it to zero
  before a single fork (EAGAIN). No aggregate CPU, memory, swap or PID
  cap demonstrated. A cgroup namespace does not provide those limits.
- Supervisor retains at most 32768 combined stream bytes, with a five-second
  inspection deadline. Unit fixture: 80 bytes against 64 retained, direct
  child status -9. Separate one-second run: parent and one descendant
  announced themselves before sleeping for three seconds; supervisor killed
  the direct process (Python status -9, SIGKILL), and both pipes reached
  EOF within the post-wait observation window. No independent process census
  or proof of whole-job kill. These are not hard bounds on supervisor cleanup.

## Before reconsidering

Obtain a separately verified runtime and offline CPU-only dependency closure
as specified in [04](04-sandbox.md). Use a group-free identity, review
procfs, network and syscall policy, and require delegated aggregate limits
with externally observed whole-job termination. Repeat inert checks against
that exact image with an independent observer and retained raw evidence,
including descriptor inventory and input integrity. Local compiler, static
libc and launcher provenance were not authenticated. No real input is
authorized by this experiment.
