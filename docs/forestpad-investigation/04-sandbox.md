# forestPad sandbox assessment — blocked

**No approved runtime for [strict-load preflight](02-preflight.md).** The
inspected locations yielded neither an authenticated CPU-only dependency
closure nor a verified isolation boundary. Stop before loading either file.
The author reports implementing no launcher, launching no container, running
no isolation smoke test and opening no checkpoint during this assessment.
The commit cannot independently establish process history. This inventory
covers only the locations listed below.

## Read-only inventory (2026-12-16)

From `/tmp/opencode/forestpad-pipeline-1`, with Bash on the assessed host:

```bash
id
which hc opencode bwrap podman docker nerdctl runc crun nsjail firejail unshare prlimit python3
stat -c '%A %U:%G %n' /usr/bin/bwrap /usr/bin/python3 /usr/bin/unshare
grep -E '^(CapEff|NoNewPrivs|Seccomp):' /proc/self/status
cat /proc/sys/kernel/apparmor_restrict_unprivileged_userns /proc/sys/user/max_user_namespaces /sys/fs/cgroup/cgroup.controllers
dpkg-query -W bubblewrap docker.io runc python3-torch libtorch-dev python3-numpy python3-safetensors
dpkg-query -W python3-yaml python3 python3-pip
ls -d /usr/lib/python3/dist-packages/torch* /usr/local/lib/python*/dist-packages/torch* ~/.local/lib/python*/site-packages/torch-*.dist-info .venv/lib/python*/site-packages/torch-*.dist-info /home/marcello/Documents/interactive_ddsp/.venv/lib/python*/site-packages/torch-*.dist-info
grep -E '^(__version__|cuda|hip)(:| )' /home/marcello/Documents/interactive_ddsp/.venv/lib/python3.10/site-packages/torch/version.py ~/.local/lib/python3.12/site-packages/torch/version.py
```

Missing commands, packages and unmatched globs caused nonzero exits; run
individually. Version paths are specific to this snapshot. No Python imports,
daemon queries, container launches, installs or device probes were needed.

- UID 1000, zero effective capabilities, but supplementary groups include
  `docker`, `sudo` and `audio`. The observed process had `NoNewPrivs: 0`
  and `Seccomp: 0`. Its identity alone is insufficient isolation.
- `bubblewrap 0.9.0-1ubuntu0.3` (root-owned, mode 0755), `docker.io
  29.1.3-0ubuntu3~24.04.2`, `runc 1.3.4-0ubuntu1~24.04.1`, `unshare`
  and `prlimit` were present. Podman, nerdctl, crun, nsjail and firejail
  were absent from PATH. The AppArmor user namespace restriction read 0,
  the namespace maximum 511819, and cgroup controllers included CPU, memory
  and pids. These do not prove namespace creation, delegated limits or
  a rootless engine. Docker group access is not a rootless runtime.
- dpkg reported Python `3.12.3-0ubuntu2.1`, PyYAML `6.0.1-2build2` and
  NumPy `1:1.26.4+ds-6ubuntu1`, but no `python3-torch`, `libtorch-dev`
  or `python3-safetensors`. The system `dist-packages` globs matched no
  `torch*` entries. The user and virtual environment `site-packages` globs
  checked only `torch-*.dist-info`. No such metadata matched in the worktree
  `.venv`; this does not rule out Torch code there.
  The main checkout's Python 3.10 environment declares
  `2.14.0+cu130`, and the Python 3.12 user site `2.15.0+cu132`. Both declare
  CUDA support. CPU mapping would not make these CPU-only builds.
- [`requirements.txt`](../../requirements.txt) lists unpinned dependencies
  without hashes. Local version strings and package records cannot establish
  authenticity, patch status or which code trained the checkpoints.

## Proposed boundary and evidence needed to reopen

1. Supply an offline immutable root filesystem for a rootless runtime.
   Independently verify its signed digest against a separately trusted key,
   build recipe, exact architecture, package lock and hashes for Python,
   patched CPU-only Torch, PyYAML and all native and transitive dependencies.
   Verify the runtime itself too. Review the exact preflight and source bytes
   separately against trusted references. Verify patch status separately
   against security advisories. Valid signatures and matching hashes do not
   prove that a build is patched or free of vulnerabilities.
   No host Python, user site, package cache or fallback pulls.
2. Review a concrete launch specification and its effective state. Require a
   non-root identity without supplementary groups or capabilities, no new
   privileges, syscall filtering, private user/mount/PID/IPC/network namespaces,
   no network interfaces up or routes, no host devices, sockets, secrets,
   inherited host descriptors or environment. Provide bounded pipes for
   output. Use a read-only root and immutable regular-file snapshots of only
   the exact reviewed inputs listed in preflight, mounted individually
   read-only. Reject symlinks and path substitution. No host directory binds.
3. Require externally enforced aggregate CPU, memory, swap and PID limits,
   a size-limited private scratch filesystem, capped output and a wall timer
   that kills the whole job. Record numerical limits, effective cgroup state
   and teardown evidence. Missing delegation or unenforced limits block use.
4. With inert synthetic fixtures only, independently inspect mounts, identity,
   descriptors, namespace separation, network denial, write denial and limit
   enforcement, including timeout cleanup. Verify CPU build metadata and the
   required restricted loader APIs under isolated Python in that same image.
   Retain raw evidence tied to the image and launch specification. Any gap
   blocks real inputs. Real loading requires a separate independent review
   and decision; neither this note nor the preflight script provides isolation.
