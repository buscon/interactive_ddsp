"""Fixed inert Linux x86-64 experiment. Never authorizes real input."""
import os
from pathlib import Path
import selectors
import stat
import struct
import subprocess
import sys
import tempfile
import time


def capture(argv, *, wall=5, cap=32768, fds=(), env=None, check_eof=False):
    """Bound combined output; kill the direct child and report its actual status."""
    deadline = time.monotonic() + wall
    buffers = [bytearray(), bytearray()]
    with selectors.DefaultSelector() as sel, subprocess.Popen(
        argv, env=env or {}, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, pass_fds=fds, cwd="/",
    ) as child:
        sel.register(child.stdout, selectors.EVENT_READ, buffers[0])
        sel.register(child.stderr, selectors.EVENT_READ, buffers[1])
        reason = "exit"
        try:
            while sel.get_map():
                events = sel.select(max(0, deadline - time.monotonic()))
                if not events or time.monotonic() >= deadline:
                    reason = "wall"
                    break
                key = events[0][0]
                chunk = os.read(key.fd, min(cap + 1, 4096))
                if not chunk:
                    sel.unregister(key.fd)
                    continue
                key.data.extend(chunk[:cap])
                cap -= len(chunk)
                if cap < 0:
                    reason = "output"
                    break
            if reason == "exit":
                child.wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            reason = "wall"
        finally:
            child.kill()
            child.wait()
        if check_eof and reason == "wall":
            until = time.monotonic() + 0.5
            while sel.get_map() and time.monotonic() < until:
                for key, _ in sel.select(max(0, until - time.monotonic())):
                    if not os.read(key.fd, 1):
                        sel.unregister(key.fd)
            print("pipes at EOF within 500ms after wait:", not sel.get_map())
    return child.returncode, *(b.decode(errors="replace") for b in buffers), reason


def socket_filter():
    # Classic BPF: kill wrong arch, deny x32 and native socket/socketpair.
    rules = [
        (0x20, 0, 0, 4), (0x15, 1, 0, 0xc000003e), (6, 0, 0, 0x80000000),
        (0x20, 0, 0, 0), (0x35, 3, 0, 0x40000000), (0x15, 2, 0, 41),
        (0x15, 1, 0, 53), (6, 0, 0, 0x7fff0000), (6, 0, 0, 0x50001),
    ]
    return b"".join(struct.pack("HBBI", *rule) for rule in rules)


def main(args):
    print("BLOCKED: synthetic observations only", flush=True)
    if args or not os.getuid() or os.getuid() != os.geteuid() or os.uname().machine != "x86_64":
        return 2
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(("Uid:", "Gid:", "Groups:", "Cap", "NoNewPrivs:", "Seccomp:")):
            print("outer", line)
        if line.startswith(("CapEff:", "CapPrm:", "CapAmb:", "CapInh:")) and int(line.split()[1], 16):
            return 2
    for ns in ("user", "mnt", "pid", "ipc", "net", "uts", "cgroup"):
        print("outer", os.readlink("/proc/self/ns/" + ns))
    for tool in ("/usr/bin/bwrap", "/usr/bin/setpriv", "/usr/bin/prlimit", "/usr/bin/cc"):
        info = os.stat(tool)
        if info.st_uid or info.st_mode & 0o6022 or not stat.S_ISREG(info.st_mode):
            return 2
    with tempfile.TemporaryDirectory(dir="/tmp/opencode") as tmp:
        binary = tmp + "/probe"
        source = str(Path(__file__).resolve().with_name("probe.c"))
        build = capture(["/usr/bin/cc", "-static", "-Wall", "-Wextra", "-Werror",
                         source, "-o", binary], env={"PATH": "/usr/bin", "TMPDIR": tmp},
                        wall=15)
        print("build", build)
        if build != (0, "", "", "exit"):
            return 2
        with open(binary, "rb") as exe, tempfile.TemporaryFile(dir=tmp) as fixture, \
                tempfile.TemporaryFile(dir=tmp) as filt:
            fixture.write(b"synthetic\n")
            filt.write(socket_filter())
            files = (exe, fixture, filt)
            descriptors = tuple(f.fileno() for f in files)
            cmd = [
                "/usr/bin/setpriv", "--no-new-privs", "/usr/bin/prlimit",
                "--cpu=2:2", "--as=134217728:134217728", "--fsize=2097152:2097152",
                "--core=0:0", "--nofile=64:64", "--", "/usr/bin/bwrap",
                "--unshare-all", "--unshare-user", "--unshare-cgroup", "--disable-userns",
                "--cap-drop", "ALL", "--new-session", "--die-with-parent", "--clearenv",
                "--chdir", "/", "--proc", "/proc", "--remount-ro", "/proc",
                "--size", "131072", "--tmpfs", "/scratch",
                "--perms", "0555", "--ro-bind-data", str(exe.fileno()), "/probe",
                "--ro-bind-data", str(fixture.fileno()), "/input", "--remount-ro", "/",
                "--seccomp", str(filt.fileno()), "--", "/probe",
            ]
            print(cmd)
            for mode in ("inspect", "timeout"):
                for f in files:
                    f.seek(0)
                result = capture(cmd + [mode], fds=descriptors, wall=1 if mode == "timeout" else 5,
                                 check_eof=mode == "timeout")
                print(mode, result[0], result[3], "stderr", repr(result[2]))
                print(result[1], end="")
                if result[0] or result[2] or not result[1].endswith("end\n"):
                    break
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
