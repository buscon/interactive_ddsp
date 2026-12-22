#!/usr/bin/env python3
"""Read-only, fail-closed Contact D development-data audit."""
import argparse
import errno
import hashlib
import json
import os
from pathlib import Path
import re
import stat


TAKE = re.compile(r"contactD_curve_[0-9]{3}\Z")
SUM = re.compile(r"([0-9a-fA-F]{64}) [ *](.+)\Z")


def check(status, detail):
    return {"status": status, "detail": detail}


def safe_read(root, relative):
    """Open each component without following links; reject nonregular/hard-linked files."""
    relative = str(relative)
    parts = relative.split("/")
    if not parts or any(p in ("", ".", "..") for p in parts) or relative.startswith("/"):
        raise ValueError("unsafe relative path")
    root_parts = Path(os.path.abspath(root)).parts
    if any("830737" in p or "v9" in p.lower() or p.lower() == "test"
           for p in root_parts[1:]):
        raise ValueError("forbidden dataset path")
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open("/", flags)
    try:
        for component in (*root_parts[1:], *parts[:-1]):
            try:
                nxt = os.open(component, flags, dir_fd=fd)
            except OSError as exc:
                if exc.errno == errno.ENOTDIR:
                    try:
                        info = os.stat(component, dir_fd=fd, follow_symlinks=False)
                    except OSError:
                        pass
                    else:
                        if stat.S_ISLNK(info.st_mode):
                            raise OSError(errno.ELOOP, "symlink rejected", component) from exc
                raise
            os.close(fd)
            fd = nxt
        file_fd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
        try:
            info = os.fstat(file_fd)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise ValueError("not a singly-linked regular file")
            with os.fdopen(file_fd, "rb") as stream:
                file_fd = -1
                return stream.read()
        finally:
            if file_fd != -1:
                os.close(file_fd)
    finally:
        os.close(fd)


def alignment(record):
    validation = record.get("validation")
    if not isinstance(validation, dict):
        return "UNVERIFIABLE"
    values = (record.get("sample_rate"), record.get("start_sample"),
              validation.get("first_marker"), validation.get("limiter_latency"),
              validation.get("audio_start"))
    rate, start, marker, latency, audio_start = values
    valid = lambda v: type(v) is int and v >= 0
    if ((valid(start) and valid(marker) and start != marker) or
            (all(valid(v) for v in (marker, latency, audio_start))
             and audio_start != marker + latency)):
        return "FAIL"
    if not all(valid(v) for v in values):
        return "UNVERIFIABLE"
    return "PASS" if values == (48000, 960, 960, 480, 1440) else "UNVERIFIABLE"


def family_grouping(records, sealed):
    """Compare exact development family labels, without inspecting test families."""
    groups = {"train": set(), "val": set()}
    missing = False
    for row in records:
        family, split = row.get("family"), row.get("split")
        if (split not in groups or not isinstance(family, str)
                or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_-]*", family)):
            missing = True
            continue
        groups[split].add(family)
    if groups["train"] & groups["val"]:
        return check("FAIL", "development family label occurs in both train and val")
    if missing or sealed:
        return check("UNVERIFIABLE", "missing/ambiguous labels or sealed test family labels not inspected")
    return check("PASS", "exact development family labels are disjoint across train and val")


def load_split(root, d1):
    try:
        records = json.loads(safe_read(root, "manifest.json"))
    except OSError as exc:
        return None, check("FAIL" if exc.errno == errno.ELOOP else "UNVERIFIABLE",
                           f"manifest unavailable: {exc}")
    except (ValueError, UnicodeError) as exc:
        return None, check("UNVERIFIABLE", f"manifest unavailable: {exc}")
    if not isinstance(records, list) or not records:
        return None, check("FAIL", "manifest must be a nonempty list")
    labels = {}
    for row in records:
        if not isinstance(row, dict):
            return None, check("FAIL", "invalid record")
        take, split = row.get("take"), row.get("split")
        if not isinstance(take, str) or not TAKE.fullmatch(take) or take in labels:
            return None, check("FAIL", "invalid or duplicate take")
        if split not in ("train", "val", "test"):
            return None, check("FAIL", "invalid split")
        labels[take] = split
    if not any(s == "train" for s in labels.values()) or not any(s == "val" for s in labels.values()):
        return None, check("FAIL", "train and val must be nonempty")
    if sum(s == "test" for s in labels.values()) != (6 if d1 else 0):
        return None, check("FAIL", "unexpected test label count")
    dev = frozenset(t for t, s in labels.items() if s in ("train", "val"))
    sealed = frozenset(t for t, s in labels.items() if s == "test")
    return (dev, sealed, [r for r in records if r["take"] in dev]), check("PASS", "split labels validated")


def verify_sums(root, dev, sealed):
    try:
        lines = safe_read(root, "SHA256SUMS").decode("utf-8").splitlines()
    except OSError as exc:
        status = "FAIL" if exc.errno == errno.ELOOP else "UNVERIFIABLE"
        return check(status, f"checksums unavailable: {exc}"), 0, frozenset()
    except (ValueError, UnicodeError) as exc:
        return check("UNVERIFIABLE", f"checksums unavailable: {exc}"), 0, frozenset()
    skipped, verified, errors, unknown, seen = 0, 0, [], [], set()
    covered = set()
    for line in lines:
        match = SUM.fullmatch(line)
        if not match:
            errors.append("malformed checksum")
            continue
        digest, name = match.groups()
        parts = name.split("/")
        if any(p in ("", ".", "..") for p in parts) or name.startswith("/"):
            errors.append("unsafe checksum path")
            continue
        if name in seen:
            errors.append("duplicate checksum path")
            continue
        seen.add(name)
        if len(parts) >= 2 and parts[0] in ("raw", "ddsp") and parts[1] in sealed:
            skipped += 1
            continue
        if any(take in part for part in parts for take in sealed):
            errors.append("sealed identity in unexpected path")
            continue
        # Only known development take paths are eligible, never other package files.
        if (len(parts) < 3 or parts[0] not in ("raw", "ddsp")
                or parts[1] not in dev or any(
                    "830737" in p or "v9" in p.lower() or "test" in p.lower() for p in parts)):
            continue
        try:
            data = safe_read(root, name)
        except ValueError:
            errors.append(f"unsafe file: {name}")
            continue
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                errors.append(f"symlink rejected: {name}")
            else:
                unknown.append(f"unreadable file: {name}")
            continue
        verified += 1
        if hashlib.sha256(data).hexdigest() != digest.lower():
            errors.append(f"checksum mismatch: {name}")
        else:
            covered.add(parts[1])
    if errors:
        return check("FAIL", "; ".join(errors)), skipped, frozenset(covered)
    if unknown or not verified:
        return check("UNVERIFIABLE", "; ".join(unknown) or "no eligible checksums"), skipped, frozenset(covered)
    return check("PASS", f"{verified} listed development files verified; not a package-wide check"), skipped, frozenset(covered)


def prepare(root, d1):
    split, result = load_split(root, d1)
    package = {"checks": {"split": result}, "skipped_test_entries": 0}
    return package, split


def finish(root, package, split, extra_sealed=frozenset()):
    dev, sealed, records = split
    package["checks"]["checksums"], package["skipped_test_entries"], covered = verify_sums(
        root, dev, sealed | extra_sealed)
    package["checks"]["checksum_take_coverage"] = check(
        "PASS" if dev <= covered else "UNVERIFIABLE",
        f"{len(covered)} of {len(dev)} development takes have at least one verified file; not file completeness")
    package["checks"]["checksum_completeness"] = check(
        "UNVERIFIABLE", "required file inventory and checksum coverage not established")
    states = [alignment(r) for r in records]
    state = "FAIL" if "FAIL" in states else "UNVERIFIABLE" if "UNVERIFIABLE" in states else "PASS"
    package["checks"]["raw_alignment_metadata"] = check(state, "per-development-take marker/limiter fields only")
    package["checks"]["family_grouping"] = family_grouping(records, bool(sealed))
    package["checks"]["aligned_state"] = check("UNVERIFIABLE", "export alignment not independently established")
    package["checks"]["controls_and_event_provenance"] = check(
        "UNVERIFIABLE", "20 Hz hold, 100 Hz controls, coverage and exact event provenance not independently checked")
    return package


def audit_package(root, d1):
    package, split = prepare(root, d1)
    return finish(root, package, split) if split else package


def run(d1, d2):
    p1, s1 = prepare(d1, True)
    p2, s2 = prepare(d2, False)
    if s1 and s2:
        if (s1[0] & s2[0]) or (s1[1] & s2[0]):
            p2["checks"]["split"] = check("FAIL", "cross-package take identity collision")
        else:
            finish(d1, p1, s1)
            finish(d2, p2, s2, extra_sealed=s1[1])
            p2["checks"]["matched_pairs"] = check(
                "UNVERIFIABLE", "matched-pair identity and split evidence not established")
    grouping = (family_grouping(s1[2] + s2[2], False) if s1 and s2 else
                check("UNVERIFIABLE", "both development manifests required"))
    checks = [v["status"] for p in (p1, p2) for v in p["checks"].values()]
    checks.append(grouping["status"])
    # Missing required checks and every unknown block readiness.
    complete = all("controls_and_event_provenance" in p["checks"] for p in (p1, p2))
    return {"status": "READY" if complete and all(s == "PASS" for s in checks) else "NOT_READY",
            "packages": {"D1": p1, "D2": p2},
            "checks": {"development_family_grouping": grouping}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--d1", type=Path, required=True)
    parser.add_argument("--d2", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.d1, args.d2)
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "READY" else 1


if __name__ == "__main__":
    raise SystemExit(main())
