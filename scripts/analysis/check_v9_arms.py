"""Apply the decision rules of docs/V9_ARMS_PREREGISTRATION.md, Revision 2 (read-only).

Each folder is an eval_stageB_v5.py --eval-seeds output (seed_<n>/attack_summary.json) processed by
diag_v9_dynamics.py (v9_dynamics.json). One folder per training seed; 4 per arm.

  python3 check_v9_arms.py compare --ref <B_s0..s3> --arm <X_s0..s3> --which C|D
  python3 check_v9_arms.py swarm   --ref <A_s0..s3> --arm <B_s0..s3>
  python3 check_v9_arms.py table   --arm <folders...>        (per-seed values, no decision)
Exit code 0 = success/pass, 1 = fail, 2 = inconclusive.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

SOUNDS = ["01_canopy", "02_forestPad", "03_harmonicSwarm", "05_moss_and_mist"]
TARGETS = {
    "C": [("peak_over_median_gap", "03_harmonicSwarm", 2.0),
          ("peak_over_median_gap", "05_moss_and_mist", 2.0),
          ("post_release", "02_forestPad", 6.0)],
    "D": [("peak_over_median_gap", "01_canopy", 2.0),
          ("peak_over_median_gap", "02_forestPad", 2.0)],
    "E": [("peak_over_median_gap", "01_canopy", 2.0),
          ("peak_over_median_gap", "02_forestPad", 2.0),
          ("peak_over_median_gap", "03_harmonicSwarm", 2.0),
          ("peak_over_median_gap", "05_moss_and_mist", 2.0)],
}


def dyn(folder, key, sound):
    rows = json.loads((Path(folder) / "v9_dynamics.json").read_text())
    v = [r[key] for r in rows if r["sound"] == sound and r.get(key) is not None]
    return float(np.mean(v)) if v else float("nan")


def attack(folder, key, sound):
    v = []
    for sd in sorted(p for p in Path(folder).glob("seed_*") if p.is_dir()):
        ps = json.loads((sd / "attack_summary.json").read_text())["per_sound"]
        if sound in ps and ps[sound].get(key) is not None:
            v.append(abs(ps[sound][key]))
    return float(np.mean(v)) if v else float("nan")


def per_seed(folders, getter):
    return np.array([getter(f) for f in folders], dtype=np.float64)


def target(ref, arm, key, sound, need):
    r = np.abs(per_seed(ref, lambda f: dyn(f, key, sound)))
    a = np.abs(per_seed(arm, lambda f: dyn(f, key, sound)))
    gain = r.mean() - a.mean()
    se = np.sqrt(r.var(ddof=1) / len(r) + a.var(ddof=1) / len(a))
    n_better = int((a < r.mean()).sum())
    if len(a) < 3 or len(r) < 3:
        print(f"  {key} {sound}: fewer than 3 valid seeds -> inconclusive")
        return False, True  # forces INCONCLUSIVE, never SUCCESS
    ab = gain >= need and gain > 2 * se
    c = n_better >= 3 if len(a) >= 4 else n_better == len(a)
    print(f"  {key:22s} {sound:17s} |B| {r.mean():6.2f}  |arm| {a.mean():6.2f}  gain {gain:+6.2f} "
          f"(need {need}, 2SE {2*se:.2f})  seeds better {n_better}/{len(a)}  -> "
          f"{'MET' if ab and c else ('PARTIAL' if ab or c else 'not met')}")
    return ab, c


def _worse(ref, arm, getter, absolute=True):
    r = per_seed(ref, getter)
    a = per_seed(arm, getter)
    if absolute:
        r, a = np.abs(r), np.abs(a)
    se = np.sqrt(r.var(ddof=1) / len(r) + a.var(ddof=1) / len(a))
    return a.mean() - r.mean(), se


def guards(ref, arm, non_targets):
    """A guard is violated only if the arm is worse by more than the tolerance AND by more than
    2 standard errors of the difference of means (control-vs-control tests tripped fixed-size guards
    from seed noise alone)."""
    ok = True
    checks = []
    for s in SOUNDS:
        for key, tol in (("sustain", 1.0), ("out_of_touch", 2.0)):
            checks.append((s, key, tol, lambda f, k=key, s=s: dyn(f, k, s)))
        for key, tol in (("dpk_db", 1.0), ("abs_dtpk_ms", 20.0)):
            checks.append((s, key, tol, lambda f, k=key, s=s: attack(f, k, s)))
    for s in non_targets:
        checks.append((s, "peak_over_median_gap (non-target)", 1.0,
                       lambda f, s=s: dyn(f, "peak_over_median_gap", s)))
    for s, key, tol, g in checks:
        worse, se = _worse(ref, arm, g)
        if worse > tol and worse > 2 * se:
            ok = False
            print(f"  GUARD {s} {key}: mean worse by {worse:.2f} (> {tol} and > 2SE {2*se:.2f})")
        elif worse > tol:
            print(f"  note  {s} {key}: worse by {worse:.2f} but within 2SE {2*se:.2f} (not a violation)")
    print("  guards:", "ok" if ok else "VIOLATED")
    return ok


def compare(ref, arm, which):
    res = [target(ref, arm, k, s, n) for k, s, n in TARGETS[which]]
    hit = {s for _, s, _ in TARGETS[which]}
    g = guards(ref, arm, [s for s in SOUNDS if s not in hit])
    if all(ab and c for ab, c in res) and g:
        verdict, code = "SUCCESS", 0
    elif any(ab or c for ab, c in res):
        verdict, code = "INCONCLUSIVE" if g else "FAIL (guard)", 2 if g else 1
    else:
        verdict, code = "FAIL", 1
    print(f"ARM {which}: {verdict}")
    return code


def swarm(ref, arm):
    ok = True
    for key in ("sustain", "post_release"):
        r = np.abs(per_seed(ref, lambda f: dyn(f, key, "03_harmonicSwarm"))).mean()
        a = np.abs(per_seed(arm, lambda f: dyn(f, key, "03_harmonicSwarm"))).mean()
        print(f"  swarm {key:13s} |A| {r:5.2f}  |B| {a:5.2f}  worse by {a-r:+.2f} (limit 1.0)")
        ok &= (a - r) <= 1.0
    print("ARM B (numeric part):", "PASS" if ok else "FAIL", "- modulation onset is judged by listening")
    return 0 if ok else 1


def table(folders):
    keys = ["peak_over_median_gap", "peak_over_median_gap_base", "p99_gap", "post_release", "sustain", "out_of_touch"]
    for s in SOUNDS:
        print(s)
        for k in keys:
            v = per_seed(folders, lambda f: dyn(f, k, s))
            print(f"  {k:26s} " + " ".join(f"{x:+6.2f}" for x in v) + f"   mean {v.mean():+6.2f} sd {v.std(ddof=1):.2f}")
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["compare", "swarm", "table"])
    p.add_argument("--ref", nargs="+")
    p.add_argument("--arm", nargs="+", required=True)
    p.add_argument("--which", choices=["C", "D", "E"])
    a = p.parse_args()
    if a.mode == "table":
        sys.exit(table(a.arm))
    if a.mode == "swarm":
        sys.exit(swarm(a.ref, a.arm))
    sys.exit(compare(a.ref, a.arm, a.which))
