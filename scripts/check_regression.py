"""Regression check for optimisation work.

Every optimisation must leave the science unchanged.  Run the quick pipeline into a
tagged folder and compare its deterministic outputs with tests/golden_quick/:

    python run_all.py --quick --tag opt
    python scripts/check_regression.py results_opt

Exact equality is expected for neighbours/change points/corpus stats; float
outputs are compared with a tolerance (SVD sign/rounding noise across BLAS builds).
Permutation-based quantities (z, null bands) are NOT compared exactly, because a
parallel implementation may legitimately draw permutations in a different order.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GOLD = ROOT / "tests" / "golden_quick"
new = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "results")
ok = True


def report(name, passed, msg=""):
    global ok
    ok &= passed
    print(f"[{'PASS' if passed else 'FAIL'}] {name} {msg}")


def J(p):
    return json.load(open(p, encoding="utf-8"))


report("corpus_stats", J(GOLD / "corpus_stats.json") == J(new / "corpus_stats.json"))

a, b = J(GOLD / "neighbours.json"), J(new / "neighbours.json")
same_lists = all([x for x, _ in a[w][e]["tr"]] == [x for x, _ in b[w][e]["tr"]] for w in a for e in a[w])
report("neighbours (TR top-12 lists)", same_lists)

a, b = J(GOLD / "senses.json"), J(new / "senses.json")
diffs = [abs((x or 0) - (y or 0)) for w in a for ax in a[w]["axes"]
         for x, y in zip(a[w]["axes"][ax]["obs"], b[w]["axes"][ax]["obs"])]
report("sense profiles (obs)", max(diffs) < 1e-6, f"max|Δ|={max(diffs):.2e}")

a, b = J(GOLD / "changepoints.json"), J(new / "changepoints.json")
report("change-point years", {w: v["split_year"] for w, v in a.items()} == {w: v["split_year"] for w, v in b.items()})

ga = np.load(GOLD / "era_obs.npz", allow_pickle=True)
nb = np.load(new / "era_scores.npz", allow_pickle=True)
# B2 (unaligned SVD) has an arbitrary basis per BLAS build, so per-word distances are
# not reproducible across machines; it is compared only through AUCs (synthetic.json).
# Words with weighted count < 5 in any era are numerically unstable under Procrustes
# (e.g. 詹: absent in E2-E3) and are masked.
stable = (np.asarray(ga["counts"], float) >= 5).all(axis=0)
worst = 0.0
for k in ga.files:
    if k in ("itos", "counts") or k.startswith("unaligned_"):
        continue
    x, y = np.asarray(ga[k], float), np.asarray(nb[k], float)
    m = np.isfinite(x) & np.isfinite(y) & stable
    worst = max(worst, float(np.abs(x[m] - y[m]).max()) if m.any() else 0.0)
report("era distances (excl. B2, count>=5)", worst < 1e-6, f"max|Δ|={worst:.2e}")
report("era counts", np.array_equal(ga["counts"], nb["counts"]))

for f, keys in [("synthetic.json", ["freq", "ppmi_raw", "procrustes", "tr", "tr_ln"]),
                ("scaling.json", ["freq", "ppmi_raw", "procrustes", "tr"])]:
    a, b = J(GOLD / f), J(new / f)
    d = max(abs(r[k] - s[k]) for r, s in zip(a, b) for k in keys)
    report(f, d < 1e-9, f"max|ΔAUC|={d:.2e}")

sys.exit(0 if ok else 1)
