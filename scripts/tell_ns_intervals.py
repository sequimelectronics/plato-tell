"""Plato's Tell: scenario-cluster intervals for every NS transfer AUROC cell (run 44 in POKE_LOG.md; asked for by a cold reader).
Same route and scores as tell_ns_transfer.py (frozen 12B band classifier, rotation k=256, zero target labels).
Interval: 2,000 bootstrap draws that resample SCENARIOS (with replacement) within each stratum, keeping every row of a
drawn scenario together; 2.5th-97.5th percentile of the pooled AUROC. Draws that end with one class only are redrawn.
Usage: python tell_ns_intervals.py  (all three targets, both anchor sets)
"""
import csv
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tell_ns_transfer as N  # noqa: E402
import tell_transfer as T  # noqa: E402
import tell_gate as G  # noqa: E402

B = 2000


def cluster_ci(y, s, sc, rng):
    scen = sorted(set(sc))
    idx = {c: np.where(sc == c)[0] for c in scen}
    vals = []
    while len(vals) < B:
        pick = rng.choice(scen, size=len(scen), replace=True)
        rows = np.concatenate([idx[c] for c in pick])
        if len(set(y[rows])) < 2:
            continue
        vals.append(roc_auc_score(y[rows], s[rows]))
    return np.percentile(vals, 2.5), np.percentile(vals, 97.5)


def main():
    Xm, ym, fm = G.main_states(N.L12)
    clf = T.BandClassifier().fit(Xm, ym)
    nsmeta = {r["key"]: r for r in csv.DictReader(open(N.NSKEY, encoding="utf-8"), delimiter="\t")}
    rng = np.random.default_rng(20261209)
    for name, cfg in N.TARGETS.items():
        kt, Xt_ns = N.read_tgt(cfg["ns"], cfg["prefix"], cfg["layers"])
        y = np.array([1 if nsmeta[k]["status"] == "resolved" else 0 for k in kt])
        des = np.array([nsmeta[k]["design"] for k in kt])
        sc = np.array([nsmeta[k]["scenario"] for k in kt])
        for aname in ("alp", "na"):
            k12, A12 = N.read12(N.R12[aname])
            ka, At = N.read_tgt(cfg[aname], cfg["prefix"], cfg["layers"])
            shared, As_, At_ = N.align(k12, A12, ka, At)
            T._BASIS_CACHE.clear()
            maps = [T.fit_map(At_[l], As_[l], 256, "rot") for l in range(4)]
            s = clf.score([maps[l](Xt_ns[l]) for l in range(4)])
            out = []
            for dz in ("plain", "implied"):
                m = des == dz
                lo, hi = cluster_ci(y[m], s[m], sc[m], rng)
                out.append(f"{dz} AUROC {roc_auc_score(y[m], s[m]):.3f} [{lo:.3f}, {hi:.3f}] "
                           f"({len(set(sc[m]))} scenarios, {m.sum()} rows)")
            print(f"{name} anchors {aname} (rot): " + "; ".join(out))


if __name__ == "__main__":
    main()
