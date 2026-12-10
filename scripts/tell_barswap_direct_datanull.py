"""Plato's Tell, review batch B7b (labelled follow-up to runs 47 and 49; Tally's ask 12-09). Run 49 compared the
bar-swap mean signed cosine with random UNIT directions, whose cosine is near 0 by geometry alone. This uses
DATA-MATCHED directions in place of each row's status direction v, scored on the same mean signed cosine:
  (a) PC null: random unit directions inside the top-10 principal components of the 48 bar-swap differences
      themselves (the directions the differences actually vary along), 2,000 draws;
  (b) pair null: unit mean differences of random NON-twin new-scenario row pairs (two rows from different
      scenarios, any status), 2,000 draws.
A null direction is drawn once and used for all 48 rows (v differs only by the left-out scenario).
Same rows, layers and v as run 47. Usage: python -X utf8 tell_barswap_direct_datanull.py
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import P  # noqa: E402
import csv

import numpy as np

import tell_barswap_direct as B  # noqa: E402


def main():
    meta = {r["key"]: r for r in csv.DictReader(open(P("ns_key"), encoding="utf-8"), delimiter="\t")}
    bs = list(csv.DictReader(open(P("bs_key"), encoding="utf-8"), delimiter="\t"))
    print(f"bar-swap rows {len(bs)}; data-matched nulls, {B.N} draws each")
    for name, (ks, Xs), (kb, Xb) in B.models():
        pi = {k: i for i, k in enumerate(ks)}
        pb = {k: i for i, k in enumerate(kb)}
        twins = [(meta[k]["scenario"], Xs[pi[k]] - Xs[pi[k.replace("|resolved", "|open")]])
                 for k in ks if meta[k]["design"] == "implied" and meta[k]["status"] == "resolved"]
        D = np.array([B.unit(Xb[pb[r["key"]]] - Xs[pi[r["source_key"]]]) for r in bs])
        sign = np.array([1.0 if r["variant"] == "loosen" else -1.0 for r in bs])
        scn = np.array([r["scenario"] for r in bs])
        V = np.array([B.unit(np.mean([d for s, d in twins if s != sc], 0)) for sc in scn])
        obs = float((np.einsum("ij,ij->i", D, V) * sign).mean())
        rng = np.random.default_rng(20261209)
        _, _, Wt = np.linalg.svd(D - D.mean(0), full_matrices=False)
        W = Wt[:10]
        pcn = np.array([float(((D @ B.unit(rng.standard_normal(10) @ W)) * sign).mean()) for _ in range(B.N)])
        scen = np.array([meta[k]["scenario"] for k in ks])
        prn = []
        while len(prn) < B.N:
            i, j = rng.integers(len(ks), size=2)
            if scen[i] == scen[j]:
                continue
            prn.append(float(((D @ B.unit(Xs[i] - Xs[j])) * sign).mean()))
        prn = np.array(prn)
        print(f"{name}: observed {obs:+.3f}; PC null 95th {np.percentile(pcn, 95):+.3f} max {pcn.max():+.3f} "
              f"share>=obs {np.mean(pcn >= obs):.4f}; pair null 95th {np.percentile(prn, 95):+.3f} max {prn.max():+.3f} "
              f"share>=obs {np.mean(prn >= obs):.4f}")


if __name__ == "__main__":
    main()
