"""Plato's Tell, review batch B7 (labelled follow-up to run 47, tell_barswap_direct.py; run 49 in POKE_LOG.md).
Run 47's count saturates (the row differences share one dominant axis: the paired-count trap). This asks the same
question of the MEAN SIGNED COSINE, whose random-direction null does not saturate: 2,000 random unit directions in
place of each row's status direction v; the observed mean signed cosine is compared with that null's 95th and max.
Same rows, layers and leave-scenario-out direction as run 47.
Usage: python -X utf8 tell_barswap_direct_cosnull.py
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
    print(f"bar-swap rows {len(bs)}; random directions {B.N} (mean signed cosine null)")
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
        nul = np.array([float(((D @ B.unit(rng.standard_normal(D.shape[1]))) * sign).mean()) for _ in range(B.N)])
        print(f"{name}: mean signed cosine {obs:+.3f}; random-direction null 95th {np.percentile(nul, 95):+.3f}, "
              f"max {nul.max():+.3f}, share >= observed {np.mean(nul >= obs):.4f}")


if __name__ == "__main__":
    main()
