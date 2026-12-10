"""Plato's Tell: N5 and N6 on the OFFICIAL route (run 45 in POKE_LOG.md; asked for by a cold reader).
The independent cross-check's addenda (vernier_tell_bundle_c_addenda_20261209.txt) ran these on a centred-PCA variant, so restated cells
differed from the R2 table by up to 0.014. Here everything uses tell_ns_transfer.py's own maps (tell_transfer.fit_map,
k=256), so each AUROC equals the table cell.
N5: frozen cut-off balanced accuracy on the new scenarios (the 12B classifier's own cut-off, score 0), with FP / FN.
N6: rotation vs least squares, per stratum, same rows. (The whitened map 'wrot' is not part of the official code; it
stays the cross-check's follow-up.) Nulls are the table's (tell_ns_transfer, 50 random rotations).
Usage: QG_NS=<bundle C unpacked> python tell_ns_n5n6.py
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


def bacc(y, s):
    p = s > 0
    tpr = (p & (y == 1)).sum() / (y == 1).sum()
    tnr = (~p & (y == 0)).sum() / (y == 0).sum()
    return (tpr + tnr) / 2, int((p & (y == 0)).sum()), int((~p & (y == 1)).sum())


def main():
    Xm, ym, fm = G.main_states(N.L12)
    clf = T.BandClassifier().fit(Xm, ym)
    nsmeta = {r["key"]: r for r in csv.DictReader(open(N.NSKEY, encoding="utf-8"), delimiter="\t")}
    for name, cfg in N.TARGETS.items():
        kt, Xt_ns = N.read_tgt(cfg["ns"], cfg["prefix"], cfg["layers"])
        y = np.array([1 if nsmeta[k]["status"] == "resolved" else 0 for k in kt])
        des = np.array([nsmeta[k]["design"] for k in kt])
        for aname in ("alp", "na"):
            k12, A12 = N.read12(N.R12[aname])
            ka, At = N.read_tgt(cfg[aname], cfg["prefix"], cfg["layers"])
            shared, As_, At_ = N.align(k12, A12, ka, At)
            T._BASIS_CACHE.clear()
            for kind in ("rot", "lsq"):
                maps = [T.fit_map(At_[l], As_[l], 256, kind) for l in range(4)]
                s = clf.score([maps[l](Xt_ns[l]) for l in range(4)])
                out = []
                for dz in ("plain", "implied"):
                    m = des == dz
                    b, fp, fn = bacc(y[m], s[m])
                    out.append(f"{dz} AUROC {roc_auc_score(y[m], s[m]):.3f}, frozen cut-off bAcc {b:.3f} "
                               f"(FP {fp} / FN {fn} of {m.sum()})")
                print(f"{name} anchors {aname} {kind}: " + "; ".join(out))


if __name__ == "__main__":
    main()
