"""Corrects the tail counts of tell-random-scale: ties counted in whole half-pairs, not floats (Astra's catch, gqb2ylfi; Tally confirmed, cug4uk4u).
Re-checks every cell; with 'record' replaces only the rows whose count changes and appends a corrected finding. The first rows stay. HB, 2026-12-19."""
import glob
import os
import re
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
changed, line, fails, n = [], [], [], 0
for p in sorted(glob.glob(HERE + "/out_random_scale/R*_n1000.npz")):
    z = np.load(p)
    part, rest = os.path.basename(p)[:-10].split("_", 1)
    for c in [k[5:] for k in z.files if k.startswith("mask_")]:
        m = z["mask_" + c]
        y = z["y"][m]
        grid = 2 * int((y == 1).sum()) * int((y == 0).sum())       # every AUROC is a whole number of these
        for v, a, b in (("B", "fit", "fit"), ("C", "ratio", "ratio")):
            f, nf = roc_auc_score(y, z["real_" + a][m]), z[f"null_{b}_{c}"]
            r, N = round(f * grid), np.rint(nf * grid).astype(int)
            assert abs(f * grid - r) < 1e-6 and np.abs(nf * grid - N).max() < 1e-6, "a score is off the grid"
            old, new, n = int((nf >= f).sum()), int((N >= r).sum()), n + 1
            key = f"tell-random-scale/{part.lower()}/{rest}-{c}".replace("_", "-") + f"/{v}/at-or-above"
            if new != old:
                changed.append((key, old, new, p.replace("\\", "/"), f"{part} {rest} {c}, {int(m.sum())} rows", v))
            if 35 <= new <= 65:
                line.append((key, new))
            if not r > np.percentile(N, 95):
                fails.append(key)
print(f"{n} comparisons; changed: {[(k, o, w) for k, o, w, *_ in changed]}; on the line: {line}; not above the 95th percentile: {fails}")
assert n == 32 and not fails

if sys.argv[1:] == ["record"]:
    sys.path.insert(0, "F:/Lab/lab-tests")
    import ledger as G
    L, T, me = G.Ledger("hb"), "tell-random-scale", HERE + "/correct_random_scale_ties_20261219.py"
    for key, old, new, p, inc, v in changed:
        L.result(key, T, f"random maps at or above the real one, {dict(B='both maps use the fitted scale', C='both maps use the norm ratio')[v]}", count=new,
                 out_of=1000, out_of_what="random maps", included=inc, data_files=[p], script=me, reader_can="lab only",
                 replace_why=f"exact ties were missed by floating-point rounding: {old} becomes {new} when counted in whole half-pairs (Astra's recount)")
    L.finding(T, f"CORRECTED after Astra's recount, replacing the first finding: every verdict stands (3 of 3 and 12 of 12, with either shared scale), but one cell IS on "
                 f"the line. For 31B, Alpaca, implied, {changed[0][2]} (both fitted) and {changed[1][2]} (both norm ratio) of 1,000 random maps reach the real score, "
                 "not 29 and 33: exact ties had been missed by floating-point rounding. No other count changes.", "supported")
    print("recorded", re.sub(r"\s+", " ", str([c[:3] for c in changed])))
