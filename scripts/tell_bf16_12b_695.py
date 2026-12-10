"""Plato's Tell, run 52 follow-up: sections 1-2 of tell_bf16_12b.py on the 695 fork rows the cloud bf16 read processed
normally. The 25 rows whose token count is one more than a multiple of 32 came out malformed in the cloud read
(found 12-10; the 4-bit reads are unaffected: Wright's within-read check) and are excluded here.
Usage: python -X utf8 tell_bf16_12b_695.py   (raw: tell_bf16_12b_695rows_raw_20261210.txt)
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json

import numpy as np

import tell_bf16_12b as B  # noqa: E402
import tell_gate as G  # noqa: E402
import tell_transfer as T  # noqa: E402


def main():
    info = {x["item_id"]: x for x in map(json.loads, open(B.P("forks"), encoding="utf-8"))}
    n = {json.loads(l)["key"]: json.loads(l)["n_tokens"]
         for l in open(os.path.join(B.BF, "forks_12b_bf16", "keys.jsonl"), encoding="utf-8")}
    Xm, ym, fm = G.main_states(B.L)
    kq, Fq = B.q4("forks", B.L)
    kb, Fb = B.bf("forks", B.L)
    Fb = B.order(kb, Fb, kq)
    ok = np.array([n[k] % 32 != 1 for k in kq])
    print("rows kept", ok.sum())
    y = np.array([1 if info[k]["arm"] == "twin_a" else 0 for k in kq])
    fam = np.array([info[k]["pair_id"] for k in kq])
    m6 = (np.array([info[k]["k"] for k in kq]) == 6) & ok
    sq, sb = np.full(len(y), np.nan), np.full(len(y), np.nan)
    for f in sorted(set(fam)):
        c = T.BandClassifier().fit([X[fm != f] for X in Xm], ym[fm != f])
        te = fam == f
        sq[te] = c.score([X[te] for X in Fq])
        sb[te] = c.score([X[te] for X in Fb])
    rng = np.random.default_rng(20261209)
    for nm, s in (("4-bit", sq), ("bf16", sb)):
        lo, hi = T.boot_ci(y[m6], s[m6], rng, fam=fam[m6])
        print(nm, "k6 AUROC %.3f [%.3f, %.3f] bAcc %.3f" % (T.auc(y[m6], s[m6]), lo, hi, B.bacc(y[m6], s[m6])))
    print("corr %.4f same side %.3f" % (np.corrcoef(sq[ok], sb[ok])[0, 1], np.mean((sq[ok] > 0) == (sb[ok] > 0))))
    _, A = B.q4("forks", B.ALL)
    _, C = B.bf("forks", B.ALL)
    C = B.order(kb, C, kq)
    for l, a, b in zip(B.ALL, A, C):
        a, b = a[ok], b[ok]
        c = np.sum(a * b, 1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
        print(l, "median %.4f min %.4f" % (np.median(c), c.min()))


if __name__ == "__main__":
    main()
