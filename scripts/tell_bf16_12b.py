"""Plato's Tell, Deep Review weakness 1: the 12B read in bfloat16 through transformers, beside its 4-bit llama.cpp read
(spec SPEC_GEMMA12B_BF16_READ_20261209.md; run 52 in POKE_LOG.md). Same weights (the QAT checkpoint, unquantized),
identical input token ids. Both reads: last token, block N output (4-bit file layer_N; bf16 hidden_states[N+1]);
"norm" = the final normed state in both.
  1. NO MAP: the frozen 12B classifier (tell_gate recipe, band 27/31/35/39, trained on the 4-bit MAIN read) applied
     straight to the bf16 states. Forks: leave the tested family out, AUROC at k=6 with family interval, frozen
     cut-off (score 0) balanced accuracy. New scenarios (classifier on all MAIN): plain / implied AUROC. Bar swap:
     rows moved the right way, of 48. Each beside the same number on the 4-bit read.
  2. Row-by-row cosine between the two reads, per saved layer, on the forks: median, 5th percentile, minimum; and the
     median norm ratio (bf16 / 4-bit).
  3. THE USUAL ROUTE: bf16 12B mapped onto the 4-bit 12B by the rigid rotation on the Alpaca anchors (k=256), then
     the classifier: the same R1 machinery as tell_real.py (M1, M2, random rotations, shuffled labels).
Usage: python -X utf8 tell_bf16_12b.py   (BF16_DIR = the unpacked bundle folder; N_NULL default 200)
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import P  # noqa: E402
import csv
import json

import numpy as np

import tell_transfer as T  # noqa: E402
import tell_gate as G  # noqa: E402
import tell_real as R  # noqa: E402

BF = os.environ.get("BF16_DIR", "E:/TideMarkOS/transfer/qualia_platos_tell_gemma12b_bf16_20261210/unpacked")
R12 = P("r12")
RUN = {"forks": "20261208_212102_run_plato_forks", "ns": "20261209_090009_run_plato_scenarios2",
       "bs": "20261209_093135_run_plato_barswap", "alp": "20261208_212734_run_plato_anchors"}
BUNDLE = {"forks": "forks_12b_bf16", "ns": "scenarios2_12b_bf16", "bs": "barswap_12b_bf16",
          "alp": "anchors_alpaca_12b_bf16", "main": "main_12b_bf16"}
L = ["27", "31", "35", "39"]
ALL = [str(n) for n in range(3, 48, 4)] + ["norm"]


def q4(name, layers):
    d = os.path.join(R12, RUN[name])
    man = json.load(open(os.path.join(d, "manifest.json"), encoding="utf-8"))
    keys = [it["k"] for it in man["items"]]
    out = []
    for l in layers:
        f = "norm.f32" if l == "norm" else f"layer_{l}.f32"
        out.append(np.fromfile(os.path.join(d, f), dtype="<f4").reshape(len(keys), man["n_embd"]).astype(np.float64))
    return keys, out


def bf(name, layers):
    d = os.path.join(BF, BUNDLE[name])
    keys = [json.loads(l)["key"] for l in open(os.path.join(d, "keys.jsonl"), encoding="utf-8")]
    out = [np.load(os.path.join(d, "norm.npy" if l == "norm" else f"layer_{int(l):02d}.npy")).astype(np.float64)
           for l in layers]
    return keys, out


def order(keys_from, X, keys_to):
    pos = {k: i for i, k in enumerate(keys_from)}
    idx = [pos[k] for k in keys_to]
    return [x[idx] for x in X]


def bacc(y, s):
    p = s > 0
    return 0.5 * (np.mean(p[y == 1]) + np.mean(~p[y == 0]))


def main():
    rng = np.random.default_rng(20261209)
    info = {x["item_id"]: x for x in map(json.loads, open(P("forks"), encoding="utf-8"))}
    meta = {r["key"]: r for r in csv.DictReader(open(P("ns_key"), encoding="utf-8"), delimiter="\t")}
    bsm = list(csv.DictReader(open(P("bs_key"), encoding="utf-8"), delimiter="\t"))
    Xm, ym, fm = G.main_states(L)

    kq, Fq = q4("forks", L)
    kb, Fb = bf("forks", L)
    Fb = order(kb, Fb, kq)
    y = np.array([1 if info[k]["arm"] == "twin_a" else 0 for k in kq])
    fam = np.array([info[k]["pair_id"] for k in kq])
    kk = np.array([info[k]["k"] for k in kq])
    m6 = kk == 6
    print(f"forks {len(kq)} (bf16 keys matched {len(kb)}); MAIN rows {len(ym)}")

    print("\n1. NO MAP: frozen 4-bit classifier on each read")
    sq, sb = np.full(len(y), np.nan), np.full(len(y), np.nan)
    for f in sorted(set(fam)):
        c = T.BandClassifier().fit([X[fm != f] for X in Xm], ym[fm != f])
        te = fam == f
        sq[te] = c.score([X[te] for X in Fq])
        sb[te] = c.score([X[te] for X in Fb])
    for nm, s in (("4-bit", sq), ("bf16 ", sb)):
        lo, hi = T.boot_ci(y[m6], s[m6], rng, fam=fam[m6])
        print(f"  forks k=6 {nm}: AUROC {T.auc(y[m6], s[m6]):.3f} [{lo:.3f}, {hi:.3f}]; frozen cut-off bAcc "
              f"{bacc(y[m6], s[m6]):.3f}; all k AUROC {T.auc(y, s):.3f}")
    print(f"  forks: score correlation between reads {np.corrcoef(sq, sb)[0, 1]:.4f}; same side of the cut-off "
          f"{np.mean((sq > 0) == (sb > 0)):.3f}")
    clf = T.BandClassifier().fit(Xm, ym)
    kn, Nq = q4("ns", L)
    kbn, Nb = bf("ns", L)
    Nb = order(kbn, Nb, kn)
    yn = np.array([1 if meta[k]["status"] == "resolved" else 0 for k in kn])
    des = np.array([meta[k]["design"] for k in kn])
    snq, snb = clf.score(Nq), clf.score(Nb)
    for dz in ("plain", "implied"):
        m = des == dz
        print(f"  NS {dz:7s}: 4-bit AUROC {T.auc(yn[m], snq[m]):.3f}, bf16 {T.auc(yn[m], snb[m]):.3f}; "
              f"bAcc 4-bit {bacc(yn[m], snq[m]):.3f}, bf16 {bacc(yn[m], snb[m]):.3f}")
    ks, Sq = q4("bs", L)
    kbs, Sb = bf("bs", L)
    Sb = order(kbs, Sb, ks)
    for nm, sbs, sn in (("4-bit", clf.score(Sq), snq), ("bf16 ", clf.score(Sb), snb)):
        a, n = dict(zip(ks, sbs)), dict(zip(kn, sn))
        mv = sum((a[r["key"]] - n[r["source_key"]]) * (-1 if r["variant"] == "tighten" else 1) > 0 for r in bsm)
        print(f"  bar swap {nm}: moved the right way {mv}/{len(bsm)}")

    print("\n2. ROW-BY-ROW: cosine between the two reads on the forks, per layer (block N output; norm = final norm)")
    _, Aq = q4("forks", ALL)
    _, Ab = bf("forks", ALL)
    Ab = order(kb, Ab, kq)
    for l, a, b in zip(ALL, Aq, Ab):
        c = np.sum(a * b, 1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
        r = np.linalg.norm(b, axis=1) / np.linalg.norm(a, axis=1)
        print(f"  {l:>4}: cosine median {np.median(c):.4f}, 5th pct {np.percentile(c, 5):.4f}, min {c.min():.4f}; "
              f"norm ratio median {np.median(r):.3f}")

    print("\n3. THE USUAL ROUTE: bf16 12B mapped onto the 4-bit 12B (Alpaca anchors, k=256), as an R1 row")
    ka, Aaq = q4("alp", L)
    kba, Aab = bf("alp", L)
    Aab = order(kba, Aab, ka)
    gem = np.array(["gemma" in info[k]["short_model"] for k in kq])
    fc = T.fit_check(Aab, Aaq)
    print("FIT CHECK (held-out 20% of anchors): " + "; ".join(
        f"L{l} {c['cos_heldout']:.3f} (null max {c['null_max']:.3f})" for l, c in zip(L, fc)))
    D = dict(src_train=Xm, src_train_y=ym, src_train_fam=fm, src_fork=Fq, tgt_fork=Fb, fork_y=y, fork_fam=fam,
             fork_k=kk, src_anchor=Aaq, tgt_anchor=Aab, fork_writer_gemma=gem,
             refit_boot_n=int(os.environ.get("REFIT_N", "10")))
    T.run(D, k=T.K_PRIMARY, n_null=int(os.environ.get("N_NULL", "200")), quiet=False)


if __name__ == "__main__":
    main()
