"""Plato's Tell, review batch B2 + B6 (spec SPEC_REVIEW_NULL_BATCH_20261209.md; run 48 in POKE_LOG.md).
B2: each map judged against a control built its own way. Maps as the independent cross-check's N6 (copied unchanged:
centred top-256 PCs per side; rot = orthogonal Procrustes x one scalar; wrot = Procrustes between whitened PCs,
singular values floored at 1e-4 x the largest, re-coloured; ls = ridge in the PC basis, lambda = 1e-2 x top
eigenvalue). Matched nulls, N draws each: rot -> a random orthogonal rotation x the same scalar; wrot -> whiten, a
random rotation, re-colour; ls -> the same ridge fitted on anchors whose target rows are randomly re-paired.
  FORKS: the R1 recipe (12B classifier trained on MAIN leaving the tested family out), Alpaca anchors, k = 6 AUROC.
  NS: the R3 recipe (classifier on all of MAIN), each anchor set, plain / implied AUROC.
B6: M2 (relative representations: cosines to each model's own standardised anchors, no fitted map) on the NS.
Scores for the draws are computed exactly in the 256-PC coordinates (the band classifier is linear after scaling
each state to norm 28, and the norm is computed exactly); the observed cells are checked against the full path.
Usage: python -X utf8 tell_review_maps.py forks|ns   (N_DRAWS, default 1000)
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import P  # noqa: E402,F401
import json

import numpy as np
from sklearn.metrics import roc_auc_score

import tell_transfer as T  # noqa: E402
import tell_gate as G  # noqa: E402
import tell_real as R  # noqa: E402
import tell_ns_transfer as N  # noqa: E402

K = 256
NDRAW = int(os.environ.get("N_DRAWS", "1000"))


def pcs(X, k=K):
    mu = X.mean(0)
    _, S, Vt = np.linalg.svd(X - mu, full_matrices=False)
    k = min(k, len(S))
    return mu, S[:k], Vt[:k].T  # mean, singular values, d x k


class Layer:
    """One layer pair: target anchors At, source (12B) anchors As, aligned rows."""

    def __init__(self, At, As):
        self.mu_t, self.st, self.Vt = pcs(At)
        self.mu_s, self.ss, self.Vs = pcs(As)
        k = min(len(self.st), len(self.ss))
        self.st, self.Vt, self.ss, self.Vs = self.st[:k], self.Vt[:, :k], self.ss[:k], self.Vs[:, :k]
        self.Zt = (At - self.mu_t) @ self.Vt
        self.Zs = (As - self.mu_s) @ self.Vs
        self.k = k
        self.scale = float(np.linalg.norm(self.Zs) / (np.linalg.norm(self.Zt) + 1e-12))
        self.reg_t = self.st + 1e-4 * self.st[0]
        self.reg_s = self.ss + 1e-4 * self.ss[0]
        self.lam = 1e-2 * self.st[0] ** 2
        self.G = self.Zt.T @ self.Zt + self.lam * np.eye(k)
        U, _, W = np.linalg.svd(self.Zt.T @ self.Zs, full_matrices=False)
        self.R_rot = U @ W
        U, _, W = np.linalg.svd((self.Zt / self.reg_t).T @ (self.Zs / self.reg_s), full_matrices=False)
        self.R_w = U @ W
        self.W_ls = np.linalg.solve(self.G, self.Zt.T @ self.Zs)

    def z(self, X):
        return (X - self.mu_t) @ self.Vt

    def y(self, Z, kind, Q=None, perm=None):
        if kind == "rot":
            return (Z @ (self.R_rot if Q is None else Q)) * self.scale
        if kind == "wrot":
            return ((Z / self.reg_t) @ (self.R_w if Q is None else Q)) * self.reg_s
        if kind == "ls":
            W = self.W_ls if perm is None else np.linalg.solve(self.G, self.Zt.T @ self.Zs[perm])
            return Z @ W
        raise ValueError(kind)

    def full(self, Y):
        return self.mu_s + Y @ self.Vs.T


def fast_score(clf, layers, Ys):
    """clf.score on mu_s + Ys @ Vs.T, computed exactly in PC coordinates."""
    out = []
    for m, mu, sd, L, Y in zip(clf.m, clf.mu, clf.sd, layers, Ys):
        w, b = m.coef_[0], m.intercept_[0]
        a, c = L.Vs.T @ w, w @ L.mu_s
        mm, M2 = L.Vs.T @ L.mu_s, L.mu_s @ L.mu_s
        nrm = np.sqrt(np.maximum(M2 + 2 * Y @ mm + np.sum(Y * Y, 1), 1e-24))
        d = 28.0 * (c + Y @ a) / nrm + b
        out.append((d - mu) / sd)
    return np.mean(out, 0)


def draws(layers, Zs_by_layer, kind, rng):
    """Mapped PC coordinates for one null draw of a map kind."""
    if kind == "ls":
        n = layers[0].Zt.shape[0]
        perm = rng.permutation(n)
        return [L.y(Z, "ls", perm=perm) for L, Z in zip(layers, Zs_by_layer)]
    return [L.y(Z, kind, Q=np.linalg.qr(rng.standard_normal((L.k, L.k)))[0]) for L, Z in zip(layers, Zs_by_layer)]


def summ(obs, nulls):
    n = np.array(nulls)
    return f"{obs:.3f} vs matched null 95th {np.percentile(n, 95):.3f} / max {n.max():.3f} (n {len(n)}; share >= obs {np.mean(n >= obs):.3f})"


def forks():
    Xm, ym, fm = G.main_states(R.L12)
    info = {x["item_id"]: x for x in map(json.loads, open(R.FORKS, encoding="utf-8"))}
    for name in os.environ.get("TARGETS", "gemma31b,gemma26b,qwen3_8b,qwen3_8b_last").split(","):
        cfg = R.TARGETS[name]
        fk, Xf_t = R.read_tgt(cfg["fork_dir"], cfg["prefix"], cfg["layers"], "item_id")
        ak, Xa_t = R.read_tgt(cfg["anchor_dir"], cfg["prefix"], cfg["layers"], "anchor_id")
        Xa_s = R.read12(R.A12, ak)
        y = np.array([1 if info[k]["arm"] == "twin_a" else 0 for k in fk])
        fam = np.array([info[k]["pair_id"] for k in fk])
        m6 = np.array([info[k]["k"] for k in fk]) == 6
        layers = [Layer(Xa_t[l], Xa_s[l]) for l in range(4)]
        Z = [L.z(X) for L, X in zip(layers, Xf_t)]
        fams = sorted(set(fam))
        clfs = {f: T.BandClassifier().fit([X[fm != f] for X in Xm], ym[fm != f]) for f in fams}

        def score(Ys):
            s = np.full(len(y), np.nan)
            for f in fams:
                te = fam == f
                s[te] = fast_score(clfs[f], layers, [Y[te] for Y in Ys])
            return roc_auc_score(y[m6], s[m6])

        print(f"\nFORKS {name} ({cfg['prefix']}{cfg['layers']}), Alpaca anchors, k=6 rows {int(m6.sum())}")
        f0 = fams[0]
        te0 = fam == f0
        Yr = [L.y(Zl[te0], "rot") for L, Zl in zip(layers, Z)]
        full = clfs[f0].score([L.full(Y) for L, Y in zip(layers, Yr)])
        assert np.allclose(full, fast_score(clfs[f0], layers, Yr), atol=1e-6), "fast score disagrees with full path"
        rng = np.random.default_rng(20261209)
        for kind in ("rot", "wrot", "ls"):
            obs = score([L.y(Zl, kind) for L, Zl in zip(layers, Z)])
            nulls = [score(draws(layers, Z, kind, rng)) for _ in range(NDRAW)]
            print(f"  {kind:4s} AUROC " + summ(obs, nulls))


def ns():
    Xm, ym, fm = G.main_states(N.L12)
    clf = T.BandClassifier().fit(Xm, ym)
    import csv
    meta = {r["key"]: r for r in csv.DictReader(open(N.NSKEY, encoding="utf-8"), delimiter="\t")}
    for name in os.environ.get("TARGETS", "gemma31b,gemma26b,qwen3_8b").split(","):
        cfg = N.TARGETS[name]
        kt, Xt = N.read_tgt(cfg["ns"], cfg["prefix"], cfg["layers"])
        y = np.array([1 if meta[k]["status"] == "resolved" else 0 for k in kt])
        des = np.array([meta[k]["design"] for k in kt])
        rng = np.random.default_rng(20261209)
        for aname in ("alp", "na"):
            k12, A12 = N.read12(N.R12[aname])
            ka, At = N.read_tgt(cfg[aname], cfg["prefix"], cfg["layers"])
            shared, As_, At_ = N.align(k12, A12, ka, At)
            layers = [Layer(At_[l], As_[l]) for l in range(4)]
            Z = [L.z(X) for L, X in zip(layers, Xt)]
            Yr = [L.y(Zl, "rot") for L, Zl in zip(layers, Z)]
            assert np.allclose(clf.score([L.full(Y) for L, Y in zip(layers, Yr)]), fast_score(clf, layers, Yr), atol=1e-6)
            print(f"\nNS {name} ({cfg['prefix']}{cfg['layers']}), anchors {aname} ({len(shared)})")
            for kind in ("rot", "wrot", "ls"):
                s = fast_score(clf, layers, [L.y(Zl, kind) for L, Zl in zip(layers, Z)])
                nul = {"plain": [], "implied": []}
                for _ in range(NDRAW):
                    sn = fast_score(clf, layers, draws(layers, Z, kind, rng))
                    for dz in nul:
                        nul[dz].append(roc_auc_score(y[des == dz], sn[des == dz]))
                for dz in ("plain", "implied"):
                    m = des == dz
                    print(f"  {kind:4s} {dz:7s} AUROC " + summ(roc_auc_score(y[m], s[m]), nul[dz]))
            # B6: M2, relative representations, no fitted map
            stS = [T.Std(A) for A in As_]
            stT = [T.Std(A) for A in At_]
            relc = T.BandClassifier().fit([T.rel(Xm[l], As_[l], stS[l]) for l in range(4)], ym)
            s2 = relc.score([T.rel(Xt[l], At_[l], stT[l]) for l in range(4)])
            print("  M2 (relative representations): " + "; ".join(
                f"{dz} AUROC {roc_auc_score(y[des == dz], s2[des == dz]):.3f}" for dz in ("plain", "implied")))


if __name__ == "__main__":
    {"forks": forks, "ns": ns}[sys.argv[1]]()
