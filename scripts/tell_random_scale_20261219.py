"""Plato's Tell: the same random rotations scored with both scales (SPEC_TELL_RANDOM_SCALE_20261219.md). HB, 2026-12-19.

python tell_random_scale_20261219.py planted            made-up data only
python tell_random_scale_20261219.py r1 gemma31b        (gemma26b, qwen3_8b, qwen3_8b_last)
python tell_random_scale_20261219.py r3 gemma31b        (gemma26b, qwen3_8b)
Prints the cells and saves every per-draw AUROC to out_random_scale/. Leaves nothing out: it prints the rows used of those read.
"""
import csv
import hashlib
import json
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
KEY = os.path.join(os.path.dirname(HERE), "plato_key_20261208")
sys.path.insert(0, KEY)
import tell_gate as G  # noqa: E402
import tell_transfer as T  # noqa: E402

K = 256
N = int(os.environ.get("N_NULL", "1000"))
OUT = os.path.join(HERE, "out_random_scale")
L12 = ["27", "31", "35", "39"]


class Layer:
    """One layer pair: both bases, the fitted rotation, and the two scales, exactly as in tell_transfer.fit_map."""

    def __init__(self, At, As):
        self.st, Zt, Vt = T._basis(At)
        self.ss, Zs, Vs = T._basis(As)
        k = min(K, Zt.shape[0] - 1, Zt.shape[1], Zs.shape[1])
        self.Vt, self.Vs = Vt[:k], Vs[:k]
        Pt, Ps = Zt @ self.Vt.T, Zs @ self.Vs.T
        U, S, W = np.linalg.svd(Pt.T @ Ps)
        self.k, self.R = k, U @ W
        self.fit = S.sum() / (Pt ** 2).sum()
        self.ratio = np.linalg.norm(Ps) / np.linalg.norm(Pt)
        self.B = self.Vs * self.ss.sd                       # 256 components -> 12B units
        self.G = self.B @ self.B.T
        self.Bm, self.mm = self.B @ self.ss.mu, float(self.ss.mu @ self.ss.mu)

    def project(self, X):
        return self.st(X) @ self.Vt.T

    def values(self, P, rot, scale, m, mu, sd):
        """The classifier's standardised decision value for rows P after P @ rot * scale, without building the full states."""
        Y = (P @ rot) * scale
        w = m.coef_[0]
        num = Y @ (self.B @ w) + float(self.ss.mu @ w)
        length = np.sqrt(np.maximum(((Y @ self.G) * Y).sum(1) + 2 * (Y @ self.Bm) + self.mm, 1e-24))
        return (28.0 * num / length + m.intercept_[0] - mu) / sd


def band(layers, Ps, rots, scales, clf):
    return np.mean([L.values(P, r, s, clf.m[i], clf.mu[i], clf.sd[i])
                    for i, (L, P, r, s) in enumerate(zip(layers, Ps, rots, scales))], axis=0)


def draw(rng, layers):
    return [np.linalg.qr(rng.standard_normal((L.k, L.k)))[0] for L in layers]


def gate_arithmetic(layers, At, As, Xt, clf, seed=1):
    """Gate 1: the short arithmetic against the original functions, real map and three random ones, both scales."""
    Ps = [L.project(X) for L, X in zip(layers, Xt)]
    worst = np.abs(band(layers, Ps, [L.R for L in layers], [L.fit for L in layers], clf)
                   - clf.score([T.fit_map(a, s, K, "rot")(X) for a, s, X in zip(At, As, Xt)])).max()
    r1, r2 = np.random.default_rng(seed), np.random.default_rng(seed)
    for _ in range(3):
        Q = draw(r1, layers)
        old = clf.score([T.fit_map(a, s, K, "randrot", r2)(X) for a, s, X in zip(At, As, Xt)])
        worst = max(worst, np.abs(band(layers, Ps, Q, [L.ratio for L in layers], clf) - old).max())
        full = clf.score([((L.project(X) @ q) * L.fit) @ L.Vs * L.ss.sd + L.ss.mu for L, q, X in zip(layers, Q, Xt)])
        worst = max(worst, np.abs(band(layers, Ps, Q, [L.fit for L in layers], clf) - full).max())
    print(f"  GATE 1 largest difference from the original functions: {worst:.2e} -> {'ok' if worst < 1e-6 else 'FAILED'}")
    if worst >= 1e-6:
        raise SystemExit("gate 1 failed; nothing below would count")


def cells(tag, layers, parts, ytrue, masks, rng):
    """parts: list of (row mask, classifier, projected rows). Every row is scored exactly once by one classifier."""
    n = len(ytrue)
    covered = sum(p[0].astype(int) for p in parts)
    assert (covered == 1).all(), "a row is scored twice or not at all"

    def score(rots, which):
        s = np.full(n, np.nan)
        for te, clf, Ps in parts:
            s[te] = band(layers, Ps, rots, [getattr(L, which) for L in layers], clf)
        assert np.isfinite(s).all()
        return s

    R = [L.R for L in layers]
    real = {w: score(R, w) for w in ("fit", "ratio")}
    null = {w: {c: np.empty(N) for c in masks} for w in ("fit", "ratio")}
    for j in range(N):
        Q = draw(rng, layers)
        for w in ("fit", "ratio"):
            s = score(Q, w)
            for c, m in masks.items():
                null[w][c][j] = roc_auc_score(ytrue[m], s[m])
    print("  fitted scale / norm ratio per layer: " + ", ".join(f"{L.fit / L.ratio:.3f}" for L in layers))
    for c, m in masks.items():
        a = {w: roc_auc_score(ytrue[m], real[w][m]) for w in real}
        row = {}
        for name, r, w in (("A as run", "fit", "ratio"), ("B both fitted", "fit", "fit"), ("C both norm ratio", "ratio", "ratio")):
            q = np.percentile(null[w][c], 95)
            row[name] = a[r] > q
            extra = f" (first 100 draws {np.percentile(null[w][c][:100], 95):.4f})" if name[0] == "A" else ""
            print(f"  {tag} {c:8s} {name:18s} real {a[r]:.4f} | random 95th {q:.4f} max {null[w][c].max():.4f}{extra} | "
                  f"random at or above real {int((null[w][c] >= a[r]).sum())}/{N} | rows {int(m.sum())} of {n}")
        print(f"  {tag} {c:8s} -> {'HOLDS' if row['B both fitted'] and row['C both norm ratio'] else 'DOES NOT HOLD'}")
    os.makedirs(OUT, exist_ok=True)
    np.savez(os.path.join(OUT, f"{tag.replace(' ', '_')}_n{N}.npz"), y=ytrue, real_fit=real["fit"], real_ratio=real["ratio"],
             **{f"mask_{c}": m for c, m in masks.items()},
             **{f"null_{w}_{c}": v for w in null for c, v in null[w].items()})


def r1(name):
    import tell_real as RR
    cfg = RR.TARGETS[name]
    fk, Xt = RR.read_tgt(cfg["fork_dir"], cfg["prefix"], cfg["layers"], "item_id")
    ak, At = RR.read_tgt(cfg["anchor_dir"], cfg["prefix"], cfg["layers"], "anchor_id")
    assert len(set(fk)) == len(fk) and len(set(ak)) == len(ak), "repeated ids"
    As = RR.read12(RR.A12, ak)
    info = {x["item_id"]: x for x in map(json.loads, open(RR.FORKS, encoding="utf-8"))}
    arms = {info[k]["arm"] for k in fk}
    y = np.array([1 if info[k]["arm"] == "twin_a" else 0 for k in fk])
    fam = np.array([info[k]["pair_id"] for k in fk])
    kk = np.array([info[k]["k"] for k in fk])
    print(f"R1 {name}: forks {len(fk)}, anchors {len(ak)}, arms {sorted(arms)}, families {len(set(fam))}")
    Xm, ym, fm = G.main_states(L12)
    layers = [Layer(a, s) for a, s in zip(At, As)]
    keep = kk == 6
    parts, first = [], True
    for f in sorted(set(fam)):
        clf = T.BandClassifier().fit([X[fm != f] for X in Xm], ym[fm != f])
        te = (fam == f)[keep]
        Xte = [X[keep][te] for X in Xt]
        if first:
            gate_arithmetic(layers, At, As, Xte, clf)
            first = False
        parts.append((te, clf, [L.project(X) for L, X in zip(layers, Xte)]))
    cells(f"R1 {name}", layers, parts, y[keep], {"k6": np.ones(int(keep.sum()), bool)}, np.random.default_rng(20261208))


def r3(name):
    import tell_ns_transfer as NS
    cfg = NS.TARGETS[name]
    Xm, ym, _ = G.main_states(L12)
    clf = T.BandClassifier().fit(Xm, ym)
    meta = {r["key"]: r for r in csv.DictReader(open(NS.NSKEY, encoding="utf-8"), delimiter="\t")}
    kt, Xt = NS.read_tgt(cfg["ns"], cfg["prefix"], cfg["layers"])
    assert len(set(kt)) == len(kt), "repeated ids"
    y = np.array([1 if meta[k]["status"] == "resolved" else 0 for k in kt])
    des = np.array([meta[k]["design"] for k in kt])
    rng = np.random.default_rng(20261209)                # one stream over both anchor sets, as in the original
    for an in ("alp", "na"):
        k12, A12 = NS.read12(NS.R12[an])
        ka, At = NS.read_tgt(cfg[an], cfg["prefix"], cfg["layers"])
        shared, As_, At_ = NS.align(k12, A12, ka, At)
        T._BASIS_CACHE.clear()
        print(f"R3 {name} {an}: rows {len(kt)}, anchors shared {len(shared)} of {len(k12)} and {len(ka)}")
        layers = [Layer(a, s) for a, s in zip(At_, As_)]
        gate_arithmetic(layers, At_, As_, Xt, clf)
        cells(f"R3 {name} {an}", layers, [(np.ones(len(y), bool), clf, [L.project(X) for L, X in zip(layers, Xt)])], y,
              {d: des == d for d in ("plain", "implied")}, rng)


def planted():
    """Made-up states: in one target the signal is carried by the anchors' shared structure, in the other it isn't there."""
    r = np.random.default_rng(7)
    d, h = 60, 12
    load = [r.standard_normal((h, d)) for _ in range(4)]
    load_t = [r.standard_normal((h, d)) for _ in range(4)]
    y = np.tile([0, 1], 100)

    def states(z, W):
        return [z @ w + 0.3 * r.standard_normal((len(z), w.shape[1])) + 2.0 for w in W]
    za = r.standard_normal((600, h))
    As, At = states(za, load), states(za, load_t)
    zs = r.standard_normal((200, h))
    zs[:, 0] += 3.0 * y
    clf = T.BandClassifier().fit(states(zs, load), y)
    for name, shift, want in (("works", 3.0, True), ("cannot work", 0.0, False)):
        zt = r.standard_normal((200, h))
        zt[:, 0] += shift * y
        Xt = states(zt, load_t)
        T._BASIS_CACHE.clear()
        layers = [Layer(a, s) for a, s in zip(At, As)]
        gate_arithmetic(layers, At, As, Xt, clf)
        print(f"PLANTED, {name}: expected {'HOLDS' if want else 'DOES NOT HOLD'}")
        cells(f"planted {name}", layers, [(np.ones(200, bool), clf, [L.project(X) for L, X in zip(layers, Xt)])], y,
              {"all": np.ones(200, bool)}, np.random.default_rng(3))


if __name__ == "__main__":
    print(f"script {hashlib.sha256(open(os.path.abspath(__file__), 'rb').read()).hexdigest()[:16]} | draws {N}")
    planted() if sys.argv[1] == "planted" else {"r1": r1, "r3": r3}[sys.argv[1]](sys.argv[2])
