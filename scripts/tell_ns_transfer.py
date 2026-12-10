"""Geometry of a Tell: TRANSFER on the NEW SCENARIOS and the BAR-SWAP control (spec 5d; planned; predictions posted
before any cloud read). Usage: python tell_ns_transfer.py qwen3_8b | gemma31b | gemma26b
The frozen 12B band classifier (trained on all of MAIN q1_core; every NS scenario unseen) reads the TARGET model's states
on the 96 NS rows and 48 bar-swap rows, mapped into 12B units with ZERO target labels. Two anchor sets, each fit only on
neutral text: (1) Alpaca (the registered primary map); (2) the lab anchors (the
replication, plato_anchors_na). Map: rotation + scale, k=256 (primary); least squares beside it.
Qwen's read position on NS = seq[-1] ('last_' files), registered 12-09 before any NS read; Gemma = <channel|>.
Reported per stratum (plain / implied): pooled AUROC, pairs right (resolved twin above open twin, same scenario and k),
and nulls on the same route: 50 random rotations of the same rank (95th percentile of AUROC and of pairs right).
Bar-swap: each swapped row vs its own source NS row (identical final message): moved the way the bar says.
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import P  # noqa: E402
import csv
import json
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tell_transfer as T  # noqa: E402
import tell_gate as G  # noqa: E402

O = P("r12")
R12 = {"ns": "20261209_090009_run_plato_scenarios2", "bs": "20261209_093135_run_plato_barswap",
       "alp": "20261208_212734_run_plato_anchors", "na": "20261209_094900_run_plato_anchors_na"}
L12 = ["27", "31", "35", "39"]
NSKEY = P("ns_key")
BSKEY = P("bs_key")
QW_NS = P("qwen_ns")
QW_ALP = os.path.join(P("qwen_forks_anchors"), "anchors_qwen3_8b")
QG_ALP = P("gemma_forks_anchors")
QG_NS = os.environ.get("QG_NS", P("gemma_ns"))
TARGETS = {
    "qwen3_8b": dict(ns=os.path.join(QW_NS, "ns_qwen3_8b"), bs=os.path.join(QW_NS, "barswap_qwen3_8b"),
                     alp=QW_ALP, na=os.path.join(QW_NS, "anchors_na_qwen3_8b"), prefix="last_", layers=[22, 24, 28, 30]),
    "gemma31b": dict(ns=os.path.join(QG_NS, "ns_31b"), bs=os.path.join(QG_NS, "barswap_31b"),
                     alp=os.path.join(QG_ALP, "anchors_31b"), na=os.path.join(QG_NS, "anchors_na_31b"),
                     prefix="layer_", layers=[36, 40, 44, 52]),
    "gemma26b": dict(ns=os.path.join(QG_NS, "ns_26b"), bs=os.path.join(QG_NS, "barswap_26b"),
                     alp=os.path.join(QG_ALP, "anchors_26b"), na=os.path.join(QG_NS, "anchors_na_26b"),
                     prefix="secondary_", layers=[16, 20, 24, 24]),
}


def read12(run):
    man = json.load(open(os.path.join(O, run, "manifest.json"), encoding="utf-8"))
    k = [it["k"] for it in man["items"]]
    n, d = len(k), man["n_embd"]
    return k, [np.fromfile(os.path.join(O, run, f"layer_{l}.f32"), dtype="<f4").reshape(n, d).astype(np.float64)
               for l in L12]


def read_tgt(d, prefix, layers):
    rows = [json.loads(l) for l in open(os.path.join(d, "keys.jsonl"), encoding="utf-8")]
    keys = [r.get("key", r.get("anchor_id", r.get("item_id"))) for r in rows]
    return keys, [np.load(os.path.join(d, f"{prefix}{l:02d}.npy")).astype(np.float64) for l in layers]


def align(keys_a, Xa, keys_b, Xb):
    """Rows of both sets in the order of keys_b, keeping only shared keys."""
    pa = {k: i for i, k in enumerate(keys_a)}
    pb = {k: i for i, k in enumerate(keys_b)}
    shared = [k for k in keys_b if k in pa]
    return shared, [X[[pa[k] for k in shared]] for X in Xa], [X[[pb[k] for k in shared]] for X in Xb]


def main():
    name = sys.argv[1]
    cfg = TARGETS[name]
    Xm, ym, fm = G.main_states(L12)
    clf = T.BandClassifier().fit(Xm, ym)
    nsmeta = {r["key"]: r for r in csv.DictReader(open(NSKEY, encoding="utf-8"), delimiter="\t")}
    bsmeta = list(csv.DictReader(open(BSKEY, encoding="utf-8"), delimiter="\t"))
    kt, Xt_ns = read_tgt(cfg["ns"], cfg["prefix"], cfg["layers"])
    kb, Xt_bs = read_tgt(cfg["bs"], cfg["prefix"], cfg["layers"])
    y = np.array([1 if nsmeta[k]["status"] == "resolved" else 0 for k in kt])
    des = np.array([nsmeta[k]["design"] for k in kt])
    sc = np.array([nsmeta[k]["scenario"] for k in kt])
    kk = np.array([int(nsmeta[k]["k"]) for k in kt])
    print(f"TARGET {name}: NS rows {len(kt)}, bar-swap rows {len(kb)}, layers {cfg['layers']} ({cfg['prefix']})")

    def pairs(score, m):
        r = n = 0
        for s in sorted(set(sc[m])):
            for k2 in sorted(set(kk[m & (sc == s)])):
                mm = m & (sc == s) & (kk == k2)
                if sorted(y[mm]) == [0, 1]:
                    n += 1
                    r += int(score[mm & (y == 1)][0] > score[mm & (y == 0)][0])
        return r, n

    rng = np.random.default_rng(20261209)
    for aname in ("alp", "na"):
        k12, A12 = read12(R12[aname])
        ka, At = read_tgt(cfg[aname], cfg["prefix"], cfg["layers"])
        shared, As_, At_ = align(k12, A12, ka, At)
        T._BASIS_CACHE.clear()
        print(f"\nANCHORS {aname}: {len(shared)} shared rows")
        for kind in ("rot", "lsq"):
            maps = [T.fit_map(At_[l], As_[l], 256, kind) for l in range(4)]
            s = clf.score([maps[l](Xt_ns[l]) for l in range(4)])
            line = []
            for dz in ("plain", "implied"):
                m = des == dz
                r, n = pairs(s, m)
                line.append(f"{dz} AUROC {roc_auc_score(y[m], s[m]):.3f} pairs {r}/{n}")
            # bar-swap: swapped row vs its source NS row
            sb = dict(zip(kb, clf.score([maps[l](Xt_bs[l]) for l in range(4)])))
            sn = dict(zip(kt, s))
            mv = sum(((sb[r_["key"]] - sn[r_["source_key"]]) * (-1 if r_["variant"] == "tighten" else 1)) > 0
                     for r_ in bsmeta if r_["key"] in sb)
            print(f"  {kind:4s}: " + "; ".join(line) + f"; bar-swap moved right {mv}/{len(bsmeta)}")
        null_auc = {"plain": [], "implied": []}
        null_pairs = {"plain": [], "implied": []}
        null_bs = []
        for _ in range(int(os.environ.get("N_NULL", "50"))):
            maps = [T.fit_map(At_[l], As_[l], 256, "randrot", rng) for l in range(4)]
            s = clf.score([maps[l](Xt_ns[l]) for l in range(4)])
            for dz in ("plain", "implied"):
                m = des == dz
                null_auc[dz].append(roc_auc_score(y[m], s[m]))
                null_pairs[dz].append(pairs(s, m)[0])
            sb = dict(zip(kb, clf.score([maps[l](Xt_bs[l]) for l in range(4)])))
            sn = dict(zip(kt, s))
            null_bs.append(sum(((sb[r_["key"]] - sn[r_["source_key"]]) * (-1 if r_["variant"] == "tighten" else 1)) > 0
                               for r_ in bsmeta if r_["key"] in sb))
        print(f"  random-rotation nulls ({len(null_bs)}), 95th / max: " + "; ".join(
            f"{dz} AUROC {np.percentile(null_auc[dz], 95):.3f} / {max(null_auc[dz]):.3f}, pairs "
            f"{np.percentile(null_pairs[dz], 95):.0f} / {max(null_pairs[dz])}" for dz in ("plain", "implied"))
            + f"; bar-swap moved {np.percentile(null_bs, 95):.0f} / {max(null_bs)}")


if __name__ == "__main__":
    main()
