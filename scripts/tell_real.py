"""Geometry of a Tell, REAL transfer run (spec sec 5; planned). Usage: python tell_real.py qwen3_8b | gemma31b | gemma26b
Reading only. Prints the fit check, tell_share, and the full method table (tell_transfer.run).

Source = the bare 12B (the engine's reader: run_plato_forks, run_plato_anchors; MAIN training from tell_gate.main_states).
Layer pairing by relative depth, fixed 12-09 before any score: nearest saved target layer (transformers index, after
block i), ties to the deeper layer. 12B reader 27/31/35/39 = hs 28/32/36/40 of 48 (58/67/75/83%).
  qwen3_8b (36 layers; primary read think_close): 21/24/27/30 -> 22/24/28/30 (21 and 27 are ties, taken deeper)
  gemma31b (60 layers, every 4th saved): 35/40/45/50 -> 36/40/44/52 (50 is a tie between 48 and 52, taken deeper)
  gemma26b (30 layers, every 4th + 30): 17.5/20/22.5/25 -> 16/20/24/24
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import P  # noqa: E402
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tell_transfer as T  # noqa: E402
import tell_gate as G  # noqa: E402

F12 = os.path.join(P("r12"), "20261208_212102_run_plato_forks")
A12 = os.path.join(P("r12"), "20261208_212734_run_plato_anchors")
L12 = ["27", "31", "35", "39"]
FORKS = P("forks")
QW = P("qwen_forks_anchors")
QG = P("gemma_forks_anchors")
TARGETS = {
    "qwen3_8b": dict(fork_dir=os.path.join(QW, "forks_qwen3_8b"), anchor_dir=os.path.join(QW, "anchors_qwen3_8b"),
                     prefix="think_close_", layers=[22, 24, 28, 30]),
    "qwen3_8b_last": dict(fork_dir=os.path.join(QW, "forks_qwen3_8b"), anchor_dir=os.path.join(QW, "anchors_qwen3_8b"),
                          prefix="last_", layers=[22, 24, 28, 30]),  # seq[-1], the NS read point (review batch B3)
    "gemma31b": dict(fork_dir=os.path.join(QG, "forks_31b"), anchor_dir=os.path.join(QG, "anchors_31b"),
                     prefix="layer_", layers=[36, 40, 44, 52]),
    "gemma26b": dict(fork_dir=os.path.join(QG, "forks_26b"), anchor_dir=os.path.join(QG, "anchors_26b"),
                     prefix="secondary_", layers=[16, 20, 24, 24]),
}


def read12(run, keys_wanted):
    man = json.load(open(os.path.join(run, "manifest.json"), encoding="utf-8"))
    k = [it["k"] for it in man["items"]]
    n, d = len(k), man["n_embd"]
    pos = {x: i for i, x in enumerate(k)}
    idx = [pos[x] for x in keys_wanted]
    return [np.fromfile(os.path.join(run, f"layer_{l}.f32"), dtype="<f4").reshape(n, d).astype(np.float64)[idx]
            for l in L12]


def read_tgt(d, prefix, layers, keyfield):
    keys = [json.loads(l)[keyfield] for l in open(os.path.join(d, "keys.jsonl"), encoding="utf-8")]
    X = [np.load(os.path.join(d, f"{prefix}{l:02d}.npy")).astype(np.float64) for l in layers]
    return keys, X


def main():
    name = sys.argv[1]
    cfg = TARGETS[name]
    fk, Xf_t = read_tgt(cfg["fork_dir"], cfg["prefix"], cfg["layers"], "item_id")
    ak, Xa_t = read_tgt(cfg["anchor_dir"], cfg["prefix"], cfg["layers"], "anchor_id")
    Xf_s = read12(F12, fk)
    Xa_s = read12(A12, ak)
    info = {x["item_id"]: x for x in map(json.loads, open(FORKS, encoding="utf-8"))}
    y = np.array([1 if info[k]["arm"] == "twin_a" else 0 for k in fk])
    fam = np.array([info[k]["pair_id"] for k in fk])
    kk = np.array([info[k]["k"] for k in fk])
    gem = np.array(["gemma" in info[k]["short_model"] for k in fk])
    Xm, ym, fm = G.main_states(L12)
    print(f"TARGET {name}: forks {len(fk)}, anchors {len(ak)}; target layers {cfg['layers']} <- 12B reader {L12}; "
          f"widths 12B {Xf_s[0].shape[1]}, target {Xf_t[0].shape[1]}")
    fc = T.fit_check(Xa_t, Xa_s)
    print("FIT CHECK (held-out 20% of anchors, cosine mapped-target vs 12B): "
          + "; ".join(f"L{l} {c['cos_heldout']:.3f} (null mean {c['null_mean']:+.3f}, max {c['null_max']:.3f})"
                      for l, c in zip(cfg["layers"], fc)))
    clf_all = T.BandClassifier().fit(Xm, ym)
    ts = T.tell_share(clf_all, Xa_s)
    print("TELL SHARE (12B classifier weight inside top-k 12B anchor PCs): "
          + "; ".join(f"L{l} " + ", ".join(f"k{k} {v:.2f}" for k, v in s.items()) for l, s in zip(L12, ts["per_layer"])))
    D = dict(src_train=Xm, src_train_y=ym, src_train_fam=fm, src_fork=Xf_s, tgt_fork=Xf_t, fork_y=y, fork_fam=fam,
             fork_k=kk, src_anchor=Xa_s, tgt_anchor=Xa_t, fork_writer_gemma=gem,
             refit_boot_n=int(os.environ.get("REFIT_N", "40")))
    T.run(D, k=T.K_PRIMARY, n_null=int(os.environ.get("N_NULL", "100")), quiet=False)


if __name__ == "__main__":
    main()
