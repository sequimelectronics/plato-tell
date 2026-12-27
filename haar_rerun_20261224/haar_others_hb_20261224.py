"""The three remaining random-rotation families behind Tell 3.44, rerun with SIGN-FIXED (exactly Haar) draws. HB lab,
2026-12-24. Same method as haar_all_cells_hb_20261224.py: the producing code is IMPORTED unchanged; the OLD arm must
reproduce its published log first (MATCH); the NEW arm patches only np.linalg.qr in-process to return (Q*s, s*R) with
s = sign(diag(R)) (s = 1 where 0); same seeds, same draw order. Each run writes its own log (refuses to overwrite).

FAMILIES AND PRODUCERS (found 12-24; read-only):
 (a) Appendix B "max of 20" (0.750 / 0.698 / 0.725; and l.729 "max of 20 draws 0.633"): Vernier's
     <REPO>/vernier/vernier_tell_fast_headlines.py (sha cf974495afb4fa4f), log vernier_tell_fast_headlines_20261209.txt
     (7a1bc48366c28f1d); ledger vernier-tell-poke18-fast-headlines (0.7495 / 0.6976 / 0.7246) and poke19 (0.633).
     Reproduced here by calling its own FastBasis / fit_map_b / score_maps for the FIRST rng use in eval_fast only:
     rng = default_rng(20261209) per view, 20 random-rotation draws (one per layer, in layer order), k = 6 AUROC.
     The later draws in eval_fast (10 mismatch permutations) come after and cannot change these. Views: qwen3_8b
     think_close, qwen3_8b last, 31B layer_[36,40,44,52], 26B secondary_[16,20,24,24] and [16,20,24,28], 26B
     primary_[16,20,24,24]. Gemma readings are read from the unpacked folder instead of the zip (MATCH checks this).
     Label order: as Vernier, labels from the Qwen fork keys, applied to every view (the script also prints whether
     each view's own key order is the same).
 (b) tell_review_maps.py shares and controls (R3 items 1-2: 0.5% / 0.1%, 1.3% to 2.2%; Limit 9 "1% to 2%"; the
     forks footnote l.297 and Appendix A l.783): the released <REPO>/scripts/tell_review_maps.py (sha
     74ad1aed1eb6e24f), imported and its forks() / ns() called unchanged with the same environment as the 12-10 batch
     (run_batch.sh: PT_DATA=<REPO>/data, PT_PATHS = a copy of the batch's pt_paths_local.json, N_DRAWS=1000).
     Logs: <REPO>/raw/tell_review_maps_forks_raw_20261210.txt (27f7b8949c1c1957), _ns_ (9fb9a966028ca430).
     Its least-squares null draws permutations, not rotations: those lines must come out identical in both arms.
 (c) the l.480 pooled-to-pooled nulls (100 random rotations: 0.658 / 0.836 etc.): Vernier's
     <LAB>/proportional_release/vernier_tell_pooled_ceiling_20261209.py (sha 3163d231a5f7a8df), log
     <REPO>/raw/vernier_tell_pooled_ceiling_20261209.txt (1f371172afc55689). Reproduced by calling its own
     load12 / load_npy / fast_std_basis / fast_fit_map_from_basis for the null part only: per target, rng =
     default_rng(20261209) fresh, 100 draws of 4 maps (layer order), scored by the 12B LAST-TOKEN (2a) and POOLED MAIN
     (2b) leave-one-family-out classifiers; k = 6 and all-720 95th / max, as printed there. The bootstraps and ceilings
     of that script use other rngs and are not rerun.
Planted gate for the sign fix: haar_all_planted_hb_raw_20261224.txt (same patch, passed 12-24).
Modes (plain python, not -I):  fast old|new   pooled old|new   review forks|ns old|new
"""
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
KEYDIR = r"<LAB>\plato_key_20261208"
VFAST = r"<REPO>\vernier\vernier_tell_fast_headlines.py"
VPOOL = r"<LAB>\proportional_release\vernier_tell_pooled_ceiling_20261209.py"
RSCR = r"<REPO>\scripts"
PTPATHS = os.path.join(HERE, "pt_paths_local_copy_hb_20261224.json")
SHAS = {VFAST: "cf974495afb4fa4f", VPOOL: "3163d231a5f7a8df", os.path.join(RSCR, "tell_review_maps.py"): "74ad1aed1eb6e24f"}


class Tee:
    def __init__(self, path):
        self.f = open(path, "x", encoding="utf-8")
        self.o = sys.stdout

    def write(self, s):
        self.o.write(s)
        self.f.write(s)
        self.f.flush()

    def flush(self):
        self.o.flush()
        self.f.flush()


_qr = np.linalg.qr


def qr_fixed(a, *args, **kw):
    q, r = _qr(a, *args, **kw)
    s = np.sign(np.diag(r)).copy()
    s[s == 0] = 1
    return q * s, r * s[:, None]


def arm_setup(arm):
    if arm == "new":
        np.linalg.qr = qr_fixed
        m = np.random.default_rng(1).standard_normal((8, 8))
        q, r = np.linalg.qr(m)
        q0, r0 = _qr(m)
        assert np.allclose(q @ r, m) and (np.diag(r) > 0).all() and np.allclose(q, q0 * np.sign(np.diag(r0)))
        print("NEW arm: np.linalg.qr patched to the sign-fixed QR; patch live: ok")
    else:
        print("OLD arm: unpatched")


def load_module(path, name):
    import importlib.util
    assert hashlib.sha256(open(path, "rb").read()).hexdigest().startswith(SHAS[path]), f"{path} changed"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def fast(arm):
    sys.path.insert(0, KEYDIR)
    import tell_gate as G
    import tell_transfer as T
    V = load_module(VFAST, "vernier_fast")
    from sklearn.metrics import roc_auc_score
    F12 = r"<LAB>\layer-readings-out\20261208_212102_run_plato_forks"
    A12 = r"<LAB>\layer-readings-out\20261208_212734_run_plato_anchors"
    QW = r"<LAB>\transfer\kaggle_platos_key_qwen3_8b_out_20261208\platos_key_qwen3_8b"
    UNP = r"<LAB>\transfer\qualia_platos_key_26b_31b_20261208\unpacked"
    info = {x["item_id"]: x for x in map(json.loads, open(G.FORKS, encoding="utf-8"))}
    Xm, ym, fm = G.main_states(V.L12)
    fams = sorted(set(x["pair_id"] for x in info.values()))
    clfs = {f: T.BandClassifier().fit([X[fm != f] for X in Xm], ym[fm != f]) for f in fams}
    fk_ref, _ = V.load_dir(QW, "forks_qwen3_8b", "think_close_", [22], "item_id")
    ak_ref, _ = V.load_dir(QW, "anchors_qwen3_8b", "think_close_", [22], "anchor_id")
    Xa_s = V.read12(A12, ak_ref)
    y = np.array([1 if info[k]["arm"] == "twin_a" else 0 for k in fk_ref])
    fam = np.array([info[k]["pair_id"] for k in fk_ref])
    kk = np.array([info[k]["k"] for k in fk_ref])
    bs_list = [V.FastBasis(Xa_s[l], max_k=1024) for l in range(4)]
    views = [("qwen3_8b_think_close", QW, "forks_qwen3_8b", "anchors_qwen3_8b", "think_close_", [22, 24, 28, 30]),
             ("qwen3_8b_last_seq_m1", QW, "forks_qwen3_8b", "anchors_qwen3_8b", "last_", [22, 24, 28, 30]),
             ("gemma4_31b_channel_close", UNP, "forks_31b", "anchors_31b", "layer_", [36, 40, 44, 52]),
             ("gemma4_26b_channel_close_16_20_24_24", UNP, "forks_26b", "anchors_26b", "secondary_", [16, 20, 24, 24]),
             ("gemma4_26b_channel_close_16_20_24_28", UNP, "forks_26b", "anchors_26b", "secondary_", [16, 20, 24, 28]),
             ("gemma4_26b_turn_newline", UNP, "forks_26b", "anchors_26b", "primary_", [16, 20, 24, 24])]
    out = {}
    m6 = kk == 6
    for name, base, fsub, asub, pre, layers in views:
        fkv, Xf_t = V.load_dir(base, fsub, pre, layers, "item_id")
        akv, Xa_t = V.load_dir(base, asub, pre, layers, "anchor_id")
        bt = [V.FastBasis(Xa_t[l], max_k=1024) for l in range(4)]
        rng = np.random.default_rng(20261209)
        a = []
        for _ in range(20):
            rm = [V.fit_map_b(bt[l], bs_list[l], 256, "randrot", rng=rng) for l in range(4)]
            a.append(roc_auc_score(y[m6], V.score_maps(rm, Xf_t, fam, clfs)[m6]))
        a = np.array(a)
        out[name] = a
        print(f"=== {name} | fork keys in Qwen order: {fkv == fk_ref} | anchor keys in Qwen order: {akv == ak_ref}")
        print(f"  k=6 nulls: randrot(20) mean={a.mean():.3f} max={a.max():.3f} | max 4dp {a.max():.4f} | 95th {np.percentile(a, 95):.4f}")
    np.savez(os.path.join(HERE, f"haar_others_fast_{arm}_hb_20261224.npz"), **out)


def pooled(arm):
    sys.path.insert(0, KEYDIR)
    import tell_gate as G
    import tell_transfer as T
    V = load_module(VPOOL, "vernier_pooled")
    from sklearn.metrics import roc_auc_score
    info = {x["item_id"]: x for x in map(json.loads, open(V.FORKS, encoding="utf-8"))}
    fk, _ = V.load_npy(V.UNP, "forks_31b", "pooled_user_", [36], "item_id")
    ak, _ = V.load_npy(V.UNP, "anchors_31b", "pooled_user_", [36], "anchor_id")
    y = np.array([1 if info[k]["arm"] == "twin_a" else 0 for k in fk])
    fam = np.array([info[k]["pair_id"] for k in fk])
    m6 = np.array([info[k]["k"] for k in fk]) == 6
    fams = sorted(set(fam))
    Xlm, ylm, flm = G.main_states(V.L12)
    clf_last = {f: T.BandClassifier().fit([X[flm != f] for X in Xlm], ylm[flm != f]) for f in fams}
    convs = {c["id"]: c for c in map(json.loads, open(V.CONV, encoding="utf-8"))}
    km, Xpm_all = V.load12(V.PM12, "pool_layer_")
    ids_m = [k.split("|")[0] for k in km]
    core = np.array([convs[i]["split"] == "q1_core" for i in ids_m])
    ypm = np.array([1 if convs[i]["status"] == "resolved" else 0 for i in ids_m])[core]
    fpm = np.array([convs[i]["pair_id"] for i in ids_m])[core]
    Xpm = [X[core] for X in Xpm_all]
    clf_pool = {f: T.BandClassifier().fit([X[fpm != f] for X in Xpm], ypm[fpm != f]) for f in fams}
    _, Xa12 = V.load12(V.PA12, "pool_layer_", keys_wanted=ak)
    bs12 = [V.fast_std_basis(Xa12[i], k=256) for i in range(4)]
    targets = [("Gemma 4 31B", V.UNP, "forks_31b", "anchors_31b", [36, 40, 44, 52]),
               ("Gemma 4 26B", V.UNP, "forks_26b", "anchors_26b", [16, 20, 24, 28]),
               ("Qwen3-8B", V.QW, "forks_qwen3_8b", "anchors_qwen3_8b", [22, 24, 28, 30])]
    out = {}
    for name, base, fsub, asub, layers in targets:
        fk_t, Xf_t = V.load_npy(base, fsub, "pooled_user_", layers, "item_id")
        ak_t, Xa_t = V.load_npy(base, asub, "pooled_user_", layers, "anchor_id")
        assert fk_t == fk and ak_t == ak
        bt = [V.fast_std_basis(Xa_t[i], k=256) for i in range(4)]
        rng = np.random.default_rng(V.SEED)
        m_null = [[V.fast_fit_map_from_basis(bt[i], bs12[i], "randrot", rng) for i in range(4)] for _ in range(V.N_NULL)]
        Xn = [[m_null[j][i](Xf_t[i]) for i in range(4)] for j in range(V.N_NULL)]
        print(f"### {name} pooled_user {layers}")
        for lab, clfs in (("(2a) 12B frozen LAST-TOKEN clf", clf_last), ("(2b) 12B frozen POOLED MAIN clf", clf_pool)):
            s = np.empty((V.N_NULL, len(y)))
            for f in fams:
                te = fam == f
                for j in range(V.N_NULL):
                    s[j, te] = clfs[f].score([X[te] for X in Xn[j]])
            n6 = np.array([roc_auc_score(y[m6], s[j, m6]) for j in range(V.N_NULL)])
            nall = np.array([roc_auc_score(y, s[j]) for j in range(V.N_NULL)])
            out[f"{name}|{lab[:4]}|k6"], out[f"{name}|{lab[:4]}|all"] = n6, nall
            print(f"  {lab}: rot k=6 randrot100 95th={np.percentile(n6, 95):.3f} max={max(n6):.3f} | rot all720 randrot100 "
                  f"95th={np.percentile(nall, 95):.3f} max={max(nall):.3f}")
    np.savez(os.path.join(HERE, f"haar_others_pooled_{arm}_hb_20261224.npz"), **out)


def review(which, arm):
    os.environ["PT_DATA"] = r"<REPO>\data"
    os.environ["PT_PATHS"] = PTPATHS
    os.environ["N_DRAWS"] = "1000"
    sys.path.insert(0, RSCR)
    R = load_module(os.path.join(RSCR, "tell_review_maps.py"), "tell_review_maps_release")
    assert R.NDRAW == 1000
    {"forks": R.forks, "ns": R.ns}[which]()


def main():
    mode, a, b = sys.argv[1], sys.argv[2], (sys.argv[3] if len(sys.argv) > 3 else "")
    arm = b if mode == "review" else a
    assert arm in ("old", "new")
    name = f"haar_others_{mode}_{a}{'_' + b if b else ''}_hb_raw_20261224.txt"
    sys.stdout = Tee(os.path.join(HERE, name))
    t0 = time.time()
    print(f"script {hashlib.sha256(open(os.path.abspath(__file__), 'rb').read()).hexdigest()[:16]} | mode {' '.join(sys.argv[1:])} | "
          f"{time.strftime('%Y-%m-%d %H:%M:%S')} | OMP={os.environ.get('OMP_NUM_THREADS')} | numpy {np.__version__}")
    arm_setup(arm)
    if mode == "fast":
        fast(arm)
    elif mode == "pooled":
        pooled(arm)
    else:
        review(a, arm)
    print(f"run time {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
