"""Family (c) of the sign-fixed rerun (the l.480 pooled-to-pooled 100-draw random-rotation nulls), MEMORY-BOUNDED version.
HB lab, 2026-12-24. Same arithmetic, seeds and draw order as haar_others_hb_20261224.py mode 'pooled' (and Vernier's
vernier_tell_pooled_ceiling_20261209.py, sha 3163d231a5f7a8df, whose load12 / load_npy / fast_std_basis /
fast_fit_map_from_basis are imported unchanged), but each random draw is mapped, scored by both 12B classifiers and
freed before the next, instead of holding all 100 x 4 mapped state arrays at once (that version peaked near 16 GB;
Bosun's limit 12-24: stay under ~10 GB). The rng is consumed only when a map is built, in the same order
(draw j = 0..99, layer 0..3, rng = default_rng(20261209) fresh per target), so the draws are identical.
Arms: old (unpatched) | new (np.linalg.qr patched to the sign-fixed QR, as in haar_all_cells_hb_20261224.py).
MATCH (in compare_tell344_release_hb_20261224.py): the OLD arm must reproduce all 12 '95th / max' pairs of
<REPO>/raw/vernier_tell_pooled_ceiling_20261209.txt. Output npz: haar_pooled_chunked_{arm}_hb_20261224.npz
(refuses to overwrite). Run:  python -B -X utf8 haar_pooled_chunked_hb_20261224.py old|new
"""
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import haar_others_hb_20261224 as H  # noqa: E402  (Tee, qr patch, module loader; its main() does not run on import)


def pooled(arm):
    sys.path.insert(0, H.KEYDIR)
    import tell_gate as G
    import tell_transfer as T
    V = H.load_module(H.VPOOL, "vernier_pooled")
    from sklearn.metrics import roc_auc_score
    out_npz = os.path.join(HERE, f"haar_pooled_chunked_{arm}_hb_20261224.npz")
    assert not os.path.exists(out_npz), "npz exists"
    info = {x["item_id"]: x for x in map(json.loads, open(V.FORKS, encoding="utf-8"))}
    fk, _ = V.load_npy(V.UNP, "forks_31b", "pooled_user_", [36], "item_id")
    ak, _ = V.load_npy(V.UNP, "anchors_31b", "pooled_user_", [36], "anchor_id")
    y = np.array([1 if info[k]["arm"] == "twin_a" else 0 for k in fk])
    fam = np.array([info[k]["pair_id"] for k in fk])
    m6 = np.array([info[k]["k"] for k in fk]) == 6
    fams = sorted(set(fam))
    Xlm, ylm, flm = G.main_states(V.L12)
    clf_last = {f: T.BandClassifier().fit([X[flm != f] for X in Xlm], ylm[flm != f]) for f in fams}
    del Xlm
    convs = {c["id"]: c for c in map(json.loads, open(V.CONV, encoding="utf-8"))}
    km, Xpm_all = V.load12(V.PM12, "pool_layer_")
    ids_m = [k.split("|")[0] for k in km]
    core = np.array([convs[i]["split"] == "q1_core" for i in ids_m])
    ypm = np.array([1 if convs[i]["status"] == "resolved" else 0 for i in ids_m])[core]
    fpm = np.array([convs[i]["pair_id"] for i in ids_m])[core]
    Xpm = [X[core] for X in Xpm_all]
    del Xpm_all
    clf_pool = {f: T.BandClassifier().fit([X[fpm != f] for X in Xpm], ypm[fpm != f]) for f in fams}
    del Xpm
    _, Xa12 = V.load12(V.PA12, "pool_layer_", keys_wanted=ak)
    bs12 = [V.fast_std_basis(Xa12[i], k=256) for i in range(4)]
    del Xa12
    targets = [("Gemma 4 31B", V.UNP, "forks_31b", "anchors_31b", [36, 40, 44, 52]),
               ("Gemma 4 26B", V.UNP, "forks_26b", "anchors_26b", [16, 20, 24, 28]),
               ("Qwen3-8B", V.QW, "forks_qwen3_8b", "anchors_qwen3_8b", [22, 24, 28, 30])]
    out = {}
    for name, base, fsub, asub, layers in targets:
        fk_t, Xf_t = V.load_npy(base, fsub, "pooled_user_", layers, "item_id")
        ak_t, Xa_t = V.load_npy(base, asub, "pooled_user_", layers, "anchor_id")
        assert fk_t == fk and ak_t == ak
        bt = [V.fast_std_basis(Xa_t[i], k=256) for i in range(4)]
        del Xa_t
        rng = np.random.default_rng(V.SEED)
        s = {"(2a)": np.empty((V.N_NULL, len(y))), "(2b)": np.empty((V.N_NULL, len(y)))}
        for j in range(V.N_NULL):
            maps = [V.fast_fit_map_from_basis(bt[i], bs12[i], "randrot", rng) for i in range(4)]
            Xj = [maps[i](Xf_t[i]) for i in range(4)]
            for lab, clfs in (("(2a)", clf_last), ("(2b)", clf_pool)):
                for f in fams:
                    te = fam == f
                    s[lab][j, te] = clfs[f].score([X[te] for X in Xj])
            del Xj, maps
        print(f"### {name} pooled_user {layers}")
        for lab, full in (("(2a)", "(2a) 12B frozen LAST-TOKEN clf"), ("(2b)", "(2b) 12B frozen POOLED MAIN clf")):
            n6 = np.array([roc_auc_score(y[m6], s[lab][j, m6]) for j in range(V.N_NULL)])
            nall = np.array([roc_auc_score(y, s[lab][j]) for j in range(V.N_NULL)])
            out[f"{name}|{lab}|k6"], out[f"{name}|{lab}|all"] = n6, nall
            print(f"  {full}: rot k=6 randrot100 95th={np.percentile(n6, 95):.3f} max={max(n6):.3f} | rot all720 randrot100 "
                  f"95th={np.percentile(nall, 95):.3f} max={max(nall):.3f}")
        del Xf_t, bt
    np.savez(out_npz, **out)


def main():
    arm = sys.argv[1]
    assert arm in ("old", "new")
    sys.stdout = H.Tee(os.path.join(HERE, f"haar_pooled_chunked_{arm}_hb_raw_20261224.txt"))
    t0 = time.time()
    print(f"script {hashlib.sha256(open(os.path.abspath(__file__), 'rb').read()).hexdigest()[:16]} | helper "
          f"{hashlib.sha256(open(H.__file__, 'rb').read()).hexdigest()[:16]} | arm {arm} | {time.strftime('%Y-%m-%d %H:%M:%S')} | "
          f"OMP={os.environ.get('OMP_NUM_THREADS')}")
    H.arm_setup(arm)
    pooled(arm)
    print(f"run time {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
