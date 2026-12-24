"""Ultra-lightweight 4-model Geometry of a Tell headline & stretch-alignment reader (Vernier, 2026-12-09).
Single-threaded, zero-thrash (~15s total): only computes anchor PCA bases ONCE per layer (4 eigh/model),
then scores M1_rot, M1b_lsq, M1_ridge(100/1000), M1_wrot, 20 random-rotation nulls, frozen-threshold
balanced accuracy + FP/FN, per-family AUROC, and PCA k-sweep across all 5 target positions.
"""
import io
import json
import os
import sys
import time
import zipfile

import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

HB_DIR = os.environ.get("TELL_KEY_DIR", "<folder of tell_gate.py and tell_transfer.py>")
sys.path.insert(0, HB_DIR)
import tell_gate as G  # noqa: E402
import tell_transfer as T  # noqa: E402

F12 = os.environ.get("TELL_12B_FORKS_DIR", "<folder of 12B fork readings>")
A12 = os.environ.get("TELL_12B_ANCHORS_DIR", "<folder of 12B anchor readings>")
L12 = ["27", "31", "35", "39"]
FORKS = os.environ.get("TELL_FORKS_JSONL", "<path to forks_720_redacted.jsonl>")
QUALIA_ZIP = os.environ.get("TELL_GEMMA_CLOUD_ZIP", "<path to 26B/31B fork and anchor readings zip>")
QWEN_DIR = os.environ.get("TELL_QWEN_DIR", "<folder of Qwen3-8B fork and anchor readings>")


def read12(run, keys_wanted):
    man = json.load(open(os.path.join(run, "manifest.json"), encoding="utf-8"))
    k = [it["k"] for it in man["items"]]
    n, d = len(k), man["n_embd"]
    pos = {x: i for i, x in enumerate(k)}
    idx = [pos[x] for x in keys_wanted]
    return [
        np.fromfile(os.path.join(run, f"layer_{l}.f32"), dtype="<f4")
        .reshape(n, d)
        .astype(np.float64)[idx]
        for l in L12
    ]


def load_zip(zf, subdir, prefix, layers, keyfield):
    keys = [json.loads(l)[keyfield] for l in zf.read(f"{subdir}/keys.jsonl").decode().splitlines()]
    Xs = [np.load(io.BytesIO(zf.read(f"{subdir}/{prefix}{l:02d}.npy"))).astype(np.float64) for l in layers]
    return keys, Xs


def load_dir(base, subdir, prefix, layers, keyfield):
    d = os.path.join(base, subdir)
    keys = [json.loads(l)[keyfield] for l in open(os.path.join(d, "keys.jsonl"), encoding="utf-8")]
    Xs = [np.load(os.path.join(d, f"{prefix}{l:02d}.npy")).astype(np.float64) for l in layers]
    return keys, Xs


class FastBasis:
    def __init__(self, A, max_k=1024):
        self.st = T.Std(A)
        Z = self.st(A)
        n, d = Z.shape
        k = min(max_k, n - 1, d)
        evals, evecs = np.linalg.eigh(Z @ Z.T)
        idx = np.argsort(evals)[::-1][:k]
        s = np.sqrt(np.maximum(evals[idx], 1e-12))
        U = evecs[:, idx]
        self.Vt = (U.T @ Z) / s[:, None]
        self.S = s
        self.P = U * s[None, :]
        self.n = n


def fit_map_b(bt, bs, k=256, kind="rot", lam=100.0, rng=None, perm=None):
    k = min(k, bt.Vt.shape[0], bs.Vt.shape[0])
    Pt = bt.P[:, :k] if perm is None else bt.P[perm, :k]
    Ps = bs.P[:, :k]
    Vt, Vs = bt.Vt[:k], bs.Vt[:k]
    if kind == "rot":
        U, S, W = np.linalg.svd(Pt.T @ Ps)
        R = (U @ W) * (S.sum() / (Pt ** 2).sum())
    elif kind == "lsq":
        R = np.linalg.lstsq(Pt, Ps, rcond=None)[0]
    elif kind == "ridge":
        R = np.linalg.solve(Pt.T @ Pt + lam * np.eye(k), Pt.T @ Ps)
    elif kind == "wrot":
        wt = (bt.S[:k] / np.sqrt(bt.n)) + 1e-2
        ws = (bs.S[:k] / np.sqrt(bs.n)) + 1e-2
        U, S, W = np.linalg.svd((Pt / wt).T @ (Ps / ws))
        R = ((U @ W) / wt[:, None]) * ws[None, :]
    elif kind == "randrot":
        Q, _ = np.linalg.qr(rng.standard_normal((k, k)))
        R = Q * (np.linalg.norm(Ps) / np.linalg.norm(Pt))
    return lambda X: ((bt.st(X) @ Vt.T) @ R) @ Vs * bs.st.sd + bs.st.mu


def score_maps(maps, Xf_t, fam, clfs):
    s = np.full(len(fam), np.nan)
    L = len(maps)
    for f, clf in clfs.items():
        te = fam == f
        s[te] = clf.score([maps[l](Xf_t[l][te]) for l in range(L)])
    return s


def summarize(y, s, fam, mask):
    yy, ss, ff = y[mask], s[mask], fam[mask]
    auc = roc_auc_score(yy, ss)
    pred = (ss > 0.0).astype(int)
    bacc = balanced_accuracy_score(yy, pred)
    fp = int(np.sum((pred == 1) & (yy == 0)))
    fn = int(np.sum((pred == 0) & (yy == 1)))
    pf = {f: round(float(roc_auc_score(yy[ff == f], ss[ff == f])), 3) for f in sorted(set(ff))}
    d1_min, d1_max = T.drop_one_family(yy, ss, ff)
    return dict(auc=round(float(auc), 4), d1=[round(float(d1_min), 3), round(float(d1_max), 3)],
                bacc0=round(float(bacc), 3), fp0=fp, fn0=fn, per_fam=pf)


def eval_fast(name, Xf_t, Xa_t, bs_list, y, fam, kk, gem, clfs, layers_used):
    t0 = time.time()
    print(f"\n=== {name} | layers={layers_used} <- 12B {L12} | dim={Xf_t[0].shape[1]} ===", flush=True)
    L = len(L12)
    bt = [FastBasis(Xa_t[l], max_k=1024) for l in range(L)]
    rng = np.random.default_rng(20261209)
    methods = {
        "M1_rot256": [fit_map_b(bt[l], bs_list[l], 256, "rot") for l in range(L)],
        "M1b_lsq256": [fit_map_b(bt[l], bs_list[l], 256, "lsq") for l in range(L)],
        "M1_ridge100": [fit_map_b(bt[l], bs_list[l], 256, "ridge", lam=100.0) for l in range(L)],
        "M1_ridge1000": [fit_map_b(bt[l], bs_list[l], 256, "ridge", lam=1000.0) for l in range(L)],
        "M1_wrot256": [fit_map_b(bt[l], bs_list[l], 256, "wrot") for l in range(L)],
    }
    sc = {m: score_maps(mp, Xf_t, fam, clfs) for m, mp in methods.items()}
    rand_aucs_k6 = []
    mm_aucs_k6 = []
    msk6 = kk == 6
    for _ in range(20):
        rm = [fit_map_b(bt[l], bs_list[l], 256, "randrot", rng=rng) for l in range(L)]
        rand_aucs_k6.append(roc_auc_score(y[msk6], score_maps(rm, Xf_t, fam, clfs)[msk6]))
    for _ in range(10):
        pm = rng.permutation(len(Xa_t[0]))
        mm = [fit_map_b(bt[l], bs_list[l], 256, "rot", perm=pm) for l in range(L)]
        mm_aucs_k6.append(roc_auc_score(y[msk6], score_maps(mm, Xf_t, fam, clfs)[msk6]))

    print(f"  k=6 nulls: randrot(20) mean={np.mean(rand_aucs_k6):.3f} max={np.max(rand_aucs_k6):.3f} | mismatch(10) mean={np.mean(mm_aucs_k6):.3f} max={np.max(mm_aucs_k6):.3f}", flush=True)
    res_out = {"name": name, "layers": layers_used, "null_rand_k6": [round(float(np.mean(rand_aucs_k6)), 4), round(float(np.max(rand_aucs_k6)), 4)],
               "null_mm_k6": [round(float(np.mean(mm_aucs_k6)), 4), round(float(np.max(mm_aucs_k6)), 4)], "splits": {}, "k_sweep": {}}
    for slabel, msk in [("k6", kk == 6), ("k6_noGem", (kk == 6) & (~gem)), ("k3", kk == 3), ("k1", kk == 1), ("all720", np.ones(len(y), bool))]:
        res_out["splits"][slabel] = {}
        print(f"  [{slabel} n={int(msk.sum())}]", flush=True)
        for m, s in sc.items():
            r = summarize(y, s, fam, msk)
            res_out["splits"][slabel][m] = r
            if slabel in ("k6", "k6_noGem", "all720") or m in ("M1_rot256", "M1_ridge1000"):
                print(f"    {m:13s} AUROC={r['auc']:.4f} d1={r['d1']} bAcc@0={r['bacc0']:.3f} (FP={r['fp0']:2d},FN={r['fn0']:2d}) {r['per_fam']}", flush=True)

    print("  [PCA k-sweep on k=6]", flush=True)
    for kp in [32, 64, 128, 256, 512, 1024]:
        a_rot = roc_auc_score(y[msk6], score_maps([fit_map_b(bt[l], bs_list[l], kp, "rot") for l in range(L)], Xf_t, fam, clfs)[msk6])
        a_r100 = roc_auc_score(y[msk6], score_maps([fit_map_b(bt[l], bs_list[l], kp, "ridge", lam=100.0) for l in range(L)], Xf_t, fam, clfs)[msk6])
        a_r1000 = roc_auc_score(y[msk6], score_maps([fit_map_b(bt[l], bs_list[l], kp, "ridge", lam=1000.0) for l in range(L)], Xf_t, fam, clfs)[msk6])
        res_out["k_sweep"][kp] = dict(rot=round(float(a_rot), 4), r100=round(float(a_r100), 4), r1000=round(float(a_r1000), 4))
        print(f"    k={kp:4d}: rot={a_rot:.4f} | ridge100={a_r100:.4f} | ridge1000={a_r1000:.4f}", flush=True)

    print(f"  (elapsed {time.time()-t0:.1f}s)", flush=True)
    return res_out


def main():
    t0 = time.time()
    info = {x["item_id"]: x for x in map(json.loads, open(FORKS, encoding="utf-8"))}
    Xm, ym, fm = G.main_states(L12)
    fams = sorted(set(x["pair_id"] for x in info.values()))
    clfs = {f: T.BandClassifier().fit([X[fm != f] for X in Xm], ym[fm != f]) for f in fams}
    fk_ref, _ = load_dir(QWEN_DIR, "forks_qwen3_8b", "think_close_", [22], "item_id")
    ak_ref, _ = load_dir(QWEN_DIR, "anchors_qwen3_8b", "think_close_", [22], "anchor_id")
    Xa_s = read12(A12, ak_ref)
    y = np.array([1 if info[k]["arm"] == "twin_a" else 0 for k in fk_ref])
    fam = np.array([info[k]["pair_id"] for k in fk_ref])
    kk = np.array([info[k]["k"] for k in fk_ref])
    gem = np.array(["gemma" in info[k]["short_model"] for k in fk_ref])

    print("Building 12B anchor bases...", flush=True)
    bs_list = [FastBasis(Xa_s[l], max_k=1024) for l in range(len(L12))]
    print(f"12B bases ready in {time.time()-t0:.1f}s", flush=True)

    all_res = []
    # 1. Qwen3-8B think_close
    _, Xf_q = load_dir(QWEN_DIR, "forks_qwen3_8b", "think_close_", [22, 24, 28, 30], "item_id")
    _, Xa_q = load_dir(QWEN_DIR, "anchors_qwen3_8b", "think_close_", [22, 24, 28, 30], "anchor_id")
    all_res.append(eval_fast("qwen3_8b_think_close", Xf_q, Xa_q, bs_list, y, fam, kk, gem, clfs, [22, 24, 28, 30]))

    # 2. Qwen3-8B last (seq[-1])
    _, Xf_ql = load_dir(QWEN_DIR, "forks_qwen3_8b", "last_", [22, 24, 28, 30], "item_id")
    _, Xa_ql = load_dir(QWEN_DIR, "anchors_qwen3_8b", "last_", [22, 24, 28, 30], "anchor_id")
    all_res.append(eval_fast("qwen3_8b_last_seq_m1", Xf_ql, Xa_ql, bs_list, y, fam, kk, gem, clfs, [22, 24, 28, 30]))

    with zipfile.ZipFile(QUALIA_ZIP) as zf:
        # 3. Gemma 4 31B channel_close
        _, Xf_31 = load_zip(zf, "forks_31b", "layer_", [36, 40, 44, 52], "item_id")
        _, Xa_31 = load_zip(zf, "anchors_31b", "layer_", [36, 40, 44, 52], "anchor_id")
        all_res.append(eval_fast("gemma4_31b_channel_close", Xf_31, Xa_31, bs_list, y, fam, kk, gem, clfs, [36, 40, 44, 52]))

        # 4. Gemma 4 26B channel_close [16,20,24,24]
        _, Xf_26s = load_zip(zf, "forks_26b", "secondary_", [16, 20, 24, 24], "item_id")
        _, Xa_26s = load_zip(zf, "anchors_26b", "secondary_", [16, 20, 24, 24], "anchor_id")
        all_res.append(eval_fast("gemma4_26b_channel_close_16_20_24_24", Xf_26s, Xa_26s, bs_list, y, fam, kk, gem, clfs, [16, 20, 24, 24]))

        # 5. Gemma 4 26B channel_close [16,20,24,28] (check deeper final layer)
        _, Xf_26s2 = load_zip(zf, "forks_26b", "secondary_", [16, 20, 24, 28], "item_id")
        _, Xa_26s2 = load_zip(zf, "anchors_26b", "secondary_", [16, 20, 24, 28], "anchor_id")
        all_res.append(eval_fast("gemma4_26b_channel_close_16_20_24_28", Xf_26s2, Xa_26s2, bs_list, y, fam, kk, gem, clfs, [16, 20, 24, 28]))

        # 6. Gemma 4 26B turn_newline [16,20,24,24]
        _, Xf_26p = load_zip(zf, "forks_26b", "primary_", [16, 20, 24, 24], "item_id")
        _, Xa_26p = load_zip(zf, "anchors_26b", "primary_", [16, 20, 24, 24], "anchor_id")
        all_res.append(eval_fast("gemma4_26b_turn_newline", Xf_26p, Xa_26p, bs_list, y, fam, kk, gem, clfs, [16, 20, 24, 24]))

    out_p = os.environ.get("TELL_FAST_OUT_JSON", "vernier_tell_fast_headlines_20261209.json")
    json.dump(all_res, open(out_p, "w", encoding="utf-8"), indent=2)
    print(f"\nALL 6 TARGET VIEWS DONE in {time.time()-t0:.1f}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
