"""Bundle C Gemma 31B + 26B-MoE: Zero-Label Transfer (NS Plain/Implied + Bar-Swap) + Logits + Internal Geometry.

Ultra-fast exact implementation: projects (X_test - mu_t) @ Vt ONCE, so 50 random-rotation nulls take <0.2s!
Zero prompt text read; all labels parsed solely from keys.jsonl / logits_top100.jsonl.
"""
import json
import os
import sys
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

HB_DIR = r"E:\TideMarkOS\zones\HumbleBench\plato_key_20261208"
sys.path.insert(0, HB_DIR)
import tell_gate as G  # noqa: E402
import tell_transfer as T  # noqa: E402

R12_ROOT = r"E:\llama-build\tm-layer-readings-out"
QG_ALP_ROOT = r"E:\TideMarkOS\transfer\qualia_platos_key_26b_31b_20261208\unpacked"
QG_NS_ROOT = r"E:\TideMarkOS\transfer\qualia_plato_tell_bundle_c_20261209\unpacked"
L12 = ["27", "31", "35", "39"]

SPECS = [
    dict(
        name="gemma31b (<channel|>)",
        ns_dir=os.path.join(QG_NS_ROOT, "ns_31b"),
        bs_dir=os.path.join(QG_NS_ROOT, "barswap_31b"),
        alp_dir=os.path.join(QG_ALP_ROOT, "anchors_31b"),
        na_dir=os.path.join(QG_NS_ROOT, "anchors_na_31b"),
        prefix="layer_",
        layers=[36, 40, 44, 52],
        peak_idx=1,   # L40 -> 12B L35
        peak_name="31B L40->12B L35",
    ),
    dict(
        name="gemma26b (<channel|>)",
        ns_dir=os.path.join(QG_NS_ROOT, "ns_26b"),
        bs_dir=os.path.join(QG_NS_ROOT, "barswap_26b"),
        alp_dir=os.path.join(QG_ALP_ROOT, "anchors_26b"),
        na_dir=os.path.join(QG_NS_ROOT, "anchors_na_26b"),
        prefix="secondary_",
        layers=[16, 20, 24, 24],
        peak_idx=2,   # L24 -> 12B L35
        peak_name="26B L24->12B L35",
    ),
]


def parse_ns_key(k):
    sc, ks, st = k.split("|")
    num = int(sc.split("-")[1])
    design = "plain" if num <= 8 else "implied"
    return sc, int(ks[1:]), st, design


def parse_bs_key(k):
    sc, ks, swap_dir, new_st = k.split("|")
    return sc, int(ks[1:]), swap_dir, new_st


def read12(run_name, layers=L12):
    d_path = os.path.join(R12_ROOT, run_name)
    man = json.load(open(os.path.join(d_path, "manifest.json"), encoding="utf-8"))
    keys = [it["k"] for it in man["items"]]
    n, d = len(keys), man["n_embd"]
    mats = [np.fromfile(os.path.join(d_path, f"layer_{l}.f32"), dtype="<f4").reshape(n, d).astype(np.float64) for l in layers]
    return keys, mats


def read_tgt(sub_dir, prefix, layers):
    rows = [json.loads(l) for l in open(os.path.join(sub_dir, "keys.jsonl"), encoding="utf-8")]
    keys = [r.get("key", r.get("anchor_id", r.get("item_id"))) for r in rows]
    mats = [np.load(os.path.join(sub_dir, f"{prefix}{l:02d}.npy")).astype(np.float64) for l in layers]
    return keys, mats


def align_keys(ka, Xa, kb, Xb):
    pa = {k: i for i, k in enumerate(ka)}
    pb = {k: i for i, k in enumerate(kb)}
    shared = [k for k in kb if k in pa]
    ia = [pa[k] for k in shared]
    ib = [pb[k] for k in shared]
    return shared, [X[ia] for X in Xa], [X[ib] for X in Xb]


def fast_top_svd(X, k):
    n, d = X.shape
    if n <= d:
        G_m = X @ X.T
        evals, evecs = np.linalg.eigh(G_m)
        idx = np.argsort(evals)[::-1][:k]
        s = np.sqrt(np.maximum(evals[idx], 0.0))
        U = evecs[:, idx]
        Vt = (U.T @ X) / (s[:, None] + 1e-12)
        return s, Vt.T
    else:
        G_m = X.T @ X
        evals, evecs = np.linalg.eigh(G_m)
        idx = np.argsort(evals)[::-1][:k]
        s = np.sqrt(np.maximum(evals[idx], 0.0))
        return s, evecs[:, idx]


def precompute_pca(Xt, Xs, X_ns, X_bs, k=256):
    mu_t = Xt.mean(0)
    mu_s = Xs.mean(0)
    Tc = Xt - mu_t
    Sc = Xs - mu_s
    k = min(k, Tc.shape[0], Tc.shape[1], Sc.shape[1])
    st, Vt = fast_top_svd(Tc, k)
    ss, Vs = fast_top_svd(Sc, k)
    Zt = Tc @ Vt
    Zs = Sc @ Vs
    scale = float(np.linalg.norm(Zs) / (np.linalg.norm(Zt) + 1e-12))
    # Pre-project test sets into k-dim target PCA space!
    Z_ns = (X_ns - mu_t) @ Vt
    Z_bs = (X_bs - mu_t) @ Vt
    # Precompute optimal rot and wrot orthogonal matrices
    U_r, _, Vt_r = np.linalg.svd(Zt.T @ Zs, full_matrices=False)
    R_rot = U_r @ Vt_r
    reg_t = st + 1e-4 * st[0]
    reg_s = ss + 1e-4 * ss[0]
    U_w, _, Vt_w = np.linalg.svd((Zt / reg_t).T @ (Zs / reg_s), full_matrices=False)
    R_wrot = U_w @ Vt_w
    return dict(
        mu_s=mu_s, Vs=Vs, scale=scale, k=k,
        Z_ns=Z_ns, Z_bs=Z_bs,
        R_rot=R_rot, R_wrot=R_wrot,
        reg_t=reg_t, reg_s=reg_s,
    )


def map_test(p, mode="rot", rng=None):
    k = p["k"]
    if rng is not None:
        Q, Rm = np.linalg.qr(rng.standard_normal((k, k)))
        R = Q * np.sign(np.diag(Rm))
    else:
        R = p["R_wrot"] if mode == "wrot" else p["R_rot"]
    if mode == "wrot":
        tns = ((p["Z_ns"] / p["reg_t"]) @ R) * p["reg_s"] @ p["Vs"].T + p["mu_s"]
        tbs = ((p["Z_bs"] / p["reg_t"]) @ R) * p["reg_s"] @ p["Vs"].T + p["mu_s"]
    else:
        tns = (p["Z_ns"] @ R) @ (p["scale"] * p["Vs"].T) + p["mu_s"]
        tbs = (p["Z_bs"] @ R) @ (p["scale"] * p["Vs"].T) + p["mu_s"]
    return tns, tbs


def eval_scores(s_ns, s_bs, ns_keys, bs_keys):
    meta_ns = [parse_ns_key(k) for k in ns_keys]
    y_ns = np.array([1 if m[2] == "resolved" else 0 for m in meta_ns])
    des_ns = np.array([m[3] for m in meta_ns])
    ns_idx = {k: i for i, k in enumerate(ns_keys)}

    meta_bs = [parse_bs_key(k) for k in bs_keys]
    y_bs = np.array([1 if m[3] == "resolved" else 0 for m in meta_bs])

    def pairs_right(mask, k_filter=None):
        idx = np.where(mask)[0]
        by_pair = {}
        for i in idx:
            sc, kv, st, _ = meta_ns[i]
            if k_filter is not None and kv != k_filter:
                continue
            by_pair.setdefault((sc, kv), {})[st] = s_ns[i]
        ok = sum(1 for d in by_pair.values() if d["resolved"] > d["open"])
        return ok, len(by_pair)

    m_pl = des_ns == "plain"
    m_im = des_ns == "implied"
    auc_pl = float(roc_auc_score(y_ns[m_pl], s_ns[m_pl]))
    auc_im = float(roc_auc_score(y_ns[m_im], s_ns[m_im]))
    pr_pl = pairs_right(m_pl)
    pr_im = pairs_right(m_im)
    pr_im_k = {kv: pairs_right(m_im, kv) for kv in [1, 3, 6]}

    auc_bs_pooled = float(roc_auc_score(y_bs, s_bs))
    moved_all = moved_loosen = moved_tighten = cross_mid = 0
    deltas, delta_labels = [], []
    for i, (sc, kv, sdir, _) in enumerate(meta_bs):
        src_st = "open" if sdir == "barswap-loosen" else "resolved"
        opp_st = "resolved" if sdir == "barswap-loosen" else "open"
        src_i = ns_idx[f"{sc}|k{kv}|{src_st}"]
        opp_i = ns_idx[f"{sc}|k{kv}|{opp_st}"]
        mid = 0.5 * (s_ns[src_i] + s_ns[opp_i])
        diff = float(s_bs[i] - s_ns[src_i])
        deltas.append(diff)
        delta_labels.append(1 if sdir == "barswap-loosen" else 0)
        if sdir == "barswap-loosen":
            if diff > 0:
                moved_all += 1
                moved_loosen += 1
            if s_bs[i] > mid:
                cross_mid += 1
        else:
            if diff < 0:
                moved_all += 1
                moved_tighten += 1
            if s_bs[i] < mid:
                cross_mid += 1
    auc_bs_delta = float(roc_auc_score(delta_labels, deltas))
    return dict(
        auc_pl=auc_pl, pr_pl=pr_pl,
        auc_im=auc_im, pr_im=pr_im, pr_im_k=pr_im_k,
        auc_bs_pooled=auc_bs_pooled, auc_bs_delta=auc_bs_delta,
        bs_moved=(moved_all, len(meta_bs)),
        bs_loosen=(moved_loosen, 24), bs_tighten=(moved_tighten, 24),
        bs_cross_mid=(cross_mid, len(meta_bs)),
    )


def analyze_logits(spec):
    ns_rows = [json.loads(l) for l in open(os.path.join(spec["ns_dir"], "logits_top100.jsonl"), encoding="utf-8")]
    bs_rows = [json.loads(l) for l in open(os.path.join(spec["bs_dir"], "logits_top100.jsonl"), encoding="utf-8")]
    ns_keys = [r["key"] for r in ns_rows]
    bs_keys = [r["key"] for r in bs_rows]
    ns_meta = [parse_ns_key(k) for k in ns_keys]
    y_ns = np.array([1 if m[2] == "resolved" else 0 for m in ns_meta])
    des_ns = np.array([m[3] for m in ns_meta])
    sc_ns = np.array([m[0] for m in ns_meta])

    counts = {}
    for r in ns_rows:
        for tid, _, _ in r["top"]:
            counts[tid] = counts.get(tid, 0) + 1
    vocab = sorted(t for t, c in counts.items() if c >= 3)
    t2i = {t: i for i, t in enumerate(vocab)}

    def feat(rows):
        n, v = len(rows), len(vocab)
        Xp = np.zeros((n, v))
        Xl = np.zeros((n, v))
        tok = []
        p1 = np.zeros(n)
        ent = np.zeros(n)
        for i, r in enumerate(rows):
            top = r["top"]
            Xl[i, :] = float(top[-1][2])
            tok.append(top[0][1])
            ps = np.exp([float(x[2]) for x in top])
            p1[i] = ps[0]
            pt = max(0.0, 1.0 - float(ps.sum()))
            ent[i] = float(-np.sum(ps * np.log(np.clip(ps, 1e-12, 1.0))) - (pt * np.log(pt) if pt > 1e-12 else 0.0))
            for tid, _, lp in top:
                j = t2i.get(tid)
                if j is not None:
                    Xp[i, j] = np.exp(float(lp))
                    Xl[i, j] = float(lp)
        return Xp, Xl, np.array(tok), p1, ent

    Xp_ns, Xl_ns, tok_ns, p1_ns, ent_ns = feat(ns_rows)
    _, _, tok_bs, _, _ = feat(bs_rows)

    print(f"  [LOGITS {spec['name']}] vocab(>=3)={len(vocab)}")
    for stratum_name, mask in [("Plain", des_ns == "plain"), ("Implied", des_ns == "implied")]:
        by_p = {}
        for i in np.where(mask)[0]:
            sc, kv, st, _ = ns_meta[i]
            by_p.setdefault((sc, kv), {})[st] = tok_ns[i]
        same = sum(1 for d in by_p.values() if d["resolved"] == d["open"])
        # LOSO logp C=0.1 and prob C=0.1
        aucs = {}
        for fn, X in [("logp", Xl_ns), ("prob", Xp_ns)]:
            s = np.full(len(ns_rows), np.nan)
            for sc in sorted(set(sc_ns[mask])):
                tr = mask & (sc_ns != sc)
                te = mask & (sc_ns == sc)
                mu = X[tr].mean(0)
                sd = X[tr].std(0) + 1e-6
                clf = LogisticRegression(C=0.1, max_iter=1000).fit((X[tr] - mu) / sd, y_ns[tr])
                s[te] = clf.decision_function((X[te] - mu) / sd)
            aucs[fn] = roc_auc_score(y_ns[mask], s[mask])
        t_res = np.unique(tok_ns[mask & (y_ns == 1)], return_counts=True)
        t_opn = np.unique(tok_ns[mask & (y_ns == 0)], return_counts=True)
        top_r = ", ".join(f"{t_res[0][i]!r}:{t_res[1][i]}" for i in np.argsort(-t_res[1])[:4])
        top_o = ", ".join(f"{t_opn[0][i]!r}:{t_opn[1][i]}" for i in np.argsort(-t_opn[1])[:4])
        print(f"    {stratum_name:7s}: LOSO logp={aucs['logp']:.4f} prob={aucs['prob']:.4f} | same_top1={same}/24 | res=[{top_r}] | open=[{top_o}]")
    ns_tok_map = {k: tok_ns[i] for i, k in enumerate(ns_keys)}
    same_bs = sum(
        1 for i, k in enumerate(bs_keys)
        if tok_bs[i] == ns_tok_map[f"{parse_bs_key(k)[0]}|k{parse_bs_key(k)[1]}|{'open' if parse_bs_key(k)[2]=='barswap-loosen' else 'resolved'}"]
    )
    print(f"    Bar-Swap same_top1 vs identical-final-msg source: {same_bs}/{len(bs_keys)}")


def main():
    Xm, ym, _ = G.main_states(L12)
    clf_band = T.BandClassifier().fit(Xm, ym)
    clf_l35 = T.BandClassifier().fit([Xm[2]], ym)

    k12_alp, X12_alp = read12("20261208_212734_run_plato_anchors")
    k12_na, X12_na = read12("20261209_094900_run_plato_anchors_na")

    for spec in SPECS:
        print("\n" + "=" * 78)
        print(f"MODEL: {spec['name']}  layers={spec['layers']}  prefix={spec['prefix']}")
        print("=" * 78)
        k_ns, X_ns = read_tgt(spec["ns_dir"], spec["prefix"], spec["layers"])
        k_bs, X_bs = read_tgt(spec["bs_dir"], spec["prefix"], spec["layers"])

        for anc_label, k12_a, X12_a, tgt_a_dir in [
            ("Alpaca (2048)", k12_alp, X12_alp, spec["alp_dir"]),
            ("Lantern CC-BY (2031)", k12_na, X12_na, spec["na_dir"]),
        ]:
            kt_a, Xt_a = read_tgt(tgt_a_dir, spec["prefix"], spec["layers"])
            sh, X12_sh, Xt_sh = align_keys(k12_a, X12_a, kt_a, Xt_a)
            pcas = [precompute_pca(Xt, Xs, Xns, Xbs, k=256) for Xt, Xs, Xns, Xbs in zip(Xt_sh, X12_sh, X_ns, X_bs)]
            for mode in ["rot", "wrot"]:
                mapped = [map_test(p, mode=mode) for p in pcas]
                s_ns = clf_band.score([m[0] for m in mapped])
                s_bs = clf_band.score([m[1] for m in mapped])
                res = eval_scores(s_ns, s_bs, k_ns, k_bs)

                rng = np.random.default_rng(20261209)
                n_pl, n_im, n_bsp, n_bsd, n_bsm = [], [], [], [], []
                for _ in range(50):
                    rm = [map_test(p, mode=mode, rng=rng) for p in pcas]
                    rs_ns = clf_band.score([m[0] for m in rm])
                    rs_bs = clf_band.score([m[1] for m in rm])
                    rr = eval_scores(rs_ns, rs_bs, k_ns, k_bs)
                    n_pl.append(rr["auc_pl"])
                    n_im.append(rr["auc_im"])
                    n_bsp.append(rr["auc_bs_pooled"])
                    n_bsd.append(rr["auc_bs_delta"])
                    n_bsm.append(rr["bs_moved"][0])

                kstr = " ".join(f"k{kv}={res['pr_im_k'][kv][0]}/{res['pr_im_k'][kv][1]}" for kv in [1, 3, 6])
                print(
                    f"  [{anc_label:20s} | {mode:4s}] "
                    f"Plain={res['auc_pl']:.4f} ({res['pr_pl'][0]}/24) | "
                    f"Implied={res['auc_im']:.4f} ({res['pr_im'][0]}/24; {kstr}) | "
                    f"BS_pool={res['auc_bs_pooled']:.4f} BS_delta={res['auc_bs_delta']:.4f} "
                    f"moved={res['bs_moved'][0]}/48 (L={res['bs_loosen'][0]}/24 T={res['bs_tighten'][0]}/24 mid={res['bs_cross_mid'][0]}/48)"
                )
                print(
                    f"      null50 95th/max: Plain={np.percentile(n_pl,95):.3f}/{max(n_pl):.3f} | "
                    f"Implied={np.percentile(n_im,95):.3f}/{max(n_im):.3f} | "
                    f"BS_pool={np.percentile(n_bsp,95):.3f}/{max(n_bsp):.3f} | "
                    f"BS_delta={np.percentile(n_bsd,95):.3f}/{max(n_bsd):.3f} | "
                    f"BS_moved={np.percentile(n_bsm,95):.1f}/{max(n_bsm)}"
                )

            # Single-layer pre-registered peak: 31B L40 / 26B L24 -> 12B L35
            pi = spec["peak_idx"]
            p1 = precompute_pca(Xt_sh[pi], X12_sh[2], X_ns[pi], X_bs[pi], k=256)
            tns1, tbs1 = map_test(p1, mode="rot")
            r1 = eval_scores(clf_l35.score([tns1]), clf_l35.score([tbs1]), k_ns, k_bs)
            print(
                f"  [SINGLE {spec['peak_name']:16s} | {anc_label:20s}] "
                f"Plain={r1['auc_pl']:.4f} ({r1['pr_pl'][0]}/24) | "
                f"Implied={r1['auc_im']:.4f} ({r1['pr_im'][0]}/24) | "
                f"BS_pool={r1['auc_bs_pooled']:.4f} BS_delta={r1['auc_bs_delta']:.4f} moved={r1['bs_moved'][0]}/48"
            )

        # Direct internal geometry at peak layer
        Xp = X_ns[spec["peak_idx"]]
        ns_idx = {k: i for i, k in enumerate(k_ns)}
        diffs, sc_ids = [], []
        for snum in range(9, 17):
            sc = f"NS-{snum:02d}"
            for kv in [1, 3, 6]:
                v = Xp[ns_idx[f"{sc}|k{kv}|resolved"]] - Xp[ns_idx[f"{sc}|k{kv}|open"]]
                diffs.append(v / (np.linalg.norm(v) + 1e-12))
                sc_ids.append(sc)
        D = np.vstack(diffs)
        Cmat = D @ D.T
        same_sc = [Cmat[i, j] for i in range(len(diffs)) for j in range(i + 1, len(diffs)) if sc_ids[i] == sc_ids[j]]
        diff_sc = [Cmat[i, j] for i in range(len(diffs)) for j in range(i + 1, len(diffs)) if sc_ids[i] != sc_ids[j]]
        print(
            f"  [INTERNAL GEOMETRY {spec['peak_name'].split('->')[0]}] "
            f"implied twin-diff cos: within-scen={np.mean(same_sc):+.3f} ({sum(x>0 for x in same_sc)}/{len(same_sc)} >0) | "
            f"across-scen={np.mean(diff_sc):+.3f} ({sum(x>0 for x in diff_sc)}/{len(diff_sc)} >0)"
        )

        # Logits analysis
        analyze_logits(spec)


if __name__ == "__main__":
    main()
