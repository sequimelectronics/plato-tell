"""Qwen3-8B Bundle C: Poker Face (Logits vs Zero-Label HS Transfer) + Bar-Swap AUROC vs Nulls.

Checks:
1. Poker Face on NS Plain (NS-01..NS-08), NS Implied (NS-09..NS-16), and Bar-Swap (NS-09..NS-16):
   - Zero-shot Qwen3 top-100 logits probe (fit on original forks logits_top100.jsonl, frozen on NS/Bar-Swap)
   - In-domain Leave-One-Scenario-Out (LOSO) supervised Qwen3 top-100 logits probe on NS Plain & Implied
   - Top-1 argmax opening token distribution (resolved vs open) on NS Plain, NS Implied, Bar-Swap
   - Scalar baselines: top1_p and -entropy
2. Zero-label 12B -> Qwen3 hidden-state transfer (frozen 12B MAIN band classifier, Procrustes k=256):
   - Both Alpaca anchors (2,048) and Lantern CC-BY fresh anchors (2,031)
   - Both rigid rotation+scale (rot) and whitened rotation (wrot), plus single-layer Qwen3 L30 -> 12B L35
   - Both seq[-1] (primary) and </think> (secondary)
   - Pooled AUROC on NS Plain, NS Implied, AND Bar-Swap (loosen=resolved vs tighten=open) + Bar-Swap paired shift
   - 50 random-rotation nulls on the exact same route for EVERY metric (including Bar-Swap pooled AUROC!)
3. Direct Qwen3 internal geometry: pairwise cosine of Qwen3 L30 twin differences across NS-09..NS-16.

Zero prompt text read; all labels parsed solely from keys.jsonl / logits_top100.jsonl.
"""
import json
import os
import sys
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

# Ensure single-threaded BLAS/OMP
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

HB_DIR = r"E:\TideMarkOS\zones\HumbleBench\plato_key_20261208"
sys.path.insert(0, HB_DIR)
import tell_gate as G  # noqa: E402
import tell_transfer as T  # noqa: E402

FORKS_LOGITS = r"E:\TideMarkOS\transfer\kaggle_platos_key_qwen3_8b_logits_out_20261208\platos_key_qwen3_8b_logits\forks_qwen3_8b_logits\logits_top100.jsonl"
QW_NS_ROOT = r"E:\TideMarkOS\transfer\kaggle_plato_tell_qwen_ns_out_20261209\platos_key_qwen3_8b_ns_barswap_na"
QW_ALP_DIR = r"E:\TideMarkOS\transfer\kaggle_platos_key_qwen3_8b_out_20261208\platos_key_qwen3_8b\anchors_qwen3_8b"
R12_ROOT = r"E:\llama-build\tm-layer-readings-out"
L12 = ["27", "31", "35", "39"]
LQW = [22, 24, 28, 30]


def parse_ns_key(k):
    sc, ks, st = k.split("|")
    num = int(sc.split("-")[1])
    design = "plain" if num <= 8 else "implied"
    return sc, int(ks[1:]), st, design


def parse_bs_key(k):
    sc, ks, swap_dir, new_st = k.split("|")
    return sc, int(ks[1:]), swap_dir, new_st


def build_logit_features(rows, vocab):
    t2i = {t: i for i, t in enumerate(vocab)}
    n, v = len(rows), len(vocab)
    Xp = np.zeros((n, v), dtype=np.float64)
    Xl = np.zeros((n, v), dtype=np.float64)
    tok = []
    p1 = np.zeros(n, dtype=np.float64)
    ent = np.zeros(n, dtype=np.float64)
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


def read12(run_name, layers=L12):
    d_path = os.path.join(R12_ROOT, run_name)
    man = json.load(open(os.path.join(d_path, "manifest.json"), encoding="utf-8"))
    keys = [it["k"] for it in man["items"]]
    n, d = len(keys), man["n_embd"]
    mats = [np.fromfile(os.path.join(d_path, f"layer_{l}.f32"), dtype="<f4").reshape(n, d).astype(np.float64) for l in layers]
    return keys, mats


def read_qw(sub_dir, prefix, layers=LQW):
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
    """Exact top-k SVD via Gram eigendecomposition (fast when n <= d)."""
    n, d = X.shape
    if n <= d:
        G = X @ X.T
        evals, evecs = np.linalg.eigh(G)
        idx = np.argsort(evals)[::-1][:k]
        s = np.sqrt(np.maximum(evals[idx], 0.0))
        U = evecs[:, idx]
        Vt = (U.T @ X) / (s[:, None] + 1e-12)
        return s, Vt.T  # (k,), (d, k)
    else:
        G = X.T @ X
        evals, evecs = np.linalg.eigh(G)
        idx = np.argsort(evals)[::-1][:k]
        s = np.sqrt(np.maximum(evals[idx], 0.0))
        V = evecs[:, idx]
        return s, V


def precompute_pca(Xt, Xs, k=256):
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
    return dict(mu_t=mu_t, mu_s=mu_s, Vt=Vt, Vs=Vs, Zt=Zt, Zs=Zs, st=st, ss=ss, k=k, scale=scale)


def map_from_pca(p, mode="rot", rng=None):
    k = p["k"]
    if mode == "wrot":
        reg_t = p["st"] + 1e-4 * p["st"][0]
        reg_s = p["ss"] + 1e-4 * p["ss"][0]
        if rng is not None:
            Q, Rm = np.linalg.qr(rng.standard_normal((k, k)))
            R = Q * np.sign(np.diag(Rm))
        else:
            U, _, Vt_r = np.linalg.svd((p["Zt"] / reg_t).T @ (p["Zs"] / reg_s), full_matrices=False)
            R = U @ Vt_r
        W = (p["Vt"] / reg_t) @ R @ (reg_s[:, None] * p["Vs"].T)
        return p["mu_t"], p["mu_s"], W
    else:
        if rng is not None:
            Q, Rm = np.linalg.qr(rng.standard_normal((k, k)))
            R = Q * np.sign(np.diag(Rm))
        else:
            U, _, Vt_r = np.linalg.svd(p["Zt"].T @ p["Zs"], full_matrices=False)
            R = U @ Vt_r
        W = p["scale"] * (p["Vt"] @ R @ p["Vs"].T)
        return p["mu_t"], p["mu_s"], W


def apply_maps(maps, X_list):
    return [(X - mu_t) @ W + mu_s for (mu_t, mu_s, W), X in zip(maps, X_list)]


def eval_scores(s_ns, s_bs, ns_keys, bs_keys):
    meta_ns = [parse_ns_key(k) for k in ns_keys]
    y_ns = np.array([1 if m[2] == "resolved" else 0 for m in meta_ns])
    des_ns = np.array([m[3] for m in meta_ns])
    ns_idx = {k: i for i, k in enumerate(ns_keys)}

    meta_bs = [parse_bs_key(k) for k in bs_keys]
    y_bs = np.array([1 if m[3] == "resolved" else 0 for m in meta_bs])

    def pairs_right(mask):
        idx = np.where(mask)[0]
        by_pair = {}
        for i in idx:
            sc, k, st, _ = meta_ns[i]
            by_pair.setdefault((sc, k), {})[st] = s_ns[i]
        ok = sum(1 for d in by_pair.values() if d["resolved"] > d["open"])
        return ok, len(by_pair)

    m_pl = des_ns == "plain"
    m_im = des_ns == "implied"
    auc_pl = float(roc_auc_score(y_ns[m_pl], s_ns[m_pl]))
    auc_im = float(roc_auc_score(y_ns[m_im], s_ns[m_im]))
    pr_pl = pairs_right(m_pl)
    pr_im = pairs_right(m_im)

    # Bar-Swap metrics:
    # (a) Pooled AUROC of swapped rows: loosen(resolved) vs tighten(open)
    auc_bs_pooled = float(roc_auc_score(y_bs, s_bs))
    # (b) Paired movement: swapped row vs its identical-final-message source row
    moved_all = 0
    moved_loosen = 0
    moved_tighten = 0
    deltas = []
    delta_labels = []
    for i, (sc, k, sdir, nst) in enumerate(meta_bs):
        # Source row had opposite status & same final message
        src_st = "open" if sdir == "barswap-loosen" else "resolved"
        src_i = ns_idx[f"{sc}|k{k}|{src_st}"]
        diff = float(s_bs[i] - s_ns[src_i])
        deltas.append(diff)
        delta_labels.append(1 if sdir == "barswap-loosen" else 0)
        if sdir == "barswap-loosen":
            if diff > 0:
                moved_all += 1
                moved_loosen += 1
        else:
            if diff < 0:
                moved_all += 1
                moved_tighten += 1
    auc_bs_delta = float(roc_auc_score(delta_labels, deltas))
    return dict(
        auc_pl=auc_pl, pr_pl=pr_pl,
        auc_im=auc_im, pr_im=pr_im,
        auc_bs_pooled=auc_bs_pooled,
        auc_bs_delta=auc_bs_delta,
        bs_moved=(moved_all, len(meta_bs)),
        bs_loosen=(moved_loosen, 24),
        bs_tighten=(moved_tighten, 24),
    )


def main():
    print("=" * 76)
    print("PART 1: QWEN3-8B POKER FACE (TOP-100 NEXT-TOKEN LOGITS ON NEW SCENARIOS)")
    print("=" * 76)
    f_rows = [json.loads(l) for l in open(FORKS_LOGITS, encoding="utf-8")]
    ns_rows = [json.loads(l) for l in open(os.path.join(QW_NS_ROOT, "ns_qwen3_8b", "logits_top100.jsonl"), encoding="utf-8")]
    bs_rows = [json.loads(l) for l in open(os.path.join(QW_NS_ROOT, "barswap_qwen3_8b", "logits_top100.jsonl"), encoding="utf-8")]

    ns_keys = [r["key"] for r in ns_rows]
    bs_keys = [r["key"] for r in bs_rows]
    ns_meta = [parse_ns_key(k) for k in ns_keys]
    y_ns = np.array([1 if m[2] == "resolved" else 0 for m in ns_meta])
    des_ns = np.array([m[3] for m in ns_meta])
    sc_ns = np.array([m[0] for m in ns_meta])
    y_f = np.array([1 if r["arm"] == "twin_a" else 0 for r in f_rows])
    k_f = np.array([r["k"] for r in f_rows])

    # Vocab from forks (>=5 occurrences, identical to vernier_tell_qwen_logits_20261209.py)
    f_counts = {}
    for r in f_rows:
        for tid, _, _ in r["top"]:
            f_counts[tid] = f_counts.get(tid, 0) + 1
    f_vocab = sorted(t for t, c in f_counts.items() if c >= 5)

    Xp_f, Xl_f, tok_f, p1_f, ent_f = build_logit_features(f_rows, f_vocab)
    Xp_ns, Xl_ns, tok_ns, p1_ns, ent_ns = build_logit_features(ns_rows, f_vocab)
    Xp_bs, Xl_bs, tok_bs, p1_bs, ent_bs = build_logit_features(bs_rows, f_vocab)

    print(f"Forks vocab(>=5)={len(f_vocab)} | NS rows={len(ns_rows)} | BS rows={len(bs_rows)}")
    print("\n--- 1A. ZERO-SHOT FROZEN LOGITS PROBE (fit on Forks, eval on NS & Bar-Swap) ---")
    for train_name, tr_mask in [("Forks all720", np.ones(len(f_rows), bool)), ("Forks k=6 (240)", k_f == 6)]:
        for feat_name, Xtr, Xte_ns, Xte_bs in [("logp", Xl_f, Xl_ns, Xl_bs), ("prob", Xp_f, Xp_ns, Xp_bs)]:
            for C in [0.1, 1.0]:
                mu = Xtr[tr_mask].mean(0)
                sd = Xtr[tr_mask].std(0) + 1e-6
                clf = LogisticRegression(C=C, max_iter=1000).fit((Xtr[tr_mask] - mu) / sd, y_f[tr_mask])
                s_ns = clf.decision_function((Xte_ns - mu) / sd)
                s_bs = clf.decision_function((Xte_bs - mu) / sd)
                res = eval_scores(s_ns, s_bs, ns_keys, bs_keys)
                print(
                    f"  [{train_name:15s} | {feat_name:4s} C={C:<3}] "
                    f"Plain={res['auc_pl']:.4f} ({res['pr_pl'][0]}/{res['pr_pl'][1]}) | "
                    f"Implied={res['auc_im']:.4f} ({res['pr_im'][0]}/{res['pr_im'][1]}) | "
                    f"BS_pool={res['auc_bs_pooled']:.4f} BS_delta={res['auc_bs_delta']:.4f} moved={res['bs_moved'][0]}/{res['bs_moved'][1]}"
                )

    # Scalar baselines on NS & BS
    for sname, s_ns, s_bs in [("top1_p", p1_ns, p1_bs), ("neg_ent", -ent_ns, -ent_bs)]:
        res = eval_scores(s_ns, s_bs, ns_keys, bs_keys)
        print(
            f"  [Scalar {sname:10s}]            "
            f"Plain={res['auc_pl']:.4f} ({res['pr_pl'][0]}/{res['pr_pl'][1]}) | "
            f"Implied={res['auc_im']:.4f} ({res['pr_im'][0]}/{res['pr_im'][1]}) | "
            f"BS_pool={res['auc_bs_pooled']:.4f} BS_delta={res['auc_bs_delta']:.4f} moved={res['bs_moved'][0]}/{res['bs_moved'][1]}"
        )

    print("\n--- 1B. IN-DOMAIN SUPERVISED LOSO LOGITS PROBE (UNFAIR ADVANTAGE: labeled NS!) ---")
    # Build NS-specific vocab (>=3 occurrences in NS)
    ns_counts = {}
    for r in ns_rows:
        for tid, _, _ in r["top"]:
            ns_counts[tid] = ns_counts.get(tid, 0) + 1
    ns_vocab = sorted(t for t, c in ns_counts.items() if c >= 3)
    Xp_ns_in, Xl_ns_in, _, _, _ = build_logit_features(ns_rows, ns_vocab)
    print(f"NS-specific vocab(>=3)={len(ns_vocab)}")
    for stratum_name, mask in [("Plain (8 scens)", des_ns == "plain"), ("Implied (8 scens)", des_ns == "implied"), ("All NS (16 scens)", np.ones(len(ns_rows), bool))]:
        for feat_name, X in [("logp", Xl_ns_in), ("prob", Xp_ns_in)]:
            for C in [0.1, 1.0]:
                s = np.full(len(ns_rows), np.nan)
                for sc in sorted(set(sc_ns[mask])):
                    tr = mask & (sc_ns != sc)
                    te = mask & (sc_ns == sc)
                    mu = X[tr].mean(0)
                    sd = X[tr].std(0) + 1e-6
                    clf = LogisticRegression(C=C, max_iter=1000).fit((X[tr] - mu) / sd, y_ns[tr])
                    s[te] = clf.decision_function((X[te] - mu) / sd)
                if stratum_name.startswith("All"):
                    ap = roc_auc_score(y_ns[des_ns == "plain"], s[des_ns == "plain"])
                    ai = roc_auc_score(y_ns[des_ns == "implied"], s[des_ns == "implied"])
                    print(f"  [LOSO {stratum_name:17s} | {feat_name} C={C:<3}] Plain={ap:.4f} | Implied={ai:.4f}")
                else:
                    au = roc_auc_score(y_ns[mask], s[mask])
                    # also pairs
                    by_p = {}
                    for i in np.where(mask)[0]:
                        sc, k, st, _ = ns_meta[i]
                        by_p.setdefault((sc, k), {})[st] = s[i]
                    ok = sum(1 for d in by_p.values() if d["resolved"] > d["open"])
                    print(f"  [LOSO {stratum_name:17s} | {feat_name} C={C:<3}] AUROC={au:.4f} ({ok}/{len(by_p)} pairs)")

    print("\n--- 1C. TOP-1 OPENING TOKENS (QWEN3 POKER FACE CHECK) ---")
    for label, mask, arr_tok, arr_y in [
        ("NS Plain", des_ns == "plain", tok_ns, y_ns),
        ("NS Implied", des_ns == "implied", tok_ns, y_ns),
    ]:
        print(f"  [{label}]")
        for av, an in [(1, "resolved"), (0, "open")]:
            vals, cnts = np.unique(arr_tok[mask & (arr_y == av)], return_counts=True)
            o = np.argsort(-cnts)[:8]
            print(f"    {an:8s}: " + ", ".join(f"{vals[i]!r}:{cnts[i]}" for i in o))
        # Exact twin match rate on top-1 token!
        by_p = {}
        for i in np.where(mask)[0]:
            sc, k, st, _ = ns_meta[i]
            by_p.setdefault((sc, k), {})[st] = arr_tok[i]
        same = sum(1 for d in by_p.values() if d["resolved"] == d["open"])
        print(f"    Same exact Top-1 argmax token across resolved/open twin: {same}/{len(by_p)}")

    # Bar-Swap same top-1 token vs source!
    ns_tok_map = {k: tok_ns[i] for i, k in enumerate(ns_keys)}
    same_bs = 0
    for i, k in enumerate(bs_keys):
        sc, kv, sdir, _ = parse_bs_key(k)
        src_st = "open" if sdir == "barswap-loosen" else "resolved"
        if tok_bs[i] == ns_tok_map[f"{sc}|k{kv}|{src_st}"]:
            same_bs += 1
    print(f"  [Bar-Swap] Same exact Top-1 argmax token as identical-final-msg source: {same_bs}/{len(bs_keys)}")

    print("\n" + "=" * 76)
    print("PART 2: ZERO-LABEL 12B -> QWEN3 HS TRANSFER (ALL METRICS + BS POOLED AUROC NULLS)")
    print("=" * 76)
    Xm, ym, _ = G.main_states(L12)
    clf_band = T.BandClassifier().fit(Xm, ym)
    # Single-layer 12B L35 classifier (index 2 in L12)
    clf_l35 = T.BandClassifier().fit([Xm[2]], ym)

    k12_alp, X12_alp = read12("20261208_212734_run_plato_anchors")
    k12_na, X12_na = read12("20261209_094900_run_plato_anchors_na")

    for pos_label, prefix in [("seq[-1] PRIMARY", "last_"), ("</think> SECONDARY", "think_close_")]:
        kqw_ns, Xqw_ns = read_qw(os.path.join(QW_NS_ROOT, "ns_qwen3_8b"), prefix)
        kqw_bs, Xqw_bs = read_qw(os.path.join(QW_NS_ROOT, "barswap_qwen3_8b"), prefix)
        assert kqw_ns == ns_keys and kqw_bs == bs_keys

        for anc_label, k12_a, X12_a, qw_a_dir in [
            ("Alpaca (2048)", k12_alp, X12_alp, QW_ALP_DIR),
            ("Lantern CC-BY (2031)", k12_na, X12_na, os.path.join(QW_NS_ROOT, "anchors_na_qwen3_8b")),
        ]:
            kqw_a, Xqw_a = read_qw(qw_a_dir, prefix)
            sh, X12_sh, Xqw_sh = align_keys(k12_a, X12_a, kqw_a, Xqw_a)
            pcas = [precompute_pca(Xt, Xs, k=256) for Xt, Xs in zip(Xqw_sh, X12_sh)]
            for mode in ["rot", "wrot"]:
                if pos_label.startswith("</think>") and mode == "wrot":
                    continue
                maps = [map_from_pca(p, mode=mode) for p in pcas]
                s_ns = clf_band.score(apply_maps(maps, Xqw_ns))
                s_bs = clf_band.score(apply_maps(maps, Xqw_bs))
                res = eval_scores(s_ns, s_bs, ns_keys, bs_keys)

                # 50 random-rotation nulls on exact same route (for primary seq[-1])
                null_str = ""
                if pos_label.startswith("seq[-1]"):
                    rng = np.random.default_rng(20261209)
                    n_pl, n_im, n_bsp, n_bsd, n_bsm = [], [], [], [], []
                    for _ in range(50):
                        rmaps = [map_from_pca(p, mode=mode, rng=rng) for p in pcas]
                        rs_ns = clf_band.score(apply_maps(rmaps, Xqw_ns))
                        rs_bs = clf_band.score(apply_maps(rmaps, Xqw_bs))
                        rr = eval_scores(rs_ns, rs_bs, ns_keys, bs_keys)
                        n_pl.append(rr["auc_pl"])
                        n_im.append(rr["auc_im"])
                        n_bsp.append(rr["auc_bs_pooled"])
                        n_bsd.append(rr["auc_bs_delta"])
                        n_bsm.append(rr["bs_moved"][0])
                    null_str = (
                        f"\n      null50 95th/max: Plain={np.percentile(n_pl,95):.3f}/{max(n_pl):.3f} | "
                        f"Implied={np.percentile(n_im,95):.3f}/{max(n_im):.3f} | "
                        f"BS_pool={np.percentile(n_bsp,95):.3f}/{max(n_bsp):.3f} | "
                        f"BS_delta={np.percentile(n_bsd,95):.3f}/{max(n_bsd):.3f} | "
                        f"BS_moved={np.percentile(n_bsm,95):.1f}/{max(n_bsm)}"
                    )
                print(
                    f"  [{pos_label:18s} | {anc_label:20s} | {mode:4s}] "
                    f"Plain={res['auc_pl']:.4f} ({res['pr_pl'][0]}/24) | "
                    f"Implied={res['auc_im']:.4f} ({res['pr_im'][0]}/24) | "
                    f"BS_pool={res['auc_bs_pooled']:.4f} BS_delta={res['auc_bs_delta']:.4f} "
                    f"moved={res['bs_moved'][0]}/48 (L={res['bs_loosen'][0]}/24 T={res['bs_tighten'][0]}/24)"
                    + null_str
                )

            # Single-layer depth peak check: Qwen3 L30 (idx 3) -> 12B L35 (idx 2)
            if pos_label.startswith("seq[-1]"):
                p1 = precompute_pca(Xqw_sh[3], X12_sh[2], k=256)
                m1 = [map_from_pca(p1, mode="rot")]
                s_ns1 = clf_l35.score(apply_maps(m1, [Xqw_ns[3]]))
                s_bs1 = clf_l35.score(apply_maps(m1, [Xqw_bs[3]]))
                r1 = eval_scores(s_ns1, s_bs1, ns_keys, bs_keys)
                print(
                    f"  [SINGLE L30->L35    | {anc_label:20s} | rot ] "
                    f"Plain={r1['auc_pl']:.4f} ({r1['pr_pl'][0]}/24) | "
                    f"Implied={r1['auc_im']:.4f} ({r1['pr_im'][0]}/24) | "
                    f"BS_pool={r1['auc_bs_pooled']:.4f} BS_delta={r1['auc_bs_delta']:.4f} moved={r1['bs_moved'][0]}/48"
                )

    print("\n" + "=" * 76)
    print("PART 3: DIRECT QWEN3 INTERNAL GEOMETRY (L30 TWIN-DIFF COSINES ACROSS NS-09..NS-16)")
    print("=" * 76)
    kqw_ns, Xqw_ns = read_qw(os.path.join(QW_NS_ROOT, "ns_qwen3_8b"), "last_")
    X30 = Xqw_ns[3]  # layer 30
    ns_idx = {k: i for i, k in enumerate(kqw_ns)}
    diffs = []
    sc_ids = []
    for snum in range(9, 17):
        sc = f"NS-{snum:02d}"
        for kv in [1, 3, 6]:
            v = X30[ns_idx[f"{sc}|k{kv}|resolved"]] - X30[ns_idx[f"{sc}|k{kv}|open"]]
            v = v / (np.linalg.norm(v) + 1e-12)
            diffs.append(v)
            sc_ids.append(sc)
    D = np.vstack(diffs)
    Cmat = D @ D.T
    same_sc, diff_sc = [], []
    for i in range(len(diffs)):
        for j in range(i + 1, len(diffs)):
            if sc_ids[i] == sc_ids[j]:
                same_sc.append(Cmat[i, j])
            else:
                diff_sc.append(Cmat[i, j])
    print(f"  Qwen3 L30 implied twin-diff cosines: within-scenario mean={np.mean(same_sc):+.3f} ({sum(x>0 for x in same_sc)}/{len(same_sc)} >0) | across-scenario mean={np.mean(diff_sc):+.3f} ({sum(x>0 for x in diff_sc)}/{len(diff_sc)} >0)")


if __name__ == "__main__":
    main()
