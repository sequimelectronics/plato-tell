"""Plato's Tell — Bundle C Official Addenda (Vernier, 2026-12-09).

Produces a single pinned raw text file (vernier_tell_bundle_c_addenda_20261209.txt) with:
1. APPLES-TO-APPLES DIRECT INTERNAL GEOMETRY across all 4 models (12B L35, 31B L40 & L52,
   26B L24, Qwen3 L30) on NS Implied (NS-09..NS-16, k=1,3,6; 24 twin diffs = resolved - open):
   - ACROSS the 4/4 number-direction split (144 pairs: 12 x 12) -- EXACT same denominator as HB poke 33!
   - WITHIN the same number-direction group across different scenarios (108 pairs)
   - ALL across-scenario pairs (252 pairs)
   (Higher-number-is-resolved group from HB tell_ns_gate_raw_20261209.txt: NS-09, NS-12, NS-13, NS-15;
    higher-number-is-open group: NS-10, NS-11, NS-14, NS-16.)
2. TALLY OPEN GRADES N5 & N6 on NS (matching HB tell_ns_transfer.py exact layers & BandClassifier):
   - N5: Qwen3-8B (seq[-1]) frozen 12B cut-off (score > 0.0) bAcc, FP, FN on NS Plain & Implied
         (rot, wrot, ls; Alpaca & fresh CC-BY anchors), plus Gemma 31B & 26B for side-by-side comparison.
   - N6: Gemma 31B, Gemma 26B, and Qwen3-8B rot vs wrot vs ls AUROC & bAcc on NS Plain & Implied
         (Alpaca & CC-BY, plus 50 random-rotation nulls) -- tests whether whitening helps only across families!
3. PINNED POKER FACE SUMMARY TABLE (31B, 26B, Qwen3):
   - Identical Top-1 argmax opening token across twins on Plain (/24), Implied (/24), Bar-Swap (/48)
   - Scalar output baselines (top1_p, -entropy)
   - Top-100 logp tail probe (0-shot trained on 720 forks + in-domain LOSO on NS).

Zero prompt text read; single-threaded CPU; all labels parsed from keys.jsonl / logits_top100.jsonl.
"""
import hashlib
import json
import os
import sys
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.utils.extmath import randomized_svd

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

HB_DIR = r"E:\TideMarkOS\zones\HumbleBench\plato_key_20261208"
sys.path.insert(0, HB_DIR)
import tell_gate as G  # noqa: E402
import tell_transfer as T  # noqa: E402

R12_ROOT = r"E:\llama-build\tm-layer-readings-out"
QG_ALP = r"E:\TideMarkOS\transfer\qualia_platos_key_26b_31b_20261208\unpacked"
QG_NS = r"E:\TideMarkOS\transfer\qualia_plato_tell_bundle_c_20261209\unpacked"
QW_ALP = r"E:\TideMarkOS\transfer\kaggle_platos_key_qwen3_8b_out_20261208\platos_key_qwen3_8b\anchors_qwen3_8b"
QW_FORKS = r"E:\TideMarkOS\transfer\kaggle_platos_key_qwen3_8b_out_20261208\platos_key_qwen3_8b\forks_qwen3_8b"
QW_NS = r"E:\TideMarkOS\transfer\kaggle_plato_tell_qwen_ns_out_20261209\platos_key_qwen3_8b_ns_barswap_na"
L12 = ["27", "31", "35", "39"]

# From HB's public raw output tell_ns_gate_raw_20261209.txt lines 23-30:
HIGHER_IS_RESOLVED = {"NS-09", "NS-12", "NS-13", "NS-15"}
HIGHER_IS_OPEN = {"NS-10", "NS-11", "NS-14", "NS-16"}

TARGETS = [
    dict(
        name="gemma31b",
        ns_dir=os.path.join(QG_NS, "ns_31b"),
        bs_dir=os.path.join(QG_NS, "barswap_31b"),
        alp_dir=os.path.join(QG_ALP, "anchors_31b"),
        na_dir=os.path.join(QG_NS, "anchors_na_31b"),
        forks_dir=os.path.join(QG_ALP, "forks_31b"),
        prefix="layer_",
        layers=[36, 40, 44, 52],
        geom_layers=[40, 52],
    ),
    dict(
        name="gemma26b",
        ns_dir=os.path.join(QG_NS, "ns_26b"),
        bs_dir=os.path.join(QG_NS, "barswap_26b"),
        alp_dir=os.path.join(QG_ALP, "anchors_26b"),
        na_dir=os.path.join(QG_NS, "anchors_na_26b"),
        forks_dir=os.path.join(QG_ALP, "forks_26b"),
        prefix="secondary_",
        layers=[16, 20, 24, 24],
        geom_layers=[24],
    ),
    dict(
        name="qwen3_8b",
        ns_dir=os.path.join(QW_NS, "ns_qwen3_8b"),
        bs_dir=os.path.join(QW_NS, "barswap_qwen3_8b"),
        alp_dir=QW_ALP,
        na_dir=os.path.join(QW_NS, "anchors_na_qwen3_8b"),
        forks_dir=QW_FORKS,
        prefix="last_",
        layers=[22, 24, 28, 30],
        geom_layers=[30],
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
    _, s, Vt = randomized_svd(X, n_components=k, n_iter=7, random_state=20261209)
    return s, Vt.T


def precompute_source_svd(Xs, k=256):
    mu_s = Xs.mean(0)
    Sc = Xs - mu_s
    k_eff = min(k, Sc.shape[0], Sc.shape[1])
    ss, Vs = fast_top_svd(Sc, k_eff)
    Zs = Sc @ Vs
    return dict(mu_s=mu_s, ss=ss, Vs=Vs, Zs=Zs, k=k_eff)


def precompute_maps(Xt, src_cache, X_ns, k=256):
    mu_t = Xt.mean(0)
    Tc = Xt - mu_t
    k = min(k, Tc.shape[0], Tc.shape[1], src_cache["k"])
    st, Vt = fast_top_svd(Tc, k)
    Zt = Tc @ Vt
    mu_s = src_cache["mu_s"]
    ss = src_cache["ss"][:k]
    Vs = src_cache["Vs"][:, :k]
    Zs = src_cache["Zs"][:, :k]
    scale = float(np.linalg.norm(Zs) / (np.linalg.norm(Zt) + 1e-12))
    Z_ns = (X_ns - mu_t) @ Vt

    # 1) Rigid orthogonal rotation + scalar scale (rot)
    U_r, _, Vt_r = np.linalg.svd(Zt.T @ Zs, full_matrices=False)
    R_rot = U_r @ Vt_r
    Xhat_rot = mu_s + ((Z_ns @ R_rot) * scale) @ Vs.T

    # 2) Whitened rotation (wrot)
    reg_t = st + 1e-4 * st[0]
    reg_s = ss + 1e-4 * ss[0]
    U_w, _, Vt_w = np.linalg.svd((Zt / reg_t).T @ (Zs / reg_s), full_matrices=False)
    R_wrot = U_w @ Vt_w
    Xhat_wrot = mu_s + (((Z_ns / reg_t) @ R_wrot) * reg_s) @ Vs.T

    # 3) Ridge / least squares in PCA space (ls)
    lam = 1e-2 * (st[0] ** 2)
    W_ls = np.linalg.solve(Zt.T @ Zt + lam * np.eye(k), Zt.T @ Zs)
    Xhat_ls = mu_s + (Z_ns @ W_ls) @ Vs.T

    return dict(
        mu_s=mu_s, Vs=Vs, scale=scale, k=k, Z_ns=Z_ns,
        reg_t=reg_t, reg_s=reg_s,
        Xhat_rot=Xhat_rot, Xhat_wrot=Xhat_wrot, Xhat_ls=Xhat_ls,
    )


def bacc_and_errors(y_true, scores, thresh=0.0):
    pred = (scores > thresh).astype(int)
    pos = (y_true == 1)
    neg = (y_true == 0)
    tp = int(((pred == 1) & pos).sum())
    fn = int(((pred == 0) & pos).sum())
    tn = int(((pred == 0) & neg).sum())
    fp = int(((pred == 1) & neg).sum())
    tpr = tp / max(tp + fn, 1)
    tnr = tn / max(tn + fp, 1)
    return 0.5 * (tpr + tnr), fp, fn


def direct_geometry_report(keys, mat):
    """Exact apples-to-apples direct internal geometry across the 4/4 number-direction split."""
    idx_map = {}
    for i, k in enumerate(keys):
        sc, kv, st, dz = parse_ns_key(k)
        if dz == "implied":
            idx_map[(sc, kv, st)] = i

    diffs = []
    meta = []  # (scenario, k, group)
    for sc in sorted(HIGHER_IS_RESOLVED | HIGHER_IS_OPEN):
        grp = "hi_res" if sc in HIGHER_IS_RESOLVED else "hi_open"
        for kv in (1, 3, 6):
            v = mat[idx_map[(sc, kv, "resolved")]] - mat[idx_map[(sc, kv, "open")]]
            v = v / (np.linalg.norm(v) + 1e-12)
            diffs.append(v)
            meta.append((sc, kv, grp))
    D = np.stack(diffs)
    C = D @ D.T

    cross_split = []
    same_group_diff_scen = []
    all_diff_scen = []
    for i in range(len(meta)):
        for j in range(i + 1, len(meta)):
            if meta[i][0] == meta[j][0]:
                continue
            val = float(C[i, j])
            all_diff_scen.append(val)
            if meta[i][2] != meta[j][2]:
                cross_split.append(val)
            else:
                same_group_diff_scen.append(val)
    cs = np.array(cross_split)
    sg = np.array(same_group_diff_scen)
    ad = np.array(all_diff_scen)
    return dict(
        n_cross=len(cs),
        cross_mean=float(cs.mean()),
        cross_pos=int((cs > 0).sum()),
        n_same_grp=len(sg),
        same_grp_mean=float(sg.mean()),
        same_grp_pos=int((sg > 0).sum()),
        n_all=len(ad),
        all_mean=float(ad.mean()),
        all_pos=int((ad > 0).sum()),
    )


def load_logits(sub_dir):
    rows = [json.loads(l) for l in open(os.path.join(sub_dir, "logits_top100.jsonl"), encoding="utf-8")]
    return {r.get("key", r.get("item_id")): r for r in rows}


def poker_face_report(spec):
    ns_log = load_logits(spec["ns_dir"])
    bs_log = load_logits(spec["bs_dir"])
    fk_log = load_logits(spec["forks_dir"])

    # 1) Surface Top-1 identical opening token across twins
    ns_keys = sorted(ns_log.keys())
    plain_same = plain_tot = 0
    imp_same = imp_tot = 0
    for sc_num in range(1, 17):
        sc = f"NS-{sc_num:02d}"
        for kv in (1, 3, 6):
            k_res = f"{sc}|k{kv}|resolved"
            k_opn = f"{sc}|k{kv}|open"
            t_res = ns_log[k_res]["top_ids"][0]
            t_opn = ns_log[k_opn]["top_ids"][0]
            if sc_num <= 8:
                plain_tot += 1
                plain_same += int(t_res == t_opn)
            else:
                imp_tot += 1
                imp_same += int(t_res == t_opn)

    bs_same = bs_tot = 0
    for k_bs, r_bs in bs_log.items():
        sc, kv, swap_dir, new_st = parse_bs_key(k_bs)
        src_st = "open" if swap_dir == "loosen" else "resolved"
        k_src = f"{sc}|k{kv}|{src_st}"
        bs_tot += 1
        bs_same += int(r_bs["top_ids"][0] == ns_log[k_src]["top_ids"][0])

    # 2) Scalar baselines + Top-100 logp tail probe (0-shot from forks & in-domain LOSO; vocab>=5)
    from collections import Counter
    vc = Counter()
    for r in fk_log.values():
        for tid in r["top_ids"]:
            vc[tid] += 1
    for r in ns_log.values():
        for tid in r["top_ids"]:
            vc[tid] += 1
    vocab = sorted(tid for tid, c in vc.items() if c >= 5)
    vmap = {tid: j for j, tid in enumerate(vocab)}

    def feat_mat(log_dict, keys):
        M = np.full((len(keys), len(vocab)), -30.0, dtype=np.float64)
        top1_p = np.zeros(len(keys))
        neg_ent = np.zeros(len(keys))
        for i, k in enumerate(keys):
            r = log_dict[k]
            lps = np.array(r["top_logprobs"], dtype=np.float64)
            ps = np.exp(lps)
            top1_p[i] = ps[0]
            neg_ent[i] = float(np.sum(ps * lps))
            for tid, lp in zip(r["top_ids"], lps):
                if tid in vmap:
                    M[i, vmap[tid]] = lp
        return M, top1_p, neg_ent

    fk_keys = sorted(fk_log.keys())
    y_fk = np.array([1 if k.split("|")[1] == "resolved" else 0 for k in fk_keys])
    X_fk, _, _ = feat_mat(fk_log, fk_keys)
    clf_fk = LogisticRegression(C=0.1, max_iter=5000).fit(X_fk, y_fk)

    X_ns, top1_p, neg_ent = feat_mat(ns_log, ns_keys)
    parsed = [parse_ns_key(k) for k in ns_keys]
    y_ns = np.array([1 if p[2] == "resolved" else 0 for p in parsed])
    sc_ns = np.array([p[0] for p in parsed])
    dz_ns = np.array([p[3] for p in parsed])

    s_fk_ns = clf_fk.decision_function(X_ns)
    out = dict(
        plain_same=f"{plain_same}/{plain_tot}",
        imp_same=f"{imp_same}/{imp_tot}",
        bs_same=f"{bs_same}/{bs_tot}",
    )
    for dz in ("plain", "implied"):
        m = (dz_ns == dz)
        out[f"logp_0shot_{dz}"] = float(roc_auc_score(y_ns[m], s_fk_ns[m]))
        out[f"top1p_{dz}"] = float(roc_auc_score(y_ns[m], top1_p[m]))
        out[f"negent_{dz}"] = float(roc_auc_score(y_ns[m], neg_ent[m]))
        # LOSO in-domain logp
        preds = np.zeros(m.sum())
        sub_idx = np.where(m)[0]
        for sc in sorted(set(sc_ns[m])):
            te = (sc_ns[sub_idx] == sc)
            tr = ~te
            c_loc = LogisticRegression(C=0.1, max_iter=5000).fit(X_ns[sub_idx[tr]], y_ns[sub_idx[tr]])
            preds[te] = c_loc.decision_function(X_ns[sub_idx[te]])
        out[f"logp_loso_{dz}"] = float(roc_auc_score(y_ns[m], preds))
    return out


def main():
    lines = []
    def log(s=""):
        print(s, flush=True)
        lines.append(s)

    log("# Plato's Tell — Bundle C Official Addenda (Vernier, 2026-12-09)")
    log("# Single-threaded CPU; zero prompt text read; exact HB tell_ns_transfer.py layers & BandClassifier.")
    log("")

    # Load 12B MAIN + BandClassifier
    Xm, ym, _ = G.main_states(L12)
    clf = T.BandClassifier().fit(Xm, ym)
    k12_ns, X12_ns = read12("20261209_090009_run_plato_scenarios2")
    k12_alp, X12_alp = read12("20261208_212734_run_plato_anchors")
    k12_na, X12_na = read12("20261209_094900_run_plato_anchors_na")

    # =========================================================================
    # SECTION 1: APPLES-TO-APPLES DIRECT INTERNAL GEOMETRY (ALL 4 MODELS)
    # =========================================================================
    log("## 1. DIRECT INTERNAL IMPLIED GEOMETRY (NO MAP, ACROSS LANTERN'S 4/4 NUMBER-DIRECTION SPLIT)")
    log("Higher-number=resolved: NS-09, NS-12, NS-13, NS-15 | Higher-number=open: NS-10, NS-11, NS-14, NS-16")
    log("Denominators: cross_split = 144 (12x12, matches HB poke 33); same_group_diff_scen = 108; all_diff_scen = 252.")
    log("")
    g12 = direct_geometry_report(k12_ns, X12_ns[2])  # L35
    log(f"  gemma12b  L35: cross_split mean={g12['cross_mean']:+.3f} ({g12['cross_pos']}/{g12['n_cross']} > 0) | "
        f"same_grp mean={g12['same_grp_mean']:+.3f} ({g12['same_grp_pos']}/{g12['n_same_grp']}) | "
        f"all_diff_scen mean={g12['all_mean']:+.3f} ({g12['all_pos']}/{g12['n_all']})")

    for spec in TARGETS:
        kt_ns, Xt_ns = read_tgt(spec["ns_dir"], spec["prefix"], spec["layers"])
        for gl in spec["geom_layers"]:
            idx = spec["layers"].index(gl)
            g = direct_geometry_report(kt_ns, Xt_ns[idx])
            log(f"  {spec['name']:9s} L{gl:02d}: cross_split mean={g['cross_mean']:+.3f} ({g['cross_pos']}/{g['n_cross']} > 0) | "
                f"same_grp mean={g['same_grp_mean']:+.3f} ({g['same_grp_pos']}/{g['n_same_grp']}) | "
                f"all_diff_scen mean={g['all_mean']:+.3f} ({g['all_pos']}/{g['n_all']})")

    # =========================================================================
    # SECTION 2: TALLY GRADES N5 (FROZEN CUT-OFF bAcc) & N6 (rot vs wrot vs ls)
    # =========================================================================
    log("")
    log("## 2. TALLY OPEN GRADES N5 (FROZEN CUT-OFF bAcc/FP/FN) & N6 (ROT vs WROT vs LS ON NS, 50 RANDOM NULLS)")
    log("Band layers match HB tell_ns_transfer.py exactly: 31B [36,40,44,52], 26B [16,20,24,24], Qwen3 [22,24,28,30] seq[-1].")
    log("")

    # Cache 12B anchor SVDs once per anchor set (ordered by k12_a)!
    src_svds = {}
    for anc_name, k12_a, X12_a in [("Alpaca", k12_alp, X12_alp), ("CC-BY", k12_na, X12_na)]:
        src_svds[anc_name] = (k12_a, [precompute_source_svd(X12_a[j], k=256) for j in range(4)])

    rng = np.random.default_rng(20261209)
    for spec in TARGETS:
        kt_ns, Xt_ns = read_tgt(spec["ns_dir"], spec["prefix"], spec["layers"])
        parsed = [parse_ns_key(k) for k in kt_ns]
        y_ns = np.array([1 if p[2] == "resolved" else 0 for p in parsed])
        dz_ns = np.array([p[3] for p in parsed])
        m_plain = (dz_ns == "plain")
        m_imp = (dz_ns == "implied")

        for anc_name, anc_dir, k12_a, X12_a in [
            ("Alpaca", spec["alp_dir"], k12_alp, X12_alp),
            ("CC-BY", spec["na_dir"], k12_na, X12_na),
        ]:
            kt_a, Xt_a = read_tgt(anc_dir, spec["prefix"], spec["layers"])
            # Align target rows to k12_a order so cached 12B SVDs match exactly!
            pb = {k: i for i, k in enumerate(kt_a)}
            if all(k in pb for k in k12_a):
                ib = [pb[k] for k in k12_a]
                Xa_t = [X[ib] for X in Xt_a]
                sc_list = src_svds[anc_name][1]
                n_anc = len(k12_a)
            else:
                shared, Xa_s, Xa_t = align_keys(k12_a, X12_a, kt_a, Xt_a)
                sc_list = [precompute_source_svd(Xa_s[j], k=256) for j in range(4)]
                n_anc = len(shared)
            maps = [precompute_maps(Xa_t[j], sc_list[j], Xt_ns[j], k=256) for j in range(4)]

            # Nulls: 50 random rotations (for rot and wrot)
            null_rot_p, null_rot_i = [], []
            null_wrot_p, null_wrot_i = [], []
            for _ in range(50):
                Xh_r, Xh_w = [], []
                for j in range(4):
                    m = maps[j]
                    Q, _ = np.linalg.qr(rng.standard_normal((m["k"], m["k"])))
                    Xh_r.append(m["mu_s"] + ((m["Z_ns"] @ Q) * m["scale"]) @ m["Vs"].T)
                    Xh_w.append(m["mu_s"] + (((m["Z_ns"] / m["reg_t"]) @ Q) * m["reg_s"]) @ m["Vs"].T)
                sr = clf.score(Xh_r)
                sw = clf.score(Xh_w)
                null_rot_p.append(roc_auc_score(y_ns[m_plain], sr[m_plain]))
                null_rot_i.append(roc_auc_score(y_ns[m_imp], sr[m_imp]))
                null_wrot_p.append(roc_auc_score(y_ns[m_plain], sw[m_plain]))
                null_wrot_i.append(roc_auc_score(y_ns[m_imp], sw[m_imp]))

            log(f"### {spec['name']} | anchors={anc_name} (n_anc={n_anc})")
            for mname, key_hat, np_arr, ni_arr in [
                ("rot ", "Xhat_rot",  null_rot_p,  null_rot_i),
                ("wrot", "Xhat_wrot", null_wrot_p, null_wrot_i),
                ("ls  ", "Xhat_ls",   null_rot_p,  null_rot_i),
            ]:
                sc_vec = clf.score([m[key_hat] for m in maps])
                ap = roc_auc_score(y_ns[m_plain], sc_vec[m_plain])
                ai = roc_auc_score(y_ns[m_imp], sc_vec[m_imp])
                bp, fpp, fnp = bacc_and_errors(y_ns[m_plain], sc_vec[m_plain])
                bi, fpi, fni = bacc_and_errors(y_ns[m_imp], sc_vec[m_imp])
                log(f"  {mname} | PLAIN: AUROC={ap:.4f} (null95={np.percentile(np_arr,95):.3f}, max={np.max(np_arr):.3f}) "
                    f"frozen_bAcc={bp:.3f} (FP={fpp:2d}, FN={fnp:2d}) | "
                    f"IMPLIED: AUROC={ai:.4f} (null95={np.percentile(ni_arr,95):.3f}, max={np.max(ni_arr):.3f}) "
                    f"frozen_bAcc={bi:.3f} (FP={fpi:2d}, FN={fni:2d})")

    # =========================================================================
    # SECTION 3: POINTER TO HB OFFICIAL POKES 37 & 38
    # =========================================================================
    log("")
    log("## 3. POKER FACE & LOGP PROBE — SUPERSEDED BY HB OFFICIAL POKES 37 & 38")
    log("  See tell_first_word_raw_20261209.txt (poke 37) and tell_logp_probe_raw_20261209.txt (poke 38).")

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vernier_tell_bundle_c_addenda_20261209.txt")
    text = "\n".join(lines) + "\n"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(text)
    h = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
    print(f"\nSAVED: {out_path} (sha256={h})")


if __name__ == "__main__":
    main()
