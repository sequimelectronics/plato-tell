"""The last three random-rotation families behind Tell 3.44 (l.399-401 + App A l.766, l.441, l.444), rerun with
SIGN-FIXED (exactly Haar) draws. HB lab, 2026-12-24. Same method as haar_others_hb_20261224.py: the producing code is
imported unchanged where it writes nothing; the OLD arm must reproduce the published log (MATCH, checked in
compare_tell344_release_hb_20261224b.py); the NEW arm patches only np.linalg.qr in-process (Q*s, s*R with s =
sign(diag(R)), s = 1 where 0). Same seeds and draw order. Each run writes its own log (refuses to overwrite).

PRODUCERS (found 12-24; read-only):
 (1) l.399-401 paired-count nulls (1,000 draws) and App A l.766 (50 draws): the released
     <REPO>/scripts/tell_ns_transfer.py (sha e5b0c5161948e841), main() called unchanged with N_NULL=1000 or 50
     and the 12-10 batch environment (PT_DATA, PT_PATHS copy; QG_NS from it = bundle C). Logs:
     <REPO>/raw/tell_ns_transfer_<t>_n1000_raw_20261210.txt and tell_ns_transfer_<t>_raw_20261209.txt.
     rng = default_rng(20261209) per target, one stream over alp then na (so the 50-draw run is its own run).
 (2) l.441 pooled bar-swap AUROC vs 50 random rotations: Vernier's <REPO>/vernier/
     vernier_tell_bundle_c_gemma_20261209.py (7a47ed96a4bae264; 31B, 26B; log raw/vernier_tell_bundle_c_gemma_20261209.txt)
     and vernier_tell_qwen_ns_pokerface_20261209.py (421f67e7e5b55dea; Qwen; log raw/vernier_tell_qwen_ns_pokerface_20261209.txt).
     Both main()s print only (no file writes; checked) and are called unchanged; rng = default_rng(20261209) fresh per
     (target, anchor set, map) cell.
 (3) l.444 Qwen whitened-map random maxima (0.759 -> 0.839, 0.764 -> 0.851): Vernier's
     vernier_tell_bundle_c_addenda_20261209.py (9b7014280ad66d1c), section 2 (log vernier/vernier_tell_bundle_c_addenda_20261209.txt).
     Its main() OVERWRITES its own log file, so it is NOT called: section 2 is re-run here with the module's own
     functions (read12, read_tgt, align_keys, parse_ns_key, bacc_and_errors, precompute_source_svd, precompute_maps,
     TARGETS) and the loop copied line for line (section 1 uses no rng; one rng = default_rng(20261209) over all targets
     and anchor sets, in TARGETS order, 50 draws each, one QR per layer, shared by rot and wrot).
Modes (plain python, not -I):  nsx <gemma31b|gemma26b|qwen3_8b> <1000|50> old|new   vgemma old|new   vqwen old|new   vadd old|new
"""
import hashlib
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import haar_others_hb_20261224 as H  # noqa: E402  (Tee, qr patch, module loader)

RSCR = r"<REPO>\scripts"
VDIR = r"<REPO>\vernier"
SHAS = {os.path.join(RSCR, "tell_ns_transfer.py"): "e5b0c5161948e841",
        os.path.join(VDIR, "vernier_tell_bundle_c_gemma_20261209.py"): "7a47ed96a4bae264",
        os.path.join(VDIR, "vernier_tell_qwen_ns_pokerface_20261209.py"): "421f67e7e5b55dea",
        os.path.join(VDIR, "vernier_tell_bundle_c_addenda_20261209.py"): "9b7014280ad66d1c"}
H.SHAS.update(SHAS)


def nsx(target, n):
    os.environ["PT_DATA"] = r"<REPO>\data"
    os.environ["PT_PATHS"] = H.PTPATHS
    os.environ["N_NULL"] = str(n)
    sys.path.insert(0, RSCR)
    M = H.load_module(os.path.join(RSCR, "tell_ns_transfer.py"), "tell_ns_transfer_release")
    sys.argv = ["tell_ns_transfer.py", target]
    M.main()


def vmain(fname, modname):
    sys.path.insert(0, H.KEYDIR)
    M = H.load_module(os.path.join(VDIR, fname), modname)
    M.main()


def vadd():
    sys.path.insert(0, H.KEYDIR)
    import tell_gate as G
    import tell_transfer as T
    from sklearn.metrics import roc_auc_score
    A = H.load_module(os.path.join(VDIR, "vernier_tell_bundle_c_addenda_20261209.py"), "vernier_addenda")

    def log(s=""):
        print(s, flush=True)

    Xm, ym, _ = G.main_states(A.L12)
    clf = T.BandClassifier().fit(Xm, ym)
    k12_alp, X12_alp = A.read12("20261208_212734_run_plato_anchors")
    k12_na, X12_na = A.read12("20261209_094900_run_plato_anchors_na")
    # ---- section 2, copied from the module's main() (lines 371-446), output lines identical
    src_svds = {}
    for anc_name, k12_a, X12_a in [("Alpaca", k12_alp, X12_alp), ("CC-BY", k12_na, X12_na)]:
        src_svds[anc_name] = (k12_a, [A.precompute_source_svd(X12_a[j], k=256) for j in range(4)])
    rng = np.random.default_rng(20261209)
    for spec in A.TARGETS:
        kt_ns, Xt_ns = A.read_tgt(spec["ns_dir"], spec["prefix"], spec["layers"])
        parsed = [A.parse_ns_key(k) for k in kt_ns]
        y_ns = np.array([1 if p[2] == "resolved" else 0 for p in parsed])
        dz_ns = np.array([p[3] for p in parsed])
        m_plain = (dz_ns == "plain")
        m_imp = (dz_ns == "implied")
        for anc_name, anc_dir, k12_a, X12_a in [("Alpaca", spec["alp_dir"], k12_alp, X12_alp), ("CC-BY", spec["na_dir"], k12_na, X12_na)]:
            kt_a, Xt_a = A.read_tgt(anc_dir, spec["prefix"], spec["layers"])
            pb = {k: i for i, k in enumerate(kt_a)}
            if all(k in pb for k in k12_a):
                ib = [pb[k] for k in k12_a]
                Xa_t = [X[ib] for X in Xt_a]
                sc_list = src_svds[anc_name][1]
                n_anc = len(k12_a)
            else:
                shared, Xa_s, Xa_t = A.align_keys(k12_a, X12_a, kt_a, Xt_a)
                sc_list = [A.precompute_source_svd(Xa_s[j], k=256) for j in range(4)]
                n_anc = len(shared)
            maps = [A.precompute_maps(Xa_t[j], sc_list[j], Xt_ns[j], k=256) for j in range(4)]
            null_rot_p, null_rot_i, null_wrot_p, null_wrot_i = [], [], [], []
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
            for mname, key_hat, np_arr, ni_arr in [("rot ", "Xhat_rot", null_rot_p, null_rot_i),
                                                   ("wrot", "Xhat_wrot", null_wrot_p, null_wrot_i),
                                                   ("ls  ", "Xhat_ls", null_rot_p, null_rot_i)]:
                sc_vec = clf.score([m[key_hat] for m in maps])
                ap = roc_auc_score(y_ns[m_plain], sc_vec[m_plain])
                ai = roc_auc_score(y_ns[m_imp], sc_vec[m_imp])
                bp, fpp, fnp = A.bacc_and_errors(y_ns[m_plain], sc_vec[m_plain])
                bi, fpi, fni = A.bacc_and_errors(y_ns[m_imp], sc_vec[m_imp])
                log(f"  {mname} | PLAIN: AUROC={ap:.4f} (null95={np.percentile(np_arr,95):.3f}, max={np.max(np_arr):.3f}) "
                    f"frozen_bAcc={bp:.3f} (FP={fpp:2d}, FN={fnp:2d}) | "
                    f"IMPLIED: AUROC={ai:.4f} (null95={np.percentile(ni_arr,95):.3f}, max={np.max(ni_arr):.3f}) "
                    f"frozen_bAcc={bi:.3f} (FP={fpi:2d}, FN={fni:2d})")
            del maps


def main():
    mode = sys.argv[1]
    rest = sys.argv[2:]
    arm = rest[-1]
    assert arm in ("old", "new")
    name = f"haar_more_{mode}_{'_'.join(rest)}_hb_raw_20261224.txt"
    sys.stdout = H.Tee(os.path.join(HERE, name))
    t0 = time.time()
    print(f"script {hashlib.sha256(open(os.path.abspath(__file__), 'rb').read()).hexdigest()[:16]} | helper "
          f"{hashlib.sha256(open(H.__file__, 'rb').read()).hexdigest()[:16]} | mode {' '.join(sys.argv[1:])} | "
          f"{time.strftime('%Y-%m-%d %H:%M:%S')} | OMP={os.environ.get('OMP_NUM_THREADS')}")
    H.arm_setup(arm)
    if mode == "nsx":
        nsx(rest[0], int(rest[1]))
    elif mode == "vgemma":
        vmain("vernier_tell_bundle_c_gemma_20261209.py", "vernier_gemma")
    elif mode == "vqwen":
        vmain("vernier_tell_qwen_ns_pokerface_20261209.py", "vernier_qwen")
    elif mode == "vadd":
        vadd()
    print(f"run time {time.time() - t0:.1f} s")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
