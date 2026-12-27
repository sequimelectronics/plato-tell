"""Every random-rotation null cell of the 12-19 run (R1 and R3, all targets and strata, plus R1 qwen3_8b_last from
run_random_scale_qwen_last.py) rerun with SIGN-FIXED, exactly Haar-uniform draws. HB lab, 2026-12-24.

WHY. Tally (12-24): tell_transfer.py l.108 and tell_random_scale.draw take Q = qr(standard_normal((256, 256)))[0] with no
sign fix. Without Q * sign(diag(R)) the draws are not exactly Haar-uniform (with numpy 2.4.2 every even-k draw has
det -1). The earlier exact-uniform rerun (haar_sign_check_hb_20261223.py, ledger tell-random-scale-haar) covered only
R1 31B.

HOW. Imports the pinned tell_random_scale_20261219.py (sha 8beb2e98..., asserted) and changes nothing in it. Each cell is
run twice, in separate processes, with the SAME seeds and draw order (R1 rng 20261208 per target; R3 one rng 20261209
over alp then na, exactly as S.r1 / S.r3 do):
  OLD arm: unpatched. It must reproduce the 12-19 raw log lines exactly (MATCH gate) and the saved 12-19 null arrays
           (out_random_scale/*.npz) exactly.
  NEW arm: np.linalg.qr is patched in-process to return (Q * s, s[:, None] * R) with s = sign(diag(R)) (s = 1 where 0),
           still an exact QR of the same matrix, so S.draw and the original tell_transfer randrot used by gate 1 both draw
           the same Haar rotations. Only the QR step changes.
qwen3_8b_last is added to tell_real.TARGETS in-process exactly as run_random_scale_qwen_last.py does.
Output npz go to NEW folders out_haar_all_old_hb_20261224/ and out_haar_all_new_hb_20261224/; each run writes its own log
(refuses to overwrite).

DECISION RULE, fixed before any result (Tally, 12-24), verbatim:
  "a cell goes to Becky as a NUMBER CHANGE if (a) the real score no longer clears the new 95th, or (b) any printed value
  changes at the paper's printed precision (a 95th, a margin, or a range endpoint such as R1's '0.16 to 0.39'); otherwise
  it is a wording line."
Applied here: (a) is checked for recipes A (as run; the paper's R1/R3 tables), B and C (the paper's shared-scale check).
(b) is checked against the printed values listed in PRINTED below, read from
lab_notes_drafts/PlatosTell_v3.44_with_HB_related_work_PREVIEW.md (sha ca7112ffe7c7682c; the 3.44 draft found in
lab_notes_drafts; nothing in F:/Lab). Rounding to printed precision: decimal ROUND_HALF_UP of the float. A printed value
the OLD arm does not reproduce is reported as NOT REPRODUCED (its source is another run) and is not judged.

PLANTED GATE (mode planted): 2,000 draws at k = 256 from np.random.default_rng(20261224). (1) The patched QR still
reconstructs each matrix with diag(R) > 0, and the new Q equals the old Q up to column signs. (2) det(Q_new) = +1 in
50% of draws (within 1000 +- 4 * sqrt(500)). (3) Eigen-angle check by trace moments, a known answer for Haar on O(n)
(Diaconis & Shahshahani 1994): tr(Q^j) = sum of cos(j * theta) over eigen-angles has mean 1 for even j and 0 for odd j,
and variance j, for j = 1..4 (n = 256 >> 4). Pass if every mean is within 4 standard errors and every variance within
15% of j. The old draws' det signs and moments are printed beside them (not a gate).
Modes (plain python, not -I; user-site sklearn):
  python -B -X utf8 haar_all_cells_hb_20261224.py planted
  python -B -X utf8 haar_all_cells_hb_20261224.py cell old|new r1|r3 TARGET
  python -B -X utf8 haar_all_cells_hb_20261224.py analyse
"""
import glob
import hashlib
import os
import re
import sys
import time
from decimal import ROUND_HALF_UP, Decimal

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PARENT = os.path.dirname(HERE)
RAW1219 = os.path.join(PARENT, "tell_random_scale_raw_20261219.txt")
NPZ1219 = os.path.join(PARENT, "out_random_scale")
OUTDIR = {a: os.path.join(HERE, f"out_haar_all_{a}_hb_20261224") for a in ("old", "new")}
CELLS = [("r1", "gemma31b"), ("r1", "gemma26b"), ("r1", "qwen3_8b"), ("r1", "qwen3_8b_last"),
         ("r3", "gemma31b"), ("r3", "gemma26b"), ("r3", "qwen3_8b")]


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


def rnd(x, d):
    return Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP)


def planted():
    rng = np.random.default_rng(20261224)
    n, k = 2000, 256
    det = {"old": [], "new": []}
    tr = {"old": [], "new": []}
    worst = 0.0
    for i in range(n):
        m = rng.standard_normal((k, k))
        qo, ro = _qr(m)
        qn, rn = qr_fixed(m)
        if i < 20:
            worst = max(worst, np.abs(qn @ rn - m).max(), np.abs(np.abs(qn) - np.abs(qo)).max())
            assert (np.diag(rn) > 0).all() and np.allclose(qn.T @ qn, np.eye(k))
        for a, q in (("old", qo), ("new", qn)):
            det[a].append(np.sign(np.linalg.slogdet(q)[0]))
            q2 = q @ q
            tr[a].append((np.trace(q), (q * q.T).sum(), (q2 * q.T).sum(), (q2 * q2.T).sum()))
    ok = worst < 1e-9
    print(f"PLANTED (1) reconstruction and |Q_new| = |Q_old| over 20 draws: largest difference {worst:.1e} -> {'ok' if worst < 1e-9 else 'FAILED'}")
    for a in ("old", "new"):
        dp = int((np.array(det[a]) > 0).sum())
        t = np.array(tr[a])
        line = f"  {a}: det +1 in {dp}/{n}; tr(Q^j), j=1..4: means " + ", ".join(f"{t[:, j].mean():+.3f}" for j in range(4)) \
               + "; variances " + ", ".join(f"{t[:, j].var():.3f}" for j in range(4))
        if a == "new":
            g2 = abs(dp - n / 2) <= 4 * np.sqrt(n / 4)
            g3 = all(abs(t[:, j].mean() - (1 if (j + 1) % 2 == 0 else 0)) <= 4 * np.sqrt((j + 1) / n) and
                     abs(t[:, j].var() - (j + 1)) <= 0.15 * (j + 1) for j in range(4))
            line += f" | (2) det 50/50 {'ok' if g2 else 'FAILED'}; (3) Haar trace moments {'ok' if g3 else 'FAILED'}"
            ok &= g2 and g3
        print(line)
    print(f"PLANTED -> {'ok' if ok else 'FAILED'}")
    return ok


def cell(arm, route, target):
    import tell_random_scale_20261219 as S  # noqa
    S.OUT = OUTDIR[arm]
    os.makedirs(S.OUT, exist_ok=True)
    if arm == "new":
        np.linalg.qr = qr_fixed

        class _L:
            k = 8
        q = S.draw(np.random.default_rng(1), [_L])[0]
        q2, r2 = _qr(np.random.default_rng(1).standard_normal((8, 8)))
        assert np.allclose(q, q2 * np.sign(np.diag(r2))), "patch not live"
        print("NEW arm: np.linalg.qr patched to the sign-fixed QR; patch live: ok")
    else:
        print("OLD arm: unpatched")
    if route == "r1":
        import tell_real as RR
        if target == "qwen3_8b_last":      # as run_random_scale_qwen_last.py
            assert "qwen3_8b_last" not in RR.TARGETS
            RR.TARGETS["qwen3_8b_last"] = dict(RR.TARGETS["qwen3_8b"], prefix="last_")
        S.r1(target)
    else:
        S.r3(target)


def blocks1219():
    """AUROC lines of the 12-19 raw log (the qwen3_8b_last lines included)."""
    return [l.rstrip("\n") for l in open(RAW1219, encoding="utf-8") if re.match(r"  R[13] ", l)]


def analyse():
    raw = blocks1219()
    allok = True
    res = {}
    print("== MATCH gates (OLD arm vs the 12-19 run)")
    for route, target in CELLS:
        log = os.path.join(HERE, f"haar_all_old_{route}_{target}_hb_raw_20261224.txt")
        mine = [l.rstrip("\n") for l in open(log, encoding="utf-8") if re.match(r"  R[13] ", l)]
        tag = f"  {route.upper()} {target} "
        theirs = [l for l in raw if l.startswith(tag)]
        same = mine == theirs and len(mine) > 0
        print(f"  {route} {target}: {len(mine)} AUROC lines, identical to the 12-19 raw log: {'ok' if same else 'FAILED'}")
        allok &= same
    for p in sorted(glob.glob(os.path.join(OUTDIR["old"], "R*_n1000.npz"))):
        a, b = np.load(p), np.load(os.path.join(NPZ1219, os.path.basename(p)))
        same = sorted(a.files) == sorted(b.files) and all(np.array_equal(a[f], b[f]) for f in a.files)
        print(f"  {os.path.basename(p)}: arrays identical to the 12-19 npz: {'ok' if same else 'FAILED'}")
        allok &= same
    if not allok:
        raise SystemExit("MATCH gate failed; no NEW results reported")
    print()
    print("== Per cell: recipe A = real fit vs random ratio (paper tables); B = both fitted; C = both norm ratio")
    print("   cols: real | 95th old -> new | margin real-95th old -> new | max old -> new | at/above old -> new "
          "(float as 12-19; half-pair) | clears 95th old/new")
    fails_a = []
    for p in sorted(glob.glob(os.path.join(OUTDIR["new"], "R*_n1000.npz"))):
        name = os.path.basename(p)[:-10]
        zo, zn = np.load(os.path.join(OUTDIR["old"], os.path.basename(p))), np.load(p)
        assert np.array_equal(zo["real_fit"], zn["real_fit"]) and np.array_equal(zo["real_ratio"], zn["real_ratio"])
        for c in [f[5:] for f in zo.files if f.startswith("mask_")]:
            m = zo["mask_" + c]
            y = zo["y"][m]
            grid = 2 * int((y == 1).sum()) * int((y == 0).sum())
            from sklearn.metrics import roc_auc_score
            for rec, rr, nn in (("A", "fit", "ratio"), ("B", "fit", "fit"), ("C", "ratio", "ratio")):
                real = roc_auc_score(y, zo["real_" + rr][m])
                d = {"real": real}
                for arm, z in (("old", zo), ("new", zn)):
                    v = z[f"null_{nn}_{c}"]
                    hp = np.rint(v * grid).astype(int)
                    d[arm] = dict(q95=np.percentile(v, 95), mx=v.max(), q95_100=np.percentile(v[:100], 95),
                                  max20=v[:20].max(), ge=int((v >= real).sum()), gehp=int((hp >= round(real * grid)).sum()))
                res[(name, c, rec)] = d
                o, w = d["old"], d["new"]
                clo, cln = real > o["q95"], real > w["q95"]
                if not cln:
                    fails_a.append((name, c, rec))
                extra = f" | first-100 95th {o['q95_100']:.4f} -> {w['q95_100']:.4f}" if name.startswith("R1") and rec == "A" else ""
                print(f"  {name:20s} {c:8s} {rec} real {real:.4f} | 95th {o['q95']:.4f} -> {w['q95']:.4f} | margin "
                      f"{real - o['q95']:+.4f} -> {real - w['q95']:+.4f} | max {o['mx']:.4f} -> {w['mx']:.4f} | at/above "
                      f"{o['ge']}->{w['ge']} (hp {o['gehp']}->{w['gehp']}) | clears {clo}/{cln}{extra}")
    print()
    print(f"(a) cells where the real score no longer clears the NEW 95th (any recipe): {fails_a if fails_a else 'none'}")
    print()
    printed(res, fails_a)


def printed(res, fails_a):
    """(b): every printed value in Tell 3.44 (preview) that comes from these cells."""
    g = lambda n, c, r, arm, s: res[(n, c, r)][arm][s]
    cellsof = {}
    rows = []

    def chk(label, line, printed_str, dec, f, cells):
        old, new = f("old"), f("new")
        if isinstance(old, tuple):
            po = "-".join(str(rnd(x, dec)) for x in old)
            pn = "-".join(str(rnd(x, dec)) for x in new)
        else:
            po, pn = str(rnd(old, dec)), str(rnd(new, dec))
        rep = po == printed_str
        ch = rep and pn != printed_str
        rows.append((label, line, printed_str, po, pn, "NOT REPRODUCED" if not rep else ("CHANGES" if ch else "same")))
        for c in cells:
            cellsof.setdefault(c, []).append((label, ch))

    q = lambda n, c, r, s: (lambda arm: g(n, c, r, arm, s))
    # R1 table / Appendix B / abstract / text: random-rotation 95th of the first 100 draws (recipe A, as run)
    chk("R1 31B random 95th (100 draws)", "l.292, l.720", "0.717", 3, q("R1_gemma31b", "k6", "A", "q95_100"), ["R1_gemma31b"])
    chk("R1 26B random 95th (100 draws)", "l.293, l.722", "0.742", 3, q("R1_gemma26b", "k6", "A", "q95_100"), ["R1_gemma26b"])
    chk("R1 Qwen </think> random 95th (100 draws)", "l.294, l.303, l.309, l.724", "0.644", 3, q("R1_qwen3_8b", "k6", "A", "q95_100"), ["R1_qwen3_8b"])
    chk("R1 Qwen seq[-1] random 95th (1,000 draws)", "l.295, l.305, l.726, l.780", "0.657", 3, q("R1_qwen3_8b_last", "k6", "A", "q95"), ["R1_qwen3_8b_last"])
    for n, pv in (("R1_gemma31b", "0.750"), ("R1_gemma26b", "0.698"), ("R1_qwen3_8b", "0.725")):
        chk(f"App B {n} 'max of 20' (checked against max of first 20 draws)", "l.720-724", pv, 3, q(n, "k6", "A", "max20"), [n])
    for n, pv in (("R1_qwen3_8b", "0.623"), ("R1_gemma31b", "0.720"), ("R1_gemma26b", "0.737")):
        chk(f"{n} 1,000-draw rerun 95th", "l.688", pv, 3, q(n, "k6", "A", "q95"), [n])
    chk("Limit 9 forks random 95ths range (100 draws)", "l.517", "0.72-0.74", 2,
        lambda a: (min(g("R1_gemma31b", "k6", "A", a, "q95_100"), g("R1_gemma26b", "k6", "A", a, "q95_100")),
                   max(g("R1_gemma31b", "k6", "A", a, "q95_100"), g("R1_gemma26b", "k6", "A", a, "q95_100"))),
        ["R1_gemma31b", "R1_gemma26b"])
    chk("Limit 9 forks random 95ths range (1,000 draws)", "l.517", "0.72-0.74", 2,
        lambda a: (min(g("R1_gemma31b", "k6", "A", a, "q95"), g("R1_gemma26b", "k6", "A", a, "q95")),
                   max(g("R1_gemma31b", "k6", "A", a, "q95"), g("R1_gemma26b", "k6", "A", a, "q95"))),
        ["R1_gemma31b", "R1_gemma26b"])
    chk("Abstract Qwen 'at most' control 95th (rot vs 0.604, 0.562)", "l.26-27", "0.644", 3,
        lambda a: max(float(rnd(g("R1_qwen3_8b", "k6", "A", a, "q95_100"), 3)), 0.604, 0.562), ["R1_qwen3_8b"])
    chk("Abstract Gemma 'at most' control 95th (rot vs 0.833/0.840/0.609/0.605)", "l.25", "0.840", 3,
        lambda a: max(float(rnd(g("R1_gemma31b", "k6", "A", a, "q95_100"), 3)),
                      float(rnd(g("R1_gemma26b", "k6", "A", a, "q95_100"), 3)), 0.833, 0.840, 0.609, 0.605),
        ["R1_gemma31b", "R1_gemma26b"])

    def margins(a):
        r31 = float(rnd(g("R1_gemma31b", "k6", "A", a, "q95_100"), 3))
        r26 = float(rnd(g("R1_gemma26b", "k6", "A", a, "q95_100"), 3))
        ms = [round(0.990 - x, 3) for x in (r31, 0.833, 0.609)] + [round(0.995 - x, 3) for x in (r26, 0.840, 0.605)]
        return (min(ms), max(ms))
    chk("R1 Gemma margins over every control (printed AUROCs 0.990/0.995)", "l.299", "0.16-0.39", 2, margins,
        ["R1_gemma31b", "R1_gemma26b"])
    for t in ("gemma31b", "gemma26b", "qwen3_8b"):
        for an in ("alp", "na"):
            for c in ("plain", "implied"):
                n = f"R3_{t}_{an}"
                chk(f"R3 table {t} {an} {c} 95th", "l.429-434", None, 3, q(n, c, "A", "q95"), [n])
                chk(f"R3 table {t} {an} {c} max", "l.429-434", None, 3, q(n, c, "A", "mx"), [n])
    chk("R3 Gemma plain 95ths range", "l.439", "0.93-0.98", 2,
        lambda a: (min(g(f"R3_{t}_{an}", "plain", "A", a, "q95") for t in ("gemma31b", "gemma26b") for an in ("alp", "na")),
                   max(g(f"R3_{t}_{an}", "plain", "A", a, "q95") for t in ("gemma31b", "gemma26b") for an in ("alp", "na"))),
        [f"R3_{t}_{an}" for t in ("gemma31b", "gemma26b") for an in ("alp", "na")])
    chk("R3 Gemma plain maxima range", "l.439", "0.99-1.00", 2,
        lambda a: (min(g(f"R3_{t}_{an}", "plain", "A", a, "mx") for t in ("gemma31b", "gemma26b") for an in ("alp", "na")),
                   max(g(f"R3_{t}_{an}", "plain", "A", a, "mx") for t in ("gemma31b", "gemma26b") for an in ("alp", "na"))),
        [f"R3_{t}_{an}" for t in ("gemma31b", "gemma26b") for an in ("alp", "na")])
    chk("Sec 3 31B alp implied both-fitted at/above (half-pair)", "l.210, l.789", "30", 0, q("R3_gemma31b_alp", "implied", "B", "gehp"), ["R3_gemma31b_alp"])
    chk("Sec 3 31B alp implied both-norm-ratio at/above (half-pair)", "l.210, l.789", "35", 0, q("R3_gemma31b_alp", "implied", "C", "gehp"), ["R3_gemma31b_alp"])
    chk("R3 Qwen na plain: no random rotation reaches the real score (count, A)", "l.438", "0", 0, q("R3_qwen3_8b_na", "plain", "A", "gehp"), ["R3_qwen3_8b_na"])
    # fill the R3 table printed values (read from the paper's table, l.429-434)
    tab = {("gemma31b", "alp"): ("0.967", "1.000", "0.866", "0.986"), ("gemma31b", "na"): ("0.981", "1.000", "0.891", "0.964"),
           ("gemma26b", "alp"): ("0.932", "0.995", "0.759", "0.969"), ("gemma26b", "na"): ("0.929", "0.990", "0.778", "0.913"),
           ("qwen3_8b", "alp"): ("0.686", "0.821", "0.648", "0.764"), ("qwen3_8b", "na"): ("0.708", "0.832", "0.634", "0.755")}
    fixed = []
    for label, line, pv, po, pn, st in rows:
        if pv is None:
            _, _, t, an, c, s = label.split()
            pv = tab[(t, an)][{"plain": 0, "implied": 2}[c] + (0 if s == "95th" else 1)]
            st = "NOT REPRODUCED" if po != pv else ("CHANGES" if pn != pv else "same")
            for cc in cellsof:
                cellsof[cc] = [(lb, (st == "CHANGES")) if lb == label else (lb, ch) for lb, ch in cellsof[cc]]
        fixed.append((label, line, pv, po, pn, st))
    # comparisons in the text that would flip (cluster lower bounds against the 95th; l.438-439)
    flips = []
    for t, an, c, lo, below in (("qwen3_8b", "alp", "plain", 0.682, True), ("qwen3_8b", "alp", "implied", 0.630, True),
                                ("qwen3_8b", "na", "implied", 0.632, True), ("qwen3_8b", "na", "plain", 0.729, False),
                                ("gemma31b", "alp", "implied", 0.835, True), ("gemma31b", "na", "implied", 0.882, True),
                                ("gemma26b", "alp", "implied", 0.724, True), ("gemma26b", "na", "implied", 0.745, True)):
        n = f"R3_{t}_{an}"
        for arm in ("old", "new"):
            is_below = lo < float(rnd(g(n, c, "A", arm, "q95"), 3))
            if arm == "new" and is_below != below:
                flips.append((n, c, lo))
                cellsof.setdefault(n, []).append((f"lower bound {lo} vs 95th flips", True))
    print("== (b) printed values (Tell 3.44 preview) | printed | OLD at printed precision | NEW | status")
    for label, line, pv, po, pn, st in fixed:
        print(f"  {label:70s} {line:28s} printed {pv:10s} old {po:10s} new {pn:10s} {st}")
    print(f"  lower-bound vs 95th statements (l.438-439) that flip with the NEW 95th: {flips if flips else 'none'}")
    print()
    print("== DECISION per cell (rule in the header)")
    names = sorted({k[0] for k in res})
    for n in names:
        a_fail = [f"{c} {r}" for (nn, c, r) in fails_a if nn == n]
        b_ch = sorted({lb for lb, ch in cellsof.get(n, []) if ch})
        verdict = "NUMBER CHANGE" if a_fail or b_ch else "wording line"
        why = ("; (a) " + ", ".join(a_fail) if a_fail else "") + ("; (b) " + " | ".join(b_ch) if b_ch else "")
        print(f"  {n:22s} -> {verdict}{why}")
    nr = [r[0] for r in fixed if r[5] == "NOT REPRODUCED"]
    print(f"  printed values NOT REPRODUCED by these cells (another source; not judged): {nr if nr else 'none'}")


def main():
    mode = sys.argv[1]
    sys.path.insert(0, PARENT)
    P = os.path.join(PARENT, "tell_random_scale_20261219.py")
    assert hashlib.sha256(open(P, "rb").read()).hexdigest().startswith("8beb2e98a5048e24"), "the pinned script changed"
    name = {"planted": "haar_all_planted_hb_raw_20261224.txt", "analyse": "haar_all_analysis_hb_raw_20261224.txt"}.get(
        mode, f"haar_all_{sys.argv[2] if len(sys.argv) > 2 else ''}_{sys.argv[3] if len(sys.argv) > 3 else ''}_"
              f"{sys.argv[4] if len(sys.argv) > 4 else ''}_hb_raw_20261224.txt")
    sys.stdout = Tee(os.path.join(HERE, name))
    t0 = time.time()
    print(f"script {hashlib.sha256(open(os.path.abspath(__file__), 'rb').read()).hexdigest()[:16]} | mode {' '.join(sys.argv[1:])} | "
          f"{time.strftime('%Y-%m-%d %H:%M:%S')} | OMP={os.environ.get('OMP_NUM_THREADS')} | numpy {np.__version__}")
    if mode == "planted":
        planted()
    elif mode == "cell":
        assert os.path.exists(os.path.join(HERE, "haar_all_planted_hb_raw_20261224.txt"))
        assert "PLANTED -> ok" in open(os.path.join(HERE, "haar_all_planted_hb_raw_20261224.txt"), encoding="utf-8").read()
        cell(sys.argv[2], sys.argv[3], sys.argv[4])
    elif mode == "analyse":
        analyse()
    print(f"run time {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
