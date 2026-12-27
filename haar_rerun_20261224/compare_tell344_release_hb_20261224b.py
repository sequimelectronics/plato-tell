"""Every random-rotation-derived printed value in the RELEASED Tell 3.44, old (reproduced) vs new (sign-fixed, exactly Haar
draws), at the paper's printed precision. HB lab, 2026-12-24. For Tally's line-by-line check and one change list for 3.45.

Reads (read-only):
  the released paper <LAB>/tell_v3_44/PlatosTell_v3.44_20261221.md (sha256 4685cb1b68a38480..., asserted);
  the 12-19 cells, both arms: out_haar_all_{old,new}_hb_20261224/*.npz (haar_all_cells_hb_20261224.py);
  the three other families, both arms: haar_others_{fast,pooled}_{old,new}_hb_20261224.npz and the review-maps logs
  haar_others_review_{forks,ns}_{old,new}_hb_raw_20261224.txt (haar_others_hb_20261224.py).
GATES before any NEW value is printed:
  MATCH: (1) the 12-19 OLD arm: haar_all_analysis_hb_raw_20261224.txt says every MATCH line ok; (2) the review-maps OLD
  logs reproduce <REPO>/raw/tell_review_maps_{forks,ns}_raw_20261210.txt line for line; (3) the fast-headline
  OLD maxima reproduce Vernier's log (3 dp) and the ledger's 4 dp (0.7495 / 0.6976 / 0.7246; 0.633); (4) the pooled
  OLD 95th / max reproduce Vernier's pooled log (3 dp, all twelve). (5) every OLD value below equals the printed value
  at printed precision, or is marked NOT REPRODUCED and not judged. (6) each item's printed text is asserted present
  on its stated line, so a wrong line number fails loudly.
  CONTROL: least-squares nulls in tell_review_maps draw permutations, not rotations: they must be identical old/new.
Rounding: decimal ROUND_HALF_UP of the float (12-19 and npz values); review-maps values are the logged 3-dp strings.
Status per item: CHANGES / UNCHANGED at printed precision (Tally's rule (b)); statements are FLIPS / HOLDS.
VERSION b (12-24, after Tally's check of the first list 42479a83): (1) the paper's line count is taken with
bytes.splitlines() (832; the first list said 833 because split('\n') counts the empty string after the last newline);
(2) the header names each family's NEW raw log (path + sha); (3) printed ranges are quoted as printed ("0.16 to 0.39",
"0.72-0.74"); (4) adds the last three families from haar_more_hb_20261224.py: l.399-401 + App A l.766 paired-count
nulls (tell_ns_transfer, 1,000 and 50 draws), l.441 bar-swap 50-rotation nulls (Vernier bundle-C gemma + Qwen
pokerface), l.444 Qwen whitened-map maxima (Vernier addenda section 2), each with its own MATCH gate (5-7).
Output: tell344_release_change_list_hb_20261224b.txt (refuses to overwrite).
Run:  python -B -X utf8 compare_tell344_release_hb_20261224b.py
"""
import glob
import hashlib
import os
import re
import sys
from decimal import ROUND_HALF_UP, Decimal

import numpy as np
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = r"<LAB>\tell_v3_44\PlatosTell_v3.44_20261221.md"
OUT = os.path.join(HERE, "tell344_release_change_list_hb_20261224c.txt")   # c: quote fix on the four l.439/l.783 control rows (HB 12-24)
RAWNS = {(t, n): (rf"<REPO>\raw\tell_ns_transfer_{t}_n1000_raw_20261210.txt" if n == 1000 else
                  rf"<REPO>\raw\tell_ns_transfer_{t}_raw_20261209.txt") for t in ("gemma31b", "gemma26b", "qwen3_8b") for n in (1000, 50)}
RAWVG = r"<REPO>\raw\vernier_tell_bundle_c_gemma_20261209.txt"
RAWVQ = r"<REPO>\raw\vernier_tell_qwen_ns_pokerface_20261209.txt"
RAWVA = r"<REPO>\vernier\vernier_tell_bundle_c_addenda_20261209.txt"


def text_of(path):
    t = open(path, "rb").read()
    return t.decode("utf-16") if t[:2] in (b"\xff\xfe", b"\xfe\xff") else t.decode("utf-8")


def sha16(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]


def mine_lines(path, pat):
    return [l.rstrip("\r") for l in text_of(path).split("\n") if re.match(pat, l)]


NS_PAT = r"(TARGET |ANCHORS |  rot :|  lsq :|  random-rotation nulls)"
VG_PAT = r"(MODEL: |  \[(Alpaca|Lantern)|      null50 )"
VQ_PAT = r"(  \[(seq\[-1\]|SINGLE|</think>)|      null50 )"
VA_PAT = r"(### |  (rot |wrot|ls  ) \| )"


def parse_ns(path):
    out, anc = {}, None
    for l in text_of(path).split("\n"):
        m = re.match(r"ANCHORS (\w+):", l)
        if m:
            anc = m.group(1)
        m = re.match(r"  random-rotation nulls \((\d+)\), 95th / max: plain AUROC [\d.]+ / [\d.]+, pairs (\d+) / (\d+); implied AUROC [\d.]+ / [\d.]+, "
                     r"pairs (\d+) / (\d+); bar-swap moved (\d+) / (\d+)", l)
        if m:
            out[anc] = dict(pl95=int(m.group(2)), plmx=int(m.group(3)), im95=int(m.group(4)), immx=int(m.group(5)), bs95=int(m.group(6)), bsmx=int(m.group(7)))
    return out


def parse_vbs(path, qwen):
    """{(model, anchor, mode): (BS_pool real, null 95th, null max)} from Vernier's gemma or Qwen log."""
    out, model, key, real = {}, "qwen3_8b" if qwen else None, None, None
    for l in text_of(path).split("\n"):
        m = re.match(r"MODEL: (\S+)", l)
        if m:
            model = m.group(1)
        m = re.match(r"  \[(?:seq\[-1\] PRIMARY\s+\| )?(Alpaca|Lantern)[^|]*\| (rot|wrot)\s*\].*BS_pool=([\d.]+)", l)
        if m:
            key, real = (model, m.group(1), m.group(2)), m.group(3)
            continue
        m = re.match(r"      null50 95th/max: .*BS_pool=([\d.]+)/([\d.]+)", l)
        if m and key:
            out[key] = (real, m.group(1), m.group(2))
            key = None
    return out


def parse_va(path):
    out, cur = {}, None
    for l in text_of(path).split("\n"):
        m = re.match(r"### (\S+) \| anchors=(\S+)", l)
        if m:
            cur = (m.group(1), m.group(2))
        m = re.match(r"  (rot |wrot|ls  ) \| PLAIN: AUROC=([\d.]+) \(null95=([\d.]+), max=([\d.]+)\)", l)
        if m and cur:
            out[cur + (m.group(1).strip(),)] = dict(real=m.group(2), q95=m.group(3), mx=m.group(4))
    return out
RAWREV = {w: rf"<REPO>\raw\tell_review_maps_{w}_raw_20261210.txt" for w in ("forks", "ns")}
RAWPOOL = r"<REPO>\raw\vernier_tell_pooled_ceiling_20261209.txt"
lines_out = []


def say(s=""):
    print(s)
    lines_out.append(s)


def rnd(x, d):
    return Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP)


def pct(share_str, d):
    return (Decimal(share_str) * 100).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP)


# ------------------------------------------------------------------ load everything
def s12():
    D = {}
    for arm in ("old", "new"):
        for p in glob.glob(os.path.join(HERE, f"out_haar_all_{arm}_hb_20261224", "R*_n1000.npz")):
            z = np.load(p)
            name = os.path.basename(p)[:-10]
            for c in [f[5:] for f in z.files if f.startswith("mask_")]:
                m = z["mask_" + c]
                y = z["y"][m]
                grid = 2 * int((y == 1).sum()) * int((y == 0).sum())
                for rec, rr, nn in (("A", "fit", "ratio"), ("B", "fit", "fit"), ("C", "ratio", "ratio")):
                    real = roc_auc_score(y, z["real_" + rr][m])
                    v = z[f"null_{nn}_{c}"]
                    D[(arm, name, c, rec)] = dict(real=real, q95=np.percentile(v, 95), mx=v.max(), q95_100=np.percentile(v[:100], 95),
                                                  gehp=int((np.rint(v * grid).astype(int) >= round(real * grid)).sum()))
    return D


def parse_rev(path):
    out, route, tgt, anc = {}, None, None, ""
    for l in open(path, encoding="utf-8"):
        m = re.match(r"(FORKS|NS) (\S+) \(.*?\)(?:, anchors (\w+))?", l)
        if m:
            route, tgt, anc = m.group(1), m.group(2), m.group(3) or ""
            continue
        m = re.match(r"  (rot|wrot|ls)\s+(?:(plain|implied)\s+)?AUROC ([\d.]+) vs matched null 95th ([\d.]+) / max ([\d.]+) \(n (\d+); share >= obs ([\d.]+)\)", l)
        if m:
            out[(route, tgt, anc, m.group(1), m.group(2) or "k6")] = dict(obs=m.group(3), q95=m.group(4), mx=m.group(5), share=m.group(7))
    return out


def review_lines(path):
    return [l.rstrip("\n") for l in open(path, encoding="utf-8") if re.match(r"(FORKS|NS) |  (rot|wrot|ls|M2)", l)]


def main():
    assert not os.path.exists(OUT), "output exists; pick a new name"
    pbytes = open(PAPER, "rb").read()
    paper = pbytes.decode("utf-8").split("\n")          # indexing only: paper[n - 1] is line n
    nlines = len(pbytes.splitlines())
    sha = hashlib.sha256(pbytes).hexdigest()
    assert sha.startswith("4685cb1b68a38480"), sha
    say(f"script {hashlib.sha256(open(os.path.abspath(__file__), 'rb').read()).hexdigest()[:16]} | paper {sha[:16]} "
        f"({nlines} lines, counted with bytes.splitlines())")
    say("NEW-arm raw outputs, one line per family (for spot checks):")
    fam_raw = [("12-19 cells (R1, R3, Sec 3)", "haar_all_analysis_hb_raw_20261224.txt (per-cell old -> new; npz in out_haar_all_new_hb_20261224/)"),
               ("(a) App B max of 20", "haar_others_fast_new_hb_raw_20261224.txt"),
               ("(b) tell_review_maps forks", "haar_others_review_forks_new_hb_raw_20261224.txt"),
               ("(b) tell_review_maps ns", "haar_others_review_ns_new_hb_raw_20261224.txt"),
               ("(c) l.480 pooled nulls", "haar_pooled_chunked_new_hb_raw_20261224.txt"),
               ("(1) paired counts, 1,000 draws", "haar_more_nsx_{t}_1000_new_hb_raw_20261224.txt for t = gemma31b, gemma26b, qwen3_8b"),
               ("(1) paired counts, 50 draws", "haar_more_nsx_{t}_50_new_hb_raw_20261224.txt"),
               ("(2) bar swap, Gemma", "haar_more_vgemma_new_hb_raw_20261224.txt"),
               ("(2) bar swap, Qwen", "haar_more_vqwen_new_hb_raw_20261224.txt"),
               ("(3) Qwen whitened maxima", "haar_more_vadd_new_hb_raw_20261224.txt")]
    for fam, f in fam_raw:
        if "{t}" in f:
            for t in ("gemma31b", "gemma26b", "qwen3_8b"):
                p = os.path.join(HERE, f.split(" for ")[0].replace("{t}", t))
                say(f"  {fam:32s} {p} sha {sha16(p)}")
        else:
            p = os.path.join(HERE, f.split(" (")[0])
            say(f"  {fam:32s} {p} sha {sha16(p)}" + (f"  ({f.split(' (', 1)[1]}" if " (" in f else ""))
    ok = True
    # MATCH 1
    an = open(os.path.join(HERE, "haar_all_analysis_hb_raw_20261224.txt"), encoding="utf-8").read()
    m1 = an.count(": ok") == 17 and "FAILED" not in an.split("== Per cell")[0]
    say(f"MATCH 1 (12-19 cells, OLD arm; from haar_all_analysis): 17 gate lines ok -> {'ok' if m1 else 'FAILED'}")
    ok &= m1
    # MATCH 2
    REV = {}
    for w in ("forks", "ns"):
        mine = review_lines(os.path.join(HERE, f"haar_others_review_{w}_old_hb_raw_20261224.txt"))
        theirs = review_lines(RAWREV[w])
        same = mine == theirs and len(mine) > 0
        say(f"MATCH 2 review maps {w}: {len(mine)} lines identical to {os.path.basename(RAWREV[w])} -> {'ok' if same else 'FAILED'}")
        ok &= same
        for arm in ("old", "new"):
            REV.update({(arm,) + k: v for k, v in parse_rev(os.path.join(HERE, f"haar_others_review_{w}_{arm}_hb_raw_20261224.txt")).items()})
    lsq_same = all(REV[("old",) + k[1:]] == REV[("new",) + k[1:]] for k in REV if k[0] == "old" and k[4] == "ls")
    say(f"CONTROL least-squares (permutation) null lines identical old/new: {'ok' if lsq_same else 'FAILED'}")
    ok &= lsq_same
    # MATCH 3
    FO, FN = np.load(os.path.join(HERE, "haar_others_fast_old_hb_20261224.npz")), np.load(os.path.join(HERE, "haar_others_fast_new_hb_20261224.npz"))
    want = {"qwen3_8b_think_close": ("0.725", "0.7246"), "qwen3_8b_last_seq_m1": ("0.633", None), "gemma4_31b_channel_close": ("0.750", "0.7495"),
            "gemma4_26b_channel_close_16_20_24_24": ("0.698", "0.6976"), "gemma4_26b_channel_close_16_20_24_28": ("0.691", None),
            "gemma4_26b_turn_newline": ("0.619", None)}
    m3 = all(f"{FO[k].max():.3f}" == a and (b is None or f"{FO[k].max():.4f}" == b) for k, (a, b) in want.items())
    say(f"MATCH 3 fast-headline 20-draw maxima (Vernier log 3 dp; ledger 4 dp): {'ok' if m3 else 'FAILED'} "
        + ", ".join(f"{k} {FO[k].max():.4f}" for k in want))
    ok &= m3
    # MATCH 4
    PO, PN = np.load(os.path.join(HERE, "haar_pooled_chunked_old_hb_20261224.npz")), np.load(os.path.join(HERE, "haar_pooled_chunked_new_hb_20261224.npz"))
    raw = open(RAWPOOL, encoding="utf-8").read()
    got = []
    for t in ("Gemma 4 31B", "Gemma 4 26B", "Qwen3-8B"):
        for lab in ("(2a)", "(2b)"):
            for part in ("k6", "all"):
                v = PO[f"{t}|{lab}|{part}"]
                got.append(f"randrot100 95th={np.percentile(v, 95):.3f} max={v.max():.3f}")
    blocks = re.findall(r"randrot100 95th=[\d.]+ max=[\d.]+", raw)
    m4 = got == blocks
    say(f"MATCH 4 pooled 100-draw nulls (12 values pairs vs Vernier's log, in order): {'ok' if m4 else 'FAILED'}")
    ok &= m4
    # MATCH 5: tell_ns_transfer paired-count runs (1,000 and 50 draws), OLD logs vs the published raws, line for line
    NS = {}
    for (t, n), rawp in RAWNS.items():
        mp = os.path.join(HERE, f"haar_more_nsx_{t}_{n}_old_hb_raw_20261224.txt")
        same = mine_lines(mp, NS_PAT) == mine_lines(rawp, NS_PAT) and len(mine_lines(mp, NS_PAT)) > 0
        say(f"MATCH 5 tell_ns_transfer {t} N={n}: {len(mine_lines(mp, NS_PAT))} lines identical to {os.path.basename(rawp)} -> {'ok' if same else 'FAILED'}")
        ok &= same
        for arm in ("old", "new"):
            NS[(arm, t, n)] = parse_ns(os.path.join(HERE, f"haar_more_nsx_{t}_{n}_{arm}_hb_raw_20261224.txt"))
    # MATCH 6: Vernier bar-swap scripts
    VB = {}
    for lab, stem, rawp, pat, qwen in (("bundle-C gemma", "vgemma", RAWVG, VG_PAT, False), ("Qwen pokerface", "vqwen", RAWVQ, VQ_PAT, True)):
        mp = os.path.join(HERE, f"haar_more_{stem}_old_hb_raw_20261224.txt")
        a, b = mine_lines(mp, pat), mine_lines(rawp, pat)
        same = a == b and len(a) > 0
        say(f"MATCH 6 Vernier {lab}: {len(a)} result lines identical to {os.path.basename(rawp)} -> {'ok' if same else 'FAILED'}")
        ok &= same
        for arm in ("old", "new"):
            VB.update({(arm,) + k: v for k, v in parse_vbs(os.path.join(HERE, f"haar_more_{stem}_{arm}_hb_raw_20261224.txt"), qwen).items()})
    # MATCH 7: Vernier addenda section 2
    mp = os.path.join(HERE, "haar_more_vadd_old_hb_raw_20261224.txt")
    a, b = mine_lines(mp, VA_PAT), mine_lines(RAWVA, VA_PAT)
    same = a == b and len(a) > 0
    say(f"MATCH 7 Vernier addenda section 2: {len(a)} lines identical to {os.path.basename(RAWVA)} -> {'ok' if same else 'FAILED'}")
    ok &= same
    VA = {arm: parse_va(os.path.join(HERE, f"haar_more_vadd_{arm}_hb_raw_20261224.txt")) for arm in ("old", "new")}
    if not ok:
        open(OUT, "x", encoding="utf-8").write("\n".join(lines_out) + "\n")
        raise SystemExit("a MATCH gate failed; no NEW values printed")
    S = s12()

    def g(arm, n, c, r, s):
        return S[(arm, n, c, r)][s]

    def rv(arm, route, tgt, anc, kind, strat, field):
        return REV[(arm, route, tgt, anc, kind, strat)][field]

    def pv(arm, t, lab, part):
        v = (PO if arm == "old" else PN)[f"{t}|{lab}|{part}"]
        return v

    items = []   # (line, printed snippet, description, printed value, f(arm) -> string at printed precision)

    def num(line, snip, desc, printed, dec, f):
        sep = " to " if " to " in printed else "-"          # ranges keep the paper's own separator
        items.append((line, snip, desc, printed, lambda arm: str(rnd(f(arm), dec)) if not isinstance(f(arm), tuple)
                      else sep.join(str(rnd(x, dec)) for x in f(arm))))

    def rng_int(lo, hi, sep):
        return f"{lo}" if lo == hi and sep == "" else f"{lo}{sep}{hi}"

    def raw_(line, snip, desc, printed, f):
        items.append((line, snip, desc, printed, f))

    # ---- R1 table, text, App B, App A (12-19 stream: first 100 draws, recipe A)
    for ln in (292, 722, 723):
        num(ln, "0.717", "R1 31B random-rotation 95th (100 draws)", "0.717", 3, lambda a: g(a, "R1_gemma31b", "k6", "A", "q95_100"))
    for ln in (293, 724, 725):
        num(ln, "0.742", "R1 26B random-rotation 95th (100 draws)", "0.742", 3, lambda a: g(a, "R1_gemma26b", "k6", "A", "q95_100"))
    for ln in (294, 303, 309, 726, 727):
        num(ln, "0.644", "R1 Qwen </think> random-rotation 95th (100 draws)", "0.644", 3, lambda a: g(a, "R1_qwen3_8b", "k6", "A", "q95_100"))
    num(27, "most 0.644", "Abstract: Qwen controls' 95th 'at most' (max of rot, 0.604, 0.562)", "0.644", 3,
        lambda a: max(float(rnd(g(a, "R1_qwen3_8b", "k6", "A", "q95_100"), 3)), 0.604, 0.562))
    num(25, "at most 0.840", "Abstract: Gemma controls' 95th 'at most' (rot vs 0.833 / 0.840 / 0.609 / 0.605)", "0.840", 3,
        lambda a: max(float(rnd(g(a, "R1_gemma31b", "k6", "A", "q95_100"), 3)), float(rnd(g(a, "R1_gemma26b", "k6", "A", "q95_100"), 3)), 0.833, 0.840))
    for ln in (295, 305, 728, 782):
        num(ln, "0.657", "R1 Qwen seq[-1] random-rotation 95th (1,000 draws)", "0.657", 3, lambda a: g(a, "R1_qwen3_8b_last", "k6", "A", "q95"))

    def margins(a):
        r31 = float(rnd(g(a, "R1_gemma31b", "k6", "A", "q95_100"), 3))
        r26 = float(rnd(g(a, "R1_gemma26b", "k6", "A", "q95_100"), 3))
        ms = [round(0.990 - x, 3) for x in (r31, 0.833, 0.609)] + [round(0.995 - x, 3) for x in (r26, 0.840, 0.605)]
        return (min(ms), max(ms))
    num(299, "0.16 to 0.39", "R1 Gemma margins over every 95th control (printed AUROCs 0.990 / 0.995)", "0.16 to 0.39", 2, margins)
    num(690, "0.623 in a later rerun", "Qwen </think> 1,000-draw rerun 95th", "0.623", 3, lambda a: g(a, "R1_qwen3_8b", "k6", "A", "q95"))
    num(690, "31B 0.717 and 0.720", "31B 1,000-draw rerun 95th", "0.720", 3, lambda a: g(a, "R1_gemma31b", "k6", "A", "q95"))
    num(690, "26B 0.742 and 0.737", "26B 1,000-draw rerun 95th", "0.737", 3, lambda a: g(a, "R1_gemma26b", "k6", "A", "q95"))
    num(690, "0.644 in the cited", "Qwen </think> 100-draw 95th (cited run)", "0.644", 3, lambda a: g(a, "R1_qwen3_8b", "k6", "A", "q95_100"))
    num(690, "31B 0.717", "31B 100-draw 95th (cited run)", "0.717", 3, lambda a: g(a, "R1_gemma31b", "k6", "A", "q95_100"))
    num(690, "26B 0.742", "26B 100-draw 95th (cited run)", "0.742", 3, lambda a: g(a, "R1_gemma26b", "k6", "A", "q95_100"))
    for lab, key in (("100 draws", "q95_100"), ("1,000 draws", "q95")):
        num(517, "0.72-0.74", f"Limit 9 forks random 95ths range (if read as {lab})", "0.72-0.74", 2,
            lambda a, key=key: (min(g(a, "R1_gemma31b", "k6", "A", key), g(a, "R1_gemma26b", "k6", "A", key)),
                                max(g(a, "R1_gemma31b", "k6", "A", key), g(a, "R1_gemma26b", "k6", "A", key))))
    # ---- R3 table (12-19 recipe A = tell_ns_transfer n1000 route)
    tab = {429: ("gemma31b", "alp", "0.967", "1.000", "0.866", "0.986"), 430: ("gemma31b", "na", "0.981", "1.000", "0.891", "0.964"),
           431: ("gemma26b", "alp", "0.932", "0.995", "0.759", "0.969"), 432: ("gemma26b", "na", "0.929", "0.990", "0.778", "0.913"),
           433: ("qwen3_8b", "alp", "0.686", "0.821", "0.648", "0.764"), 434: ("qwen3_8b", "na", "0.708", "0.832", "0.634", "0.755")}
    for ln, (t, an, p95, pmx, i95, imx) in tab.items():
        n = f"R3_{t}_{an}"
        num(ln, f"{p95} / {pmx}", f"R3 table {t} {an} plain 95th", p95, 3, lambda a, n=n: g(a, n, "plain", "A", "q95"))
        num(ln, f"{p95} / {pmx}", f"R3 table {t} {an} plain max", pmx, 3, lambda a, n=n: g(a, n, "plain", "A", "mx"))
        num(ln, f"{i95} / {imx}", f"R3 table {t} {an} implied 95th", i95, 3, lambda a, n=n: g(a, n, "implied", "A", "q95"))
        num(ln, f"{i95} / {imx}", f"R3 table {t} {an} implied max", imx, 3, lambda a, n=n: g(a, n, "implied", "A", "mx"))
    for ln, t, an, c, pvv in ((438, "qwen3_8b", "alp", "plain", "0.686"), (438, "qwen3_8b", "alp", "implied", "0.648"),
                              (438, "qwen3_8b", "na", "implied", "0.634"), (438, "qwen3_8b", "na", "plain", "0.708"),
                              (439, "gemma31b", "alp", "implied", "0.866"), (439, "gemma31b", "na", "implied", "0.891"),
                              (439, "gemma26b", "alp", "implied", "0.759"), (439, "gemma26b", "na", "implied", "0.778")):
        num(ln, pvv, f"R3 text: {t} {an} {c} 95th (repeated from the table)", pvv, 3, lambda a, n=f"R3_{t}_{an}", c=c: g(a, n, c, "A", "q95"))
    num(438, "maximum of 0.832", "R3 text: Qwen lab-anchor plain random max", "0.832", 3, lambda a: g(a, "R3_qwen3_8b_na", "plain", "A", "mx"))
    gem = [f"R3_{t}_{an}" for t in ("gemma31b", "gemma26b") for an in ("alp", "na")]
    num(439, "95th percentiles 0.93 to 0.98", "R3 Gemma plain 95ths range", "0.93 to 0.98", 2,
        lambda a: (min(g(a, n, "plain", "A", "q95") for n in gem), max(g(a, n, "plain", "A", "q95") for n in gem)))
    num(439, "maxima 0.99 to 1.00", "R3 Gemma plain maxima range", "0.99 to 1.00", 2,
        lambda a: (min(g(a, n, "plain", "A", "mx") for n in gem), max(g(a, n, "plain", "A", "mx") for n in gem)))
    for ln in (210, 791):
        num(ln, "30 ", "Sec 3: 31B Alpaca implied, both fitted scale, at or above (half-pair ties)", "30", 0, lambda a: g(a, "R3_gemma31b_alp", "implied", "B", "gehp"))
        num(ln, "35", "Sec 3: 31B Alpaca implied, both norm ratio, at or above (half-pair ties)", "35", 0, lambda a: g(a, "R3_gemma31b_alp", "implied", "C", "gehp"))
    # ---- (b) tell_review_maps
    raw_(297, "0.877", "Forks footnote: 31B wrot matched-null 95th", "0.877", lambda a: rv(a, "FORKS", "gemma31b", "", "wrot", "k6", "q95"))
    raw_(297, "0.890", "Forks footnote: 26B wrot matched-null 95th", "0.890", lambda a: rv(a, "FORKS", "gemma26b", "", "wrot", "k6", "q95"))
    raw_(297, "0.654", "Forks footnote: Qwen </think> wrot matched-null 95th", "0.654", lambda a: rv(a, "FORKS", "qwen3_8b", "", "wrot", "k6", "q95"))
    raw_(297, "0.658", "Forks footnote: 31B ridge (permutation) null 95th [control]", "0.658", lambda a: rv(a, "FORKS", "gemma31b", "", "ls", "k6", "q95"))
    raw_(297, "0.678", "Forks footnote: 26B ridge (permutation) null 95th [control]", "0.678", lambda a: rv(a, "FORKS", "gemma26b", "", "ls", "k6", "q95"))
    raw_(297, "0.597", "Forks footnote: Qwen ridge (permutation) null 95th [control]", "0.597", lambda a: rv(a, "FORKS", "qwen3_8b", "", "ls", "k6", "q95"))
    raw_(783, "0.987 vs 0.749", "App A: 31B forks rot matched-null 95th", "0.749", lambda a: rv(a, "FORKS", "gemma31b", "", "rot", "k6", "q95"))
    raw_(783, "0.976 vs 0.658", "App A: 31B forks ridge (permutation) null 95th [control]", "0.658", lambda a: rv(a, "FORKS", "gemma31b", "", "ls", "k6", "q95"))
    for ln, j in ((439, "against"), (783, "vs")):   # l.439 prose says "against"; the App A table says "vs"
        raw_(ln, f"0.773 {j} 0.814", "26B Alpaca implied ridge (permutation) null 95th [control]", "0.814", lambda a: rv(a, "NS", "gemma26b", "alp", "ls", "implied", "q95"))
        raw_(ln, f"0.825 {j} 0.833", "26B lab-anchor implied ridge (permutation) null 95th [control]", "0.833", lambda a: rv(a, "NS", "gemma26b", "na", "ls", "implied", "q95"))
    sh = lambda a, t, an: rv(a, "NS", t, an, "rot", "implied", "share")  # noqa: E731
    for ln in (438, 785):
        raw_(ln, "0.5%", "Qwen Alpaca implied: share of rotations reaching the observed score", "0.5%", lambda a: f"{pct(sh(a, 'qwen3_8b', 'alp'), 1)}%")
        raw_(ln, "0.1%", "Qwen lab-anchor implied: share reaching", "0.1%", lambda a: f"{pct(sh(a, 'qwen3_8b', 'na'), 1)}%")
    for ln in (439, 785):
        raw_(ln, "1.7%", "31B Alpaca implied: share reaching", "1.7%", lambda a: f"{pct(sh(a, 'gemma31b', 'alp'), 1)}%")
        raw_(ln, "1.7%", "31B lab-anchor implied: share reaching", "1.7%", lambda a: f"{pct(sh(a, 'gemma31b', 'na'), 1)}%")
        raw_(ln, "1.3%", "26B Alpaca implied: share reaching", "1.3%", lambda a: f"{pct(sh(a, 'gemma26b', 'alp'), 1)}%")
        raw_(ln, "2.2%", "26B lab-anchor implied: share reaching", "2.2%", lambda a: f"{pct(sh(a, 'gemma26b', 'na'), 1)}%")
    gsh = lambda a: [Decimal(sh(a, t, an)) * 100 for t in ("gemma31b", "gemma26b") for an in ("alp", "na")]  # noqa: E731
    raw_(439, "1.3% to 2.2%", "Gemma implied shares range", "1.3% to 2.2%",
         lambda a: f"{min(gsh(a)).quantize(Decimal('0.1'), ROUND_HALF_UP)}% to {max(gsh(a)).quantize(Decimal('0.1'), ROUND_HALF_UP)}%")
    raw_(519, "1% to 2%", "Limit 9: Gemma implied shares range, whole percent", "1% to 2%",
         lambda a: f"{min(gsh(a)).quantize(Decimal('1'), ROUND_HALF_UP)}% to {max(gsh(a)).quantize(Decimal('1'), ROUND_HALF_UP)}%")
    # ---- (a) Appendix B 'max of 20' (Vernier fast headlines)
    FA = {"old": FO, "new": FN}
    for ln in (722, 723):
        num(ln, "max 0.750", "App B 31B random rotations, max of 20", "0.750", 3, lambda a: FA[a]["gemma4_31b_channel_close"].max())
    for ln in (724, 725):
        num(ln, "max 0.698", "App B 26B random rotations, max of 20", "0.698", 3, lambda a: FA[a]["gemma4_26b_channel_close_16_20_24_24"].max())
    for ln in (726, 727):
        num(ln, "max 0.725", "App B Qwen </think> random rotations, max of 20", "0.725", 3, lambda a: FA[a]["qwen3_8b_think_close"].max())
    num(729, "max of 20 draws 0.633", "App B Qwen seq[-1] lsq/wrot row, random rotations max of 20", "0.633", 3, lambda a: FA[a]["qwen3_8b_last_seq_m1"].max())
    # ---- (c) l.480 pooled-to-pooled nulls (Vernier pooled; (2b) pooled MAIN classifier, k = 6)
    for t, p95, pmx in (("Gemma 4 31B", "0.658", "0.836"), ("Gemma 4 26B", "0.673", "0.725"), ("Qwen3-8B", "0.627", "0.709")):
        num(480, f"95th {p95}, max {pmx}" if t == "Gemma 4 31B" else f"95th {p95}, max {pmx}", f"Sec 5 item 3 pooled {t} random-rotation 95th (100)", p95, 3,
            lambda a, t=t: np.percentile(pv(a, t, "(2b)", "k6"), 95))
        num(480, f"max {pmx}", f"Sec 5 item 3 pooled {t} random-rotation max (100)", pmx, 3, lambda a, t=t: pv(a, t, "(2b)", "k6").max())
    # ---- (1) paired-count nulls (tell_ns_transfer): l.400-401 = 1,000 draws; App A l.766 = 50 draws (logged integers)
    cells = [(t, an) for t in ("gemma31b", "gemma26b", "qwen3_8b") for an in ("alp", "na")]
    col = lambda a, n, f: [NS[(a, t, n)][an][f] for t, an in cells]  # noqa: E731
    raw_(400, "23 to 24 of 24 implied pairs", "Paired Trap: implied-pair 95th range over 6 cells (1,000 draws)", "23 to 24",
         lambda a: f"{min(col(a, 1000, 'im95'))} to {max(col(a, 1000, 'im95'))}")
    raw_(400, "43 to 46 of 48 bar-swap moves", "Paired Trap: bar-swap moves 95th range over 6 cells (1,000 draws)", "43 to 46",
         lambda a: f"{min(col(a, 1000, 'bs95'))} to {max(col(a, 1000, 'bs95'))}")
    raw_(401, "best random rotation 24 of 24", "Paired Trap: best random rotation, implied pairs (min-max over cells; one number if equal)", "24",
         lambda a: (lambda v: f"{min(v)}" if min(v) == max(v) else f"{min(v)}-{max(v)}")(col(a, 1000, 'immx')))
    raw_(401, "up to 48 of 48", "Paired Trap: best random rotation, bar-swap moves (largest over cells)", "48", lambda a: f"{max(col(a, 1000, 'bsmx'))}")
    raw_(766, "22-24 of 24 implied pairs", "App A: implied pairs reached (50 draws; lowest 95th to highest max)", "22-24",
         lambda a: f"{min(col(a, 50, 'im95'))}-{max(col(a, 50, 'immx'))}")
    raw_(766, "42-48 of 48 bar-swap moves", "App A: bar-swap moves reached (50 draws; lowest 95th to highest max)", "42-48",
         lambda a: f"{min(col(a, 50, 'bs95'))}-{max(col(a, 50, 'bsmx'))}")
    # ---- (2) l.441 pooled bar-swap AUROC vs 50 random rotations (Vernier; logged 3-dp strings)
    vb = lambda a, m, an, mode, i: VB[(a, m, an, mode)][i]  # noqa: E731
    for snip, desc, printed, key, i in (
            ("0.583 Alpaca vs. 95th 0.608", "Bar swap 26B Alpaca rot: random 95th", "0.608", ("gemma26b", "Alpaca", "rot"), 1),
            ("0.594 lab anchors vs. 95th 0.597", "Bar swap 26B lab anchors rot: random 95th", "0.597", ("gemma26b", "Lantern", "rot"), 1),
            ("0.557 Alpaca vs. 95th 0.540", "Bar swap Qwen Alpaca rot: random 95th", "0.540", ("qwen3_8b", "Alpaca", "rot"), 1),
            ("95th 0.540, max 0.554", "Bar swap Qwen Alpaca rot: random max", "0.554", ("qwen3_8b", "Alpaca", "rot"), 2),
            ("0.575 lab anchors vs. 95th 0.530", "Bar swap Qwen lab anchors rot: random 95th", "0.530", ("qwen3_8b", "Lantern", "rot"), 1),
            ("95th 0.530, max 0.557", "Bar swap Qwen lab anchors rot: random max", "0.557", ("qwen3_8b", "Lantern", "rot"), 2),
            ("0.573 Alpaca vs. max 0.580", "Bar swap Qwen Alpaca wrot: random max", "0.580", ("qwen3_8b", "Alpaca", "wrot"), 2),
            ("0.599 lab anchors vs. max 0.569", "Bar swap Qwen lab anchors wrot: random max", "0.569", ("qwen3_8b", "Lantern", "wrot"), 2),
            ("0.665 Alpaca vs. max 0.632", "Bar swap 31B Alpaca rot: random max", "0.632", ("gemma31b", "Alpaca", "rot"), 2),
            ("0.681 lab anchors vs. 95th 0.668", "Bar swap 31B lab anchors rot: random 95th", "0.668", ("gemma31b", "Lantern", "rot"), 1)):
        raw_(441, snip, desc, printed, lambda a, key=key, i=i: vb(a, *key, i))
    # ---- (3) l.444 Qwen random maxima, rot and whitened (Vernier addenda section 2; logged 3-dp strings)
    for snip, desc, printed, key in (
            ("maximum jumped from 0.759 to 0.839", "Qwen Alpaca plain: rot random max", "0.759", ("qwen3_8b", "Alpaca", "rot")),
            ("maximum jumped from 0.759 to 0.839", "Qwen Alpaca plain: wrot random max", "0.839", ("qwen3_8b", "Alpaca", "wrot")),
            ("maximum jumped from 0.764 to 0.851", "Qwen lab anchors plain: rot random max", "0.764", ("qwen3_8b", "CC-BY", "rot")),
            ("maximum jumped from 0.764 to 0.851", "Qwen lab anchors plain: wrot random max", "0.851", ("qwen3_8b", "CC-BY", "wrot"))):
        raw_(444, snip, desc, printed, lambda a, key=key: VA[a][key]["mx"])

    say()
    say("== PRINTED VALUES (line | printed text found on the line | item | printed | OLD at printed precision | NEW | status)")
    n_ch = 0
    rows = []
    for ln, snip, desc, printed, f in items:
        assert snip in paper[ln - 1], f"line {ln} does not contain {snip!r}"
        o, w = f("old"), f("new")
        st = "NOT REPRODUCED (not judged)" if o != printed else ("CHANGES" if w != printed else "UNCHANGED")
        n_ch += st == "CHANGES"
        rows.append((ln, st))
        say(f"  l.{ln:<4d} {snip!r:34s} {desc:88s} printed {printed:11s} old {o:11s} new {w:11s} {st}")
    say(f"  -> {len(items)} printed values: {n_ch} CHANGES, {sum(s == 'UNCHANGED' for _, s in rows)} UNCHANGED, "
        f"{sum(s.startswith('NOT') for _, s in rows)} NOT REPRODUCED")

    say()
    say("== STATEMENTS (wording) that depend on these nulls")

    def stmt(ln, snip, text, f, suggestion=None):
        assert snip in paper[ln - 1], f"line {ln} does not contain {snip!r}"
        o, w = f("old"), f("new")
        st = "HOLDS" if o == w else "FLIPS"
        say(f"  l.{ln:<4d} {text}: old {o}, new {w} -> {st}")
        if st == "FLIPS" and suggestion:
            say(f"         suggested replacement (Tally's, for Becky to choose): {suggestion}")

    stmt(438, "no random rotation reaches the observed score (0.840 against a maximum of 0.832)",
         "'no random rotation reaches the observed score' (Qwen lab anchors plain; rotations at or above, half-pair)",
         lambda a: g(a, "R3_qwen3_8b_na", "plain", "A", "gehp") == 0,
         "'only 1 of 1,000 random rotations reaches the observed score (0.840; the largest is 0.844)'")
    stmt(309, "below Qwen's 0.644 random-rotation 95th percentile",
         "M2 Qwen </think> 0.642 is 'below Qwen's random-rotation 95th'", lambda a: 0.642 < float(rnd(g(a, "R1_qwen3_8b", "k6", "A", "q95_100"), 3)))
    stmt(438, "three of the four lower bounds sit just below", "Qwen: 'three of the four lower bounds sit just below their 95th' (0.682, 0.630, 0.632 below; 0.729 clears)",
         lambda a: (0.682 < float(rnd(g(a, "R3_qwen3_8b_alp", "plain", "A", "q95"), 3)), 0.630 < float(rnd(g(a, "R3_qwen3_8b_alp", "implied", "A", "q95"), 3)),
                    0.632 < float(rnd(g(a, "R3_qwen3_8b_na", "implied", "A", "q95"), 3)), 0.729 < float(rnd(g(a, "R3_qwen3_8b_na", "plain", "A", "q95"), 3))))
    stmt(439, "every implied lower bound dips below its 95th percentile", "Gemma: 'every implied lower bound dips below its 95th' (0.835, 0.882, 0.724, 0.745)",
         lambda a: tuple(lo < float(rnd(g(a, n, "implied", "A", "q95"), 3)) for lo, n in
                         ((0.835, "R3_gemma31b_alp"), (0.882, "R3_gemma31b_na"), (0.724, "R3_gemma26b_alp"), (0.745, "R3_gemma26b_na"))))
    stmt(210, "stays above the 95th percentile for all three main targets and all twelve", "Sec 3: real above the 95th, R1 3 of 3 and R3 12 of 12, both shared scales",
         lambda a: all(g(a, n, c, r, "real") > g(a, n, c, r, "q95") for (arm, n, c, r) in S if arm == a and r in ("B", "C") and n != "R1_qwen3_8b_last"))
    stmt(454, "above the 95th percentile of 1,000 random rotations (0.72 to 0.73", "Qwen implied scores above the random 95th (recipe A)",
         lambda a: all(g(a, n, "implied", "A", "real") > g(a, n, "implied", "A", "q95") for n in ("R3_qwen3_8b_alp", "R3_qwen3_8b_na")))
    stmt(425, "All twelve cells clear the 95th percentile at the point value", "R3: all twelve cells clear the 95th (recipe A)",
         lambda a: all(g(a, n, c, "A", "real") > g(a, n, c, "A", "q95") for (arm, n, c, r) in S if arm == a and n.startswith("R3") and r == "A"))
    stmt(210, "where the limit is about 50", "Sec 3: closest cell's counts under the limit of about 50", lambda a: max(g(a, "R3_gemma31b_alp", "implied", r, "gehp") for r in "BC") < 50)

    fl = lambda x: float(x)  # noqa: E731
    stmt(441, "transfer sits at or below the 95th percentile on 26B", "Bar swap 26B: real at or below the random 95th (0.5833 Alpaca, 0.5938 lab anchors)",
         lambda a: tuple(fl(vb(a, "gemma26b", an, "rot", 0)) <= fl(vb(a, "gemma26b", an, "rot", 1)) for an in ("Alpaca", "Lantern")))
    stmt(441, "barely edges its random rotations on Qwen", "Bar swap Qwen: rot real above 95th and max (both anchor sets); wrot real vs max (Alpaca below, lab above)",
         lambda a: tuple(fl(vb(a, "qwen3_8b", an, "rot", 0)) > fl(vb(a, "qwen3_8b", an, "rot", i)) for an in ("Alpaca", "Lantern") for i in (1, 2))
         + tuple(fl(vb(a, "qwen3_8b", an, "wrot", 0)) > fl(vb(a, "qwen3_8b", an, "wrot", 2)) for an in ("Alpaca", "Lantern")))
    stmt(441, "and edges them on 31B", "Bar swap 31B: Alpaca real above the random max; lab anchors real above the random 95th",
         lambda a: (fl(vb(a, "gemma31b", "Alpaca", "rot", 0)) > fl(vb(a, "gemma31b", "Alpaca", "rot", 2)),
                    fl(vb(a, "gemma31b", "Lantern", "rot", 0)) > fl(vb(a, "gemma31b", "Lantern", "rot", 1))))
    stmt(444, "its random-rotation maximum jumped", "Qwen whitened map: its random max above the rotation's random max, and above its own real score (both anchor sets)",
         lambda a: tuple((fl(VA[a][("qwen3_8b", an, "wrot")]["mx"]) > fl(VA[a][("qwen3_8b", an, "rot")]["mx"]),
                          fl(VA[a][("qwen3_8b", an, "wrot")]["mx"]) > fl(VA[a][("qwen3_8b", an, "wrot")]["real"])) for an in ("Alpaca", "CC-BY")))
    stmt(400, "the 95th percentile reaches 23 to 24 of 24 implied pairs", "Paired Trap: random rotations reach nearly every paired count (implied 95th at least 23 of 24)",
         lambda a: min(col(a, 1000, "im95")) >= 23)

    say()
    say("== NOT COVERED (rotation-derived printed values found in the release whose producers were not rerun here)")
    say("  none found beyond the families above (coverage of the paper itself: see the report; lines outside those read may hold more)")
    open(OUT, "x", encoding="utf-8").write("\n".join(lines_out) + "\n")


if __name__ == "__main__":
    main()
