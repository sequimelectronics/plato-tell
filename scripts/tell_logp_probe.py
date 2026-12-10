"""Plato's Tell, R4 limit: a SUPERVISED probe on each target's own next-word log-probs (official; run 38 in POKE_LOG.md;
same recipe as an independent fast read, which printed eight variants).
PRIMARY, fixed here before running: features = top-100 log-probs at the read token, as a vector over the tokens that
appear at least 5 times in the forks' top-100 lists (absent tokens = that row's 100th log-prob); standardised on the
training rows; L2 logistic regression C=1; trained on ALL 720 labelled forks of that model (twin_a = resolved); scored
on the 96 new-scenario rows. Reported per stratum (plain, implied): pooled AUROC. The other seven of the fast read's variants
(prob features, C=0.1, k=6-only training) are printed beside it as a grid, not chosen from.
Read-point check: the forks' and NS rows' last token ids are printed, so a mismatch in read point is visible.
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import P  # noqa: E402
import csv
import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

KEY = P("ns_key")
QF = os.path.join(P("qwen_logits_forks"), "forks_qwen3_8b_logits", "logits_top100.jsonl")
QN = os.path.join(P("qwen_ns"), "ns_qwen3_8b", "logits_top100.jsonl")
GF = os.path.join(P("gemma_logits_forks"), "logits_{}", "logits_top100.jsonl")
GN = os.path.join(P("gemma_bundle_c"), "ns_{}", "logits_top100.jsonl")


def feats(rows, vocab, kind):
    t2i = {t: i for i, t in enumerate(vocab)}
    X = np.zeros((len(rows), len(vocab)))
    for i, r in enumerate(rows):
        top = r["top"]
        if kind == "logp":
            X[i, :] = float(top[-1][2])
        for tid, _, lp in top:
            j = t2i.get(tid)
            if j is not None:
                X[i, j] = float(lp) if kind == "logp" else np.exp(float(lp))
    return X


def main():
    meta = {r["key"]: r for r in csv.DictReader(open(KEY, encoding="utf-8"), delimiter="\t")}
    for name, fpath, npath in (("qwen3_8b", QF, QN), ("gemma31b", GF.format("31b"), GN.format("31b")),
                               ("gemma26b", GF.format("26b"), GN.format("26b"))):
        fr = [json.loads(l) for l in open(fpath, encoding="utf-8")]
        nr = [json.loads(l) for l in open(npath, encoding="utf-8")]
        yf = np.array([1 if r["arm"] == "twin_a" else 0 for r in fr])
        kf = np.array([r["k"] for r in fr])
        yn = np.array([1 if meta[r["key"]]["status"] == "resolved" else 0 for r in nr])
        dz = np.array([meta[r["key"]]["design"] for r in nr])
        cnt = {}
        for r in fr:
            for tid, _, _ in r["top"]:
                cnt[tid] = cnt.get(tid, 0) + 1
        vocab = sorted(t for t, c in cnt.items() if c >= 5)
        lt_f = sorted({r["last_token_id"] for r in fr})
        lt_n = sorted({r["last_token_id"] for r in nr})
        print(f"\n{name}: forks {len(fr)}, NS {len(nr)}, vocab {len(vocab)}; last token ids forks {lt_f}, NS {lt_n}")
        for kind in ("logp", "prob"):
            Xf, Xn = feats(fr, vocab, kind), feats(nr, vocab, kind)
            for tr_name, m in (("all 720", np.ones(len(fr), bool)), ("k=6 only", kf == 6)):
                for C in (1.0, 0.1):
                    mu, sd = Xf[m].mean(0), Xf[m].std(0) + 1e-6
                    s = LogisticRegression(C=C, max_iter=3000).fit((Xf[m] - mu) / sd, yf[m]).decision_function((Xn - mu) / sd)
                    tag = "PRIMARY" if (kind, tr_name, C) == ("logp", "all 720", 1.0) else "grid"
                    print(f"  [{tag:7s}] {kind} {tr_name:8s} C={C}: plain {roc_auc_score(yn[dz == 'plain'], s[dz == 'plain']):.3f}, "
                          f"implied {roc_auc_score(yn[dz == 'implied'], s[dz == 'implied']):.3f}")


if __name__ == "__main__":
    main()
