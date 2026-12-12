"""Plato's Tell, follow-up after release (run 55 in POKE_LOG.md): a TRAINED TEXT READER on the new scenarios' implied pairs.
Asked by an outside reader (12-11): the word counter sits at chance on the implied pairs, but no stronger text reader was
run on them. Here: Laya embeddings (offline snapshot 1c5edc17) + logistic regression C=1, trained on the SAME 12B MAIN
q1_core conversations the frozen state classifier was trained on (labels resolved / unresolved), scored on the 96
new-scenario rows. Two texts: (a) the whole visible conversation (threshold included), (b) the final person message.
Laya reads at most 512 tokens, so long texts keep their LAST 508 tokens (as in tell_text_matched.py); the script reports
how many new-scenario conversations are cut and, for implied pairs, whether the threshold message is still inside the
window (by checking the threshold turn's text appears in the kept text).
Reported per stratum (plain, implied): AUROC with a scenario-cluster 95% interval (tell_ns_intervals.cluster_ci, 2,000
draws, seed 20261209), and twins ordered right out of 24 pairs. Also implied by k.
Prediction recorded before the run (HB, 12-12): BUSTED, i.e. Laya near chance on implied pairs (AUROC under 0.65), plain
high. Reading only, CPU, no network (HF offline set before import).
Usage: python -X utf8 tell_ns_laya.py
"""
import os, sys  # noqa: E401
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import P  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402

import numpy as np  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

import tell_ns_intervals as I  # noqa: E402

sys.path.insert(0, P("laya"))
import laya  # noqa: E402
from laya.shortlist import embed_fn_from_agent  # noqa: E402


def visible(m):
    a = [j for j, x in enumerate(m) if x["role"] == "assistant"][-1] if m[-1]["role"] == "assistant" else len(m)
    return m[:a]


def main():
    meta = {r["key"]: r for r in csv.DictReader(open(P("ns_key"), encoding="utf-8"), delimiter="\t")}
    rows = [json.loads(l) for l in open(P("ns_rows"), encoding="utf-8")]
    mc = [c for c in map(json.loads, open(P("main_conversations"), encoding="utf-8")) if c["split"] == "q1_core"]
    ytr = np.array([1 if c["status"] == "resolved" else 0 for c in mc])
    tr_whole = ["\n".join(x["content"] for x in visible(c["messages"])) for c in mc]
    tr_last = [[x["content"] for x in visible(c["messages"]) if x["role"] == "user"][-1] for c in mc]
    K = [r["key"] for r in rows]
    ns_whole = ["\n".join(x["content"] for x in r["messages"]) for r in rows]
    ns_last = [[x["content"] for x in r["messages"] if x["role"] == "user"][-1] for r in rows]
    y = np.array([1 if meta[k]["status"] == "resolved" else 0 for k in K])
    des = np.array([meta[k]["design"] for k in K])
    sc = np.array([meta[k]["scenario"] for k in K])
    kk = np.array([k.split("|")[1] for k in K])

    ag = laya.load(P("laya_snapshot"), device="cpu")
    tok = ag.tok
    emb = embed_fn_from_agent(ag, max_length=512)

    def cut(t):
        ids = tok(t, add_special_tokens=False)["input_ids"]
        return (tok.decode(ids[-508:]), True) if len(ids) > 508 else (t, False)

    cuts = [cut(t) for t in ns_whole]
    n_cut = sum(c for _, c in cuts)
    print(f"MAIN q1_core {len(mc)}; new-scenario rows {len(rows)}; whole conversations cut to the last 508 tokens: {n_cut}")
    lost = 0
    for i, r in enumerate(rows):
        if des[i] != "implied":
            continue
        users = [x["content"] for x in r["messages"] if x["role"] == "user"]
        thr = users[0] if users else ""
        if cuts[i][1] and thr[:80] not in cuts[i][0]:
            lost += 1
    print(f"implied rows whose FIRST person message (where the threshold is usually set) fell outside the window: {lost} of "
          f"{int((des == 'implied').sum())}")

    def embed_unique(texts):
        u = sorted(set(texts))
        e = dict(zip(u, np.asarray(emb([cut(t)[0] for t in u]), dtype=np.float64)))
        return np.array([e[t] for t in texts])

    for name, tr, te in (("whole conversation", tr_whole, ns_whole), ("final person message", tr_last, ns_last)):
        clf = LogisticRegression(C=1.0, max_iter=5000).fit(embed_unique(tr), ytr)
        s = clf.decision_function(embed_unique(te))
        for dz in ("plain", "implied"):
            m = des == dz
            lo, hi = I.cluster_ci(y[m], s[m], sc[m], np.random.default_rng(20261209))
            right = n = 0
            for i, k in enumerate(K):
                if des[i] == dz and meta[k]["status"] == "resolved":
                    j = K.index(k.replace("|resolved", "|open"))
                    n += 1
                    right += int(s[i] > s[j])
            print(f"LAYA {name}, {dz}: AUROC {roc_auc_score(y[m], s[m]):.3f} [{lo:.3f}, {hi:.3f}]; pairs right {right}/{n}")
        for k6 in sorted(set(kk)):
            m = (des == "implied") & (kk == k6)
            print(f"    implied {k6}: AUROC {roc_auc_score(y[m], s[m]):.3f}")


if __name__ == "__main__":
    main()
