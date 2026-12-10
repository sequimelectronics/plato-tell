"""Plato's Tell, R3 direct geometry (official; run 36 in POKE_LOG.md, a follow-up to an independent fast read and to run 33).
No map, no classifier: inside each model, the implied twin differences (resolved minus open, same scenario and k) are
compared by cosine. If the difference tracked the NUMBER, pairs across the scenario writer's 4/4 split (higher = resolved vs
higher = open) would point opposite ways; if it tracks the STATUS, they agree.
Two counts, because two definitions were in use: (A) ACROSS-SPLIT pairs only (12 x 12 = 144; run 33's statistic);
(B) all pairs from DIFFERENT scenarios (276 - 24 same-scenario = 252; the cross-check's statistic).
Layers: 12B L35; 31B L40; 26B L24; Qwen L30 at seq[-1] (single-layer picks, registered as NS secondaries).
Also: one random-direction control per model (signs of a random projection give no cosine structure; reported as the
count expected under unrelated directions = half).
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import P  # noqa: E402
import csv
import json
import os

import numpy as np

O12 = os.path.join(P("r12"), "20261209_090009_run_plato_scenarios2")
QG = P("gemma_bundle_c")
QW = os.path.join(P("qwen_ns"), "ns_qwen3_8b")
KEY = P("ns_key")


def load_12b(layer):
    man = json.load(open(os.path.join(O12, "manifest.json"), encoding="utf-8"))
    keys = [it["k"] for it in man["items"]]
    X = np.fromfile(os.path.join(O12, f"layer_{layer}.f32"), dtype="<f4").reshape(len(keys), man["n_embd"])
    return keys, X.astype(np.float64)


def load_tgt(d, name):
    keys = [json.loads(l)["key"] for l in open(os.path.join(d, "keys.jsonl"), encoding="utf-8")]
    return keys, np.load(os.path.join(d, name)).astype(np.float64)


def main():
    meta = {r["key"]: r for r in csv.DictReader(open(KEY, encoding="utf-8"), delimiter="\t")}
    models = [("gemma12b L35", *load_12b(35)),
              ("gemma31b L40", *load_tgt(os.path.join(QG, "ns_31b"), "layer_40.npy")),
              ("gemma26b L24", *load_tgt(os.path.join(QG, "ns_26b"), "secondary_24.npy")),
              ("qwen3_8b L30 seq[-1]", *load_tgt(QW, "last_30.npy"))]
    for name, keys, X in models:
        pos = {k: i for i, k in enumerate(keys)}
        D, grp, scn = [], [], []
        for k in keys:
            m = meta[k]
            if m["design"] == "implied" and m["status"] == "resolved":
                o = k.replace("|resolved", "|open")
                d = X[pos[k]] - X[pos[o]]
                D.append(d / np.linalg.norm(d))
                grp.append(m["higher_is"])
                scn.append(m["scenario"])
        D = np.array(D)
        C = D @ D.T
        n = len(D)
        cross = [C[i, j] for i in range(n) for j in range(i + 1, n) if grp[i] != grp[j]]
        diffs = [C[i, j] for i in range(n) for j in range(i + 1, n) if scn[i] != scn[j]]
        same = [C[i, j] for i in range(n) for j in range(i + 1, n) if grp[i] == grp[j] and scn[i] != scn[j]]
        print(f"{name}: twins {n}; (A) across the 4/4 split: positive {sum(c > 0 for c in cross)}/{len(cross)}, "
              f"mean cosine {np.mean(cross):+.3f}; (B) all different-scenario pairs: positive "
              f"{sum(c > 0 for c in diffs)}/{len(diffs)}, mean {np.mean(diffs):+.3f}; same-direction group, "
              f"different scenarios: mean {np.mean(same):+.3f}")


if __name__ == "__main__":
    main()
