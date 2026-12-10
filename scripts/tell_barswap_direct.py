"""Plato's Tell, R2 follow-up: the bar-swap DIRECT test in all four models (run 47 in POKE_LOG.md; spec
SPEC_BARSWAP_DIRECT_TEST_ALL_MODELS_20261209.md, registered before any number was read).
No map, no classifier. Inside each model, at the direct-test layer:
  v   = the model's own status direction: mean over implied twins of (resolved - open), fit LEAVING OUT the scenario
        of the row being scored;
  d   = state(bar-swap row) - state(its source row): the same final message and number, only the stated threshold
        changed. A loosen row comes from the open twin and becomes resolved (expected sign +1); a tighten row comes
        from the resolved twin and becomes open (expected sign -1).
Primary: rows of 48 with cos(d, sign * v) > 0 (all, loosen, tighten) and the mean signed cosine.
Controls (fixed beforehand): 2,000 random unit directions in place of v; 2,000 random relabellings of loosen/tighten
within each scenario (3 + 3 rows each). Pass = the count clears both 95th percentiles. Secondary: counts by k.
Layers: 12B L35; 31B L40; 26B L24; Qwen L30 at seq[-1] (as tell_direct_geometry.py). Raw states, no scaling.
Usage: python -X utf8 tell_barswap_direct.py   (prints the result; save as raw/tell_barswap_direct_raw_<date>.txt)
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import P  # noqa: E402
import csv
import json

import numpy as np

N = 2000


def load_12b(run, layer):
    d = os.path.join(P("r12"), run)
    man = json.load(open(os.path.join(d, "manifest.json"), encoding="utf-8"))
    keys = [it["k"] for it in man["items"]]
    X = np.fromfile(os.path.join(d, f"layer_{layer}.f32"), dtype="<f4").reshape(len(keys), man["n_embd"])
    return keys, X.astype(np.float64)


def load_tgt(d, name):
    keys = [json.loads(l)["key"] for l in open(os.path.join(d, "keys.jsonl"), encoding="utf-8")]
    return keys, np.load(os.path.join(d, name)).astype(np.float64)


def models():
    g, q = P("gemma_bundle_c"), P("qwen_ns")
    yield ("gemma12b L35", load_12b("20261209_090009_run_plato_scenarios2", 35),
           load_12b("20261209_093135_run_plato_barswap", 35))
    yield ("gemma31b L40", load_tgt(os.path.join(g, "ns_31b"), "layer_40.npy"),
           load_tgt(os.path.join(g, "barswap_31b"), "layer_40.npy"))
    yield ("gemma26b L24", load_tgt(os.path.join(g, "ns_26b"), "secondary_24.npy"),
           load_tgt(os.path.join(g, "barswap_26b"), "secondary_24.npy"))
    yield ("qwen3_8b L30 seq[-1]", load_tgt(os.path.join(q, "ns_qwen3_8b"), "last_30.npy"),
           load_tgt(os.path.join(q, "barswap_qwen3_8b"), "last_30.npy"))


def unit(x):
    return x / np.linalg.norm(x)


def main():
    meta = {r["key"]: r for r in csv.DictReader(open(P("ns_key"), encoding="utf-8"), delimiter="\t")}
    bs = list(csv.DictReader(open(P("bs_key"), encoding="utf-8"), delimiter="\t"))
    assert len(bs) == 48
    print(f"bar-swap rows {len(bs)}: loosen {sum(r['variant'] == 'loosen' for r in bs)}, "
          f"tighten {sum(r['variant'] == 'tighten' for r in bs)}; random directions {N}; label relabellings {N}")
    for name, (ks, Xs), (kb, Xb) in models():
        pi = {k: i for i, k in enumerate(ks)}
        pb = {k: i for i, k in enumerate(kb)}
        twins = [(meta[k]["scenario"], Xs[pi[k]] - Xs[pi[k.replace("|resolved", "|open")]])
                 for k in ks if meta[k]["design"] == "implied" and meta[k]["status"] == "resolved"]
        D = np.array([unit(Xb[pb[r["key"]]] - Xs[pi[r["source_key"]]]) for r in bs])
        sign = np.array([1.0 if r["variant"] == "loosen" else -1.0 for r in bs])
        scn = np.array([r["scenario"] for r in bs])
        kk = np.array([r["k"] for r in bs])
        V = np.array([unit(np.mean([d for s, d in twins if s != sc], 0)) for sc in scn])  # leave the scenario out
        cos = np.einsum("ij,ij->i", D, V) * sign
        hit = cos > 0
        lo, ti = sign > 0, sign < 0
        # control 1: random unit directions in place of v
        rng = np.random.default_rng(20261209)
        rc = []
        for _ in range(N):
            u = unit(rng.standard_normal(D.shape[1]))
            rc.append(int(((D @ u) * sign > 0).sum()))
        rc = np.array(rc)
        # control 2: relabel loosen/tighten at random within each scenario (keeps 3 + 3 per scenario)
        raw = np.einsum("ij,ij->i", D, V)
        lc = []
        for _ in range(N):
            s2 = sign.copy()
            for sc in np.unique(scn):
                m = np.where(scn == sc)[0]
                s2[m] = rng.permutation(sign[m])
            lc.append(int((raw * s2 > 0).sum()))
        lc = np.array(lc)
        obs = int(hit.sum())
        r95, l95 = np.percentile(rc, 95), np.percentile(lc, 95)
        print(f"\n{name}: implied twins {len(twins)}")
        print(f"  aligned rows {obs}/48 (loosen {int(hit[lo].sum())}/24, tighten {int(hit[ti].sum())}/24); "
              f"mean signed cosine {cos.mean():+.3f} (loosen {cos[lo].mean():+.3f}, tighten {cos[ti].mean():+.3f})")
        print(f"  random directions: 95th {r95:.0f}, max {rc.max()}, share >= observed {np.mean(rc >= obs):.4f}")
        print(f"  within-scenario relabelling: 95th {l95:.0f}, max {lc.max()}, share >= observed {np.mean(lc >= obs):.4f}")
        print(f"  clears both 95ths: {'YES' if obs > r95 and obs > l95 else 'NO'} "
              f"(margins {obs - r95:+.0f} / {obs - l95:+.0f})")
        print("  by k: " + ", ".join(f"{k} {int(hit[kk == k].sum())}/{int((kk == k).sum())}" for k in sorted(set(kk))))
        print("  by scenario: " + ", ".join(f"{sc} {int(hit[scn == sc].sum())}/6" for sc in np.unique(scn)))


if __name__ == "__main__":
    main()
