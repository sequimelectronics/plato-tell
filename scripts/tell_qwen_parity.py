"""Plato's Tell, Deep Review weakness 1 on a model we already hold in bfloat16: Qwen3-8B read in 4-bit through
llama.cpp (bartowski Q4_K_M, b12024; Wright's runs) and in bfloat16 through transformers (Kaggle read), same 720 fork
token rows (spec SPEC_QWEN_4BIT_VS_BF16_PARITY_20261209.md; run 53 in POKE_LOG.md).
Pairing: the bf16 file index XX (hidden_states[XX]) = 4-bit layer_(XX-1).f32 for XX = 4..32; bf16 36 = 4-bit norm.f32.
Positions: seq[-1] (bf16 last_XX) and </think> (bf16 think_close_XX).
  1. Row cosine per paired layer (median / 5th pct / min) and median norm ratio (4-bit / bf16).
  2. Linear-map check per layer: least squares from 4-bit to bf16 fitted on a random half of the rows (in the top-256
     principal components of the 4-bit half), share of bf16 variance explained on the other half.
  3. Qwen's own fork classifier (BandClassifier, band 22/24/28/30, leave one family out), trained on one read and
     scored on the other, beside each read on itself: AUROC at k = 6 with family interval.
  4. Frozen cut-off (score 0) balanced accuracy, bf16-trained classifier on the 4-bit read, and the reverse.
Usage: python -X utf8 tell_qwen_parity.py
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import P  # noqa: E402
import json

import numpy as np

import tell_transfer as T  # noqa: E402

RUNS = {"last": "20261210_004232_run_qwen_forks", "think": "20261210_004849_run_qwen_forks_think"}
PREFIX = {"last": "last_", "think": "think_close_"}
BFDIR = os.path.join(P("qwen_forks_anchors"), "forks_qwen3_8b")
Q4DIR = os.environ.get("Q4_DIR", "E:/llama-build/tm-layer-readings-out")
IDX = [4, 8, 12, 16, 18, 20, 22, 24, 26, 28, 30, 32, 36]
BAND = [22, 24, 28, 30]


def q4(pos, idx):
    d = os.path.join(Q4DIR, RUNS[pos])
    man = json.load(open(os.path.join(d, "manifest.json"), encoding="utf-8"))
    keys = [it["k"] for it in man["items"]]
    f = "norm.f32" if idx == 36 else f"layer_{idx - 1}.f32"
    return keys, np.fromfile(os.path.join(d, f), dtype="<f4").reshape(len(keys), man["n_embd"]).astype(np.float64)


def bf(pos, idx):
    keys = [json.loads(l)["item_id"] for l in open(os.path.join(BFDIR, "keys.jsonl"), encoding="utf-8")]
    return keys, np.load(os.path.join(BFDIR, f"{PREFIX[pos]}{idx:02d}.npy")).astype(np.float64)


def pair(pos, idx):
    kq, A = q4(pos, idx)
    kb, B = bf(pos, idx)
    pb = {k: i for i, k in enumerate(kb)}
    return kq, A, B[[pb[k] for k in kq]]


def bacc(y, s):
    p = s > 0
    return 0.5 * (np.mean(p[y == 1]) + np.mean(~p[y == 0]))


def lofo(Xtr, Xte, y, fam):
    s = np.full(len(y), np.nan)
    for f in sorted(set(fam)):
        te = fam == f
        s[te] = T.BandClassifier().fit([X[~te] for X in Xtr], y[~te]).score([X[te] for X in Xte])
    return s


def main():
    info = {x["item_id"]: x for x in map(json.loads, open(P("forks"), encoding="utf-8"))}
    rng = np.random.default_rng(20261209)
    for pos in ("last", "think"):
        print(f"\n=== position {pos} ({PREFIX[pos]}) ===")
        keys = None
        print("1-2. per layer: cosine median / 5th / min; norm ratio 4-bit/bf16; held-out variance explained by a linear map")
        for idx in IDX:
            keys, A, B = pair(pos, idx)
            c = np.sum(A * B, 1) / (np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1))
            r = np.linalg.norm(A, axis=1) / np.linalg.norm(B, axis=1)
            perm = rng.permutation(len(A))
            h1, h2 = perm[: len(A) // 2], perm[len(A) // 2:]
            mu_a, mu_b = A[h1].mean(0), B[h1].mean(0)
            _, _, Vt = np.linalg.svd(A[h1] - mu_a, full_matrices=False)
            V = Vt[:256].T
            W = np.linalg.lstsq((A[h1] - mu_a) @ V, B[h1] - mu_b, rcond=None)[0]
            pred = (A[h2] - mu_a) @ V @ W + mu_b
            r2 = 1 - np.sum((B[h2] - pred) ** 2) / np.sum((B[h2] - B[h2].mean(0)) ** 2)
            lab = "norm" if idx == 36 else f"{idx:4d}"
            print(f"  {lab}: cos {np.median(c):.4f} / {np.percentile(c, 5):.4f} / {c.min():.4f}; ratio {np.median(r):.3f}; "
                  f"linear map R2 {r2:.4f}")
        Xq, Xb = [], []
        for idx in BAND:
            _, A, B = pair(pos, idx)
            Xq.append(A)
            Xb.append(B)
        y = np.array([1 if info[k]["arm"] == "twin_a" else 0 for k in keys])
        fam = np.array([info[k]["pair_id"] for k in keys])
        m6 = np.array([info[k]["k"] for k in keys]) == 6
        print("3-4. Qwen's own fork classifier, band 22/24/28/30, leave one family out, k = 6")
        for nm, tr, te in (("bf16 -> bf16 ", Xb, Xb), ("4-bit -> 4-bit", Xq, Xq),
                           ("bf16 -> 4-bit", Xb, Xq), ("4-bit -> bf16", Xq, Xb)):
            s = lofo(tr, te, y, fam)
            lo, hi = T.boot_ci(y[m6], s[m6], rng, fam=fam[m6])
            print(f"  train {nm}: AUROC {T.auc(y[m6], s[m6]):.3f} [{lo:.3f}, {hi:.3f}]; frozen cut-off bAcc "
                  f"{bacc(y[m6], s[m6]):.3f}; all k AUROC {T.auc(y, s):.3f}")


if __name__ == "__main__":
    main()
