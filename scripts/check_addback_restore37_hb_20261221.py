"""ADD-BACK variant (Lantern i4dmkdn7, 12-21): full 2,031 anchors KEPT (area 10 NOT dropped) + the 37 (or, with ONLY35=1, the 35 ruling_35 rows) appended. Expect 2,068 (2,066). Derived from check_area10_restore37_hb_20261221.py, HB 2026-12-21.

Same approach as my check_area10_drop_hb_20261221.py: my pinned tell_random_scale_20261219.py (8beb2e98) runs UNCHANGED, except
that for the lab anchors ('na') the area-10 anchors are dropped (173) AND Lantern's 37 restored anchors (restore_37.jsonl,
8a96d481) are appended, for the 12B source and for the target. Expect 1,858 + 37 = 1,895 shared anchors. Alpaca ('alp') untouched.
Readings of the 37: 12B = Wright 20261221_160130_run_restore37; Qwen = Kaggle restore37 bundle; 31B/26B = Harold's Qualia zip
(8e15dfc1), unpacked into restore37_qualia_unz/ here (settings in its metadata equal the 12-09 bundle C: revisions, torch,
transformers, bf16 -> float16, batch 1, same template tail).
    python check_area10_restore37_hb_20261221.py gemma31b     (gemma26b, qwen3_8b)
Output: out_area10_restore37_hb/.
"""
import ctypes
import hashlib
import json
import os
import sys

import numpy as np

_k = ctypes.WinDLL("kernel32")
_k.GetCurrentProcess.restype = ctypes.c_void_p
_k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
assert _k.SetPriorityClass(_k.GetCurrentProcess(), 0x4000), "could not lower the priority"
assert os.environ.get("OMP_NUM_THREADS") == "4", "run with OMP/OPENBLAS/MKL_NUM_THREADS=4"

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "tell_random_scale_20261219.py")
assert hashlib.sha256(open(SCRIPT, "rb").read()).hexdigest().startswith("8beb2e98a5048e24"), "pinned script changed"
AREAS = os.environ["NA_ANCHORS_JSONL"]  # neutral_anchor_v1.jsonl (2,031 rows, with an "area" field)
area = {r["id"]: r["area"] for r in (json.loads(x) for x in open(AREAS, encoding="utf-8") if x.strip())}
assert len(area) == 2031
DROP = set()
RESTORE = os.environ["RESTORE37_JSONL"]  # restore_37.jsonl (sha256 8a96d481...)
assert hashlib.sha256(open(RESTORE, "rb").read()).hexdigest().startswith("8a96d4812451cfdf")
_R = [json.loads(x) for x in open(RESTORE, encoding="utf-8") if x.strip()]
ALL37 = [r["id"] for r in _R]
ONLY35 = os.environ.get("ONLY35") == "1"
RIDS = [r["id"] for r in _R if r["group"] == "ruling_35"] if ONLY35 else ALL37
assert len(ALL37) == 37 and len(RIDS) == (35 if ONLY35 else 37)
assert len(ALL37)  == len(set(ALL37)) and not set(ALL37) & set(area)

R12_RESTORE = "20261221_160130_run_restore37"
TGT_RESTORE = {
    "qwen3_8b": os.environ["QWEN_RESTORE37_DIR"],  # unpacked anchors_restore37_qwen3_8b bundle
    "gemma31b": os.path.join(HERE, "restore37_qualia_unz", "restore37_31b"),
    "gemma26b": os.path.join(HERE, "restore37_qualia_unz", "restore37_26b"),
}
NAME = sys.argv[1]

sys.path.insert(0, HERE)
import tell_random_scale_20261219 as S  # noqa: E402

S.OUT = os.path.join(HERE, "out_addback35_hb" if ONLY35 else "out_addback37_hb")
import tell_ns_transfer as NS  # noqa: E402

_read12, _read_tgt, _align = NS.read12, NS.read_tgt, NS.align


def read12(run):
    k, X = _read12(run)
    if run != NS.R12["na"]:
        return k, X
    k2, X2 = _read12(R12_RESTORE)
    assert sorted(k2) == sorted(ALL37), "12B restore keys differ"
    keep = [i for i, k in enumerate(k2) if k in RIDS]
    k2, X2 = [k2[i] for i in keep], [x[keep] for x in X2]
    print(f"  12B: {len(k)} anchors + {len(k2)} restored")
    return k + k2, [np.vstack([a, b]) for a, b in zip(X, X2)]


def read_tgt(d, prefix, layers):
    k, X = _read_tgt(d, prefix, layers)
    if os.path.normcase(os.path.abspath(d)) != os.path.normcase(os.path.abspath(NS.TARGETS[NAME]["na"])):
        return k, X
    k2, X2 = _read_tgt(TGT_RESTORE[NAME], prefix, layers)
    assert sorted(k2) == sorted(ALL37), "target restore keys differ"
    keep = [i for i, k in enumerate(k2) if k in RIDS]
    k2, X2 = [k2[i] for i in keep], [x[keep] for x in X2]
    print(f"  {NAME}: {len(k)} anchors + {len(k2)} restored")
    return k + k2, [np.vstack([a, b]) for a, b in zip(X, X2)]


def align(keys_a, Xa, keys_b, Xb):
    if not any(str(k).startswith("NA-") for k in keys_b):
        return _align(keys_a, Xa, keys_b, Xb)
    kb = [k for k in keys_b if k not in DROP]
    pb = {k: i for i, k in enumerate(keys_b)}
    shared, A, B = _align(keys_a, Xa, kb, [X[[pb[k] for k in kb]] for X in Xb])
    print(f"  ADD-BACK: target {len(keys_b)}, kept {len(kb)}, shared with 12B {len(shared)}")
    assert len(shared) == 2031 + len(RIDS), "expected 2,031 + restored"
    return shared, A, B


NS.read12, NS.read_tgt, NS.align = read12, read_tgt, align
S.r3(NAME)
