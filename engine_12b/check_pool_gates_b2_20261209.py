"""Check the three gates of the reader's new --spans option (pooled layer readings; LlamaUpgrade, 2026-12-08).
Files only: no model, no server, no network. Reads reader output folders under ROOT and never writes anything.

Each reader output folder holds layer_<N>.f32 (the last-token state: rows x 3840 little-endian float32, row-major),
norm.f32 (same shape), manifest.json ("n_items", "layers", "items": [{"k": key, ...}] in row order) and, when the
reader ran with --spans, pool_layer_<N>.f32 (the mean state over each item's span, same shape) with "pool_layers" and
"pool_layers_skipped" in the manifest. Folders are given by NAME (no path separators); they live under ROOT.
Every gate first checks that each named folder exists and holds manifest.json, and that every .f32 it reads has a size
of rows x 3840 x 4 bytes (rows = the folder's "n_items").

  python -I check_pool_gates_20261208.py gate-a POOL_GATE1_FOLDER STORED_FORKS_FOLDER
      For every layer N in POOL's "pool_layers": POOL/pool_layer_N.f32 (5 rows) must be BIT-IDENTICAL to the first
      5 rows of STORED/layer_N.f32, and POOL's 5 item keys must equal STORED's first 5 keys. Also reports the layers
      the reader skipped as not poolable.
  python -I check_pool_gates_20261208.py gate-b POOLED_ANCHORS_FOLDER GATE2_SINGLE_READS_FOLDER
      GATE2's item keys are "<key>|t<t>", grouped by <key> (5 keys, in order, t consecutive). For each key and each
      layer N in POOLED's "pool_layers": the float64 mean of that key's GATE2 rows of layer_N.f32 against the
      POOLED/pool_layer_N.f32 row with item key <key>. Reports per layer the max absolute difference and the max
      absolute difference divided by the pooled row's RMS. PASS if the relative figure is <= TOL for every layer and
      key. The two routes run the model with different micro-batch shapes (one long span read vs. single reads per
      position), so bit-identity is NOT expected, only float agreement. Also reports the span lengths (rows per key).
  python -I check_pool_gates_20261208.py gate-c POOL_BUILD_FOLDER STORED_FOLDER
      Every layer_<N>.f32 and norm.f32 present in BOTH folders must be byte-identical over the first min(rows) rows,
      and the item keys of those rows must be equal (the pooled build's ordinary last-token outputs are unchanged).

  python -I check_pool_gates_b2_20261209.py gate-b2 POOLED_ANCHORS_FOLDER GATE3_FOLDER      (12-09, ONE route)
      Gate b compared two routes (a full row against truncated prompts) and failed: this engine's readings shift
      with batch shape at about the one percent level. Gate b2 stays in one route. GATE3 holds, for 5 anchors, the
      FULL row repeated once per span position with a one-token span there (keys "<key>|t<t>"), read with --spans.
      (1) NOISE FLOOR: every repeat of a row is the same forward pass, so GATE3's last-token layer_<N>.f32 rows of
      a key must be byte-identical to each other and to POOLED's row for that key (all layers and norm).
      (2) SPANS: GATE3's one-token spans of a key must be exactly the positions of POOLED's span for that key.
      (3) MEAN: for each key and each pooled layer, the float64 mean of GATE3's one-token pool rows against
      POOLED's pool row: max absolute difference divided by the row's RMS must be <= TOL_B2 = 1e-5 (float32 rows
      against a double sum; set on 12-09 BEFORE the run, with Pharos). All three must pass.
Each gate prints PASS or FAIL lines with numbers and exits 0 only if every check of that gate passed.
Prints counts, keys and hashes only (no token ids, no text).
"""
import hashlib, json, sys
from pathlib import Path

import numpy as np

ZONE = Path(__file__).parent.parent.parent
ROOT = Path(r"E:\llama-build\tm-layer-readings-out")
N_EMBD = 3840
ROW_BYTES = N_EMBD * 4
TOL = 1e-3
TOL_B2 = 1e-5
N_GATE_KEYS = 5


def sha(b):
    return hashlib.sha256(b).hexdigest()


def open_folder(name):
    assert name and name not in (".", "..") and not any(c in name for c in "/\\:"), \
        f"REFUSED: {name!r}: give a folder NAME under ROOT, not a path"
    path = ROOT / name
    assert path.is_dir(), f"REFUSED: {name}: no such folder under ROOT"
    mpath = path / "manifest.json"
    assert mpath.is_file(), f"REFUSED: {name}: no manifest.json"
    man = json.loads(mpath.read_text(encoding="utf-8"))
    n = man.get("n_items")
    items = man.get("items")
    assert isinstance(n, int) and n > 0, f"REFUSED: {name}: manifest n_items is not a positive integer"
    assert isinstance(items, list) and len(items) == n, f"REFUSED: {name}: manifest items do not number n_items"
    keys = [it.get("k") if isinstance(it, dict) else None for it in items]
    assert all(isinstance(k, str) and k for k in keys), f"REFUSED: {name}: an item has no key"
    return path, man, keys


def pool_layers(name, man):
    layers = man.get("pool_layers")
    assert isinstance(layers, list) and all(isinstance(x, int) for x in layers), \
        f"REFUSED: {name}: manifest has no pool_layers list (was the reader run with --spans?)"
    assert len(set(layers)) == len(layers), f"REFUSED: {name}: pool_layers has duplicates"
    return layers


def read_raw(path, rows):
    assert path.is_file(), f"REFUSED: {path.parent.name}/{path.name}: missing"
    size = path.stat().st_size
    assert size == rows * ROW_BYTES, \
        f"REFUSED: {path.parent.name}/{path.name}: size {size} is not {rows} x {N_EMBD} x 4 = {rows * ROW_BYTES}"
    return path.read_bytes()


def as_rows(raw, rows):
    return np.frombuffer(raw, dtype="<f4").reshape(rows, N_EMBD)


def gate_a(pool_name, stored_name):
    pool, pman, pkeys = open_folder(pool_name)
    stored, sman, skeys = open_folder(stored_name)
    layers = pool_layers(pool_name, pman)
    skipped = pman.get("pool_layers_skipped", [])
    ok = True
    print(f"gate-a | POOL {pool_name}: items {len(pkeys)} | STORED {stored_name}: items {len(skeys)}")
    print(f"  pool_layers {len(layers)}: {layers}")
    print(f"  skipped as not poolable {len(skipped)}: {skipped}")
    if len(pkeys) != N_GATE_KEYS:
        print(f"FAIL items: POOL has {len(pkeys)} items, not {N_GATE_KEYS}")
        return 1
    if len(skeys) < N_GATE_KEYS:
        print(f"FAIL items: STORED has {len(skeys)} items, fewer than {N_GATE_KEYS}")
        return 1
    keys_ok = pkeys == skeys[:N_GATE_KEYS]
    ok &= keys_ok
    print(f"{'PASS' if keys_ok else 'FAIL'} keys: POOL's {N_GATE_KEYS} keys equal STORED's first {N_GATE_KEYS}: "
          f"{keys_ok} | keys {pkeys}")
    if not layers:
        print("FAIL layers: pool_layers is empty")
        return 1
    n_bytes = N_GATE_KEYS * ROW_BYTES
    for n in layers:
        p_raw = read_raw(pool / f"pool_layer_{n}.f32", len(pkeys))
        s_path = stored / f"layer_{n}.f32"
        if not s_path.is_file():
            print(f"FAIL layer {n}: STORED has no layer_{n}.f32")
            ok = False
            continue
        s_raw = read_raw(s_path, len(skeys))[:n_bytes]
        same = p_raw == s_raw
        p = as_rows(p_raw, N_GATE_KEYS)
        s = as_rows(s_raw, N_GATE_KEYS)
        n_diff = int(np.count_nonzero(p.view("<u4") != s.view("<u4")))
        maxabs = float(np.max(np.abs(p.astype(np.float64) - s.astype(np.float64))))
        ok &= same
        print(f"{'PASS' if same else 'FAIL'} layer {n}: bit-identical {same} | differing floats {n_diff} of "
              f"{p.size} | max abs diff {maxabs:.3e} | pool sha256 {sha(p_raw)[:16]} stored sha256 {sha(s_raw)[:16]}")
    print(f"gate-a: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def group_single_reads(name, keys):
    groups, order, prev = {}, [], None
    for i, k in enumerate(keys):
        base, sep, t = k.rpartition("|")
        assert sep and base and t[:1] == "t" and t[1:].isdigit(), f"REFUSED: {name}: {k}: not a '<key>|t<t>' key"
        t = int(t[1:])
        if base != prev:
            assert base not in groups, f"REFUSED: {name}: {base}: its rows are not contiguous"
            groups[base] = [(t, i)]
            order.append(base)
        else:
            assert t == groups[base][-1][0] + 1, f"REFUSED: {name}: {k}: t is not consecutive"
            groups[base].append((t, i))
        prev = base
    assert len(order) == N_GATE_KEYS, f"REFUSED: {name}: {len(order)} keys, not {N_GATE_KEYS}"
    return order, groups


def gate_b(pooled_name, gate2_name):
    pooled, pman, pkeys = open_folder(pooled_name)
    gate2, gman, gkeys = open_folder(gate2_name)
    layers = pool_layers(pooled_name, pman)
    order, groups = group_single_reads(gate2_name, gkeys)
    where = {}
    for i, k in enumerate(pkeys):
        assert k not in where, f"REFUSED: {pooled_name}: key {k} appears twice"
        where[k] = i
    for k in order:
        assert k in where, f"REFUSED: {pooled_name}: no item with key {k}"
    print(f"gate-b | POOLED {pooled_name}: items {len(pkeys)} | GATE2 {gate2_name}: rows {len(gkeys)} | TOL {TOL:g}")
    print(f"  pool_layers {len(layers)}: {layers} | skipped {pman.get('pool_layers_skipped', [])}")
    for k in order:
        ts = [t for t, _ in groups[k]]
        print(f"  span {k}: rows {len(ts)} | t {ts[0]}..{ts[-1]} | POOLED row {where[k]}")
    if not layers:
        print("FAIL layers: pool_layers is empty")
        return 1
    ok = True
    for n in layers:
        g_path = gate2 / f"layer_{n}.f32"
        if not g_path.is_file():
            print(f"FAIL layer {n}: GATE2 has no layer_{n}.f32")
            ok = False
            continue
        g = as_rows(read_raw(g_path, len(gkeys)), len(gkeys))
        p = as_rows(read_raw(pooled / f"pool_layer_{n}.f32", len(pkeys)), len(pkeys))
        worst_abs, worst_rel, worst_key, layer_ok = 0.0, 0.0, None, True
        for k in order:
            idx = [i for _, i in groups[k]]
            mean = g[idx].astype(np.float64).mean(axis=0)
            row = p[where[k]].astype(np.float64)
            if not (np.all(np.isfinite(mean)) and np.all(np.isfinite(row))):
                print(f"FAIL layer {n} key {k}: non-finite values")
                layer_ok = False
                continue
            d = float(np.max(np.abs(mean - row)))
            rms = float(np.sqrt(np.mean(row * row)))
            rel = d / rms if rms > 0 else float("inf")
            if rel > TOL:
                layer_ok = False
            if rel >= worst_rel:
                worst_rel, worst_key = rel, k
            worst_abs = max(worst_abs, d)
        ok &= layer_ok
        print(f"{'PASS' if layer_ok else 'FAIL'} layer {n}: max abs diff {worst_abs:.3e} | max abs diff / row RMS "
              f"{worst_rel:.3e} (worst key {worst_key}) | TOL {TOL:g}")
    print(f"gate-b: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def gate_b2(pooled_name, gate3_name):
    pooled, pman, pkeys = open_folder(pooled_name)
    gate3, gman, gkeys = open_folder(gate3_name)
    layers = pool_layers(pooled_name, pman)
    glayers = pool_layers(gate3_name, gman)
    order, groups = group_single_reads(gate3_name, gkeys)
    where = {k: i for i, k in enumerate(pkeys)}
    assert len(where) == len(pkeys), f"REFUSED: {pooled_name}: a key appears twice"
    for k in order:
        assert k in where, f"REFUSED: {pooled_name}: no item with key {k}"
    print(f"gate-b2 | POOLED {pooled_name}: items {len(pkeys)} | GATE3 {gate3_name}: rows {len(gkeys)} | TOL_B2 {TOL_B2:g}")
    ok = True
    same_layers = layers == glayers and bool(layers)
    ok &= same_layers
    print(f"{'PASS' if same_layers else 'FAIL'} pool_layers equal and not empty: POOLED {layers} | GATE3 {glayers}")
    if not same_layers:
        print("gate-b2: FAIL")
        return 1
    # (2) spans
    spans_ok = True
    for k in order:
        ps = pman["items"][where[k]].get("span")
        ts = [t for t, _ in groups[k]]
        gs = [gman["items"][i].get("span") for _, i in groups[k]]
        good = (isinstance(ps, list) and len(ps) == 2 and ts == list(range(ps[0], ps[1]))
                and gs == [[t, t + 1] for t in ts])
        spans_ok &= good
        print(f"  span {k}: POOLED {ps} | GATE3 one-token spans {len(ts)}, t {ts[0]}..{ts[-1]} | exact cover {good}")
    ok &= spans_ok
    print(f"{'PASS' if spans_ok else 'FAIL'} spans: GATE3's one-token spans cover POOLED's span exactly, every key: {spans_ok}")
    # (1) noise floor on the ordinary last-token files
    both, only_p, only_g = common_files(pooled, gate3)
    floor_ok = bool(both)
    n_diff = 0
    for fname in both:
        praw = read_raw(pooled / fname, len(pkeys))
        graw = read_raw(gate3 / fname, len(gkeys))
        for k in order:
            ref = praw[where[k] * ROW_BYTES:(where[k] + 1) * ROW_BYTES]
            for _, i in groups[k]:
                if graw[i * ROW_BYTES:(i + 1) * ROW_BYTES] != ref:
                    n_diff += 1
    floor_ok &= n_diff == 0
    ok &= floor_ok
    print(f"{'PASS' if floor_ok else 'FAIL'} noise floor: last-token files compared {len(both)} | repeated rows not "
          f"byte-identical to POOLED's row {n_diff} of {len(both) * len(gkeys)}")
    # (3) mean of the one-token pool rows against the pooled row
    for n in layers:
        g = as_rows(read_raw(gate3 / f"pool_layer_{n}.f32", len(gkeys)), len(gkeys))
        p = as_rows(read_raw(pooled / f"pool_layer_{n}.f32", len(pkeys)), len(pkeys))
        worst_abs, worst_rel, worst_key, layer_ok = 0.0, 0.0, None, True
        for k in order:
            mean = g[[i for _, i in groups[k]]].astype(np.float64).mean(axis=0)
            row = p[where[k]].astype(np.float64)
            if not (np.all(np.isfinite(mean)) and np.all(np.isfinite(row))):
                print(f"FAIL layer {n} key {k}: non-finite values")
                layer_ok = False
                continue
            d = float(np.max(np.abs(mean - row)))
            rms = float(np.sqrt(np.mean(row * row)))
            rel = d / rms if rms > 0 else float("inf")
            if rel > TOL_B2:
                layer_ok = False
            if rel >= worst_rel:
                worst_rel, worst_key = rel, k
            worst_abs = max(worst_abs, d)
        ok &= layer_ok
        print(f"{'PASS' if layer_ok else 'FAIL'} layer {n}: max abs diff {worst_abs:.3e} | max abs diff / row RMS "
              f"{worst_rel:.3e} (worst key {worst_key}) | TOL_B2 {TOL_B2:g}")
    print(f"gate-b2: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def common_files(a, b):
    def names(p):
        out = {q.name for q in p.glob("layer_*.f32") if q.name[6:-4].isdigit()}
        if (p / "norm.f32").is_file():
            out.add("norm.f32")
        return out
    na, nb = names(a), names(b)

    def order(x):
        return (1, 0) if x == "norm.f32" else (0, int(x[6:-4]))
    return sorted(na & nb, key=order), sorted(na - nb, key=order), sorted(nb - na, key=order)


def gate_c(build_name, stored_name):
    build, bman, bkeys = open_folder(build_name)
    stored, sman, skeys = open_folder(stored_name)
    rows = min(len(bkeys), len(skeys))
    both, only_b, only_s = common_files(build, stored)
    print(f"gate-c | BUILD {build_name}: items {len(bkeys)} | STORED {stored_name}: items {len(skeys)} | "
          f"compared rows {rows}")
    print(f"  files in both {len(both)} | only in BUILD {len(only_b)}: {only_b} | only in STORED {len(only_s)}: {only_s}")
    ok = True
    keys_ok = bkeys[:rows] == skeys[:rows]
    n_key_diff = sum(1 for x, y in zip(bkeys[:rows], skeys[:rows]) if x != y)
    ok &= keys_ok
    print(f"{'PASS' if keys_ok else 'FAIL'} keys: first {rows} keys equal: {keys_ok} | differing {n_key_diff}")
    if not both:
        print("FAIL files: no layer_<N>.f32 or norm.f32 present in both folders")
        return 1
    n_bytes = rows * ROW_BYTES
    for fname in both:
        b_raw = read_raw(build / fname, len(bkeys))[:n_bytes]
        s_raw = read_raw(stored / fname, len(skeys))[:n_bytes]
        same = b_raw == s_raw
        b = as_rows(b_raw, rows)
        s = as_rows(s_raw, rows)
        diff_rows = int(np.count_nonzero(np.any(b.view("<u4") != s.view("<u4"), axis=1)))
        ok &= same
        print(f"{'PASS' if same else 'FAIL'} {fname}: byte-identical over {rows} rows {same} | differing rows "
              f"{diff_rows} | build sha256 {sha(b_raw)[:16]} stored sha256 {sha(s_raw)[:16]}")
    print(f"gate-c: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def main():
    a = sys.argv[1:]
    gates = {"gate-a": gate_a, "gate-b": gate_b, "gate-c": gate_c, "gate-b2": gate_b2}
    assert len(a) == 3 and a[0] in gates, __doc__
    assert ROOT.is_dir(), "REFUSED: ROOT does not exist"
    return gates[a[0]](a[1], a[2])


if __name__ == "__main__":
    sys.exit(main())