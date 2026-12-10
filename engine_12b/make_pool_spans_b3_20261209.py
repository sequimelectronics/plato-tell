"""Make the SPAN files for the pooled (mean-over-span) reads, and the two gate inputs that test the reader's new --spans
option (LlamaUpgrade, 2026-12-08). Files only: no model, no server, no network.

THE SPAN of a prompt row is the content of its FINAL user message, as 0-based token positions, end exclusive:
    start = (index of the LAST occurrence of HEAD = 105 2364 107 in the row) + 3     (<start_of_turn> user \n)
    end   = len(row) - 9, where the row must end with exactly
    TAIL  = 106 107 105 4368 107 100 45518 107 101
          = <end_of_turn> \n <start_of_turn> model \n <|channel> thought \n <channel|>
Required: start < end, and no token in [start, end) is a turn control token (105, 106).
Every input items file is checked against its own pin first.

NAMES and what each writes (each output gets a pin "<output name minus .txt>.sha256" = "<sha256>  <file name>\n"):
  plato_forks plato_anchors plato_26b plato_scenarios2 plato_anchors_na plato_paraphrases review_refusal
      ZONE/<NAME>_items_ids.txt  ->  ZONE/<NAME>_spans.txt, one "<key> <start> <end>" per row, same order.
  pool_main
      ZONE/leak_main_items_ids.txt (keys "<conversation>|<turn>", turns in order): the LAST row of each conversation,
      conversations in order of first appearance, exactly 236  ->  ZONE/pool_main_items_ids.txt (those rows unchanged)
      and ZONE/pool_main_spans.txt (their spans).
  pool_gate1
      ZONE/plato_forks_items_ids.txt, FIRST 5 rows  ->  ZONE/pool_gate1_spans.txt, "<key> <n-1> <n>" (n = the row's
      token count): a one-token span on the last token. Read with --limit 5, the pooled read must reproduce the stored
      last-token reading.
  pool_gate2
      ZONE/plato_anchors_items_ids.txt, FIRST 5 rows, [start, end) the row's span  ->  ZONE/pool_gate2_items_ids.txt,
      for each t in range(start, end) one row "<key>|t<t> <ids[0..t]>" (truncated after token t, t inclusive), in row
      order then t order. The last-token read of each truncated row is the state at t; their mean must equal the
      pooled read.

  pool_gate3   (12-09, gate B2, ONE route)
      ZONE/plato_anchors_items_ids.txt, FIRST 5 rows, [start, end) the row's span  ->  ZONE/pool_gate3_items_ids.txt,
      for each t in range(start, end) one row "<key>|t<t> <the FULL row's ids>" (the row repeated, NOT truncated),
      and ZONE/pool_gate3_spans.txt with "<key>|t<t> <t> <t+1>": a one-token span at each position of the full row.
      Each is the same forward pass as the pooled read of that row, so the mean of these one-token reads must equal
      the pooled row to rounding.

Never overwrites: a NAME whose outputs (or pins) already exist is REFUSED as a whole; other NAMEs still run.
Prints counts and hashes only (token ids are not printed).
  python -I make_pool_spans_20261208.py NAME [NAME ...]          writes what each NAME needs
  python -I make_pool_spans_20261208.py check NAME [NAME ...]    re-derives and compares with the disk; writes nothing
"""
import hashlib, statistics, sys
from pathlib import Path

ZONE = Path(__file__).parent.parent.parent
TAIL = ["106", "107", "105", "4368", "107", "100", "45518", "107", "101"]
HEAD = ["105", "2364", "107"]
CONTROL = ("105", "106")
N_CONV = 236
N_GATE = 5
PLAIN = ("plato_forks", "plato_anchors", "plato_26b", "plato_scenarios2", "plato_anchors_na", "plato_paraphrases",
         "review_refusal", "plato_barswap")   # plato_barswap: 12-09, Lantern's bar-swap control
NAMES = PLAIN + ("pool_main", "pool_gate1", "pool_gate2", "pool_gate3")


def read_items(stem):
    src = ZONE / f"{stem}_items_ids.txt"
    pin = ZONE / f"{stem}_items_ids.sha256"
    assert src.is_file(), f"REFUSED: {src.name} is missing"
    assert pin.is_file(), f"REFUSED: {pin.name} (the pin of {src.name}) is missing"
    raw = src.read_bytes()
    p = pin.read_text(encoding="utf-8").split()
    assert p and len(p[0]) == 64 and hashlib.sha256(raw).hexdigest() == p[0], f"REFUSED: {src.name} does not match its pin"
    try:
        text = raw.decode("ascii")
    except UnicodeDecodeError:
        raise AssertionError(f"REFUSED: {src.name} is not ASCII")
    rows, seen = [], set()
    for line in text.splitlines():
        if not line.strip():
            continue
        key, *ids = line.split(" ")
        assert key and ids and all(t.isdigit() for t in ids), f"REFUSED: {src.name}: row {len(rows) + 1}: not a key and token ids"
        assert key not in seen, f"REFUSED: {src.name}: {key}: the key is repeated"
        seen.add(key)
        rows.append((key, ids))
    assert rows, f"REFUSED: {src.name} has no rows"
    return src.name, rows


def span(key, ids):
    assert len(ids) > len(TAIL) and ids[-len(TAIL):] == TAIL, f"REFUSED: {key}: the row does not end with the expected closing tokens"
    h = next((i for i in range(len(ids) - len(HEAD), -1, -1) if ids[i:i + len(HEAD)] == HEAD), None)
    assert h is not None, f"REFUSED: {key}: the row has no user-turn header"
    start, end = h + len(HEAD), len(ids) - len(TAIL)
    assert start < end, f"REFUSED: {key}: the final user message is empty"
    assert not any(t in CONTROL for t in ids[start:end]), f"REFUSED: {key}: the span holds a turn control token"
    return start, end


def as_bytes(lines):
    return ("\n".join(lines) + "\n").encode("ascii")


def pin_bytes(path, data):
    return (hashlib.sha256(data).hexdigest() + "  " + path.name + "\n").encode("utf-8")


def spans_of(rows):
    lines, lens = [], []
    for key, ids in rows:
        start, end = span(key, ids)
        lines.append(f"{key} {start} {end}")
        lens.append(end - start)
    return lines, lens


def derive(name):
    """Returns (source file name, rows text, span lengths, [(output path, output bytes), ...])."""
    if name in PLAIN:
        src, rows = read_items(name)
        lines, lens = spans_of(rows)
        return src, f"rows {len(rows)}", lens, [(ZONE / f"{name}_spans.txt", as_bytes(lines))]
    if name == "pool_main":
        src, rows = read_items("leak_main")
        last, order = {}, []
        for key, ids in rows:
            assert "|" in key, f"REFUSED: {key}: not a <conversation>|<turn> key"
            conv, turn = key.rsplit("|", 1)
            assert conv and turn.isdigit(), f"REFUSED: {key}: not a <conversation>|<turn> key"
            if conv not in last:
                order.append(conv)
            assert conv not in last or int(turn) == last[conv][0] + 1, f"REFUSED: {key}: turns are not in order"
            last[conv] = (int(turn), key, ids)
        assert len(order) == N_CONV, f"REFUSED: {len(order)} conversations, not {N_CONV}"
        picked = [(last[c][1], last[c][2]) for c in order]
        items = [key + " " + " ".join(ids) for key, ids in picked]
        lines, lens = spans_of(picked)
        return src, f"rows {len(picked)}", lens, [(ZONE / "pool_main_items_ids.txt", as_bytes(items)),
                                                   (ZONE / "pool_main_spans.txt", as_bytes(lines))]
    if name == "pool_gate1":
        src, rows = read_items("plato_forks")
        assert len(rows) >= N_GATE, f"REFUSED: {src} has {len(rows)} rows, fewer than {N_GATE}"
        lines = [f"{key} {len(ids) - 1} {len(ids)}" for key, ids in rows[:N_GATE]]
        return src, f"rows {N_GATE}", [1] * N_GATE, [(ZONE / "pool_gate1_spans.txt", as_bytes(lines))]
    if name == "pool_gate2":
        src, rows = read_items("plato_anchors")
        assert len(rows) >= N_GATE, f"REFUSED: {src} has {len(rows)} rows, fewer than {N_GATE}"
        out, lens = [], []
        for key, ids in rows[:N_GATE]:
            start, end = span(key, ids)
            lens.append(end - start)
            for t in range(start, end):
                out.append(f"{key}|t{t} " + " ".join(ids[:t + 1]))
        assert len(out) == sum(lens), "REFUSED: truncated row count does not equal the summed span lengths"
        return src, f"source rows {N_GATE} | truncated rows {len(out)}", lens, \
            [(ZONE / "pool_gate2_items_ids.txt", as_bytes(out))]
    if name == "pool_gate3":
        src, rows = read_items("plato_anchors")
        assert len(rows) >= N_GATE, f"REFUSED: {src} has {len(rows)} rows, fewer than {N_GATE}"
        items, spans, lens = [], [], []
        for key, ids in rows[:N_GATE]:
            start, end = span(key, ids)
            lens.append(end - start)
            for t in range(start, end):
                items.append(f"{key}|t{t} " + " ".join(ids))
                spans.append(f"{key}|t{t} {t} {t + 1}")
        assert len(items) == len(spans) == sum(lens), "REFUSED: row count does not equal the summed span lengths"
        return src, f"source rows {N_GATE} | repeated full rows {len(items)}", lens, \
            [(ZONE / "pool_gate3_items_ids.txt", as_bytes(items)), (ZONE / "pool_gate3_spans.txt", as_bytes(spans))]
    raise AssertionError(f"REFUSED: unknown NAME {name}")


def main():
    a = sys.argv[1:]
    check = a[:1] == ["check"]
    names = a[1:] if check else a
    assert names and all(n in NAMES for n in names) and len(set(names)) == len(names), \
        "REFUSED: give one or more known NAMEs, each once\n" + __doc__
    bad = 0
    for name in names:
        try:
            src, rows_text, lens, outs = derive(name)
        except AssertionError as e:
            print(f"{name}: {e}")
            bad += 1
            continue
        print(f"{name}: from {src} | {rows_text} | span length min {min(lens)} median {statistics.median(lens)} max {max(lens)}")
        if check:
            for path, data in outs:
                pin = path.with_suffix(".sha256")
                ok = path.is_file() and pin.is_file() and path.read_bytes() == data and pin.read_bytes() == pin_bytes(path, data)
                print(f"  check {path.name}: equals a fresh derivation and its pin: {ok} | sha256 {hashlib.sha256(data).hexdigest()}")
                bad += 0 if ok else 1
            continue
        clash = [p.name for path, _ in outs for p in (path, path.with_suffix(".sha256")) if p.exists()]
        if clash:
            print(f"{name}: REFUSED: exists, never overwritten: {' '.join(clash)}")
            bad += 1
            continue
        for path, data in outs:
            path.write_bytes(data)
            path.with_suffix(".sha256").write_bytes(pin_bytes(path, data))
            print(f"  wrote {path.name} (+ {path.with_suffix('.sha256').name}) | sha256 {hashlib.sha256(data).hexdigest()}")
    return 0 if bad == 0 else 2


if __name__ == "__main__":
    sys.exit(main())