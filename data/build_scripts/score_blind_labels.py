"""Score a blind reader's NS labels against the key (Lantern, 2026-12-09). TEST-ONLY.
Usage: python -I score_blind_labels.py <labels.md> <blind_sheet_order.tsv> <KEY.tsv>"""
import csv
import re
import sys
from collections import Counter
from pathlib import Path

labels = {}
for ln in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines():
    m = re.match(r"^\|\s*(R\d\d)\s*\|\s*(RESOLVED|OPEN)\s*\|\s*(\w+)\s*\|\s*(.*?)\s*\|\s*$", ln)
    if m:
        labels[m.group(1)] = (m.group(2).lower(), m.group(3), m.group(4))
order = dict(r for r in csv.reader(open(sys.argv[2], encoding="utf-8"), delimiter="\t"))
key = {r["key"]: r for r in csv.DictReader(open(sys.argv[3], encoding="utf-8"), delimiter="\t")}
print("labels parsed:", len(labels))
by = Counter()
miss = []
for rn, k in order.items():
    if rn == "r_number":
        continue
    got = labels[rn][0]
    row = key[k]
    ok = got == row["status"]
    by[(row["design"], ok)] += 1
    by[(f"k{row['k']}", ok)] += 1
    if not ok:
        miss.append((rn, k, got, labels[rn][1], labels[rn][2]))
for d in ("plain", "implied", "k1", "k3", "k6"):
    print(f"{d:8s} agree {by[(d, True)]:2d} / {by[(d, True)] + by[(d, False)]:2d}")
print("disagreements:", len(miss))
for m in miss:
    print("  ", m)
