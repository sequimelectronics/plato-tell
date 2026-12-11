"""Split a blind sheet into parts at its '## Rnn' headings, keeping the original R numbers and the top instruction
(Lantern, 2026-12-10). Usage: python -I split_sheet.py <sheet.md> <out dir> <prefix> <parts>"""
import re
import sys
from pathlib import Path

text = Path(sys.argv[1]).read_text(encoding="utf-8")
out, prefix, n = Path(sys.argv[2]), sys.argv[3], int(sys.argv[4])
head, *blocks = re.split(r"(?m)^(?=## R\d\d\s*$)", text)
size = -(-len(blocks) // n)
FORMAT = ("\n\nAnswer format, exactly: one line per conversation, using the R number shown above it, and nothing else:\n"
          "R01 | RESOLVED or OPEN | sure or unsure | a few words why\n")
for i in range(n):
    part = blocks[i * size:(i + 1) * size]
    (out / f"REQ_{prefix}_P{i + 1}.md").write_bytes((head.rstrip() + "\n\n" + "".join(part).rstrip() + FORMAT).encode("utf-8"))
    print(f"part {i + 1}: {len(part)} rows, {re.findall(r'## (R\d\d)', part[0])[0]}..{re.findall(r'## (R\d\d)', part[-1])[0]}")
