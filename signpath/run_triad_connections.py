#!/usr/bin/env python3
"""Check pairwise connections among ULK1, MTOR, and PRKA (excluding the 3rd node)."""

import csv
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from signpath import run_signpath

MODEL = REPO_ROOT / "model" / "autophagy_september26" / "Autophagy_and_apoptosis_Sept26.bnet"
OUT_CSV = REPO_ROOT / "results" / "signpath_sept26_ulk1_mtor_prka.csv"
NODES = ("ULK1", "MTOR", "PRKA")

pairs = [p for i, a in enumerate(NODES) for b in NODES[i + 1 :] for p in ((a, b), (b, a))]

rows = []
for src, tgt in pairs:
    excl = [n for n in NODES if n not in (src, tgt)]
    eff = run_signpath(MODEL, target=tgt, source=src, exclude=excl)[src]
    kind = "Unreachable" if eff.path_length is None else ("Direct" if eff.path_length == 1 else "Indirect")
    rows.append([
        src,
        tgt,
        ";".join(excl),
        kind,
        eff.classification,
        "" if eff.path_length is None else eff.path_length,
        ";".join(f"{s:+d}" for s in eff.net_signs),
        ";".join(eff.paths),
    ])

OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
with OUT_CSV.open("w", encoding="utf-8", newline="") as f:
    w = csv.writer(f)
    w.writerow(["source_node", "target_node", "excluded_nodes", "connection_type", "classification", "path_length", "net_signs", "paths"])
    w.writerows(rows)

for r in rows:
    print(f"{r[0]} -> {r[1]} (excl. {r[2]}): {r[3]} | {r[4]} | len={r[5] or '-'} | {r[7] or '-'}")
