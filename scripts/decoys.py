from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path

from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / os.getenv("CPE_DATA", "data_v2")
RES = ROOT / os.getenv("CPE_RESULTS", "results_v2")
CONDS = ["sim_only", "actr"]


def main():
    decoy_turns = set()
    for p in (DATA / "conversations").glob("*.json"):
        c = json.loads(p.read_text(encoding="utf-8"))
        for s in c["sessions"]:
            for t in s["turns"]:
                if any(f.startswith("d_") for f in t["facts"]):
                    decoy_turns.add(t["turn_id"])
    res = {}
    for c in CONDS:
        p = RES / f"{c}_test.jsonl"
        if p.exists():
            res[c] = {json.loads(l)["qid"]: json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()}
    print(f"decoy turns in data: {len(decoy_turns)}")
    print(f"{'category':18s} " + "  ".join(f"{c:>22s}" for c in res))
    by = defaultdict(lambda: defaultdict(list))
    for c, rs in res.items():
        for r in rs.values():
            n = sum(x["turn_id"] in decoy_turns for x in r["ranked"][:5])
            by[r["category"]][c].append(n)
            by["ALL"][c].append(n)
    for cat in ["extraction", "multi_session", "knowledge_update", "temporal", "abstention", "ALL"]:
        if cat in by:
            print(f"{cat:18s} " + "  ".join(f"{sum(v)/len(v):>12.2f} decoys/q" for v in (by[cat][c] for c in res)))
    for c in [x for x in res if x != "sim_only"]:
        a, b = by["ALL"]["sim_only"], by["ALL"][c]
        fewer = sum(y < x for x, y in zip(a, b))
        more = sum(y > x for x, y in zip(a, b))
        p = binomtest(fewer, fewer + more, 0.5).pvalue if fewer + more else 1.0
        print(f"{c}: fewer decoys than sim_only on {fewer} questions, more on {more} (sign test p = {p:.4f})")


if __name__ == "__main__":
    main()
