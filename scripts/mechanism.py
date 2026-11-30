from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]

TRAPS = {
    "c04_q05": "ซูชิ", "c05_q05": "ราชมังคลา", "c05_q07": "เจ้าขนุน", "c06_q05": "บัตเตอร์ฮัก",
    "c07_q05": "มหิดล", "c08_q05": "ฟุตบอล", "c09_q05": "น้ำดอกไม้", "c10_q05": "รัชชประภา",
    "c11_q05": "ปารีส", "c12_q05": "มะม่วง", "c13_q05": "โยคะร้อน", "c13_q07": "เชียงใหม่",
    "c14_q05": "ภูเก็ต", "c15_q05": "หน้าร้าน", "c15_q07": "เหรียญเงิน",
    "c01_q06": "โยคะ", "c01_q07": "โบ้", "c02_q06": "ภูมิ", "c02_q07": "ฟูลมาราธอน", "c03_q05": "ภูเก็ต",
}


def load(cond, split):
    p = ROOT / "results" / f"{cond}_{split}.jsonl"
    return {json.loads(l)["qid"]: json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()}


def first_rank(ranked, pred):
    return next((i + 1 for i, x in enumerate(ranked) if pred(x)), 11)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    args = ap.parse_args()
    sim, act = load("sim_only", args.split), load("actr", args.split)

    print("1) Abstention trap turns (rank 11 = not in top 10)")
    rows = []
    for qid, kw in TRAPS.items():
        if qid not in sim:
            continue
        rs = first_rank(sim[qid]["ranked"], lambda x: kw in x["text"])
        ra = first_rank(act[qid]["ranked"], lambda x: kw in x["text"])
        rows.append((qid, rs, ra))
        print(f"  {qid}: sim_only {rs:2d}  actr {ra:2d}")
    down = sum(ra > rs for _, rs, ra in rows)
    up = sum(ra < rs for _, rs, ra in rows)
    n = len(rows)
    print(f"  pushed down {down}/{n}, pushed up {up}/{n}, sign test p = {binomtest(down, down + up, 0.5).pvalue:.4f}")
    print(f"  mean rank sim_only {sum(r[1] for r in rows)/n:.2f} -> actr {sum(r[2] for r in rows)/n:.2f}")
    print(f"  trap inside top-5 context: sim_only {sum(r[1] <= 5 for r in rows)}/{n}, actr {sum(r[2] <= 5 for r in rows)}/{n}")

    print("\n2) Knowledge update: new-fact turn ranked above old-fact turn")
    convs = {json.load(open(p, encoding="utf-8"))["conv_id"]: json.load(open(p, encoding="utf-8"))
             for p in glob.glob(str(ROOT / "data/conversations/c*.json"))}
    def ids(c, suf):
        return {t["turn_id"] for s in c["sessions"] for t in s["turns"] if any(f.endswith(suf) for f in t["facts"])}
    for name, res in (("sim_only", sim), ("actr", act)):
        out = {}
        for r in res.values():
            if r["category"] != "knowledge_update":
                continue
            c = convs[r["conv_id"]]
            rn = first_rank(r["ranked"], lambda x: x["turn_id"] in ids(c, "_new"))
            ro = first_rank(r["ranked"], lambda x: x["turn_id"] in ids(c, "_old"))
            w, t = out.get(c["ku_direction"], (0, 0))
            out[c["ku_direction"]] = (w + (rn < ro), t + 1)
        print(f"  {name:8s} " + "  ".join(f"{d}: {w}/{t}" for d, (w, t) in sorted(out.items())))


if __name__ == "__main__":
    main()
