from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.grade import grade
from src.qa import build_messages
from src.replay import K_LIST, Condition, load_conversations, load_questions, replay_conversation

def _conditions() -> dict[str, Condition]:
    conds = {"sim_only": Condition("sim_only", w=1.0)}
    tuned_path = ROOT / "results" / "tuned.json"
    if tuned_path.exists():
        t = json.loads(tuned_path.read_text(encoding="utf-8"))
        a, o = t["actr"], t["act_only"]
        conds["actr"] = Condition("actr", w=a["w"], d=a["d"], tau=a["tau"])
        conds["act_only"] = Condition("act_only", w=0.0, d=o["d"], tau=o["tau"])
    return conds


CONDITIONS = _conditions()
K_QA = 5
CATS = ["extraction", "multi_session", "temporal", "knowledge_update", "abstention"]


def summarize(records: list[dict]):
    by = defaultdict(list)
    for r in records:
        by[r["category"]].append(r)
    hdr = f"{'category':18s} {'n':>3s} " + " ".join(f"{'R@'+str(k):>6s}" for k in K_LIST) + f" {'acc':>6s}"
    print(hdr)
    for cat in CATS + ["ALL"]:
        rs = records if cat == "ALL" else by.get(cat, [])
        if not rs:
            continue
        row = f"{cat:18s} {len(rs):3d} "
        for k in K_LIST:
            v = [r[f"recall@{k}"] for r in rs if r[f"recall@{k}"] is not None]
            row += f" {sum(v) / len(v):6.2f}" if v else f" {'-':>6s}"
        g = [r["grade"]["correct"] for r in rs if r.get("grade") and r["grade"]["correct"] is not None]
        row += f" {sum(g) / len(g):6.2f}" if g else f" {'-':>6s}"
        print(row)
    man = sum(1 for r in records if r.get("grade") and r["grade"]["correct"] is None)
    fmt = sum(1 for r in records if r.get("grade") and not r["grade"]["format_ok"])
    if man or fmt:
        print(f"(manual-graded pending: {man}, answers without 'คำตอบ:' line: {fmt})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", default="sim_only", choices=list(CONDITIONS))
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--qa", action="store_true")
    ap.add_argument("--k", type=int, default=K_QA, help="number of turns given to the LLM")
    ap.add_argument("--show-activation", action="store_true",
                    help="activation-aware prompt: show how often each memory was recalled (ACT-R conditions only)")
    args = ap.parse_args()

    cond = CONDITIONS[args.condition]
    if args.show_activation and cond.w >= 1.0:
        raise SystemExit("--show-activation needs an ACT-R condition")
    tag = ("_ap" if args.show_activation else "") + (f"_k{args.k}" if args.k != K_QA else "")
    convs = load_conversations(args.split)
    qs = [q for q in load_questions() if q["conv_id"] in convs]
    qmap = {q["qid"]: q for q in qs}

    records = []
    for cid, conv in convs.items():
        records += replay_conversation(conv, [q for q in qs if q["conv_id"] == cid], cond)

    if args.qa:
        from src.llm import LLM
        llm = LLM()
        for r in records:
            q = qmap[r["qid"]]
            msgs = build_messages(q["question"], r["ranked"][:args.k], r["today"],
                                  show_activation=args.show_activation)
            resp = llm.chat(msgs, tag=f"{r['qid']}|{cond.name}{tag}")
            r["model"] = f"{llm.backend}:{llm.model}"
            r["response"] = resp
            r["grade"] = grade(q, resp)

    out = ROOT / os.getenv("CPE_RESULTS", "results") / f"{cond.name}{tag}_{args.split}.jsonl"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{cond.name}{tag} / {args.split}: {len(records)} questions -> {out.relative_to(ROOT)}")
    summarize(records)


if __name__ == "__main__":
    main()
