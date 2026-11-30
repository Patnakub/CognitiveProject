from __future__ import annotations

import argparse
import copy
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run import CONDITIONS, K_QA
from src.replay import load_conversations, load_questions, replay_conversation

N_INSERT = 12
SEEDS = (1, 2, 3)


def build(conv: dict, pool: list[tuple[str, dict]], n: int, seed: int) -> dict:
    rng = random.Random(f"{conv['conv_id']}-{seed}")
    picks = rng.sample(pool, n)
    own = conv["sessions"]
    gaps = [rng.randint(0, len(own)) for _ in picks]
    stream = []
    for g in range(len(own) + 1):
        for (src, s), gap in zip(picks, gaps):
            if gap == g:
                stream.append(("hay", src, s))
        if g < len(own):
            stream.append(("own", conv["conv_id"], own[g]))
    out = {k: v for k, v in conv.items() if k != "sessions"}
    out["sessions"] = []
    idx, last_date = 0, own[0]["date"]
    for kind, src, s in stream:
        s2 = copy.deepcopy(s)
        if kind == "own":
            last_date = s["date"]
        else:
            s2["date"] = last_date
        for t in s2["turns"]:
            if kind == "hay":
                t["turn_id"] = f"hay_{seed}_{t['turn_id']}"
                t["facts"] = []
            t["idx"] = idx
            idx += 1
        out["sessions"].append(s2)
    return out


def summarize(rows):
    by = defaultdict(list)
    for r in rows:
        if r["recall@5"] is not None:
            by[r["category"]].append(r)
            by["ALL"].append(r)
    return {c: {f"R@{k}": sum(r[f"recall@{k}"] for r in v) / len(v) for k in (3, 5, 10)} | {"n": len(v)}
            for c, v in by.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--qa", action="store_true")
    ap.add_argument("--conds", default="sim_only,actr")
    args = ap.parse_args()

    allc = load_conversations()
    targets = {k: v for k, v in allc.items() if v["split"] == args.split}
    qs_all = load_questions()
    names = args.conds.split(",")
    results = {c: [] for c in names}

    for seed in SEEDS:
        for cid, conv in targets.items():
            pool = [(o, s) for o, oc in allc.items() if o != cid for s in oc["sessions"]]
            hconv = build(conv, pool, N_INSERT, seed)
            last = hconv["sessions"][-1]["turns"][-1]["idx"]
            qs = [dict(q, ask_after_idx=last) for q in qs_all if q["conv_id"] == cid]
            for c in names:
                recs = replay_conversation(hconv, qs, CONDITIONS[c])
                for r in recs:
                    r["seed"] = seed
                    r["n_turns"] = last + 1
                results[c] += recs

    if args.qa:
        from src.grade import grade
        from src.llm import LLM
        from src.qa import build_messages
        llm = LLM()
        qmap = {q["qid"]: q for q in qs_all}
        for c in names:
            for r in results[c]:
                resp = llm.chat(build_messages(qmap[r["qid"]]["question"], r["ranked"][:K_QA], r["today"]),
                                tag=f"{r['qid']}|{c}|hay{r['seed']}")
                r["response"], r["grade"] = resp, grade(qmap[r["qid"]], resp)

    out = ROOT / "results"
    for c in names:
        with open(out / f"haystack_{c}_{args.split}.jsonl", "w", encoding="utf-8") as f:
            for r in results[c]:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    lens = sorted({r["n_turns"] for r in results["sim_only"]})
    print(f"haystack {args.split}: N_INSERT={N_INSERT} seeds={SEEDS} stream length {lens[0]}-{lens[-1]} turns")
    s = {c: summarize(results[c]) for c in names}
    print(f"{'category':18s} {'n':>3s}  " + "  ".join(f"{c+' R@'+str(k):>14s}" for c in names for k in (3, 5, 10)))
    for cat in ["extraction", "multi_session", "temporal", "knowledge_update", "ALL"]:
        if cat in s["sim_only"]:
            row = f"{cat:18s} {s['sim_only'][cat]['n']:3d}  "
            row += "  ".join(f"{s[c][cat][f'R@{k}']:14.3f}" for c in names for k in (3, 5, 10))
            print(row)
    dirn = {k: v["ku_direction"] for k, v in allc.items()}
    for d in ("new_more", "old_more"):
        line = f"KU {d:9s}"
        for c in names:
            ku = [r for r in results[c] if r["category"] == "knowledge_update" and dirn[r["conv_id"]] == d]
            if ku:
                line += f"  {c} R@5={sum(r['recall@5'] for r in ku)/len(ku):.2f} (n={len(ku)})"
        print(line)
    if args.qa:
        for c in names:
            g = [r["grade"]["correct"] for r in results[c] if r["grade"]["correct"] is not None]
            print(f"{c} accuracy (auto-graded) = {sum(g)/len(g):.3f} (n={len(g)})")


if __name__ == "__main__":
    main()
