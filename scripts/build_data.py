from __future__ import annotations

import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / os.getenv("CPE_DATA", "data")

LINE_RE = re.compile(r"^(U|A)(\*)?\s*(?:\[([^\]]*)\])?\s*(.+)$")
THAI_NUM = {"หนึ่ง": "1", "สอง": "2", "สาม": "3", "สี่": "4", "ห้า": "5"}


def parse_draft(path: Path, conv_id: str):
    sessions, idx = [], 0
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("@session"):
            _, n, date = line.split()
            sessions.append({"session_id": int(n), "date": date, "turns": []})
            continue
        m = LINE_RE.match(line)
        if not m:
            raise ValueError(f"{path.name}: cannot parse line: {line}")
        who, star, facts, text = m.groups()
        s = sessions[-1]
        local = len(s["turns"])
        s["turns"].append({
            "turn_id": f"{conv_id}_s{s['session_id']}_t{local:02d}",
            "idx": idx,
            "speaker": "user" if who == "U" else "assistant",
            "text": text.strip(),
            "facts": [f.strip() for f in facts.split(",")] if facts else [],
            "filler": bool(star),
        })
        idx += 1
    return sessions


def auto_aliases(answer: str) -> list[str]:
    al = {answer}
    for th, dg in THAI_NUM.items():
        if answer.startswith(th):
            al.add(dg + answer[len(th):])
            al.add(dg + " " + answer[len(th):])
    return sorted(al)


def build_questions(p: dict, sessions: list) -> list[dict]:
    turns = [t for s in sessions for t in s["turns"]]
    last_idx = turns[-1]["idx"]
    out, per_cat = [], Counter()
    for i, q in enumerate(p["question_plan"], 1):
        cat = q["category"]
        facts = set(q.get("facts", []))
        if cat == "temporal":
            ev = []
            for f in q.get("facts", []):
                first = next(t for t in turns if f in t["facts"] and t["speaker"] == "user")
                ev.append(first["turn_id"])
                nxt = turns[first["idx"] + 1] if first["idx"] + 1 < len(turns) else None
                if nxt and f in nxt["facts"]:
                    ev.append(nxt["turn_id"])
        else:
            ev = [t["turn_id"] for t in turns if facts & set(t["facts"])]
        if cat == "abstention":
            grading = "abstain"
        elif q.get("grading_hint") == "manual":
            grading = "manual"
        else:
            grading = "alias_match"
        aliases = q.get("aliases") or auto_aliases(q["answer"])
        reject = list(q.get("reject", []))
        if cat == "temporal" and q["answer"] in ("ก่อน", "หลัง"):
            reject = reject or [{"ก่อน": "หลัง", "หลัง": "ก่อน"}[q["answer"]]]
        out.append({
            "qid": f"{p['conv_id']}_q{i:02d}", "conv_id": p["conv_id"], "category": cat,
            "question": q["question"], "answer": q["answer"],
            "aliases": aliases if grading == "alias_match" else [],
            "reject": reject, "ask_after_idx": q.get("ask_after_idx", last_idx),
            "evidence_turns": ev, "grading": grading,
            **({"premise_note": q["premise_note"]} if "premise_note" in q else {}),
        })
        per_cat[cat] += 1
    return out


def report(p, sessions):
    turns = [t for s in sessions for t in s["turns"]]
    mentions = Counter(f for t in turns if t["speaker"] == "user" for f in t["facts"])
    print(f"{p['conv_id']}: {len(sessions)} sessions, turns/session="
          f"{[len(s['turns']) for s in sessions]}, total={len(turns)}, "
          f"filler={sum(t['filler'] for t in turns) / len(turns):.0%}")
    for rp in p["repetition_plan"]:
        got = mentions.get(rp["fact_id"], 0)
        flag = "" if got == rp["planned_mentions"] else "   <-- MISMATCH"
        print(f"   {rp['fact_id']:12s} planned={rp['planned_mentions']} user_mentions={got}{flag}")
    dates = [s["date"] for s in sessions]
    if dates != p["session_dates"]:
        print("   <-- session dates differ from personas.json")


def main():
    check_only = "--check" in sys.argv
    only = {a for a in sys.argv[1:] if not a.startswith("--")}
    if (DATA / "personas.json").exists():
        personas = json.loads((DATA / "personas.json").read_text(encoding="utf-8"))
    else:
        personas = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((DATA / "personas").glob("*.json"))]
    (DATA / "conversations").mkdir(parents=True, exist_ok=True)
    all_q = []
    for p in personas:
        draft = DATA / "drafts" / f"{p['conv_id']}.txt"
        if not draft.exists() or (only and p["conv_id"] not in only):
            continue
        sessions = parse_draft(draft, p["conv_id"])
        if check_only:
            report(p, sessions)
            for q in build_questions(p, sessions):
                if q["category"] != "abstention" and not q["evidence_turns"]:
                    print(f"   <-- {q['qid']} has NO evidence turns")
                print(f"   {q['qid']} {q['category']:16s} ev={q['evidence_turns']}")
            continue
        conv = {k: p[k] for k in ("conv_id", "split", "persona", "timeline", "repetition_plan")}
        conv["ku_direction"] = p["ku_direction"]
        conv["sessions"] = sessions
        (DATA / "conversations" / f"{p['conv_id']}.json").write_text(
            json.dumps(conv, ensure_ascii=False, indent=1), encoding="utf-8")
        report(p, sessions)
        all_q += build_questions(p, sessions)
    if check_only:
        return
    with open(DATA / "questions.jsonl", "w", encoding="utf-8") as f:
        for q in all_q:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    print(f"questions: {len(all_q)} -> {DATA.name}/questions.jsonl  "
          f"{dict(Counter(q['category'] for q in all_q))}")


if __name__ == "__main__":
    sys.exit(main())
