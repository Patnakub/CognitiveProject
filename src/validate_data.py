from __future__ import annotations

import json
import os
import sys
from collections import Counter
from pathlib import Path

from src.grade import norm

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / os.getenv("CPE_DATA", "data")
CATS = {"extraction", "multi_session", "temporal", "knowledge_update", "abstention"}
GRADINGS = {"alias_match", "abstain", "manual"}


def main() -> int:
    errors, warns = [], []
    E = lambda m: errors.append(m)
    W = lambda m: warns.append(m)

    convs = {}
    for p in sorted((DATA / "conversations").glob("*.json")):
        c = json.loads(p.read_text(encoding="utf-8"))
        convs[c["conv_id"]] = c
        turns = [t for s in c["sessions"] for t in s["turns"]]
        if [t["idx"] for t in turns] != list(range(len(turns))):
            E(f"{c['conv_id']}: idx not contiguous from 0")
        ids = [t["turn_id"] for t in turns]
        if len(set(ids)) != len(ids):
            E(f"{c['conv_id']}: duplicate turn_id")
        dates = [s["date"] for s in c["sessions"]]
        if dates != sorted(dates):
            E(f"{c['conv_id']}: session dates not increasing")
        tl = {e["fact_id"] for e in c["timeline"]}
        for t in turns:
            for f in t["facts"]:
                if f not in tl:
                    E(f"{t['turn_id']}: unknown fact {f}")
            if t["filler"] and t["facts"]:
                E(f"{t['turn_id']}: filler turn has facts")
        for s in c["sessions"]:
            spk = [t["speaker"] for t in s["turns"]]
            if any(a == b for a, b in zip(spk, spk[1:])):
                W(f"{c['conv_id']} s{s['session_id']}: two turns in a row by same speaker")
            if not 12 <= len(s["turns"]) <= 18:
                W(f"{c['conv_id']} s{s['session_id']}: {len(s['turns'])} turns")
        fill = sum(t["filler"] for t in turns) / len(turns)
        if not 0.4 <= fill <= 0.7:
            W(f"{c['conv_id']}: filler {fill:.0%}")

    qs = [json.loads(l) for l in (DATA / "questions.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    if len({q["qid"] for q in qs}) != len(qs):
        E("duplicate qid")
    for q in qs:
        c = convs.get(q["conv_id"])
        if c is None:
            E(f"{q['qid']}: conversation missing"); continue
        turns = {t["turn_id"]: t for s in c["sessions"] for t in s["turns"]}
        last = max(t["idx"] for t in turns.values())
        if q["category"] not in CATS:
            E(f"{q['qid']}: bad category")
        if q["grading"] not in GRADINGS:
            E(f"{q['qid']}: bad grading")
        if not 0 <= q["ask_after_idx"] <= last:
            E(f"{q['qid']}: ask_after_idx out of range")
        for ev in q["evidence_turns"]:
            if ev not in turns:
                E(f"{q['qid']}: evidence {ev} not found")
            elif turns[ev]["idx"] > q["ask_after_idx"]:
                E(f"{q['qid']}: evidence {ev} after ask point")
        if q["category"] == "abstention":
            if q["evidence_turns"]:
                E(f"{q['qid']}: abstention with evidence")
            if q["grading"] != "abstain":
                E(f"{q['qid']}: abstention not graded abstain")
            continue
        if not q["evidence_turns"]:
            E(f"{q['qid']}: no evidence turns")
        ev_text = norm(" ".join(turns[e]["text"] for e in q["evidence_turns"] if e in turns))
        if q["grading"] == "alias_match":
            if not q["aliases"]:
                E(f"{q['qid']}: alias_match without aliases")
            if q["category"] in ("extraction", "knowledge_update") and \
                    not any(norm(a) in ev_text for a in q["aliases"]):
                W(f"{q['qid']}: no alias found verbatim in evidence text")
            for r in q["reject"]:
                for a in q["aliases"]:
                    if norm(r) in norm(a):
                        E(f"{q['qid']}: reject '{r}' is inside alias '{a}' (can never be correct)")
        if q["category"] == "knowledge_update":
            words = [w for w in q["aliases"] + q["reject"] if len(norm(w)) >= 2]
            for t in turns.values():
                if not t["facts"]:
                    for w in words:
                        if norm(w) in norm(t["text"]):
                            W(f"{q['qid']}: '{w}' appears in untagged turn {t['turn_id']}")

    per = Counter((q["conv_id"]) for q in qs)
    cats = Counter(q["category"] for q in qs)
    n_turns = sum(len(s["turns"]) for c in convs.values() for s in c["sessions"])
    print(f"{len(convs)} conversations, {n_turns} turns, {len(qs)} questions {dict(cats)}")
    print(f"grading: {dict(Counter(q['grading'] for q in qs))}")
    for w in warns:
        print("WARN ", w)
    for e in errors:
        print("ERROR", e)
    print(f"{len(errors)} errors, {len(warns)} warnings")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
