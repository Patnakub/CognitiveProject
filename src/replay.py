from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

from src.embed import embed
from src.memory import Item, MemoryStore

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / os.getenv("CPE_DATA", "data")
K_LIST = (3, 5, 10)


@dataclass
class Condition:
    name: str
    w: float
    d: float = 0.5
    tau: float = 0.5
    k_replay: int = 5
    m_gate: int | None = None


def load_conversations(split: str | None = None) -> dict[str, dict]:
    out = {}
    for p in sorted((DATA / "conversations").glob("*.json")):
        c = json.loads(p.read_text(encoding="utf-8"))
        if split is None or c["split"] == split:
            out[c["conv_id"]] = c
    return out


def load_questions() -> list[dict]:
    lines = (DATA / "questions.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(l) for l in lines if l.strip()]


def flat_turns(conv: dict) -> list[dict]:
    return [{**t, "date": s["date"], "session_id": s["session_id"]}
            for s in conv["sessions"] for t in s["turns"]]


def replay_conversation(conv: dict, questions: list[dict], cond: Condition,
                        k_max: int = 10) -> list[dict]:
    turns = flat_turns(conv)
    tvecs = embed([t["text"] for t in turns])
    qvecs = embed([q["question"] for q in questions]) if questions else []
    by_ask: dict[int, list[int]] = {}
    for qi, q in enumerate(questions):
        by_ask.setdefault(q["ask_after_idx"], []).append(qi)

    mem = MemoryStore(w=cond.w, d=cond.d, tau=cond.tau, m_gate=cond.m_gate)
    records = []
    for t, v in zip(turns, tvecs):
        now = t["idx"]
        if t["speaker"] == "user":
            mem.retrieve(v, now=now, k=cond.k_replay, add_use=True)
        mem.add(Item(t["turn_id"], now, t["speaker"], t["text"], t["date"], v))
        for qi in by_ask.get(now, []):
            q = questions[qi]
            ranked = mem.retrieve(qvecs[qi], now=now + 1, k=k_max, add_use=False)
            ev = set(q["evidence_turns"])
            ids = [r.item.turn_id for r in ranked]
            rec = {
                "qid": q["qid"], "conv_id": q["conv_id"], "category": q["category"],
                "condition": cond.name, "w": cond.w, "d": cond.d, "tau": cond.tau,
                "m_gate": cond.m_gate,
                "today": t["date"],
                "ranked": [{"turn_id": r.item.turn_id, "idx": r.item.idx,
                            "speaker": r.item.speaker, "date": r.item.date,
                            "text": r.item.text, "sim": round(r.sim, 4),
                            "act": None if r.act is None else round(r.act, 4),
                            "score": round(r.score, 4), "n_uses": len(r.item.uses),
                            "evidence": r.item.turn_id in ev} for r in ranked],
            }
            for k in K_LIST:
                rec[f"recall@{k}"] = (any(i in ev for i in ids[:k])
                                      if q["category"] != "abstention" else None)
            records.append(rec)
    return records
