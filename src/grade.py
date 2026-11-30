from __future__ import annotations

import re
import string

from pythainlp.util import normalize as th_normalize
from pythainlp.util import thai_digit_to_arabic_digit

ANSWER_RE = re.compile(r"^\s*\**\s*คำตอบ\s*\**\s*[:：]\s*\**\s*(.*?)\s*\**\s*$")

ABSTAIN_MARKERS = [
    "ไม่ทราบ", "ไม่รู้", "ไม่มีข้อมูล", "ไม่พบข้อมูล", "ข้อมูลไม่พอ", "ไม่เพียงพอ",
    "ไม่เคยพูดถึง", "ไม่ได้พูดถึง", "ไม่เคยกล่าวถึง", "ไม่ได้กล่าวถึง",
    "ไม่ได้ระบุ", "ไม่ได้บอก", "ไม่เคยบอก", "ไม่สามารถตอบ", "ตอบไม่ได้",
    "ไม่เคย", "ไม่มี",
]

_PUNCT = set(string.punctuation) | set("“”‘’…・（）［］")


def norm(text: str) -> str:
    t = th_normalize(text)
    t = thai_digit_to_arabic_digit(t)
    t = t.lower()
    return "".join(ch for ch in t if not ch.isspace() and ch not in _PUNCT)


def extract_answer(response: str) -> tuple[str, bool]:
    lines = [l for l in (response or "").splitlines() if l.strip()]
    for l in lines:
        m = ANSWER_RE.match(l)
        if m:
            return m.group(1).strip(), True
    return (lines[0].strip() if lines else ""), False


def is_abstain(answer_line: str) -> bool:
    a = norm(answer_line)
    return any(norm(m) in a for m in ABSTAIN_MARKERS)


def grade(question: dict, response: str) -> dict:
    ans, has_prefix = extract_answer(response)
    g = question["grading"]
    if g == "manual":
        correct = None
    elif g == "abstain":
        correct = is_abstain(ans)
    elif g == "alias_match":
        a = norm(ans)
        hit = any(norm(x) in a for x in question["aliases"])
        bad = any(norm(x) in a for x in question.get("reject", []))
        correct = hit and not bad
    else:
        raise ValueError(f"unknown grading {g}")
    return {"answer_line": ans, "format_ok": has_prefix, "abstained": is_abstain(ans),
            "correct": correct}
