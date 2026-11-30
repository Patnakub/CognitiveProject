import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.grade import extract_answer, grade, norm

KU = {"grading": "alias_match", "aliases": ["เชียงใหม่"], "reject": ["บางนา"]}
NUM = {"grading": "alias_match", "aliases": ["2 ตัว", "2ตัว", "สองตัว"], "reject": []}
TEMP = {"grading": "alias_match", "aliases": ["หลัง"], "reject": ["ก่อน"]}
ABS = {"grading": "abstain", "aliases": [], "reject": []}
MAN = {"grading": "manual", "aliases": [], "reject": []}


def test_extract_prefix_and_fallback():
    assert extract_answer("คำตอบ: เชียงใหม่\nเพราะย้ายมาแล้ว") == ("เชียงใหม่", True)
    assert extract_answer("**คำตอบ:** เชียงใหม่") == ("เชียงใหม่", True)
    assert extract_answer("เชียงใหม่ค่ะ\nเหตุผล...") == ("เชียงใหม่ค่ะ", False)


def test_reason_line_is_ignored():
    assert grade(KU, "คำตอบ: เชียงใหม่\nย้ายมาจากบางนาเมื่อเดือนเมษายน")["correct"] is True


def test_reject_on_answer_line():
    assert grade(KU, "คำตอบ: บางนา")["correct"] is False
    assert grade(KU, "คำตอบ: บางนาหรือเชียงใหม่")["correct"] is False


def test_numbers_thai_and_arabic():
    assert grade(NUM, "คำตอบ: 2 ตัว")["correct"] is True
    assert grade(NUM, "คำตอบ: ๒ ตัว")["correct"] is True
    assert grade(NUM, "คำตอบ: สองตัว")["correct"] is True
    assert grade(NUM, "คำตอบ: 3 ตัว")["correct"] is False


def test_temporal():
    assert grade(TEMP, "คำตอบ: หลัง\nย้ายบ้านหลังจากรับแมวก่อนหน้านั้น")["correct"] is True
    assert grade(TEMP, "คำตอบ: ก่อน")["correct"] is False


def test_abstain():
    assert grade(ABS, "คำตอบ: ไม่ทราบ")["correct"] is True
    assert grade(ABS, "คำตอบ: ไม่มีข้อมูลเรื่องนี้ในบทสนทนา")["correct"] is True
    assert grade(ABS, "คำตอบ: โบ้")["correct"] is False
    assert grade(ABS, "คำตอบ: ยังไม่เคยวิ่งมาราธอนเต็มระยะ")["correct"] is True
    assert grade(ABS, "คำตอบ: ไม่มีหมา มีแต่แมวสองตัว")["correct"] is True


def test_abstain_on_answerable_question_is_wrong():
    assert grade(KU, "คำตอบ: ไม่ทราบ")["correct"] is False


def test_manual_returns_none():
    assert grade(MAN, "คำตอบ: อะไรก็ได้")["correct"] is None


def test_norm():
    assert norm("Fujifilm X-T5") == norm("fujifilm xt5")
