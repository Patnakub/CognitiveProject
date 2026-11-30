from __future__ import annotations

SYSTEM = (
    "คุณคือผู้ช่วยที่ตอบคำถามเกี่ยวกับผู้ใช้ โดยใช้เฉพาะข้อมูลจากบทสนทนาเก่าที่ให้มาเท่านั้น "
    "ห้ามเดาหรือใช้ความรู้ภายนอก"
)

TEMPLATE = """บทสนทนาเก่าที่เกี่ยวข้อง (เรียงตามเวลา):
{context}

วันนี้คือวันที่ {today}
คำถามจากผู้ใช้: {question}

กติกาการตอบ:
1. บรรทัดแรกต้องขึ้นต้นด้วย "คำตอบ:" ตามด้วยคำตอบที่สั้นที่สุด เช่น ชื่อ จำนวน สถานที่ หรือ "ก่อน"/"หลัง"
2. ถ้าข้อมูลมีการเปลี่ยนแปลง ให้ตอบตามข้อมูลล่าสุด
3. ถ้าบทสนทนาเก่าไม่มีข้อมูลพอจะตอบ ให้ตอบว่า "คำตอบ: ไม่ทราบ"
4. บรรทัดถัดไปอธิบายเหตุผลสั้นๆ ไม่เกินหนึ่งประโยค"""

SPEAKER = {"user": "ผู้ใช้", "assistant": "ผู้ช่วย"}


ACTIVATION_NOTE = ("ตัวเลขในวงเล็บท้ายแต่ละบรรทัดคือจำนวนครั้งที่ความจำนั้นถูกนึกถึงระหว่างบทสนทนา "
                   "ใช้ประกอบการพิจารณาได้\n\n")


def format_context(turns: list[dict], show_activation: bool = False) -> str:
    lines = []
    for t in sorted(turns, key=lambda t: t["idx"]):
        line = f"[{t['date']}] {SPEAKER[t['speaker']]}: {t['text']}"
        if show_activation:
            line += f" (ถูกนึกถึง {t['n_uses']} ครั้ง)"
        lines.append(line)
    return "\n".join(lines)


def build_messages(question: str, turns: list[dict], today: str,
                   show_activation: bool = False) -> list[dict]:
    ctx = format_context(turns, show_activation) if turns else "(ไม่มี)"
    body = TEMPLATE.format(context=ctx, today=today, question=question)
    if show_activation:
        body = ACTIVATION_NOTE + body
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": body}]
