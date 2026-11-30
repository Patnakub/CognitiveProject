# Results (test)

LLM: `typhoon:typhoon-v2.5-30b-a3b-instruct`, k = 5 for QA. Manual grades loaded: 0.


## R@3

| category | sim_only | actr |
|---|---|---|
| extraction | 1.00 | 1.00 |
| multi_session | 0.94 | 0.88 |
| temporal | 1.00 | 0.94 |
| knowledge_update | 0.83 | 0.67 |
| abstention | - | - |
| ALL | 0.95 | 0.89 |

## R@5

| category | sim_only | actr |
|---|---|---|
| extraction | 1.00 | 1.00 |
| multi_session | 1.00 | 0.88 |
| temporal | 1.00 | 1.00 |
| knowledge_update | 1.00 | 0.83 |
| abstention | - | - |
| ALL | 1.00 | 0.94 |

## R@10

| category | sim_only | actr |
|---|---|---|
| extraction | 1.00 | 1.00 |
| multi_session | 1.00 | 1.00 |
| temporal | 1.00 | 1.00 |
| knowledge_update | 1.00 | 1.00 |
| abstention | - | - |
| ALL | 1.00 | 1.00 |

## acc

| category | sim_only | actr |
|---|---|---|
| extraction | 0.90 (n=20) | 0.85 (n=20) |
| multi_session | 0.40 (n=10) | 0.40 (n=10) |
| temporal | 0.69 (n=16) | 0.69 (n=16) |
| knowledge_update | 1.00 (n=12) | 0.83 (n=12) |
| abstention | 0.60 (n=15) | 0.67 (n=15) |
| ALL | 0.74 (n=73) | 0.71 (n=73) |

## sim_only vs actr (paired)

| metric | scope | n | sim✓ actr✗ | sim✗ actr✓ | McNemar exact p | Δ (actr − sim) | 95% bootstrap CI |
|---|---|---|---|---|---|---|---|
| recall@5 | ALL | 64 | 4 | 0 | 0.125 | -0.062 | [-0.125, -0.016] |
| recall@5 | extraction | 20 | 0 | 0 | 1.000 | +0.000 | [+0.000, +0.000] |
| recall@5 | multi_session | 16 | 2 | 0 | 0.500 | -0.125 | [-0.312, +0.000] |
| recall@5 | temporal | 16 | 0 | 0 | 1.000 | +0.000 | [+0.000, +0.000] |
| recall@5 | knowledge_update | 12 | 2 | 0 | 0.500 | -0.167 | [-0.417, +0.000] |
| acc | ALL | 73 | 5 | 3 | 0.727 | -0.027 | [-0.110, +0.041] |
| acc | extraction | 20 | 1 | 0 | 1.000 | -0.050 | [-0.150, +0.000] |
| acc | multi_session | 10 | 1 | 1 | 1.000 | +0.000 | [-0.300, +0.300] |
| acc | temporal | 16 | 0 | 0 | 1.000 | +0.000 | [+0.000, +0.000] |
| acc | knowledge_update | 12 | 2 | 0 | 0.500 | -0.167 | [-0.417, +0.000] |
| acc | abstention | 15 | 1 | 2 | 1.000 | +0.067 | [-0.133, +0.267] |

## Error attribution (retrieval hit@5 × answer), answerable questions

| condition | hit & correct | hit & wrong | miss & correct | miss & wrong |
|---|---|---|---|---|
| sim_only | 45 | 13 | 0 | 0 |
| actr | 42 | 14 | 0 | 2 |

## Questions where sim_only and actr differ

| qid | category | R@5 sim→actr | correct sim→actr | sim answer | actr answer |
|---|---|---|---|---|---|
| c04_q04 | knowledge_update | True→False | True→False | ครัวเอก | ไม่ทราบ |
| c04_q05 | abstention | None→None | True→False | ไม่ทราบ | ทองหล่อ |
| c05_q07 | abstention | None→None | False→True | เจ้าขนุน | ไม่ทราบ |
| c08_q04 | knowledge_update | True→False | True→False | บ้านป้าที่ลาดกระบัง | ไม่ทราบ |
| c08_q05 | abstention | None→None | False→True | ก่อน | ไม่ทราบ |
| c09_q01 | extraction | True→True | True→False | สวนสัตว์ขอนแก่น | ไม่ทราบ |
| c10_q02 | multi_session | True→True | True→False | 2 ที่ | 3 ที่ |
| c12_q06 | multi_session | True→False | None→None | กล้าทุเรียนหมอนทอง 50 ต้น | หน่อกล้วย |
| c14_q02 | multi_session | True→True | False→True | 4 งาน | 3 งาน |
| c15_q02 | multi_session | True→False | None→None | เรียนเปียโนและเล่นดนตรีทั้งวัน | ไม่ทราบ |
