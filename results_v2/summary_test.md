# Results (test)

LLM: `typhoon:typhoon-v2.5-30b-a3b-instruct`, k = 5 for QA. Manual grades loaded: 0.


## R@3

| category | sim_only | actr |
|---|---|---|
| extraction | 0.25 | 0.44 |
| multi_session | 0.88 | 0.88 |
| temporal | 1.00 | 1.00 |
| knowledge_update | 0.88 | 0.75 |
| abstention | - | - |
| ALL | 0.69 | 0.71 |

## R@5

| category | sim_only | actr |
|---|---|---|
| extraction | 0.62 | 0.75 |
| multi_session | 1.00 | 1.00 |
| temporal | 1.00 | 1.00 |
| knowledge_update | 0.94 | 0.88 |
| abstention | - | - |
| ALL | 0.85 | 0.88 |

## R@10

| category | sim_only | actr |
|---|---|---|
| extraction | 0.94 | 0.94 |
| multi_session | 1.00 | 1.00 |
| temporal | 1.00 | 1.00 |
| knowledge_update | 1.00 | 0.94 |
| abstention | - | - |
| ALL | 0.98 | 0.96 |

## acc

| category | sim_only | actr |
|---|---|---|
| extraction | 0.31 (n=16) | 0.31 (n=16) |
| multi_session | 0.50 (n=8) | 0.38 (n=8) |
| temporal | 1.00 (n=8) | 1.00 (n=8) |
| knowledge_update | 0.88 (n=16) | 0.81 (n=16) |
| abstention | 0.25 (n=8) | 0.12 (n=8) |
| ALL | 0.59 (n=56) | 0.54 (n=56) |

## sim_only vs actr (paired)

| metric | scope | n | sim✓ actr✗ | sim✗ actr✓ | McNemar exact p | Δ (actr − sim) | 95% bootstrap CI |
|---|---|---|---|---|---|---|---|
| recall@5 | ALL | 48 | 2 | 3 | 1.000 | +0.021 | [-0.062, +0.104] |
| recall@5 | extraction | 16 | 0 | 2 | 0.500 | +0.125 | [+0.000, +0.312] |
| recall@5 | multi_session | 8 | 0 | 0 | 1.000 | +0.000 | [+0.000, +0.000] |
| recall@5 | temporal | 8 | 0 | 0 | 1.000 | +0.000 | [+0.000, +0.000] |
| recall@5 | knowledge_update | 16 | 2 | 1 | 1.000 | -0.062 | [-0.250, +0.125] |
| acc | ALL | 56 | 5 | 2 | 0.453 | -0.054 | [-0.143, +0.036] |
| acc | extraction | 16 | 0 | 0 | 1.000 | +0.000 | [+0.000, +0.000] |
| acc | multi_session | 8 | 2 | 1 | 1.000 | -0.125 | [-0.500, +0.250] |
| acc | temporal | 8 | 0 | 0 | 1.000 | +0.000 | [+0.000, +0.000] |
| acc | knowledge_update | 16 | 2 | 1 | 1.000 | -0.062 | [-0.250, +0.125] |
| acc | abstention | 8 | 1 | 0 | 1.000 | -0.125 | [-0.375, +0.000] |

## Error attribution (retrieval hit@5 × answer), answerable questions

| condition | hit & correct | hit & wrong | miss & correct | miss & wrong |
|---|---|---|---|---|
| sim_only | 31 | 10 | 0 | 7 |
| actr | 29 | 13 | 0 | 6 |

## Questions where sim_only and actr differ

| qid | category | R@5 sim→actr | correct sim→actr | sim answer | actr answer |
|---|---|---|---|---|---|
| v01_q01 | extraction | False→True | False→False | 1Zpresso | 1Zpresso |
| v02_q03 | multi_session | True→True | True→False | 3 รายการ | 2 รายการ |
| v02_q04 | knowledge_update | True→False | True→False | ศูนย์กระจายสินค้าที่ศรีราชา | ย่านบางนา |
| v02_q07 | abstention | None→None | True→False | ไม่ทราบ | ต้นกล้า |
| v03_q01 | extraction | False→True | False→False | อะโรวาน่า | อะโรวาน่า |
| v03_q03 | multi_session | True→True | False→True | 2 ชิ้น | 3 ชิ้น |
| v05_q03 | multi_session | True→True | True→False | 3 งาน | 4 งาน |
| v05_q05 | knowledge_update | True→True | True→False | โตโยต้ายาริสครอส | ฮอนด้าแจ๊ส |
| v06_q05 | knowledge_update | True→False | False→False | ไม่ทราบ | ไม่ทราบ |
| v07_q04 | knowledge_update | False→True | False→True | กะกลางคืน | กะเช้า |
