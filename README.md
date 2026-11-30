# ACT-R Base-Level Activation Memory for Long Thai Dialogues

Code and data for a Thai chatbot memory that ranks earlier messages by semantic similarity combined with ACT-R base-level activation, compared against similarity alone.

## Files

### Code

| Path | Contents |
|---|---|
| `src/memory.py` | Memory store, base-level activation and the combined retrieval score |
| `src/replay.py` | Replays a conversation message by message, adds uses, and ranks memories for each question |
| `src/embed.py` | BGE-M3 sentence embeddings with an on-disk cache |
| `src/qa.py` | Thai prompt sent to the language model |
| `src/llm.py` | Typhoon API client with a response cache |
| `src/grade.py` | Grades the `คำตอบ:` answer line against accepted and rejected answers |
| `src/validate_data.py` | Checks the conversation and question files for errors |
| `scripts/build_data.py` | Builds conversation and question files from the drafts and personas |
| `scripts/tune.py` | Grid search of `w`, `d` and `τ` on the development conversations |
| `scripts/run.py` | Runs one system on one split, with or without language model answers |
| `scripts/analyze.py` | Recall and accuracy per category, paired tests and summary tables |
| `scripts/mechanism.py` | Trap ranks and knowledge-update ordering |
| `scripts/decoys.py` | Number of decoy messages in the context (Dataset 2) |
| `scripts/haystack.py` | Longer-memory experiment with sessions inserted from other conversations |
| `tests/` | Unit tests for activation, memory and grading |
| `demo/demo.ipynb` | Interactive demo |

### Data

| Path | Contents |
|---|---|
| `data/personas.json` | Personas, timelines and question plans for Dataset 1 |
| `data/drafts/` | Dialogue drafts for Dataset 1 (15 conversations) |
| `data/conversations/` | Built conversations for Dataset 1 |
| `data/questions.jsonl` | 100 questions for Dataset 1 with answers and evidence messages |
| `data_v2/personas/`, `data_v2/drafts/`, `data_v2/conversations/` | The same files for Dataset 2 (8 conversations) |
| `data_v2/questions.jsonl` | 56 questions for Dataset 2 |

### Results

| Path | Contents |
|---|---|
| `results/tuning_dev.csv`, `results/tuned.json` | Tuning grid and chosen parameters |
| `results/sim_only_test.jsonl`, `results/actr_test.jsonl` | Dataset 1 rankings, answers and grades for each question |
| `results/haystack_*_dev.jsonl` | Longer-memory experiment on the development split |
| `results/manual_grades_test.csv` | Hand grades for open-ended questions |
| `results/summary_test.md` | Dataset 1 summary tables |
| `results_v2/sim_only_test.jsonl`, `results_v2/actr_test.jsonl` | Dataset 2 main results |
| `results_v2/*_k3_test.jsonl` | Dataset 2 with three messages in the context |
| `results_v2/actr_ap_test.jsonl` | Dataset 2 with recall counts shown in the prompt |
| `results_v2/summary_test.md` | Dataset 2 summary tables |
| `cache/llm/` | Cached Typhoon responses behind every reported answer |

## Environment requirements

- Windows 11 (tested) and Python 3.11
- About 4.3 GB of free disk space for the BGE-M3 model, which downloads on first use and runs on the CPU
- Python packages listed in `requirements.txt`
- A Typhoon API key, only for answers that are not already in `cache/llm/`

## Setup

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

To make new API calls, set `TYPHOON_API_KEY` in `.env`. Keep `.env` out of version control.

Check the installation:

```powershell
python -m pytest tests
python -m src.validate_data
```

## Execution commands

Check that the Dataset 1 drafts parse and every question has evidence:

```powershell
python scripts/build_data.py --check
```

Tune the parameters on the development conversations (retrieval only):

```powershell
python scripts/tune.py
```

Run Dataset 1 with both systems, then build the tables and analyses:

```powershell
python scripts/run.py --condition sim_only --split test --qa
python scripts/run.py --condition actr --split test --qa
python scripts/analyze.py
python scripts/mechanism.py
```

Run Dataset 2 in the same terminal:

```powershell
$env:CPE_DATA = "data_v2"; $env:CPE_RESULTS = "results_v2"
python scripts/run.py --condition sim_only --split test --qa
python scripts/run.py --condition actr --split test --qa
python scripts/analyze.py
python scripts/decoys.py
```

Variants used in the paper (Dataset 2 settings as above):

```powershell
python scripts/run.py --condition sim_only --split test --qa --k 3
python scripts/run.py --condition actr --split test --qa --k 3
python scripts/run.py --condition actr --split test --qa --show-activation
```

Longer-memory experiment (Dataset 1, development split):

```powershell
python scripts/haystack.py --split dev
```

`run.py` and `haystack.py` overwrite the matching result files. With `cache/llm/` in place, the answers are read from the cache and the results come out the same.

To run the demo, open `demo/demo.ipynb` in VS Code (with the Jupyter extension), select the `.venv` kernel and choose Run All.
