from __future__ import annotations

import csv
import itertools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.replay import Condition, load_conversations, load_questions, replay_conversation

D_GRID = [0.3, 0.5, 0.7]
W_GRID = [0.0, 0.25, 0.5, 0.75, 1.0]
TAU_GRID = [0.5, 0.55, 0.6]


def evaluate(cond, convs, qs):
    recs = []
    for cid, conv in convs.items():
        recs += replay_conversation(conv, [q for q in qs if q["conv_id"] == cid], cond)
    ans = [r for r in recs if r["recall@5"] is not None]
    m = {f"R@{k}": sum(r[f"recall@{k}"] for r in ans) / len(ans) for k in (3, 5, 10)}
    m["n"] = len(ans)
    return m


def sort_key(row):
    return (-row["R@5"], -row["R@3"], -row["R@10"], -row["w"],
            abs(row["d"] - 0.5), abs(row["tau"] - 0.5))


def main():
    convs = load_conversations("dev")
    qs = [q for q in load_questions() if q["conv_id"] in convs]
    rows = []
    for d, w, tau in itertools.product(D_GRID, W_GRID, TAU_GRID):
        m = evaluate(Condition("grid", w=w, d=d, tau=tau), convs, qs)
        rows.append({"d": d, "w": w, "tau": tau, **m})
        print(f"d={d:.1f} w={w:.2f} tau={tau:.2f}  R@3={m['R@3']:.3f} R@5={m['R@5']:.3f} R@10={m['R@10']:.3f}")

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    with open(out / "tuning_dev.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

    best_any = sorted(rows, key=sort_key)[0]
    best_actr = sorted([r for r in rows if r["w"] < 1.0], key=sort_key)[0]
    base = next(r for r in rows if r["w"] == 1.0 and r["d"] == 0.5 and r["tau"] == 0.5)
    tuned = {
        "selection": "max mean R@5 on dev (non-abstention); ties: R@3, R@10, larger w, d~0.5, tau~0.5",
        "n_dev_questions": best_actr["n"],
        "sim_only": {"w": 1.0, "dev": {k: base[k] for k in ("R@3", "R@5", "R@10")}},
        "actr": {"w": best_actr["w"], "d": best_actr["d"], "tau": best_actr["tau"],
                 "dev": {k: best_actr[k] for k in ("R@3", "R@5", "R@10")}},
        "act_only": {"w": 0.0, "d": best_actr["d"], "tau": best_actr["tau"]},
        "best_overall_is_baseline": best_any["w"] == 1.0,
    }
    (out / "tuned.json").write_text(json.dumps(tuned, indent=2), encoding="utf-8")
    print("\nchosen actr:", tuned["actr"])
    print("sim_only dev:", tuned["sim_only"]["dev"])
    if tuned["best_overall_is_baseline"]:
        print("NOTE: on dev the best configuration overall is w=1 (similarity only).")


if __name__ == "__main__":
    main()
