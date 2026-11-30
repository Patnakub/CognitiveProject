from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / os.getenv("CPE_RESULTS", "results")
sys.path.insert(0, str(ROOT))

CONDS = ["sim_only", "actr"]
CATS = ["extraction", "multi_session", "temporal", "knowledge_update", "abstention"]
KS = (3, 5, 10)
RNG = np.random.default_rng(633)


def load(split):
    res = {}
    for c in CONDS:
        p = RES / f"{c}_{split}.jsonl"
        if p.exists():
            res[c] = {r["qid"]: r for r in map(json.loads, p.read_text(encoding="utf-8").splitlines()) if r}
    return res


def manual_sheet(res, split):
    path = RES / f"manual_grades_{split}.csv"
    qs = {json.loads(l)["qid"]: json.loads(l) for l in (ROOT / "data/questions.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    if not path.exists():
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["qid", "condition", "question", "gold", "answer_line", "full_response", "correct"])
            for c, rs in res.items():
                for qid, r in rs.items():
                    if r.get("grade") and r["grade"]["correct"] is None:
                        w.writerow([qid, c, qs[qid]["question"], qs[qid]["answer"],
                                    r["grade"]["answer_line"], r["response"].replace("\n", " / "), ""])
        print(f"created {path} -> fill column `correct` with 1/0")
        return {}
    grades = {}
    with open(path, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row["correct"].strip() in ("0", "1"):
                grades[(row["qid"], row["condition"])] = row["correct"].strip() == "1"
    return grades


def correct(r, cond, manual):
    g = r.get("grade")
    if not g:
        return None
    if g["correct"] is None:
        return manual.get((r["qid"], cond))
    return g["correct"]


def mean(xs):
    xs = [x for x in xs if x is not None]
    return (sum(xs) / len(xs), len(xs)) if xs else (float("nan"), 0)


def table(res, manual):
    rows = []
    for cat in CATS + ["ALL"]:
        row = {"category": cat}
        for c, rs in res.items():
            sel = [r for r in rs.values() if cat == "ALL" or r["category"] == cat]
            for k in KS:
                row[f"{c}_R@{k}"] = mean([r[f"recall@{k}"] for r in sel])[0]
            row[f"{c}_acc"], row[f"{c}_n"] = mean([correct(r, c, manual) for r in sel])
        rows.append(row)
    return rows


def paired(res, manual, a, b, metric):
    out = []
    for qid in res[a]:
        ra, rb = res[a][qid], res[b][qid]
        if metric == "acc":
            xa, xb = correct(ra, a, manual), correct(rb, b, manual)
        else:
            xa, xb = ra[metric], rb[metric]
        if xa is not None and xb is not None:
            out.append((int(xa), int(xb), ra["category"]))
    return out


def mcnemar(pairs):
    b = sum(1 for x, y, _ in pairs if x == 1 and y == 0)
    c = sum(1 for x, y, _ in pairs if x == 0 and y == 1)
    p = binomtest(min(b, c), b + c, 0.5).pvalue if b + c else 1.0
    return b, c, p


def bootstrap_diff(pairs, n=10000):
    if not pairs:
        return float("nan"), (float("nan"), float("nan"))
    arr = np.array([(y - x) for x, y, _ in pairs], dtype=float)
    idx = RNG.integers(0, len(arr), size=(n, len(arr)))
    boots = arr[idx].mean(axis=1)
    return arr.mean(), (np.percentile(boots, 2.5), np.percentile(boots, 97.5))


def attribution(res, manual, cond):
    t = defaultdict(int)
    for r in res[cond].values():
        if r["recall@5"] is None:
            continue
        ok = correct(r, cond, manual)
        if ok is None:
            continue
        t[("hit" if r["recall@5"] else "miss", "correct" if ok else "wrong")] += 1
    return t


def figures(rows, res, split):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figdir = ROOT / "figures"
    figdir.mkdir(exist_ok=True)
    conds = [c for c in CONDS if c in res]
    colors = {"sim_only": "#6b7280", "actr": "#2563eb"}
    for metric, label in (("acc", "Answer accuracy"), ("R@5", "Recall@5")):
        cats = [r["category"] for r in rows if r["category"] != "ALL"]
        if metric == "R@5":
            cats = [c for c in cats if c != "abstention"]
        x = np.arange(len(cats))
        width = 0.8 / len(conds)
        fig, ax = plt.subplots(figsize=(8, 4))
        for i, c in enumerate(conds):
            vals = [next(r for r in rows if r["category"] == cat)[f"{c}_{metric}"] for cat in cats]
            ax.bar(x + i * width - 0.4 + width / 2, vals, width, label=c, color=colors[c])
        ax.set_xticks(x)
        ax.set_xticklabels(cats, rotation=15)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel(label)
        ax.set_title(f"{label} by category ({split})")
        ax.legend(frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        name = "accuracy" if metric == "acc" else "recall5"
        fig.savefig(figdir / f"{name}_by_category_{split}{os.getenv('CPE_FIG_SUFFIX', '')}.png", dpi=200)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    args = ap.parse_args()
    res = load(args.split)
    if not res:
        sys.exit("no results found")
    manual = manual_sheet(res, args.split)
    rows = table(res, manual)
    conds = [c for c in CONDS if c in res]

    md = [f"# Results ({args.split})\n"]
    any_r = next(iter(res.values()))
    model = next((r.get("model") for r in any_r.values() if r.get("model")), "?")
    md.append(f"LLM: `{model}`, k = 5 for QA. Manual grades loaded: {len(manual)}.\n")
    for metric in ["R@3", "R@5", "R@10", "acc"]:
        md.append(f"\n## {metric}\n")
        md.append("| category | " + " | ".join(conds) + " |")
        md.append("|---|" + "---|" * len(conds))
        for r in rows:
            cells = []
            for c in conds:
                v = r[f"{c}_{metric}"]
                cells.append("-" if v != v else f"{v:.2f}" + (f" (n={r[f'{c}_n']})" if metric == "acc" else ""))
            md.append(f"| {r['category']} | " + " | ".join(cells) + " |")

    if "sim_only" in res and "actr" in res:
        md.append("\n## sim_only vs actr (paired)\n")
        md.append("| metric | scope | n | sim✓ actr✗ | sim✗ actr✓ | McNemar exact p | Δ (actr − sim) | 95% bootstrap CI |")
        md.append("|---|---|---|---|---|---|---|---|")
        for metric in ("recall@5", "acc"):
            pairs_all = paired(res, manual, "sim_only", "actr", metric)
            for scope in ["ALL"] + CATS:
                pairs = [p for p in pairs_all if scope == "ALL" or p[2] == scope]
                if not pairs:
                    continue
                b, c, p = mcnemar(pairs)
                d, (lo, hi) = bootstrap_diff(pairs)
                md.append(f"| {metric} | {scope} | {len(pairs)} | {b} | {c} | {p:.3f} | {d:+.3f} | [{lo:+.3f}, {hi:+.3f}] |")

    md.append("\n## Error attribution (retrieval hit@5 × answer), answerable questions\n")
    md.append("| condition | hit & correct | hit & wrong | miss & correct | miss & wrong |")
    md.append("|---|---|---|---|---|")
    for c in conds:
        t = attribution(res, manual, c)
        md.append(f"| {c} | {t[('hit','correct')]} | {t[('hit','wrong')]} | {t[('miss','correct')]} | {t[('miss','wrong')]} |")

    if "sim_only" in res and "actr" in res:
        md.append("\n## Questions where sim_only and actr differ\n")
        md.append("| qid | category | R@5 sim→actr | correct sim→actr | sim answer | actr answer |")
        md.append("|---|---|---|---|---|---|")
        for qid, a in res["sim_only"].items():
            b = res["actr"][qid]
            ca, cb = correct(a, "sim_only", manual), correct(b, "actr", manual)
            if a["recall@5"] != b["recall@5"] or ca != cb:
                md.append(f"| {qid} | {a['category']} | {a['recall@5']}→{b['recall@5']} | {ca}→{cb} | "
                          f"{a['grade']['answer_line']} | {b['grade']['answer_line']} |")

    out = RES / f"summary_{args.split}.md"
    out.write_text("\n".join(md) + "\n", encoding="utf-8")
    figures(rows, res, args.split)
    print("\n".join(md))
    print(f"\n-> {out}, figures/*_{args.split}.png")


if __name__ == "__main__":
    main()
