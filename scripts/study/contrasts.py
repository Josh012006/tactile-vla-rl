"""Confirmatory contrasts between demonstration types of one or more tasks (docs/studies/q1_demo_properties.md, section 5). CPU, numpy only.

    python -m scripts.study.contrasts --runs-csv reports/study_q1/peg_insert/runs.csv --out reports/study_q1/peg_insert

Reads the `runs.csv` written by scripts.study.runs_table (one row per run: primary outcome over the checkpoints of the window) and writes in --out:
    contrasts.csv   one row per view (pooled over the models, then each model) and contrast: estimate, SE, df, t, exact two-sided p, Holm p, 95 % CI, interaction F and p
    contrasts.md    the same as a table
The two confirmatory contrasts are noisy - scripted and teleop - scripted, read on the pooled estimate (model as a factor, interaction reported) with the Holm correction; per-model rows are
secondary; teleop - noisy is exploratory. The model is the two-way model with interaction, one residual variance for all the cells (see src/analysis/contrasts.py).
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import List, Optional

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.analysis import contrasts as C  # noqa: E402


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-csv", required=True, metavar="FILE", help="runs.csv written by scripts.study.runs_table")
    ap.add_argument("--out", required=True, metavar="DIR", help="folder where contrasts.csv and contrasts.md are written (created if needed)")
    ap.add_argument("--task", metavar="NAME", help="only this task (default: every task of the file, analysed separately)")
    args = ap.parse_args(argv)

    path = Path(args.runs_csv) if Path(args.runs_csv).is_absolute() else ROOT / args.runs_csv
    out = Path(args.out) if Path(args.out).is_absolute() else ROOT / args.out
    with open(path) as f:
        runs = list(csv.DictReader(f))
    tasks = [args.task] if args.task else sorted({r["task"] for r in runs})
    all_rows, text = [], ""
    for task in tasks:
        try:
            rows, info = C.analyse(runs, task)
        except ValueError as e:
            print(f"{task}: {e}")
            continue
        all_rows += rows
        text += C.contrasts_markdown(rows, info, task) + "\n"
    if not all_rows:
        raise SystemExit(f"no contrast computed from {path}")
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "contrasts.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(C.COLUMNS)
        for r in all_rows:
            w.writerow(["" if r.get(c) is None else (round(r[c], 6) if isinstance(r.get(c), float) else r.get(c)) for c in C.COLUMNS])
    (out / "contrasts.md").write_text(text)
    print(text)
    print(f"files in {out}: contrasts.csv contrasts.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
