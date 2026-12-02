"""Run-level results table of the SFT evaluations of one task (docs/studies/q1_demo_properties.md, section 5). CPU, numpy only: JSON in, CSV and Markdown out.

    python -m scripts.study.runs_table --runs-root runs/sft/peg_insert --eval-subdir eval_500_traj --out reports/study_q1/peg_insert
    python -m scripts.study.runs_table --runs-root runs/sft/gear_mesh --eval-subdir eval_500 --out reports/study_q1/gear_mesh --window 2000 4000 --episodes

Reads `<runs-root>/<task>_<model>_<lora|full>_<demos>_seed<N>/<eval-subdir>/results/<step>.json` (complete results with at least --n-episodes episodes; more are cut to the first n) and writes in --out:
    checkpoints.csv   one row per run and checkpoint: n, successes, success rate, binomial SE, Wilson 95 % interval (percent)
    runs.csv          one row per run: the primary outcome (mean over the checkpoints of --window) and the spread of those checkpoints
    cells.csv         one row per configuration: mean of the runs, SD between runs, SE and 95 % half-width of the mean, smallest and largest run
    table.md          the cells as a table (rows: task and model; columns: demonstration types)
    episodes.csv      with --episodes: one row per run, checkpoint and episode (episode, seed, success, steps, start_sha), the input of the rollout-level analyses
It prints the incomplete runs, the table, and the between-run SD pooled over the cells with the smallest difference between two demonstration types it lets a t test detect (3 and 6 runs per type).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.analysis import results as R  # noqa: E402


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, metavar="DIR", help="folder where the files are written (created if needed)")
    ap.add_argument("--runs-root", default="runs/sft/peg_insert", metavar="DIR", help="folder that holds the run folders (default runs/sft/peg_insert)")
    ap.add_argument("--glob", nargs="+", default=["*_seed*"], metavar="PATTERN", help="patterns on the run folder names (default '*_seed*'; quote them)")
    ap.add_argument("--seeds", type=int, nargs="+", metavar="N", help="only these training seeds (default: all)")
    ap.add_argument("--eval-subdir", default="eval_500", metavar="NAME", help="evaluation folder of each run (default eval_500)")
    ap.add_argument("--n-episodes", type=int, default=500, metavar="N", help="episodes per checkpoint (default 500): results with fewer are ignored, with more are cut to the first N")
    ap.add_argument("--window", type=int, nargs=2, default=list(R.DEFAULT_WINDOW), metavar=("FIRST", "LAST"), help="checkpoints of the primary outcome (default 2000 4000)")
    ap.add_argument("--episodes", action="store_true", help="also write episodes.csv (one row per episode: large)")
    args = ap.parse_args(argv)

    runs_root = Path(args.runs_root) if Path(args.runs_root).is_absolute() else ROOT / args.runs_root
    out = Path(args.out) if Path(args.out).is_absolute() else ROOT / args.out
    window = (int(args.window[0]), int(args.window[1]))
    runs, skipped = R.find_runs(runs_root, args.glob, args.seeds)
    if not runs:
        raise SystemExit(f"no run folder matching {args.glob} in {runs_root}")
    if skipped:
        print(f"skipped (name does not follow <task>_<model>_<lora|full>_<demos>_seed<N>): {', '.join(skipped)}")

    episodes: Optional[List[dict]] = [] if args.episodes else None
    rows_by_run, checkpoint_rows = {}, []
    for run in runs:
        results, incomplete = R.load_checkpoints(run.path, args.eval_subdir, args.n_episodes, episodes)
        rows = R.checkpoint_rows(run, results)
        rows_by_run[run.name] = rows
        checkpoint_rows += rows
        if incomplete:
            print(f"{run.name}: result(s) with fewer than {args.n_episodes} episodes or unreadable, ignored: steps {incomplete}")
    if not checkpoint_rows:
        raise SystemExit(f"no complete result in {args.eval_subdir}/results of the {len(runs)} run(s)")

    run_rows = R.run_rows(runs, rows_by_run, window)
    cells = R.cell_rows(run_rows)
    for r in run_rows:
        if not r["complete"]:
            print(f"{r['run']}: {r['n_checkpoints']} of the {r['n_expected']} checkpoints of the window {r['window']}: no primary outcome")

    R.write_csv(out / "checkpoints.csv", R.CHECKPOINT_COLUMNS, checkpoint_rows)
    R.write_csv(out / "runs.csv", R.RUN_COLUMNS, run_rows)
    R.write_csv(out / "cells.csv", R.CELL_COLUMNS, cells)
    table = R.cells_markdown(cells, window)
    (out / "table.md").write_text(table)
    if episodes is not None:
        R.write_csv(out / "episodes.csv", R.EPISODE_COLUMNS, episodes)

    print(f"\n{len(runs)} run(s), {len(checkpoint_rows)} checkpoint result(s), window {window[0]}-{window[1]}\n")
    print(table)
    sd = R.pooled_sd(cells)
    if sd is None:
        print("between-run SD: needs at least 2 complete runs in a cell")
    else:
        print(f"between-run SD pooled over the cells: {sd:.2f} points. Smallest difference between two demonstration types detected with 80 % power (two-sided t test, 5 % level): "
              f"{R.mde_points(sd, 3):.1f} points with 3 runs per type, {R.mde_points(sd, 6):.1f} with 6 (two models pooled)")
    print(f"files in {out}: checkpoints.csv runs.csv cells.csv table.md" + (" episodes.csv" if episodes is not None else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
