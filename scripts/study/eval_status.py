"""Where the nominal evaluations stand. READ-ONLY: it deletes, writes and submits nothing. CPU, standard library only.

    python -m scripts.study.eval_status --glob '*_cnn_*_seed*'                          # the CNN runs: one line per task / model / touch code, then what is left
    python -m scripts.study.eval_status --glob '*_seed4[234]' --eval-subdir eval_500_traj --every 400 --last 4000 --list

A checkpoint is EXPECTED when its step is a multiple of `--every` (default 400) between `--every` and `--last` (default 4000): 10 per run, step 0 left out (`--with-initial` counts it).
It is DONE when `<run>/<--eval-subdir>/results/<step>.json` holds at least `--n-episodes` episodes (default 500), whether its weights are still there or were pruned. Otherwise it is
IN QUEUE (a job of logs/watch_eval_sft.jobs for it is queued or running in squeue, or an evaluation holds its lock: the lock alone does not cross compute nodes on every filesystem),
GAVE UP (no job alive and the watcher already submitted it --max-tries times: it leaves it alone, read logs/slurm/), MISSING WEIGHTS (not done, no params and no PRUNED: nothing can evaluate it)
or TODO (no job alive: a watcher submits it when it has a free slot, --max-jobs 5 by default).
Before any prune (scripts/study/prune_checkpoints.py): every run DONE, 0 IN QUEUE, 0 TODO.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
from scripts.study.prune_checkpoints import busy, find_runs, parse_run, result_complete  # noqa: E402


def submissions(path: Path) -> dict:
    """(run, step) -> (last job id, number of submissions) from the lines `<run> <step> <job id>` that scripts/watch_eval.sh appends."""
    out = {}
    try:
        for line in path.read_text().splitlines():
            parts = line.split()
            if len(parts) == 3 and parts[1].isdigit():
                key = (parts[0], int(parts[1]))
                out[key] = (parts[2], out.get(key, ("", 0))[1] + 1)
    except OSError:
        pass
    return out


def alive_jobs() -> set:
    """The ids of the jobs of the user that are queued or running (empty when squeue is not there)."""
    try:
        res = subprocess.run(["squeue", "-u", __import__("os").environ.get("USER", ""), "-h", "-o", "%i"], capture_output=True, text=True, timeout=30)
        return set(res.stdout.split())
    except (OSError, subprocess.SubprocessError):
        return set()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--glob", nargs="+", default=["*_seed*"], metavar="PATTERN", help="patterns on the run folder names (default '*_seed*'; quote them)")
    ap.add_argument("--eval-subdir", default="eval_500_traj", metavar="NAME")
    ap.add_argument("--n-episodes", type=int, default=500, metavar="N")
    ap.add_argument("--every", type=int, default=400, metavar="N")
    ap.add_argument("--last", type=int, default=4000, metavar="STEP")
    ap.add_argument("--jobs-file", default="logs/watch_eval_sft.jobs", metavar="FILE", help="what the watchers submitted (default logs/watch_eval_sft.jobs)")
    ap.add_argument("--max-tries", type=int, default=5, metavar="T", help="submissions per checkpoint after which the watcher leaves it alone (the watchers were started with 5)")
    ap.add_argument("--with-initial", action="store_true", help="also expect step 0")
    ap.add_argument("--list", action="store_true", help="one line per run that is not complete (default: only the totals per group and the runs with something left)")
    args = ap.parse_args(argv)

    steps = list(range(0 if args.with_initial else args.every, args.last + 1, args.every))
    groups = defaultdict(lambda: defaultdict(int))
    left = []
    runs = find_runs([], args.glob)
    sent, alive = submissions(Path(args.jobs_file)), alive_jobs()
    for run in sorted(runs, key=lambda p: p.name):
        info = parse_run(run.name)
        key = "other" if info is None else f"{info['task']:<11} {info['model']:<8} {info['demos']:<8} {info['code'] or 'plain':<18}"
        folder = run / args.eval_subdir
        state = {}
        for s in steps:
            if result_complete(folder, s, args.n_episodes):
                state[s] = "done"
                continue
            ck = run / "checkpoints" / str(s)
            if not (ck / "meta.json").is_file() and not (ck / "PRUNED").exists():
                state[s] = "not trained"                                    # the checkpoint does not exist (yet)
            elif (ck / "PRUNED").exists() or not (ck / "params").is_dir():
                state[s] = "missing weights"
            elif sent.get((run.name, s), ("", 0))[0] in alive or busy(folder, s):
                state[s] = "in queue"
            elif sent.get((run.name, s), ("", 0))[1] >= args.max_tries:
                state[s] = "gave up"
            else:
                state[s] = "todo"
        for v in state.values():
            groups[key][v] += 1
        groups[key]["expected"] += len(steps)
        groups[key]["runs"] += 1
        if any(v != "done" for v in state.values()):
            left.append((run.name, state))

    order = ("done", "in queue", "todo", "gave up", "missing weights", "not trained")
    print(f"{'task':<11} {'model':<8} {'demos':<8} {'touch':<18} {'runs':>4}  " + "  ".join(f"{o:>15}" for o in ("done / expected",) + order[1:]))
    total = defaultdict(int)
    for key in sorted(groups):
        g = groups[key]
        print(f"{key} {g['runs']:>4}  {str(g['done']) + ' / ' + str(g['expected']):>15}  " + "  ".join(f"{g[o]:>15}" for o in order[1:]))
        for k, v in g.items():
            total[k] += v
    print(f"{'TOTAL':<48} {total['runs']:>4}  {str(total['done']) + ' / ' + str(total['expected']):>15}  " + "  ".join(f"{total[o]:>15}" for o in order[1:]))
    if args.list or left:
        print(f"\n{len(left)} run(s) with something left:" if left else "")
        for name, state in left:
            todo = {o: [s for s, v in state.items() if v == o] for o in order[1:]}
            print(f"  {name}: " + "; ".join(f"{o} {','.join(map(str, v))}" for o, v in todo.items() if v))
    print("\nALL DONE: nothing running, nothing to submit." if total["done"] == total["expected"] and total["expected"] else
          f"\nNOT FINISHED: {total['expected'] - total['done']} checkpoint(s) without a complete evaluation.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
