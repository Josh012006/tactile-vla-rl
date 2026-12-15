"""Delete `params` of the checkpoints that are OFF the evaluation grid (steps that are not a multiple of --grid, default 400) of FINISHED runs. CPU, standard library only.

Those checkpoints (200, 600, 1000, ...) are never evaluated in the touch study (grid 0, 400, ..., 4000), so scripts.study.prune_checkpoints keeps them ("waits"). This does what it cannot:

    python -m scripts.study.prune_offgrid --glob '*_lora_teleop_taxels_force_seed*' ...            # LIST (default)
    python -m scripts.study.prune_offgrid --glob '<runs>' --apply                                   # delete

What it deletes: the folder `params` of the checkpoint, and nothing else (`meta.json`, `assets/`, results, trajectories stay); a file PRUNED says when, as scripts.study.prune_checkpoints does.
A checkpoint is deleted only when: its step is not a multiple of --grid; it has `params` and `meta.json` and no PRUNED; the run FINISHED (summary.json with stopped false: a run being trained is never touched);
no evaluation holds it (the locks/<step>.lock of the run's eval_* folders can be taken). Grid steps are never touched. It never follows a link out of the run.
"""
import argparse
import fnmatch
import os
import shutil
import sys
import time
import json
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
from scripts.study.prune_checkpoints import GIB, busy, folder_size, parse_run  # noqa: E402


def finished(run: Path) -> bool:
    try:
        return json.loads((run / "summary.json").read_text()).get("stopped") is False
    except (OSError, ValueError):
        return False


def held(run: Path, step: int) -> bool:
    return any(busy(d, step) for d in sorted(run.glob("eval_*")) if d.is_dir())


def plan(run: Path, grid: int) -> list:
    out = []
    folder = run / "checkpoints"
    for d in sorted((x for x in folder.iterdir() if x.name.isdigit() and x.is_dir()), key=lambda x: int(x.name)):
        step = int(d.name)
        params = d / "params"
        if step % grid == 0 or (d / "PRUNED").exists() or not params.exists() or not (d / "meta.json").is_file():
            continue
        if held(run, step):
            print(f"    step {step}: an evaluation holds it, left")
            continue
        out.append((step, d, folder_size(params)))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--glob", nargs="+", required=True, metavar="PATTERN", help="shell patterns on the run folder names (quote them)")
    ap.add_argument("--runs-root", default="runs/sft", metavar="DIR", help="folder with one folder per task, each holding the runs (default runs/sft)")
    ap.add_argument("--grid", type=int, default=400, metavar="N", help="steps that are a multiple of N are never touched (default 400)")
    ap.add_argument("--apply", action="store_true", help="delete (without it: only list)")
    args = ap.parse_args()
    base = Path(args.runs_root)
    runs = [p for t in sorted(base.iterdir()) if t.is_dir() for p in sorted(t.iterdir())
            if p.is_dir() and parse_run(p.name) is not None and any(fnmatch.fnmatchcase(p.name, g) for g in args.glob)]
    if not runs:
        print("no run matches")
        return 0
    total = count = 0
    for run in runs:
        if not finished(run):
            print(f"{run.name}: not finished (no summary.json or stopped): left")
            continue
        entries = plan(run, args.grid)
        size = sum(e[2] for e in entries)
        total, count = total + size, count + len(entries)
        print(f"{run.name}: delete {len(entries)} off-grid ({size / GIB:.1f} GiB)")
        if args.apply:
            for step, d, nbytes in entries:
                params = d / "params"
                if params.is_symlink() or not params.is_dir() or Path(os.path.realpath(params)).parent != Path(os.path.realpath(d)):
                    raise RuntimeError(f"{params} is not a plain folder of the checkpoint: refusing to delete it")
                shutil.rmtree(params)                                                         # first: the disk may be full, and then the marker could not be written
                try:
                    (d / "PRUNED").write_text(f"params deleted {time.strftime('%Y-%m-%d %H:%M:%S')} by scripts/study/prune_offgrid.py, off the grid of {args.grid} ({nbytes} bytes)\n")
                except OSError as error:
                    print(f"    step {d.name}: params deleted, PRUNED not written ({error})")
    print(f"{'deleted' if args.apply else 'would delete'}: {count} checkpoints, {total / GIB:.1f} GiB in {len(runs)} runs" + ("" if args.apply else "  (nothing deleted: --apply deletes)"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
