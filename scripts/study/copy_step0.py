"""Copy the step-0 evaluation of the no-touch run to the touch runs (their step 0 is the same model: the touch output layer starts at zero). CPU, standard library only.

    python -m scripts.study.copy_step0                      # LIST what would be copied (every task, every *_cnn_* run)
    python -m scripts.study.copy_step0 --apply              # copy
    python -m scripts.study.copy_step0 --tasks peg_insert --glob '*_cnn_*_seed42'

For `<task>_<model>_lora_<demos>[_cnn]_<touch>_seed<N>` the source is `<task>_<model>_lora_<demos>_seed<N>` (same task, model, demonstrations: same norm stats), its
`<subdir>/results/0.jsonl` + `0.json` (+ `trajectories/0/`), copied to `<run>/<dest-subdir>/results/`. Nothing is overwritten or deleted: a destination that already has a step 0 is skipped.
"""
import argparse
import fnmatch
import re
import shutil
from pathlib import Path

TOUCH = re.compile(r"_(?:cnn_)?(?:taxels_force|taxels|force|constant|robust|shuffled|features)_seed(\d+)$")


def n_lines(p: Path) -> int:
    try:
        return sum(1 for line in p.read_text().splitlines() if line.strip())
    except OSError:
        return 0


def copy_step0(runs_root, tasks, glob="*_cnn_*_seed*", dest_subdir="eval_500_traj", source_subdirs=("eval_500_traj", "eval_500"), min_episodes=500, apply=False, say=print) -> dict:
    """The loop of the command line, callable: returns the counts {"copy", "have", "no source", "partial dest"} and prints (with `say`) one line per run that is not already done."""
    root, count = Path(runs_root), {"copy": 0, "have": 0, "no source": 0, "partial dest": 0}
    for task in tasks:
        for run in sorted(p for p in (root / task).glob("*") if p.is_dir() and fnmatch.fnmatch(p.name, glob)):
            m = TOUCH.search(run.name)
            if not m:
                continue
            base = root / task / (run.name[:m.start()] + f"_seed{m.group(1)}")
            dest = run / dest_subdir
            if (dest / "results" / "0.json").exists() and n_lines(dest / "results" / "0.jsonl") >= min_episodes:
                count["have"] += 1
                continue
            if (dest / "results" / "0.jsonl").exists() or (dest / "results" / "0.json").exists():
                say(f"SKIP  {run.name}: a partial step 0 is already there ({dest}/results), not touched")
                count["partial dest"] += 1
                continue
            src = next((base / s for s in source_subdirs
                        if (base / s / "results" / "0.json").exists() and n_lines(base / s / "results" / "0.jsonl") >= min_episodes), None)
            if src is None:
                say(f"NONE  {run.name}: no complete step 0 on {base.name} ({'/'.join(source_subdirs)})")
                count["no source"] += 1
                continue
            traj = (src / "trajectories" / "0").is_dir()
            say(f"COPY  {src} -> {dest}   (step 0 + {'trajectories' if traj else 'NO trajectories at the source'})")
            count["copy"] += 1
            if apply:
                (dest / "results").mkdir(parents=True, exist_ok=True)
                for name in ("0.jsonl", "0.json"):
                    shutil.copy2(src / "results" / name, dest / "results" / name)
                if traj and not (dest / "trajectories" / "0").exists():
                    (dest / "trajectories").mkdir(parents=True, exist_ok=True)
                    shutil.copytree(src / "trajectories" / "0", dest / "trajectories" / "0")
    return count


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", default="runs/sft")
    ap.add_argument("--tasks", nargs="+", default=["peg_insert", "nut_thread", "gear_mesh", "whiteboard_wipe"])
    ap.add_argument("--glob", default="*_cnn_*_seed*", help="touch runs to fill (default the CNN runs; '*_seed*' = every touch run, MLP, CNN and features)")
    ap.add_argument("--dest-subdir", default="eval_500_traj")
    ap.add_argument("--source-subdirs", nargs="+", default=["eval_500_traj", "eval_500"], help="tried in this order on the no-touch run")
    ap.add_argument("--min-episodes", type=int, default=500)
    ap.add_argument("--apply", action="store_true", help="copy (default: only list)")
    args = ap.parse_args()
    count = copy_step0(args.runs_root, args.tasks, args.glob, args.dest_subdir, args.source_subdirs, args.min_episodes, args.apply)
    print(f"\n{'copied' if args.apply else 'to copy'}: {count['copy']} | already there: {count['have']} | partial destination: {count['partial dest']} | no source: {count['no source']}")


if __name__ == "__main__":
    main()
