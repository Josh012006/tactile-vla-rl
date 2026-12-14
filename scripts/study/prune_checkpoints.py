"""Free the disk taken by the weights of the checkpoints that are already evaluated, and ONLY those. CPU, standard library only.

A curve of success against the step needs the EVALUATION of every checkpoint, not its weights once it is evaluated: `<run>/<eval subdir>/results/<step>.json` keeps the result and
`trajectories/<step>/` the record. The weights (`checkpoints/<step>/params`, 1.74 GiB with pi0.5 LoRA, 21 per run = 36 GiB) are needed only to evaluate again, to start an RL from that
step or to continue the training. This script deletes `params` of a checkpoint when, and only when, everything planned for it is complete, and keeps what you ask it to keep.

    python -m scripts.study.prune_checkpoints --glob 'peg_insert_pi05_lora_*_seed4[234]'                                     # LIST what it would delete (the default)
    python -m scripts.study.prune_checkpoints --glob '<runs>' --keep 4000 --keep-seed 42:1000,2000,3000 --apply             # delete
    python -m scripts.study.prune_checkpoints --run peg_insert_pi05_lora_teleop_taxels_force_seed42 --keep 2000 3000 4000 --drop-snapshot --apply

What makes a checkpoint deletable (every condition; one that fails says which, in the listing):
  - it is not in the keep list: `--keep STEPS...` for every run (default 4000), `--keep-seed SEED:STEP,STEP,...` more steps for the runs of that seed (repeatable);
  - its nominal evaluation is complete: `<run>/<--eval-subdir>/results/<step>.json` holds at least `--min-episodes` episodes (default 500, `eval_500_traj`);
  - for the runs that are evaluated under altered taxels (E1, E2, E5 on the teleop demonstrations, docs/studies/touch_experiments.md) and for the steps of that evaluation (3600, 3800, 4000):
    the seven `eval_500_<condition>` folders have the result of that step complete too (`--no-altered` leaves this out);
  - no evaluation holds it at that moment: the `locks/<step>.lock` of the evaluation folders can be taken (the same lock scripts/eval_sft.py holds while it evaluates a checkpoint);
  - its `meta.json` is there (the checkpoint is complete: a checkpoint being written is never touched).
What it deletes: the folder `params` of the checkpoint, nothing else. `meta.json` and `assets/` stay, with a file `PRUNED` that says when, so that the run still lists its checkpoints, the
curve is rebuilt from the results and an evaluation that is asked for again fails loudly (no weights) instead of silently. `--drop-snapshot` also deletes `<run>/resume/` (the optimiser state, 4.5 GiB)
of the runs whose `summary.json` says they ended (`stopped` false): after that the training cannot be continued (`--set steps=<larger>`). Without `--apply` nothing is deleted.
It never follows a link out of the run, and a name that is not a run folder of this repository is refused.
"""
from __future__ import annotations

import argparse
import fcntl
import fnmatch
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.study import touch_experiments as TE  # noqa: E402

RUN_NAME = re.compile(r"^(?P<task>peg_insert|nut_thread|gear_mesh)_(?P<model>pi05|pi0_fast)_lora_(?P<demos>teleop|scripted|noisy)(?:_(?P<code>(?:cnn_)?(?:taxels_force|taxels)|force|constant|robust|shuffled))?_seed(?P<seed>\d+)$")
GIB = 1024 ** 3


def parse_run(name: str):
    m = RUN_NAME.match(name)
    return None if m is None else m.groupdict()


def altered_conditions(info) -> Tuple[str, ...]:
    """The altered conditions a run is evaluated with (the nominal one is the `--eval-subdir`): E1, E2 and E5 on the teleop demonstrations."""
    if info is None or info["demos"] != "teleop" or info["code"] is None:
        return ()
    exp = next((e for e, x in TE.EXPERIMENTS.items() if x.code == info["code"]), None)          # the CNN runs (`cnn_taxels_force`, `cnn_taxels`, configs/experiment/sft/<task>/touch_cnn/) are no experiment of the study: no altered evaluation
    return tuple(c for c in TE.CONDITIONS if c != "clean") if exp in TE.PERTURBED_EXPERIMENTS else ()


def result_complete(folder: Path, step: int, minimum: int) -> bool:
    try:
        return int(json.loads((folder / "results" / f"{step}.json").read_text()).get("n_episodes", 0)) >= minimum
    except (OSError, ValueError, TypeError):
        return False


def busy(folder: Path, step: int) -> bool:
    """An evaluation holds the checkpoint when the lock file exists and cannot be taken (the lock is a flock, free when the process ends)."""
    lock = folder / "locks" / f"{step}.lock"
    if not lock.is_file():
        return False
    with open(lock, "rb") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return True
        fcntl.flock(handle, fcntl.LOCK_UN)
    return False


def folder_size(path: Path) -> int:
    total = 0
    for base, _dirs, files in os.walk(path, followlinks=False):
        for f in files:
            try:
                total += os.lstat(os.path.join(base, f)).st_size
            except OSError:
                pass
    return total


def kept_steps(info, keep: Iterable[int], keep_seed: Dict[int, List[int]]) -> set:
    steps = set(keep)
    if info is not None:
        steps |= set(keep_seed.get(int(info["seed"]), []))
    return steps


def plan_run(run: Path, keep: Iterable[int], keep_seed: Dict[int, List[int]], subdir: str, minimum: int, altered: bool) -> List[dict]:
    """One entry per checkpoint folder of the run: {step, action: 'delete' | 'keep' | 'skip', why, bytes}."""
    info = parse_run(run.name)
    folder = run / "checkpoints"
    if not folder.is_dir():
        return []
    keepers = kept_steps(info, keep, keep_seed)
    conditions = altered_conditions(info) if altered else ()
    out = []
    for d in sorted((x for x in folder.iterdir() if x.name.isdigit() and x.is_dir()), key=lambda x: int(x.name)):
        step = int(d.name)
        entry = {"step": step, "bytes": 0, "action": "skip", "why": ""}
        out.append(entry)
        params = d / "params"
        if step in keepers:
            entry.update(action="keep", why="in the keep list")
        elif (d / "PRUNED").exists() or not params.exists():
            entry.update(action="keep", why="already pruned")
        elif not (d / "meta.json").is_file():
            entry.update(why="meta.json missing: the checkpoint is being written")
        elif not result_complete(run / subdir, step, minimum):
            entry.update(why=f"{subdir}/results/{step}.json has fewer than {minimum} episodes (or is missing)")
        elif busy(run / subdir, step):
            entry.update(why=f"an evaluation holds {subdir}/locks/{step}.lock")
        else:
            missing = [c for c in conditions if step in TE.PERTURBED_STEPS and not result_complete(run / f"eval_500_{c}", step, minimum)]
            blocked = [c for c in conditions if step in TE.PERTURBED_STEPS and busy(run / f"eval_500_{c}", step)]
            if missing:
                entry.update(why=f"altered evaluations not complete at step {step}: {', '.join(missing)}")
            elif blocked:
                entry.update(why=f"an altered evaluation holds step {step}: {', '.join(blocked)}")
            else:
                entry.update(action="delete", why="evaluated", bytes=folder_size(params))
    return out


def find_runs(names: Iterable[str], globs: Iterable[str]) -> List[Path]:
    base = ROOT / "runs" / "sft"
    folders = [p for t in sorted(base.iterdir()) if t.is_dir() for p in sorted(t.iterdir()) if p.is_dir()] if base.is_dir() else []
    chosen: Dict[str, Path] = {}
    for n in names:
        hit = [p for p in folders if p.name == Path(n).name]
        if not hit:
            raise SystemExit(f"no run '{n}' under runs/sft/*/")
        chosen[hit[0].name] = hit[0]
    for g in globs:
        for p in folders:
            if fnmatch.fnmatchcase(p.name, g):
                chosen[p.name] = p
    return list(chosen.values())


def apply_deletion(run: Path, entries: List[dict]) -> None:
    for e in entries:
        if e["action"] != "delete":
            continue
        d = run / "checkpoints" / str(e["step"])
        params = d / "params"
        if params.is_symlink() or not params.is_dir() or Path(os.path.realpath(params)).parent != Path(os.path.realpath(d)):
            raise RuntimeError(f"{params} is not a plain folder of the checkpoint: refusing to delete it")
        (d / "PRUNED").write_text(f"params deleted {time.strftime('%Y-%m-%d %H:%M:%S')} by scripts/study/prune_checkpoints.py ({e['bytes']} bytes)\n")
        shutil.rmtree(params)


def snapshot(run: Path) -> Optional[int]:
    """The bytes of `<run>/resume/` when the run ended and the snapshot is there, else None."""
    folder = run / "resume"
    try:
        ended = json.loads((run / "summary.json").read_text()).get("stopped") is False
    except (OSError, ValueError):
        ended = False
    return folder_size(folder) if ended and folder.is_dir() and not folder.is_symlink() else None


def parse_keep_seed(items: List[str]) -> Dict[int, List[int]]:
    out: Dict[int, List[int]] = {}
    for item in items or []:
        m = re.fullmatch(r"(\d+):(\d+(?:,\d+)*)", item)
        if not m:
            raise SystemExit(f"--keep-seed expects SEED:STEP,STEP,... (e.g. 42:1000,2000,3000), got '{item}'")
        out.setdefault(int(m.group(1)), []).extend(int(s) for s in m.group(2).split(","))
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", nargs="+", default=[], metavar="NAME", help="run folder names (under runs/sft/<task>/)")
    ap.add_argument("--glob", nargs="+", default=[], metavar="PATTERN", help="shell patterns on the run folder names (quote them)")
    ap.add_argument("--keep", nargs="+", type=int, default=[4000], metavar="STEP", help="steps kept for every run (default 4000)")
    ap.add_argument("--keep-seed", action="append", default=[], metavar="SEED:STEP,STEP", help="more steps kept for the runs of that seed, e.g. 42:1000,2000,3000 (repeatable)")
    ap.add_argument("--eval-subdir", default="eval_500_traj", help="the nominal evaluation that has to be complete (default eval_500_traj)")
    ap.add_argument("--min-episodes", type=int, default=TE.EVAL_EPISODES, help=f"episodes a result must hold (default {TE.EVAL_EPISODES})")
    ap.add_argument("--no-altered", action="store_true", help="do not require the altered evaluations (E1, E2, E5 on teleop) before deleting steps 3600, 3800, 4000")
    ap.add_argument("--drop-snapshot", action="store_true", help="also delete resume/ of the runs that ended (the training can then not be continued)")
    ap.add_argument("--apply", action="store_true", help="delete (without it: only list)")
    args = ap.parse_args(argv)
    if not args.run and not args.glob:
        ap.error("give the runs: --run NAME... and/or --glob PATTERN...")
    keep_seed = parse_keep_seed(args.keep_seed)
    runs = find_runs(args.run, args.glob)
    if not runs:
        print("no run matches")
        return 0
    total_delete = total_snapshot = 0
    for run in runs:
        entries = plan_run(run, args.keep, keep_seed, args.eval_subdir, args.min_episodes, not args.no_altered)
        delete = [e for e in entries if e["action"] == "delete"]
        wait = [e for e in entries if e["action"] == "skip"]
        size = sum(e["bytes"] for e in delete)
        snap = snapshot(run) if args.drop_snapshot else None
        total_delete += size
        total_snapshot += snap or 0
        print(f"{run.name}: delete {len(delete)} ({size / GIB:.1f} GiB), keep {sum(e['action'] == 'keep' for e in entries)}, not yet {len(wait)}"
              + (f", snapshot {snap / GIB:.1f} GiB" if snap else ""))
        for e in wait:
            print(f"    step {e['step']}: waits, {e['why']}")
        if args.apply:
            apply_deletion(run, entries)
            if snap:
                shutil.rmtree(run / "resume")
    print(f"{'deleted' if args.apply else 'would delete'}: {total_delete / GIB:.1f} GiB of weights" + (f" and {total_snapshot / GIB:.1f} GiB of snapshots" if args.drop_snapshot else "")
          + f" in {len(runs)} runs" + ("" if args.apply else "  (nothing deleted: --apply deletes)"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
