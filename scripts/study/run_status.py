"""State of SFT runs after an interruption (disk quota, time limit, crash). READ-ONLY: it deletes and writes nothing. CPU, standard library only.

    python -m scripts.study.run_status --glob '*_cnn_*_seed*'            # one line per run, then what is wrong with which run

One line per run: its state, the step it reached, the resume snapshot it can continue from, its checkpoints, its size. Then, for the runs that need a look:
  - state: `done` (summary.json, stopped false), `stopped` (a SIGTERM ended it cleanly: --resume), `no summary` (crashed, killed, or still running: the age of metrics.jsonl says which);
  - snapshot: the newest COMPLETE one among resume/, resume.new/, resume.old/ (meta.json is written last), as scripts.sft --resume reads it; `NONE` = the run cannot be continued;
  - LOST grid steps: multiples of --grid up to the snapshot step that have no complete checkpoint (meta.json + params, or PRUNED). A resumed run does NOT train these steps again and,
    at the snapshot step itself, src/algos/sft.py `due()` (`it > start_step`) does not save it either: those checkpoints would stay missing;
  - partial checkpoints (a folder without meta.json: the write was cut) and leftover resume.new / resume.old (a snapshot cut or not cleaned): wasted disk, safe to delete, a resume rewrites them.
"""
import argparse
import fnmatch
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
from scripts.study.prune_checkpoints import GIB, folder_size, parse_run  # noqa: E402


def read_json(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def snapshots(run: Path) -> dict:
    """name -> step of the snapshot (None: the folder is there without a meta.json, i.e. cut)."""
    out = {}
    for name in ("resume", "resume.new", "resume.old"):
        if (run / name).is_dir():
            meta = read_json(run / name / "meta.json")
            out[name] = None if meta is None else int(meta["step"])
    return out


def checkpoints(run: Path) -> dict:
    """step -> 'ok' (meta.json and params), 'pruned' (PRUNED), 'partial' (no meta.json)."""
    out = {}
    folder = run / "checkpoints"
    if folder.is_dir():
        for d in folder.iterdir():
            if d.name.isdigit() and d.is_dir():
                out[int(d.name)] = "pruned" if (d / "PRUNED").exists() else "ok" if (d / "meta.json").is_file() and (d / "params").is_dir() else "partial"
    return out


def last_events(run: Path) -> tuple:
    """(last step logged, last error text after the last resume or None, seconds since metrics.jsonl was written)."""
    path = run / "metrics.jsonl"
    step, error = None, None
    try:
        for line in path.read_text().splitlines():
            try:
                e = json.loads(line)
            except ValueError:
                continue
            if e.get("event") == "resume":
                error = None
            if e.get("event") == "error":
                error = str(e.get("error", ""))[:90]
            if isinstance(e.get("step"), int):
                step = e["step"]
        return step, error, time.time() - path.stat().st_mtime
    except OSError:
        return step, error, None


def compact(steps) -> str:
    return ",".join(str(s) for s in sorted(steps)) or "-"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--glob", nargs="+", required=True, metavar="PATTERN", help="shell patterns on the run folder names (quote them)")
    ap.add_argument("--runs-root", default="runs/sft", metavar="DIR", help="folder with one folder per task, each holding the runs (default runs/sft)")
    ap.add_argument("--grid", type=int, default=400, metavar="N", help="the evaluation grid: its steps must exist up to the snapshot (default 400)")
    args = ap.parse_args()
    base = Path(args.runs_root)
    runs = [p for t in sorted(base.iterdir()) if t.is_dir() for p in sorted(t.iterdir())
            if p.is_dir() and parse_run(p.name) is not None and any(fnmatch.fnmatchcase(p.name, g) for g in args.glob)]
    if not runs:
        print("no run matches")
        return 0
    problems, waste_total, counts = [], 0, {}
    for run in runs:
        summary = read_json(run / "summary.json")
        config = read_json(run / "config.json") or {}
        target = (config.get("sft") or {}).get("steps")
        state = "no summary" if summary is None else ("stopped" if summary.get("stopped") else "done")
        snaps = snapshots(run)
        complete = {n: s for n, s in snaps.items() if s is not None}
        snap_step = max(complete.values()) if complete else None
        cks = checkpoints(run)
        step, error, age = last_events(run)
        size = folder_size(run)
        notes = []
        if state != "done":
            if snap_step is None:
                notes.append("NO SNAPSHOT: cannot be resumed")
            else:
                lost = [g for g in range(args.grid, snap_step + 1, args.grid) if cks.get(g) not in ("ok", "pruned")]
                if lost:
                    notes.append(f"LOST grid steps (not retrained by a resume): {compact(lost)}")
        partial = [s for s, k in cks.items() if k == "partial"]
        leftovers = [n for n in ("resume.new", "resume.old") if n in snaps]
        waste = sum(folder_size(run / "checkpoints" / str(s)) for s in partial) + sum(folder_size(run / n) for n in leftovers)
        waste_total += waste
        if partial:
            notes.append(f"partial checkpoints {compact(partial)}")
        if leftovers:
            notes.append(f"leftover {', '.join(leftovers)}" + (" (cut)" if any(snaps[n] is None for n in leftovers) else ""))
        if error and state != "done":
            notes.append(f"error: {error}")
        verdict = "OK" if not any(n.startswith(("NO SNAPSHOT", "LOST")) for n in notes) else "PROBLEM"
        key = "done" if state == "done" else (verdict if state != "no summary" else f"interrupted/{verdict}")
        counts[key] = counts.get(key, 0) + 1
        age_text = "" if age is None else (f", metrics {age / 60:.0f} min old" if age < 6 * 3600 else "")
        ok_steps = [s for s, k in cks.items() if k in ("ok", "pruned")]
        print(f"{run.name}: {state}{age_text}, step {step}/{target}, snapshot {snap_step if snap_step is not None else 'NONE'}, "
              f"{len(ok_steps)} checkpoints (last {max(ok_steps) if ok_steps else '-'}), {size / GIB:.1f} GiB")
        for n in notes:
            print(f"    {n}")
        if notes:
            problems.append(run.name)
    print(f"\n{len(runs)} runs: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())) + f"; wasted disk (partial checkpoints, leftover snapshots): {waste_total / GIB:.1f} GiB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
