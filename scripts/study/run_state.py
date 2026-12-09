"""Read-only state of the SFT runs and of their evaluations after a crash (disk quota, kill). CPU, standard library only. Deletes and writes NOTHING: it prints what to do.

    python scripts/study/run_state.py                       # every run of runs/sft/{peg_insert,nut_thread,gear_mesh}
    python scripts/study/run_state.py --glob '*_seed4[234]' # a subset (fnmatch on the run name)
    python scripts/study/run_state.py --deep                # also open every trajectory of the checkpoints being evaluated (slower)
"""
import argparse
import fnmatch
import json
import sys
import time
import zipfile
from pathlib import Path

TASKS = ("peg_insert", "nut_thread", "gear_mesh")
STEPS = 4001
N_CKPT = 21
ACTIVE_S = 900          # a run whose metrics.jsonl moved in the last 15 min is probably still running


def jload(p):
    """(object, None) or (None, reason)."""
    try:
        return json.loads(Path(p).read_text()), None
    except FileNotFoundError:
        return None, "missing"
    except Exception as e:  # truncated by a full disk, or not JSON
        return None, f"unreadable ({type(e).__name__})"


def jsonl(p):
    """(valid lines, invalid lines not at the end, last line cut)."""
    ok = bad = 0
    try:
        raw = Path(p).read_bytes()
    except FileNotFoundError:
        return 0, 0, False
    lines = raw.split(b"\n")
    cut = lines[-1] != b""            # no final newline: a line cut by a kill (the evaluation drops it itself)
    body = lines[:-1] if lines and lines[-1] == b"" else lines
    for i, l in enumerate(body):
        if not l.strip():
            continue
        try:
            json.loads(l)
            ok += 1
        except Exception:
            if i == len(body) - 1 and cut:
                continue
            bad += 1
    return ok, bad, cut


def sft_state(run, actions):
    summ, why = jload(run / "summary.json")
    ck_ok, ck_bad, pruned = [], [], 0
    cdir = run / "checkpoints"
    if cdir.is_dir():
        for d in sorted(cdir.iterdir(), key=lambda d: int(d.name) if d.name.isdigit() else -1):
            if not d.name.isdigit():
                continue
            meta, why_m = jload(d / "meta.json")
            if meta is None:
                ck_bad.append(int(d.name))
            else:
                ck_ok.append(int(d.name))
                pruned += (d / "PRUNED").exists()
    snaps = {}
    for name in ("resume", "resume.new", "resume.old"):
        d = run / name
        if d.is_dir():
            meta, why_m = jload(d / "meta.json")
            snaps[name] = meta["step"] if meta and "step" in meta else why_m
    valid = {k: v for k, v in snaps.items() if isinstance(v, int)}
    best = max(valid.items(), key=lambda kv: kv[1]) if valid else None
    ok, bad, cut = jsonl(run / "metrics.jsonl")
    mt = (run / "metrics.jsonl").stat().st_mtime if (run / "metrics.jsonl").exists() else 0
    active = time.time() - mt < ACTIVE_S
    last = max(ck_ok) if ck_ok else None
    done = bool(summ) and not summ.get("stopped", True) and last is not None and last >= STEPS - 1
    if done:
        verdict = "DONE"
    elif active:
        verdict = "ACTIVE? (metrics.jsonl moved in the last 15 min: check squeue before anything)"
    elif best:
        verdict = f"RESUME from step {best[1]} ({best[0]})"
        actions["resume"].append((run, best[1]))
    else:
        verdict = "NO SNAPSHOT: --resume impossible, restart from scratch"
        actions["restart"].append(run)
    for n, v in snaps.items():
        if not isinstance(v, int):
            actions["rm"].append((run / n, f"snapshot {v}"))
    for s in ck_bad:
        actions["rm"].append((cdir / str(s), "checkpoint without a readable meta.json (cut while writing)"))
    return dict(verdict=verdict, ckpts=len(ck_ok), pruned=pruned, bad_ckpt=ck_bad, snaps=snaps, metrics=(ok, bad, cut))


def eval_state(folder, actions, deep):
    res = folder / "results"
    complete, partial, corrupt = [], {}, []
    if res.is_dir():
        for p in sorted(res.glob("*.json")):
            obj, why = jload(p)
            if obj is None:
                corrupt.append(p.name)
                actions["rm"].append((p, f"eval summary {why}: delete it, the evaluation of that checkpoint redoes the missing episodes"))
            elif int(obj.get("n_episodes", 0)) >= 500:
                complete.append(p.stem)
            else:
                partial[p.stem] = int(obj.get("n_episodes", 0))
        for p in sorted(res.glob("*.jsonl")):
            if p.stem in complete:
                continue
            ok, bad, cut = jsonl(p)
            partial[p.stem] = ok
            if bad:
                actions["rm"].append((p, f"{bad} unreadable line(s) in the middle of the file"))
    tmp = [p for p in folder.rglob("*.tmp")] if (folder / "trajectories").is_dir() else []
    badnpz = 0
    if deep and (folder / "trajectories").is_dir():
        for step in partial:
            for p in (folder / "trajectories" / step).glob("ep_*.npz"):
                if not zipfile.is_zipfile(p):
                    badnpz += 1
                    actions["rm"].append((p, "truncated trajectory"))
    for p in tmp:
        actions["rm"].append((p, "temporary file left by a cut write"))
    return dict(complete=len(complete), partial=partial, corrupt=corrupt, tmp=len(tmp), badnpz=badnpz)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", default="*")
    ap.add_argument("--root", default="runs/sft")
    ap.add_argument("--deep", action="store_true")
    a = ap.parse_args()
    actions = {"resume": [], "restart": [], "rm": []}
    runs = [r for t in TASKS for r in sorted((Path(a.root) / t).glob("*")) if r.is_dir() and fnmatch.fnmatch(r.name, a.glob)]
    if not runs:
        sys.exit(f"no run under {a.root}/{{{','.join(TASKS)}}} matching {a.glob}")
    for run in runs:
        s = sft_state(run, actions)
        ok, bad, cut = s["metrics"]
        flags = []
        if s["bad_ckpt"]:
            flags.append(f"cut checkpoints {s['bad_ckpt']}")
        if bad or cut:
            flags.append(f"metrics.jsonl: {bad} bad line(s){', last line cut' if cut else ''}")
        print(f"\n{run.name}\n  SFT   : {s['verdict']} | checkpoints {s['ckpts']}/{N_CKPT} (pruned {s['pruned']}) | snapshots {s['snaps'] or 'none'}" + ("".join(f"\n          ! {f}" for f in flags)))
        for ev in sorted(run.glob("eval_*")):
            if not ev.is_dir():
                continue
            e = eval_state(ev, actions, a.deep)
            part = ", ".join(f"{k}:{v}/500" for k, v in sorted(e["partial"].items(), key=lambda kv: int(kv[0]) if kv[0].isdigit() else 0))
            extra = (f" | CORRUPT {e['corrupt']}" if e["corrupt"] else "") + (f" | {e['tmp']} .tmp" if e["tmp"] else "") + (f" | {e['badnpz']} bad npz" if e["badnpz"] else "")
            print(f"  EVAL  : {ev.name}: {e['complete']} complete" + (f", partial: {part}" if part else "") + extra)
    print("\n" + "=" * 100)
    print(f"{len(actions['resume'])} run(s) to RESUME, {len(actions['restart'])} to RESTART, {len(actions['rm'])} file(s)/folder(s) to remove first")
    if actions["rm"]:
        print("\n# 1. remove (cut files; nothing else is touched):")
        for p, why in actions["rm"]:
            print(f"rm -rf {p}   # {why}")
    if actions["resume"]:
        print("\n# 2. resume (the run continues from its newest complete snapshot; ~8.7 s/step on an L40S):")
        for run, step in actions["resume"]:
            print(f"sbatch jobs/job_sft_lora.sh --resume {run}   # from step {step}, about {(STEPS - step) * 8.7 / 3600:.1f} h left")
    if actions["restart"]:
        print("\n# 3. no snapshot: --resume refuses; remove the run folder and submit the experiment again (sft.py refuses an existing folder):")
        for run in actions["restart"]:
            print(f"# {run}")


if __name__ == "__main__":
    main()
