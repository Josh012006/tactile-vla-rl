"""Guard for the SFT jobs of the long campaigns: resumes the SFT runs that Slurm preempted and re-attaches their evaluations. Runs as a small CPU job (or once by hand). Standard library only.

    python -m scripts.study.sft_guard --min-job 12357000 --once --dry-run        # LIST what it would do
    python -m scripts.study.sft_guard --min-job 12357000                         # loop: every --every seconds, for --max-minutes

Why. jobs/job_sft_lora.sh is `--no-requeue` and runs on a partition where Slurm may take the GPU back (job state PREEMPTED). A preempted SFT gets a SIGTERM, writes its resume snapshot and stops
cleanly ("stopped at step N ... continue with: --resume <run>"), but nothing restarts it, and its evaluations (`--dependency=afterok:<SFT job>`) wait for a job that will never be COMPLETED.
Slurm copies a batch script when the job is submitted, so changing jobs/job_sft_lora.sh does not reach the jobs already in the queue: this guard works from outside.

What it does, for every job named `sft_lora` with an id >= --min-job, in a state that stopped it without finishing (PREEMPTED, NODE_FAIL, TIMEOUT) and whose log (logs/slurm/sft_lora_<id>.out)
holds the line `continue with: --resume <run>`:
  1. skips it when the run is finished (summary.json with `"stopped": false`) or when a job that resumes the same run is already queued, running or done (a resume you submitted by hand): the
     evaluations are then pointed at that job;
  2. otherwise submits `sbatch --parsable --time=<the old job's> jobs/job_sft_lora.sh --resume <run>` (the same command as the cut job, `--resume` in place of `--experiment`);
  3. points the evaluations of the cut job at the new one: a PENDING job whose dependency is `afterok:<old>` gets `scontrol update ... Dependency=afterok:<new>`; a job of that dependency that
     Slurm cancelled is submitted again with the new id (its command line is read from sacct's SubmitLine).
A resumed job that is preempted in its turn is just another `sft_lora` job in a stopped state: the next pass handles it. What it has handled is kept in logs/guard/handled.json (never done twice).
It never cancels or deletes anything, and never touches a job that was cancelled on purpose (state CANCELLED).

Run it as a job (the login nodes are closed for days): see the command in docs/studies/ or the one the assistant gave; `--respawn-cmd` is run when --max-minutes is over, to start the next guard.
"""
from __future__ import annotations

import argparse
import getpass
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[2]
RESUMABLE_STATES = ("PREEMPTED", "NODE_FAIL", "TIMEOUT")
LIVE_STATES = ("PENDING", "RUNNING", "COMPLETED")
RESUME_RE = re.compile(r"continue with: --resume (\S+)")
SFT_JOB, EVAL_JOB = "sft_lora", "eval_sft"
DEFAULT_TIME = "14:00:00"


def sh(cmd: str) -> str:
    """Runs a command in a shell, returns its stdout ('' when it fails)."""
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, cwd=ROOT)
    if r.returncode != 0:
        print(f"  ! `{cmd[:140]}` failed: {r.stderr.strip()[:300]}", flush=True)
        return ""
    return r.stdout


def parse_sacct(text: str) -> List[dict]:
    """Rows of `sacct -X -n -P --format=JobID,JobName,State,SubmitLine` (SubmitLine may hold `|`: it is the rest of the line)."""
    rows = []
    for line in text.splitlines():
        parts = line.split("|", 3)
        if len(parts) == 4 and parts[0].isdigit():
            rows.append({"id": int(parts[0]), "name": parts[1], "state": parts[2].split()[0], "submit": parts[3]})
    return rows


def parse_pending(text: str) -> List[dict]:
    """Rows of `squeue -t PD -h -o "%i|%E"`: the job id and its dependency string."""
    out = []
    for line in text.splitlines():
        parts = line.split("|", 1)
        if len(parts) == 2 and parts[0].strip().isdigit():
            out.append({"id": int(parts[0]), "dependency": parts[1].strip()})
    return out


def norm_run(path: str) -> str:
    return Path(path.strip().rstrip("/")).name


def run_finished(run: str, root: Path) -> bool:
    """True when the run's summary.json says it ended without being stopped."""
    try:
        return json.loads((root / run / "summary.json").read_text()).get("stopped") is False
    except (OSError, ValueError):
        return False


def swap_dependency(dep: str, old: int, new: int) -> str:
    """`afterok:12(failed),afterok:9` -> `afterok:<new>,afterok:9`: the old id replaced, Slurm's annotations dropped."""
    clean = re.sub(r"\([^)]*\)", "", dep)
    return re.sub(rf"(?<=:){old}\b", str(new), clean)


class Guard:
    def __init__(self, min_job: int, user: str, dry_run: bool, state_file: Path, root: Path = ROOT, run: Callable[[str], str] = sh, say: Callable[[str], None] = print):
        self.min_job, self.user, self.dry, self.root, self.run, self.say = min_job, user, dry_run, root, run, say
        self.state_file = state_file
        try:
            self.handled: Dict[str, dict] = json.loads(state_file.read_text())
        except (OSError, ValueError):
            self.handled = {}

    def save(self) -> None:
        if not self.dry:
            self.state_file.parent.mkdir(parents=True, exist_ok=True)
            self.state_file.write_text(json.dumps(self.handled, indent=1))

    def log_of(self, job: int) -> Optional[str]:
        """The run named by the `continue with: --resume` line of the job's log (the last one), None when the job wrote none."""
        try:
            hits = RESUME_RE.findall((self.root / "logs" / "slurm" / f"{SFT_JOB}_{job}.out").read_text(errors="replace"))
        except OSError:
            return None
        return hits[-1] if hits else None

    def submit(self, cmd: str) -> Optional[int]:
        self.say(f"  $ {cmd}")
        if self.dry:
            return -1
        out = self.run(cmd).strip().split(";")[0]
        return int(out) if out.isdigit() else None

    def point_evals(self, rows: List[dict], pending: List[dict], old: int, new: int) -> None:
        for p in pending:
            if re.search(rf"afterok:{old}\b", p["dependency"]):
                dep = swap_dependency(p["dependency"], old, new)
                self.say(f"  evaluation {p['id']} (pending): dependency -> {dep}")
                if not self.dry:
                    self.run(f"scontrol update JobId={p['id']} Dependency={dep}")
        pending_ids = {p["id"] for p in pending}
        for r in rows:
            if r["name"] == EVAL_JOB and r["id"] not in pending_ids and r["state"].startswith("CANCELLED") and re.search(rf"afterok:{old}\b", r["submit"]):
                key = f"eval:{r['id']}"
                if key in self.handled:
                    continue
                cmd = re.sub(rf"afterok:{old}\b", f"afterok:{new}", r["submit"])
                self.say(f"  evaluation {r['id']} was cancelled: submitted again")
                self.submit(cmd)
                self.handled[key] = {"new_dependency": new}

    def sweep(self) -> int:
        """One pass; returns the number of SFT jobs handled."""
        since = "now-5days"
        rows = parse_sacct(self.run(f"sacct -u {self.user} -S {since} -X -n -P --format=JobID,JobName,State,SubmitLine%600"))
        pending = parse_pending(self.run(f'squeue -u {self.user} -h -t PD -o "%i|%E"'))
        count = 0
        for r in rows:
            if r["name"] != SFT_JOB or r["id"] < self.min_job or str(r["id"]) in self.handled:
                continue
            if r["state"] not in RESUMABLE_STATES:
                continue
            run = self.log_of(r["id"])
            if run is None:
                self.say(f"job {r['id']} ({r['state']}): no `continue with: --resume` line in its log, left alone")
                self.handled[str(r["id"])] = {"note": "no snapshot line"}
                continue
            self.say(f"job {r['id']} ({r['state']}) stopped {run}")
            count += 1
            if run_finished(run, self.root):
                self.say("  the run is finished: nothing to resume")
                self.handled[str(r["id"])] = {"run": run, "note": "finished"}
                continue
            twin = next((o for o in rows if o["name"] == SFT_JOB and o["id"] > r["id"] and o["state"] in LIVE_STATES
                         and norm_run(run) in [norm_run(x) for x in re.findall(r"--resume (\S+)", o["submit"])]), None)
            if twin:
                new = twin["id"]
                self.say(f"  already resumed by job {new} ({twin['state']})")
            else:
                limit = re.search(r"--time=(\S+)", r["submit"])
                new = self.submit(f"sbatch --parsable --time={limit.group(1) if limit else DEFAULT_TIME} jobs/job_sft_lora.sh --resume {run}")
                if new is None:
                    self.say("  sbatch failed: will try again at the next pass")
                    continue
            if new != -1:
                self.point_evals(rows, pending, r["id"], new)
            else:
                self.point_evals(rows, pending, r["id"], r["id"] + 1)          # dry run: shows the dependency swap with a placeholder id
            self.handled[str(r["id"])] = {"run": run, "resumed_by": new}
            self.save()
        self.save()
        return count


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--min-job", type=int, required=True, help="only SFT jobs with an id from this one on (the first job of the campaign): older ones are left alone")
    ap.add_argument("--user", default=os.environ.get("USER") or getpass.getuser())
    ap.add_argument("--every", type=int, default=300, help="seconds between two passes (default 300)")
    ap.add_argument("--max-minutes", type=float, default=0, help="stop after this long (0 = one pass)")
    ap.add_argument("--once", action="store_true", help="one pass and exit")
    ap.add_argument("--dry-run", action="store_true", help="print what it would do; submit and change nothing")
    ap.add_argument("--state-file", default="logs/guard/handled.json")
    ap.add_argument("--respawn-cmd", help="shell command run when --max-minutes is over (it submits the next guard)")
    args = ap.parse_args(argv)

    guard = Guard(args.min_job, args.user, args.dry_run, ROOT / args.state_file)
    end = time.time() + 60 * args.max_minutes
    print(f"sft_guard: user {args.user}, SFT jobs >= {args.min_job}, every {args.every}s{' (dry run)' if args.dry_run else ''}", flush=True)
    while True:
        print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] pass", flush=True)
        guard.sweep()
        if args.once or args.max_minutes <= 0 or time.time() + args.every >= end:
            break
        time.sleep(args.every)
    if args.respawn_cmd and not args.once:
        print(f"respawn: {args.respawn_cmd}", flush=True)
        if not args.dry_run:
            subprocess.run(args.respawn_cmd, shell=True, cwd=ROOT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
