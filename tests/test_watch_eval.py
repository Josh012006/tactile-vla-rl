"""scripts/watch_eval.sh with a fake sbatch and a fake squeue: which jobs it submits, and how they are placed (chained by --dependency, or not), on CPU, without Slurm."""
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "watch_eval.sh"
pytestmark = pytest.mark.skipif(shutil.which("bash") is None or shutil.which("python3") is None, reason="needs bash and python3")

SBATCH = """#!/bin/bash
# fake sbatch: one line per call in $FAKE/sbatch.log, ids 1001, 1002, ...
n=$(( $(cat "$FAKE/counter" 2>/dev/null || echo 1000) + 1 )); echo "$n" > "$FAKE/counter"
echo "$n $*" >> "$FAKE/sbatch.log"
echo "Submitted batch job $n"
"""
SQUEUE = """#!/bin/bash
# fake squeue: `-j ID` answers ID while it is not in $FAKE/dead; the listing of the user's jobs is empty
while [ $# -gt 0 ]; do case "$1" in -j) id="$2"; shift ;; esac; shift; done
[ -n "${id:-}" ] || exit 0
grep -qx "$id" "$FAKE/dead" 2>/dev/null || echo "$id"
"""


def make_run(root: Path, name: str, steps=(200, 400)):
    run = root / "runs" / "sft" / "peg_insert" / name
    run.mkdir(parents=True)
    (run / "config.json").write_text(json.dumps({"model_name": "pi05"}))
    for s in steps:
        (run / "checkpoints" / str(s)).mkdir(parents=True)
        (run / "checkpoints" / str(s) / "meta.json").write_text("{}")
    return run


@pytest.fixture
def repo(tmp_path):
    (tmp_path / "scripts").mkdir()
    shutil.copy(SCRIPT, tmp_path / "scripts" / "watch_eval.sh")
    (tmp_path / "jobs").mkdir()
    for job in ("job_eval_sft.sh", "job_eval_rl.sh"):
        (tmp_path / "jobs" / job).write_text("#!/bin/bash\n")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, body in (("sbatch", SBATCH), ("squeue", SQUEUE)):
        (bin_dir / name).write_text(body)
        (bin_dir / name).chmod(0o755)
    (tmp_path / "fake").mkdir()
    make_run(tmp_path, "run_a")
    make_run(tmp_path, "run_b")
    return tmp_path


def watch(repo: Path, *args: str):
    env = {**os.environ, "PATH": f"{repo / 'bin'}:{os.environ['PATH']}", "FAKE": str(repo / "fake"), "USER": "tester"}
    return subprocess.run(["bash", str(repo / "scripts" / "watch_eval.sh"), "sft", "--once", "--pause", "0", "--max-jobs", "50", *args], cwd=repo, env=env, capture_output=True, text=True, timeout=120)


def submitted(repo: Path):
    path = repo / "fake" / "sbatch.log"
    return path.read_text().splitlines() if path.exists() else []


def of_run(calls, name):
    """The calls on run `name` (its folder is the argument of --run, followed by the next option)."""
    return [c for c in calls if f"/{name} --steps" in c]


def test_by_default_the_jobs_of_a_run_are_chained(repo):
    out = watch(repo, "--glob", "run_a", "--n-episodes", "10")
    assert out.returncode == 0, out.stderr
    calls = submitted(repo)
    assert len(calls) == 3                                                           # step 0, 200, 400
    assert "--dependency" not in calls[0]
    assert "--dependency=afterany:1001" in calls[1] and "--dependency=afterany:1002" in calls[2]


def test_without_dependency_every_checkpoint_of_a_run_is_submitted_alone(repo):
    out = watch(repo, "--glob", "run_a", "--n-episodes", "10", "--no-dependency")
    assert out.returncode == 0, out.stderr
    calls = submitted(repo)
    assert len(calls) == 3 and not any("--dependency" in c for c in calls)
    assert [c.split("--steps ")[1].split()[0] for c in calls] == ["0", "200", "400"]
    assert "NO dependency" in (repo / "logs" / "watch_eval_sft.log").read_text()
    assert [ln.split()[:2] for ln in (repo / "logs" / "watch_eval_sft.jobs").read_text().splitlines()] == [["run_a", "0"], ["run_a", "200"], ["run_a", "400"]]


def test_a_checkpoint_whose_job_is_alive_is_not_submitted_again(repo):
    watch(repo, "--glob", "run_a", "--n-episodes", "10", "--no-dependency")
    watch(repo, "--glob", "run_a", "--n-episodes", "10", "--no-dependency")          # the restart reads logs/watch_eval_sft.jobs: the three jobs are alive
    assert len(submitted(repo)) == 3
    (repo / "fake" / "dead").write_text("1002\n")                                    # job of step 200 ended without a result: it is submitted again
    watch(repo, "--glob", "run_a", "--n-episodes", "10", "--no-dependency")
    calls = submitted(repo)
    assert len(calls) == 4 and "--steps 200" in calls[3]


def test_the_cap_per_run_applies_to_each_run_and_the_other_runs_go_on(repo):
    out = watch(repo, "--glob", "run_a", "run_b", "--n-episodes", "10", "--no-dependency", "--max-jobs-per-run", "2")
    assert out.returncode == 0, out.stderr
    calls = submitted(repo)
    assert len(calls) == 4
    assert len(of_run(calls, "run_a")) == 2 and len(of_run(calls, "run_b")) == 2
    assert [c.split("--steps ")[1].split()[0] for c in of_run(calls, "run_a")] == ["0", "200"]       # the oldest first; step 400 at a later look


def test_the_cap_per_run_also_applies_to_chained_jobs(repo):
    watch(repo, "--glob", "run_a", "--n-episodes", "10", "--max-jobs-per-run", "1")
    assert len(submitted(repo)) == 1


def test_the_global_cap_counts_every_run(repo):
    out = watch(repo, "--glob", "run_a", "run_b", "--n-episodes", "10", "--no-dependency", "--max-jobs", "4")
    assert out.returncode == 0 and len(submitted(repo)) == 4


def test_without_dependency_is_refused_for_rl(repo):
    env = {**os.environ, "PATH": f"{repo / 'bin'}:{os.environ['PATH']}", "FAKE": str(repo / "fake")}
    out = subprocess.run(["bash", str(repo / "scripts" / "watch_eval.sh"), "rl", "--once", "--glob", "x", "--no-dependency"], cwd=repo, env=env, capture_output=True, text=True, timeout=60)
    assert out.returncode == 1 and "--no-dependency is for sft" in out.stderr
    assert submitted(repo) == []


def test_a_dry_run_submits_nothing(repo):
    out = watch(repo, "--glob", "run_a", "--n-episodes", "10", "--no-dependency", "--dry-run")
    assert out.returncode == 0 and submitted(repo) == [] and "DRY RUN, would submit" in out.stdout
