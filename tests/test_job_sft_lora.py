"""jobs/job_sft_lora.sh with stub `python`, `scontrol` and `nvidia-smi`: a first start passes the command through, a stop asks for the requeue and does not end as a success, a restart continues the run from its snapshot."""
import os
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "jobs" / "job_sft_lora.sh"
PYTHON_STUB = """#!/bin/bash
echo "$@" >> "$STUB_DIR/python_calls.txt"
echo "run: $STUB_RUN"
if [ -n "${STUB_STOPPED:-}" ]; then echo '{"stopped": true, "last_step": 700}' > "$STUB_RUN/summary.json"; else echo '{"stopped": false, "last_step": 4000}' > "$STUB_RUN/summary.json"; fi
exit ${STUB_STATUS:-0}
"""
SCONTROL_STUB = """#!/bin/bash
echo "$@" >> "$STUB_DIR/scontrol_calls.txt"
[ -n "${STUB_REQUEUE_FAILS:-}" ] && exit 1
exit 0
"""


@pytest.fixture
def env(tmp_path):
    bindir, work = tmp_path / "bin", tmp_path / "work"
    for d in (bindir, work / ".venv" / "bin", work / "logs" / "slurm"):
        d.mkdir(parents=True)
    (work / ".venv" / "bin" / "activate").write_text("")
    for name, body in (("python", PYTHON_STUB), ("scontrol", SCONTROL_STUB), ("nvidia-smi", "#!/bin/bash\nexit 0\n")):
        (bindir / name).write_text(body)
        (bindir / name).chmod(0o755)
    run = work / "runs" / "sft" / "t" / "t_pi05_seed43"
    run.mkdir(parents=True)
    e = {**os.environ, "PATH": f"{bindir}:{os.environ['PATH']}", "STUB_DIR": str(tmp_path), "STUB_RUN": str(run), "SLURM_SUBMIT_DIR": str(work),
         "SLURM_JOB_ID": "77", "SLURM_JOB_NAME": "sft_lora", "SLURM_RESTART_COUNT": "0"}
    return e, work, run, tmp_path


def launch(env, args, log_before=""):
    e, work, run, tmp = env
    log = work / "logs" / "slurm" / "sft_lora_77.out"
    log.write_text(log_before)
    with open(log, "a") as f:                                                         # Slurm's --open-mode=append
        r = subprocess.run(["bash", str(SCRIPT), *args], env=e, stdout=f, stderr=subprocess.STDOUT, timeout=60)
    calls = lambda n: (tmp / n).read_text().splitlines() if (tmp / n).exists() else []
    return r.returncode, calls("python_calls.txt"), calls("scontrol_calls.txt"), log.read_text()


def test_first_start_passes_the_command_through_and_a_finished_run_is_a_success(env):
    code, py, sc, log = launch(env, ["--experiment", "x.yaml", "--set", "seed=43"])
    assert code == 0 and py == ["-m scripts.sft --experiment x.yaml --set seed=43"] and sc == []


def test_a_stopped_run_asks_for_the_requeue_and_is_not_a_success(env):
    env[0]["STUB_STOPPED"] = "1"
    code, py, sc, log = launch(env, ["--experiment", "x.yaml"])
    assert code == 75 and sc == ["requeue 77"] and "asking for the requeue of job 77" in log


def test_a_stop_that_cannot_be_requeued_still_does_not_end_as_a_success(env):
    env[0].update(STUB_STOPPED="1", STUB_REQUEUE_FAILS="1")
    code, py, sc, log = launch(env, ["--experiment", "x.yaml"])
    assert code == 75 and "NOT requeued" in log and f"--resume {env[2]}" in log


def test_restart_continues_the_run_from_its_snapshot(env):
    e, work, run, tmp = env
    (run / "resume").mkdir()
    (run / "resume" / "meta.json").write_text("{}")
    e["SLURM_RESTART_COUNT"] = "1"
    code, py, sc, log = launch(env, ["--experiment", "x.yaml", "--set", "seed=43"], log_before=f"run: {run}\nstopped at step 700\n")
    assert code == 0 and py == [f"-m scripts.sft --resume {run}"] and "continuing" in log


def test_restart_without_a_run_line_runs_the_command_as_given(env):
    env[0]["SLURM_RESTART_COUNT"] = "2"
    code, py, sc, log = launch(env, ["--experiment", "x.yaml"], log_before="nvidia-smi ... nothing started\n")
    assert code == 0 and py == ["-m scripts.sft --experiment x.yaml"]


def test_restart_without_a_snapshot_starts_nothing(env):
    env[0]["SLURM_RESTART_COUNT"] = "1"
    code, py, sc, log = launch(env, ["--experiment", "x.yaml"], log_before=f"run: {env[2]}\n")
    assert code == 1 and py == [] and "no complete resume snapshot" in log


def test_restart_limit(env):
    e, work, run, tmp = env
    (run / "resume.new").mkdir()
    (run / "resume.new" / "meta.json").write_text("{}")
    e.update(SLURM_RESTART_COUNT="20", STUB_STOPPED="1")
    code, py, sc, log = launch(env, ["--experiment", "x.yaml"], log_before=f"run: {run}\n")
    assert code == 75 and sc == [] and "NOT requeued" in log
