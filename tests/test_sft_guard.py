"""scripts/study/sft_guard.py on canned sacct / squeue outputs: a preempted SFT is resumed once, its pending evaluations are pointed at the new job, nothing else is touched."""
import json
from pathlib import Path

from scripts.study import sft_guard as G

RUN = "runs/sft/whiteboard_wipe/whiteboard_wipe_pi05_lora_noisy_cnn_taxels_force_seed43"
SFT = "sbatch --parsable --time=14:00:00 jobs/job_sft_lora.sh --experiment configs/experiment/sft/whiteboard_wipe/touch_cnn/pi05_lora_noisy_cnn_taxels_force.yaml --set seed=43"
EVAL = f"sbatch --dependency=afterok:100 --time=12:00:00 jobs/job_eval_sft.sh --run {RUN} --steps 400 800 1200 --n-episodes 500 --seed 42 --output-dir {RUN}/eval_500_traj --save-trajectories"


def make(tmp_path: Path, sacct: str, squeue: str, log_run=RUN, job=100):
    (tmp_path / "logs" / "slurm").mkdir(parents=True)
    if log_run:
        (tmp_path / "logs" / "slurm" / f"sft_lora_{job}.out").write_text(f"... stopped at step 2701 on a SIGTERM; continue with: --resume {log_run}\n")
    calls = []

    def run(cmd: str) -> str:
        calls.append(cmd)
        if cmd.startswith("sacct"):
            return sacct
        if cmd.startswith("squeue"):
            return squeue
        if cmd.startswith("sbatch"):
            return "555;cluster\n"
        return ""
    said = []
    return G.Guard(50, "me", False, tmp_path / "handled.json", root=tmp_path, run=run, say=said.append), calls, said


def test_parsers_and_dependency_swap():
    rows = G.parse_sacct(f"100|sft_lora|PREEMPTED|{SFT}\n101|eval_sft|PENDING|{EVAL}\nnot a row\n")
    assert [r["id"] for r in rows] == [100, 101] and rows[0]["state"] == "PREEMPTED" and "--set seed=43" in rows[0]["submit"]
    assert G.parse_pending("101|afterok:100(failed)\n102|afterok:7\n") == [{"id": 101, "dependency": "afterok:100(failed)"}, {"id": 102, "dependency": "afterok:7"}]
    assert G.swap_dependency("afterok:100(failed),afterok:7", 100, 555) == "afterok:555,afterok:7"
    assert G.swap_dependency("afterok:1000", 100, 555) == "afterok:1000"


def test_preempted_sft_is_resumed_and_its_evals_follow(tmp_path):
    sacct = f"100|sft_lora|PREEMPTED|{SFT}\n101|eval_sft|PENDING|{EVAL}\n102|sft_lora|RUNNING|{SFT}\n"
    g, calls, said = make(tmp_path, sacct, "101|afterok:100(failed)\n")
    assert g.sweep() == 1
    assert f"sbatch --parsable --time=14:00:00 jobs/job_sft_lora.sh --resume {RUN}" in calls
    assert "scontrol update JobId=101 Dependency=afterok:555" in calls
    assert json.loads((tmp_path / "handled.json").read_text())["100"]["resumed_by"] == 555
    calls.clear()
    assert g.sweep() == 0 and not any(c.startswith("sbatch") for c in calls)                   # never twice


def test_already_resumed_by_hand_is_not_submitted_again(tmp_path):
    hand = f"sbatch --parsable --time=14:00:00 jobs/job_sft_lora.sh --resume {RUN}"
    sacct = f"100|sft_lora|PREEMPTED|{SFT}\n101|eval_sft|PENDING|{EVAL}\n300|sft_lora|PENDING|{hand}\n"
    g, calls, said = make(tmp_path, sacct, "101|afterok:100\n")
    g.sweep()
    assert not any(c.startswith("sbatch") for c in calls)
    assert "scontrol update JobId=101 Dependency=afterok:300" in calls


def test_cancelled_eval_is_submitted_again(tmp_path):
    sacct = f"100|sft_lora|PREEMPTED|{SFT}\n101|eval_sft|CANCELLED|{EVAL}\n"
    g, calls, said = make(tmp_path, sacct, "")
    g.sweep()
    again = [c for c in calls if c.startswith("sbatch --dependency=afterok:555")]
    assert len(again) == 1 and "--steps 400 800 1200" in again[0]


def test_finished_old_cancelled_and_snapshotless_jobs_are_left_alone(tmp_path):
    done = tmp_path / RUN
    done.mkdir(parents=True)
    (done / "summary.json").write_text(json.dumps({"stopped": False}))
    g, calls, _ = make(tmp_path, f"100|sft_lora|PREEMPTED|{SFT}\n", "")
    g.sweep()
    assert not any(c.startswith("sbatch") for c in calls)                                      # the run is finished
    g, calls, _ = make(tmp_path / "b", "30|sft_lora|PREEMPTED|x\n100|sft_lora|CANCELLED|x\n100|sft_lora|PREEMPTED|x\n", "", log_run=None)
    g.sweep()
    assert not any(c.startswith("sbatch") for c in calls)                                      # too old / cancelled on purpose / no snapshot line


def test_dry_run_changes_nothing(tmp_path):
    g, calls, said = make(tmp_path, f"100|sft_lora|PREEMPTED|{SFT}\n101|eval_sft|PENDING|{EVAL}\n", "101|afterok:100\n")
    g.dry = True
    g.sweep()
    assert not any(c.startswith(("sbatch", "scontrol")) for c in calls) and not (tmp_path / "handled.json").exists()
    assert any("sbatch --parsable" in m for m in said)
