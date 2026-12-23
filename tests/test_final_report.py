"""scripts/study/final_report.py: the variant of a run from its name, the primary outcome, the paired differences and the report, on small fake runs."""
import json
from pathlib import Path

import numpy as np

from scripts.study import final_report as F

STEPS = list(range(400, 4001, 400))


def make_run(root: Path, task: str, name: str, rate: float, steps=STEPS, sub="eval_500_traj", n=500):
    results = root / task / name / sub / "results"
    results.mkdir(parents=True)
    for s in steps:
        k = int(round(rate * n))
        (results / f"{s}.json").write_text(json.dumps({"step": s, "n_episodes": n, "successes": [True] * k + [False] * (n - k)}))


def test_split_demos():
    assert F.split_demos("teleop") == ("teleop", "no touch")
    assert F.split_demos("noisy_taxels_force") == ("noisy", "E1 MLP")
    assert F.split_demos("scripted_cnn_taxels_force") == ("scripted", "E1 CNN")
    assert F.split_demos("teleop_cnn_taxels") == ("teleop", "E2 CNN")
    assert F.split_demos("teleop_force") == ("teleop", "E3 MLP")
    assert F.split_demos("noisy_features") == ("noisy", "E7 features")


def test_report_on_fake_runs(tmp_path):
    for seed, (a, b, c) in zip((42, 43, 44), ((0.20, 0.30, 0.40), (0.22, 0.34, 0.46), (0.24, 0.32, 0.43))):
        make_run(tmp_path, "peg_insert", f"peg_insert_pi05_lora_teleop_seed{seed}", a)
        make_run(tmp_path, "peg_insert", f"peg_insert_pi05_lora_teleop_cnn_taxels_force_seed{seed}", b)
        make_run(tmp_path, "peg_insert", f"peg_insert_pi05_lora_teleop_features_seed{seed}", c, sub="eval_500")      # second candidate folder
    make_run(tmp_path, "peg_insert", "peg_insert_pi05_lora_noisy_features_seed42", 0.5, steps=STEPS[:4])             # incomplete
    rows = F.collect(tmp_path, ["peg_insert"], [42, 43, 44], ["eval_500_traj", "eval_500"], 500, 400, 4000, (2000, 4000))
    assert len(rows) == 10
    feat = [r for r in rows if r["variant"] == "E7 features" and r["demos"] == "teleop"]
    assert all(r["complete"] for r in feat) and abs(feat[0]["primary"] - 40.0) < 1e-9 and abs(feat[0]["final"] - 40.0) < 1e-9
    inc = next(r for r in rows if r["demos"] == "noisy")
    assert not inc["complete"] and inc["primary"] is None and inc["n_done"] == 4
    d = F.paired(rows, "peg_insert", "pi05", "teleop", "E7 features", "no touch")
    assert np.allclose(d, [20.0, 24.0, 19.0])
    short, full = F.build(rows, ["peg_insert"], (2000, 4000), 400, 4000, 500, [42, 43, 44])
    assert "E7 - no touch" in short and "+21.0" in short and "3/3" in short and "noisy_features" in short
    assert "## 3. Curves" in full and "## 3. Curves" not in short
    assert "## 4. Data for the curves" in short and "## 4. Data for the curves" in full
    assert "peg_insert_pi05_lora_teleop_features_seed42,500,,200,200" in short          # no step 0 here: empty first cell


def test_cli_writes_files(tmp_path, capsys):
    make_run(tmp_path / "runs", "gear_mesh", "gear_mesh_pi0_fast_lora_scripted_seed42", 0.1)
    assert F.main(["--runs-root", str(tmp_path / "runs"), "--out", str(tmp_path / "out"), "--tasks", "gear_mesh", "--seeds", "42"]) == 0
    assert (tmp_path / "out" / "report.md").is_file() and (tmp_path / "out" / "runs.csv").is_file()


def make_step0(root: Path, task: str, name: str, k: int, n=500, sub="eval_500_traj"):
    results = root / task / name / sub / "results"
    results.mkdir(parents=True, exist_ok=True)
    (results / "0.json").write_text(json.dumps({"step": 0, "n_episodes": n, "successes": [True] * k + [False] * (n - k)}))
    (results / "0.jsonl").write_text("".join('{"episode": %d}\n' % i for i in range(n)))


def test_step0_is_copied_from_the_no_touch_run_and_reported(tmp_path, capsys):
    make_run(tmp_path, "peg_insert", "peg_insert_pi05_lora_teleop_seed42", 0.2)
    make_step0(tmp_path, "peg_insert", "peg_insert_pi05_lora_teleop_seed42", 25)
    make_run(tmp_path, "peg_insert", "peg_insert_pi05_lora_teleop_features_seed42", 0.4)          # E7: no step 0 yet
    make_run(tmp_path, "peg_insert", "peg_insert_pi05_lora_teleop_cnn_taxels_force_seed42", 0.3)
    assert F.main(["--runs-root", str(tmp_path), "--out", str(tmp_path / "out"), "--tasks", "peg_insert", "--seeds", "42"]) == 0
    for name in ("peg_insert_pi05_lora_teleop_features_seed42", "peg_insert_pi05_lora_teleop_cnn_taxels_force_seed42"):
        assert (tmp_path / "peg_insert" / name / "eval_500_traj" / "results" / "0.json").is_file()
    report = (tmp_path / "out" / "report.md").read_text()
    assert "2 copied" in report and "peg_insert_pi05_lora_teleop_features_seed42,500,25,200" in report
    csv_text = (tmp_path / "out" / "checkpoints.csv").read_text()
    assert "peg_insert_pi05_lora_teleop_features_seed42,peg_insert,pi05,teleop,E7 features,42,0,25,500,5.0" in csv_text
    assert F.main(["--runs-root", str(tmp_path), "--out", str(tmp_path / "out"), "--tasks", "peg_insert", "--seeds", "42"]) == 0          # a second run copies nothing more
    assert "0 copied, 2 already there" in (tmp_path / "out" / "report.md").read_text()
