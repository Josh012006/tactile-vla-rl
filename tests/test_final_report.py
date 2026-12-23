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


def test_cli_writes_files(tmp_path, capsys):
    make_run(tmp_path / "runs", "gear_mesh", "gear_mesh_pi0_fast_lora_scripted_seed42", 0.1)
    assert F.main(["--runs-root", str(tmp_path / "runs"), "--out", str(tmp_path / "out"), "--tasks", "gear_mesh", "--seeds", "42"]) == 0
    assert (tmp_path / "out" / "report.md").is_file() and (tmp_path / "out" / "runs.csv").is_file()
