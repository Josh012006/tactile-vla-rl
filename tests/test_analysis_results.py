"""src/analysis/results.py and scripts/study/runs_table.py: the run name, which results are read, the numbers of the three tables, the files the script writes. CPU, numpy only."""
import csv
import json
import math

import numpy as np
import pytest

from scripts import plot_sft_seeds as PS
from scripts.study import runs_table
from src.analysis import results as R

N = 500
WINDOW = (2000, 4000)


def successes_of(k, n=N):
    return [True] * k + [False] * (n - k)


def write_result(run_dir, step, k, eval_subdir="eval_500", n=N, n_episodes=None):
    folder = run_dir / eval_subdir / "results"
    folder.mkdir(parents=True, exist_ok=True)
    s = successes_of(k, n)
    episodes = [{"episode": i, "seed": 1000 + i, "success": bool(s[i]), "steps": 100 + i, "start_sha": f"sha{i}"} for i in range(n)]
    (folder / f"{step}.json").write_text(json.dumps({"label": str(step), "step": step, "n_episodes": n if n_episodes is None else n_episodes, "successes": s, "episodes": episodes}))


def make_run(root, name, k_by_step, **kw):
    run = root / name
    run.mkdir(parents=True)
    for step, k in k_by_step.items():
        write_result(run, step, k, **kw)
    return run


STEPS = (0, 1000, 2000, 3000, 4000)


def plateau(k):
    return {0: 0, 1000: k // 2, 2000: k, 3000: k + 10, 4000: k + 20}


@pytest.fixture
def root(tmp_path):
    root = tmp_path / "runs"
    for model, base in (("pi05", 250), ("pi0_fast", 150)):
        for demos, off in (("teleop", 100), ("noisy", 40), ("scripted", 0)):
            for seed, d in ((42, 0), (43, 12), (44, -9)):
                make_run(root, f"peg_insert_{model}_lora_{demos}_seed{seed}", plateau(base + off + d))
    return root


# -- run names and which results are read ------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name, expected", [
    ("peg_insert_pi05_lora_noisy_seed42", ("peg_insert", "pi05", "lora", "noisy", 42)),
    ("gear_mesh_pi0_fast_lora_teleop_seed7", ("gear_mesh", "pi0_fast", "lora", "teleop", 7)),
    ("nut_thread_pi0_full_scripted_seed44", ("nut_thread", "pi0", "full", "scripted", 44)),
])
def test_the_run_name_gives_task_model_mode_demos_and_seed(name, expected):
    p = R.parse_run_name(name)
    assert (p["task"], p["model"], p["mode"], p["demos"], p["seed"]) == expected


@pytest.mark.parametrize("name", ["peg_insert_pi05_lora_noisy", "random_folder", "peg_insert_other_lora_noisy_seed42", "curves_seeds"])
def test_a_name_that_does_not_follow_the_convention_is_not_a_run(name):
    assert R.parse_run_name(name) is None


def test_find_runs_filters_by_seed_and_reports_what_it_skipped(root):
    (root / "curves_seeds").mkdir()
    (root / "notes_seed1").mkdir()
    runs, skipped = R.find_runs(root)
    assert len(runs) == 18 and sorted(skipped) == ["curves_seeds", "notes_seed1"]
    runs43, _ = R.find_runs(root, seeds=[43])
    assert len(runs43) == 6 and {r.seed for r in runs43} == {43}
    assert R.find_runs(root, ["*teleop*"])[0][0].demos == "teleop"


def test_only_complete_results_are_read_and_longer_ones_are_cut_to_the_first_n(tmp_path):
    run = tmp_path / "peg_insert_pi05_lora_noisy_seed42"
    write_result(run, 2000, 300)
    write_result(run, 3000, 400, n=600)                                             # longer than N: cut
    write_result(run, 4000, 100, n=300)                                             # fewer than N: ignored
    (run / "eval_500" / "results" / "1000.json").write_text("{not json")             # unreadable: ignored and reported
    results, incomplete = R.load_checkpoints(run, "eval_500", N)
    assert sorted(results) == [2000, 3000] and all(len(v) == N for v in results.values())
    assert results[3000].sum() == 400 and sorted(incomplete) == [1000, 4000]


def test_per_episode_rows_are_collected_on_request(tmp_path):
    run = tmp_path / "peg_insert_pi05_lora_noisy_seed42"
    write_result(run, 2000, 10, n=20)
    rows = []
    R.load_checkpoints(run, "eval_500", 20, rows)
    assert len(rows) == 20 and rows[0] == {"run": run.name, "step": 2000, "episode": 0, "seed": 1000, "success": True, "steps": 100, "start_sha": "sha0"}


# -- the numbers --------------------------------------------------------------------------------------------------------------------------------
def one_run(tmp_path, k_by_step, name="peg_insert_pi05_lora_noisy_seed42"):
    root = tmp_path / "r"
    make_run(root, name, k_by_step)
    run = R.find_runs(root)[0][0]
    results, _ = R.load_checkpoints(run.path, "eval_500", N)
    return run, R.checkpoint_rows(run, results)


def test_a_checkpoint_row_has_the_rate_the_binomial_se_and_the_wilson_interval(tmp_path):
    _, rows = one_run(tmp_path, {2000: 250})
    r = rows[0]
    assert (r["n_episodes"], r["n_success"], r["success_pct"]) == (500, 250, 50.0)
    assert r["se_pct"] == pytest.approx(100 * math.sqrt(0.25 / 500), abs=1e-4)
    assert r["wilson_lo_pct"] < 50.0 < r["wilson_hi_pct"] and r["wilson_hi_pct"] - r["wilson_lo_pct"] == pytest.approx(8.6, abs=0.2)
    assert (r["task"], r["model"], r["demos"], r["seed"]) == ("peg_insert", "pi05", "noisy", 42)


def test_the_primary_outcome_is_the_mean_over_the_checkpoints_of_the_window_not_the_maximum(tmp_path):
    run, rows = one_run(tmp_path, {0: 0, 1000: 100, 2000: 200, 3000: 300, 4000: 100})
    r = R.run_rows([run], {run.name: rows}, WINDOW)[0]
    assert r["complete"] and r["n_checkpoints"] == 3 and r["primary_pct"] == pytest.approx(100 * (200 + 300 + 100) / 3 / N, abs=1e-3)
    assert r["window_min_pct"] == pytest.approx(20.0) and r["window_max_pct"] == pytest.approx(60.0)
    assert r["window_sd_pct"] == pytest.approx(np.std([40.0, 60.0, 20.0], ddof=1), abs=1e-3)


def test_a_run_that_lacks_a_checkpoint_of_the_window_has_no_primary_outcome(root):
    runs, _ = R.find_runs(root)
    rows_by_run = {}
    for run in runs:
        results, _ = R.load_checkpoints(run.path, "eval_500", N)
        if run.name == "peg_insert_pi05_lora_noisy_seed43":
            results.pop(3000)
        rows_by_run[run.name] = R.checkpoint_rows(run, results)
    out = {r["run"]: r for r in R.run_rows(runs, rows_by_run, WINDOW)}
    bad = out["peg_insert_pi05_lora_noisy_seed43"]
    assert not bad["complete"] and bad["primary_pct"] is None and bad["n_checkpoints"] == 2 and bad["n_expected"] == 3
    assert out["peg_insert_pi05_lora_noisy_seed42"]["complete"]


def test_a_cell_has_the_mean_of_the_runs_the_spread_between_them_and_a_student_interval(root):
    runs, _ = R.find_runs(root)
    rows_by_run = {r.name: R.checkpoint_rows(r, R.load_checkpoints(r.path, "eval_500", N)[0]) for r in runs}
    cells = {(c["model"], c["demos"]): c for c in R.cell_rows(R.run_rows(runs, rows_by_run, WINDOW))}
    assert len(cells) == 6
    c = cells[("pi05", "noisy")]
    primaries = [100 * np.mean([k, k + 10, k + 20]) / N for k in (250 + 40 + 0, 250 + 40 + 12, 250 + 40 - 9)]
    assert c["n_runs"] == 3 and c["seeds"] == "42 43 44" and c["n_runs_incomplete"] == 0
    assert c["mean_pct"] == pytest.approx(np.mean(primaries), abs=1e-3) and c["sd_pct"] == pytest.approx(np.std(primaries, ddof=1), abs=1e-3)
    assert c["se_pct"] == pytest.approx(c["sd_pct"] / math.sqrt(3), abs=1e-3) and c["ci95_halfwidth_pct"] == pytest.approx(4.303 * c["se_pct"], abs=1e-2)
    assert c["min_pct"] == pytest.approx(min(primaries), abs=1e-3) and c["max_pct"] == pytest.approx(max(primaries), abs=1e-3)


def test_an_incomplete_run_is_left_out_of_its_cell_and_a_cell_with_one_run_has_no_spread(root):
    runs, _ = R.find_runs(root)
    rows_by_run = {}
    for run in runs:
        results, _ = R.load_checkpoints(run.path, "eval_500", N)
        if run.name in ("peg_insert_pi05_lora_noisy_seed43", "peg_insert_pi05_lora_noisy_seed44"):
            results.pop(4000)
        rows_by_run[run.name] = R.checkpoint_rows(run, results)
    c = {(c["model"], c["demos"]): c for c in R.cell_rows(R.run_rows(runs, rows_by_run, WINDOW))}[("pi05", "noisy")]
    assert c["n_runs"] == 1 and c["n_runs_incomplete"] == 2 and c["seeds"] == "42" and c["sd_pct"] is None and c["se_pct"] is None and c["ci95_halfwidth_pct"] is None


def test_pooled_sd_weights_the_cells_by_their_degrees_of_freedom():
    cells = [{"n_runs": 3, "sd_pct": 2.0}, {"n_runs": 3, "sd_pct": 4.0}, {"n_runs": 1, "sd_pct": None}, {"n_runs": 4, "sd_pct": 1.0}]
    assert R.pooled_sd(cells) == pytest.approx(math.sqrt((2 * 4 + 2 * 16 + 3 * 1) / 7))
    assert R.pooled_sd([{"n_runs": 1, "sd_pct": None}]) is None


def test_the_smallest_detectable_difference_is_the_sd_times_the_factor_of_the_study():
    assert R.mde_points(2.0, 3) == pytest.approx(6.06) and R.mde_points(2.0, 6) == pytest.approx(3.58)
    with pytest.raises(KeyError):
        R.mde_points(2.0, 4)


def test_the_factors_are_those_of_a_two_sided_t_test_with_80_percent_power():
    stats = pytest.importorskip("scipy.stats")
    for n, factor in R.MDE_FACTOR.items():
        df = 2 * (n - 1)
        assert factor == pytest.approx((stats.t.ppf(0.975, df) + stats.t.ppf(0.80, df)) * math.sqrt(2 / n), abs=0.01)


def test_the_t_table_is_the_one_of_the_seed_curves():
    assert [R.t_critical(df) for df in range(1, 45)] == [PS.t_critical(df) for df in range(1, 45)]


# -- the script -------------------------------------------------------------------------------------------------------------------------------
def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def test_the_script_writes_the_four_files_and_prints_the_pooled_spread(root, tmp_path, capsys):
    out = tmp_path / "out"
    assert runs_table.main(["--runs-root", str(root), "--eval-subdir", "eval_500", "--out", str(out)]) == 0
    checkpoints, runs, cells = read_csv(out / "checkpoints.csv"), read_csv(out / "runs.csv"), read_csv(out / "cells.csv")
    assert len(checkpoints) == 18 * 5 and len(runs) == 18 and len(cells) == 6 and not (out / "episodes.csv").exists()
    assert list(checkpoints[0]) == list(R.CHECKPOINT_COLUMNS) and list(runs[0]) == list(R.RUN_COLUMNS) and list(cells[0]) == list(R.CELL_COLUMNS)
    assert all(r["complete"] == "True" and r["primary_pct"] for r in runs)
    table = (out / "table.md").read_text()
    assert "| task | model | teleop | noisy | scripted |" in table and "pi0.5 (lora)" in table and "pi0-FAST (lora)" in table
    printed = capsys.readouterr().out
    assert "18 run(s)" in printed and "between-run SD pooled over the cells" in printed and "3 runs per type" in printed


def test_the_script_writes_the_episodes_on_request_and_takes_another_task_and_window(tmp_path):
    root = tmp_path / "gear_runs"
    for seed in (42, 43):
        make_run(root, f"gear_mesh_pi05_lora_teleop_seed{seed}", {1000: 100, 2000: 200 + seed})
    out = tmp_path / "gear_out"
    assert runs_table.main(["--runs-root", str(root), "--eval-subdir", "eval_500", "--out", str(out), "--window", "1000", "2000", "--episodes", "--seeds", "42", "43"]) == 0
    runs, episodes = read_csv(out / "runs.csv"), read_csv(out / "episodes.csv")
    assert {r["task"] for r in runs} == {"gear_mesh"} and all(r["window"] == "1000-2000" and r["n_checkpoints"] == "2" for r in runs)
    assert len(episodes) == 2 * 2 * N and list(episodes[0]) == list(R.EPISODE_COLUMNS)


def test_the_script_stops_when_nothing_matches_or_nothing_is_complete(tmp_path):
    with pytest.raises(SystemExit, match="no run folder"):
        runs_table.main(["--runs-root", str(tmp_path), "--out", str(tmp_path / "o")])
    make_run(tmp_path / "r", "peg_insert_pi05_lora_noisy_seed42", {2000: 10}, n=100)
    with pytest.raises(SystemExit, match="no complete result"):
        runs_table.main(["--runs-root", str(tmp_path / "r"), "--eval-subdir", "eval_500", "--out", str(tmp_path / "o")])
