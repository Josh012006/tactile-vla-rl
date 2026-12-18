"""scripts/plot_sft_seeds.py: the number of a point (mean of the seeds, SE with its floor, 95 % interval), which runs and checkpoints are used, and the files it writes. CPU, matplotlib only."""
import json
import math

import numpy as np
import pytest

from scripts import plot_sft_seeds as PS

N = 500
EPISODE_SEEDS = list(range(1000, 1000 + N))


def write_result(run, step, successes, eval_subdir="eval_500", n_episodes=None, episode_seeds=None):
    folder = run / eval_subdir / "results"
    folder.mkdir(parents=True, exist_ok=True)
    seeds = EPISODE_SEEDS if episode_seeds is None else episode_seeds
    n = len(successes) if n_episodes is None else n_episodes
    (folder / f"{step}.json").write_text(json.dumps({"label": str(step), "step": step, "n_episodes": n, "successes": [bool(x) for x in successes], "seeds": seeds[:len(successes)]}))


def successes_of(k, n=N):
    return [True] * k + [False] * (n - k)


def make_run(root, name, rates_by_step, **kw):
    run = root / name
    run.mkdir(parents=True)
    (run / "config.json").write_text("{}")
    for step, k in rates_by_step.items():
        write_result(run, step, successes_of(k), **kw)
    return run


@pytest.fixture
def runs_root(tmp_path):
    root = tmp_path / "runs"
    for model in ("pi05", "pi0_fast"):
        for demos, base in (("teleop", 300), ("noisy", 150), ("scripted", 120)):
            for seed, off in ((42, 0), (43, 12), (44, -9)):
                make_run(root, f"peg_insert_{model}_lora_{demos}_seed{seed}", {0: 0, 200: base // 4 + off, 400: base // 2 + off, 600: base + off})
    return root


# -- the number of a point --------------------------------------------------------------------------------------------------------------------
def test_a_point_is_the_mean_of_the_seeds_with_their_spread_as_standard_error():
    p = np.array([[0.624], [0.550], [0.596]])
    mean, se, ci = PS.aggregate(p, N)
    assert mean[0] == pytest.approx(0.59)
    assert se[0] == pytest.approx(math.sqrt(0.001396 / 3), rel=1e-3)                  # s^2 = (0.034^2 + 0.040^2 + 0.006^2) / 2
    assert se[0] == pytest.approx(0.02157, abs=1e-4)
    assert ci[0] == pytest.approx(4.303 * se[0])                                       # Student, 2 degrees of freedom


def test_the_standard_error_never_goes_below_the_evaluation_noise_the_seeds_have_anyway():
    mean, se, _ = PS.aggregate(np.full((3, 1), 0.5), N)                                # three seeds that agree exactly
    assert se[0] == pytest.approx(math.sqrt(0.25 / N / 3))
    mean, se, ci = PS.aggregate(np.zeros((3, 1)), N)                                   # the initial state: 0 everywhere, nothing to estimate
    assert se[0] == 0 and ci[0] == 0 and mean[0] == 0


def test_the_mean_of_seeds_is_the_success_rate_over_all_their_episodes():
    p = np.array([[0.2, 0.6], [0.4, 0.8], [0.9, 0.1]])
    mean, _, _ = PS.aggregate(p, N)
    assert mean == pytest.approx(p.mean(axis=0))


def test_at_least_two_seeds_are_needed():
    with pytest.raises(ValueError, match="at least 2 seeds"):
        PS.aggregate(np.array([[0.5, 0.6]]), N)


def test_student_t_table_takes_the_larger_t_between_two_entries_and_1_96_far_out():
    assert PS.t_critical(2) == 4.303 and PS.t_critical(1) == 12.706 and PS.t_critical(30) == 2.042
    assert PS.t_critical(12) == PS.T95[10]                                              # between 10 and 15: the 10's, never narrower
    assert PS.t_critical(31) == 1.96
    with pytest.raises(ValueError):
        PS.t_critical(0)


# -- the runs ---------------------------------------------------------------------------------------------------------------------------------
def test_run_names_give_their_configuration_and_seed_and_configuration_names_their_parts():
    assert PS.split_run_name("peg_insert_pi05_lora_noisy_seed43") == ("peg_insert_pi05_lora_noisy", 43)
    assert PS.split_run_name("peg_insert_pi05_lora_noisy") is None and PS.split_run_name("x_s43") is None
    assert PS.parse_config("peg_insert_pi0_fast_lora_scripted") == {"task": "peg_insert", "model": "pi0_fast", "mode": "lora", "demos": "scripted"}
    assert PS.parse_config("gear_mesh_pi05_lora_teleop")["task"] == "gear_mesh"
    assert PS.parse_config("something_else")["demos"] == "something_else"


def test_runs_are_found_by_pattern_and_the_archive_and_unnamed_folders_do_not_count(tmp_path):
    root = tmp_path / "runs"
    make_run(root, "peg_insert_pi05_lora_noisy_seed42", {0: 0})
    make_run(root, "peg_insert_pi05_lora_noisy_seed43", {0: 0})
    make_run(root, "peg_insert_pi05_lora_noisy_old", {0: 0})
    (root / "archive").mkdir()
    make_run(root / "archive", "peg_insert_pi05_lora_teleop_seed42", {0: 0})
    (root / "peg_insert_pi05_lora_teleop_seed44").mkdir()                                  # no config.json: not a run
    runs, skipped = PS.find_runs(root, ["*_seed*", "*_old"])
    assert {k: sorted(v) for k, v in runs.items()} == {"peg_insert_pi05_lora_noisy": [42, 43]}
    assert skipped == ["peg_insert_pi05_lora_noisy_old"]


def test_only_complete_results_with_enough_episodes_are_read_and_longer_ones_are_cut(tmp_path):
    run = make_run(tmp_path, "r_seed42", {0: 0, 200: 100})
    write_result(run, 400, successes_of(50, 100))                                           # 100 episodes: too few for 500
    write_result(run, 600, successes_of(300, 600), episode_seeds=list(range(1000, 1600)))     # 600 episodes: the first 500 count
    got = PS.load_results(run, "eval_500", N)
    assert sorted(got) == [0, 200, 600]
    assert got[600][0].shape == (500,) and got[600][0].sum() == 300 and got[600][1] == EPISODE_SEEDS
    assert PS.load_results(run, "no_such_folder", N) == {}


# -- the curves -------------------------------------------------------------------------------------------------------------------------------
def test_a_checkpoint_is_plotted_only_when_every_seed_has_it(runs_root):
    write_result(runs_root / "peg_insert_pi05_lora_teleop_seed44", 800, successes_of(250))      # only one seed has step 800
    runs, _ = PS.find_runs(runs_root, ["*_seed*"])
    notes = []
    curves = {c.name: c for c in PS.build_curves(runs, [42, 43, 44], "eval_500", N, notes)}
    assert curves["peg_insert_pi05_lora_teleop"].steps == [0, 200, 400, 600]
    assert any("seed 44: step(s) [800] left out" in n for n in notes)


def test_a_configuration_without_one_of_the_seeds_is_left_out_with_a_note(runs_root):
    import shutil
    shutil.rmtree(runs_root / "peg_insert_pi0_fast_lora_noisy_seed43")
    runs, _ = PS.find_runs(runs_root, ["*_seed*"])
    notes = []
    names = {c.name for c in PS.build_curves(runs, [42, 43, 44], "eval_500", N, notes)}
    assert "peg_insert_pi0_fast_lora_noisy" not in names and len(names) == 5
    assert any("peg_insert_pi0_fast_lora_noisy: no run for seed(s) [43]" in n for n in notes)


def test_results_that_do_not_hold_the_same_episodes_are_refused(runs_root):
    write_result(runs_root / "peg_insert_pi05_lora_noisy_seed43", 200, successes_of(100), episode_seeds=list(range(5000, 5000 + N)))
    runs, _ = PS.find_runs(runs_root, ["*_seed*"])
    with pytest.raises(ValueError, match="not comparable"):
        PS.build_curves(runs, [42, 43, 44], "eval_500", N, [])


def test_the_numbers_of_a_built_curve_are_those_of_the_formula(runs_root):
    runs, _ = PS.find_runs(runs_root, ["*_seed*"])
    curve = {c.name: c for c in PS.build_curves(runs, [42, 43, 44], "eval_500", N, [])}["peg_insert_pi05_lora_teleop"]
    # step 400: 150 + (0, 12, -9) successes of 500
    assert curve.p[:, curve.steps.index(400)] == pytest.approx([150 / N, 162 / N, 141 / N])
    assert curve.mean[curve.steps.index(400)] == pytest.approx((150 + 162 + 141) / 3 / N)
    assert curve.se[0] == 0                                                                    # step 0: all seeds at 0


def test_panels_and_curves_come_in_the_order_of_the_figures(runs_root):
    runs, _ = PS.find_runs(runs_root, ["*_seed*"])
    curves = PS.build_curves(runs, [42, 43, 44], "eval_500", N, [])
    panels = PS.group_panels(curves)
    assert [PS.panel_title(p) for p, _ in panels] == ["peg insert pi0.5", "peg insert pi0-FAST"]
    assert [c.demos for c in panels[0][1]] == ["teleop", "noisy", "scripted"]
    assert PS.colors_for(curves) == {"teleop": "#1F5FBF", "noisy": "#E27415", "scripted": "#525863"}


# -- the command ------------------------------------------------------------------------------------------------------------------------------
def test_the_command_writes_the_figures_the_numbers_and_the_table_where_it_is_told_to(runs_root, tmp_path, capsys):
    out = tmp_path / "somewhere" / "figures"
    assert PS.main(["--runs-root", str(runs_root), "--out", str(out), "--anatomy-step", "600", "--formats", "png"]) == 0
    names = {p.name for p in out.iterdir()}
    assert {"overview.png", "per_config.png", "curves.json", "table.md"} <= names
    assert "anatomy_peg_insert_pi05_lora_teleop_600.png" in names and "anatomy_peg_insert_pi0_fast_lora_scripted_600.png" in names
    assert not any(n.endswith(".pdf") for n in names)
    for n in ("overview.png", "per_config.png"):
        assert (out / n).stat().st_size > 5000
    data = json.loads((out / "curves.json").read_text())
    c = data["configs"]["peg_insert_pi05_lora_teleop"]
    assert data["n_episodes"] == 500 and c["seeds"] == [42, 43, 44] and c["steps"] == [0, 200, 400, 600]
    assert c["mean"][-1] == pytest.approx((300 + 312 + 291) / 3 / N) and len(c["ci95_half_width"]) == 4
    table = (out / "table.md").read_text().splitlines()
    assert table[0].startswith("| step | peg insert pi0.5 teleop | peg insert pi0.5 noisy")
    assert table[2].startswith("| 0 | 0.0 ± 0.0 |") and table[5].startswith("| 600 | 60.2 ±")
    assert "seeds 42, 43, 44" in table[-1]
    assert "written in" in capsys.readouterr().out


def test_both_formats_are_written_by_default_and_a_relative_out_is_made_where_the_command_runs(runs_root, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert PS.main(["--runs-root", str(runs_root), "--out", "figs", "--seeds", "42", "43"]) == 0
    assert {"overview.png", "overview.pdf", "per_config.png", "per_config.pdf"} <= {p.name for p in (tmp_path / "figs").iterdir()}
    assert json.loads((tmp_path / "figs" / "curves.json").read_text())["configs"]["peg_insert_pi05_lora_noisy"]["seeds"] == [42, 43]


def test_the_command_says_what_it_cannot_do(runs_root, tmp_path):
    with pytest.raises(SystemExit, match="no runs folder"):
        PS.main(["--runs-root", str(tmp_path / "nope"), "--out", str(tmp_path / "o")])
    with pytest.raises(SystemExit, match="no run folder matches"):
        PS.main(["--runs-root", str(runs_root), "--glob", "zzz*", "--out", str(tmp_path / "o")])
    with pytest.raises(SystemExit, match="at least 2 seeds"):
        PS.main(["--runs-root", str(runs_root), "--seeds", "42", "--out", str(tmp_path / "o")])
    with pytest.raises(SystemExit, match="nothing to plot"):
        PS.main(["--runs-root", str(runs_root), "--eval-subdir", "eval_none", "--out", str(tmp_path / "o")])
    with pytest.raises(SystemExit, match="checkpoint 4000 is not complete"):
        PS.main(["--runs-root", str(runs_root), "--anatomy-step", "4000", "--out", str(tmp_path / "o")])
    assert not (tmp_path / "o").exists()                                                     # nothing is created before the inputs are checked


# -- touch runs: the colour of the baseline, a pattern of their own ---------------------------------------------------------------------------
@pytest.fixture
def touch_root(tmp_path):
    root = tmp_path / "runs"
    for demos, base in (("teleop", 300), ("noisy", 150), ("scripted", 120)):
        for suffix, gain in (("", 0), ("_taxels_force", 20)):
            for seed, off in ((42, 0), (43, 12), (44, -9)):
                make_run(root, f"nut_thread_pi05_lora_{demos}{suffix}_seed{seed}", {0: 0, 200: base // 4 + off, 400: base // 2 + off + gain, 800: base + off + gain})
    return root


def test_a_touch_suffix_is_split_from_its_demos_type_the_longest_first():
    assert PS.split_demos("noisy_taxels_force") == ("noisy", "taxels_force")
    assert PS.split_demos("teleop_force") == ("teleop", "force")
    assert PS.split_demos("scripted_taxels") == ("scripted", "taxels")
    assert PS.split_demos("teleop") == ("teleop", None) and PS.split_demos("force") == ("force", None)


def test_a_touch_curve_has_the_colour_of_its_baseline_and_comes_right_after_it(touch_root):
    runs, _ = PS.find_runs(touch_root, ["*_seed*"])
    curves = PS.build_curves(runs, [42, 43, 44], "eval_500", N, [])
    assert PS.colors_for(curves) == {"teleop": "#1F5FBF", "noisy": "#E27415", "scripted": "#525863"}      # no fallback colour for `noisy_taxels_force`
    (panel, group), = PS.group_panels(curves)
    assert [c.demos for c in group] == ["teleop", "teleop_taxels_force", "noisy", "noisy_taxels_force", "scripted", "scripted_taxels_force"]
    assert [c.touch for c in group] == [None, "taxels_force"] * 3 and [c.base_demos for c in group][1] == "teleop"


def test_only_the_checkpoints_of_the_grid_are_kept_with_every(touch_root):
    runs, _ = PS.find_runs(touch_root, ["*_seed*"])
    curves = PS.build_curves(runs, [42, 43, 44], "eval_500", N, [])
    thinned = PS.thin(curves, 400)
    assert all(c.steps == [0, 400, 800] for c in thinned) and len(thinned) == len(curves)
    c, t = curves[0], thinned[0]
    assert t.p.shape == (3, 3) and t.mean == pytest.approx(c.mean[[0, 2, 3]]) and t.se == pytest.approx(c.se[[0, 2, 3]])
    assert PS.thin(curves, 1000)[0].steps == [0]                                                                 # 0 is a multiple of every N
    assert len(PS.thin(curves, 7)) == len(curves)                                                                # ... so no curve is dropped


def test_the_command_draws_touch_and_no_touch_of_a_task_together_and_says_which_is_which(touch_root, tmp_path):
    out = tmp_path / "touch"
    assert PS.main(["--runs-root", str(touch_root), "--out", str(out), "--every", "400", "--formats", "png"]) == 0
    assert (out / "overview.png").stat().st_size > 5000
    data = json.loads((out / "curves.json").read_text())["configs"]
    assert data["nut_thread_pi05_lora_noisy_taxels_force"]["touch"] == "taxels_force" and data["nut_thread_pi05_lora_noisy_taxels_force"]["base_demos"] == "noisy"
    assert data["nut_thread_pi05_lora_noisy"]["touch"] is None and data["nut_thread_pi05_lora_noisy"]["steps"] == [0, 400, 800]
    handles = PS.touch_handles(PS.build_curves(PS.find_runs(touch_root, ["*_seed*"])[0], [42, 43, 44], "eval_500", N, []))
    assert [h.get_label() for h in handles] == ["no touch", "E1 taxels + force"]
    with pytest.raises(SystemExit, match="--every must be at least 1"):
        PS.main(["--runs-root", str(touch_root), "--out", str(tmp_path / "o"), "--every", "-5"])


def test_without_touch_runs_the_legend_has_no_pattern_entries(runs_root):
    runs, _ = PS.find_runs(runs_root, ["*_seed*"])
    assert PS.touch_handles(PS.build_curves(runs, [42, 43, 44], "eval_500", N, [])) == []


# -- --color-by touch: one demos type (teleop) with no touch, E1, E2 and E3 on the same panel -----------------------------------------------
@pytest.fixture
def teleop_touch_root(tmp_path):
    root = tmp_path / "runs"
    for suffix, gain in (("", 0), ("_taxels_force", 20), ("_taxels", 30), ("_force", -10)):
        for seed, off in ((42, 0), (43, 12), (44, -9)):
            make_run(root, f"gear_mesh_pi05_lora_teleop{suffix}_seed{seed}", {0: 0, 400: 150 + off + gain, 800: 300 + off + gain})
    return root


def test_one_colour_per_touch_variant_with_the_colours_of_the_slides(teleop_touch_root):
    runs, _ = PS.find_runs(teleop_touch_root, ["*_seed*"])
    curves = PS.build_curves(runs, [42, 43, 44], "eval_500", N, [])
    assert PS.colors_for(curves, "touch") == {None: "#525863", "taxels_force": "#1F5FBF", "taxels": "#2A9D8F", "force": "#E27415"}
    (panel, group), = PS.group_panels(curves)
    assert [c.touch for c in group] == [None, "taxels_force", "taxels", "force"]
    assert [PS.color_of(c, PS.colors_for(curves, "touch"), "touch") for c in group] == ["#525863", "#1F5FBF", "#2A9D8F", "#E27415"]
    assert PS.colors_for(curves[:1]) == {"teleop": "#1F5FBF"}                                    # the default view is unchanged


def test_the_command_draws_the_four_variants_of_teleop_together(teleop_touch_root, tmp_path):
    out = tmp_path / "o"
    assert PS.main(["--runs-root", str(teleop_touch_root), "--out", str(out), "--color-by", "touch", "--anatomy-step", "800", "--formats", "png"]) == 0
    names = {p.name for p in out.iterdir()}
    assert {"overview.png", "per_config.png", "curves.json", "table.md", "anatomy_gear_mesh_pi05_lora_teleop_force_800.png"} <= names
    assert (out / "overview.png").stat().st_size > 5000
    assert set(json.loads((out / "curves.json").read_text())["configs"]) == {f"gear_mesh_pi05_lora_teleop{s}" for s in ("", "_taxels_force", "_taxels", "_force")}


def test_color_by_touch_refuses_curves_that_would_share_a_colour(touch_root, tmp_path):
    with pytest.raises(SystemExit, match="several curves with the same touch variant"):
        PS.main(["--runs-root", str(touch_root), "--out", str(tmp_path / "o"), "--color-by", "touch"])            # teleop, noisy and scripted, each without touch
    assert not (tmp_path / "o").exists()


# -- base, MLP and CNN: `<demos>_cnn_<touch>` is the CNN encoder -----------------------------------------------------------------------------
@pytest.fixture
def encoder_root(tmp_path):
    root = tmp_path / "runs"
    for model in ("pi05", "pi0_fast"):
        for demos in ("teleop", "noisy"):
            for suffix, gain in (("", 0), ("_taxels_force", 20), ("_cnn_taxels_force", 40)):
                if demos == "noisy" and suffix == "_cnn_taxels_force" and model == "pi0_fast":
                    continue                                                                       # a CNN run that does not exist yet
                for seed, off in ((42, 0), (43, 12), (44, -9)):
                    make_run(root, f"gear_mesh_{model}_lora_{demos}{suffix}_seed{seed}", {0: 0, 400: 150 + off + gain, 800: 300 + off + gain})
    for seed, off in ((42, 0), (43, 12), (44, -9)):
        make_run(root, f"gear_mesh_pi05_lora_teleop_taxels_seed{seed}", {0: 0, 400: 150 + off + 5, 800: 300 + off + 5})
        make_run(root, f"gear_mesh_pi05_lora_teleop_cnn_taxels_seed{seed}", {0: 0, 400: 150 + off + 7, 800: 300 + off + 7})
    return root


def test_the_cnn_mark_is_an_encoder_not_a_demos_type_and_the_mlp_is_the_default():
    assert PS.split_variant("teleop") == ("teleop", None, None)
    assert PS.split_variant("teleop_taxels_force") == ("teleop", "mlp", "taxels_force")
    assert PS.split_variant("teleop_cnn_taxels_force") == ("teleop", "cnn", "taxels_force")
    assert PS.split_variant("noisy_cnn_taxels") == ("noisy", "cnn", "taxels")
    assert PS.split_demos("teleop_cnn_taxels_force") == ("teleop", "taxels_force")                      # the demos type and the touch code, whatever the encoder
    assert PS.split_variant("cnn_taxels") == ("cnn", "mlp", "taxels")                                  # `cnn` alone is a demos type name, not the encoder mark
    assert PS.split_variant("cnn") == ("cnn", None, None)


def test_a_cnn_curve_knows_its_encoder_demos_and_touch_code(encoder_root):
    runs, _ = PS.find_runs(encoder_root, ["gear_mesh_pi05_lora_teleop*_seed*"])
    curves = {c.name: c for c in PS.build_curves(runs, [42, 43, 44], "eval_500", N, [])}
    c = curves["gear_mesh_pi05_lora_teleop_cnn_taxels_force"]
    assert (c.base_demos, c.encoder, c.touch) == ("teleop", "cnn", "taxels_force")
    assert curves["gear_mesh_pi05_lora_teleop_taxels_force"].encoder == "mlp" and curves["gear_mesh_pi05_lora_teleop"].encoder is None


def test_one_colour_per_encoder_and_one_panel_per_demos_type_with_its_base_mlp_and_cnn(encoder_root):
    runs, _ = PS.find_runs(encoder_root, ["*_seed*"])
    curves = PS.build_curves(runs, [42, 43, 44], "eval_500", N, [])
    assert PS.colors_for(curves, "encoder") == {None: "#525863", "mlp": "#1F5FBF", "cnn": "#D1495B"}
    panels = PS.group_panels(curves, "encoder")
    assert [PS.panel_title(p) for p, _ in panels] == ["gear mesh pi0.5 · teleop", "gear mesh pi0.5 · noisy", "gear mesh pi0-FAST · teleop", "gear mesh pi0-FAST · noisy"]
    first = panels[0][1]
    assert [(c.encoder, c.touch) for c in first] == [(None, None), ("mlp", "taxels_force"), ("cnn", "taxels_force"), ("mlp", "taxels"), ("cnn", "taxels")]
    assert [(c.encoder, c.touch) for c in panels[3][1]] == [(None, None), ("mlp", "taxels_force")]            # the CNN run that does not exist is simply absent
    assert [PS.color_of(c, PS.colors_for(curves, "encoder"), "encoder") for c in first[:3]] == ["#525863", "#1F5FBF", "#D1495B"]
    assert [PS.panel_title(p) for p, _ in PS.group_panels(curves)] == ["gear mesh pi0.5", "gear mesh pi0-FAST"]  # the other views keep one panel per (task, model)


def test_the_command_draws_base_mlp_and_cnn_together_and_each_separately(encoder_root, tmp_path):
    together, only_cnn, only_mlp = tmp_path / "all", tmp_path / "cnn", tmp_path / "mlp"
    for out, globs in ((together, ["*_teleop_seed*", "*_teleop_taxels_force_seed*", "*_teleop_cnn_taxels_force_seed*"]),
                       (only_cnn, ["*_teleop_seed*", "*_teleop_cnn_taxels_force_seed*"]),
                       (only_mlp, ["*_teleop_seed*", "*_teleop_taxels_force_seed*"])):
        assert PS.main(["--runs-root", str(encoder_root), "--out", str(out), "--color-by", "encoder", "--glob", *globs, "--every", "400", "--formats", "png"]) == 0
        assert (out / "overview.png").stat().st_size > 5000 and (out / "per_config.png").stat().st_size > 5000
    data = json.loads((together / "curves.json").read_text())["configs"]
    assert {k: v["encoder"] for k, v in data.items() if k.startswith("gear_mesh_pi05")} == {"gear_mesh_pi05_lora_teleop": None, "gear_mesh_pi05_lora_teleop_taxels_force": "mlp",
                                                                                           "gear_mesh_pi05_lora_teleop_cnn_taxels_force": "cnn"}
    assert data["gear_mesh_pi05_lora_teleop_cnn_taxels_force"]["base_demos"] == "teleop" and data["gear_mesh_pi05_lora_teleop_cnn_taxels_force"]["steps"] == [0, 400, 800]
    assert not any("cnn" in k for k in json.loads((only_mlp / "curves.json").read_text())["configs"])
    assert not any(k.endswith("_taxels_force") and "cnn" not in k for k in json.loads((only_cnn / "curves.json").read_text())["configs"])
    table = (together / "table.md").read_text().splitlines()[0]
    assert "teleop_cnn_taxels_force" in table and "teleop_taxels_force" in table


def test_the_encoder_view_tells_e1_and_e2_by_the_pattern_and_says_so_in_the_legend(encoder_root):
    runs, _ = PS.find_runs(encoder_root, ["gear_mesh_pi05_lora_teleop*_seed*"])
    curves = PS.build_curves(runs, [42, 43, 44], "eval_500", N, [])
    colors = PS.colors_for(curves, "encoder")
    assert [h.get_label() for h in PS.encoder_handles(curves, colors)] == ["no touch (base)", "MLP", "CNN", "E1 taxels + force", "E2 taxels"]
    only_e1 = [c for c in curves if c.touch in (None, "taxels_force")]
    assert [h.get_label() for h in PS.encoder_handles(only_e1, PS.colors_for(only_e1, "encoder"))] == ["no touch (base)", "MLP", "CNN"]       # one code: no pattern entries


def test_the_default_views_refuse_an_mlp_and_a_cnn_that_look_alike_and_point_to_the_encoder_view(encoder_root, tmp_path):
    """(In the encoder view a duplicate (encoder, touch code) cannot happen: run names are unique and the panel is one demos type.)"""
    with pytest.raises(SystemExit, match="--color-by encoder"):
        PS.main(["--runs-root", str(encoder_root), "--out", str(tmp_path / "o"), "--glob", "gear_mesh_pi05_lora_teleop*_taxels_force_seed*"])
    with pytest.raises(SystemExit, match="--color-by encoder"):
        PS.main(["--runs-root", str(encoder_root), "--out", str(tmp_path / "o"), "--color-by", "touch", "--glob", "gear_mesh_pi05_lora_teleop*_taxels_force_seed*"])
    assert not (tmp_path / "o").exists()


def test_the_default_view_with_a_cnn_only_labels_its_pattern_cnn_and_keeps_the_baseline_colour(encoder_root, tmp_path):
    runs, _ = PS.find_runs(encoder_root, ["gear_mesh_pi05_lora_teleop_seed*", "gear_mesh_pi05_lora_teleop_cnn_taxels_force_seed*"])
    curves = PS.build_curves(runs, [42, 43, 44], "eval_500", N, [])
    assert PS.colors_for(curves) == {"teleop": "#1F5FBF"}                                           # `teleop_cnn` is not a demos type of its own
    assert [h.get_label() for h in PS.touch_handles(curves)] == ["no touch", "E1 taxels + force (CNN)"]
    assert PS.main(["--runs-root", str(encoder_root), "--out", str(tmp_path / "o"), "--glob", "gear_mesh_pi05_lora_teleop_seed*", "gear_mesh_pi05_lora_teleop_cnn_taxels_force_seed*",
                    "--formats", "png"]) == 0


def test_a_palette_gives_the_touch_variants_shades_of_one_colour_and_the_baseline_stays_grey(encoder_root, tmp_path):
    runs, _ = PS.find_runs(encoder_root, ["*_pi05_lora_teleop_seed*", "*_pi05_lora_teleop_cnn_taxels_force_seed*", "*_pi05_lora_teleop_cnn_taxels_seed*"])
    curves = PS.build_curves(runs, [42, 43, 44], "eval_500", N, [])
    assert PS.colors_for(curves, "touch") == {None: "#525863", "taxels_force": "#1F5FBF", "taxels": "#2A9D8F"}              # default palette: the colours of the slides
    rose = PS.colors_for(curves, "touch", "rose")
    assert rose == {None: "#525863", "taxels_force": PS.TOUCH_PALETTES["rose"]["taxels_force"], "taxels": PS.TOUCH_PALETTES["rose"]["taxels"]}
    assert len({v for p in PS.TOUCH_PALETTES.values() for v in p.values()}) == 1 + 3 * 3                                  # one grey, then 3 colours in each of the 3 palettes
    for name in ("blue", "rose"):
        out = tmp_path / name
        assert PS.main(["--runs-root", str(encoder_root), "--out", str(out), "--color-by", "touch", "--palette", name, "--formats", "png",
                        "--glob", "*_pi05_lora_teleop_seed*", "*_pi05_lora_teleop_cnn_taxels_force_seed*", "*_pi05_lora_teleop_cnn_taxels_seed*"]) == 0
        assert (out / "overview.png").stat().st_size > 5000
    with pytest.raises(SystemExit):
        PS.main(["--runs-root", str(encoder_root), "--out", str(tmp_path / "x"), "--palette", "rose"])                    # a palette only goes with --color-by touch


def test_touch_legend_says_mlp_for_a_variant_that_has_no_cnn_version_next_to_cnn_curves(encoder_root):
    for seed, off in ((42, 0), (43, 12), (44, -9)):
        make_run(encoder_root, f"gear_mesh_pi05_lora_teleop_force_seed{seed}", {0: 0, 400: 150 + off + 3, 800: 300 + off + 3})
    runs, _ = PS.find_runs(encoder_root, ["*_pi05_lora_teleop_seed*", "*_pi05_lora_teleop_cnn_taxels_force_seed*", "*_pi05_lora_teleop_cnn_taxels_seed*", "*_pi05_lora_teleop_force_seed*"])
    curves = PS.build_curves(runs, [42, 43, 44], "eval_500", N, [])
    assert [PS.touch_legend_label(curves, t) for t in (None, "taxels_force", "taxels", "force")] == ["no touch", "E1 taxels + force", "E2 taxels", "E3 force (MLP)"]
    mlp = [c for c in curves if c.encoder != "cnn"]
    assert PS.touch_legend_label(mlp, "force") == "E3 force"                                                              # an MLP-only figure keeps the plain label
