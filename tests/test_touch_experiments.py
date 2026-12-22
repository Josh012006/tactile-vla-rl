"""The touch experiments (docs/studies/touch_experiments.md): scripts/study/touch_experiments.py writes configs/experiment/sft/<task>/touch/*.yaml, and every file, path and command is checked here.
The point of these tests: a file that is wrong (a path that does not exist, a norm statistics asset that is not the no-touch run's, a switch that is not the experiment's) is found now, not on
the cluster after a job waited in the queue."""
from pathlib import Path

import numpy as np
import pytest
import yaml

from scripts import sft as cli
from scripts.study import touch_experiments as TE
from src.algos import sft
from src.models.interface import ROOT, apply_overrides, load_model_cfg, norm_stats_source
from src.models.settings import parse_model_settings
from src.touch import perturb as PT
from src.touch import stats as ST
from test_sft_demos import write_demo

ALL = list(TE.cells())


def load(task, model, demos, exp):
    return cli.load_experiment(TE.config_path(task, model, demos, exp))


# -- the set of runs ---------------------------------------------------------------------------------------------------------------------
def test_the_design_is_the_agreed_table():
    assert list(TE.EXPERIMENTS) == ["E1", "E2", "E3", "E4", "E5", "E6"]
    assert [TE.EXPERIMENTS[e].code for e in TE.EXPERIMENTS] == ["taxels_force", "taxels", "force", "constant", "robust", "shuffled"]
    flags = {e: (x.taxels, x.force, x.input, x.perturbed, x.demos) for e, x in TE.EXPERIMENTS.items()}
    every = ("teleop", "scripted", "noisy")
    assert flags == {"E1": (True, True, "real", False, every), "E2": (True, False, "real", False, ("teleop",)), "E3": (False, True, "real", False, ("teleop",)),
                     "E4": (True, False, "constant", False, ("teleop",)), "E5": (True, False, "real", True, ("teleop",)), "E6": (True, False, "shuffled", False, ("teleop",))}


def test_there_are_16_configs_per_task_of_seed_42_and_48_in_all():
    assert len(ALL) == len(set(ALL)) == 48
    for task in TE.TASKS:
        mine = [c for c in ALL if c[0] == task]
        assert len(mine) == 16
        assert sum(c[3] == "E1" for c in mine) == 6 and sum(c[3] in ("E2", "E3", "E4", "E5", "E6") for c in mine) == 10          # per task: 3 + 1 + 1 + 1 + 1 + 1 per model and seed
        assert {c[1] for c in mine} == {"pi05", "pi0_fast"}
    assert all(d == "teleop" for _, _, d, e in ALL if e != "E1")
    assert 3 * len(ALL) == 144 and 3 * 16 * 3 == 144                                                      # three seeds: 48 runs per task, 144 for the three tasks


def test_every_config_is_what_the_script_writes_and_the_files_are_all_there():
    assert TE.check_all() == []
    on_disk = sorted(str(p.relative_to(ROOT)) for task in TE.TASKS for p in (ROOT / "configs" / "experiment" / "sft" / task).glob("touch/*.yaml"))          # the whiteboard has its own (tests/test_whiteboard_touch_configs.py)
    assert on_disk == sorted(TE.expected_files())                                                         # no stray file: a rename would leave one behind
    assert TE.main(["--check"]) == 0


def test_the_touch_configs_do_not_hide_in_the_folders_of_the_no_touch_ones():
    flat = {p.parent.name: 0 for p in (ROOT / "configs" / "experiment" / "sft").glob("*/*.yaml")}
    assert set(flat) - {"whiteboard_wipe"} == set(TE.TASKS)          # the whiteboard has its baseline configs (configs/experiment/sft/whiteboard_wipe); its touch ones are in its touch/ and touch_cnn/ subfolders
    assert not [p for p in (ROOT / "configs" / "experiment" / "sft").glob("*/*.yaml") if "touch" in p.name]       # the glob of the no-touch tests sees none of them


# -- one config -------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("task,model,demos,exp", ALL)
def test_the_config_loads_and_says_what_the_experiment_is(task, model, demos, exp):
    e, t = TE.EXPERIMENTS[exp], TE.TASKS[task]
    raw = load(task, model, demos, exp)
    name = f"{task}_{model}_lora_{demos}_{e.code}_seed42"
    assert raw["name"] == name == TE.run_name(task, model, demos, exp) and raw["model"] == model and raw["full"] is False
    assert raw["task"] == t.env_yaml and (ROOT / raw["task"]).is_file()
    assert raw["demos"] == [f"demos/isaaclab/{t.demos_stem}_{demos}"]
    set_ = dict(raw["set"])
    perturb = set_.pop("touch_perturb", None)
    assert set_ == {"output_root": f"runs/sft/{task}", "num_demos": 50, "seed": 42}
    assert cli.name_for_seed(raw["name"], 43) == name.replace("seed42", "seed43")
    cfg = sft.load_config(overrides=raw["set"])                                                           # what scripts/sft.py builds from it
    assert (cfg.num_demos, cfg.seed, cfg.output_root) == (50, 42, f"runs/sft/{task}")
    assert (perturb is not None) == e.perturbed and (cfg.touch_perturb is not None) == e.perturbed
    if perturb:
        assert PT.check_config(perturb)["stats"] == TE.touch_stats_path(task, "teleop") and set(perturb) == set(PT.CONFIG_KEYS)
        assert {k: v for k, v in perturb.items() if k != "stats"} == TE.ROBUST


@pytest.mark.parametrize("task,model,demos,exp", ALL)
def test_the_model_settings_are_the_experiments(task, model, demos, exp):
    e = TE.EXPERIMENTS[exp]
    raw = load(task, model, demos, exp)
    base = load_model_cfg(model)
    cfg = apply_overrides(base, cli.model_overrides(base, raw["full"], raw["model_set"]))
    settings = parse_model_settings(cfg)
    assert settings.any_lora                                                                              # LoRA, as the no-touch run
    assert not settings.vlm.touch.enabled                                                                 # touch enters the action head only
    head = settings.action_head.touch
    assert (head.use_tactile, head.use_force, head.input) == (e.taxels, e.force, e.input)
    assert head.force_mode == "measured" and head.force_signals == ("wrist_force", "grip_effort")         # the measured force, both signals
    assert head.touch_stats == (TE.touch_stats_path(task, demos) if e.input == "constant" else None)
    assert head.dim == (56 if e.taxels else 0) + (4 if e.force else 0)
    assert cfg["load"] == "weight_loader"                                                                 # a model with touch has parameters the checkpoint does not hold
    assert norm_stats_source(cfg) == (ROOT / "assets" / "norm_stats" / task, f"{model}_{demos}")


@pytest.mark.parametrize("task,model,demos", sorted({(t, m, d) for t, m, d, _ in ALL}))
def test_a_touch_run_normalises_like_the_no_touch_run_it_is_compared_with(task, model, demos):
    base = cli.load_experiment(TE.baseline_config_path(task, model, demos))
    assert base["name"] == TE.baseline_run_name(task, model, demos)
    for exp in (e for t, m, d, e in ALL if (t, m, d) == (task, model, demos)):
        raw = load(task, model, demos, exp)
        for key in ("model", "full", "task", "demos"):
            assert raw[key] == base[key]
        assert {k: v for k, v in raw["set"].items() if k != "touch_perturb"} == base["set"]                  # same output root, demonstrations, seed
        assert raw["model_set"]["norm_stats.dir"] == base["model_set"]["norm_stats.dir"] == f"assets/norm_stats/{task}"
        assert raw["model_set"]["norm_stats.asset_id"] == base["model_set"]["norm_stats.asset_id"] == f"{model}_{demos}"
        assert raw["name"] != base["name"] and raw["name"].startswith(base["name"][:-len("_seed42")])        # <baseline name>_<experiment>_seed42 up to the `_lora_` convention


@pytest.mark.parametrize("task,model,demos", sorted({(t, m, d) for t, m, d, _ in ALL}))
def test_the_normalisation_statistics_are_in_place(task, model, demos):
    file = ROOT / "assets" / "norm_stats" / task / f"{model}_{demos}" / "norm_stats.json"
    assert file.is_file(), f"{file}: the touch runs of {task} on {demos} need it (the no-touch run does too)"
    assert "NOT PRODUCED YET" not in (ROOT / TE.config_path(task, model, demos, "E1")).read_text()


def test_the_demonstration_folders_follow_the_names_of_the_no_touch_runs_and_the_tasks_have_their_env_yaml():
    for task, t in TE.TASKS.items():
        assert (ROOT / t.env_yaml).is_file() and t.env_yaml == f"configs/task/{task}_forge.yaml"
        for demos in TE.DEMO_SETS:
            base = cli.load_experiment(TE.baseline_config_path(task, "pi05", demos))
            assert base["demos"] == [t.demos_dir(demos)]


# -- the touch statistics ---------------------------------------------------------------------------------------------------------------
def test_the_touch_statistics_are_named_per_task_and_demonstration_set_and_only_what_uses_them_needs_them():
    users = {(t, m, d, e) for t, m, d, e in ALL if TE.uses_touch_stats(e)}
    assert {e for *_, e in users} == {"E4", "E5"} and len(users) == 12
    for task, model, demos, exp in users:
        assert demos == "teleop"
        raw = load(task, model, demos, exp)
        text = (ROOT / TE.config_path(task, model, demos, exp)).read_text()
        path = f"assets/touch_stats/{task}/teleop.json"
        assert path in text and TE.stats_command(task, "teleop") in text
        assert (raw["model_set"].get("action_head.touch_stats") == path) or (raw["set"]["touch_perturb"]["stats"] == path)
    for task, model, demos, exp in ALL:
        if (task, model, demos, exp) not in users:
            text = (ROOT / TE.config_path(task, model, demos, exp)).read_text()
            assert "assets/touch_stats" not in text                                                                        # a run that reads no statistics does not name a file


def test_the_statistics_command_is_the_one_of_the_cli_and_the_files_it_writes_are_what_the_configs_read(tmp_path):
    from scripts.demos import compute_touch_stats as stats_cli
    for task, t in TE.TASKS.items():
        command = TE.stats_command(task, "teleop")
        assert command == (f"python -m scripts.demos.compute_touch_stats --demos-dir {t.demos_dir('teleop')} --output assets/touch_stats/{task}/teleop.json --max-episodes 50")
    folder = tmp_path / "ForgePegInsert_Robotiq_teleop"
    for i in range(3):
        write_demo(folder, f"ep_{i:04d}_seed{i}.npz", 5, seed=i)
    out = tmp_path / "assets" / "touch_stats" / "peg_insert" / "teleop.json"
    assert stats_cli.main(["--demos-dir", str(folder), "--output", str(out), "--max-episodes", "50"]) == 0
    s = ST.load(out)
    assert s.has("wrist_force", "grip_effort", "taxels")                                                    # everything E4 (constant) and E5 (noise) read
    assert s.constant_vector(("taxels",)).shape == (56,) and s.raw_std("taxels").shape == (56,)


@pytest.mark.parametrize("exp,model", [(e, m) for e in ("E1", "E2", "E3", "E4", "E5", "E6") for m in TE.MODELS])
def test_a_dry_run_of_every_experiment_reads_the_demonstrations_and_checks_the_files(exp, model, tmp_path, capsys):
    """The command that will run on the cluster, with the demonstrations and the statistics replaced by small stand-ins (the real ones are on the cluster): the settings are accepted, the
    touch files are looked for, and what a missing one says is said before anything heavy is loaded."""
    task = "peg_insert"
    file = TE.config_path(task, model, "teleop", exp)
    folder = tmp_path / "ForgePegInsert_Robotiq_teleop"
    for i, steps in enumerate((20, 18, 25)):
        write_demo(folder, f"ep_{i:04d}_seed{i}.npz", steps, seed=i)
    (tmp_path / "norms" / f"{model}_teleop").mkdir(parents=True)
    (tmp_path / "norms" / f"{model}_teleop" / "norm_stats.json").write_text("{}")
    stats = ST.TouchStats.from_arrays({"wrist_force": np.ones((5, 3)), "grip_effort": np.ones(5), "taxels": np.ones((5, 56))}).save(tmp_path / "stats.json")
    small = ["--set", "steps=20", "--set", "batch_size=4", "--set", "micro_batch_size=2", "--set", "wandb_mode=disabled", "--set", "num_demos=0",
             "--model-set", f"norm_stats.dir={tmp_path / 'norms'}"]
    e = TE.EXPERIMENTS[exp]
    if e.input == "constant":
        small += ["--model-set", f"action_head.touch_stats={stats}"]
    if e.perturbed:
        small += ["--set", f"touch_perturb={{stats: {stats}}}"]
    assert cli.main(["--experiment", file, "--demos", str(folder), "--dry-run", *small]) == 0
    out = capsys.readouterr().out
    assert f"runs/sft/{task}/{task}_{model}_lora_teleop_{e.code}_seed42" in out and "task: configs/task/peg_insert_forge.yaml" in out
    if e.input == "constant":
        assert "gets a constant" in out
    if e.perturbed:
        assert "the taxels are altered during the training" in out
    if e.input == "constant" or e.perturbed:                                                          # a touch statistics file that does not exist: the command stops and says what to run
        missing = tmp_path / "no_such_touch_stats.json"                                              # (the repository's own files exist now, so the missing one is made explicit)
        gone = ["--model-set", f"action_head.touch_stats={missing}"] if e.input == "constant" else ["--set", f"touch_perturb={{stats: {missing}}}"]
        with pytest.raises(SystemExit, match="touch statistics not found.*compute_touch_stats"):
            cli.main(["--experiment", file, "--demos", str(folder), "--dry-run", "--set", "steps=20", "--set", "batch_size=4", "--set", "micro_batch_size=2", "--set", "num_demos=0",
                      "--model-set", f"norm_stats.dir={tmp_path / 'norms'}", *gone])


# -- the commands ------------------------------------------------------------------------------------------------------------------------
def test_the_train_commands_are_explicit_about_time_seeds_and_files(capsys):
    assert TE.sft_command("peg_insert", "pi05", "teleop", "E4") == (f"sbatch --time={TE.SFT_TIME} jobs/job_sft_lora.sh --experiment "
                                                                    "configs/experiment/sft/peg_insert/touch/pi05_lora_teleop_constant.yaml")
    assert TE.sft_command("gear_mesh", "pi0_fast", "noisy", "E1", 44, "10:00:00").endswith("pi0_fast_lora_noisy_taxels_force.yaml --set seed=44")
    assert "--time=10:00:00" in TE.sft_command("gear_mesh", "pi0_fast", "noisy", "E1", 44, "10:00:00")
    assert TE.resume_command("nut_thread", "pi05", "teleop", "E5").endswith("--resume runs/sft/nut_thread/nut_thread_pi05_lora_teleop_robust_seed42")
    for command in (TE.sft_command(*c[:3], c[3]) for c in ALL):
        assert "--time=" in command and Path(command.split("--experiment ")[1].split()[0]).suffix == ".yaml" and (ROOT / command.split("--experiment ")[1].split()[0]).is_file()
    TE.main(["--commands", "train", "--task", "peg_insert", "--seeds", "42", "43", "44", "--experiment", "E4", "E5", "E6"])
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 3 * 2 * 3 and all(l.startswith("sbatch --time=") for l in lines)                 # 3 experiments x 2 models x 3 seeds
    assert sum("--set seed=43" in l for l in lines) == 6 and sum("--set seed=" not in l for l in lines) == 6


def test_the_evaluation_commands_are_the_nominal_one_for_everybody_and_the_altered_ones_for_e1_e2_e5_on_teleop(capsys):
    TE.main(["--commands", "eval", "--task", "nut_thread"])
    lines = capsys.readouterr().out.strip().splitlines()
    nominal = [l for l in lines if "--touch-perturb" not in l]
    altered = [l for l in lines if "--touch-perturb " in l]
    assert len(nominal) == 16 and len(altered) == 3 * 2 * 7 == 42                                                # 16 runs; E1, E2, E5 x 2 models x 7 conditions (clean is the nominal one)
    assert all("--n-episodes 500 --seed 42" in l and "--time=" in l for l in lines)
    assert all("--output-dir runs/sft/nut_thread/" in l and "/eval_500_traj" in l and "--save-trajectories" in l for l in nominal)
    for l in altered:
        run = l.split("--run ")[1].split()[0]
        condition = l.split("--touch-perturb ")[1].split()[0]
        assert condition in PT.PRESETS and condition != "clean" and f"--output-dir {run}/eval_500_{condition} " in l
        assert "--touch-stats assets/touch_stats/nut_thread/teleop.json --touch-perturb-seed 0" in l and "--steps 3600 3800 4000" in l
        assert "_teleop_taxels_force_" in run or "_teleop_taxels_seed" in run or "_teleop_robust_" in run         # E1, E2, E5: the teleop ones that read the real taxels
    assert not any(x in l for l in altered for x in ("_teleop_force_seed", "_constant_", "_shuffled_", "_scripted_", "_noisy_"))
    assert len({l.split("--output-dir ")[1].split()[0] for l in lines}) == len(lines)                      # one folder per (run, condition): the protocol holds one condition
    TE.main(["--commands", "eval", "--task", "peg_insert", "--experiment", "E2", "--demos", "teleop", "--conditions", "dead_25", "--steps", "4000", "--time", "03:00:00"])
    (line,) = [l for l in capsys.readouterr().out.strip().splitlines() if "pi05" in l]
    assert line.startswith("sbatch --time=03:00:00 jobs/job_eval_sft.sh") and "--steps 4000" in line and "--touch-perturb dead_25" in line
    assert [c for c in TE.CONDITIONS if c != "clean"] == [c for c in PT.PRESETS if c != "clean"] and TE.CONDITIONS[0] == "clean"


def test_every_eval_option_of_the_commands_exists_in_the_evaluation_script():
    import inspect
    from scripts import eval_sft
    source = inspect.getsource(eval_sft.main)
    for option in ("--run", "--n-episodes", "--seed", "--output-dir", "--steps", "--save-trajectories", "--touch-perturb", "--touch-stats", "--touch-perturb-seed"):
        assert f'"{option}"' in source, option
    train = Path(cli.__file__).read_text()
    for option in ("--experiment", "--resume", "--set", "--model-set"):
        assert f'"{option}"' in train, option


def test_the_header_of_a_config_gives_its_own_commands_and_names_its_comparisons():
    for task, model, demos, exp in ALL:
        text = (ROOT / TE.config_path(task, model, demos, exp)).read_text()
        assert TE.sft_command(task, model, demos, exp) in text
        assert TE.resume_command(task, model, demos, exp) in text and TE.eval_command(task, model, demos, exp) in text
        assert f"# {exp} (" in text and "docs/studies/touch_experiments.md" in text
        assert "Compared with:" in text and TE.EXPERIMENTS[exp].compared in text
        assert yaml.safe_load(text)["name"] == TE.run_name(task, model, demos, exp)


def test_the_script_refuses_nothing_silently(capsys):
    assert TE.main(["--list", "--task", "gear_mesh", "--experiment", "E4"]) == 0
    out = capsys.readouterr().out
    assert out.count("\n") == 3 and "needs assets/norm_stats/gear_mesh/pi05_teleop/norm_stats.json, assets/touch_stats/gear_mesh/teleop.json" in out
    assert "vs gear_mesh_pi0_fast_lora_teleop_seed42" in out
    TE.main(["--commands", "stats"])
    assert capsys.readouterr().out.strip().splitlines() == [TE.stats_command(t, "teleop") for t in TE.TASKS]
