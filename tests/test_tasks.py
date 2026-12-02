"""The three FORGE tasks (PegInsert, GearMesh, NutThread) in the pipeline: the task YAMLs, what FORGE calls a success, the SFT experiments, how a run carries its task to the evaluation
and the RL, and the teleop client (its default folder, the yaw keys). CPU only: nothing here starts Isaac Sim (the cluster tests are tests/test_isaac_*.py --isaac)."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from src.envs.task_geometry import SUCCESS_XY, TASKS, success_z, task_geometry

REPO = Path(__file__).resolve().parents[1]
NEW_TASKS = ("gear_mesh", "nut_thread")
PROMPTS = {"gear_mesh": "Mesh the gear with the other gears.", "nut_thread": "Screw the nut onto the bolt."}
FORGE_IDS = {"peg_insert": "Isaac-Forge-PegInsert-Direct-v0", "gear_mesh": "Isaac-Forge-GearMesh-Direct-v0", "nut_thread": "Isaac-Forge-NutThread-Direct-v0"}


def task_yaml(task):
    return yaml.safe_load((REPO / "configs" / "task" / f"{task}_forge.yaml").read_text())


# -- the task YAMLs ------------------------------------------------------------------------------------------------------------------------
def test_the_three_task_yamls_differ_only_in_what_belongs_to_the_task():
    peg = task_yaml("peg_insert")
    for task in NEW_TASKS:
        cfg = task_yaml(task)
        assert cfg["name"] == f"{task}_forge" and cfg["task_name"] == FORGE_IDS[task]
        assert cfg["language_instruction"] == PROMPTS[task] != peg["language_instruction"]
        different = {k for k in set(cfg) | set(peg) if cfg.get(k) != peg.get(k)}
        extra = {"nut_thread": {"robot_friction"}}.get(task, set())                                  # FORGE's nut has a friction of 0.01 (half of the peg's pad friction): its YAML raises the robot's
        assert different == {"name", "task_name", "language_instruction", "max_steps_per_episode"} | extra          # robot, gains, cameras, rate, port: the same, the scripts are the same
    assert task_yaml("gear_mesh")["max_steps_per_episode"] == 300 and task_yaml("nut_thread")["max_steps_per_episode"] == 450      # FORGE's 20 s and 30 s at 15 Hz
    assert peg["max_steps_per_episode"] == 150
    assert len({task_yaml(t)["language_instruction"] for t in TASKS}) == 3


# -- what FORGE calls a success -------------------------------------------------------------------------------------------------------------
def test_the_three_task_yamls_recreate_the_physx_scene_before_every_reset_pass():
    """The start of a (seed, round) is independent of the previous episode only with reset_rebuild 2 + reset_passes 2 (0/24 starts differ on the three tasks,
    measured on the cluster, docs/envs/isaaclab_env.md 7.4): a YAML that loses one of the two keys brings the old residual back without any error."""
    for task in ("peg_insert", *NEW_TASKS):
        cfg = task_yaml(task)
        assert cfg["reset_rebuild"] == 2 and cfg["reset_passes"] == 2, task


def test_the_inserted_flag_of_the_nut_includes_forges_hand_yaw_condition():
    """FORGE's own success for NutThread is `_get_curr_successes(..., check_rot=True)` (factory_env `_get_rewards`, forge_env success prediction): the hand's yaw must
    be below ee_success_yaw. The server's `inserted()` is what ends an episode in success, so it has to ask for it too; the source is read because Isaac Lab cannot run here."""
    import re
    src = (REPO / "src" / "envs" / "isaaclab" / "forge_env.py").read_text()
    body = src[src.index("    def inserted(self):"):]
    body = body[:body.index("    def ", 10)]
    assert re.search(r'check_rot=self\.cfg_task\.name == "nut_thread"', body), body


def test_the_success_height_is_the_hole_depth_for_peg_and_gear_and_the_thread_pitch_for_the_nut():
    fixed = SimpleNamespace(height=0.02, thread_pitch=0.0015)
    assert success_z("peg_insert", fixed, 0.04) == pytest.approx(0.0008)
    assert success_z("gear_mesh", fixed, 0.04) == pytest.approx(0.0008)
    assert success_z("nut_thread", fixed, 0.375) == pytest.approx(0.0015 * 0.375)                          # NOT height * threshold: the nut only goes down by about a pitch
    assert task_geometry("nut_thread", fixed, 0.375) == {"hole_depth": 0.02, "success_xy": SUCCESS_XY, "success_z": pytest.approx(0.0015 * 0.375)}
    assert task_geometry("nut_thread", fixed, 0.375, 0.0)["success_yaw"] == 0.0                                # the nut only: FORGE also asks for the hand yaw below this (rad)
    assert "success_yaw" not in task_geometry("gear_mesh", fixed, 0.04, 0.0) and "success_yaw" not in task_geometry("peg_insert", fixed, 0.04, 0.0)
    with pytest.raises(NotImplementedError, match="known tasks"):
        success_z("other", fixed, 1.0)
    assert set(TASKS) == set(FORGE_IDS)


# -- the SFT experiments of the new tasks ---------------------------------------------------------------------------------------------------
def new_experiments():
    return [f for t in NEW_TASKS for f in sorted((REPO / "configs" / "experiment" / "sft" / t).glob("*.yaml"))]


def test_each_new_task_has_a_pi05_and_a_pi0_fast_experiment_on_its_own_demos_and_its_own_runs_folder():
    from scripts import sft as cli
    from src.algos import sft
    from src.models.interface import ROOT, apply_overrides, load_model_cfg, norm_stats_source
    from src.models.settings import parse_model_settings
    files = new_experiments()
    assert [f"{f.parent.name}/{f.stem}" for f in files] == sorted(f"{t}/{m}_lora_teleop" for t in NEW_TASKS for m in ("pi05", "pi0_fast"))
    for f in files:
        exp = cli.load_experiment(f)
        task = f.parent.name                                                                                # the folder says the task
        model = f.stem.removesuffix("_lora_teleop")
        camel = "".join(p.capitalize() for p in task.split("_"))
        assert exp["name"] == f"{task}_{f.stem}_seed{exp['set']['seed']}" and exp["model"] == model and exp["full"] is False
        assert exp["task"] == f"configs/task/{task}_forge.yaml" and (REPO / exp["task"]).is_file()
        assert exp["demos"] == [f"demos/isaaclab/Forge{camel}_Robotiq_teleop"]
        assert exp["set"]["output_root"] == f"runs/sft/{task}" and exp["set"]["seed"] == 42
        assert sft.load_config(overrides=exp["set"]).output_root == f"runs/sft/{task}"
        cfg = load_model_cfg(model)
        merged = apply_overrides(cfg, cli.model_overrides(cfg, exp["full"], exp["model_set"]))
        settings = parse_model_settings(merged)
        assert settings.any_lora and not settings.active_touch
        stats = norm_stats_source(merged)
        assert stats == (ROOT / "assets" / "norm_stats" / task, f"{model}_teleop")   # THIS task's demonstrations' statistics, not PegInsert's


def test_the_prompt_of_the_demonstrations_has_to_be_the_one_of_the_task_yaml(tmp_path):
    from scripts import sft as cli
    assert cli.check_task(None, ["anything"]) is None                                                       # no task: PegInsert as before, nothing checked
    assert cli.check_task("configs/task/gear_mesh_forge.yaml", [PROMPTS["gear_mesh"]])["task_name"] == FORGE_IDS["gear_mesh"]
    with pytest.raises(SystemExit, match="language_instruction"):
        cli.check_task("configs/task/gear_mesh_forge.yaml", ["Insert the peg into the socket."])           # the demonstrations of another task
    with pytest.raises(SystemExit, match="language_instruction"):
        cli.check_task("configs/task/gear_mesh_forge.yaml", [PROMPTS["gear_mesh"], "another wording"])
    with pytest.raises(SystemExit, match="no task YAML"):
        cli.check_task("configs/task/nope.yaml", [PROMPTS["gear_mesh"]])
    bare = tmp_path / "t.yaml"
    bare.write_text("name: x\n")
    with pytest.raises(SystemExit, match="no `language_instruction`"):
        cli.check_task(str(bare), ["x"])


def test_the_dry_run_of_a_new_task_checks_the_prompt_and_says_the_task_and_the_folder(tmp_path, capsys):
    from scripts import sft as cli
    from test_sft_demos import write_demo
    good, bad = tmp_path / "ForgeGearMesh_Robotiq_teleop", tmp_path / "ForgePegInsert_Robotiq_teleop"
    for folder, prompt in ((good, PROMPTS["gear_mesh"]), (bad, "Insert the peg into the socket.")):
        for i, steps in enumerate((6, 5)):
            write_demo(folder, f"ep_{i:04d}_seed{i}.npz", steps, seed=i, prompt=prompt)
    experiment = str(REPO / "configs/experiment/sft/gear_mesh/pi0_fast_lora_teleop.yaml")
    (tmp_path / "stats" / "pi0_fast_teleop").mkdir(parents=True)                   # the experiment's statistics are computed once the demonstrations exist: a stand-in
    (tmp_path / "stats" / "pi0_fast_teleop" / "norm_stats.json").write_text("{}")
    small = ["--set", "steps=20", "--set", "batch_size=4", "--set", "micro_batch_size=2"]
    stats = ["--model-set", f"norm_stats.dir={tmp_path / 'stats'}"]
    assert cli.main(["--experiment", experiment, "--demos", str(good), "--dry-run", *small, *stats]) == 0
    out = capsys.readouterr().out
    assert "task: configs/task/gear_mesh_forge.yaml" in out and "runs/sft/gear_mesh/gear_mesh_pi0_fast_lora_teleop_seed42" in out and PROMPTS["gear_mesh"] in out
    with pytest.raises(SystemExit, match="language_instruction"):
        cli.main(["--experiment", experiment, "--demos", str(bad), "--dry-run", *small, *stats])
    assert cli.main(["--model", "pi0_fast", "--demos", str(bad), "--dry-run", *small]) == 0               # a probe without a task: nothing to check, as before
    assert "none (PegInsert" in capsys.readouterr().out


def test_an_experiment_task_is_a_path_and_a_resume_takes_the_runs_own(tmp_path):
    from scripts import sft as cli
    bad = tmp_path / "bad.yaml"
    bad.write_text("name: a\nmodel: pi05\ntask: 3\n")
    with pytest.raises(SystemExit, match="`task`"):
        cli.load_experiment(bad)
    file = new_experiments()[0]
    with pytest.raises(SystemExit, match="only --set is accepted"):
        cli.main(["--resume", "x", "--task", "configs/task/gear_mesh_forge.yaml"])
    assert cli.load_experiment(file)["task"].endswith("_forge.yaml")


def test_run_names_and_demo_tags_do_not_depend_on_the_task():
    from scripts import sft as cli
    assert [cli.demos_tag(f"demos/isaaclab/{p}") for p in ("ForgePegInsert_Robotiq_noisy", "ForgeGearMesh_Robotiq_teleop", "ForgeNutThread_Robotiq_scripted", "mine")] == ["noisy", "teleop", "scripted", "mine"]
    name = cli.run_name_of("pi05", ["demos/isaaclab/ForgeNutThread_Robotiq_teleop", "demos/isaaclab/ForgeNutThread_Robotiq_noisy"], "lora")
    assert name.startswith("pi05_teleop+noisy_lora_")


# -- a run knows its task: the evaluation and the RL use the same env YAML, without being told --------------------------------------------------
def make_runs(root):
    for kind, task in (("sft", "peg_insert"), ("sft", "gear_mesh"), ("sft", "probing"), ("rl", "nut_thread"), ("rl", "probing")):
        run = root / "runs" / kind / task / f"{task}_{kind}_run"
        run.mkdir(parents=True)
        (run / "config.json").write_text("{}")
    return root


def test_runs_are_found_by_name_under_every_task_folder_and_the_probes_come_last(tmp_path, monkeypatch):
    from scripts import eval_rl, eval_sft
    from scripts import sft as cli
    root = make_runs(tmp_path)
    for module in (eval_sft, eval_rl, cli):
        monkeypatch.setattr(module, "ROOT", root)
    assert [p.name for p in eval_sft.run_roots("sft")] == ["gear_mesh", "peg_insert", "probing"]
    assert [p.name for p in eval_sft.run_roots("rl")] == ["nut_thread", "probing"]
    assert eval_sft.find_run_dir("gear_mesh_sft_run") == (root / "runs/sft/gear_mesh/gear_mesh_sft_run").resolve()
    assert eval_sft.find_run_dir("peg_insert_sft_run").parent.name == "peg_insert" and eval_sft.find_run_dir("probing_sft_run").parent.name == "probing"
    assert eval_rl.find_rl_run_dir("nut_thread_rl_run").parent.name == "nut_thread"
    assert cli.find_run_dir("gear_mesh_sft_run", "runs/sft/probing") == (root / "runs/sft/gear_mesh/gear_mesh_sft_run").resolve()      # --resume by name: output_root first, then every task folder
    with pytest.raises(SystemExit, match="runs/sft/"):
        eval_sft.find_run_dir("nope")
    with pytest.raises(SystemExit, match="runs/rl/"):
        eval_rl.find_rl_run_dir("nope")


def test_the_env_yaml_is_the_asked_one_then_the_runs_then_peg_insert(tmp_path, monkeypatch):
    from scripts import eval_sft
    monkeypatch.setattr(eval_sft, "ROOT", REPO)
    assert eval_sft.resolve_task_config(None, None) == REPO / eval_sft.DEFAULT_TASK                         # a run that recorded nothing (all the PegInsert runs of before) is PegInsert
    assert eval_sft.resolve_task_config(None, "configs/task/nut_thread_forge.yaml") == REPO / "configs/task/nut_thread_forge.yaml"
    assert eval_sft.resolve_task_config(None, None, "configs/task/gear_mesh_forge.yaml").name == "gear_mesh_forge.yaml"       # the first recorded one
    assert eval_sft.resolve_task_config("configs/task/peg_insert_forge.yaml", "configs/task/nut_thread_forge.yaml").name == "peg_insert_forge.yaml"    # the command line wins
    other = tmp_path / "mine.yaml"
    other.write_text("name: mine\n")
    assert eval_sft.resolve_task_config(str(other)) == other
    with pytest.raises(SystemExit, match="no task YAML"):
        eval_sft.resolve_task_config("configs/task/nope.yaml")


def test_the_sft_evaluation_uses_the_task_its_run_recorded(tmp_path, monkeypatch, capsys):
    from scripts import eval_sft
    from test_eval_sft_script import make_run
    run = make_run(tmp_path)
    seen = []
    original = eval_sft.task_settings
    monkeypatch.setattr(eval_sft, "task_settings", lambda task_config, *a, **k: (seen.append(Path(task_config).name), original(task_config, *a, **k))[1])
    for recorded, expected in ((None, "peg_insert_forge.yaml"), ("configs/task/nut_thread_forge.yaml", "nut_thread_forge.yaml")):
        config = json.loads((run / "config.json").read_text())
        config["task"] = recorded
        (run / "config.json").write_text(json.dumps(config))
        assert eval_sft.main(["--run", str(run), "--dry-run", "--n-episodes", "4", "--envs-per-server", "4", "--output-dir", str(tmp_path / f"out_{expected}")]) == 0
        assert seen[-1] == expected
    assert eval_sft.main(["--run", str(run), "--dry-run", "--n-episodes", "4", "--envs-per-server", "4", "--task-config", "configs/task/gear_mesh_forge.yaml",
                          "--output-dir", str(tmp_path / "out_asked")]) == 0
    assert seen[-1] == "gear_mesh_forge.yaml"                                                               # the command line wins over the run's
    capsys.readouterr()


# -- the teleop client -----------------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def client():
    spec = importlib.util.spec_from_file_location("teleop_client", REPO / "scripts" / "demos" / "teleop_client.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_default_demo_folder_is_the_one_of_the_servers_task(client):
    assert client.default_out_dir("peg_insert") == "demos/isaaclab/ForgePegInsert_Robotiq_teleop"
    assert client.default_out_dir("gear_mesh") == "demos/isaaclab/ForgeGearMesh_Robotiq_teleop"
    assert client.default_out_dir("nut_thread") == "demos/isaaclab/ForgeNutThread_Robotiq_teleop"
    assert client.default_out_dir(None) == client.default_out_dir("peg_insert")                             # a server that does not say: the PegInsert one it always was


def test_yaw_is_a_rotation_about_the_vertical_counter_clockwise_seen_from_above(client):
    q = client.yaw_quat(np.pi / 2)
    assert np.allclose(q, [np.sqrt(0.5), 0, 0, np.sqrt(0.5)])
    rot = client.quat_to_matrix(q)
    assert np.allclose(rot @ [1, 0, 0], [0, 1, 0]) and np.allclose(rot @ [0, 0, 1], [0, 0, 1])           # x -> y, z stays
    hand = np.array([0.0, 1.0, 0.0, 0.0])                                                                   # pointing down (a half turn about x)
    turned = client.quat_mul(client.yaw_quat(0.3), hand)
    assert np.isclose(np.linalg.norm(turned), 1.0)
    assert np.allclose(client.quat_to_matrix(turned), client.quat_to_matrix(client.yaw_quat(0.3)) @ client.quat_to_matrix(hand))     # about the FIXED vertical, applied after the hand's own rotation
    assert np.allclose(client.quat_mul(client.yaw_quat(0.0), hand), hand)


def test_q_and_e_turn_the_hand_by_the_rate_and_fine_and_fast_scale_it(client):
    inp = client.Inputs
    assert client.build_yaw(inp(), 3.0) == 0.0 and not inp().any()
    assert client.build_yaw(inp(yaw_left=True), 3.0) == pytest.approx(np.deg2rad(3.0))
    assert client.build_yaw(inp(yaw_right=True), 3.0) == pytest.approx(-np.deg2rad(3.0))
    assert client.build_yaw(inp(yaw_left=True, yaw_right=True), 3.0) == 0.0
    assert client.build_yaw(inp(yaw_left=True, fine=True), 4.0) == pytest.approx(np.deg2rad(1.0))
    assert client.build_yaw(inp(yaw_right=True, fast=True), 4.0) == pytest.approx(-np.deg2rad(8.0))        # Ctrl: x2 on the yaw (the moves keep x2.5)
    assert inp(yaw_left=True).any() and inp(yaw_right=True).any()                                            # a turn alone is a step


class FakeTeleopEnv:
    def __init__(self):
        self.sent = []

    def reset(self, seed):
        return self._obs()

    def _obs(self):
        return {"observation/exterior_image_1_left": np.zeros((4, 4, 3), np.uint8), "observation/wrist_image_left": np.zeros((4, 4, 3), np.uint8),
                "observation/joint_position": np.zeros(7, np.float32), "observation/gripper_position": np.zeros(1, np.float32), "extra/ft_force": np.zeros(3, np.float32),
                "extra/peg_socket_offset": np.array([0.001, 0.0, 0.002], np.float32)}

    def debug(self, name, **_):
        return {"fingertip_pose": {"quat": [0.0, 1.0, 0.0, 0.0]}, "robot_info": {"name": "fake", "task": "nut_thread"}}[name]

    def teleop_step(self, delta, quat, cmd_gain, max_joint_step, ik_iterations=1):
        self.sent.append((np.asarray(delta), np.asarray(quat)))
        return {"obs": self._obs(), "action": np.zeros(8), "clipped": False, "inserted": False, "terminated": False, "truncated": False}


def test_a_step_sends_the_orientation_held_turned_by_the_yaw_so_far_and_the_demo_says_how_much(client):
    env = FakeTeleopEnv()
    args = SimpleNamespace(view="wrist", flip_x=False, flip_y=False, rotate_deg=0.0, cmd_gain=1.0, max_joint_step=0.05, max_steps=100, out_dir="x")
    session = client.Session(env, args)
    session.start(100)
    hand = np.array([0.0, 1.0, 0.0, 0.0])
    axes_before = [a.copy() for a in session.axes]
    session.step(np.zeros(3))                                                                               # no key: the orientation of the start, exactly (as before Q / E existed)
    assert np.array_equal(env.sent[-1][1], hand) and session.yaw == 0.0
    session.step(np.zeros(3), np.deg2rad(10.0))
    session.step(np.zeros(3), np.deg2rad(5.0))
    assert np.allclose(env.sent[-1][1], client.quat_mul(client.yaw_quat(np.deg2rad(15.0)), hand))           # the yaws add up
    assert not np.allclose(axes_before[0], session.axes[0])                                                 # the wrist camera turned with the hand: so did the mouse directions
    assert session.info()["yaw_deg"] == pytest.approx(15.0, abs=0.05) and session.idle_steps == 1          # a turn is not an idle step; only the first, motionless one is
    session.start(101)
    assert session.yaw == 0.0                                                                               # a new episode starts from the held orientation again


class FakeHand(FakeTeleopEnv):
    """A hand that sends its pose back like the server now does: its wrist stops at `limit` degrees (counter-clockwise), and it drifts `drift_mm` in x at every step
    (what a turned wrist did in yaw_check), on top of the move it was asked for."""

    def __init__(self, limit_deg=53.0, drift_mm=0.5):
        super().__init__()
        self.limit, self.drift = np.deg2rad(limit_deg), drift_mm * 1e-3
        self.pos, self.quat0 = np.zeros(3), np.array([0.0, 1.0, 0.0, 0.0])
        self.quat = self.quat0.copy()

    def debug(self, name, **kw):
        if name == "fingertip_pose":
            return {"pos": self.pos.copy(), "quat": self.quat.copy()}
        return super().debug(name, **kw)

    def teleop_step(self, delta, quat, cmd_gain, max_joint_step, ik_iterations=1):
        from scripts.demos.teleop_client import quat_mul, rotation_since, yaw_quat
        asked = np.deg2rad(rotation_since(self.quat0, quat)[0])
        reached = float(np.clip(asked, -10.0, self.limit))
        self.quat = quat_mul(yaw_quat(reached), self.quat0)
        self.pos = self.pos + np.asarray(delta, dtype=np.float64) + (np.array([self.drift, 0.0, 0.0]) if asked != 0.0 else 0.0)
        out = super().teleop_step(delta, quat, cmd_gain, max_joint_step)
        return {**out, "pose": (self.pos.copy(), self.quat.copy())}


def _hand_session(client, env, **kw):
    args = SimpleNamespace(view="wrist", flip_x=False, flip_y=False, rotate_deg=0.0, cmd_gain=1.0, max_joint_step=0.05, max_steps=1000, out_dir="x",
                           yaw_lead_deg=3.0, pos_lead_mm=3.0, **kw)
    session = client.Session(env, args)
    session.start(100)
    return session


def test_the_commanded_yaw_never_leads_the_hand_by_more_than_the_lead_so_it_cannot_wind_up(client):
    env = FakeHand(limit_deg=53.0)
    session = _hand_session(client, env)
    for _ in range(90):                                                                                    # Q held for 90 degrees: the wrist stops at 53
        session.step(np.zeros(3), np.deg2rad(1.0))
    assert session.turned_deg() == pytest.approx(53.0, abs=0.1)
    assert np.rad2deg(session.yaw) == pytest.approx(56.0, abs=0.1)                                         # 53 + the lead of 3, not 90
    assert session.yaw_limited_steps > 30
    for _ in range(3):                                                                                     # E for 3 steps: the hand leaves the limit at once (it used to need ~40)
        session.step(np.zeros(3), -np.deg2rad(1.0))
    assert np.rad2deg(session.yaw) == pytest.approx(53.0, abs=0.1)
    env2 = FakeHand(limit_deg=53.0)
    wound = _hand_session(client, env2)
    wound.args.yaw_lead_deg = 0.0                                                                          # off: the old behaviour
    for _ in range(90):
        wound.step(np.zeros(3), np.deg2rad(1.0))
    assert np.rad2deg(wound.yaw) == pytest.approx(90.0, abs=0.1)


def test_a_turned_hand_is_brought_back_to_where_it_was_but_a_hand_that_never_turned_is_left_alone(client):
    held = _hand_session(client, FakeHand(limit_deg=300.0, drift_mm=0.5))
    for _ in range(60):
        held.step(np.zeros(3), -np.deg2rad(1.0))
    assert np.linalg.norm(held.pos[:2]) * 1000 < 1.0                                                       # 60 steps of 0.5 mm drift = 30 mm if nothing held it
    free = _hand_session(client, FakeHand(limit_deg=300.0, drift_mm=0.5))
    free.args.pos_lead_mm = 0.0
    for _ in range(60):
        free.step(np.zeros(3), -np.deg2rad(1.0))
    assert np.linalg.norm(free.pos[:2]) * 1000 == pytest.approx(30.0, abs=0.5)
    still = _hand_session(client, FakeHand(drift_mm=0.0))
    still.step(np.array([0.002, 0.0, 0.001]))                                                              # no turn: the operator's move, exactly
    assert np.allclose(still.env.sent[-1][0], [0.002, 0.0, 0.001])
    moving = _hand_session(client, FakeHand(limit_deg=300.0, drift_mm=0.5))
    moving.step(np.zeros(3), np.deg2rad(1.0))
    moving.step(np.array([0.004, 0.0, -0.002]), np.deg2rad(1.0))                                           # the operator's own move is not capped by the lead, and z is never corrected
    assert moving.env.sent[-1][0][0] == pytest.approx(0.004 - 0.0005, abs=1e-6) and moving.env.sent[-1][0][2] == pytest.approx(-0.002)
    capped = _hand_session(client, FakeHand(limit_deg=300.0, drift_mm=0.0))
    capped.step(np.zeros(3), np.deg2rad(1.0))
    capped.env.pos = capped.env.pos + [0.02, 0.0, 0.0]                                                     # pushed 20 mm away: the correction is the lead at most (3 mm), not 20
    capped.pos = capped.env.pos.copy()
    capped.step(np.zeros(3), np.deg2rad(1.0))
    assert np.linalg.norm(capped.env.sent[-1][0][:2]) == pytest.approx(0.003, abs=1e-6)


class FakeSinkingHand(FakeHand):
    """FakeHand whose turn also pushes the fingertip down by `sink_mm` per step (what the single IK solve did)."""

    def __init__(self, sink_mm=0.1, **kw):
        super().__init__(drift_mm=0.0, **kw)
        self.sink = sink_mm * 1e-3

    def teleop_step(self, delta, quat, cmd_gain, max_joint_step, ik_iterations=1):
        before = self.quat.copy()
        out = super().teleop_step(delta, quat, cmd_gain, max_joint_step)
        if not np.allclose(before, self.quat) or not np.allclose(self.quat, self.quat0):
            self.pos = self.pos + [0.0, 0.0, -self.sink]
        return {**out, "pose": (self.pos.copy(), self.quat.copy())}


def test_a_turned_hand_keeps_its_height_and_w_s_move_what_is_held(client):
    held = _hand_session(client, FakeSinkingHand(limit_deg=300.0), z_lead_mm=3.0)
    for _ in range(60):
        held.step(np.zeros(3), -np.deg2rad(1.0))
    assert abs(held.pos[2]) * 1000 < 0.5                                                                   # 60 steps of 0.1 mm = 6 mm of sinking if nothing held it
    free = _hand_session(client, FakeSinkingHand(limit_deg=300.0), z_lead_mm=0.0)
    for _ in range(60):
        free.step(np.zeros(3), -np.deg2rad(1.0))
    assert free.pos[2] * 1000 == pytest.approx(-6.0, abs=0.3)                                              # off: the old behaviour
    moving = _hand_session(client, FakeSinkingHand(limit_deg=300.0), z_lead_mm=3.0)
    moving.step(np.zeros(3), -np.deg2rad(1.0))
    z0 = moving.pos[2]
    for _ in range(10):
        moving.step(np.array([0.0, 0.0, -0.001]), -np.deg2rad(1.0))                                        # S held while turning: it goes down by what was asked, not held back
    assert (moving.pos[2] - z0) * 1000 == pytest.approx(-10.0, abs=1.0)
    still = _hand_session(client, FakeSinkingHand(sink_mm=0.0), z_lead_mm=3.0)
    still.step(np.array([0.0, 0.0, -0.002]))                                                               # no turn: the operator's move, exactly
    assert still.env.sent[-1][0][2] == pytest.approx(-0.002)
    capped = _hand_session(client, FakeSinkingHand(sink_mm=0.0, limit_deg=300.0), z_lead_mm=3.0)
    capped.step(np.zeros(3), np.deg2rad(1.0))
    capped.env.pos = capped.env.pos + [0.0, 0.0, -0.02]                                                    # pushed 20 mm down: the correction is the lead at most
    capped.pos = capped.env.pos.copy()
    capped.step(np.zeros(3), np.deg2rad(1.0))
    assert capped.env.sent[-1][0][2] == pytest.approx(0.003, abs=1e-6)


def test_a_server_that_does_not_send_the_pose_gets_no_guard_and_no_stale_correction(client):
    env = FakeTeleopEnv()                                                                                  # its fingertip_pose has no position and its steps no pose
    args = SimpleNamespace(view="wrist", flip_x=False, flip_y=False, rotate_deg=0.0, cmd_gain=1.0, max_joint_step=0.05, max_steps=100, out_dir="x",
                           yaw_lead_deg=3.0, pos_lead_mm=3.0)
    session = client.Session(env, args)
    session.start(100)
    for _ in range(10):
        session.step(np.zeros(3), np.deg2rad(5.0))
    assert np.rad2deg(session.yaw) == pytest.approx(50.0, abs=0.01) and session.yaw_limited_steps == 0
    assert all(np.allclose(d, 0.0) for d, _ in env.sent)


def test_forge_yaw_reads_the_euler_yaw_of_the_hand_and_wraps_it_as_forge_does(client):
    q0 = client.quat_mul(client.yaw_quat(1.83), np.array([0.0, 1.0, 0.0, 0.0]))                           # hand_init_orn of NutThread: roll pi, yaw 1.83 (~105 deg)
    assert client.forge_yaw(q0) == pytest.approx(1.83, abs=1e-6)
    assert client.forge_yaw(client.quat_mul(client.yaw_quat(-2.5), q0)) == pytest.approx(1.83 - 2.5, abs=1e-6)     # E by 143 deg: below 0, FORGE's success side
    assert client.forge_yaw(client.quat_mul(client.yaw_quat(-1.83), q0)) == pytest.approx(0.0, abs=1e-6)          # E by the start yaw: the boundary
    assert client.forge_yaw(client.quat_mul(client.yaw_quat(-4.0), q0)) < 0.0                                     # E by 229 deg: still wrapped (above 235 deg = negative)
    assert client.forge_yaw(client.quat_mul(client.yaw_quat(-4.5), q0)) == pytest.approx(2 * np.pi - 2.67, abs=1e-6)   # E by 258 deg: past the wrap, positive again: not a success
    assert client.forge_yaw(client.quat_mul(client.yaw_quat(0.5), q0)) == pytest.approx(2.33, abs=1e-6)          # Q: more positive


def test_the_long_demo_warning_follows_the_episode_length_of_the_task(client):
    source = Path(client.__file__).read_text()
    assert client.SOFT_LIMIT_FRACTION == 0.6 and int(round(client.SOFT_LIMIT_FRACTION * 150)) == 90      # PegInsert keeps the 90 it always had
    assert [int(round(client.SOFT_LIMIT_FRACTION * n)) for n in (300, 450)] == [180, 270]                # GearMesh, NutThread
    assert '"--soft-limit-steps", type=int, default=0' in source                                         # 0 = derived from the server's episode length
    assert "args.soft_limit_steps = args.soft_limit_steps or int(round(SOFT_LIMIT_FRACTION * args.max_steps))" in source


# -- scripts/demos/yaw_check.py: the yaw test of the teleop client, without a PC ------------------------------------------------------------
def test_the_swing_twist_split_reads_the_yaw_and_the_tilt_of_a_rotation():
    from scripts.demos import yaw_check as Y
    q0 = np.array([0.0, 1.0, 0.0, 0.0])                                                                     # the hand pointing down
    assert Y.rotation_since(q0, q0) == pytest.approx((0.0, 0.0), abs=1e-6)
    yaw, tilt = Y.rotation_since(q0, Y.quat_mul(Y.yaw_quat(np.deg2rad(30.0)), q0))
    assert (yaw, tilt) == pytest.approx((30.0, 0.0), abs=1e-6)
    yaw, tilt = Y.rotation_since(q0, Y.quat_mul(Y.yaw_quat(np.deg2rad(-20.0)), q0))
    assert yaw == pytest.approx(-20.0, abs=1e-6)
    tilted = Y.quat_mul(np.array([np.cos(np.deg2rad(5.0)), np.sin(np.deg2rad(5.0)), 0.0, 0.0]), q0)           # 10 degrees about x
    assert Y.rotation_since(q0, tilted) == pytest.approx((0.0, 10.0), abs=1e-6)
    assert Y.schedule(9.0, 3.0) == [3.0, 6.0, 9.0, 6.0, 3.0, 0.0] and Y.schedule(-6.0, 3.0) == [-3.0, -6.0, -3.0, 0.0]


class FakeYawEnv:
    """A hand whose wrist follows the commanded yaw exactly (the action is the next joint target), holding an object 20 mm from its axis."""
    prompt = "p"

    def __init__(self, *_a, **_k):
        self.yaw = 0.0
        self.q0 = np.array([0.0, 1.0, 0.0, 0.0])

    def _obs(self):
        off = 0.02 * np.array([np.cos(self.yaw), np.sin(self.yaw), 0.0]) + [0.0, 0.0, 0.01]
        img = np.zeros((224, 224, 3), np.uint8)
        return {"observation/exterior_image_1_left": img, "observation/wrist_image_left": img, "extra/peg_socket_offset": off.astype(np.float32), "extra/ft_force": np.zeros(3, np.float32)}

    def reset(self, seed):
        return self._obs()

    def observation(self):
        return self._obs()

    def status(self):
        return SimpleNamespace(done=False, success=False)

    def debug(self, kind, **kw):
        from scripts.demos import yaw_check as Y
        if kind == "robot_info":
            return {"name": "fake", "task": "nut_thread"}
        if kind == "fingertip_pose":
            return {"quat": Y.quat_mul(Y.yaw_quat(self.yaw), self.q0), "pos": np.zeros(3)}
        assert kind == "ik_joint_target"
        target = np.asarray(kw["target_quat"], dtype=np.float64).reshape(4)
        goal = np.deg2rad(Y.rotation_since(self.q0, target)[0])                                              # the wrist joint turns by the yaw
        q = np.zeros(7)
        q[6] = self.yaw
        goal_q = q.copy()
        goal_q[6] = goal
        return {"q_now": q.reshape(1, 7), "q_target": goal_q.reshape(1, 7)}

    def step(self, action):
        self.yaw = float(action[6])


def test_the_yaw_check_follows_the_command_and_reports_the_object_drift(tmp_path, monkeypatch, capsys):
    from scripts.demos import yaw_check as Y
    monkeypatch.setattr(Y, "SingleEnv", FakeYawEnv)
    pytest.importorskip("imageio")
    assert Y.main(["--out", str(tmp_path), "--rate-deg", "3", "--total-deg", "15", "--settle-steps", "2"]) == 0
    out = capsys.readouterr().out
    assert "the hand follows, with the right sign" in out and "vertical axis kept" in out and "task nut_thread" in out
    summary = json.loads((tmp_path / "yaw_check.json").read_text())
    assert summary["top"]["yaw"] == pytest.approx(15.0, abs=0.1) and summary["end"]["yaw"] == pytest.approx(0.0, abs=0.1)
    assert summary["top"]["object_mm"] > 1.0                                                                   # the object 20 mm off axis moves when the hand turns
    assert summary["clipped_steps"] > 0                                                                       # 3 degrees = 0.0524 rad is above the 0.05 rad clip of a joint target: the check says so
    assert (tmp_path / "yaw_check.mp4").is_file() and (tmp_path / "yaw_top.png").is_file()


def test_the_yaw_check_takes_the_clip_mode_and_the_held_position_and_reports_the_peaks(tmp_path, monkeypatch, capsys):
    from scripts.demos import yaw_check as Y
    monkeypatch.setattr(Y, "SingleEnv", FakeYawEnv)
    pytest.importorskip("imageio")
    for clip, hold in (("joint", False), ("scale", True)):
        out_dir = tmp_path / f"{clip}_{hold}"
        assert Y.main(["--out", str(out_dir), "--rate-deg", "3", "--total-deg", "15", "--settle-steps", "2", "--clip", clip] + (["--hold-position"] if hold else [])) == 0
        summary = json.loads((out_dir / "yaw_check.json").read_text())
        assert summary["clip"] == clip and summary["hold_position"] is hold
        assert summary["peak"]["object_mm"] >= summary["top"]["object_mm"] > 1.0 and summary["peak"]["yaw"] == pytest.approx(15.0, abs=0.5)
        assert f"clip {clip}" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        Y.main(["--out", str(tmp_path / "x"), "--clip", "other"])


def test_the_yaw_check_writes_the_drift_axis_by_axis_and_takes_the_number_of_ik_solves(tmp_path, monkeypatch, capsys):
    from scripts.demos import yaw_check as Y
    seen = []

    class Env(FakeYawEnv):
        def debug(self, kind, **kw):
            if kind == "ik_joint_target":
                seen.append(kw.get("ik_iterations"))
            return super().debug(kind, **kw)

    monkeypatch.setattr(Y, "SingleEnv", Env)
    pytest.importorskip("imageio")
    assert Y.main(["--out", str(tmp_path), "--rate-deg", "3", "--total-deg", "9", "--settle-steps", "1", "--ik-iterations", "3"]) == 0
    summary = json.loads((tmp_path / "yaw_check.json").read_text())
    assert summary["ik_iterations"] == 3 and set(seen) == {3}
    assert {"dx_mm", "dy_mm", "dz_mm"} <= set(summary["top"]) and {"dx_mm", "dy_mm", "dz_mm"} <= set(summary["steps"][0])
    assert "fingertip drift at the top" in capsys.readouterr().out


# -- the damped IK, solved again for what the first solve left (src/envs/backend.py refined_dq) ---------------------------------------------
def test_more_ik_solves_leave_less_translation_when_the_hand_is_only_asked_to_turn():
    from src.envs.backend import refined_dq
    rng = np.random.default_rng(3)
    jac = rng.normal(size=(6, 7)) * np.array([[0.5]] * 3 + [[1.0]] * 3)               # the translation rows and the rotation rows are coupled
    solve = lambda e: jac.T @ np.linalg.solve(jac @ jac.T + 0.1 ** 2 * np.eye(6), e)    # FORGE's damped least squares, lambda 0.1
    error = np.array([0.0, 0.0, 0.0, 0.0, 0.0, np.deg2rad(1.0)])                       # a pure turn about the vertical
    stray = []
    for n in (1, 2, 3, 6):
        dq = refined_dq(error, jac, solve, n)
        stray.append(float(np.linalg.norm((jac @ dq)[:3])))
    assert stray[0] > 0.0 and all(b < a for a, b in zip(stray, stray[1:]))               # the translation the turn caused shrinks with every solve
    assert stray[-1] < 0.3 * stray[0]
    assert np.allclose(refined_dq(error, jac, solve, 1), solve(error)) and np.allclose(refined_dq(error, jac, solve, 0), solve(error))    # 1 (or less) = FORGE's single solve
    batch = np.stack([error, 2 * error])                                                 # batched: (N, 6) with (N, 6, 7), and a Jacobian with more columns than joints
    jac_batch = np.stack([np.hstack([jac, np.zeros((6, 2))])] * 2)
    solve_batch = lambda e: np.einsum("nji,njk,nk->ni", jac_batch[..., :7], np.linalg.inv(jac_batch[..., :7] @ jac_batch[..., :7].transpose(0, 2, 1) + 0.01 * np.eye(6)), e)
    assert refined_dq(batch, jac_batch, solve_batch, 3).shape == (2, 7)


# -- scripts/demos/tmp_thread_check.py (TEMPORARY): the nut turned with nobody on the keys ---------------------------------------------------
class FakeThreadEnv:
    """A hand that follows its joint targets exactly (joints 0-2 = position, joint 6 = yaw), holding a nut 24 mm above the target plane and 3 / -2 mm off the bolt axis;
    a turn pushes the fingertip down by 0.1 mm per step divided by the number of IK solves (the damping's coupling)."""
    prompt = "p"

    def __init__(self, *_a, **_k):
        self.reset(0)

    def reset(self, seed):
        self.pos, self.yaw, self.q0 = np.array([0.5, 0.0, 0.2]), 0.0, np.array([0.0, 1.0, 0.0, 0.0])
        return self.observation()

    def observation(self):
        off = np.array([0.003, -0.002, 0.024]) + (self.pos - [0.5, 0.0, 0.2])
        return {"extra/peg_socket_offset": off.astype(np.float32), "extra/ft_force": np.zeros(3, np.float32)}

    def status(self):
        inserted = bool(self.observation()["extra/peg_socket_offset"][2] < 0.00075 and np.rad2deg(self.yaw) < -95.0)       # FORGE: z below 0.75 mm and the hand yaw past the start
        return SimpleNamespace(done=False, inserted=inserted)

    def debug(self, kind, **kw):
        from scripts.demos import yaw_check as Y
        if kind == "robot_info":
            return {"name": "fake", "task": "nut_thread"}
        if kind == "fingertip_pose":
            return {"quat": Y.quat_mul(Y.yaw_quat(self.yaw), self.q0), "pos": self.pos.copy()}
        assert kind == "ik_joint_target"
        goal = np.deg2rad(Y.rotation_since(self.q0, np.asarray(kw["target_quat"], dtype=np.float64).reshape(4))[0])
        q = np.concatenate([self.pos, [0.0, 0.0, 0.0, self.yaw]])
        move = np.zeros(7)
        move[:3] = np.asarray(kw["delta_pos"], dtype=np.float64).reshape(3)
        move[6] = goal - self.yaw
        if abs(move[6]) > 1e-9:
            move[2] -= 1e-4 / kw["ik_iterations"]
        return {"q_now": q.reshape(1, 7), "q_target": (q + move).reshape(1, 7)}

    def step(self, action):
        self.pos, self.yaw = np.asarray(action[:3], dtype=np.float64), float(action[6])


def test_the_temporary_thread_check_tells_a_drift_from_a_thread(tmp_path, monkeypatch, capsys):
    from scripts.demos import tmp_thread_check as T
    monkeypatch.setattr(T, "SingleEnv", FakeThreadEnv)
    assert T.main(["--out", str(tmp_path), "--configs", "1", "6", "1+holdz", "--total-deg", "110", "--air-deg", "20", "--fit-deg", "20", "--settle-steps", "3"]) == 0
    out = capsys.readouterr().out
    result = json.loads((tmp_path / "tmp_thread_check.json").read_text())
    by = {s["label"]: s for s in result["summaries"]}
    assert set(by) == {"air 1", "thread 1", "air 6", "thread 6", "air 1+holdz", "thread 1+holdz", "success push 2", "success push 4", "success push 2 + S 0.3"}
    assert by["air 1"]["descent_mm_per_deg"] == pytest.approx(0.1, abs=0.005) and by["thread 6"]["descent_mm_per_deg"] == pytest.approx(0.1 / 6, abs=0.005)
    assert by["thread 1"]["verdict"].startswith("descent far above") and by["thread 6"]["verdict"].startswith("in between")
    assert abs(by["thread 1+holdz"]["descent_mm_per_deg"]) < 0.002 and by["thread 1+holdz"]["verdict"].startswith("no descent")      # holding z cancels the drift (and would cancel a thread too: the table says it)
    assert by["thread 1"]["reached_plane"] is True and by["thread 1"]["nut_offset_z_start_mm"] < 1.0                                  # the descent did what W / S do, xy first
    assert by["thread 1"]["settle_creep_mm"] == pytest.approx(0.0, abs=1e-6) and by["air 1"]["turned_deg"] == pytest.approx(-20.0, abs=0.1)
    good = by["success push 2"]                                                                              # the demo protocol: centred, pushed to the plane, turned with z held
    assert good["success"] is True and good["longest_inserted_run"] >= 5 and good["reached_plane"] is True and good["nut_offset_z_start_mm"] < 0.3
    assert good["verdict"].startswith("FORGE success reached and kept")
    assert by["success push 2 + S 0.3"]["nut_offset_z_end_mm"] < good["nut_offset_z_end_mm"] - 10.0                       # S held 0.3 mm per step for 110 steps goes down 33 mm: the check reports it
    assert "TEMPORARY" in out and "verdict" in out and "success push 2" in out and (tmp_path / "tmp_thread_check.json").is_file()
    assert T.parse_config("3") == (3, False) and T.parse_config("1+holdz") == (1, True)


# -- scripts/probe_long_run.py: who flew away --------------------------------------------------------------------------------------------
def test_the_long_run_probe_tells_an_object_that_left_the_hand_from_a_fixed_asset_that_moved():
    from scripts import probe_long_run as L
    T, N = 40, 4
    tip = np.zeros((T, N, 3))
    held = np.zeros((T, N, 3))
    offset = np.full((T, N, 3), 0.01)
    width = np.full((T, N), 0.02)
    held[25:, 1] = [4.0, 0.0, 0.0]                  # env 1: the object leaves in one step, the hand stays
    offset[25:, 1] = [4.0, 0.0, 0.0]
    offset[30:, 2] = [0.0, 5.0, 0.0]                # env 2: the object stays in the hand, the socket moves away
    tip[20:, 3] = [0.0, 0.0, 1.0]                   # env 3: the hand itself goes away, with the object
    held[20:, 3] = [0.0, 0.0, 1.0]
    offset[20:, 3] = [0.0, 0.0, 0.4]
    r = L.diagnose(offset, held, tip, width, threshold=0.3, max_steps=20)
    assert sorted(r["envs"]) == ["1", "2", "3"] and r["max_offset_m"] == pytest.approx(5.0)
    assert r["envs"]["1"]["first_step"] == 25 and r["envs"]["1"]["jump_m_in_one_step"] == pytest.approx(4.0 - np.linalg.norm([0.01] * 3), abs=1e-6)
    assert "held object left the hand" in r["envs"]["1"]["who"] and r["envs"]["1"]["episode"] == 1 and r["envs"]["1"]["episode_step_if_full_episodes"] == 5
    assert "FIXED asset" in r["envs"]["2"]["who"]
    assert "hand itself moved" in r["envs"]["3"]["who"]
    assert len(r["envs"]["1"]["record"]) == 12 + 1 + 5 and r["envs"]["1"]["record"][12]["step"] == 25
    assert L.first_exceedance(np.linalg.norm(offset, axis=-1), 0.3) == [None, 25, 30, 20]


def test_friction_overrides_the_task_cfg_values_that_forge_applies_and_leaves_the_rest():
    from src.envs.isaaclab.robots import apply_friction
    task = SimpleNamespace(robot_cfg=SimpleNamespace(friction=0.75), held_asset_cfg=SimpleNamespace(friction=0.01), fixed_asset_cfg=SimpleNamespace(friction=0.75))
    apply_friction(task, robot=2.5)
    assert (task.robot_cfg.friction, task.held_asset_cfg.friction, task.fixed_asset_cfg.friction) == (2.5, 0.01, 0.75)
    apply_friction(task, held=0.5)
    assert (task.robot_cfg.friction, task.held_asset_cfg.friction) == (2.5, 0.5)
    apply_friction(task)                                                                              # nothing asked, nothing changed
    assert (task.robot_cfg.friction, task.held_asset_cfg.friction, task.fixed_asset_cfg.friction) == (2.5, 0.5, 0.75)
    with pytest.raises(ValueError, match="> 0"):
        apply_friction(task, robot=0.0)


def test_the_material_summary_ignores_the_shapes_an_asset_does_not_have():
    from src.envs.isaaclab.robots import material_summary
    props = np.zeros((2, 4, 3))                                     # 2 instances, room for 4 shapes, 2 used
    props[:, 0] = (0.75, 0.75, 0.0)
    props[:, 1] = (1.5, 1.0, 0.0)
    m = material_summary(props)
    assert m["shapes"] == 4 and m["static"] == (0.75, 1.125, 1.5) and m["dynamic"] == (0.75, 0.875, 1.0)
    assert material_summary(np.zeros((3, 2, 3))) == {"shapes": 0, "static": None, "dynamic": None}
