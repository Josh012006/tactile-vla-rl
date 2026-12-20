"""The scripted wipe: the controller against a simple plant, and the collector against a fake env server. Pure (no GPU, no Isaac)."""
import json
import types

import numpy as np

from scripts.demos import collect_whiteboard_demos as cw
from src.envs.whiteboard.controller import SweepController
from src.envs.whiteboard.ink import InkBoard

BOX = (-0.18, 0.18, -0.10, 0.10)
MIN_FORCE = 3.0


def new_board():
    board = InkBoard(1, (0.60, 0.40), 0.005, BOX, 0.01, (4, 7), (0.03, 0.015), MIN_FORCE)
    board.ink[:] = False
    board.ink[0][(board.cell_x >= BOX[0]) & (board.cell_x <= BOX[1]) & (board.cell_y >= BOX[2]) & (board.cell_y <= BOX[3])] = True
    board.initial_cells[:] = int(board.ink[0].sum())
    return board


class Plant:
    """The arm as the probe measured it: follows ~36 % of the lateral move per step; the vertical offset becomes a force of 1450 N per m."""

    def __init__(self, pos0=(-0.2, -0.15), yaw=0.3):
        self.pos, self.yaw, self.force = np.array(pos0, float), yaw, 0.0
        self.board = new_board()

    def step(self, delta):
        self.pos = self.pos + 0.36 * delta[:2]
        self.force = max(0.0, -1450.0 * float(delta[2]))
        self.board.erase(self.pos[None], np.array([self.yaw]), np.array([self.force]))


def test_the_controller_follows_its_path_presses_near_the_target_and_erases_the_writing():
    plant = Plant()
    ctrl = SweepController(BOX, [plant.yaw], target_force=5.0)
    forces = []
    for k in range(1500):
        if ctrl.done:
            break
        plant.step(ctrl.delta(plant.pos[None], np.array([plant.force]))[0])
        forces.append(plant.force)
    assert ctrl.done and k < 800
    assert plant.board.erased_fraction()[0] > 0.98
    assert abs(np.mean(forces[50:]) - 5.0) < 0.5


def test_each_environment_gets_its_own_path_from_its_own_yaw():
    ctrl = SweepController(BOX, [np.radians(0), np.radians(90)])
    assert ctrl.rows_along == ["y", "x"] and ctrl.n == 2
    out = ctrl.delta(np.zeros((2, 2)), np.array([5.0, 5.0]))
    assert out.shape == (2, 3) and np.abs(out[:, :2]).max() <= 0.04 + 1e-12


def test_the_pressure_offset_stays_inside_its_limits_when_nothing_presses():
    ctrl = SweepController(BOX, [0.0])
    for _ in range(500):
        out = ctrl.delta(np.zeros((1, 2)), np.array([0.0]))
    assert -0.02 <= out[0, 2] <= 0.004


class FakeServer:
    """What collect_whiteboard_demos needs of SingleEnv, with the Plant behind it. q_target[:3] carries the IK's delta, the step reads it back."""
    prompt, max_steps = "wipe the board", 450

    def __init__(self):
        self.plant, self.t, self.height, self.done, self.last_dz = None, 0, 0.02, False, 0.0

    def reset(self, seed):
        self.plant, self.t, self.height, self.done = Plant(yaw=0.2 + 0.1 * (seed % 3)), 0, 0.02, False
        return self.observation()

    def observation(self):
        img = np.zeros((8, 8, 3), np.uint8)
        return {"observation/exterior_image_1_left": img, "observation/wrist_image_left": img, "observation/joint_position": np.zeros(7, np.float32),
                "observation/gripper_position": np.zeros(1, np.float32), "extra/ft_force": np.zeros(3, np.float32), "extra/peg_socket_offset": np.zeros(3, np.float32)}

    def step(self, action):
        delta = np.asarray(action[:3], np.float64)
        if np.isclose(delta[2], -cw.DESCEND_STEP):                 # going down to the board
            self.height = max(0.0, self.height - cw.DESCEND_STEP)
            self.plant.force = 6.0 if self.height <= 0.0 else 0.0
        else:
            self.plant.step(delta)
        self.t += 1
        self.done = self.plant.board.erased_fraction()[0] >= 0.999 or self.t >= self.max_steps

    def status(self):
        return types.SimpleNamespace(done=self.done)

    def debug(self, kind, **kw):
        if kind == "finger_width":
            return 0.01
        if kind == "eraser_state":
            return {"pos": self.plant.pos.copy(), "yaw": self.plant.yaw, "normal_force": self.plant.force, "erased_fraction": float(self.plant.board.erased_fraction()[0]),
                    "writing_box": list(BOX), "min_force": MIN_FORCE}
        if kind == "fingertip_pose":
            return {"pos": np.zeros(3), "quat": np.array([0.0, 1.0, 0.0, 0.0])}
        if kind == "ik_joint_target":
            return {"q_target": np.concatenate([np.asarray(kw["delta_pos"], float), np.zeros(4)])}
        raise KeyError(kind)


def args_of(**kw):
    base = dict(max_steps=450, target_force=5.0, tol=0.025, look=4, gripper_tol_mm=1.0, noise_fraction=0.0, action_noise_sigma=0.03, noise_burst_len=5, noise_bursts=8,
                noise_burst_gap=25, noise_start_max=20, min_erased=0.95, video_dir=None)
    return types.SimpleNamespace(**{**base, **kw})


def test_a_scripted_demo_goes_down_then_wipes_and_has_the_arrays_of_the_other_tasks():
    arrays, info, _ = cw.run_episode(FakeServer(), 3, args_of(), noisy=False)
    T = len(arrays["actions"])
    assert info["success"] and info["erased_fraction"] >= 0.95 and info["steps"] == T < 450
    assert info["descend_steps"] > 0 and info["share_pressing"] > 0.9
    assert arrays["actions"].shape == (T, 8) and arrays["joint_position"].shape == (T, 7) and arrays["exterior_image"].shape[0] == T
    assert arrays["eraser_pos"].shape == (T, 2) and arrays["normal_force"].shape == (T,) and (np.diff(arrays["erased_fraction"]) >= -1e-9).all()
    assert (arrays["actions"][:, 7] == 1.0).all() and "noise" not in arrays


def test_a_noisy_demo_keeps_clean_labels_and_records_the_noise_it_sent():
    arrays, info, _ = cw.run_episode(FakeServer(), 3, args_of(noise_fraction=0.5), noisy=True)
    clean_arrays, _, _ = cw.run_episode(FakeServer(), 3, args_of(noise_fraction=0.5), noisy=False)
    assert info["noisy"] and info["noise_steps"] > 0 and arrays["noise"].shape == (len(arrays["actions"]), 7) and (arrays["noise"] != 0).any()
    assert bool(arrays["noisy"]) and not bool(clean_arrays["noisy"]) and not (clean_arrays["noise"] != 0).any()
    json.dumps(info)                                                  # index.jsonl lines must serialise


# ------------------------------------------------------------------------------------------------------------ teleop
from argparse import Namespace  # noqa: E402

import pytest  # noqa: E402

from scripts.demos import teleop_client as tc  # noqa: E402
from src.envs import protocol as P  # noqa: E402
from src.envs.whiteboard import controller as wc  # noqa: E402


def test_the_teleop_client_uses_the_numbers_of_the_scripted_controller():
    assert tc.WB_DESCEND_STEP == cw.DESCEND_STEP
    assert (tc.WB_ZOFF_RANGE, tc.WB_PRESS_GAIN, tc.WB_FORCE_SMOOTHING) == (wc.ZOFF_RANGE, wc.PRESS_GAIN, wc.FORCE_SMOOTHING)


class FakeWhiteboardRemote:
    """What Session needs of RemoteEnv, for the whiteboard: the Plant behind teleop_step, which also returns the eraser state."""
    whiteboard = True

    def __init__(self, clean_after=None):
        self.plant, self.height, self.n, self.clean_after, self.saved, self.calls = Plant(), 0.02, 0, clean_after, [], []

    def _obs(self):
        return {P.EXTERIOR_IMAGE: np.zeros((8, 8, 3), np.uint8), P.WRIST_IMAGE: np.zeros((8, 8, 3), np.uint8), P.JOINT_POSITION: np.zeros(7, np.float32),
                P.GRIPPER_POSITION: np.array([0.9], np.float32), P.FT_FORCE: np.zeros(3, np.float32), P.PEG_SOCKET_OFFSET: np.zeros(3, np.float32)}

    def reset(self, seed):
        self.plant, self.height, self.n = Plant(), 0.02, 0
        return self._obs()

    def debug(self, kind, **kw):
        if kind == "eraser_state":
            return {"pos": self.plant.pos.copy(), "yaw": self.plant.yaw, "normal_force": self.plant.force, "erased_fraction": float(self.plant.board.erased_fraction()[0]),
                    "writing_box": list(BOX), "min_force": MIN_FORCE}
        if kind == "fingertip_pose":
            return {"quat": np.array([0.0, 1.0, 0.0, 0.0], np.float32)}
        return {"name": "fake", "wrist_rot_ros_in_fingertip": [0.6916, -0.1471, -0.1471, 0.6916]}

    def teleop_step(self, delta, quat, gain, max_step, ik_iterations=1, with_eraser=False):
        assert with_eraser
        self.calls.append(np.array(delta))
        if np.isclose(delta[2], -tc.WB_DESCEND_STEP):
            self.height = max(0.0, self.height - tc.WB_DESCEND_STEP)
            self.plant.force = 6.0 if self.height <= 0.0 else 0.0
        else:
            self.plant.step(np.asarray(delta, float))
        self.n += 1
        frac = float(self.plant.board.erased_fraction()[0])
        return {"obs": self._obs(), "action": np.zeros(8, np.float32), "clipped": False, "inserted": frac >= 0.9, "truncated": False,
                "terminated": self.clean_after is not None and self.n >= self.clean_after, "eraser": (self.plant.pos.copy(), self.plant.force, frac)}

    def save_demo(self, out_dir, data, seed, info, success):
        self.saved.append((out_dir, data, seed, info, success))
        return {"file": "ep_0000_seed1.npz", "path": "/x/ep_0000_seed1.npz", "count": 1}


def wb_session(env, **kw):
    args = Namespace(view="wrist", flip_x=False, flip_y=False, rotate_deg=0.0, cmd_gain=1.0, max_joint_step=0.05, max_steps=450, out_dir="demos/isaaclab/Whiteboard_Robotiq_teleop",
                     min_erased=0.95, target_force=5.0, press_assist=True, **kw)
    session = tc.Session(env, args)
    session.prompt = "Wipe the board."
    session.start(1)
    return session


def test_the_pressure_assist_goes_down_then_holds_the_target_force_while_the_operator_only_moves_in_xy():
    session = wb_session(FakeWhiteboardRemote())
    for _ in range(30):
        session.step(np.array([0.002, 0.0, 0.0]))
    forces = [e[1] for e in session.eraser_log]
    assert forces[0] == 0.0 and session.contact and abs(np.mean(forces[-10:]) - 5.0) < 1.0
    assert session.env.calls[0][2] == pytest.approx(-tc.WB_DESCEND_STEP)               # the operator's z (none here) is replaced by the assist


def test_F_ends_a_whiteboard_teleop_demo_and_it_is_kept_only_when_enough_is_erased():
    session = wb_session(FakeWhiteboardRemote())
    assert session.finish() is False                                                                 # nothing done yet: F is ignored
    session.step(np.zeros(3))
    assert session.finish() and session.over and not session.success and session.timed_out          # almost nothing erased: not kept
    env = FakeWhiteboardRemote()
    session = wb_session(env)
    session.step(np.zeros(3))
    env.plant.board.ink[:] = False                                                                   # the board is wiped
    session.step(np.zeros(3))
    assert session.finish() and session.success and session.finished_by_operator and session.info()["finished_by_operator"]


def test_a_saved_whiteboard_teleop_demo_has_the_keys_of_the_other_demos_and_the_eraser_arrays():
    import io
    env = FakeWhiteboardRemote(clean_after=4)
    session = wb_session(env)
    env.plant.board.ink[:] = False                                                                   # wiped from the start: success at the first step that ends the episode
    while not session.over:
        session.step(np.zeros(3))
    assert session.success and session.step_count == 4
    assert session.save()
    out_dir, data, seed, info, ok = env.saved[0]
    z = np.load(io.BytesIO(data))
    assert {"exterior_image", "wrist_image", "joint_position", "gripper_position", "ft_force", "peg_socket_offset", "actions", "prompt", "seed", "eraser_pos", "normal_force",
            "erased_fraction"} <= set(z.files)
    assert z["eraser_pos"].shape == (4, 2) and z["normal_force"].shape == (4,) and info["task"] == "whiteboard_wipe" and info["press_assist"] and ok
    assert out_dir.endswith("Whiteboard_Robotiq_teleop")


def test_the_client_asks_a_whiteboard_server_for_one_success_step_not_five():
    env = tc.RemoteEnv.__new__(tc.RemoteEnv)
    env.whiteboard = True
    env.spec = {"num_envs": 1, "success_hold_steps": 5, "robot": {"gripper_can_open": False}}
    with pytest.raises(SystemExit) as e:
        env.check_server()
    assert "success_hold_steps=1" in str(e.value)
    env.spec["success_hold_steps"] = 1
    env.check_server()
    assert tc.default_out_dir("peg_insert", whiteboard=True) == "demos/isaaclab/Whiteboard_Robotiq_teleop"


def test_teleop_step_returns_the_eraser_state_only_when_asked():
    from fakes import make_manager
    from src.envs.backend import ManagerBackend
    mgr, sim = make_manager(num_envs=1, max_steps=10, hold=1, auto_reset=True)

    def debug(request):
        if request["kind"] == "eraser_state":
            return {"pos": np.array([[0.1, -0.05]]), "yaw": np.array([0.3]), "normal_force": np.array([4.2]), "erased_fraction": np.array([0.4])}
        q_now = np.zeros((1, 7), np.float32)
        return {"q_now": q_now, "q_target": q_now}

    backend = ManagerBackend(mgr, sim.obs_spec(), robot={"name": "fake"}, debug_fn=debug)
    backend.reset({"seed": 0})
    request = {"kind": "teleop_step", "delta_pos": np.zeros((1, 3), np.float32), "target_quat": np.zeros((1, 4), np.float32), "cmd_gain": 1.0, "max_joint_step": 0.05}
    assert "erased_fraction" not in backend.debug(request)
    out = backend.debug({**request, "with_eraser": True})
    assert out["eraser_pos"][0].tolist() == pytest.approx([0.1, -0.05]) and out["normal_force"][0] == pytest.approx(4.2) and out["erased_fraction"][0] == pytest.approx(0.4)


def test_the_noise_repeats_through_the_whole_wipe_never_in_the_descent_and_moves_the_eraser():
    arrays, info, _ = cw.run_episode(FakeServer(), 3, args_of(noise_fraction=1.0), noisy=True)
    noise_steps = np.flatnonzero((arrays["noise"] != 0).any(axis=1))
    first_sweep_step = info["descend_steps"]
    assert noise_steps.min() > first_sweep_step                                       # nothing while the eraser goes down
    assert noise_steps.max() > 0.5 * len(arrays["actions"])                           # still noisy in the second half of the wipe
    assert info["noise_steps"] >= 30 and info["success"]
    assert "mean_dev_noise_mm" in info and "mean_dev_quiet_mm" in info                  # the noise effect is reported (the fake plant is too forgiving to compare them)


def test_teleop_step_sizes_follow_speed_and_hand_given_sizes_win():
    """Whiteboard: every step size is tripled by default; --speed rescales them; a size given by hand is kept; the other tasks stay at speed 1; the descent follows --descend-mm."""
    base = tc.STEP_SIZES
    a = Namespace(speed=None, **{k: None for k in base})
    assert tc.resolve_step_sizes(a, whiteboard=True) == tc.WB_SPEED
    assert all(getattr(a, k) == pytest.approx(v * tc.WB_SPEED) for k, v in base.items())
    b = Namespace(speed=None, **{k: None for k in base})
    assert tc.resolve_step_sizes(b, whiteboard=False) == 1.0
    assert all(getattr(b, k) == pytest.approx(v) for k, v in base.items())
    c = Namespace(speed=2.5, **{k: None for k in base}); c.key_xy_mm = 9.0
    tc.resolve_step_sizes(c, whiteboard=True)
    assert c.key_xy_mm == 9.0 and c.max_xy_mm == pytest.approx(25.0) and c.descend_mm == pytest.approx(10.0)
    session = tc.Session.__new__(tc.Session)
    session.args = Namespace(descend_mm=12.0, target_force=5.0)
    session.eraser, session.min_force, session.contact = (np.zeros(2), 0.0, 0.0), 3.0, False
    assert session.assist_dz() == pytest.approx(-0.012)


def test_exterior_view_directions_never_turn_with_the_hand_but_the_wrist_ones_do():
    """--view exterior: the mouse / arrow directions are those of the exterior camera whatever the hand yaw; --view wrist: they turn with it. W / S and Q / E do not depend on the view."""
    q0 = np.array([0.0, 1.0, 0.0, 0.0])                                    # a hand looking down
    q1 = tc.quat_mul(tc.yaw_quat(np.deg2rad(40.0)), q0)                    # the same hand turned by 40 degrees about the vertical
    ext = Namespace(view="exterior", flip_x=False, flip_y=False, rotate_deg=0.0)
    wrist = Namespace(view="wrist", flip_x=False, flip_y=False, rotate_deg=0.0)
    for a, b in zip(tc.view_axes(ext, q0), tc.view_axes(ext, q1)):
        assert np.allclose(a, b)
    right0, right1 = tc.view_axes(wrist, q0)[0], tc.view_axes(wrist, q1)[0]
    assert np.degrees(np.arccos(np.clip(right0 @ right1, -1.0, 1.0))) == pytest.approx(40.0, abs=1.0)
    inp = Namespace(dx=0, dy=0, fine=False, fast=False, right=False, left=False, forward=False, back=False, up=True, down=False, yaw_left=False, yaw_right=False)
    for view in (ext, wrist):
        delta = tc.build_delta(inp, tc.view_axes(view, q1), 0.3, 12.0, 30.0, 45.0, 6.0)
        assert delta[0] == 0.0 and delta[1] == 0.0 and delta[2] == pytest.approx(0.012)        # up: the vertical of the world, whatever the view


def test_table_view_is_the_table_seen_from_above_fixed_and_aligned_with_the_board():
    """--view table: right / up are the env axes (the board's edges), 'up' is the exterior camera's direction of view snapped to an axis, right = up x vertical, whatever the hand yaw; flips and rotation apply."""
    right, up = tc.table_axes()
    assert np.allclose(right, (0.0, 1.0)) and np.allclose(up, (-1.0, 0.0))                  # default camera: it looks along -x (and -y), so up = -x, right = +y
    assert np.isclose(np.linalg.norm(right), 1.0) and np.isclose(np.linalg.norm(up), 1.0) and np.isclose(right @ up, 0.0)
    assert np.allclose(right, (up[1], -up[0]))                                                # right = up x vertical (seen from above, the same handedness as the exterior image)
    ext_right, ext_up = tc.screen_axes()
    assert right @ ext_right > 0.7 and up @ ext_up > 0.7                                     # the same sides as the exterior image, only snapped to the board's axes
    assert np.allclose(tc.table_axes(flip_x=True)[0], -right) and np.allclose(tc.table_axes(flip_y=True)[1], -up)
    r90, u90 = tc.table_axes(rotate_deg=90.0)
    assert np.allclose(r90, (-1.0, 0.0)) and np.allclose(u90, (0.0, -1.0))
    q0 = np.array([0.0, 1.0, 0.0, 0.0])
    q1 = tc.quat_mul(tc.yaw_quat(np.deg2rad(40.0)), q0)
    view = Namespace(view="table", flip_x=False, flip_y=False, rotate_deg=0.0)
    for a, b in zip(tc.view_axes(view, q0), tc.view_axes(view, q1)):
        assert np.allclose(a, b)
    assert np.allclose(tc.view_axes(view, q0)[0], right) and np.allclose(tc.view_axes(view, q0)[1], up)
    inp = Namespace(dx=0, dy=0, fine=False, fast=False, right=True, left=False, forward=False, back=False, up=False, down=False, yaw_left=False, yaw_right=False)
    delta = tc.build_delta(inp, tc.view_axes(view, q1), 0.3, 12.0, 30.0, 45.0, 6.0)
    assert np.allclose(delta, (0.0, 0.006, 0.0))                                             # the right arrow moves along +y only, 6 mm
    assert tc.view_name("table") == "table (top view)" and tc.view_name("wrist") == "wrist image"
