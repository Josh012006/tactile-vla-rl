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
    base = dict(max_steps=450, target_force=5.0, tol=0.025, look=4, gripper_tol_mm=1.0, noise_fraction=0.0, action_noise_sigma=0.01, noise_burst_len=4, noise_bursts=3,
                noise_burst_gap=40, noise_start_max=120, min_erased=0.95, video_dir=None)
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
    arrays, info, _ = cw.run_episode(FakeServer(), 3, args_of(noise_fraction=0.5, noise_start_max=60), noisy=True)
    clean_arrays, _, _ = cw.run_episode(FakeServer(), 3, args_of(noise_fraction=0.5), noisy=False)
    assert info["noisy"] and info["noise_steps"] > 0 and arrays["noise"].shape == (len(arrays["actions"]), 7) and (arrays["noise"] != 0).any()
    assert bool(arrays["noisy"]) and not bool(clean_arrays["noisy"]) and not (clean_arrays["noise"] != 0).any()
    json.dumps(info)                                                  # index.jsonl lines must serialise
