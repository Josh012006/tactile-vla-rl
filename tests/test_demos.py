"""The demonstration tools (scripts/demos, src/envs/demo_store.py, the teleop op of the backend, the video panels). Pure: no GPU, no Isaac Sim.

What cannot be tested here and is (the ops that read the simulator: `ik_joint_target`, `finger_width`, `finger_distance`): the first
`sbatch jobs/job_demos.sh collect --num-episodes 2` on the cluster. Everything around them is tested with a kinematic stand-in of one
environment (FakeDemoEnv: the peg moves by exactly the move that is commanded)."""
import io
import json
import threading
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest

from fakes import make_backend, make_manager
from scripts.demos import collect_waypoint_demos as collect
from scripts.demos import replay_demos
from scripts.demos import teleop_client as tc
from scripts.demos.single_env import SingleEnv, Status
from src.envs import protocol as P
from src.envs import wire
from src.envs.backend import ManagerBackend
from src.envs.demo_store import save_teleop_demo
from src.envs.ws_server import WsEnvServer
from src.eval import video_panels as vp


# ------------------------------------------------------------------------------------------------------------ a stand-in environment
class FakeDemoEnv:
    """What SingleEnv offers, with a kinematic peg: `ik_joint_target` returns q + the commanded move on joints 0-2, `step` moves the peg by
    what the joints moved. FORGE's geometry: offset z = 25 mm is the rim of the hole, inserted = xy < 2.5 mm and z < 12.5 mm."""
    prompt, max_steps = "Insert the peg into the socket.", 150
    task, success_z = "peg_insert", 0.0125

    def __init__(self, *args, hold=5, **kwargs):
        self.hold, self.q, self.offset, self.t, self.run = hold, np.zeros(7), np.zeros(3), 0, 0
        self.last = Status(False, False, False, False, False, 0)

    def reset(self, seed):
        rng = np.random.default_rng(int(seed))
        self.q, self.t, self.run = np.zeros(7), 0, 0
        self.offset = np.array([rng.uniform(-0.01, 0.01), rng.uniform(-0.01, 0.01), 0.030])
        self.last = Status(False, False, False, False, False, 0)
        return self.observation()

    def observation(self):
        return {P.EXTERIOR_IMAGE: np.zeros((8, 8, 3), np.uint8), P.WRIST_IMAGE: np.zeros((8, 8, 3), np.uint8),
                P.JOINT_POSITION: self.q.astype(np.float32), P.GRIPPER_POSITION: np.array([0.9], np.float32),
                P.FT_FORCE: np.zeros(3, np.float32), P.PEG_SOCKET_OFFSET: self.offset.astype(np.float32),
                P.TACTILE: np.zeros((2, 7, 4), np.float32)}

    def plant(self, action):
        """What the arm really does with a joint target (here: exactly it)."""
        return action

    def is_inserted(self):
        return bool(np.hypot(*self.offset[:2]) < 0.0025 and self.offset[2] < self.success_z)

    def step(self, action):
        action = self.plant(np.asarray(action, np.float64))
        self.offset = self.offset + (action[:3] - self.q[:3])
        self.q = action[:7].copy()
        self.t += 1
        inserted = self.is_inserted()
        self.run = self.run + 1 if inserted else 0
        terminated, truncated = self.run >= self.hold, self.t >= self.max_steps and self.run < self.hold
        self.last = Status(terminated or truncated, inserted, terminated, truncated, terminated, self.t)

    def status(self):
        return self.last

    def debug(self, kind, **kw):
        if kind == "finger_width":
            return np.float32(0.0065)
        if kind == "fingertip_pose":
            return {"pos": np.zeros(3, np.float32), "quat": np.array([0.0, 1.0, 0.0, 0.0], np.float32)}
        if kind == "grasp_trace":            # the hand follows the peg down and turns with the step count; the peg turns with it, 1 / 3 as far
            hand = np.array([0.5, 0.0, 0.2 - self.offset[2]])
            turn = 0.01 * self.t
            q = lambda a: np.array([np.cos(a / 2), 0.0, 0.0, np.sin(a / 2)])
            body = np.array([[0.5, 0.0, hand[2] + 0.02], [0.5, 0.01, hand[2] - 0.005], [0.5, -0.01, hand[2] - 0.005]])
            return {"fingertip_pos": hand, "fingertip_quat": q(1.83 + turn), "held_pos": hand + [0.0, 0.0, -0.01], "held_quat": q(1.83 + turn / 3),
                    "fixed_pos": np.array([0.5, 0.0, 0.05]), "fixed_quat": q(0.0), "body_pos": body, "body_names": ["panda_hand", "panda_leftfinger", "panda_rightfinger"],
                    "geometry": {"task": "nut_thread", "held_height": 0.01, "fixed_base_height": 0.01, "fixed_height": 0.025, "thread_pitch": 0.002}}
        if kind == "peg_pose":               # the held object: 30 mm from the fingertip, 30 mm below it, upright
            return {"pos": np.array([0.03, 0.0, -0.03]), "axis": np.array([0.0, 0.0, 1.0])}
        if kind == "task_geometry":
            return {"task": self.task, "hole_depth": 0.025, "success_xy": 0.0025, "success_z": self.success_z}
        if kind == "ik_joint_target":
            dq = np.zeros(7)
            dq[:3] = np.asarray(kw["delta_pos"], np.float64).reshape(3)
            return {"q_now": self.q.astype(np.float32), "q_target": (self.q + dq).astype(np.float32)}
        raise AssertionError(kind)


class FakeGearEnv(FakeDemoEnv):
    """GearMesh: the same kinematics, its own task name and prompt (FORGE's success test is the peg's)."""
    prompt, task = "Mesh the gear with the other gears.", "gear_mesh"


class FakeNutEnv(FakeDemoEnv):
    """NutThread. Joint 3 stands for the wrist: it follows the commanded yaw with a lag (as the real wrist does: 80% of the way per step). The hand starts at 93 degrees
    (FORGE's yaw) and FORGE's success also asks that this yaw is below 0. A hand that turns sinks by SINK_PER_DEG per degree turned (the IK drift measured with
    yaw_check) unless the script holds its height: the nut goes down with it, it is rigidly held."""
    prompt, max_steps, task, success_z = "Thread the nut onto the bolt.", 300, "nut_thread", 0.00075
    quat_start = tc.yaw_quat(np.deg2rad(93.0))
    SINK_PER_DEG = 1e-4

    def plant(self, action):
        action = action.copy()
        action[3] = self.q[3] + 0.8 * (action[3] - self.q[3])
        action[2] -= self.SINK_PER_DEG * abs(np.rad2deg(action[3] - self.q[3]))
        return action

    def quat(self):
        return tc.quat_mul(tc.yaw_quat(self.q[3]), self.quat_start)

    def is_inserted(self):
        return super().is_inserted() and tc.forge_yaw(self.quat()) < 0.0

    def debug(self, kind, **kw):
        if kind == "fingertip_pose":
            return {"pos": np.array([0.5, 0.0, 0.3]) + self.q[:3], "quat": self.quat()}
        if kind == "task_geometry":
            return {**super().debug(kind), "success_yaw": 0.0}
        if kind == "ik_joint_target":
            out = super().debug(kind, **kw)
            out["q_target"][3] = np.deg2rad(replay_yaw(self.quat_start, kw["target_quat"]))        # the wrist is asked for this yaw (rad) from where it started
            return out
        return super().debug(kind, **kw)


class FakeStuckGearEnv(FakeNutEnv):
    """A GearMesh whose gear stops at 9.5 mm above its target unless the hand is turned by 7 to 13 degrees (either way): the teeth against the other gears. Same wrist as the nut's, no sinking."""
    prompt, task, success_z = "Mesh the gear with the other gears.", "gear_mesh", 0.001
    SINK_PER_DEG, quat_start, TEETH_DEG, BLOCK_Z = 0.0, tc.yaw_quat(0.0), (7.0, 13.0), 0.0095
    LEVER = np.array([0.030, 0.0])      # the gear is held 30 mm from the fingertip: turning the hand swings it sideways (the second pilot's gear went 5 to 20 mm off the axis)

    def debug(self, kind, **kw):
        if kind == "peg_pose":              # the held gear: the fingertip plus the lever, turned with the hand
            a = self.q[3]
            lever = np.array([np.cos(a) * self.LEVER[0] - np.sin(a) * self.LEVER[1], np.sin(a) * self.LEVER[0] + np.cos(a) * self.LEVER[1], -0.03])
            return {"pos": super().debug("fingertip_pose")["pos"] + lever, "axis": np.array([0.0, 0.0, 1.0])}
        return super().debug(kind, **kw)

    def plant(self, action):
        action = super().plant(action)
        rot = lambda a: np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        self.offset[:2] += (rot(action[3]) - rot(self.q[3])) @ self.LEVER
        if not self.TEETH_DEG[0] <= abs(np.rad2deg(action[3])) <= self.TEETH_DEG[1] and self.offset[2] >= self.BLOCK_Z:
            action[2] = self.q[2] + max(action[2] - self.q[2], self.BLOCK_Z - self.offset[2])        # the gear cannot go lower
        return action

    def is_inserted(self):
        return FakeDemoEnv.is_inserted(self)


class FakeNarrowTeethEnv(FakeStuckGearEnv):
    """The teeth of the gear in pilot 9: the gear goes down only when the hand is within +/- 0.7 degrees of a position that comes back every 9 degrees (PHASE, then every PITCH). Turning by 10 degrees
    in the air (the hop) falls on the same place again and again; a small continuous sweep finds it."""
    PITCH, PHASE, WIDTH = 9.0, -4.0, 0.7

    def open(self, yaw_rad):
        return abs((np.rad2deg(yaw_rad) - self.PHASE + self.PITCH / 2) % self.PITCH - self.PITCH / 2) <= self.WIDTH

    def plant(self, action):
        action = FakeNutEnv.plant(self, action)
        rot = lambda a: np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        self.offset[:2] += (rot(action[3]) - rot(self.q[3])) @ self.LEVER
        self.blocked = (not self.open(action[3])) and self.offset[2] >= self.BLOCK_Z - 1e-9
        if self.blocked:
            action[2] = self.q[2] + max(action[2] - self.q[2], self.BLOCK_Z - self.offset[2])
        return action


class FakeSteadyErrorGearEnv(FakeStuckGearEnv):
    """The stuck gear of pilot 3: once it is on the tip of the shaft (below 26 mm) the arm cannot bring the gear closer than 0.5 mm to the axis (xy hovered at 0.4 to 0.65 mm in the three failures)."""
    FLOOR = 0.0005

    def step(self, action):
        super().step(action)
        xy = self.offset[:2]
        if self.offset[2] < 0.026 and np.hypot(*xy) < self.FLOOR:
            self.offset[:2] = self.FLOOR * (xy / np.hypot(*xy) if np.hypot(*xy) > 1e-9 else np.array([1.0, 0.0]))


class FakeWedgedGearEnv(FakeStuckGearEnv):
    """The gear of pilot 4 (seeds 100, 101, 103): on the shaft (below 23 mm) and caught on the teeth, it stays 1.5 mm off the axis whatever the x y correction does."""
    FLOOR = 0.0015

    def step(self, action):
        super().step(action)
        xy = self.offset[:2]
        if self.offset[2] < 0.023 and np.hypot(*xy) < self.FLOOR:
            self.offset[:2] = self.FLOOR * (xy / np.hypot(*xy) if np.hypot(*xy) > 1e-9 else np.array([1.0, 0.0]))


class FakeEntryWedgeEnv(FakeStuckGearEnv):
    """The gear of pilot 5 (seeds 100 and 103): the first time it goes below the shaft's tip (28 mm here: the fake hole is 25 mm high) it wedges 0.8 mm off the axis at 24 mm, whatever the hand does
    (pressing, turning, x y correction), until it is lifted back above the tip (29 mm). The second entry goes in. No teeth."""
    TEETH_DEG = (0.0, 360.0)

    def reset(self, seed):
        self.entries, self.wedged, self.frozen_xy = 0, False, np.zeros(2)
        return super().reset(seed)

    def step(self, action):
        super().step(action)
        if self.wedged:
            if self.offset[2] >= 0.029:
                self.wedged = False
            else:
                self.offset[2], self.offset[:2] = max(self.offset[2], 0.024), self.frozen_xy
        elif self.entries == 0 and self.offset[2] < 0.028:
            self.entries, self.wedged, self.frozen_xy = 1, True, np.array([0.0008, 0.0])
            self.offset[2], self.offset[:2] = max(self.offset[2], 0.024), self.frozen_xy


class FakeDeepHardStopEnv(FakeStuckGearEnv):
    """The gear of seeds 101 and 104 (pilots 4, 5 and 6): it stops at 10.2 mm whatever the hand does while it presses (turning or not), and goes on once it was lifted 2 mm above that height."""
    TEETH_DEG, BLOCK_Z = (1e9, 1e9 + 1.0), 0.0102

    def reset(self, seed):
        self.__dict__.pop("BLOCK_Z", None)
        self.touched = False
        return super().reset(seed)

    def step(self, action):
        super().step(action)
        self.touched = self.touched or self.offset[2] <= self.__class__.BLOCK_Z + 1e-4
        if self.touched and self.offset[2] >= self.__class__.BLOCK_Z + 0.002:
            self.BLOCK_Z = 1e9


class FakeJammedGearEnv(FakeDeepHardStopEnv):
    """Pilot 7 (seed 104): once the gear is held at 10.2 mm, a lift of less than JAM_LIFT (4 mm asked per step: the old cap was 3) does not move the arm at all."""
    JAM_LIFT = 0.004

    def plant(self, action):
        if self.touched and self.offset[2] <= 0.0102 + 1e-3 and 0.0 < action[2] - self.q[2] < self.JAM_LIFT:
            action = action.copy()
            action[2] = self.q[2]
        return super().plant(action)


class FakeNeverLiftedGearEnv(FakeDeepHardStopEnv):
    """A gear that no lift frees."""
    def plant(self, action):
        if self.touched and action[2] > self.q[2]:
            action = action.copy()
            action[2] = self.q[2]
        return super().plant(action)


class FakeSeatedOffAxisNutEnv(FakeNutEnv):
    """The nut of seed 1022 (scripted NutThread): it goes to the bottom (below 1.5 mm) but stops 1.8 mm off the axis, which nothing the hand does corrects."""
    def step(self, action):
        super().step(action)
        if self.offset[2] < 0.0015:
            self.offset[:2] = [0.0018, 0.0]


class FakeLongTurnNutEnv(FakeNutEnv):
    """The nut of seed 1020: FORGE's success also needs the hand to have turned 170 degrees (the hand stopped at 152 with a cap of 150)."""
    def is_inserted(self):
        return super().is_inserted() and abs(replay_yaw(self.quat_start, self.quat())) >= 170.0


class FakeDriftingFingerEnv(FakeDemoEnv):
    """The fingers move by 1.1 mm in the first steps (seed 1044 of NutThread: 1.08 mm, the attempt was discarded after 3 steps)."""
    def debug(self, kind, **kw):
        if kind == "finger_width":
            return np.float32(0.0065 + (0.0011 if self.t >= 2 else 0.0))
        return super().debug(kind, **kw)


def replay_yaw(q0, q):
    """The yaw (degrees, counter-clockwise) that took the orientation q0 to q."""
    from scripts.demos.yaw_check import rotation_since
    return rotation_since(q0, q)[0]


@pytest.fixture
def fake_env(monkeypatch):
    for module in (collect, replay_demos):
        monkeypatch.setattr(module, "SingleEnv", FakeDemoEnv)


def use_fake(monkeypatch, fake):
    monkeypatch.setattr(collect, "SingleEnv", fake)


def _demos(folder):
    return sorted(Path(folder).glob("ep_*.npz"))


# ------------------------------------------------------------------------------------------------- scripted demos, noise, replay
def test_scripted_demos_are_recorded_and_replay_exactly(fake_env, tmp_path, capsys):
    out = tmp_path / "clean"
    collect.main(["--out", str(out), "--num-episodes", "3", "--seed", "10"])
    files = _demos(out)
    assert [f.name for f in files] == [f"ep_000{i}_seed{10 + i}.npz" for i in range(3)]
    z = np.load(files[0])
    T = len(z["actions"])
    assert z["actions"].shape == (T, 8) and np.all(z["actions"][:, 7] == 1.0)           # absolute targets + the gripper kept closed
    assert z["exterior_image"].shape[0] == z["joint_position"].shape[0] == z["peg_socket_offset"].shape[0] == T
    assert z["tactile"].shape == (T, 2, 7, 4) and str(z["prompt"]) == FakeDemoEnv.prompt and int(z["seed"]) == 10
    assert "noise" not in z.files                                                       # no noise option: exactly the old files
    index = [json.loads(line) for line in (out / "index.jsonl").read_text().splitlines()]
    assert len(index) == 3 and all(r["success"] and not r["gripper_moved"] for r in index)
    assert index[0]["waypoint_entered_at_step"].keys() >= {"lift", "align", "descend", "insert"}

    replay_demos.main(["--demos-dir", str(out)])
    report = json.loads((out / "replay_report.json").read_text())
    assert report["counts"] == {"OK": 3, "WARN": 0, "FAIL": 0}                          # the same seed and actions give the same episode
    assert max(d["drift_max_mm"] for d in report["demos"]) == 0.0


def test_the_grasp_series_tell_whether_the_object_turns_in_the_hand_and_how_far_the_fingers_are_from_the_head():
    n = 6
    angle = np.linspace(0.0, np.deg2rad(90.0), n)

    def quat(a):
        return np.stack([np.cos(a / 2), np.zeros(n), np.zeros(n), np.sin(a / 2)], axis=1)

    hand = np.stack([np.full(n, 0.5), np.zeros(n), np.linspace(0.12, 0.10, n)], axis=1)
    trace = {"fingertip_pos": hand, "fingertip_quat": quat(1.83 + angle), "held_pos": hand + [0.0, 0.0, -0.01], "held_quat": quat(1.83 + angle),
             "fixed_pos": np.tile([0.5, 0.0, 0.05], (n, 1)), "fixed_quat": quat(0.0 * angle),
             "body_pos": np.stack([hand + [0.0, 0.0, 0.03], hand + [0.0, 0.01, -0.012], hand + [0.0, -0.01, -0.01]], axis=1),
             "body_names": ["panda_hand", "robotiq_left_finger", "robotiq_right_finger"], "geometry": {"fixed_base_height": 0.01}}
    s = replay_demos.grasp_series(trace)
    assert s["hand_turned_deg"][-1] == pytest.approx(90.0, abs=1e-6) and s["hand_z_mm"][-1] == pytest.approx(-20.0)
    assert np.allclose(s["nut_in_hand_yaw_deg"], 0.0, atol=1e-6) and np.allclose(s["nut_in_hand_dz_mm"], 0.0)     # it turns with the hand
    assert s["pad_above_head_mm"][-1] == pytest.approx(1000 * (0.10 - 0.012 - 0.06), abs=1e-6) and s["lowest_body"] == "robotiq_left_finger"
    assert s["nut_above_head_mm"][0] == pytest.approx(1000 * (0.12 - 0.01 - 0.06), abs=1e-6)
    assert s["forge_yaw_deg"][0] == pytest.approx(np.rad2deg(1.83), abs=1e-6)
    trace["held_quat"] = quat(1.83 + angle / 3.0)                                                                # it turns a third as far: it slips in the pads, and that is seen
    trace["held_pos"] = hand + np.stack([np.linspace(0, 0.002, n), np.zeros(n), np.linspace(-0.01, -0.012, n)], axis=1)
    s = replay_demos.grasp_series(trace)
    assert s["nut_in_hand_yaw_deg"][-1] == pytest.approx(-60.0, abs=1e-6)
    assert s["nut_in_hand_dz_mm"][-1] == pytest.approx(-2.0, abs=1e-6) and s["nut_in_hand_xy_slip_mm"][-1] == pytest.approx(2.0, abs=1e-6)
    tactile = np.zeros((n, 2, 7, 4))
    tactile[3:, 0, 2, 1] = 1.5
    tactile[4:, 1, 0, 0] = 2.0
    s = replay_demos.grasp_series(trace, tactile)
    assert s["tactile_lowest_row"].tolist() == [-1, -1, -1, 2, 0, 0] and s["tactile_tip_row_n"][-1] == pytest.approx(2.0)
    summary = replay_demos.trace_summary(s, np.tile([0.0, 0.0, 5.0], (n, 1)))
    assert summary["forge_yaw_deg_start"] == pytest.approx(np.rad2deg(1.83), abs=0.1) and summary["offset_z_mm_end"] == 5.0 and summary["lowest_body"] == "robotiq_left_finger"


def test_replay_with_a_trace_writes_the_arrays_and_a_summary_and_the_banner_gets_a_fourth_line(fake_env, tmp_path):
    out = tmp_path / "clean"
    collect.main(["--out", str(out), "--num-episodes", "1", "--seed", "10"])
    replay_demos.main(["--demos-dir", str(out), "--save-trace"])
    report = json.loads((out / "replay_report.json").read_text())
    demo = report["demos"][0]
    assert demo["trace_file"].endswith("_trace.npz") and demo["trace"]["lowest_body"] == "panda_leftfinger"
    z = np.load(demo["trace_file"])
    T = demo["steps"]
    assert z["fingertip_pos"].shape == (T + 1, 3) and z["body_pos"].shape[0] == T + 1 and z["tactile"].shape == (T + 1, 2, 7, 4)     # frame 0 = after the reset, then one per step
    assert z["series_hand_z_mm"].shape == (T + 1,) and "series_nut_in_hand_yaw_deg" in z.files and z["actions"].shape == (T, 8)
    assert demo["trace"]["nut_in_hand_yaw_deg_end"] < 0.0 and demo["trace"]["hand_turned_deg_end"] > 0.0                                 # the fake peg turns a third as far as the hand
    info = {"step": 3, "offset_mm": [0.0, 0.0, 1.0], "closest_xy_mm": 0.1, "closest_step": 2, "flag": False, "gap_mrad": 5.0, "force_n": 0.3}
    plain, extra = replay_demos._banner(info, "SUCCESS", 448), replay_demos._banner(info, "SUCCESS", 448, "hand z +1.0")
    assert plain.shape[0] == vp.BANNER_H and extra.shape[0] == vp.BANNER_H + 12                                                            # a taller banner only with the trace
    replay_demos.main(["--demos-dir", str(out)])                                                                                          # without the flag: the old report, no trace
    assert "trace" not in json.loads((out / "replay_report.json").read_text())["demos"][0]


def test_noisy_demos_keep_clean_labels_and_interleave(fake_env, tmp_path):
    out = tmp_path / "noisy"
    # slow lift (1 mm per step) so that the burst, which starts at step 1, falls in `lift` where noise acts (it is silent in descend / insert)
    collect.main(["--out", str(out), "--num-episodes", "4", "--noise-fraction", "0.5", "--action-noise-sigma", "0.01",
                  "--noise-start-max", "1", "--lift-max-z-mm", "1"])
    names = [f.name for f in _demos(out)]
    assert [n.endswith("_noisy.npz") for n in names] == [False, True, False, True]      # clean and noisy alternate
    clean, noisy = np.load(out / names[0]), np.load(out / names[1])
    assert not bool(clean["noisy"]) and bool(noisy["noisy"]) and np.all(clean["noise"] == 0)
    assert np.any(noisy["noise"] != 0)                                                  # something really was added to what was SENT ...
    assert noisy["noise"].shape == (len(noisy["actions"]), 7)                           # ... and recorded apart: the labels stay clean
    assert np.all(noisy["actions"][:, 7] == 1.0)


def test_unit_ball_and_bursts_are_reproducible():
    z = np.array([np.linalg.norm(collect.unit_ball(np.random.default_rng(i), 7)) for i in range(200)])
    assert z.max() <= 1.0 and z.min() >= 0.0
    a = collect.burst_steps(np.random.default_rng(3), 1, 4, 8, 6)
    assert a == collect.burst_steps(np.random.default_rng(3), 1, 4, 8, 6) and len(a) == 4 and min(a) >= 1


def test_waypoints_go_lift_align_descend_insert():
    wps = collect.make_waypoints(0.025, 0.0002)
    assert [w.name for w in wps] == ["lift", "align", "descend", "insert"]
    below_rim = np.array([0.003, 0.0, 0.015])
    assert not wps[0].reached(below_rim) and wps[0].reached(np.array([0.003, 0.0, 0.035]))     # lift ends 10 mm above the rim
    assert wps[1].reached(np.array([0.0, 0.0, 0.035])) and not wps[1].reached(np.array([0.001, 0.0, 0.035]))


def test_the_nut_gets_a_fifth_waypoint_that_takes_over_once_it_is_centred_and_down():
    wps = collect.make_waypoints(0.025, 0.0002, turn_at=(0.0003, 0.00075))
    assert [w.name for w in wps] == ["lift", "align", "descend", "insert", "turn"]
    insert, turn = wps[3], wps[4]
    assert not insert.reached(np.array([0.0, 0.0, 0.002])) and not insert.reached(np.array([0.0005, 0.0, 0.0]))     # not down yet / not centred yet
    assert insert.reached(np.array([0.0001, 0.0, 0.0005])) and not turn.reached(np.array([0.0, 0.0, -0.005]))       # the turn is the last one
    assert turn.max_z == 0.0 and turn.max_xy == collect.Caps().insert_xy                                            # xy by the offset, z left to the hand-height hold


def test_a_nut_that_is_seated_takes_the_turn_even_when_it_stopped_off_the_axis():
    insert = collect.make_waypoints(0.025, 0.0002, turn_at=(0.0005, 0.0015, 0.002, 0.0015))[3]
    assert insert.reached(np.array([0.0018, 0.0, 0.0008])) and insert.reached(np.array([0.00098, 0.0, 0.00102]))             # seed 1022: 1.8 mm off at 0.8 mm; seed 1044: 0.98 mm at 1.02 mm
    assert not insert.reached(np.array([0.0018, 0.0, 0.0030])) and not insert.reached(np.array([0.0030, 0.0, 0.0008]))   # not down yet / too far from the axis
    assert collect.make_waypoints(0.025, 0.0002, turn_at=(0.0005, 0.0015))[3].reached(np.array([0.0018, 0.0, 0.0008])) is False   # without the last two numbers: the old rule


def test_the_hand_turns_a_seated_off_axis_nut_and_reaches_success(monkeypatch, tmp_path):
    use_fake(monkeypatch, FakeSeatedOffAxisNutEnv)
    out = tmp_path / "seated"
    collect.main(["--task", "nut_thread", "--out", str(out), "--num-episodes", "1", "--max-attempts", "1", "--seed", "5"])
    r = json.loads((out / "index.jsonl").read_text().splitlines()[0])
    assert r["success"] and r["turn_steps"] > 50 and "turn" in r["waypoint_entered_at_step"]


def test_the_hand_turns_further_than_150_degrees_when_the_nut_needs_it(monkeypatch, tmp_path):
    use_fake(monkeypatch, FakeLongTurnNutEnv)
    out = tmp_path / "long"
    collect.main(["--task", "nut_thread", "--out", str(out), "--num-episodes", "1", "--max-attempts", "1", "--seed", "5", "--max-steps", "400"])
    r = json.loads((out / "index.jsonl").read_text().splitlines()[0])
    assert r["success"] and abs(r["turned_deg"]) >= 170.0


def test_exactly_the_asked_seeds_are_collected_and_added_to_a_folder_without_overwriting(fake_env, tmp_path):
    out = tmp_path / "gaps"
    collect.main(["--out", str(out), "--num-episodes", "3", "--seed", "1000"])                                        # ep_0000..2, seeds 1000, 1001, 1002
    before = {f.name: f.read_bytes() for f in _demos(out)}
    collect.main(["--out", str(out), "--seeds", "1020,1050", "--index-start", "3"])
    names = [f.name for f in _demos(out)]
    assert names == sorted(before) + ["ep_0003_seed1020.npz", "ep_0004_seed1050.npz"]
    assert all((out / n).read_bytes() == b for n, b in before.items())                                              # the first three are untouched
    rows = [json.loads(line) for line in (out / "index.jsonl").read_text().splitlines()]
    assert [r["file"] for r in rows[-2:]] == ["ep_0003_seed1020.npz", "ep_0004_seed1050.npz"]
    with pytest.raises(SystemExit, match="already has this number"):
        collect.main(["--out", str(out), "--seeds", "1060"])                                                          # index 0 is taken: stops, nothing overwritten
    assert {f.name for f in _demos(out)} == set(names)


def test_the_seed_list_must_be_distinct_integers(fake_env, tmp_path):
    with pytest.raises(SystemExit, match="distinct"):
        collect.main(["--out", str(tmp_path / "x"), "--seeds", "1020,1020"])


def test_the_gripper_guard_discards_a_drifting_finger_and_its_tolerance_can_be_set(monkeypatch, tmp_path):
    use_fake(monkeypatch, FakeDriftingFingerEnv)
    strict = tmp_path / "strict"
    collect.main(["--out", str(strict), "--num-episodes", "1", "--max-attempts", "1", "--seed", "5", "--save-failures"])
    r = json.loads((strict / "index.jsonl").read_text().splitlines()[0])
    assert not r["success"] and r["gripper_moved"] and r["steps"] <= 4                                              # 1.1 mm > 1.0 mm
    loose = tmp_path / "loose"
    collect.main(["--out", str(loose), "--num-episodes", "1", "--max-attempts", "1", "--seed", "5", "--gripper-tol-mm", "2"])
    r = json.loads((loose / "index.jsonl").read_text().splitlines()[0])
    assert r["success"] and 1.0 < r["gripper_drift_mm"] < 1.2


def test_the_gear_waits_to_be_centred_before_it_is_pushed_down():
    insert = collect.make_waypoints(0.024, 0.0002, insert_gate=0.0004)[3]
    assert insert.goal(np.array([0.0010, 0.0, 0.030]))[2] == 0.030                                  # above the shaft, 1 mm off the axis: keeps its height (and the xy goal is the axis)
    assert tuple(insert.goal(np.array([0.0010, 0.0, 0.030]))[:2]) == (0.0, 0.0)
    assert insert.goal(np.array([0.0001, 0.0, 0.030]))[2] < 0.030                                   # centred: pushed down
    assert collect.make_waypoints(0.025, 0.0002)[3].goal(np.array([0.0010, 0.0, 0.020]))[2] < 0.0   # PegInsert is unchanged: no gate


def test_on_the_shaft_the_push_is_always_full_whatever_the_xy_error():
    """Pilot 4: the push faded out at 1 mm off the axis, which a gear caught on the teeth cannot correct (hand force 0.2 to 0.4 N, one gear frozen for 250 steps)."""
    insert = collect.make_waypoints(0.024, 0.0002, insert_gate=0.0004, insert_fade=0.001)[3]
    full = 0.020 - collect.Caps().insert_z
    for xy in (0.0, 0.0005, 0.0010, 0.0025):
        assert insert.goal(np.array([xy, 0.0, 0.020]))[2] == full                                    # 4 mm below the tip of the shaft: always pressed
    assert insert.goal(np.array([0.0012, 0.0, 0.0235]))[2] == 0.0235                                 # still above 1 mm below the tip: the gate holds


def test_a_turn_of_the_hand_swings_the_held_object_by_the_known_arc():
    assert np.allclose(collect.swing_of_a_turn(np.array([0.03, 0.0]), np.deg2rad(90.0)), [-0.03, 0.03])
    assert np.allclose(collect.swing_of_a_turn(np.array([0.03, 0.0]), 0.0), [0.0, 0.0])
    assert np.allclose(collect.swing_of_a_turn(np.array([0.0, 0.0]), 1.0), [0.0, 0.0])               # the object on the axis of the hand does not swing


def test_a_gear_caught_on_the_teeth_and_1_5_mm_off_the_axis_is_still_pressed_and_turned(monkeypatch, tmp_path):
    use_fake(monkeypatch, FakeWedgedGearEnv)
    out = tmp_path / "wedged"
    collect.main(["--task", "gear_mesh", "--out", str(out), "--num-episodes", "1", "--max-attempts", "1", "--seed", "5", "--search-hops", "0"])
    r = json.loads((out / "index.jsonl").read_text().splitlines()[0])
    assert r["success"] and r["search_steps"] >= 3 and r["search_range_deg"][1] >= 7.0               # the old rule (turn slowed to nothing at 1 mm) never got there


def test_a_gear_stopped_by_its_teeth_is_found_by_turning_the_hand_one_way(monkeypatch, tmp_path):
    use_fake(monkeypatch, FakeStuckGearEnv)
    out = tmp_path / "stuck"
    collect.main(["--task", "gear_mesh", "--out", str(out), "--num-episodes", "2", "--seed", "5", "--search-hops", "0", "--sweep-amplitude-deg", "0"])      # the old search, turning the hand one way while pressing
    index = [json.loads(line) for line in (out / "index.jsonl").read_text().splitlines()]
    assert len(index) == 2 and all(r["success"] for r in index)
    r = index[0]
    assert r["search_steps"] >= 3 and max(abs(v) for v in r["search_range_deg"]) >= 7.0               # it turned to the teeth's window, not just wiggled
    assert r["final_offset_mm"][2] < 1.0 and np.hypot(*r["final_offset_mm"][:2]) < 0.5
    z = np.load(sorted(out.glob("ep_*.npz"))[0])
    off = z["peg_socket_offset"]
    assert np.hypot(off[r["waypoint_entered_at_step"]["insert"]:, 0], off[r["waypoint_entered_at_step"]["insert"]:, 1]).max() < 0.0010   # from the insert on, the gear stays within 1 mm of the axis while the hand turns (the swing of the turn is cancelled)
    assert r["search_range_deg"][0] > -0.5                                                              # it never turned the other way
    wrist = np.rad2deg(z["actions"][:, 3])
    moving = np.diff(wrist)[np.abs(np.diff(wrist)) > 1e-6]
    assert np.all(np.sign(moving) == np.sign(moving[0]))                                              # one way until the teeth were found: no jolt between two directions


def test_the_sweep_goes_both_ways_with_a_growing_amplitude():
    legs = np.rad2deg(collect.sweep_schedule(12.0, 3.0))
    assert np.allclose(legs, [3, -3, 6, -6, 9, -9, 12, -12])
    assert np.allclose(np.rad2deg(collect.sweep_schedule(5.0, 3.0)), [3, -3, 5, -5])                      # never beyond the maximum


@pytest.mark.parametrize("phase", [-4.0, 5.0, -7.0, 2.0])
def test_a_small_sweep_finds_the_teeth_where_a_ten_degree_hop_never_does(monkeypatch, tmp_path, phase):
    monkeypatch.setattr(FakeNarrowTeethEnv, "PHASE", phase)
    use_fake(monkeypatch, FakeNarrowTeethEnv)
    out = tmp_path / "sweep"
    collect.main(["--task", "gear_mesh", "--out", str(out), "--num-episodes", "1", "--max-attempts", "1", "--seed", "5"])
    r = json.loads((out / "index.jsonl").read_text().splitlines()[0])
    assert r["success"] and r["sweeps"] == 1 and r["search_hops"] == 0 and not r["search_gave_up"]       # no lift: the hand turned by a few degrees while pressing
    assert max(abs(v) for v in r["search_range_deg"]) <= 12.5                                           # never further than the amplitude


def test_a_hop_of_ten_degrees_falls_on_the_same_teeth_every_time(monkeypatch, tmp_path, capsys):
    """Pilot 9 (seed 103): 10 hops of 10 degrees, +94 degrees, the same stop at 9 to 10 mm every time. With a pitch of 9 to 10 degrees the gear comes back to the same place."""
    monkeypatch.setattr(FakeNarrowTeethEnv, "PITCH", 10.0)
    monkeypatch.setattr(FakeNarrowTeethEnv, "PHASE", 5.0)
    use_fake(monkeypatch, FakeNarrowTeethEnv)
    collect.main(["--task", "gear_mesh", "--out", str(tmp_path / "alias"), "--num-episodes", "1", "--max-attempts", "1", "--seed", "5", "--save-failures", "--sweep-amplitude-deg", "0"])
    assert "[FAIL]" in capsys.readouterr().out


def test_the_search_goes_on_while_the_gear_sinks_and_stops_when_it_does_not():
    sinking = [0.020 - 0.00004 * i for i in range(60)]                           # 0.04 mm per step: 2 mm over 50 steps (seed 101 of pilot 5)
    assert collect.search_progress(sinking, 50, 0.001, False, 3) == "continue"
    flat = [0.0193] * 60                                                          # seeds 100 and 103 of pilot 5: nothing in 60 degrees
    assert collect.search_progress(flat, 50, 0.001, True, 3) == "retreat"         # in the entry zone with a retry left: lift, centre, press again
    assert collect.search_progress(flat, 50, 0.001, True, 0) == "give_up"         # no retry left
    assert collect.search_progress(flat, 50, 0.001, False, 3) == "give_up"        # deeper: stop turning
    assert collect.search_progress(flat[:50], 50, 0.001, True, 3) == "continue"   # not enough steps of turning yet


def test_a_gear_wedged_on_the_entry_of_the_shaft_is_lifted_above_the_tip_centred_and_pressed_again(monkeypatch, tmp_path):
    use_fake(monkeypatch, FakeEntryWedgeEnv)
    out = tmp_path / "entry"
    collect.main(["--task", "gear_mesh", "--out", str(out), "--num-episodes", "1", "--max-attempts", "1", "--seed", "5"])
    r = json.loads((out / "index.jsonl").read_text().splitlines()[0])
    assert r["success"] and r["search_retreats"] == 1 and r["sweeps"] == 0 and not r["search_gave_up"]       # the stall on the entry is a retreat above the tip, not a sweep
    z = np.load(sorted(out.glob("ep_*.npz"))[0])["peg_socket_offset"][:, 2]
    assert z.max() > 0.029 and z[int(np.argmax(z > 0.0285)):].min() < 0.001                              # it went back above the tip, then all the way down


def test_a_gear_held_at_a_height_is_lifted_a_little_turned_in_the_air_and_pressed_again(monkeypatch, tmp_path):
    use_fake(monkeypatch, FakeDeepHardStopEnv)
    out = tmp_path / "hop"
    collect.main(["--task", "gear_mesh", "--out", str(out), "--num-episodes", "1", "--max-attempts", "1", "--seed", "5"])
    r = json.loads((out / "index.jsonl").read_text().splitlines()[0])
    assert r["success"] and r["search_hops"] >= 1 and r["search_retreats"] == 0 and not r["search_gave_up"]
    assert len(r["grasp_offset_mm"]) == 3 and r["held_tilt_deg"] == 0.0                                   # the grasp is logged for every GearMesh episode
    z = np.load(sorted(out.glob("ep_*.npz"))[0])["peg_socket_offset"][:, 2]
    after = z[int(np.argmax(z < 0.0103)):]                                                                # from the first time it is held
    assert after.max() < 0.0102 + 0.009 and after.max() > 0.0125 and after.min() < 0.001                  # it went up by 3 to 8 mm only (the lift aims 8 mm higher than the hop, one step is enough in this fake), not back above the tip, then all the way down


def test_the_lift_of_a_hop_is_strong_enough_to_free_a_gear_held_by_the_teeth(monkeypatch, tmp_path):
    use_fake(monkeypatch, FakeJammedGearEnv)
    out = tmp_path / "jam"
    collect.main(["--task", "gear_mesh", "--out", str(out), "--num-episodes", "1", "--max-attempts", "1", "--seed", "5"])
    r = json.loads((out / "index.jsonl").read_text().splitlines()[0])
    assert r["success"] and r["search_hops_lifted"] >= 1


def test_a_hop_that_cannot_lift_the_gear_is_dropped_after_its_timeout_and_tried_again(monkeypatch, tmp_path, capsys):
    use_fake(monkeypatch, FakeNeverLiftedGearEnv)
    collect.main(["--task", "gear_mesh", "--out", str(tmp_path / "never"), "--num-episodes", "1", "--max-attempts", "1", "--seed", "5", "--save-failures", "--hop-timeout-steps", "10", "--sweep-amplitude-deg", "0"])
    r = json.loads((tmp_path / "never" / "index.jsonl").read_text().splitlines()[0]) if (tmp_path / "never" / "index.jsonl").read_text().strip() else None
    out = capsys.readouterr().out
    assert "[FAIL]" in out and "0 lifted" in out and "10 hop(s)" in out


def test_without_a_hop_left_a_gear_held_at_a_height_gives_up(monkeypatch, tmp_path, capsys):
    use_fake(monkeypatch, FakeDeepHardStopEnv)
    collect.main(["--task", "gear_mesh", "--out", str(tmp_path / "nohop"), "--num-episodes", "1", "--max-attempts", "1", "--seed", "5", "--search-hops", "0", "--save-failures"])
    assert "gave up" in capsys.readouterr().out


def test_search_progress_hops_below_the_entry_zone_when_a_hop_is_left():
    stuck = [0.0102] * 80
    assert collect.search_progress(stuck, 50, 0.001, False, 3, 6) == "hop"
    assert collect.search_progress(stuck, 50, 0.001, False, 3, 0) == "give_up"
    assert collect.search_progress(stuck, 50, 0.001, True, 3, 6) == "retreat"


def test_without_a_retry_left_a_wedged_gear_stops_turning_and_the_demo_fails(monkeypatch, tmp_path, capsys):
    use_fake(monkeypatch, FakeEntryWedgeEnv)
    out = tmp_path / "noretry"
    collect.main(["--task", "gear_mesh", "--out", str(out), "--num-episodes", "1", "--max-attempts", "1", "--seed", "5", "--search-retries", "0", "--search-hops", "0", "--save-failures"])
    assert "gave up" in capsys.readouterr().out


def test_the_push_fades_with_the_distance_instead_of_stopping_at_a_hard_gate():
    insert = collect.make_waypoints(0.024, 0.0002, insert_gate=0.0004, insert_fade=0.001)[3]
    full = insert.goal(np.array([0.0002, 0.0, 0.030]))[2]
    half = insert.goal(np.array([0.0007, 0.0, 0.030]))[2]
    none = insert.goal(np.array([0.0012, 0.0, 0.030]))[2]
    assert full == 0.030 - collect.Caps().insert_z and 0.030 - full > 0.030 - half > 0.0 and none == 0.030      # full push, half the speed at 0.7 mm, keeps its height beyond 1 mm
    assert insert.goal(np.array([0.0005, 0.0, 0.0]))[2] == -collect.INSERT_PUSH                                      # at the bottom the press is the same as the other tasks'
    hard = collect.make_waypoints(0.024, 0.0002, insert_gate=0.0004)[3]
    assert hard.goal(np.array([0.0005, 0.0, 0.030]))[2] == 0.030                                                    # no fade given: the old hard gate


def test_a_gear_hovering_at_half_a_millimetre_is_pushed_and_searched_not_left_waiting(monkeypatch, tmp_path):
    """Pilot 3: three failures at xy 0.4 to 0.65 mm, never pushed, never turned (the gate and the stall test both asked for xy < 0.4 mm). Pilot 4 went further: no condition on x y once the gear is on the shaft."""
    use_fake(monkeypatch, FakeSteadyErrorGearEnv)
    out = tmp_path / "hover"
    collect.main(["--task", "gear_mesh", "--out", str(out), "--num-episodes", "1", "--seed", "5", "--search-hops", "0"])
    r = json.loads((out / "index.jsonl").read_text().splitlines()[0])
    assert r["success"] and r["search_steps"] >= 3


def test_an_aligned_gear_goes_down_without_turning(monkeypatch, tmp_path):
    use_fake(monkeypatch, FakeGearEnv)
    out = tmp_path / "aligned"
    collect.main(["--task", "gear_mesh", "--out", str(out), "--num-episodes", "1", "--seed", "5"])
    r = json.loads((out / "index.jsonl").read_text().splitlines()[0])
    assert r["success"] and r["search_steps"] == 0                                                   # the search starts only on a stall
    z = np.load(sorted(out.glob("ep_*.npz"))[0])
    assert np.all(z["actions"][:, 3] == 0.0)


def test_scripted_gear_mesh_demos_are_recorded_with_the_task_in_the_index(monkeypatch, tmp_path):
    use_fake(monkeypatch, FakeGearEnv)
    out = tmp_path / "gear"
    collect.main(["--task", "gear_mesh", "--out", str(out), "--num-episodes", "2", "--seed", "5"])
    z = np.load(sorted(out.glob("ep_*.npz"))[0])
    assert str(z["prompt"]) == FakeGearEnv.prompt and np.all(z["actions"][:, 7] == 1.0)
    index = [json.loads(line) for line in (out / "index.jsonl").read_text().splitlines()]
    assert len(index) == 2 and all(r["success"] and r["task"] == "gear_mesh" for r in index)
    assert "turn" not in index[0]["waypoint_entered_at_step"] and "turned_deg" not in index[0]        # only the nut has a `turn` phase


def test_scripted_nut_demos_turn_the_hand_clockwise_until_forge_says_success_and_hold_its_height(monkeypatch, tmp_path):
    use_fake(monkeypatch, FakeNutEnv)
    out = tmp_path / "nut"
    collect.main(["--task", "nut_thread", "--out", str(out), "--num-episodes", "2", "--seed", "5"])
    index = [json.loads(line) for line in (out / "index.jsonl").read_text().splitlines()]
    assert len(index) == 2 and all(r["success"] and r["task"] == "nut_thread" for r in index)
    r = index[0]
    assert list(r["waypoint_entered_at_step"]) == ["lift", "align", "descend", "insert", "turn"]
    assert -112.0 < r["turned_deg"] < -90.0 and r["turn_steps"] > 80                    # FORGE's yaw goes below 0 after ~93 degrees; the episode ends 5 steps later
    assert -7.0 < r["final_offset_mm"][2] < 0.75 and np.hypot(*r["final_offset_mm"][:2]) < 0.5                  # centred, down, and not pushed into the pads (-7.4 mm)
    z = np.load(sorted(out.glob("ep_*.npz"))[0])
    wrist = z["actions"][:, 3]                                                          # the yaw asked of the "wrist": 0 until the turn, then steadily clockwise, 1 degree per step at most
    assert wrist[0] == 0.0 and wrist.min() < -np.deg2rad(90.0) and np.all(np.diff(wrist) < np.deg2rad(0.1))
    assert np.all(np.diff(wrist) > -np.deg2rad(1.0) - 1e-6)
    # without the height hold the same hand sinks 0.1 mm per degree turned: ~ -10 mm after the turn
    out2 = tmp_path / "nut_free"
    collect.main(["--task", "nut_thread", "--out", str(out2), "--num-episodes", "1", "--seed", "5", "--turn-z-lead-mm", "0", "--turn-press-mm", "0"])
    free = json.loads((out2 / "index.jsonl").read_text().splitlines()[0])
    assert free["final_offset_mm"][2] < -8.0 < r["final_offset_mm"][2]


def test_a_server_of_another_task_is_refused_with_the_fix(monkeypatch, tmp_path, fake_env):
    with pytest.raises(SystemExit, match=r"ENV_CONFIG=configs/task/nut_thread_forge.yaml"):
        collect.main(["--task", "nut_thread", "--out", str(tmp_path / "x"), "--num-episodes", "1"])
    assert not (tmp_path / "x").exists()                                                # nothing was created for a run that never started


def test_the_default_folder_follows_the_task(monkeypatch, tmp_path):
    use_fake(monkeypatch, FakeGearEnv)
    monkeypatch.chdir(tmp_path)
    collect.main(["--task", "gear_mesh", "--num-episodes", "1"])
    assert list((tmp_path / "demos/isaaclab/ForgeGearMesh").glob("ep_0000_seed0.npz"))


# -------------------------------------------------------------------------------------------------------------- the teleop op, saving
def test_teleop_step_is_one_ik_step_then_one_physics_step():
    mgr, sim = make_manager(num_envs=1, max_steps=10, hold=5, auto_reset=True)
    seen = {}

    def ik(request):
        seen.update(request)
        q_now = sim.q0[:, None] * np.ones((1, 7), np.float32)
        return {"q_now": q_now, "q_target": q_now + np.array([[0.3, 0, 0, 0, 0, 0, 0]], np.float32)}   # 0.3 rad asked: 0.05 allowed

    backend = ManagerBackend(mgr, sim.obs_spec(), robot={"name": "fake"}, debug_fn=ik)
    backend.reset({"seed": 0})
    out = backend.debug({"kind": "teleop_step", "delta_pos": np.zeros((1, 3), np.float32), "target_quat": np.zeros((1, 4), np.float32),
                         "cmd_gain": 1.0, "max_joint_step": 0.05})
    assert seen["kind"] == "ik_joint_target" and seen["ik_iterations"] == 1                                              # one damped solve unless the client asks for more
    assert out["action"].shape == (1, 8) and out["action"].dtype == np.float32
    assert out["action"][0, 0] == pytest.approx(0.05) and out["action"][0, 7] == 1.0     # q_now + the move capped at max_joint_step, gripper closed
    assert out["clipped"].tolist() == [True]
    assert sim.physics_steps == 1 and out["acting"].tolist() == [True]
    # never resets by itself: the episode ends (timeout), the observation is still its last one
    for _ in range(12):
        out = backend.debug({"kind": "teleop_step", "delta_pos": np.zeros((1, 3), np.float32), "target_quat": np.zeros((1, 4), np.float32)})
    assert out["all_done"] and out["truncated"].tolist() == [False] and sim.reset_calls == [0]
    backend.debug({"kind": "teleop_step", "delta_pos": np.zeros((1, 3), np.float32), "target_quat": np.zeros((1, 4), np.float32), "ik_iterations": 3})
    assert seen["ik_iterations"] == 3                                                                                     # what the client asks reaches the simulator's op


def test_the_teleop_step_returns_the_fingertip_pose_read_on_the_server_only_when_asked():
    mgr, sim = make_manager(num_envs=1, max_steps=10, hold=5, auto_reset=True)
    asked = []

    def debug_fn(request):
        asked.append(request["kind"])
        if request["kind"] == "fingertip_pose":
            return {"pos": np.array([[0.1, 0.2, 0.3]], np.float32), "quat": np.array([[0.0, 1.0, 0.0, 0.0]], np.float32)}
        q_now = sim.q0[:, None] * np.ones((1, 7), np.float32)
        return {"q_now": q_now, "q_target": q_now}

    backend = ManagerBackend(mgr, sim.obs_spec(), robot={"name": "fake"}, debug_fn=debug_fn)
    backend.reset({"seed": 0})
    request = {"kind": "teleop_step", "delta_pos": np.zeros((1, 3), np.float32), "target_quat": np.zeros((1, 4), np.float32), "cmd_gain": 1.0, "max_joint_step": 0.05}
    out = backend.debug(request)
    assert "fingertip_pos" not in out and "fingertip_pose" not in asked                                    # an old client: nothing more is asked of the simulator
    out = backend.debug({**request, "with_pose": True})
    assert out["fingertip_pos"].tolist() == [pytest.approx([0.1, 0.2, 0.3], abs=1e-6)] and out["fingertip_quat"].shape == (1, 4)
    assert asked.index("fingertip_pose") > asked.index("ik_joint_target")                                   # the pose AFTER the step


def test_a_move_above_the_joint_step_is_scaled_as_a_whole_and_not_clipped_joint_by_joint():
    from src.envs.backend import limited_joint_step
    dq = np.array([[0.5, 0.05, -0.02, 0, 0, 0, 0.0], [0.01, 0.02, 0, 0, 0, 0, 0.03]])
    move, clipped = limited_joint_step(dq, 0.05)
    assert clipped.tolist() == [True, False]
    assert move[0] == pytest.approx(dq[0] * 0.1)                          # the direction of the IK is kept: the largest joint is at the step, the others in the same proportion
    assert move[1] == pytest.approx(dq[1])                                # under the step: untouched
    joint, clipped_joint = limited_joint_step(dq, 0.05, "joint")
    assert joint[0] == pytest.approx([0.05, 0.05, -0.02, 0, 0, 0, 0]) and clipped_joint.tolist() == [True, False]    # the compensation of the others is applied in full: the old arithmetic
    assert np.abs(move).max() <= 0.05 + 1e-12 and np.abs(joint).max() <= 0.05 + 1e-12
    with pytest.raises(ValueError, match="clip mode"):
        limited_joint_step(dq, 0.05, "other")


def test_the_teleop_step_scales_the_whole_move_and_can_clip_by_joint_when_asked():
    mgr, sim = make_manager(num_envs=1, max_steps=10, hold=5, auto_reset=True)

    def ik(request):
        q_now = sim.q0[:, None] * np.ones((1, 7), np.float32)
        return {"q_now": q_now, "q_target": q_now + np.array([[0.5, 0.05, 0, 0, 0, 0, 0]], np.float32)}      # a wrist-like move: one joint far, one compensating

    backend = ManagerBackend(mgr, sim.obs_spec(), robot={"name": "fake"}, debug_fn=ik)
    backend.reset({"seed": 0})
    request = {"kind": "teleop_step", "delta_pos": np.zeros((1, 3), np.float32), "target_quat": np.zeros((1, 4), np.float32), "cmd_gain": 1.0, "max_joint_step": 0.05}
    q = sim.q0[0]
    out = backend.debug(request)
    assert out["action"][0, 0] - q == pytest.approx(0.05, abs=1e-6) and out["action"][0, 1] - q == pytest.approx(0.005, abs=1e-6)     # 1 : 0.1 as the IK asked
    q = sim.q0[0]                                                                                            # the fake arm moved with the first action
    out = backend.debug({**request, "clip": "joint"})
    assert out["action"][0, 1] - q == pytest.approx(0.05, abs=1e-6)                                          # clipped alone: the compensation is whole


def _npz(**missing):
    arrays = {k: np.zeros((3, 2)) for k in ("exterior_image", "wrist_image", "joint_position", "gripper_position", "ft_force",
                                           "peg_socket_offset", "actions")}
    arrays.update(prompt=np.array("p"), seed=np.array(1))
    for k in missing:
        arrays.pop(k)
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    return buf.getvalue()


def test_save_teleop_demo_numbers_files_and_follows_a_symlinked_folder(tmp_path):
    root, scratch = tmp_path / "project", tmp_path / "scratch" / "demos"
    root.mkdir()
    scratch.mkdir(parents=True)
    (root / "demos").symlink_to(scratch)                                                 # `demos` is a link to scratch
    req = lambda **kw: {"out_dir": "demos/teleop", "seed": 7, "npz": _npz(), "info": {"seed": 7}, "success": True, **kw}
    a, b = save_teleop_demo(root, req()), save_teleop_demo(root, req(seed=8))
    assert (a["file"], b["file"]) == ("ep_0000_seed7.npz", "ep_0001_seed8.npz") and b["count"] == 2
    assert (scratch / "teleop" / "ep_0001_seed8.npz").exists()                           # written through the link
    f = save_teleop_demo(root, req(success=False))
    assert f["file"].startswith("fail_seed7_") and f["count"] == 2                       # failures are kept apart, not counted as demos
    lines = (scratch / "teleop" / "index.jsonl").read_text().splitlines()
    assert [json.loads(x)["file"] for x in lines][:2] == ["ep_0000_seed7.npz", "ep_0001_seed8.npz"]
    assert not list((scratch / "teleop").glob(".tmp_*"))                                 # nothing half written is left


def test_save_teleop_demo_refuses_what_is_not_a_demo_or_leaves_the_project(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    base = {"out_dir": "demos/t", "seed": 1, "info": {}, "success": True}
    assert "lacks" in save_teleop_demo(root, {**base, "npz": _npz(actions=None)})["error"]
    assert "inside the project" in save_teleop_demo(root, {**base, "npz": _npz(), "out_dir": "../elsewhere"})["error"]
    assert not (tmp_path / "elsewhere").exists() and not (root / "demos").exists()


# ----------------------------------------------------------------------------------------------------------------- SingleEnv, on a socket
class Running:
    def __init__(self, **kw):
        self.backend, self.sim = make_backend(**kw)
        self.server = WsEnvServer(self.backend, host="127.0.0.1", port=0)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        assert self.server.ready.wait(10)

    def stop(self):
        self.server.stop()


@pytest.fixture
def server():
    made = []

    def make(**kw):
        made.append(Running(**kw))
        return made[-1]
    yield make
    for s in made:
        s.stop()


def test_single_env_refuses_a_server_that_is_not_set_up_for_the_scripts(server):
    s = server(num_envs=4, max_steps=10, hold=1)
    with pytest.raises(SystemExit) as e:
        SingleEnv("127.0.0.1", s.server.port, hold_steps=5)
    msg = str(e.value)
    assert "num_envs=1" in msg and "success_hold_steps=5" in msg and "jobs/env_server.sh" in msg


def test_single_env_runs_one_episode_without_auto_reset(server):
    s = server(num_envs=1, max_steps=6, hold=2)
    env = SingleEnv("127.0.0.1", s.server.port, hold_steps=2)
    assert env.max_steps == 6 and env.prompt == "insert the peg"
    obs = env.reset(0)
    assert obs[P.JOINT_POSITION].shape == (7,) and obs[P.EXTERIOR_IMAGE].ndim == 3        # one environment: no leading axis
    for _ in range(6):
        env.step(np.zeros(8, np.float32))                                               # never inserted: times out
    st = env.status()
    assert st.truncated and st.done and not st.terminated and st.t == 6
    assert s.sim.reset_calls == [0]                                                      # nothing restarted behind the script's back
    env.step(np.zeros(8, np.float32))                                                    # a step after the end is a no-op, not a reset
    assert s.sim.reset_calls == [0]
    env.close()


# ----------------------------------------------------------------------------------------------------------------------- video panels
def test_taxel_panel_frames_have_the_documented_sizes():
    ext = wrist = np.zeros((224, 224, 3), np.uint8)
    tac = np.zeros((2, 7, 4), np.float32)
    tac[0, 0, :2] = 3.0
    frame = vp.compose_frame(ext, wrist, tac)
    assert frame.shape == (448, 448, 3) and frame.dtype == np.uint8
    assert not np.array_equal(frame, vp.compose_frame(ext, wrist, np.zeros_like(tac)))     # the taxels are drawn
    nothing = vp.compose_frame(ext, wrist, None)                                          # a robot without taxels: placeholder, same size
    assert nothing.shape == frame.shape
    banner = vp.text_banner([("t=0", (255, 255, 255))], 448)
    assert banner is None or banner.shape == (vp.BANNER_H, 448, 3)
    assert vp.tactile_stats(tac) == (3.0, 3.0, 0.0) and vp.tactile_stats(None) is None
    kw = vp.panel_kwargs({"extra/tactile": tac, "extra/ft_force": np.array([3.0, 4.0, 0.0]), "extra/gripper_effort": np.float32(1.5)})
    assert kw["hand_force"] == pytest.approx(5.0) and kw["gripper_effort"] == pytest.approx(1.5)
    assert vp.colormap(np.array([0.0, 1.0])).shape == (2, 3)


# ----------------------------------------------------------------------------------------------------------- the teleoperation client
def test_the_teleop_client_speaks_the_wire_format_of_the_server():
    """The client copies the wire format (it must run on a PC without the repo): both directions must stay compatible."""
    message = {"op": "debug", "kind": "teleop_step", "delta_pos": np.arange(3, dtype=np.float32).reshape(1, 3), "n": np.int64(4),
               "npz": b"\x00\x01", "ok": True}
    back = wire.unpack(tc._pack(message))
    assert np.array_equal(back["delta_pos"], message["delta_pos"]) and back["delta_pos"].dtype == np.float32
    assert back["npz"] == b"\x00\x01" and back["n"] == 4 and back["ok"] is True
    again = tc._unpackb(wire.pack({"obs": {"a": np.ones((1, 2, 2), np.uint8)}, "result": np.float32(1.5)}))
    assert again["obs"]["a"].shape == (1, 2, 2) and again["result"] == np.float32(1.5)


class FakeRemote:
    """What Session needs of RemoteEnv: a peg that gets inserted after `insert_after` steps (or never)."""
    def __init__(self, insert_after=3, truncate_at=None):
        self.insert_after, self.truncate_at, self.n, self.saved = insert_after, truncate_at, 0, []

    def _obs(self):
        return {P.EXTERIOR_IMAGE: np.zeros((8, 8, 3), np.uint8), P.WRIST_IMAGE: np.zeros((8, 8, 3), np.uint8),
                P.JOINT_POSITION: np.zeros(7, np.float32), P.GRIPPER_POSITION: np.array([0.9], np.float32),
                P.FT_FORCE: np.array([3.0, 4.0, 0.0], np.float32), P.PEG_SOCKET_OFFSET: np.array([0.0, 0.0, 0.01], np.float32)}

    def reset(self, seed):
        self.n = 0
        return self._obs()

    def debug(self, kind, **kw):
        return {"quat": np.array([0.0, 1.0, 0.0, 0.0], np.float32)} if kind == "fingertip_pose" else \
            {"name": "fake", "wrist_rot_ros_in_fingertip": [0.6916, -0.1471, -0.1471, 0.6916]}

    def teleop_step(self, delta, quat, gain, max_step, ik_iterations=1):
        self.n += 1
        inserted = self.n > self.insert_after
        terminated = inserted and self.n - self.insert_after >= tc.HOLD_AFTER_SUCCESS
        return {"obs": self._obs(), "action": np.zeros(8, np.float32), "clipped": False, "inserted": inserted,
                "terminated": terminated, "truncated": self.truncate_at is not None and self.n >= self.truncate_at}

    def save_demo(self, out_dir, data, seed, info, success):
        self.saved.append((out_dir, data, seed, info, success))
        return {"file": "ep_0000_seed1.npz", "path": "/x/ep_0000_seed1.npz", "count": 1}


def _session(env, **kw):
    args = Namespace(view="wrist", flip_x=False, flip_y=False, rotate_deg=0.0, cmd_gain=1.0, max_joint_step=0.05, max_steps=150,
                     out_dir="demos/isaaclab/ForgePegInsert_Robotiq_teleop", **kw)
    session = tc.Session(env, args)
    session.prompt = "Insert the peg into the socket."
    session.start(1)
    return session


def test_teleop_episode_succeeds_after_five_inserted_steps_and_is_saved_with_the_demo_keys():
    session = _session(FakeRemote(insert_after=3))
    while not session.over:
        session.step(np.zeros(3))
    assert session.success and not session.timed_out and session.step_count == 8          # 3 steps, then 5 'inserted' in a row
    assert session.save() and session.saved
    out_dir, data, seed, info, ok = session.env.saved[0]
    z = np.load(io.BytesIO(data))
    assert set(("exterior_image", "wrist_image", "joint_position", "gripper_position", "ft_force", "peg_socket_offset", "actions",
                "prompt", "seed")) <= set(z.files)
    assert z["actions"].shape == (8, 8) and ok and seed == 1 and info["success"] and info["teleop"]
    assert out_dir == "demos/isaaclab/ForgePegInsert_Robotiq_teleop"


def test_teleop_episode_that_times_out_is_not_saved():
    session = _session(FakeRemote(insert_after=10 ** 6, truncate_at=4))
    while not session.over:
        session.step(np.zeros(3))
    assert session.timed_out and not session.success and not session.save() and not session.env.saved


def test_teleop_client_names_what_to_change_on_a_wrongly_started_server():
    env = tc.RemoteEnv.__new__(tc.RemoteEnv)
    env.spec = {"num_envs": 8, "success_hold_steps": 1, "robot": {"gripper_can_open": True}}
    with pytest.raises(SystemExit) as e:
        env.check_server()
    msg = str(e.value)
    assert "num_envs=1" in msg and "success_hold_steps=5" in msg and "gripper_can_open=false" in msg
    env.spec = {"num_envs": 1, "success_hold_steps": 5, "robot": {"gripper_can_open": False}}
    env.check_server()


def test_the_demo_norm_stats_take_the_chunk_length_of_the_model(tmp_path):
    from scripts.demos import compute_demo_norm_stats as cns
    rng = np.random.default_rng(0)
    for i in range(2):
        np.savez(tmp_path / f"ep_{i:04d}_seed{i}.npz", joint_position=rng.normal(size=(12, 7)).astype(np.float32), gripper_position=np.full(12, 0.87, np.float32),
                 actions=rng.normal(size=(12, 8)).astype(np.float32))
    files = sorted(tmp_path.glob("ep_*.npz"))
    state, chunks = cns.read_demos(files)                      # pi0.5: 16 steps
    assert state.shape == (24, 8) and chunks.shape == (24 * 16, 8)
    _, short = cns.read_demos(files, 10)                       # pi0-FAST: 10 steps, offsets from the chunk-start state too
    assert short.shape == (24 * 10, 8)


def test_a_failed_blind_seed_is_played_again_with_the_yaw_alignment(monkeypatch, tmp_path, capsys):
    """--fallback-pitch-deg: pilots of 7 Dec. 2026, the blind search and the aligned rock mesh different seeds. A seed whose blind attempt fails is played once more with --pitch-deg."""
    use_fake(monkeypatch, FakeStuckGearEnv)
    calls = []

    def staged(env, seed, geom, args, rng, noisy=False):                                             # the episode itself is not what is tested: seed 11 fails blind and meshes aligned
        calls.append((seed, args.pitch_deg))
        ok = not (seed == 11 and args.pitch_deg == 0)
        info = {"seed": seed, "success": ok, "steps": 5, "final_offset_mm": [0.0, 0.0, 0.0], "max_force_N": 1.0, "gripper_drift_mm": 0.0,
                "waypoint_entered_at_step": {}, "clipped_steps": 0}
        return {"actions": np.zeros((5, 8))}, info, []

    monkeypatch.setattr(collect, "run_episode", staged)
    out = tmp_path / "fallback"
    collect.main(["--task", "gear_mesh", "--out", str(out), "--seeds", "10,11,12", "--fallback-pitch-deg", "9"])
    assert calls == [(10, 0.0), (11, 0.0), (11, 9.0), (12, 0.0)]                                     # only the failed seed is played twice
    index = [json.loads(line) for line in (out / "index.jsonl").read_text().splitlines()]
    assert [(r["seed"], r["method"], r["success"], r["file"] is None) for r in index] == [
        (10, "blind", True, False), (11, "blind", False, True), (11, "aligned", True, False), (12, "blind", True, False)]
    assert len(_demos(out)) == 3                                                                     # 3 seeds, 3 demos: the failed first try is not saved
    assert "the blind attempt failed, again with --pitch-deg 9" in capsys.readouterr().out


def test_the_fallback_needs_the_blind_search_of_gear_mesh(fake_env, tmp_path):
    with pytest.raises(SystemExit):
        collect.main(["--task", "gear_mesh", "--out", str(tmp_path / "a"), "--seeds", "10", "--pitch-deg", "9", "--fallback-pitch-deg", "9"])
    with pytest.raises(SystemExit):
        collect.main(["--out", str(tmp_path / "b"), "--seeds", "10", "--fallback-pitch-deg", "9"])
