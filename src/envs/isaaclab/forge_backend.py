"""Builds the FORGE environment from a task YAML and serves it as a vector of environments driven in rounds.

Imports Isaac Lab: import this module only AFTER AppLauncher exists (server.py does it).

Layers (each testable on its own):
  forge_env.py       the Isaac Lab environment (cameras, joint-position actions, Robotiq, taxels, the real reset)
  ForgeSim (here)    the SimAdapter of episode_manager.py for that environment
  episode_manager    rounds, per-environment episodes, held environments, final observations (numpy only)
  backend.py         protocol <-> manager;  ws_server.py: the WebSocket

Isaac Lab's own episode logic is switched off (episode_length_s = NATIVE_TIMEOUT_DISABLED_S): episodes are ended by the
manager, per environment, so nothing is ever reset behind the client's back and the success flag of the step that times out
is a real one. Of the old server's debug ops, the ones the demo scripts need are here (`finger_width`, `finger_distance`,
`ik_joint_target`; `teleop_step` and `save_teleop_demo` are in backend.py, they need no simulator); the grasp-geometry
op (scripts/isaaclab/grasp_check.py of expo-ft, a one-off calibration of the Robotiq grasp) is not ported.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

import isaaclab_tasks  # noqa: F401  (registers Isaac-Forge-*-Direct-v0)
from isaaclab_tasks.utils import parse_env_cfg

from .. import protocol as P
from ..task_geometry import task_geometry
from ..backend import ManagerBackend, refined_dq
from ..episode_manager import VectorEnvManager
from .forge_env import CAMERA_SIZE, EXTERIOR_EYE, GRIPPER_OPEN_WIDTH, ForgeEnvJointPosPi05
from .robot_assets import ensure_robot_usd
from .robots import TACTILE_COLS, TACTILE_ROWS, apply_friction, apply_to_env_cfg, material_summary, profile_from_yaml, robot_info

log = logging.getLogger("forge_backend")

# Isaac Lab ends an episode when episode_length_buf >= max_episode_length - 1 (_get_dones of Factory) and resets inside
# step(). A value this large (seconds) makes that never happen: max_episode_length ~ 1.5e7 control steps.
NATIVE_TIMEOUT_DISABLED_S = 1.0e6

GRIPPER_OBS_MODES = ("raw", "normalized", "closed")


def gripper_obs_value(width: np.ndarray, mode: str) -> np.ndarray:
    """Gripper observation from the finger opening `width` (m per finger, FORGE's convention: 0 closed, 0.04 open).

    pi05_droid_jointpos expects the DROID convention: 0 = open, 1 = closed.
      normalized : 1 - width / 0.04, in [0, 1] (holding the peg it reads ~0.9)       <- recommended
      closed     : constant 1.0 (only sensible together with gripper_can_open: false)
      raw        : the width in metres, NOT the model's convention (legacy)
    """
    if mode == "raw":
        return width
    if mode == "normalized":
        return np.clip(1.0 - width / GRIPPER_OPEN_WIDTH, 0.0, 1.0)
    return np.ones_like(width)


def build_env(cfg: dict, device: str = "cuda:0"):
    """The FORGE environment configured by the task YAML `cfg` (see configs/task/peg_insert_forge.yaml)."""
    task_name = cfg["task_name"]
    num_envs = int(cfg.get("num_envs", 1))
    if num_envs < 1:
        raise ValueError(f"num_envs must be >= 1, got {num_envs}")
    env_cfg = parse_env_cfg(task_name, device=device, num_envs=num_envs)
    # FORGE's stock scene is built with clone_in_fabric=True: env_1..env_{N-1} then exist only in Fabric, NOT in the USD stage.
    # Everything that finds its prims through the stage (every Isaac Lab sensor: cameras, contact sensors) then sees ONE
    # environment (buffers of size 1, a device-side assert at the first reset). Clones must be real USD prims.
    env_cfg.scene.clone_in_fabric = bool(cfg.get("clone_in_fabric", False))

    # Robot: YAML field `robot`. The Robotiq profiles spawn a USD derived from NVIDIA's (built once, see robot_assets.py).
    profile = profile_from_yaml(cfg)
    usd_path = profile.robot_usd
    if profile.build_usd:
        usd_path = ensure_robot_usd(profile, exclude_zone_joints=bool(cfg.get("tactile_exclude_zone_joints", False)),
                                    log=lambda m: print(f"[env_server] {m}", flush=True))
    apply_to_env_cfg(env_cfg, profile, usd_path, cfg)

    # reset_grip_open_width (m per finger; None = FORGE's own 1.25 x peg radius). See the task YAML.
    open_width = cfg.get("reset_grip_open_width")
    if open_width is not None:
        env_cfg.task.held_asset_cfg.diameter = 2.0 * float(open_width) / 1.25

    env_cfg.action_space = P.ACTION_DIM            # 7 absolute joint targets + gripper, not FORGE's 7D task-space action

    # FORGE zeroes the arm gains (its own task-space controller applies torques); the joint-position action needs a PD.
    stiffness, damping = float(cfg.get("arm_stiffness", 80.0)), float(cfg.get("arm_damping", 40.0))
    for group in ("panda_arm1", "panda_arm2"):
        env_cfg.robot.actuators[group].stiffness = stiffness
        env_cfg.robot.actuators[group].damping = damping

    if cfg.get("disable_sleep", False):
        for name in ("articulation_props", "rigid_props"):
            props = getattr(env_cfg.robot.spawn, name, None)
            if props is not None and hasattr(props, "sleep_threshold"):
                props.sleep_threshold = 0.0

    if cfg.get("enhanced_determinism", False):
        if not hasattr(env_cfg.sim.physx, "enable_enhanced_determinism"):
            raise ValueError("enhanced_determinism: this Isaac Lab's PhysxCfg has no enable_enhanced_determinism field")
        env_cfg.sim.physx.enable_enhanced_determinism = True

    physx_set = {}
    for key, value in cfg.items():           # physx_<field>: any field of Isaac Lab's PhysxCfg (task YAML), e.g. physx_solver_type
        if key.startswith("physx_") and len(key) > len("physx_"):
            field = key[len("physx_"):]
            if not hasattr(env_cfg.sim.physx, field):
                raise ValueError(f"{key}: Isaac Lab's PhysxCfg has no field {field!r}")
            current = getattr(env_cfg.sim.physx, field)
            if isinstance(current, (bool, int)) and isinstance(value, (bool, int, float)):
                value = type(current)(value)           # a sweep may hand over 0.0 for solver_type
            setattr(env_cfg.sim.physx, field, value)
            physx_set[field] = value
    if physx_set:
        print(f"[env_server] PhysX overrides: {physx_set}", flush=True)

    friction = {k: float(cfg[k]) for k in ("robot_friction", "held_friction") if cfg.get(k) is not None}
    if friction:      # FORGE's own values (0.75; 0.01 for the nut) are overwritten, see robots.apply_friction
        apply_friction(env_cfg.task, robot=friction.get("robot_friction"), held=friction.get("held_friction"))
        print(f"[env_server] friction overrides: {friction}", flush=True)

    env_cfg.sim.render_interval = env_cfg.decimation      # one render per env step

    # Episodes are ended by the server, never by Isaac Lab (see NATIVE_TIMEOUT_DISABLED_S).
    env_cfg.episode_length_s = NATIVE_TIMEOUT_DISABLED_S

    env = ForgeEnvJointPosPi05(
        cfg=env_cfg, render_mode=None, gripper_can_open=cfg.get("gripper_can_open", True), robot_profile=profile,
        camera_size=int(cfg.get("camera_size", CAMERA_SIZE)))
    if cfg.get("print_materials") or friction:      # what PhysX really holds once FORGE has set the frictions
        for name, asset in (("held asset", env._held_asset), ("fixed asset", env._fixed_asset), ("robot", env._robot)):
            m = material_summary(asset.root_physx_view.get_material_properties().cpu().numpy())
            print(f"[env_server] materials {name}: {m['shapes']} shapes, static friction min/mean/max {m['static']}, dynamic {m['dynamic']}", flush=True)
        try:      # how PhysX combines two frictions is a property of the USD materials (average < min < multiply < max: the highest priority of the two wins)
            from pxr import Usd
            from isaaclab.sim.utils.stage import get_current_stage
            modes = {}
            for prim in Usd.PrimRange(get_current_stage().GetPrimAtPath("/World/envs/env_0")):
                if "PhysicsMaterialAPI" in prim.GetAppliedSchemas():
                    attr = prim.GetAttribute("physxMaterial:frictionCombineMode")
                    modes[str(prim.GetPath()).replace("/World/envs/env_0/", "")] = (attr.Get() if attr and attr.HasValue() else "average (default)")
            print(f"[env_server] friction combine modes of env_0: {modes}", flush=True)
        except Exception as e:
            print(f"[env_server] friction combine modes: not read ({e!r})", flush=True)
    print(f"[env_server] robot={profile.name}  num_envs={env.num_envs}  camera={env._camera_size}px  "
          f"arm PD={stiffness:g}/{damping:g}  step_dt={env.step_dt:.4f}s ({1.0 / env.step_dt:.1f} Hz)", flush=True)
    return env, profile


class ForgeSim:
    """episode_manager.SimAdapter for a ForgeEnvJointPosPi05."""

    def __init__(self, env, profile, gripper_obs: str, reset_passes: int, reset_parking_steps: int = 0, reset_rebuild: int = 0,
                 camera_check: int = 0):
        if gripper_obs not in GRIPPER_OBS_MODES:
            raise ValueError(f"gripper_obs must be one of {GRIPPER_OBS_MODES}, got {gripper_obs!r}")
        if int(reset_passes) < 1:
            raise ValueError(f"reset_passes must be >= 1, got {reset_passes}")
        if int(reset_parking_steps) < 0:
            raise ValueError(f"reset_parking_steps must be >= 0, got {reset_parking_steps}")
        self.env, self.profile, self.gripper_obs, self.reset_passes = env, profile, gripper_obs, int(reset_passes)
        self.reset_parking_steps = int(reset_parking_steps)       # trial without effect, 0 = off: ForgeEnvJointPosPi05.park_assets
        self.reset_rebuild = int(reset_rebuild)                    # 0 = off, 1 = PhysX scene created again once per reset, 2 = before every pass (YAML default 2): ForgeEnvJointPosPi05.rebuild_world
        self.num_envs = env.num_envs
        self._trace_armed, self._trace = False, None     # debug ops trace_next_reset / reset_trace
        # Setting `camera_check` (0 = off): after every reset each camera's pose is compared with where the physics puts it and set again if it is off (see _check_cameras).
        self.camera_check = bool(int(camera_check))
        self.camera_check_counts = {"resets": 0, "repaired": {"wrist": 0, "exterior": 0}}      # debug op `camera_check` reports them
        self._last_repair = None                                                              # TEMP-WRIST: what the check saw and did in the last reset (None = nothing to repair)
        self._wrist_link_init = self._wrist_link_pose()                          # TEMP-WRIST: where the mount link of the wrist camera is before the first reset (the robot's spawn pose)

    # -- SimAdapter ------------------------------------------------------------------------------------------------------
    def reset(self, seed: int):
        self._last_repair = None
        run = lambda: self.env.reset_lockstep(seed=int(seed), passes=self.reset_passes, parking_steps=self.reset_parking_steps,
                                              rebuild=self.reset_rebuild)
        if self._trace_armed:
            self._trace_armed = False
            self._trace = self._traced(run)
        else:
            run()
        torch.cuda.synchronize()
        if self.camera_check:
            self._check_cameras()

    CAMERA_POSE_TOL_MM = 5.0       # a camera further than this from where the physics puts it (a good reset: 0.07 mm) has a wrong pose in Fabric

    def _camera_expected_positions(self) -> dict:
        """{name: (camera, (N, 3) world position it should be at)} for every camera: the exterior camera sits at EXTERIOR_EYE in its environment's frame, the wrist
        camera at its mounting offset from the pose of its link (the physics)."""
        env = self.env
        eye = torch.tensor(EXTERIOR_EYE, dtype=torch.float32, device=env.device)
        out = {"exterior": (env._exterior_cam, (env.scene.env_origins + eye).detach().cpu().numpy())}
        wrist = self._wrist_pos_expected()
        if wrist is not None:
            out["wrist"] = (env._wrist_cam, wrist)
        return out

    def camera_errors_mm(self) -> dict:
        """{name: (N,) distance (mm) between the camera as Isaac Lab reads it now (Fabric, what the renderer draws) and where the physics puts it}."""
        return {name: np.linalg.norm(cam._view.get_world_poses()[0].detach().cpu().numpy() - expected, axis=-1) * 1000.0
                for name, (cam, expected) in self._camera_expected_positions().items()}

    def _check_cameras(self):
        """`rebuild_world` re-creates the view of every camera (sim.reset(soft=False) initialises the sensors again), and in about one reset in ten Fabric, which the
        renderer reads, keeps a wrong LOCAL pose for a camera instead of the one authored in USD (seen on the wrist camera: it follows the hand but looks from elsewhere,
        below the floor, or does not follow it; the wrist image of the whole episode is then not a view from the hand). When a camera is further than CAMERA_POSE_TOL_MM
        from where the physics puts it, its local pose in Fabric is copied from USD again (usdrt SetLocalXformFromUsd), then that camera alone is rendered again. No
        physics step is taken, so the start state is the one the reset produced. The pose is compared, not the image: it works for any scene and any camera."""
        self.camera_check_counts["resets"] += 1
        errors = {name: float(e.max()) for name, e in self.camera_errors_mm().items()}
        bad = [name for name, e in errors.items() if e > self.CAMERA_POSE_TOL_MM]
        if not bad:
            return
        import usdrt
        from usdrt import Rt
        import isaaclab.sim as sim_utils
        stage = usdrt.Usd.Stage.Attach(sim_utils.get_current_stage_id())
        cams = {name: cam for name, (cam, _) in self._camera_expected_positions().items()}
        self._last_repair = {"cameras": list(bad), "error_mm": {n: errors[n] for n in bad},          # TEMP-WRIST: the images the cameras held before the repair
                             "images": {n: cams[n].data.output["rgb"].detach().cpu().numpy().astype(np.uint8) for n in bad}}
        for name in bad:
            view = cams[name]._view
            for path in view.prim_paths:
                Rt.Xformable(stage.GetPrimAtPath(path)).SetLocalXformFromUsd()
            view._fabric_hierarchy.update_world_xforms()
            self.camera_check_counts["repaired"][name] += 1
        torch.cuda.synchronize()
        self.env.sim.render()
        for name in bad:
            cams[name].update(self.env.physics_dt, force_recompute=True)       # the camera buffer is read from the last render
        self._last_repair["error_after_mm"] = {n: float(e.max()) for n, e in self.camera_errors_mm().items() if n in bad}      # TEMP-WRIST
        print(f"[env_server] CAMERA CHECK: after the reset {', '.join(f'{n} camera {errors[n]:.0f} mm from where it should be' for n in bad)}; "
              f"its pose in Fabric was set again from USD", flush=True)

    def wrist_scores(self) -> np.ndarray:
        """(N,) distance of each environment's wrist image from the reference view of the hand (src/envs/wrist_check.py), from the image the cameras hold now."""
        from src.envs.wrist_check import wrist_scores
        return wrist_scores(self.env._wrist_cam.data.output["rgb"].detach().cpu().numpy().astype(np.uint8))

    def step_physics(self, actions: np.ndarray):
        env = self.env
        action = torch.from_numpy(np.array(actions, dtype=np.float32)).to(env.device)
        env.step(action)
        env.assert_no_native_reset()
        torch.cuda.synchronize()

    def inserted(self) -> np.ndarray:
        return self.env.inserted().cpu().numpy()

    def hold_actions(self) -> np.ndarray:
        return self.env.hold_action().cpu().numpy().astype(np.float32)

    def observe(self) -> Dict[str, np.ndarray]:
        env = self.env
        cpu = lambda x: x.detach().cpu().numpy()
        width = cpu(env.gripper_width())[:, None]
        obs = {
            P.EXTERIOR_IMAGE: cpu(env._exterior_cam.data.output["rgb"]).astype(np.uint8),
            P.WRIST_IMAGE: cpu(env._wrist_cam.data.output["rgb"]).astype(np.uint8),
            P.JOINT_POSITION: cpu(env.joint_pos[:, 0:7]).astype(np.float32),
            P.GRIPPER_POSITION: gripper_obs_value(width, self.gripper_obs).astype(np.float32),
            P.FT_FORCE: cpu(env.force_sensor_smooth[:, 0:3]).astype(np.float32),
            P.FORCE_THRESHOLD: cpu(env.contact_penalty_thresholds).astype(np.float32),
            P.PEG_SOCKET_OFFSET: cpu(env.peg_socket_offset()).astype(np.float32),
        }
        if env._is_robotiq:           # PD torque demanded of the finger joint (N.m, last sub-step)
            obs[P.GRIPPER_EFFORT] = cpu(env.gripper_effort()).astype(np.float32)
        if env._tactile_sensors:      # (N, 2, 7, 4) N, [:, 0] left finger, [:, 1] right, row 0 = fingertip
            obs[P.TACTILE] = cpu(env.tactile_grids()).astype(np.float32)
        return obs

    # -- diagnostics (op `debug`) -----------------------------------------------------------------------------------------
    def debug(self, request: dict) -> Any:
        kind = request.get("kind")
        env = self.env
        np_ = lambda d: {k: v.detach().cpu().numpy() for k, v in d.items()}
        if kind == "hold_action":                 # (N, 8): keeps every robot where it is (clients use it to idle)
            return self.hold_actions()
        if kind == "joint_names":
            return list(env._robot.data.joint_names)
        if kind == "robot_info":
            return {**robot_info(self.profile), "gripper_can_open": bool(env._gripper_can_open), "task": env.cfg_task.name,
                    "joint_names": list(env._robot.data.joint_names), "gripper_adapter": env.gripper_info()}
        if kind == "finger_width":                # (N,) finger opening (m per finger, FORGE's convention), whatever `gripper_obs` is
            return env.gripper_width().detach().cpu().numpy().astype(np.float32)
        if kind == "finger_distance":             # (N,) distance (m) between the origins of the two finger bodies, from the simulated poses
            names, pos = list(env._robot.body_names), env._robot.data.body_pos_w
            return np_({"d": torch.linalg.norm(pos[:, names.index("panda_leftfinger")] - pos[:, names.index("panda_rightfinger")], dim=-1)})["d"]
        if kind == "ik_joint_target":             # the 7 absolute joint targets of ONE inverse-kinematics step, see _ik_joint_target
            return self._ik_joint_target(request["delta_pos"], request["target_quat"], int(request.get("ik_iterations", 1)))
        if kind == "task_geometry":
            task = env.cfg_task
            return task_geometry(task.name, task.fixed_asset_cfg, task.success_threshold, getattr(task, "ee_success_yaw", None))
        if kind == "fingertip_pose":              # FORGE's own computation from the simulated rigid-body pose
            return {"pos": env.fingertip_midpoint_pos.cpu().numpy(), "quat": env.fingertip_midpoint_quat.cpu().numpy()}
        if kind == "vram":
            return self._vram()
        if kind == "camera_check":                # the cameras' pose against the physics, the check's counters; TEMP-WRIST: + wrist image vs the reference view of the hand (>30 = not a view from the hand)
            return self._wrist_report()
        if kind == "wrist_repair":                # TEMP-WRIST: puts the wrist camera prim back where the physics says it is, with ONE strategy (see _repair_wrist_camera); returns the camera_check report after
            strategy = request.get("strategy")
            return {"strategy": strategy, "apply_error": self._repair_wrist_camera(strategy), **self._wrist_report()}
        if kind == "state_dump":                  # what the simulation and the env hold, per environment (see _state_dump)
            return self._state_dump()
        if kind == "trace_next_reset":            # the NEXT reset records the physical state after every physics step it takes
            self._trace_armed, self._trace = True, None
            return True
        if kind == "reset_trace":                 # ... and this returns that record (see _traced)
            trace, self._trace = self._trace, None
            return trace if trace is not None else {"error": "no trace: call trace_next_reset, then reset"}
        if kind == "grasp_trace":                 # where the hand, the held object and the fixed one are (env frame, quaternions w x y z): scripts/demos/replay_demos.py --save-trace
            org = env.scene.env_origins
            robot, held, fixed = env._robot.data, env._held_asset.data, env._fixed_asset.data
            fixed_cfg, held_cfg = env.cfg_task.fixed_asset_cfg, env.cfg_task.held_asset_cfg
            out = np_({"fingertip_pos": env.fingertip_midpoint_pos, "fingertip_quat": env.fingertip_midpoint_quat,
                       "held_pos": held.root_pos_w - org, "held_quat": held.root_quat_w,
                       "fixed_pos": fixed.root_pos_w - org, "fixed_quat": fixed.root_quat_w,
                       "body_pos": robot.body_pos_w - org.unsqueeze(1)})                  # (N, B, 3): every link of the robot, named by body_names
            out["body_names"] = list(env._robot.body_names)
            out["geometry"] = {"task": env.cfg_task.name, "held_height": float(held_cfg.height),
                               "fixed_base_height": float(getattr(fixed_cfg, "base_height", 0.0)), "fixed_height": float(fixed_cfg.height),
                               "thread_pitch": float(getattr(fixed_cfg, "thread_pitch", 0.0))}
            return out
        if kind == "peg_pose":                    # held peg, env frame: position (m) and direction of its axis (unit vector)
            from isaaclab.utils.math import quat_apply
            axis = torch.zeros(env.num_envs, 3, device=env.device)
            axis[:, 2] = 1.0
            held = env._held_asset.data
            return {"pos": np_({"p": held.root_pos_w - env.scene.env_origins})["p"],
                    "axis": np_({"a": quat_apply(held.root_quat_w, axis)})["a"]}
        return {"error": f"unknown debug kind: {kind}"}

    def _ik_joint_target(self, delta_pos, target_quat, iterations: int = 1) -> dict:
        """ONE inverse-kinematics step for every environment: the 7 ABSOLUTE joint targets that move the fingertip by `delta_pos` (m,
        env frame; (N, 3), or (3,) for all) while turning it towards `target_quat` (w, x, y, z; (N, 4) or (4,)).

        FORGE's own helpers (factory_control.get_pose_error / get_delta_dof_pos, damped least squares), the ones its
        set_pos_inverse_kinematics() uses at reset, applied to the Jacobian and the joint state the env computed after the last step. `iterations` > 1 solves again for what
        the previous solves left (backend.refined_dq: a turn of the hand then no longer moves the fingertip by the damping's coupling; 1 = FORGE's single solve).
        Returns {"q_now": (N, 7), "q_target": (N, 7) = q_now + dq}: the arm part of the action that makes the move. Nothing moves here."""
        from isaaclab_tasks.direct.factory import factory_control

        env = self.env
        n = env.num_envs
        delta = torch.as_tensor(np.asarray(delta_pos, dtype=np.float32), device=env.device).reshape(-1, 3).expand(n, 3)
        quat = torch.as_tensor(np.asarray(target_quat, dtype=np.float32), device=env.device).reshape(-1, 4).expand(n, 4)
        pos_error, rot_error = factory_control.get_pose_error(
            fingertip_midpoint_pos=env.fingertip_midpoint_pos, fingertip_midpoint_quat=env.fingertip_midpoint_quat,
            ctrl_target_fingertip_midpoint_pos=env.fingertip_midpoint_pos + delta, ctrl_target_fingertip_midpoint_quat=quat,
            jacobian_type="geometric", rot_error_type="axis_angle")
        dq = refined_dq(torch.cat((pos_error, rot_error), dim=-1), env.fingertip_midpoint_jacobian,
                        lambda e: factory_control.get_delta_dof_pos(delta_pose=e, ik_method="dls", jacobian=env.fingertip_midpoint_jacobian, device=env.device), iterations)
        q_now = env.joint_pos[:, 0:7]
        cpu = lambda x: x.detach().cpu().numpy().astype(np.float32)
        return {"q_now": cpu(q_now), "q_target": cpu(q_now + dq[:, 0:7])}

    def _state_dump(self) -> dict:
        """{name: array with one row per environment} of every torch tensor held by the env (its buffers), the robot, the two
        assets and the contact sensors (cameras excluded). tests/test_isaac_fidelity.py compares two dumps taken right after a
        reset, once per kind of episode that ran before it: a tensor that differs holds something the reset did not clear."""
        env, n = self.env, self.num_envs
        out = {}

        def keep(name, value):
            if not isinstance(value, torch.Tensor) or value.dim() < 1 or value.shape[0] != n:
                return
            if value.dtype not in (torch.float16, torch.float32, torch.float64, torch.int32, torch.int64, torch.bool, torch.uint8):
                return
            array = value.detach().cpu().numpy()
            out[name] = array.astype("uint8") if array.dtype == bool else array

        def from_object(prefix, obj):
            for name in dir(obj):
                if name.startswith("__"):
                    continue
                try:
                    value = getattr(obj, name)
                except Exception:  # noqa: BLE001  -- a lazy property that needs something this scene does not have
                    continue
                if not callable(value):
                    keep(f"{prefix}.{name}", value)

        for name, value in vars(env).items():
            keep(f"env.{name}", value)
        from_object("robot", env._robot.data)
        from_object("held", env._held_asset.data)
        from_object("fixed", env._fixed_asset.data)
        for key, sensor in env.scene.sensors.items():
            if "cam" not in key.lower():
                from_object(f"sensor.{key}", sensor.data)
        torch.cuda.synchronize()
        return out

    # Methods of FORGE's reset, in the order they run; the trace names the physics steps after the one that is running.
    _RESET_PHASES = ("_set_assets_to_default_pose", "_set_franka_to_default_pose", "randomize_initial_state",
                     "set_pos_inverse_kinematics", "close_gripper_in_place")

    def _physx_state(self) -> dict:
        """The simulation's own state, read straight from PhysX (no Isaac Lab buffer, nothing cached): joint positions and
        velocities, pose and velocity of every link of the robot, pose and velocity of the peg, pose of the socket."""
        env = self.env
        view, held, fixed = env._robot.root_physx_view, env._held_asset.root_physx_view, env._fixed_asset.root_physx_view
        torch.cuda.synchronize()
        read = lambda t: t.detach().clone().cpu().numpy()
        # FORGE's peg and socket are Articulations (ArticulationView: get_root_*); a RigidObject view would be get_transforms.
        root_pose = lambda v: v.get_root_transforms() if hasattr(v, "get_root_transforms") else v.get_transforms()
        root_vel = lambda v: v.get_root_velocities() if hasattr(v, "get_root_velocities") else v.get_velocities()
        return {"dof_pos": read(view.get_dof_positions()), "dof_vel": read(view.get_dof_velocities()),
                "link_pose": read(view.get_link_transforms()), "link_vel": read(view.get_link_velocities()),
                "held_pose": read(root_pose(held)), "held_vel": read(root_vel(held)),
                "fixed_pose": read(root_pose(fixed))}

    def _traced(self, run) -> dict:
        """Run `run()` (a reset) and record the PhysX state after EVERY physics step it takes (the reset steps the simulation
        by itself: env.step_sim_no_action). {name: (T, N, ...)} + `phases` (what ran at each record: pass, FORGE method) +
        joint_names + body_names. Record 0 is the state left by the previous episode, before anything is touched. Reads only:
        the traced reset is the same reset. tests/test_isaac_fidelity.py::test_where_a_reset_diverges compares two traces."""
        env = self.env
        rows, labels, current, wrapped = [self._physx_state()], ["left by the previous episode"], {"pass": 0, "method": "reset"}, []

        def label():
            return f"pass {current['pass']}: {current['method']}"

        def install(name, fn):
            setattr(env, name, fn)           # instance attribute shadows the class method; removed in `finally`
            wrapped.append(name)

        raw_step, raw_reset = env.step_sim_no_action, env.reset

        def step_sim_no_action():
            raw_step()
            rows.append(self._physx_state())
            labels.append(label())

        def reset(*args, **kwargs):
            current["pass"] += 1
            current["method"] = "reset"
            return raw_reset(*args, **kwargs)

        def phase(name, raw):
            def inner(*args, **kwargs):
                before, current["method"] = current["method"], name.lstrip("_")
                try:
                    return raw(*args, **kwargs)
                finally:
                    current["method"] = before
            return inner

        try:
            install("step_sim_no_action", step_sim_no_action)
            install("reset", reset)
            for name in self._RESET_PHASES:
                install(name, phase(name, getattr(env, name)))
            run()
        finally:
            for name in wrapped:
                try:
                    delattr(env, name)
                except AttributeError:
                    pass
        rows.append(self._physx_state())
        labels.append("after the hold step that ends reset_lockstep")
        out = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
        out.update(phases=labels, joint_names=list(env._robot.data.joint_names), body_names=list(env._robot.body_names))
        return out

    def _count_render_products(self):
        """TEMP-WRIST: number of render products alive in the USD stage (a `rebuild_world` that leaves one behind per camera and per call would make it grow). None if unreadable."""
        try:
            import omni.usd
            prim = omni.usd.get_context().get_stage().GetPrimAtPath("/Render/OmniverseKit/HydraTextures")
            return len(prim.GetChildren()) if prim and prim.IsValid() else 0
        except Exception:      # noqa: BLE001
            return None

    def _wrist_pos_expected(self):
        """(N, 3) where the wrist camera should be (world frame) from the PHYSICS: the pose of the link it is mounted on plus its fixed offset (robots.py ROBOTIQ_WRIST).
        None if the link is not a body of the articulation. Compared with `wrist_pos_w` (what Isaac Lab reads from the camera prim) by the debug op `camera_check`."""
        from isaaclab.utils.math import quat_apply
        env = self.env
        link = self.profile.wrist_camera.mount.split("/")[-1]
        names = list(env._robot.body_names)
        if link not in names:
            return None
        i = names.index(link)
        offset = torch.tensor(self.profile.wrist_camera.pos, dtype=torch.float32, device=env.device).expand(env.num_envs, 3)
        pos = env._robot.data.body_pos_w[:, i] + quat_apply(env._robot.data.body_quat_w[:, i], offset)
        return pos.detach().cpu().numpy()

    def _wrist_report(self) -> dict:
        """TEMP-WRIST: what the debug ops `camera_check` and `wrist_repair` return: image scores, the check's counters, and the camera prims against the physics."""
        env = self.env
        return {"scores": self.wrist_scores().astype(np.float32), "counts": {"resets": self.camera_check_counts["resets"], **self.camera_check_counts["repaired"]},
                "camera_check": self.camera_check, "camera_error_mm": self.camera_errors_mm(), "last_repair": self._last_repair,
                "sensor_prims": len(env._wrist_cam._sensor_prims), "annotators": len(env._wrist_cam._annotators),
                "wrist_pos_w": env._wrist_cam.data.pos_w.detach().cpu().numpy(), "wrist_pos_expected": self._wrist_pos_expected(),
                "render_products": self._count_render_products(), **self._wrist_poses()}

    def _repair_wrist_camera(self, strategy):
        """TEMP-WRIST: three ways to put the wrist camera prim back where the physics says it is (its pose in Fabric, what the renderer draws), then one render so the camera
        buffers show it. No physics step is taken. Returns None, or the text of the error if the strategy failed (an unknown API is an error here, not a crash).
          "set_world":              Isaac Lab's own XformPrimView.set_world_poses with link pose + mounting offset (robots.py ROBOTIQ_WRIST). Fixes the pose now; may not keep it once the link moves.
          "fabric_local_from_usd":  usdrt Rt.Xformable.SetLocalXformFromUsd() on the camera prim, then the Fabric hierarchy update: Fabric's LOCAL pose of the camera (the mounting offset,
                                    authored right in USD) is copied again, so the camera follows its link again.
          "usd_local_rewrite":      the mounting offset written to USD twice (a small shift, then the true value) so that the change reaches Fabric."""
        import isaaclab.sim as sim_utils
        from isaaclab.utils.math import quat_apply, quat_mul
        env, mount = self.env, self.profile.wrist_camera
        try:
            view, dev, n = env._wrist_cam._view, env.device, env.num_envs
            offset = torch.tensor(mount.pos, dtype=torch.float32, device=dev).expand(n, 3).clone()
            rot = torch.tensor(mount.rot, dtype=torch.float32, device=dev).expand(n, 4).clone()
            if strategy == "set_world":
                link_pos, link_quat = (torch.as_tensor(a, dtype=torch.float32, device=dev) for a in self._wrist_link_pose())
                view.set_world_poses(link_pos + quat_apply(link_quat, offset), quat_mul(link_quat, rot))
            elif strategy == "fabric_local_from_usd":
                import usdrt
                from usdrt import Rt
                stage = usdrt.Usd.Stage.Attach(sim_utils.get_current_stage_id())
                for path in view.prim_paths:
                    Rt.Xformable(stage.GetPrimAtPath(path)).SetLocalXformFromUsd()
                view._fabric_hierarchy.update_world_xforms()
            elif strategy == "usd_local_rewrite":
                view.set_local_poses(offset + torch.tensor([0.0, 0.0, 1e-3], device=dev), rot)
                sim_utils.update_stage()
                view.set_local_poses(offset, rot)
                sim_utils.update_stage()
            else:
                return f"unknown strategy {strategy!r}"
            torch.cuda.synchronize()
            env.sim.render()
            env.scene.update(dt=env.physics_dt)           # the camera buffers are read from the last render
        except Exception as exc:      # noqa: BLE001
            return repr(exc)
        return None

    def _wrist_link_pose(self):
        """TEMP-WRIST: (pos (N, 3), quat (N, 4) w x y z, world frame) of the link the wrist camera is mounted on, from the physics. None if it cannot be read."""
        try:
            env = self.env
            link = self.profile.wrist_camera.mount.split("/")[-1]
            names = list(env._robot.body_names)
            if link not in names:
                return None
            i = names.index(link)
            return env._robot.data.body_pos_w[:, i].detach().cpu().numpy(), env._robot.data.body_quat_w[:, i].detach().cpu().numpy()
        except Exception:      # noqa: BLE001
            return None

    def _wrist_poses(self) -> dict:
        """TEMP-WRIST: for the debug op `camera_check`, the pose of the wrist camera prim as Fabric holds it (what the renderer draws; Isaac Lab's own view, read again now)
        and as USD holds it (XformCache), the pose of its mount link from the physics, and that link's pose before the first reset. (N, 3) positions in m, (N, 4) quaternions
        w x y z (the prim's own convention, the same in Fabric and USD). A missing value is None."""
        out = {"cam_fabric_pos": None, "cam_fabric_quat": None, "cam_usd_pos": None, "cam_usd_quat": None, "link_pos": None, "link_quat": None,
               "link_pos_init": None, "link_quat_init": None, "view_sync_done": None}
        try:
            view = self.env._wrist_cam._view
            cpu = lambda t: t.detach().clone().cpu().numpy()
            out["view_sync_done"] = bool(view._fabric_usd_sync_done)
            out["cam_fabric_pos"], out["cam_fabric_quat"] = (cpu(t) for t in view.get_world_poses())
            out["cam_usd_pos"], out["cam_usd_quat"] = (cpu(t) for t in view._get_world_poses_usd())
        except Exception as exc:      # noqa: BLE001
            out["error"] = repr(exc)
        link = self._wrist_link_pose()
        if link is not None:
            out["link_pos"], out["link_quat"] = link
        if self._wrist_link_init is not None:
            out["link_pos_init"], out["link_quat_init"] = self._wrist_link_init
        return out

    def _vram(self) -> dict:
        """GPU memory of THIS process, from NVML (Kit / PhysX / RTX allocate outside torch's allocator, so torch's own
        counters only see a part). `device_used_mib` is the whole GPU (other jobs included)."""
        mib = 1.0 / 2 ** 20
        out = {"num_envs": self.num_envs, "pid": os.getpid(),
               "torch_allocated_mib": torch.cuda.memory_allocated() * mib, "torch_reserved_mib": torch.cuda.memory_reserved() * mib,
               "torch_max_reserved_mib": torch.cuda.max_memory_reserved() * mib}
        try:
            import pynvml
            pynvml.nvmlInit()
            try:       # NVML ignores CUDA_VISIBLE_DEVICES: find the handle of the GPU torch uses by its UUID
                handle = pynvml.nvmlDeviceGetHandleByUUID("GPU-" + str(torch.cuda.get_device_properties(self.env.device).uuid))
            except Exception:  # noqa: BLE001
                handle = pynvml.nvmlDeviceGetHandleByIndex(torch.cuda.current_device())
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            out.update(device_used_mib=mem.used * mib, device_total_mib=mem.total * mib, process_mib=None)
            for list_procs in (pynvml.nvmlDeviceGetComputeRunningProcesses, pynvml.nvmlDeviceGetGraphicsRunningProcesses):
                for proc in list_procs(handle):
                    if proc.pid == os.getpid() and proc.usedGpuMemory is not None:
                        out["process_mib"] = max(out["process_mib"] or 0.0, proc.usedGpuMemory * mib)
        except Exception as e:  # noqa: BLE001
            out["nvml_error"] = f"{type(e).__name__}: {e} (pip install nvidia-ml-py)"
        return out


def build_backend(cfg: dict, device: str = "cuda:0"):
    """(ManagerBackend, env): the environment, the manager and the protocol layer."""
    env, profile = build_env(cfg, device)
    sim = ForgeSim(env, profile, cfg.get("gripper_obs", "normalized"), int(cfg.get("reset_passes", 1)),
                   int(cfg.get("reset_parking_steps", 0)), int(cfg.get("reset_rebuild", 0)), int(cfg.get("camera_check", 0)))
    manager = VectorEnvManager(
        sim, max_steps=int(cfg["max_steps_per_episode"]), success_hold_steps=int(cfg.get("success_hold_steps", 1)),
        auto_reset=bool(cfg.get("auto_reset", True)), seed=int(cfg.get("env_seed", 0)))
    obs_spec = P.build_obs_spec(env._camera_size, gripper_effort=env._is_robotiq, tactile=bool(env._tactile_sensors),
                                tactile_shape=(2, TACTILE_ROWS, TACTILE_COLS))
    robot = {**robot_info(profile), "gripper_can_open": bool(env._gripper_can_open), "task": env.cfg_task.name,      # peg_insert | gear_mesh | nut_thread
             "joint_names": list(env._robot.data.joint_names)}
    backend = ManagerBackend(manager, obs_spec, prompt=cfg.get("language_instruction", ""),
                             control_hz=float(cfg.get("control_hz", 1.0 / env.step_dt)), robot=robot, debug_fn=sim.debug,
                             project_root=Path(__file__).resolve().parents[3])     # the repo root: where demos can be saved
    return backend, env
