"""FORGE environment, patched for a pretrained pi05_droid_jointpos rollout, for ONE OR MANY parallel environments.

0. Several environments (num_envs > 1). Isaac Lab's Factory/FORGE reset is written for "all environments reset at the same
   time": `_reset_idx` uses `self.num_envs` (not len(env_ids)) in its randomizations, `close_gripper_in_place()` computes and
   applies the arm / gripper torques of EVERY environment, and `step_sim_no_action()` steps the physics of the whole scene
   (its own docstring: "should only be called during resets when all environments reset at the same time"). Resetting a
   subset while the others run would therefore disturb them. So:
     - the native reset is never allowed to fire (the server sets episode_length_s so large that `_get_dones` never
       reports a timeout; `assert_no_native_reset()` checks it after every step);
     - the environments start their episodes together, with the real reset (`reset_lockstep`, all environments at once), and
       the next reset waits until every episode of the round has ended (episode_manager.py).
   The episode bookkeeping (steps, success streak, who is running) is NOT here: see episode_tracker.py.

Two changes relative to stock FORGE (isaaclab_tasks.direct.forge.forge_env.ForgeEnv),
both confined to this file:

1. Cameras. FORGE ships no visual sensors (it's state-based). We add the
   exterior + wrist TiledCameras whose poses were validated visually
   (see /mnt/scratch/forge_camera_check or the task YAML's `cameras` block).

2. Action interface. Stock FORGE's `_apply_action` consumes a 7D task-space
   vector (pos delta 3 + rot delta 3 [yaw survives] + success-pred 1) and
   drives a hand-written task-space impedance controller. pi05_droid_jointpos
   outputs something structurally different: an 8D vector — 7 ABSOLUTE
   joint-position targets plus a gripper command (0 = open, 1 = closed).
   (The raw network output is a chunk of OFFSETS from the joint state at plan
   time — openpi's DeltaActions encoding; the client adds that state back, the
   equivalent of openpi's AbsoluteActions: scripts/eval_policy.py,
   `chunk_action_reference`. What reaches this server is therefore already
   absolute, and nothing here depends on the live joint position.)
   There is no configuration flag in FORGE to accept
   this; `_apply_action` is overridden here instead of built as a translation
   layer on top of the original, because the two are physically different
   quantities (Cartesian pose vs. joint position) with no lossless conversion
   between them that preserves the pretraining distribution.

   The replacement is intentionally NOT a hand-derived impedance law: FORGE's
   own zeroed-out arm actuator gains (stiffness=damping=0.0 in
   isaaclab_tasks/direct/factory/factory_env_cfg.py) are overridden back to
   Isaac Lab's own defaults (80.0 / 4.0) at config-build time in
   forge_backend.py, so PhysX's already-existing implicit PD actuator does the
   compliant tracking — the same PD joint tracking ManiSkill's pd_joint_*
   controllers provide elsewhere in this project. `_apply_action` here is
   just: absolute target -> set_joint_position_target.

   `_pre_physics_step` is also overridden to skip FORGE's own EMA action
   smoothing (`ema_factor`), which was tuned for the task-space action's
   scale/semantics and has no established meaning for a joint-position target.

3. Robot and taxels (src/envs/isaaclab/robots.py, YAML field `robot`). With the Robotiq 2F-85 profiles the gripper is ONE
   driven joint (`finger_joint`, radians, 0 = open) plus five mimic joints that PhysX moves by itself, instead of
   FORGE's two prismatic fingers. FORGE keeps writing "width in m per finger, 0 = closed, GRIPPER_OPEN_WIDTH = open" in
   columns 7:9 of its joint tensors; `_install_gripper_adapter` converts that width at the two places where a joint
   tensor goes to the simulation (set_joint_position_target, write_joint_state_to_sim), so FORGE, this file and the
   server keep one gripper convention whatever the robot. `gripper_width()` is the inverse (what the policy sees).
   With `robotiq_2f85_tsf` two ContactSensors read the 7 x 4 tactile zones of each finger: `tactile_grids()`.

TODO (flagged, not blocking): gripper normalization. The 8th action
dimension is passed through as a joint-position target for both finger
joints, linearly mapped from the assumed DROID convention (0 = open,
1 = closed) to FORGE's own finger-open range (0.0 = closed, ~0.04 = open,
see `factory_env_cfg.py`'s `robot.init_state`). This mapping is a best
effort, not independently verified — confirm it visually on the first live
rollout (does the gripper open/close in the expected direction?) and adjust
GRIPPER_OPEN_WIDTH / the sign below if not.
"""
import numpy as np
import torch

import isaaclab.sim as sim_utils
from isaaclab.sensors import ContactSensor, ContactSensorCfg, TiledCamera, TiledCameraCfg
from isaaclab_tasks.direct.forge.forge_env import ForgeEnv

from .robots import TACTILE_COLS, TACTILE_ROWS, get_profile

# Validated camera poses (see the tactile-phase camera check). Kept as module
# constants rather than cfg fields so this file has no dependency beyond the
# task YAML's num_envs; the image size is the one exception (YAML field `camera_size`, constructor argument below).
EXTERIOR_EYE = (1.05, 0.35, 0.35)
EXTERIOR_TARGET = (0.57, 0.02, 0.08)
EXTERIOR_FOCAL = 24.0
CAMERA_SIZE = 224
# The wrist camera (mount, pose, focal length) comes from the robot profile (robots.py): for "franka" it is exactly the
# camera that was validated here before profiles existed (on panda_hand, pos (0.05, 0, 0), ROS quaternion
# (0.6916, -0.1471, -0.1471, 0.6916), focal 18).

GRIPPER_OPEN_WIDTH = 0.04  # meters per finger, see factory_env_cfg.py robot.init_state
# Where `park_assets` puts the held and the fixed asset (metres above the environment origin; 1 m apart so they do not touch each
# other, far above everything in the scene).
PARK_HEIGHT_HELD, PARK_HEIGHT_FIXED = 3.0, 4.0


def _look_at_quat_opengl(eye, target):
    from isaaclab.utils.math import create_rotation_matrix_from_view, quat_from_matrix
    eye_t = torch.tensor([eye], dtype=torch.float32)
    target_t = torch.tensor([target], dtype=torch.float32)
    rot = create_rotation_matrix_from_view(eye_t, target_t, up_axis="Z")
    return tuple(quat_from_matrix(rot)[0].tolist())


class ForgeEnvJointPosPi05(ForgeEnv):
    """FORGE + cameras + 8D action interface: 7 absolute joint targets + gripper."""

    def __init__(self, cfg, render_mode=None, gripper_can_open: bool = True, robot_profile=None,
                 camera_size: int = CAMERA_SIZE, **kwargs):
        """gripper_can_open: when False, the policy's gripper channel
        (action[:, 7]) is ignored every step and the gripper target is left
        at whatever it already was — which, since nothing else ever writes
        it in that case, stays at FORGE's own reset-time grasp width
        (close_gripper_in_place(), factory_env.py) for the entire episode.
        Added because the pretrained checkpoint's zero-shot gripper output
        tends to open the gripper early in an episode (plausible cause:
        DROID demonstrations overwhelmingly start reaching toward an object
        with the gripper open, not already holding one — an episode-start
        condition FORGE's own task never matches) — dropping the held peg
        before any insertion attempt is possible. This is a blunt, temporary
        workaround, not a fix to that distribution mismatch itself."""
        self._gripper_can_open = gripper_can_open
        self._camera_size = int(camera_size)     # read by _setup_scene, which runs inside super().__init__
        self._profile = robot_profile if robot_profile is not None else get_profile("franka")
        self._is_robotiq = self._profile.gripper == "robotiq_2f85"
        self._tactile_sensors = {}          # "left" / "right" -> ContactSensor (profiles with taxels only)
        self._zone_sync = None              # fallback, see _init_zone_sync
        self._finger_adapter = None         # Robotiq only, see _install_gripper_adapter
        super().__init__(cfg, render_mode=render_mode, **kwargs)
        if self._tactile_sensors:
            self._init_tactile()
            self._sync_zones()
        if self._is_robotiq:
            self._install_gripper_adapter()

    # ------------------------------------------------------------------ gripper (robot profile)

    def _theta_to_width(self, theta):
        """Robotiq finger joint angle (rad, 0 = open) -> FORGE's width per finger (m, 0 = closed, GRIPPER_OPEN_WIDTH = open)."""
        return GRIPPER_OPEN_WIDTH * (1.0 - theta / self._finger_adapter["theta_max"]).clamp(0.0, 1.0)

    def _compute_intermediate_values(self, dt):
        """FORGE's own, then (Robotiq) the gripper columns of FORGE's joint_pos copy are put in FORGE's convention.

        FORGE writes self.joint_pos back to the simulation (its reset IK loop) and builds its gripper targets from it:
        every joint tensor on FORGE's side must therefore hold "width per finger" in columns 7: (what the Franka Hand's
        prismatic fingers are), and only the two robot methods wrapped in _install_gripper_adapter see real angles."""
        super()._compute_intermediate_values(dt)
        if self._finger_adapter is not None:
            self.joint_pos[:, 7:] = self._theta_to_width(self.joint_pos[:, 7]).unsqueeze(-1)

    def gripper_width(self, fresh: bool = False):
        """(num_envs,) finger opening in FORGE's convention: m per finger, 0 = closed, GRIPPER_OPEN_WIDTH = fully open,
        whatever the gripper (for the Robotiq: the linear image of the finger joint angle, 0 rad = open).
        fresh=False reads FORGE's own joint_pos (refreshed by its observation code, what the policy was given until
        now); fresh=True reads the simulation's current state."""
        if self._finger_adapter is not None:
            return self._theta_to_width(self._robot.data.joint_pos[:, 7]) if fresh else self.joint_pos[:, 7]
        return (self._robot.data.joint_pos if fresh else self.joint_pos)[:, 7]

    def gripper_effort(self):
        """(num_envs,) torque (N.m) that the finger joint's PD law demanded at the last physics sub-step, clipped to its effort
        limit (Isaac Lab's applied_torque: the COMMAND of the motor, not a measured joint torque). Robotiq only (the Franka
        Hand's fingers are prismatic: a force, in another unit); None for the Franka Hand."""
        return self._robot.data.applied_torque[:, 7] if self._is_robotiq else None

    def gripper_info(self):
        """What the adapter measured / uses (debug op `robot_info` of the server); {} for the Franka Hand."""
        if self._finger_adapter is None:
            return {}
        a = self._finger_adapter
        return {"theta_max_rad": a["theta_max"], "mimic_joints": a["names"], "mimic_slope": a["slope"].tolist(),
                "mimic_offset": a["offset"].tolist(), "calibration": a["calibration"],
                "zones_are_articulation_links": self._zones_are_links(),
                "zone_sync_fallback": self._zone_sync is not None}

    def _install_gripper_adapter(self):
        """Robotiq 2F-85: make FORGE's "width per finger" columns drive the single finger joint + its mimic joints.

        Joint order of NVIDIA's USD (verified with scripts/isaaclab/inspect_robot_usd.py --spawn): 0-6 panda_joint1-7,
        7 finger_joint (the only driven gripper joint, 0 = open .. upper limit = closed), 8-12 mimic joints. FORGE
        writes the gripper as width w in columns 7:9 (target) and 7: (reset state). The two robot methods below
        replace column 7 by theta = theta_max * (1 - w / GRIPPER_OPEN_WIDTH) and the mimic columns by
        slope * theta + offset, measured here in free air (a mimic joint is a PhysX constraint: a reset state that
        disagrees with it is fought by the solver). Only full-width tensors (num_joints columns, no joint_ids)
        are converted: that is the only way FORGE and this file call them.
        """
        robot = self._robot
        names = list(robot.data.joint_names)
        if names.index("finger_joint") != 7:
            raise RuntimeError(f"finger_joint is not joint 7 in this USD: {names}")
        mimic = ["right_outer_knuckle_joint", "left_inner_finger_joint", "right_inner_finger_joint",
                 "left_inner_finger_knuckle_joint", "right_inner_finger_knuckle_joint"]
        ids = [names.index(n) for n in mimic]
        theta_max = float(robot.data.joint_pos_limits[0, 7, 1])
        adapter = {"theta_max": theta_max, "names": mimic, "ids": ids,
                   "slope": torch.zeros(len(ids), device=self.device), "offset": torch.zeros(len(ids), device=self.device)}
        adapter["calibration"] = self._calibrate_mimic(adapter)
        self._finger_adapter = adapter

        raw_set_target = robot.set_joint_position_target
        raw_write_state = robot.write_joint_state_to_sim
        num_joints = robot.num_joints

        def convert(q):
            if q.dim() != 2 or q.shape[-1] != num_joints:
                return q
            q = q.clone()
            theta = theta_max * (1.0 - q[:, 7] / GRIPPER_OPEN_WIDTH).clamp(0.0, 1.0)
            q[:, 7] = theta
            q[:, ids] = theta.unsqueeze(-1) * adapter["slope"] + adapter["offset"]
            return q

        def set_target(target, joint_ids=None, env_ids=None):
            return raw_set_target(target if joint_ids is not None else convert(target), joint_ids=joint_ids, env_ids=env_ids)

        def write_state(position, velocity, joint_ids=None, env_ids=None):
            out = raw_write_state(position if joint_ids is not None else convert(position), velocity,
                                  joint_ids=joint_ids, env_ids=env_ids)
            self._sync_zones()
            return out

        robot.set_joint_position_target = set_target          # instance attributes: only this robot is affected
        robot.write_joint_state_to_sim = write_state
        print(f"[forge_env] Robotiq adapter: theta_max={theta_max:.4f} rad, mimic slope={adapter['slope'].tolist()} "
              f"offset={adapter['offset'].tolist()}", flush=True)

    def _calibrate_mimic(self, adapter, steps=60, max_steps=400):
        """Mimic joint angle = slope * finger_joint angle + offset, measured: drive the finger joint to 0 and to half its
        range in free air, wait until it rests, read all joints. Leaves the robot as found (joint state restored)."""
        robot, ids, theta_max = self._robot, adapter["ids"], adapter["theta_max"]
        q_start, v_start = robot.data.joint_pos.clone(), torch.zeros_like(robot.data.joint_vel)
        points = []
        for frac in (0.0, 0.5):
            target = q_start.clone()
            target[:, 7] = frac * theta_max
            for i in range(max_steps):
                robot.set_joint_position_target(target)
                self.scene.write_data_to_sim()
                self.sim.step(render=False)
                self.scene.update(dt=self.physics_dt)
                if i + 1 >= steps and float(robot.data.joint_vel[:, 7:].abs().max()) < 0.02:
                    break
            points.append(robot.data.joint_pos[0].clone())
        robot.write_joint_state_to_sim(q_start, v_start)
        self._sync_zones()
        robot.set_joint_position_target(q_start)
        robot.reset()
        dtheta = points[1][7] - points[0][7]
        slope = (points[1][ids] - points[0][ids]) / dtheta
        offset = points[0][ids] - slope * points[0][7]
        # Gearing of the mimic joints in NVIDIA's USD is +-1 with no offset: anything else means the fingers hit
        # something during the measurement, then the authored values are used (signs from the measurement).
        bad = bool((torch.abs(dtheta) < 0.2 * theta_max) or (torch.abs(slope.abs() - 1.0) > 0.15).any()
                   or (offset.abs() > 0.05).any())
        if bad:
            print(f"[forge_env] WARNING mimic calibration looks wrong (slope {slope.tolist()}, offset {offset.tolist()}); "
                  "using slope = +-1, offset = 0", flush=True)
            slope, offset = torch.sign(slope), torch.zeros_like(offset)
        adapter["slope"], adapter["offset"] = slope, offset
        return {"measured_dtheta_rad": float(dtheta), "fallback": bad}

    # ------------------------------------------------------------------ taxels (robot profile with tactile)

    def tactile_grids(self):
        """(num_envs, 2, TACTILE_ROWS, TACTILE_COLS) net contact force (N) of each zone, [:, 0] left finger, [:, 1] right.
        Mean over the `decimation` physics sub-steps of the last env step of the norm of the force of each zone; row 0 =
        fingertip end. Zones are rigid bodies with a contact report: this is the contact force the solver applied to
        them (normal + friction), not a calibrated taxel reading."""
        out = []
        for side in ("left", "right"):
            sensor = self._tactile_sensors[side]
            force = torch.linalg.norm(sensor.data.net_forces_w_history, dim=-1).mean(dim=1)    # (N, bodies)
            out.append(force[:, self._tactile_order[side]].reshape(self.num_envs, TACTILE_ROWS, TACTILE_COLS))
        return torch.stack(out, dim=1)

    def _init_tactile(self):
        import re
        self._tactile_order = {}
        for side, sensor in self._tactile_sensors.items():
            rc = [tuple(int(v) for v in re.fullmatch(r"zone_r(\d+)_c(\d+)", n).groups()) for n in sensor.body_names]
            want = [(r, c) for r in range(TACTILE_ROWS) for c in range(TACTILE_COLS)]
            if sorted(rc) != want:
                raise RuntimeError(f"tactile sensor {side}: zones {sensor.body_names} are not the {TACTILE_ROWS}x{TACTILE_COLS} grid")
            self._tactile_order[side] = torch.tensor([rc.index(w) for w in want], device=self.device)
        if not self._zones_are_links():
            self._init_zone_sync()
        print(f"[forge_env] tactile: {TACTILE_ROWS}x{TACTILE_COLS} zones per finger, zones are articulation links: "
              f"{self._zones_are_links()}, sync fallback: {self._zone_sync is not None}", flush=True)

    def _zones_are_links(self):
        return any(n.startswith("zone_r") for n in self._robot.body_names)

    def _init_zone_sync(self):
        """FALLBACK, only if PhysX did not make the zones links of the articulation (tactile_exclude_zone_joints, or a
        link limit): then they are free bodies held to the fingers by fixed joints, which write_joint_state_to_sim
        (every reset) does not move: the joints would drag them over 0.4 m through the table and the peg at the next
        step. After each teleport of the arm the zones are put where their joints want them."""
        import re
        from isaacsim.core.simulation_manager import SimulationManager
        from isaaclab.sim.utils.stage import get_current_stage
        from pxr import UsdPhysics
        stage, sim_view = get_current_stage(), SimulationManager.get_physics_sim_view()
        names = list(self._robot.body_names)
        self._zone_sync = []
        for side in ("left", "right"):
            view = sim_view.create_rigid_body_view(f"/World/envs/env_*/Robot/TactileZones/{side}/zone_r*_c*")
            offsets, envs = [], []
            for path in view.prim_paths:
                joint = UsdPhysics.Joint(stage.GetPrimAtPath(path + "/fixed_joint"))
                offsets.append(list(joint.GetLocalPos0Attr().Get()))
                envs.append(int(re.search(r"/env_(\d+)/", path).group(1)))
            self._zone_sync.append({
                "view": view, "off": torch.tensor(offsets, dtype=torch.float32, device=self.device),
                "env": torch.tensor(envs, device=self.device), "finger": names.index(f"{side}_inner_finger"),
                "idx": torch.arange(view.count, dtype=torch.int32, device=self.device)})

    def _sync_zones(self):
        if not self._zone_sync:
            return
        try:
            from isaaclab.utils.math import quat_apply
            from isaacsim.core.simulation_manager import SimulationManager
            SimulationManager.get_physics_sim_view().update_articulations_kinematic()
            links = self._robot.root_physx_view.get_link_transforms()               # (N, bodies, 7), x y z qx qy qz qw
            for z in self._zone_sync:
                tf = links[z["env"], z["finger"]]
                pos = tf[:, :3] + quat_apply(tf[:, [6, 3, 4, 5]], z["off"])
                z["view"].set_transforms(torch.cat([pos, tf[:, 3:7]], dim=-1).contiguous(), z["idx"])
                z["view"].set_velocities(torch.zeros(len(pos), 6, device=self.device), z["idx"])
        except Exception as e:        # best effort: report once, then stop trying
            print(f"[forge_env] WARNING zone sync failed ({e!r}); disabled", flush=True)
            self._zone_sync = None

    def _setup_scene(self):
        super()._setup_scene()

        ext_rot = _look_at_quat_opengl(EXTERIOR_EYE, EXTERIOR_TARGET)
        self._exterior_cam = TiledCamera(TiledCameraCfg(
            prim_path="/World/envs/env_.*/ExteriorCam",
            offset=TiledCameraCfg.OffsetCfg(pos=EXTERIOR_EYE, rot=ext_rot, convention="opengl"),
            data_types=["rgb"], width=self._camera_size, height=self._camera_size,
            spawn=sim_utils.PinholeCameraCfg(focal_length=EXTERIOR_FOCAL, clipping_range=(0.01, 10.0)),
            update_latest_camera_pose=True,
        ))
        wrist = self._profile.wrist_camera
        wrist_spawn = dict(focal_length=wrist.focal_length, clipping_range=(0.01, 10.0))
        if wrist.horizontal_aperture is not None:
            wrist_spawn["horizontal_aperture"] = wrist.horizontal_aperture
        self._wrist_cam = TiledCamera(TiledCameraCfg(
            prim_path=f"/World/envs/env_.*/Robot/{wrist.mount}/WristCam",
            offset=TiledCameraCfg.OffsetCfg(pos=wrist.pos, rot=wrist.rot, convention=wrist.convention),
            data_types=["rgb"], width=self._camera_size, height=self._camera_size,
            spawn=sim_utils.PinholeCameraCfg(**wrist_spawn),
            update_latest_camera_pose=True,
        ))
        self.scene.sensors["exterior_cam"] = self._exterior_cam
        self.scene.sensors["wrist_cam"] = self._wrist_cam

        if self._profile.tactile:
            # one sensor per finger: Isaac Lab's ContactSensor takes its bodies as the direct children of ONE prim.
            # history_length = decimation: env.step() updates the scene after every physics sub-step, so the buffer
            # holds the forces of the sub-steps of the last env step.
            for side in ("left", "right"):
                sensor = ContactSensor(ContactSensorCfg(
                    prim_path=f"/World/envs/env_.*/Robot/TactileZones/{side}/zone_r.*_c.*",
                    history_length=int(self.cfg.decimation), update_period=0.0, debug_vis=False))
                self._tactile_sensors[side] = sensor
                self.scene.sensors[f"tactile_{side}"] = sensor

    def _pre_physics_step(self, action):
        """Cache the joint-position TARGET once per env.step().

        _apply_action runs `decimation` (8) times per env.step() (isaaclab's
        DirectRLEnv.step()); the target is computed here, once, and held fixed
        across those sub-steps. With absolute targets it does not depend on the
        live joint position at all, so there is nothing to drift between
        sub-steps (an earlier version added a per-step increment to the live
        position on every sub-step and compounded it).

        No EMA smoothing of the action itself (see module docstring).
        """
        env_ids = self.reset_buf.nonzero(as_tuple=False).squeeze(-1)
        if len(env_ids) > 0:
            self._reset_buffers(env_ids)
        self.actions = action.clone().to(self.device)

        if self.last_update_timestamp < self._robot._data._sim_timestamp:
            self._compute_intermediate_values(dt=self.physics_dt)

        arm_target = self.actions[:, 0:7]     # absolute joint targets (rad)
        gripper_cmd = self.actions[:, 7]      # DROID convention: 0=open, 1=closed

        target = self.ctrl_target_joint_pos.clone()
        target[:, 0:7] = arm_target           # used as-is: no dependence on the live position
        if self._gripper_can_open:
            finger_width = (1.0 - gripper_cmd).clamp(0.0, 1.0) * GRIPPER_OPEN_WIDTH
            target[:, 7:9] = finger_width.unsqueeze(-1)
        # else: target[:, 7:9] left as cloned from self.ctrl_target_joint_pos,
        # i.e. whatever it already was — the policy's gripper output is never
        # read into the command at all.

        self.ctrl_target_joint_pos[:] = target
        self._target_joint_pos = target  # held fixed across all decimation substeps

    def _apply_action(self):
        """Apply the FIXED target computed once in _pre_physics_step — no
        recomputation here, deliberately (see that method's docstring)."""
        # FORGE's own _apply_action (which we fully replace) sets these two —
        # they feed only its dense reward's action penalty (_get_rewards,
        # pos_error = norm(self.delta_pos)), which we don't use (sparse,
        # ground-truth success instead). Isaac Lab's step() calls
        # _get_rewards() unconditionally regardless, so these must exist to
        # avoid an AttributeError even though their value is never read by us.
        self.delta_pos = torch.zeros_like(self.fingertip_midpoint_pos)
        self.delta_yaw = torch.zeros(self.num_envs, device=self.device)

        self._robot.set_joint_position_target(self._target_joint_pos)
        # FORGE's own _reset_idx (inherited unmodified) calls
        # close_gripper_in_place() in a 0.25s settling loop right after reset,
        # which computes torques via FORGE's task-space controller and applies
        # them with set_joint_effort_target() on the ARM DOFs — not just the
        # gripper, despite the name. That call is sticky: whatever value it
        # last set stays applied every physics step until overwritten, and we
        # never touch effort target ourselves (position control only), so the
        # last reset-time torque silently persisted for the entire episode —
        # confirmed as the cause of the constant (non-decaying) drift measured
        # on joint[0]/joint[2] in testing. Explicitly zeroed every step so no
        # stray effort command can ever linger, regardless of what reset does.
        self._robot.set_joint_effort_target(torch.zeros_like(self._target_joint_pos))

    # ------------------------------------------------------------------ real reset (all environments together)

    def hold_action(self):
        """(num_envs, 8) action that keeps every arm and gripper where it is. Actions are ABSOLUTE joint targets, so an
        all-zero action would drive every joint to 0 rad. Gripper: 0 = open, 1 = closed (the policy's convention)."""
        q = self._robot.data.joint_pos[:, 0:7]
        cmd = (1.0 - self.gripper_width(fresh=True) / GRIPPER_OPEN_WIDTH).clamp(0.0, 1.0)
        return torch.cat([q, cmd.unsqueeze(-1)], dim=-1).clone()

    # ------------------------------------------------------------------ grasp at reset (the held object's tilt in the fingers)

    grasp_pin_steps = 0     # server setting `reset_grasp_pin` (ForgeSim sets it): how many iterations of the closing loop keep the held object's orientation, 0 = off
    grasp_hold_steps = 0    # server setting `reset_grasp_hold` (GearMesh only): how many iterations of the closing loop keep the gear from rising above `grasp_hold_mm` below the fingertip, 0 = off
    grasp_hold_mm = 16.5    # `reset_grasp_hold_mm`: the ceiling of the gear's origin, mm below the fingertip (16.5 = FORGE's own placement: medium_gear_base_offset z + height / 2 * 1.1; its noise only lowers it)
    last_grasp_hold = None  # what the hold did in the last pass of the last reset: one dict per iteration that moved a gear (see _hold_gear_ceiling)

    def randomize_initial_state(self, env_ids):
        """FORGE's own, plus the bookkeeping of `close_gripper_in_place` (one reset pass = one call of this method)."""
        self._closing_calls, self._straight_quat, self.last_grasp_hold = 0, None, []
        out = super().randomize_initial_state(env_ids)
        if self.gear_lower_stage == 0 and self._gear_lowering_on():
            self.lower_gear_in_hand()
        return out

    def close_gripper_in_place(self):
        """FORGE's own, called once per iteration of the 0.25 s closing loop of the reset. With `grasp_pin_steps` > 0 the held object's ORIENTATION is
        put back to the one it was placed with (identity relative to the hand: its axis is vertical) before each of the first `grasp_pin_steps` physics steps.
        Why: gravity is off during the whole reset, and the object is placed straight, but the pads touch it one after the other and the contact turns it
        about a horizontal axis (GearMesh, `grasp_tilt` probe: up to 25 degrees on 7 seeds, 3 of them above 7) within a few physics steps; once the fingers are closed that
        tilt is frozen, and a gear in the fingers tilted by several degrees does not go onto its shaft. Only the orientation is written (position and linear
        velocity stay what the physics made them, the angular velocity is zeroed): the fingers still push the object where they push it. 0 = FORGE's reset as it was."""
        if self.grasp_pin_steps > 0 and self._closing_calls < self.grasp_pin_steps:
            held = self._held_asset
            if self._straight_quat is None:
                self._straight_quat = held.data.root_quat_w.clone()
            write_pose = getattr(held, "write_root_link_pose_to_sim", None) or held.write_root_pose_to_sim
            write_velocity = getattr(held, "write_root_com_velocity_to_sim", None) or held.write_root_velocity_to_sim
            velocity = torch.cat([held.data.root_lin_vel_w, torch.zeros_like(held.data.root_ang_vel_w)], dim=-1)
            write_pose(torch.cat([held.data.root_pos_w, self._straight_quat], dim=-1))
            write_velocity(velocity)
        if self.grasp_hold_steps > 0 and self._closing_calls < self.grasp_hold_steps and self.cfg_task.name == "gear_mesh":
            self._hold_gear_ceiling()
        self._closing_calls += 1
        super().close_gripper_in_place()

    def _hold_gear_ceiling(self):
        """GearMesh, `grasp_hold_steps` > 0: before each of the first `grasp_hold_steps` physics steps of the closing of the fingers, a gear whose origin has risen above `grasp_hold_mm` below the fingertip is
        put back down to that height (straight down: x, y and the orientation are what the physics made them; its upward velocity is cancelled). Why: FORGE writes the gear into the hand at that height and
        closes the fingers, and nothing checks where it ends; with the Robotiq 74 starts of 500 (14.8 %, fixed evaluation of GearMesh) end higher than 15 mm below the fingertip, where the gear
        no longer reaches the task (docs/demos/demos.md). Whether the fingers push the gear up while they close is what this tries (scripts/demos/closing_trace.py measures it). ONE-SIDED: a gear already at or below the ceiling, and every environment that never rises above it, is not written at all
        (the starts that were good stay what they were). 0 = FORGE's reset as it was."""
        held = self._held_asset
        rel_mm = (held.data.root_pos_w[:, 2] - self.scene.env_origins[:, 2] - self.fingertip_midpoint_pos[:, 2]) * 1e3
        excess = (rel_mm + self.grasp_hold_mm).clamp(min=0.0)               # > 0: the origin is above the ceiling by that many mm
        ids = torch.nonzero(excess > 0.0).squeeze(-1)
        if ids.numel() == 0:
            return
        down = torch.zeros(len(ids), 3, device=self.device)
        down[:, 2] = excess[ids] * 1e-3
        lin = held.data.root_lin_vel_w[ids].clone()
        lin[:, 2] = lin[:, 2].clamp(max=0.0)
        write_pose = getattr(held, "write_root_link_pose_to_sim", None) or held.write_root_pose_to_sim
        write_velocity = getattr(held, "write_root_com_velocity_to_sim", None) or held.write_root_velocity_to_sim
        write_pose(torch.cat([held.data.root_pos_w[ids] - down, held.data.root_quat_w[ids]], dim=-1), env_ids=ids)
        write_velocity(torch.cat([lin, held.data.root_ang_vel_w[ids]], dim=-1), env_ids=ids)
        self.last_grasp_hold.append({"call": int(self._closing_calls), "envs": [int(i) for i in ids.tolist()], "excess_mm": [float(x) for x in excess[ids].tolist()]})

    # ------------------------------------------------------------------ GearMesh: a gear held too high in the fingers

    gear_lower_below_mm = 0.0      # server setting `reset_gear_lower_below_mm` (ForgeSim sets it): a gear held less than this far below the fingertip is lowered; 0 = off (FORGE's reset as it was)
    gear_lower_target_mm = 16.5    # `reset_gear_lower_target_mm`: where a lowered gear ends, below the fingertip (FORGE's own placement)
    gear_lower_max_mm = 20.0       # `reset_gear_lower_max_mm`: a start that needs more is left as it is and reported
    gear_lower_stage = 0           # `reset_gear_lower_stage`: 0 = at the end of the closing of the fingers (inside the reset pass), 1 = after the hold step that ends the whole reset
    gear_regrasp_open_mm = 0.0     # `reset_gear_regrasp_open_mm`: 0 = the gear's pose is just written; > 0 = the fingers of the environments that need it open to this width per finger, the gear is lowered, the fingers close again (stage 0 only)
    last_gear_lowering = None      # what the last reset did, per environment (see lower_gear_in_hand)

    def _gear_lowering_on(self):
        return self.gear_lower_below_mm > 0.0 and self.cfg_task.name == "gear_mesh"

    def grasp_offset_mm(self):
        """(N,) numpy, mm: the held object's origin minus the fingertip, z (negative = the origin is below the fingertip), the `grasp` of the probes. Fresh after any `step_sim_no_action`."""
        return ((self._held_asset.data.root_pos_w[:, 2] - self.scene.env_origins[:, 2] - self.fingertip_midpoint_pos[:, 2]) * 1e3).detach().cpu().numpy().astype(np.float64)

    def finger_gap_mm(self):
        """(N,) numpy, mm: the distance between the origins of the two finger bodies (the measure of closing_trace.py: 62-67 mm with a gear between the pads, 20.4 mm closed on nothing)."""
        names, pos = list(self._robot.body_names), self._robot.data.body_pos_w
        return (torch.linalg.norm(pos[:, names.index("panda_leftfinger")] - pos[:, names.index("panda_rightfinger")], dim=-1) * 1e3).detach().cpu().numpy().astype(np.float64)

    def gear_tilt_deg(self):
        """(N,) numpy: angle between the held object's axis and the vertical."""
        from isaaclab.utils.math import quat_apply
        axis = torch.zeros(self.num_envs, 3, device=self.device)
        axis[:, 2] = 1.0
        up = quat_apply(self._held_asset.data.root_quat_w, axis)[:, 2].clamp(-1.0, 1.0)
        return torch.rad2deg(torch.acos(up)).detach().cpu().numpy().astype(np.float64)

    def _write_held_down(self, ids, down_mm):
        """Moves the held object straight down by `down_mm` (one value per id), orientation kept, velocities zeroed. Nothing else is written."""
        held = self._held_asset
        down = torch.zeros(len(ids), 3, device=self.device)
        down[:, 2] = torch.as_tensor(down_mm, device=self.device, dtype=torch.float32) * 1e-3
        pose = torch.cat([held.data.root_pos_w[ids] - down, held.data.root_quat_w[ids]], dim=-1)
        write_pose = getattr(held, "write_root_link_pose_to_sim", None) or held.write_root_pose_to_sim
        write_velocity = getattr(held, "write_root_com_velocity_to_sim", None) or held.write_root_velocity_to_sim
        write_pose(pose, env_ids=ids)
        write_velocity(torch.zeros(len(ids), 6, device=self.device), env_ids=ids)
        held.reset()

    def lower_gear_in_hand(self):
        """GearMesh, `gear_lower_below_mm` > 0: every environment whose gear is held less than `gear_lower_below_mm` below the fingertip has the gear moved straight down in the closed fingers to
        `gear_lower_target_mm` below it (more than `gear_lower_max_mm` needed: left as it is). Only the gear's pose is written (velocities zeroed), no physics step is added: an environment whose gear is
        held low enough is not touched at all, so the starts that were good stay what they were. Returns whether a gear was moved. What it did is in `last_gear_lowering` (one dict per environment)
        and is printed when there is something to say."""
        from . import gear_lowering as gl
        grasp = self.grasp_offset_mm()
        plan = [gl.plan_lowering(g, self.gear_lower_below_mm, self.gear_lower_target_mm, self.gear_lower_max_mm) for g in grasp]
        move = [e for e, (d, ok) in enumerate(plan) if d > 0.0 and ok]
        self.last_gear_lowering = [{"grasp_before_mm": float(g), "lowering_mm": d if ok else 0.0, "needed_mm": d, "done": bool(d > 0.0 and ok)} for g, (d, ok) in zip(grasp, plan)]
        if move:
            ids, downs = torch.tensor(move, device=self.device, dtype=torch.long), [plan[e][0] for e in move]
            if self.gear_regrasp_open_mm > 0.0:
                self._regrasp_lower(ids, downs)
                after = self.grasp_offset_mm()
                for e in move:
                    self.last_gear_lowering[e]["regrasp"], self.last_gear_lowering[e]["grasp_after_mm"] = True, float(after[e])
            else:
                self._write_held_down(ids, downs)
        said = [f"env {e}: grasp {r['grasp_before_mm']:+.2f} mm -> " + (f"gear lowered by {r['lowering_mm']:.2f} mm" + (f" with the fingers opened to {self.gear_regrasp_open_mm:g} mm per finger, grasp now {r['grasp_after_mm']:+.2f} mm" if r.get("regrasp") else "") if r["done"] else f"needs {r['needed_mm']:.2f} mm, more than the {self.gear_lower_max_mm:g} mm allowed: left as it is")
                for e, r in enumerate(self.last_gear_lowering) if r["needed_mm"] > 0.0]
        if said:
            print(f"[forge_env] gear held too high (below {self.gear_lower_below_mm:g} mm, stage {self.gear_lower_stage}): " + "; ".join(said), flush=True)
        return bool(move)

    GEAR_REGRASP_OPEN_TIME = 0.15      # s the fingers are given to open (FORGE's closing of the fingers lasts 0.25 s)

    def _hold_fingers(self, width):
        """One iteration of FORGE's `close_gripper_in_place` (the arm holds the fingertip where it is, with the controller and the gains of the reset), with the finger target `width` (N, 1): m per finger, 0 = closed."""
        super().close_gripper_in_place()                       # FORGE's own (not the one of this class: no grasp pin here), its gripper target is 0
        self.ctrl_target_joint_pos[:, 7:9] = width
        self._robot.set_joint_position_target(self.ctrl_target_joint_pos)

    def _regrasp_lower(self, ids, down_mm):
        """The fingers of the environments `ids` open to `gear_regrasp_open_mm` per finger, their gear is moved straight down by `down_mm` (the other environments keep their fingers closed), and the
        fingers close again for 0.25 s, as at the reset: the pads take hold of the gear where it now is instead of pushing it back. Gravity is off and the controller is the one of the reset during all of it, and
        the bookkeeping of the end of FORGE's reset is done again afterwards. It adds physics steps: with num_envs > 1 the other environments get them too (not for num_envs = 1, where nothing is called when no gear is too high)."""
        import carb
        from isaaclab_tasks.direct.factory import factory_utils
        view = sim_utils.SimulationContext.instance().physics_sim_view
        view.set_gravity(carb.Float3(0.0, 0.0, 0.0))
        gains = torch.tensor(self.cfg.ctrl.reset_task_prop_gains, device=self.device).repeat((self.num_envs, 1))
        self.task_prop_gains = gains
        self.task_deriv_gains = factory_utils.get_deriv_gains(gains, self.cfg.ctrl.reset_rot_deriv_scale)
        opened = torch.zeros(self.num_envs, 1, device=self.device)
        opened[ids] = self.gear_regrasp_open_mm * 1e-3
        closed = torch.zeros_like(opened)
        elapsed = 0.0
        while elapsed < self.GEAR_REGRASP_OPEN_TIME:
            self._hold_fingers(opened)
            self.step_sim_no_action()
            elapsed += self.sim.get_physics_dt()
        self._write_held_down(ids, down_mm)
        elapsed = 0.0
        while elapsed < 0.25:
            self._hold_fingers(closed)
            self.step_sim_no_action()
            elapsed += self.sim.get_physics_dt()
        self.prev_joint_pos = self.joint_pos[:, 0:7].clone()
        self.prev_fingertip_pos = self.fingertip_midpoint_pos.clone()
        self.prev_fingertip_quat = self.fingertip_midpoint_quat.clone()
        self.actions = torch.zeros_like(self.actions)
        self.prev_actions = torch.zeros_like(self.actions)
        self.ee_angvel_fd[:, :] = 0.0
        self.ee_linvel_fd[:, :] = 0.0
        self.task_prop_gains = self.default_gains
        self.task_deriv_gains = factory_utils.get_deriv_gains(self.default_gains)
        view.set_gravity(carb.Float3(*self.cfg.sim.gravity))

    def lowering_trial(self, lowering_mm: float, steps: int):
        """Diagnostic, writes: lowers the gear of every environment by `lowering_mm` NOW, then takes `steps` physics steps with the targets as they are, and returns the grasp offset (mm) before and after
        each step: array (steps + 1, N). Says whether a lowering written into the closed fingers stays, is pushed back by the contacts, or was never applied. The state is left changed: reset after it."""
        series = [self.grasp_offset_mm()]
        self._write_held_down(torch.arange(self.num_envs, device=self.device), [float(lowering_mm)] * self.num_envs)
        for _ in range(int(steps)):
            self.step_sim_no_action()
            series.append(self.grasp_offset_mm())
        return np.stack(series)

    def park_assets(self, steps: int):
        """Trial, no effect (server setting `reset_parking_steps`, default 0 = off): break every contact the held and the fixed
        asset have with each other and with the robot, so that nothing of the previous episode's contacts is left for the
        reset to start from. Both assets are moved PARK_HEIGHT_HELD / PARK_HEIGHT_FIXED metres above their environment
        (velocities zeroed), then the physics is stepped `steps` times with the robot's last targets still applied. FORGE's
        own reset puts the assets back (`_set_assets_to_default_pose`). Hypothesis being tested: the hidden PhysX contact state
        that makes a start depend on the previous episode (docs/envs/isaaclab_env.md N1) lives in contact pairs that exist when
        the reset begins, and separating the pairs ends it. REFUTED on the cluster: with the assets parked 3 / 4 m away for 2 steps the
        start of a (seed, round) still depended on the previous episode (docs/envs/isaaclab_env.md 7.4). Kept for experiments only; the fix is
        `rebuild_world` (`reset_rebuild: 2`)."""
        for asset, lift in ((self._held_asset, PARK_HEIGHT_HELD), (self._fixed_asset, PARK_HEIGHT_FIXED)):
            state = asset.data.default_root_state.clone()
            state[:, 0:3] = self.scene.env_origins
            state[:, 2] += lift
            state[:, 7:] = 0.0
            write_pose = getattr(asset, "write_root_link_pose_to_sim", None) or asset.write_root_pose_to_sim
            write_velocity = getattr(asset, "write_root_com_velocity_to_sim", None) or asset.write_root_velocity_to_sim
            write_pose(state[:, 0:7])
            write_velocity(state[:, 7:])
        for _ in range(steps):
            self.step_sim_no_action()
        print(f"[env_server] park_assets: held asset at +{PARK_HEIGHT_HELD} m, fixed asset at +{PARK_HEIGHT_FIXED} m, "
              f"{steps} physics step(s) done", flush=True)      # trial only: proves in the server log that the parking ran

    def rebuild_world(self):
        """The fix for the Robotiq start state that depended on the previous episode (server setting `reset_rebuild`, YAML default 2 in
        the three FORGE tasks; 0 = off): destroy the PhysX scene and create it again, so that nothing the solver kept from the previous
        episodes is left. What differs between a start after a fresh server and after another episode is
        state INSIDE PhysX (docs/envs/isaaclab_env.md N1: nothing readable from Python differs before the gripper closes; the same sequence
        from a fresh server is bit-identical). `sim.reset()` (soft=False) is what DirectRLEnv.__init__ calls once: the timeline is stopped
        and played, the assets drop their views and create them again (AssetBase._initialize_callback), the PxScene is built again from
        the USD. What FORGE sets AFTER that call in its own __init__ and that lives in PhysX (the startup events, the link inertias,
        the three frictions) is done again, in the same order. Python side nothing changes: the reset that follows writes every state.
        Measured (L40S, Robotiq): `reset_rebuild: 2` with `reset_passes: 2` gives `differ` 0/24 and exactly 0.0 mm on PegInsert, GearMesh
        and NutThread (tests/test_isaac_finger_sweep.py, tests/test_isaac_fidelity.py); one call takes 2.1 s (1 env) to 2.8 s (64 envs);
        no memory growth over 200 calls (tests/test_isaac_reset_drift.py)."""
        import time
        from isaaclab_tasks.direct.factory import factory_utils
        t0 = time.perf_counter()
        self.sim.reset()
        if self.cfg.events and "startup" in self.event_manager.available_modes:
            self.event_manager.apply(mode="startup")
        factory_utils.set_body_inertias(self._robot, self.scene.num_envs)
        self._set_default_dynamics_parameters()
        if self._zone_sync is not None:                      # views of the fallback zone sync were made on the scene that is gone
            self._init_zone_sync()
        if not (self._robot.is_initialized and self._held_asset.is_initialized and self._fixed_asset.is_initialized):
            raise RuntimeError("rebuild_world: an asset was not initialised again by sim.reset()")
        print(f"[env_server] rebuild_world: PhysX scene created again in {time.perf_counter() - t0:.2f} s", flush=True)

    def reset_lockstep(self, seed=None, passes: int = 1, parking_steps: int = 0, rebuild=0):
        """The REAL FORGE reset of ALL environments together, then one hold step so the cameras show the new state.
        This is the only reset of the server: it starts a round (episode_manager.py).

        seed: reseeds the global torch RNG with torch_deterministic=True BEFORE each reset pass (not passed to
          env.reset(): that would reseed a second time, non-deterministically; see the notes in isaaclab/utils/seed.py).
          All randomizations of FORGE (peg and socket pose noise, force threshold, ...) are batched draws from that one
          generator, so the start state of environment i is a function of (seed, num_envs, i): reproducible for a fixed
          num_envs: bit for bit when the same sequence of resets and steps is replayed from a fresh server, and, with
          `reset_rebuild: 2` + `reset_passes: 2`, independent of the episode that ran just before (without it, on the Robotiq, a
          small dependence, tests/test_isaac_fidelity.py::test_where_a_reset_diverges). NOT equal to what a single environment gets from the same seed.
        passes: the whole reset is repeated this many times (YAML `reset_passes`, 2): the last pass is the one whose closure of the hand
          sets the start state (with `rebuild` 2 it starts from a fresh PhysX scene; see the task YAML).
        parking_steps: if > 0, `park_assets(parking_steps)` runs once before the first pass (setting `reset_parking_steps`;
          0 = the reset as it always was).
        rebuild: setting `reset_rebuild`. 0/False = off; 1/True = `rebuild_world()` runs once before the first pass (partial: nut 11/24
          environments still differ); 2 = it runs before EVERY pass, so the last closure of the hand on the object starts from a PhysX
          scene created again, with the same visible state whatever the previous episode (0/24 differ on the three tasks, with passes=2).
          Needs passes >= 2 (1 was not enough, measured).
        After the reset one hold step is taken so that the TiledCameras have rendered the new state (DirectRLEnv.reset
        renders nothing unless cfg.rerender_on_reset is set). Its cost: one control step of physics, as before.
        """
        if passes < 1:
            raise ValueError(f"passes must be >= 1, got {passes}")
        if parking_steps < 0:
            raise ValueError(f"parking_steps must be >= 0, got {parking_steps}")
        rebuild = int(rebuild)
        if rebuild not in (0, 1, 2):
            raise ValueError(f"rebuild must be 0 (off), 1 (before the first pass) or 2 (before every pass), got {rebuild}")
        if rebuild == 1:
            self.rebuild_world()
        if parking_steps > 0:
            self.park_assets(parking_steps)
        for _ in range(passes):
            if rebuild == 2:
                self.rebuild_world()
            if seed is not None:
                from isaaclab.utils.seed import configure_seed
                configure_seed(int(seed), torch_deterministic=True)
            self.reset()
        # Stock FORGE clears these per-episode logging buffers at the first step after a NATIVE reset (reset_buf is true
        # then). There is no native reset here, so it is done explicitly.
        self._reset_buffers(torch.arange(self.num_envs, device=self.device))
        self.step(self.hold_action())
        self.assert_no_native_reset()
        if self.gear_lower_stage == 1 and self._gear_lowering_on() and self.lower_gear_in_hand():
            self.step(self.hold_action())              # only when a gear was moved: the cameras show it, and the other starts (num_envs > 1) get one control step more
            self.assert_no_native_reset()

    def assert_no_native_reset(self):
        """Isaac Lab must never have reset an environment by itself: that would silently desynchronise the lockstep (and
        put a post-reset observation where the final one of an episode should be)."""
        if bool(self.reset_buf.any()):
            raise RuntimeError(
                "Isaac Lab reset an environment by itself (reset_buf is set). The server must set episode_length_s to a "
                "huge value so that _get_dones never reports a timeout: episodes are ended by the server only.")

    def inserted(self):
        """(num_envs,) bool: FORGE's own "inserted" test at the CURRENT state (xy < 2.5 mm and z below its threshold). For NutThread it is FORGE's
        full success test, the one its own `_get_rewards` and success prediction use: `check_rot=True` also asks that the hand's wrapped yaw is below
        `ee_success_yaw` (the hand starts at about 105 degrees and has to turn that far clockwise). The same test for the three tasks otherwise."""
        return self._get_curr_successes(success_threshold=self.cfg_task.success_threshold, check_rot=self.cfg_task.name == "nut_thread")

    def peg_socket_offset(self):
        """(num_envs, 3) metres, env frame: held peg base minus its TARGET pose in the socket. Same quantities as
        FORGE's own _get_curr_successes() (factory_utils helpers), from fresh asset poses: xy = norm(offset[:2]) is FORGE's
        `xy_dist` (success needs < 2.5 mm) and z its `z_disp` (success needs it below a height threshold)."""
        from isaaclab_tasks.direct.factory import factory_utils
        held_pos = self._held_asset.data.root_pos_w - self.scene.env_origins
        fixed_pos = self._fixed_asset.data.root_pos_w - self.scene.env_origins
        held_base_pos, _ = factory_utils.get_held_base_pose(
            held_pos, self._held_asset.data.root_quat_w, self.cfg_task.name,
            self.cfg_task.fixed_asset_cfg, self.num_envs, self.device)
        target_pos, _ = factory_utils.get_target_held_base_pose(
            fixed_pos, self._fixed_asset.data.root_quat_w, self.cfg_task.name,
            self.cfg_task.fixed_asset_cfg, self.num_envs, self.device)
        return held_base_pos - target_pos
