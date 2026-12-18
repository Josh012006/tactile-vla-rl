"""Whiteboard wiping on the FORGE environment (version A: the eraser is already in the closed gripper at reset).

Not run yet (no Isaac where this was written): validate with `scripts/probe_whiteboard.py` on the cluster before anything else.

The idea: keep FORGE's PegInsert machinery (reset, closing of the gripper on the held object, IK, force sensor, observations, the robot with its
taxels) and change only what the objects ARE.
    HeldAsset  (the peg)     -> the eraser   (whiteboard_assets.py: felt pad + handle; the fingers hold the handle)
    FixedAsset (the socket)  -> the board    (a horizontal slab; FORGE puts the hand above the fixed asset, so the eraser starts above the board)
What is added here:
    - the writing: ink.InkBoard (numpy, no Isaac, tested in tests/test_whiteboard_ink.py) + a coloured mesh above each board that shows it to the cameras;
    - the contact: a ContactSensor on the eraser filtered on the board gives the normal force; the eraser pose gives where and at which angle it rubs;
    - `inserted()`, the success flag of the server, is "erased fraction >= success_erased_fraction" (the name is FORGE's, the meaning is ours).
The FORGE quantities that no longer mean anything (peg_socket_offset, the insertion reward, ...) are still computed, harmlessly: nothing reads them.
Everything about the writing is a function of (seed, environment): the start of an episode stays reproducible like for the other tasks.
"""
import numpy as np
import torch

from isaaclab.sensors import ContactSensor, ContactSensorCfg

from ..whiteboard.ink import InkBoard
from ..whiteboard.params import DEFAULTS, whiteboard_params      # noqa: F401  (re-exported: forge_backend imports them from here)
from .forge_env import ForgeEnvJointPosPi05
from . import whiteboard_assets as wa

def apply_whiteboard_cfg(env_cfg, params: dict, log=print):
    """Swap the FORGE PegInsert assets for the eraser and the board, in the env cfg, BEFORE the environment is built."""
    board_usd, eraser_usd = wa.ensure_whiteboard_usds(params, log=log)
    task = env_cfg.task
    if task.name != "peg_insert":
        raise ValueError(f"the whiteboard task is built on FORGE's PegInsert (task_name Isaac-Forge-PegInsert-Direct-v0), got {task.name!r}")
    held, fixed = task.held_asset_cfg, task.fixed_asset_cfg
    held.height, held.diameter, held.mass = wa.ERASER_HEIGHT, wa.HANDLE_SIZE[0], float(params["eraser_mass"])
    if hasattr(held, "base_height"):
        held.base_height = 0.0
    fixed.height = float(params["board_thickness"])
    if hasattr(fixed, "base_height"):
        fixed.base_height = 0.0
    task.held_asset.spawn.usd_path = str(eraser_usd)
    task.fixed_asset.spawn.usd_path = str(board_usd)
    for asset, mass in ((task.held_asset, float(params["eraser_mass"])), (task.fixed_asset, float(params["board_mass"]))):
        if getattr(asset.spawn, "mass_props", None) is not None:           # FORGE read the *_asset_cfg.mass when its class was defined: set the spawn's copy too
            asset.spawn.mass_props.mass = mass
    # The board must NOT move. FORGE's FixedAsset is a dynamic body (gravity on, 0.05 kg): its own USD keeps it in place, ours did not (first probe, 16 Dec: the board
    # fell onto the table and no force ever reached the eraser). The 17 Dec. 2026 probe showed that a world joint in the board USD anchors it at the world origin in every environment, so the board is now a heavy free body resting on the table (`board_world_joint: false`). Do NOT use Isaac Lab's
    # `fix_root_link` here: the second probe showed "Nested articulation roots are not allowed" and the robot and the eraser were no longer found
    # (probable cause: it moves the articulation root to the parent prim, which is the environment prim that contains the robot and the eraser).
    spawn = task.fixed_asset.spawn
    if getattr(spawn, "rigid_props", None) is not None and bool(params.get("board_world_joint", False)):
        spawn.rigid_props.disable_gravity = True            # with the joint only: without it the board rests on the table under its own weight (board_z is where it came to rest)
    x, y, _ = task.fixed_asset.init_state.pos
    task.fixed_asset.init_state.pos = (x, y, float(params["board_z"]))
    noise = float(params["board_pos_noise"])
    task.fixed_asset_init_pos_noise = [noise, noise, 0.0]
    for name in ("fixed_asset_init_orn_deg", "fixed_asset_init_orn_range_deg"):
        if hasattr(task, name):
            setattr(task, name, 0.0)
    hand = list(task.hand_init_pos)
    hand[2] = float(params["hand_init_height"])
    task.hand_init_pos = hand
    log(f"[whiteboard] eraser {wa.ERASER_HEIGHT * 1000:.0f} mm high (pad {wa.PAD_SIZE}), board {params['board_size']} x {params['board_thickness']} m, "
        f"success at {float(params['success_erased_fraction']):.0%} erased (provisional), min force {params['min_force']} N")


class WhiteboardEnv(ForgeEnvJointPosPi05):
    """ForgeEnvJointPosPi05 whose objects are an eraser and a board (see the module docstring)."""

    def __init__(self, cfg, whiteboard: dict, **kwargs):
        self._wb = whiteboard_params(whiteboard)                  # read by _setup_scene, which runs inside super().__init__
        self._eraser_sensor = None
        self._ink_meshes = []
        self._ink_drawn = None
        self.ink = InkBoard(
            num_envs=int(cfg.scene.num_envs), board_size=tuple(self._wb["board_size"]), cell_m=float(self._wb["cell_m"]),
            writing_box=tuple(self._wb["writing_box"]), pen_width_m=float(self._wb["pen_width_m"]), strokes=tuple(self._wb["strokes"]),
            eraser_half_size=(wa.PAD_SIZE[0] / 2.0, wa.PAD_SIZE[1] / 2.0), min_force=float(self._wb["min_force"]))
        self.last_normal_force = None                             # (N,) newtons, mean over the sub-steps of the last control step
        super().__init__(cfg, **kwargs)

    # -- scene ----------------------------------------------------------------------------------------------------------
    def _setup_scene(self):
        super()._setup_scene()
        # The normal force of the board on the eraser. FORGE's assets already report contacts (activate_contact_sensors).
        self._eraser_sensor = ContactSensor(ContactSensorCfg(
            prim_path="/World/envs/env_.*/HeldAsset", filter_prim_paths_expr=["/World/envs/env_.*/FixedAsset"],
            history_length=int(self.cfg.decimation), update_period=0.0, debug_vis=False))
        self.scene.sensors["eraser_contact"] = self._eraser_sensor
        if self._wb["render_ink"]:
            self._build_ink_meshes()

    def _build_ink_meshes(self):
        """One coloured grid per environment, just above the top face of the board, at the board's INITIAL position (the board does not move: `board_pos_noise` 0)."""
        from isaaclab.sim.utils.stage import get_current_stage          # same import as forge_backend.py
        stage = get_current_stage()
        n = int(self.cfg.scene.num_envs)
        init = self.cfg.task.fixed_asset.init_state.pos                       # (x, y, z) in the environment frame: the board's bottom face
        z = float(init[2]) + float(self._wb["board_thickness"]) + wa.INK_LIFT
        for i in range(n):
            self._ink_meshes.append(wa.define_ink_mesh(stage, f"/World/envs/env_{i}/Ink", self.ink.cols, self.ink.rows, self.ink.cell_m, (init[0], init[1]), z))
        self._ink_drawn = np.full(n, -1, dtype=np.int64)          # ink cells drawn per environment (the ink only ever decreases: a count says if it changed)

    # -- the writing ----------------------------------------------------------------------------------------------------
    def _render_ink(self):
        if not self._ink_meshes:
            return
        counts = self.ink.ink.reshape(self.num_envs, -1).sum(axis=1)
        for i in np.nonzero(counts != self._ink_drawn)[0]:
            wa.set_ink_colors(self._ink_meshes[i], self.ink.ink[i].ravel())
        self._ink_drawn = counts

    def _normal_force(self) -> torch.Tensor:
        """(N,) newtons: the vertical force the board exerts on the eraser, averaged over the physics sub-steps of the last control step."""
        data = self._eraser_sensor.data
        matrix = getattr(data, "force_matrix_w_history", None)                # (N, history, bodies, filters, 3)
        if matrix is None:
            matrix = data.force_matrix_w.unsqueeze(1)                         # (N, 1, bodies, filters, 3): the last sub-step only
        return matrix[:, :, 0, 0, 2].mean(dim=1).clamp(min=0.0)

    def _eraser_pose_in_board(self):
        """((N, 2) metres: the eraser's origin in the board frame, (N,) rad: its yaw about the vertical). The board frame is the world's frame (the board is not
        turned) with its origin at the board's centre; the eraser's origin is the centre of its pad's bottom face."""
        held, fixed = self._held_asset.data, self._fixed_asset.data
        pos = (held.root_pos_w[:, :2] - fixed.root_pos_w[:, :2]).detach().cpu().numpy()
        w, x, y, z = (held.root_quat_w[:, k] for k in range(4))
        yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)).detach().cpu().numpy()
        return pos, yaw

    def _update_ink(self):
        force = self._normal_force()
        self.last_normal_force = force
        pos, yaw = self._eraser_pose_in_board()
        self.ink.erase(pos, yaw, force.detach().cpu().numpy())
        self._render_ink()

    # -- env interface ------------------------------------------------------------------------------------------------------
    def step(self, action):
        out = super().step(action)
        self._update_ink()
        return out

    IK_MAX_ATTEMPTS = 12

    def randomize_initial_state(self, env_ids):
        self._ik_attempts = 0
        return super().randomize_initial_state(env_ids)

    def set_pos_inverse_kinematics(self, ctrl_target_fingertip_midpoint_pos, ctrl_target_fingertip_midpoint_quat, env_ids):
        """FORGE retries the reset's IK in a `while True` until the hand is within 1 mm of its target above the board: when the target cannot be reached the reset never
        ends (17 Dec. 2026 probe: 40 minutes, no message). Here the first attempts are described and the 12th stops the run with the numbers that tell why."""
        pos_error, aa_error = super().set_pos_inverse_kinematics(ctrl_target_fingertip_midpoint_pos, ctrl_target_fingertip_midpoint_quat, env_ids)
        self._ik_attempts += 1
        if self._ik_attempts <= 2 or self._ik_attempts >= self.IK_MAX_ATTEMPTS:
            r = lambda t: np.round(t.detach().cpu().numpy(), 4).tolist()
            report = (f"reset IK attempt {self._ik_attempts}: envs {env_ids.tolist()}  position error {r(torch.linalg.norm(pos_error, dim=1))} m  angle error {r(torch.norm(aa_error, dim=1))} rad\n"
                      f"  target fingertip (env frame) {r(ctrl_target_fingertip_midpoint_pos[env_ids])}\n  fingertip now {r(self.fingertip_midpoint_pos[env_ids])}\n"
                      f"  board (env frame) {r(self._fixed_asset.data.root_pos_w - self.scene.env_origins)}  robot base {r(self._robot.data.root_pos_w - self.scene.env_origins)}\n"
                      f"  joint positions env {int(env_ids[0])}: {r(self.joint_pos[env_ids[0], :7])}")
            print(f"[whiteboard] {report}", flush=True)
            if self._ik_attempts >= self.IK_MAX_ATTEMPTS:
                raise RuntimeError("the reset's IK does not converge (see the numbers above): the target above the board cannot be reached, or the arm is blocked by the board\n" + report)
        return pos_error, aa_error

    def reset_lockstep(self, seed=None, **kwargs):
        """The writing is drawn FIRST (a function of the seed and of the environment), then FORGE's reset runs: its hold step already shows the new writing."""
        self.ink.reset(0 if seed is None else int(seed))
        self._render_ink()
        super().reset_lockstep(seed=seed, **kwargs)

    def inserted(self):
        """The server's success flag: the erased fraction of the writing has reached `success_erased_fraction` (see the module docstring)."""
        return torch.as_tensor(self.ink.success(float(self._wb["success_erased_fraction"])), device=self.device)

    def erased_fraction(self) -> np.ndarray:
        return self.ink.erased_fraction()

    def board_clean(self) -> np.ndarray:
        """(N,) bool: no ink left; with `end_on_success: false` the episode ends there (src/envs/episode_tracker.py)."""
        return self.ink.clean()
