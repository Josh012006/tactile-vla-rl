"""Teleoperation client for the FORGE simulations (PegInsert, GearMesh, NutThread) -- STEP 3/3: you drive the arm and record demos.

Runs on YOUR PC (Windows / WSL is fine), not on the cluster. The simulation keeps running in the env server (src/envs/isaaclab/server.py) on an
L40S node (jobs/env_server.sh); this script connects to it through an SSH tunnel and shows what the policy sees:

    left        exterior camera (224x224, enlarged)
    middle      wrist camera    (224x224, enlarged)
    far right   the TAXEL PANEL of the demo / replay videos (robot with taxels, i.e. robot=robotiq_2f85_tsf on the
                server): the two 7x4 grids of contact force (row 0 = fingertip at the bottom), the colour scale
                (0 .. --tactile-vmax N, same as tactile_vmax of the YAML), the verdict (BOTH FINGERS / ONE FINGER
                ONLY / NO CONTACT), zones max / sum, zones in contact, hand force, gripper effort. A robot without
                taxels gets the same placeholder as in the videos. --no-tactile removes the column.
    under       the offset peg -> hole (ground truth, simulation only), the command you sent, the contact force,
                the state of the inputs and the time of every round trip to the server

You move the held object (the peg, the gear or the nut; "peg" below means that object: it is rigidly held, the fingertip follows) with the mouse and
the keyboard. The task is the server's (its YAML, configs/task/*_forge.yaml): the client reads its name and its prompt from the server and sends nothing
task-specific. The orientation of the hand is held fixed, exactly as in the scripted demos, unless you turn it about the vertical with Q / E (NutThread:
the nut has to be screwed on; the other tasks never need it), and the gripper stays closed. Each control step the
server turns your move into 7 joint targets (FORGE's own IK), applies them and answers with the new observation:
one round trip per step (debug op "teleop_step" of src/envs/backend.py).

WHITEBOARD (the server runs configs/task/whiteboard_wipe.yaml: `sbatch jobs/job_teleop_server.sh --task whiteboard_wipe`, which sets success_hold_steps=1). The client sees it by itself:
you hold the eraser and wipe the writing. The pressure is automatic (the integral loop of the scripted demos, --target-force 5 N; --no-press-assist to press with W / S): the
eraser goes down on its own until it touches, then you only move it in x / y. The HUD shows the share erased, the normal force (green from the 3 N at which the eraser rubs)
and the eraser's position in the board frame. F = finish when you are done (the demo is kept when >= --min-erased, 95 %, is erased); a clean board or the step limit also
end it; Enter saves. Press C (AUTO steps) to wipe at a steady pace. The demos go to demos/isaaclab/Whiteboard_Robotiq_teleop, same keys as the scripted ones (+ eraser_pos,
normal_force, erased_fraction per step), so the conversion and the norm stats work unchanged.

THE SERVER must be started with ONE environment, the 5-step success rule of the scripted demos and a closed gripper:

    bash jobs/env_server.sh --set num_envs=1 --set success_hold_steps=5 --set gripper_can_open=false
    (or: sbatch jobs/job_teleop_server.sh, which starts it on an L40S and prints the node and the two commands to run on your PC)

The client checks all three at start-up and says what to change.

SLOW MOTION. The simulation only advances when you step it, and one step is always 1/15 s of simulated time, however
long it takes on the wall clock (~0.3-0.4 s through the tunnel, the simulation alone needs ~0.18 s). By default the
simulation steps ONLY when you give an input (mouse move, W/S or Space), so you can stop and look at no cost. What
is recorded is therefore at the policy's 15 Hz, in the same format as the scripted demos. C switches to AUTO mode,
where the simulation steps at every loop even without input (needed to let the 5 "inserted" steps pass once the peg
is in the hole).

RECORDING. Every step is kept in memory: the observation the move was computed from, and the 8 values sent to the arm
(7 absolute joint targets + gripper 1.0), exactly like collect_waypoint_demos.py. An episode ends 5 steps in a row
after FORGE says "inserted" (same rule as the scripted demos), or at the step limit. When it succeeded, press Enter:
the whole episode is sent to the env server, which writes it ON THE CLUSTER, in --out-dir (relative to the project
root there, default demos/isaaclab/Forge<Task>_Robotiq_teleop with <Task> from the server's task (ForgePegInsert, ForgeGearMesh, ForgeNutThread), in the
`demos` link to scratch):

    ep_0000_seed100.npz   exterior_image, wrist_image, joint_position, gripper_position, ft_force,
                          peg_socket_offset, actions, prompt, seed  (same keys as the scripted demos), plus
                          tactile (T, 2, 7, 4) and gripper_effort (T,) when the server's robot has taxels
    index.jsonl           one line per saved demo: seed, steps, wall seconds, final offset, max force, ...

then the next seed starts. While the demo is being compressed and sent, and while a seed is being (re)loaded, a loading bar with a percentage covers the window (see LOADING BARS below).
Not saved: failed episodes, and successes you skip with R / B / Z (nothing is written
until you press Enter). The numbering ep_NNNN continues after the files already in the folder, so you can quit and
come back; use another --seed for the next session (the same seed gives the same start state).

This file is self-contained on purpose: it imports nothing from the repo (the wire format of src/envs/wire.py is copied below). Install (PowerShell, or WSL):

    py -m venv teleop-venv
    teleop-venv\\Scripts\\activate
    pip install numpy pygame websockets msgpack

Tunnel (second terminal, leave it open; <node> = the node of your salloc, e.g. cn-l042):

    ssh -J mila -L 8102:localhost:8102 <node>

Run (this one file is all you need on the PC; copy scripts/demos/teleop_client.py there):

    python teleop_client.py --host localhost --port 8102 --seed 100

Controls (Tab first: the window must capture the mouse and the keyboard, otherwise nothing moves. The MOUSE is LOCKED at start-up: moving it does nothing, only the keys move the peg,
until you press M, which hands the peg to the mouse; M again locks it again. M is not Tab: Tab captures / releases the window, M locks / unlocks the mouse control):
    mouse        move the peg in the horizontal plane, as seen in the WRIST camera (right image): mouse up = towards
                 the top of that image, mouse right = towards its right (the hand goes where you point; the scene
                 then slides the other way in the image). --view exterior uses the left image instead.
                 No button to hold: once captured and unlocked with M, every movement counts (locked: none does). The pixels travelled since the previous
                 step are added up and sent as ONE move (a swipe = one step, capped at --max-xy-mm).
    arrow keys   the same directions: Up / Down / Left / Right = towards the top / bottom / left / right of the wrist
                 image. --key-xy-mm per step, repeated while the key is down; they add up with the mouse.
    W / S        peg up / down
    Q / E        turn the hand about the vertical, --yaw-rate-deg (1 degree) per step while the key is down (Q = counter-clockwise seen from above, E = clockwise).
                 The wrist-image directions of the mouse and the arrows turn with the hand. Needed for NutThread, harmless elsewhere (never pressed = fixed
                 orientation, as before). Two guards, both measured with scripts/demos/yaw_check.py: the commanded yaw never leads the one the hand reached by more than
                 --yaw-lead-deg (3): the wrist stops at about 53 degrees on the Q side, and the command used to wind up far beyond it; and once the hand has been turned,
                 its horizontal position is held (the correction is at most --pos-lead-mm = 3 mm): the fingertip used to drift 25-35 mm over 180 degrees; its height is held too
                 (at most --z-lead-mm = 3 mm; W / S move what is held): the single IK solve also pushed the fingertip down by 0.1 mm per degree turned, which went down the nut by
                 6 mm with no key pressed (NutThread, December 2026). Hold a light S while you turn only if you want the nut pressed down.
    Shift        fine mode   (x 0.25: for the last millimetres)
    Ctrl         fast mode   (x 2.5; the yaw keys x 2)
    Space        one step with no move (let the arm settle)
    C            AUTO steps on / off (the simulation steps at every loop, also without input)
    Enter        after a SUCCESS: save the demo on the cluster and start the next seed
    Z            same seed again (discards the current episode: retry the same start state)
    R            next seed (discards the current episode)
    B            previous seed (discards the current episode; seed - 1, never below 0). A seed that was already saved is not detected: saving it again writes one more file
    M            mouse control on / off: LOCKED at start-up (moving the mouse does nothing), M unlocks it, M locks it again
    Tab          capture / release the mouse (the window)      Esc  quit
The caps per step (--max-xy-mm, --max-z-mm) are the same order as the scripted demos; the size of a move is
--xy-gain-mm per mouse pixel and --z-rate-mm per step with W / S. --speed S multiplies all the step sizes you do not give yourself (mouse, arrows, W / S, the caps, --max-joint-step and, on the
whiteboard, the descent --descend-mm): 3 by default on the whiteboard, 1 on the other tasks; a size given by hand is used as it is. The sizes in use are printed at start-up. If a direction is wrong for your window, use
--flip-x / --flip-y / --rotate-deg (the directions are printed at every reset).

LOADING BARS (the window used to freeze without a word during these two waits; both run in a thread while the window draws the bar, nothing else changes):
    Z / R / B / Enter  loading a seed: the percentage is an ESTIMATE, the time of the previous loads of this run (the server tells nothing about the progress of a reset); it never shows 100 %
                   before the seed is loaded, so it waits at 99 % if this one is slower.
    Enter          saving the demo: "compressing" (no percentage), then the REAL share of the message already sent to the server (the message goes in fragments of SEND_CHUNK bytes,
                   the bar follows the fragments handed to the connection, which is a little ahead of what the tunnel has carried), then "the cluster is writing the file".
The long-demo warning (orange step counter and "long demo, try to be quicker") starts after SOFT_LIMIT_FRACTION (60 %) of the episode length, printed at start-up; --soft-limit-steps overrides it.
"""
import argparse
import collections
import dataclasses
import io
import statistics
import sys
import threading
import time
from pathlib import Path

import msgpack
import numpy as np
import websockets.exceptions
import websockets.sync.client


# ---- msgpack + numpy: same wire format as src/envs/wire.py (copied, so no repo needed) ----
def _pack_array(obj):
    if isinstance(obj, np.ndarray):
        if obj.dtype.hasobject or obj.dtype.kind in "VOUS":
            raise TypeError(f"cannot serialise an array of dtype {obj.dtype}")
        return {"__ndarray__": True, "data": np.ascontiguousarray(obj).tobytes(), "dtype": obj.dtype.str, "shape": list(obj.shape)}
    if isinstance(obj, np.generic):
        return {"__npscalar__": True, "data": obj.item(), "dtype": obj.dtype.str}
    raise TypeError(f"cannot serialise {type(obj)}")


def _unpack_array(obj):
    if "__ndarray__" in obj:
        return np.ndarray(buffer=obj["data"], dtype=np.dtype(obj["dtype"]), shape=tuple(obj["shape"]))
    if "__npscalar__" in obj:
        return np.dtype(obj["dtype"]).type(obj["data"])
    return obj


def _pack(message):
    return msgpack.packb(message, default=_pack_array, use_bin_type=True)


def _unpackb(raw):
    return msgpack.unpackb(raw, object_hook=_unpack_array, raw=False)


# ---- Constants ------------------------------------------------------------------------------------
# Exterior camera pose of src/envs/isaaclab/forge_env.py (EXTERIOR_EYE / EXTERIOR_TARGET, env frame, m):
# only used to turn "mouse right / forward" into directions of the table plane as seen in the left image.
EXTERIOR_EYE = (1.05, 0.35, 0.35)
EXTERIOR_TARGET = (0.57, 0.02, 0.08)
# Wrist camera orientation in the fingertip frame (quaternion w x y z, ROS convention: image right = camera x, image
# down = camera y, optical axis = camera z). This is the Franka Hand camera; the server tells the one of its own robot
# (debug op "robot_info", see Session.start), this value is only the fallback for a server that does not know the op.
WRIST_ROT = (0.6916, -0.1471, -0.1471, 0.6916)
HOLD_AFTER_SUCCESS = 5      # same as the scripted demos: the episode ends this many steps after "inserted"
# Whiteboard task (a server whose robot_info says "whiteboard"): same numbers as src/envs/whiteboard/controller.py and scripts/demos/collect_whiteboard_demos.py
# (this file imports nothing from the repo; tests/test_whiteboard_collector.py checks they are equal).
WB_DESCEND_STEP = 0.004     # m per step while the eraser goes down to the board (before the first contact)
WB_ZOFF_RANGE = (-0.02, 0.004)
WB_PRESS_GAIN = 0.0004      # m per N of force error and per step
WB_FORCE_SMOOTHING = 0.5
WB_SPEED = 3.0               # whiteboard: every step size below is tripled unless --speed or the size itself is given (18 Dec. 2026: 50 steps just to go down at 4 mm)
# the step sizes that --speed scales, with their value at speed 1 (the defaults of the other tasks); the argument of each is None until resolve_step_sizes sets it
STEP_SIZES = {"xy_gain_mm": 0.1, "key_xy_mm": 2.0, "max_xy_mm": 10.0, "z_rate_mm": 4.0, "max_z_mm": 15.0, "max_joint_step": 0.05, "descend_mm": 4.0}
WB_SOFT_LIMIT_FRACTION = 0.85   # a scripted wipe takes 359 of the 450 steps: the orange warning of the other tasks (60 %) would nag all the time
# observation key -> array name in the .npz (same as RECORDED of collect_waypoint_demos.py)
RECORDED = {
    "observation/exterior_image_1_left": "exterior_image",
    "observation/wrist_image_left": "wrist_image",
    "observation/joint_position": "joint_position",
    "observation/gripper_position": "gripper_position",
    "extra/ft_force": "ft_force",
    "extra/peg_socket_offset": "peg_socket_offset",
}
# saved only when the server sends it (robot with taxels): (T, 2, 7, 4) N, [:, 0] left finger, [:, 1] right
RECORDED_OPTIONAL = {"extra/tactile": "tactile", "extra/gripper_effort": "gripper_effort"}


# ---- Connection to the env server ----------------------------------------------------------------
SEND_CHUNK = 256 * 1024     # bytes per websocket fragment of the demo upload: the loading bar moves at every one


def _fragments(message, on_send, chunk=SEND_CHUNK):
    """The bytes of `message` in fragments of one websocket message (the server reassembles them: nothing changes for it). `on_send(fraction)` is called when the
    connection asks for the next fragment, i.e. when the previous one has been handed to it: the share sent so far."""
    total = len(message)
    for start in range(0, total, chunk):
        yield message[start:start + chunk]
        on_send(min(1.0, (start + chunk) / total))


class RemoteEnv:
    """Client of src/envs/ws_server.py (ops spec / reset / step / debug), with ONE environment, plus a timer on every call."""

    def __init__(self, host, port):
        self.uri = f"ws://{host}:{port}"
        self.timings = collections.defaultdict(lambda: collections.deque(maxlen=200))   # name -> ms
        self._connect()
        self.spec = self._call("spec", "spec")["spec"]

    def _connect(self):
        # ping_interval=None: no keepalive. Saving a demo sends ~10-30 MB through the tunnel in one message, which can
        # take longer than the default 20 s pong deadline and then closes the connection (seen on the cluster).
        kw = dict(compression=None, max_size=None, open_timeout=15, close_timeout=100)
        try:
            try:
                self.conn = websockets.sync.client.connect(self.uri, ping_interval=None, **kw)
            except TypeError:          # old websockets (< 15): no keepalive at all, nothing to disable
                self.conn = websockets.sync.client.connect(self.uri, **kw)
        except Exception as e:     # noqa: BLE001 -- any failure here means "no server behind the tunnel"
            raise SystemExit(
                f"cannot connect to {self.uri}: {type(e).__name__}: {e}\n"
                "  - is the ssh tunnel still open?   ssh -J mila -L <port>:localhost:<port> <node>\n"
                "  - is the env server running on that node (and finished loading Isaac Sim: '[env_server] ready')?") from e

    def reconnect(self):
        """New connection to the same server: the simulation (and the episode in progress) is untouched."""
        self.close()
        self._connect()

    def _call(self, name, op, on_send=None, **request):
        """`on_send(fraction)`: the message goes in fragments of SEND_CHUNK bytes and `on_send` is told the share handed to the connection after each (the demo upload only)."""
        t0 = time.perf_counter()
        message = _pack({"op": op, **request})
        self.conn.send(message if on_send is None else _fragments(message, on_send))
        response = _unpackb(self.conn.recv())
        self.timings[name].append((time.perf_counter() - t0) * 1000.0)
        if response.get("status") != "ok":
            raise RuntimeError(f"server error in {op}: {response.get('message')}")
        return response

    def check_server(self):
        """The server must run ONE environment, end an episode after HOLD_AFTER_SUCCESS 'inserted' steps in a row and keep the gripper closed."""
        spec, problems = self.spec, []
        hold = 1 if getattr(self, "whiteboard", False) else HOLD_AFTER_SUCCESS      # whiteboard: the episode ends on a clean board, not on a run of 'inserted' steps
        if spec["num_envs"] != 1:
            problems.append(f"it runs {spec['num_envs']} environments: --set num_envs=1")
        if spec["success_hold_steps"] != hold:
            problems.append(f"its success_hold_steps is {spec['success_hold_steps']}, not {hold}" + ("" if hold == 1 else " (as in the scripted demos)") + f": --set success_hold_steps={hold}")
        if spec["robot"].get("gripper_can_open", True):
            problems.append("its gripper can open (the demos keep it closed on the peg): --set gripper_can_open=false")
        if problems:
            raise SystemExit("the env server is not set up for teleoperation:\n  - " + "\n  - ".join(problems)
                             + f"\nRestart it:  bash jobs/env_server.sh --set num_envs=1 --set success_hold_steps={hold} --set gripper_can_open=false")

    @property
    def prompt(self):
        return self.spec["prompt"]

    @staticmethod
    def _row0(x):
        """The row of environment 0: arrays (1, ...) -> (...), dicts element by element."""
        if isinstance(x, np.ndarray) and x.ndim >= 1 and x.shape[0] == 1:
            return x[0]
        if isinstance(x, dict):
            return {k: RemoteEnv._row0(v) for k, v in x.items()}
        return x

    def reset(self, seed):
        """Round 0 of `seed`: the first observation of the episode ({key: array of the one environment})."""
        return {k: np.array(v[0]) for k, v in self._call("reset", "reset", seed=int(seed))["obs"].items()}

    def debug(self, kind, timer=None, on_send=None, **kw):
        result = self._row0(self._call(timer or f"debug:{kind}", "debug", on_send=on_send, kind=kind, **kw)["result"])
        if isinstance(result, dict) and "error" in result and len(result) == 1:
            hint = "  (is the env server an old version? pull and restart it)" if "unknown debug kind" in result["error"] else ""
            raise RuntimeError(result["error"] + hint)
        return result

    def detect_whiteboard(self):
        """True when the server runs the whiteboard task (its robot_info says so; an older server does not: False)."""
        info = self.debug("robot_info")
        self.whiteboard = bool(isinstance(info, dict) and info.get("whiteboard"))
        return self.whiteboard

    def teleop_step(self, delta_pos, target_quat, cmd_gain, max_joint_step, ik_iterations=1, with_eraser=False):
        """One control step in ONE round trip: IK + step + observation + flags (ManagerBackend._teleop_step). Returns
        obs (the observation after the step, {key: array}), action (8,), clipped, the step's flags, and pose = (fingertip position (3,), quaternion (4,)) after the step.
        ik_iterations: damped solves of the IK (1 = FORGE's single one; more = the hand no longer drifts when it turns, see src/envs/backend.py refined_dq)."""
        r = self._call("teleop_step", "debug", kind="teleop_step", delta_pos=np.asarray(delta_pos, dtype=np.float32).reshape(1, 3),
                       target_quat=np.asarray(target_quat, dtype=np.float32).reshape(1, 4), cmd_gain=float(cmd_gain),
                       max_joint_step=float(max_joint_step), ik_iterations=int(ik_iterations), with_pose=True,
                       **({"with_eraser": True} if with_eraser else {}))["result"]
        if isinstance(r, dict) and "error" in r and len(r) == 1:
            raise RuntimeError(r["error"])
        out = {"obs": {k: np.array(v[0]) for k, v in r["obs"].items()}, "action": np.asarray(r["action"])[0],
               "clipped": bool(r["clipped"][0]), "inserted": bool(r["inserted"][0]), "terminated": bool(r["terminated"][0]),
               "truncated": bool(r["truncated"][0])}
        if "fingertip_pos" in r:                      # a server older than the yaw guards does not send it: the client then has neither guard
            out["pose"] = (np.asarray(r["fingertip_pos"][0], dtype=np.float64), np.asarray(r["fingertip_quat"][0], dtype=np.float64))
        if with_eraser:
            out["eraser"] = (np.asarray(r["eraser_pos"][0], dtype=np.float64), float(r["normal_force"][0]), float(r["erased_fraction"][0]))
        return out

    def save_demo(self, out_dir, npz_bytes, seed, info, success, on_send=None):
        """The server writes the .npz (already built, compressed) in out_dir (relative to the project root there). `on_send(fraction)`: see `_call`."""
        return self.debug("save_teleop_demo", timer="save", on_send=on_send, out_dir=str(out_dir), npz=npz_bytes,
                          seed=int(seed), info=info, success=bool(success))

    def measure_rtt(self, n=20):
        """Round trip of a call that does nothing on the server: the network floor of every call."""
        for _ in range(n):
            self.debug("task_geometry", timer="rtt")

    def close(self):
        try:
            self.conn.close()
        except Exception:      # noqa: BLE001 -- already closed
            pass

    def mean_ms(self, name):
        values = self.timings.get(name)
        return statistics.fmean(values) if values else float("nan")

    def p95_ms(self, name):
        values = sorted(self.timings.get(name, ()))
        return values[int(0.95 * (len(values) - 1))] if values else float("nan")


# ---- Inputs -> move -------------------------------------------------------------------------------
@dataclasses.dataclass
class Inputs:
    """What the operator did since the previous step."""
    dx: int = 0              # mouse pixels, summed since the previous step (right +)
    dy: int = 0              # mouse pixels, summed since the previous step (down +)
    up: bool = False         # W
    down: bool = False       # S
    fine: bool = False       # Shift
    fast: bool = False       # Ctrl
    wait: bool = False       # Space: one step without moving
    left: bool = False       # arrow keys: horizontal moves in the directions of the exterior image
    right: bool = False
    forward: bool = False    # Up arrow: away from the camera
    back: bool = False       # Down arrow: towards the camera
    yaw_left: bool = False   # Q: turn the hand counter-clockwise about the vertical (seen from above)
    yaw_right: bool = False  # E: clockwise

    def any(self):
        return bool(self.dx or self.dy or self.up or self.down or self.wait
                    or self.left or self.right or self.forward or self.back
                    or self.yaw_left or self.yaw_right)


def screen_axes(flip_x=False, flip_y=False, rotate_deg=0.0):
    """Unit vectors (x, y of the env frame) of 'mouse right' and 'mouse forward' for the exterior camera.

    forward = the horizontal direction the camera looks along (away from the camera); right = to the right of the
    image (forward x up). The robot base is at the env origin; the camera looks at the table from the +x side.
    """
    f = np.asarray(EXTERIOR_TARGET[:2], dtype=np.float64) - np.asarray(EXTERIOR_EYE[:2], dtype=np.float64)
    forward = f / np.linalg.norm(f)
    right = np.array([forward[1], -forward[0]])
    a = np.deg2rad(rotate_deg)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    right, forward = rot @ right, rot @ forward
    if flip_x:
        right = -right
    if flip_y:
        forward = -forward
    return right, forward


def table_axes(flip_x=False, flip_y=False, rotate_deg=0.0):
    """Unit vectors (x, y of the env frame) of 'mouse right' and 'mouse forward' for a view from straight above, as if the camera looked down along the vertical (its image plane parallel to the table).

    The directions are those of the table: the env x / y axes, which are also the edges of the board. 'Forward' is the exterior camera's horizontal direction of view snapped to the nearest
    of these axes (for the default camera: -x, towards the robot base, so the top of the screen is the far side of the left image), and 'right' is to the right of it seen from above
    (forward x up): +y. They never change during an episode, whatever the hand does, and a stroke along the board's long side is a pure arrow key, with no mixing of the two axes
    that the oblique exterior camera gives.
    """
    f = np.asarray(EXTERIOR_TARGET[:2], dtype=np.float64) - np.asarray(EXTERIOR_EYE[:2], dtype=np.float64)
    forward = np.zeros(2)
    forward[int(np.argmax(np.abs(f)))] = np.sign(f[int(np.argmax(np.abs(f)))])
    right = np.array([forward[1], -forward[0]])
    a = np.deg2rad(rotate_deg)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    right, forward = rot @ right, rot @ forward
    if flip_x:
        right = -right
    if flip_y:
        forward = -forward
    return right, forward


def quat_to_matrix(q):
    """3x3 rotation matrix of a quaternion (w, x, y, z)."""
    w, x, y, z = np.asarray(q, dtype=np.float64) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def quat_mul(a, b):
    """Hamilton product a * b of two quaternions (w, x, y, z): b first, then a, both in the same fixed frame."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw])


def yaw_quat(angle):
    """Rotation of `angle` radians about the vertical (env z), counter-clockwise seen from above, as a quaternion (w, x, y, z)."""
    return np.array([np.cos(angle / 2.0), 0.0, 0.0, np.sin(angle / 2.0)])


def quat_conj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def rotation_since(q0, q):
    """(yaw, tilt) in degrees of the rotation that took the orientation q0 to q, in the fixed frame: yaw = its component about the vertical (swing-twist about z,
    counter-clockwise seen from above), tilt = what is left. The same as scripts/demos/yaw_check.py (this file has to be alone on the PC)."""
    rel = quat_mul(np.asarray(q, dtype=np.float64), quat_conj(np.asarray(q0, dtype=np.float64)))
    rel = rel / np.linalg.norm(rel)
    if rel[0] < 0:
        rel = -rel
    twist = np.array([rel[0], 0.0, 0.0, rel[3]])
    norm = np.linalg.norm(twist)
    if norm < 1e-9:                                      # a half turn about a horizontal axis: all tilt
        return 0.0, 180.0
    twist = twist / norm
    yaw = 2.0 * np.arctan2(twist[3], twist[0])
    swing = quat_mul(rel, quat_conj(twist))
    tilt = 2.0 * np.arctan2(np.linalg.norm(swing[1:]), abs(swing[0]))
    return float(np.rad2deg(yaw)), float(np.rad2deg(tilt))


FORGE_YAW_WRAP = np.deg2rad(235.0)      # FORGE's `wrap_yaw`: an angle above this counts as negative (angle - 2 pi)
SOFT_LIMIT_FRACTION = 0.6               # the step counter turns orange after this share of the episode length (90 of PegInsert's 150: what the fixed default was)
YAW_FAST_SCALE = 2.0                    # Ctrl on the yaw keys (the moves use 2.5): 2 degrees per step at the default rate; at 3 the hand turned only 1.1 degrees per step (yaw_check)
WRIST_WARN_DEG = 45.0                   # the HUD turns red beyond this: the wrist stopped at 53-57 degrees on the Q side (counter-clockwise) in yaw_check on NutThread


def forge_yaw(q):
    """The hand yaw FORGE tests for NutThread (rad): Euler yaw of the fingertip quaternion (w, x, y, z) taken in [0, 2 pi) as torch_utils.get_euler_xyz does, then
    FORGE's wrap_yaw (above 235 degrees: minus 2 pi). Success needs it below `ee_success_yaw` (0): it starts near +105 degrees, so the hand turns clockwise (E) by at least
    that much; and a turn of more than ~230 degrees clockwise brings it back to a positive value (the wrap), so it has to stop before."""
    w, x, y, z = np.asarray(q, dtype=np.float64)
    yaw = float(np.arctan2(2.0 * (w * z + x * y), w * w + x * x - y * y - z * z) % (2.0 * np.pi))
    return yaw - 2.0 * np.pi if yaw > FORGE_YAW_WRAP else yaw


def default_out_dir(task, whiteboard=False):
    """Where the demos of a task go on the cluster: Forge<Task>_Robotiq_teleop (peg_insert -> ForgePegInsert, gear_mesh -> ForgeGearMesh, nut_thread -> ForgeNutThread).
    A server that does not say its task (older than this client) is the PegInsert one. The whiteboard server (its robot_info task is the PegInsert one it is built on)
    goes to demos/isaaclab/Whiteboard_Robotiq_teleop."""
    if whiteboard:
        return "demos/isaaclab/Whiteboard_Robotiq_teleop"
    camel = "".join(part.capitalize() for part in str(task or "peg_insert").split("_"))
    return f"demos/isaaclab/Forge{camel}_Robotiq_teleop"


def wrist_axes(hand_quat, flip_x=False, flip_y=False, rotate_deg=0.0, wrist_rot=WRIST_ROT):
    """Unit vectors (x, y of the env frame) of 'towards the right' and 'towards the top' of the WRIST image.

    The camera is fixed on the hand, whose orientation is held (hand_quat = fingertip quaternion of the server,
    w x y z): image right / up are the camera's x / -y axes in the env frame, projected on the horizontal plane.
    The hand looks down, so the camera is nearly vertical (tilted ~24 deg) and these projections are well defined.
    """
    rot = quat_to_matrix(hand_quat) @ quat_to_matrix(wrist_rot)
    right, up = rot[:2, 0], -rot[:2, 1]
    right, up = right / np.linalg.norm(right), up / np.linalg.norm(up)
    a = np.deg2rad(rotate_deg)
    r2 = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    right, up = r2 @ right, r2 @ up
    return (-right if flip_x else right), (-up if flip_y else up)


def view_axes(args, hand_quat, wrist_rot=WRIST_ROT):
    """Directions of mouse right / mouse up in the env frame, for the chosen view (wrist image, exterior image, or the table seen from above)."""
    if args.view == "exterior":
        return screen_axes(args.flip_x, args.flip_y, args.rotate_deg)
    if args.view == "table":
        return table_axes(args.flip_x, args.flip_y, args.rotate_deg)
    return wrist_axes(hand_quat, args.flip_x, args.flip_y, args.rotate_deg, wrist_rot)


def view_name(view):
    """What the HUD calls a view: 'wrist image', 'exterior image', 'table (top view)'."""
    return "table (top view)" if view == "table" else f"{view} image"


def resolve_step_sizes(args, whiteboard=False):
    """Fill the step sizes the operator did not give: base value x speed (--speed, else WB_SPEED on the whiteboard and 1 elsewhere). A size given by hand is used as it is, whatever the speed.
    Returns the speed used. The yaw rate is not scaled (the wrist follows badly above 1 degree per step, see --yaw-rate-deg)."""
    speed = getattr(args, "speed", None)
    speed = float(speed) if speed is not None else (WB_SPEED if whiteboard else 1.0)
    for name, base in STEP_SIZES.items():
        if getattr(args, name, None) is None:
            setattr(args, name, base * speed)
    return speed


def build_delta(inp, axes, xy_gain_mm, z_rate_mm, max_xy_mm, max_z_mm, key_xy_mm=2.0):
    """The peg translation (m, env frame) of one control step, from the inputs. Capped per step."""
    scale = 0.25 if inp.fine else (2.5 if inp.fast else 1.0)
    right, forward = axes
    # mouse (pygame's y grows downwards) + arrow keys, both in the directions of the exterior image
    xy = xy_gain_mm * scale * (inp.dx * right + (-inp.dy) * forward)
    xy = xy + key_xy_mm * scale * ((int(inp.right) - int(inp.left)) * right + (int(inp.forward) - int(inp.back)) * forward)
    norm = float(np.linalg.norm(xy))
    if norm > max_xy_mm:
        xy = xy * (max_xy_mm / norm)
    z = float(np.clip((int(inp.up) - int(inp.down)) * z_rate_mm * scale, -max_z_mm, max_z_mm))
    return np.array([xy[0], xy[1], z]) * 1e-3


def build_yaw(inp, yaw_rate_deg):
    """The rotation (rad) about the vertical of one control step, from Q (+) / E (-); both down = none. Fine scales it as it scales the moves, Ctrl by YAW_FAST_SCALE."""
    scale = 0.25 if inp.fine else (YAW_FAST_SCALE if inp.fast else 1.0)
    return float(np.deg2rad(yaw_rate_deg * scale * (int(inp.yaw_left) - int(inp.yaw_right))))


# ---- One teleoperated episode ---------------------------------------------------------------------
class Session:
    """State of the current episode. No pygame in here (so it can be tested without a screen)."""

    def __init__(self, env, args):
        self.env, self.args = env, args
        self.seed = None
        self.obs = None
        self.quat0 = None
        self.yaw = 0.0                 # rad turned about the vertical since the start of the episode (Q / E)
        self.prompt = ""
        self.whiteboard = bool(getattr(env, "whiteboard", False))

    def start(self, seed):
        self.seed = seed
        self.obs = self.env.reset(seed)
        pose0 = self.env.debug("fingertip_pose")
        self.quat0 = pose0["quat"]                                  # orientation held for the whole episode
        self.pos = np.asarray(pose0["pos"], dtype=np.float64).reshape(-1)[:3] if "pos" in pose0 else None     # where the fingertip is (m), updated by every step
        self.quat = np.asarray(self.quat0, dtype=np.float64)        # its orientation now
        self.ref_xy = None if self.pos is None else self.pos[:2].copy()    # where the last step asked it to be (horizontally)
        self.ref_z = None if self.pos is None else float(self.pos[2])      # ... and vertically
        self.yaw_limited_steps = 0                                  # steps where the yaw guard held the command back
        if getattr(self, "wrist_rot", None) is None:                # camera of the server's robot (asked once)
            robot = self.env.debug("robot_info")
            rot = robot.get("wrist_rot_ros_in_fingertip") if isinstance(robot, dict) else None
            self.wrist_rot = tuple(rot) if rot else WRIST_ROT
            self.robot_name = robot.get("name", "?") if isinstance(robot, dict) else "?"
        self.yaw = 0.0
        self.axes = view_axes(self.args, self.quat0, self.wrist_rot)   # mouse right / up in the env frame
        self.step_count = 0
        self.success_run = 0
        self.success = False
        self.timed_out = False
        self.over = False
        self.clipped_steps = 0
        self.last_delta = np.zeros(3)
        self.last_clipped = False
        self.recorded = {**RECORDED, **{k: v for k, v in RECORDED_OPTIONAL.items() if k in self.obs}}
        self.frames = {name: [] for name in self.recorded.values()}   # what is saved: the observations ...
        self.actions = []                                           # ... and the actions sent
        self.idle_steps = 0                                         # steps without any move
        self.max_force = 0.0
        self.t_first = None                                         # wall clock of the first / last step
        self.t_last = None
        self.saved = False
        if self.whiteboard:                                         # the eraser's state BEFORE the next action: recorded with it, like the images
            st = self.env.debug("eraser_state")
            self.eraser = (np.asarray(st["pos"], dtype=np.float64).reshape(2), float(st["normal_force"]), float(st["erased_fraction"]))
            self.min_force = float(st["min_force"])
            self.eraser_log = []
            self.contact, self.zoff, self.f_s = False, 0.0, 0.0     # pressure assist: no contact yet / the integrated vertical offset / the smoothed force
            self.finished_by_operator = False

    def assist_dz(self):
        """Whiteboard pressure assist: the vertical move of this step (m). Down by WB_DESCEND_STEP until the eraser presses (force >= min_force) for the first time, then the
        integral pressure loop of the scripted demos (the offset below the fingertip keeps growing until the smoothed force reaches --target-force)."""
        force = self.eraser[1]
        self.contact = self.contact or force >= self.min_force
        if not self.contact:
            descend_mm = getattr(self.args, "descend_mm", None)
            return -(WB_DESCEND_STEP if descend_mm is None else descend_mm * 1e-3)
        self.f_s = WB_FORCE_SMOOTHING * self.f_s + (1.0 - WB_FORCE_SMOOTHING) * force
        self.zoff = float(np.clip(self.zoff - WB_PRESS_GAIN * (self.args.target_force - self.f_s), *WB_ZOFF_RANGE))
        return self.zoff

    def finish(self):
        """Whiteboard: the operator says the board is done (F). Success when enough is erased (--min-erased)."""
        if not self.whiteboard or self.over or not self.actions:
            return False
        self.finished_by_operator = True
        self.over = True
        self.success = self.eraser[2] >= self.args.min_erased
        self.timed_out = not self.success
        return True

    def step(self, delta, dyaw=0.0):
        """One control step: move the held object by `delta` (m, env frame) and turn the hand by `dyaw` (rad, about the vertical)."""
        if self.t_first is None:
            self.t_first = time.perf_counter()
        # the observation the action is computed from (the one on screen), like the scripted demos
        for key, name in self.recorded.items():
            self.frames[name].append(np.asarray(self.obs[key]))
        if self.whiteboard:
            self.eraser_log.append(self.eraser)
            if getattr(self.args, "press_assist", True):            # the operator moves the eraser in x / y, the loop presses (W / S do nothing)
                delta = np.array([delta[0], delta[1], self.assist_dz()], dtype=np.float64)
        if dyaw:
            self.yaw += float(dyaw)
            lead = np.deg2rad(getattr(self.args, "yaw_lead_deg", 0.0))
            if lead > 0 and self.pos is not None:                   # anti-windup: not further ahead of the hand than `lead` (the wrist has a limit)
                turned = np.deg2rad(self.turned_deg())
                limited = float(np.clip(self.yaw, turned - lead, turned + lead))
                self.yaw_limited_steps += int(limited != self.yaw)
                self.yaw = limited
        target_quat = quat_mul(yaw_quat(self.yaw), self.quat0) if self.yaw else self.quat0       # the orientation held, turned by the yaw so far
        sent = np.asarray(delta, dtype=np.float64).copy()
        lead_xy = getattr(self.args, "pos_lead_mm", 0.0) * 1e-3
        if lead_xy > 0 and self.pos is not None and self.yaw != 0.0:    # a turned hand drifts: bring it back to where the last step wanted it (xy only: z is the operator's)
            error = self.ref_xy - self.pos[:2]
            norm = float(np.linalg.norm(error))
            if norm > lead_xy:
                error = error * (lead_xy / norm)
            sent[:2] += error
        lead_z = getattr(self.args, "z_lead_mm", 0.0) * 1e-3
        if lead_z > 0 and self.pos is not None and self.yaw != 0.0:    # the turn also pushes the fingertip down: hold its height, W / S move what is held (their move is in `sent`)
            sent[2] += float(np.clip(self.ref_z - self.pos[2], -lead_z, lead_z))
        if self.pos is not None:
            self.ref_xy = self.pos[:2] + sent[:2]
            self.ref_z = float(self.pos[2] + sent[2])
        r = self.env.teleop_step(sent, target_quat, self.args.cmd_gain, self.args.max_joint_step, getattr(self.args, "ik_iterations", 1),
                                 **({"with_eraser": True} if self.whiteboard else {}))
        if self.whiteboard:
            self.eraser = r["eraser"]
        if r.get("pose") is not None:
            self.pos, self.quat = r["pose"]
        else:
            self.pos = None                                         # an older server: no pose, so neither guard (they would work from a stale one)
        self.t_last = time.perf_counter()
        self.actions.append(np.asarray(r["action"], dtype=np.float32))
        if dyaw and self.args.view == "wrist":                      # the wrist camera turned with the hand: so do the directions of the mouse
            self.axes = view_axes(self.args, target_quat, self.wrist_rot)
        self.idle_steps += int(not (np.any(delta) or dyaw))
        self.max_force = max(self.max_force, float(np.linalg.norm(np.asarray(self.obs["extra/ft_force"], dtype=np.float64))))
        self.last_delta, self.last_clipped = np.asarray(delta, dtype=np.float64), bool(r["clipped"])
        self.clipped_steps += int(self.last_clipped)
        self.step_count += 1
        self.obs = r["obs"]          # the server never auto-resets here: after the last step it is still this episode's real last observation
        if self.whiteboard:                                         # over on a clean board (terminated), at the step limit (truncated) or when the operator says so (F); kept when enough is erased
            if r["terminated"] or r["truncated"] or self.step_count >= self.args.max_steps:
                self.over = True
                self.success = self.eraser[2] >= self.args.min_erased
                self.timed_out = not self.success
            return
        self.success_run = self.success_run + 1 if r["inserted"] else 0
        if r["terminated"] or self.success_run >= HOLD_AFTER_SUCCESS:
            self.success, self.over = True, True
        elif r["truncated"]:
            self.timed_out, self.over = True, True
        if self.step_count >= self.args.max_steps:
            self.over = True

    def turned_deg(self):
        """How far the hand has really turned about the vertical since the start of the episode (degrees, counter-clockwise positive)."""
        return rotation_since(self.quat0, self.quat)[0]

    def forge_yaw_deg(self):
        """The hand yaw FORGE tests for NutThread (degrees, see forge_yaw)."""
        return float(np.rad2deg(forge_yaw(self.quat)))

    def arrays(self):
        out = {name: np.stack(values) for name, values in self.frames.items()}
        out["actions"] = np.stack(self.actions)
        if self.whiteboard:                                         # the eraser's state before each action (not read by the SFT, useful to look at a demo)
            out["eraser_pos"] = np.stack([e[0] for e in self.eraser_log]).astype(np.float32)
            out["normal_force"] = np.array([e[1] for e in self.eraser_log], dtype=np.float32)
            out["erased_fraction"] = np.array([e[2] for e in self.eraser_log], dtype=np.float32)
        return out

    def info(self):
        """One line of index.jsonl (plain python types: it is sent to the server and written as JSON)."""
        final = np.asarray(self.obs["extra/peg_socket_offset"], dtype=np.float64) * 1000.0
        wb = {"erased_fraction": round(float(self.eraser[2]), 4), "press_assist": bool(getattr(self.args, "press_assist", True)),
              "finished_by_operator": bool(self.finished_by_operator), "task": "whiteboard_wipe"} if self.whiteboard else {}
        return {**wb, "seed": int(self.seed), "success": bool(self.success), "teleop": True, "steps": len(self.actions),
                "idle_steps": int(self.idle_steps), "clipped_steps": int(self.clipped_steps),
                "wall_seconds": round(float(self.t_last - self.t_first), 1) if self.t_first else 0.0,
                "final_offset_mm": [round(float(v), 2) for v in final], "max_force_N": round(self.max_force, 2),
                "yaw_deg": round(float(np.rad2deg(self.yaw)), 1),
                "turned_deg": round(self.turned_deg(), 1), "forge_yaw_deg": round(self.forge_yaw_deg(), 1), "yaw_limited_steps": int(self.yaw_limited_steps)}

    def save(self, on_progress=None):
        """Send the finished episode to the server, which writes it on the cluster. True when it worked.
        `on_progress(fraction, detail)`, if given, is told how it goes (the loading bar of the window): fraction None = no percentage yet (compressing), 0 to 1 = the share of the
        message sent, and a few words. It is called from the thread that runs this method."""
        if self.saved or not self.success or not self.args.out_dir:
            return False
        tell = on_progress or (lambda fraction, detail: None)
        # the .npz is built here (losslessly compressed: 3-5x smaller to send) and written as is by the server
        t0 = time.perf_counter()
        tell(None, "compressing the demo ...")
        buf = io.BytesIO()
        np.savez_compressed(buf, **self.arrays(), prompt=np.array(self.prompt), seed=np.array(self.seed))
        data = buf.getvalue()
        print(f"sending the demo ({len(self.actions)} steps, {len(data) / 1e6:.1f} MB) to the cluster ...", flush=True)
        megabytes = len(data) / 1e6

        def sending(fraction):
            tell(fraction, f"{fraction * megabytes:.1f} / {megabytes:.1f} MB sent" if fraction < 1.0 else "sent: the cluster is writing the file ...")
        r = None
        for attempt in (1, 2):
            try:
                tell(0.0, f"0.0 / {megabytes:.1f} MB sent")
                r = self.env.save_demo(self.args.out_dir, data, self.seed, self.info(), True, **({"on_send": sending} if on_progress else {}))
                break
            except websockets.exceptions.ConnectionClosed as e:     # lost the tunnel / server: reconnect, once
                print(f"   connection lost ({type(e).__name__}), reconnecting ...", flush=True)
                tell(None, "connection lost, reconnecting ...")
                try:
                    self.env.reconnect()
                except Exception as e2:     # noqa: BLE001
                    print(f"   cannot reconnect: {e2}")
                    break
            except Exception as e:     # noqa: BLE001 -- refused by the server (bad out_dir, ...), nothing to retry
                print(f"!! NOT saved: {e}")
                break
        if r is None:
            # never lose a demo: keep a copy next to the client (copy it to the cluster by hand, e.g. with scp)
            backup = Path(f"teleop_unsaved_seed{self.seed}_{time.strftime('%H%M%S')}.npz")
            backup.write_bytes(data)
            print(f"!! NOT saved on the cluster -- a copy is in {backup.resolve()} ; Enter tries again")
            return False
        print(f"   ({time.perf_counter() - t0:.1f} s)")
        self.saved = True
        print(f"saved {r['file']}  ({len(self.actions)} steps)  ->  {r['path']}   [{r['count']} demos in the folder]")
        return True

    def offset_mm(self):
        return np.asarray(self.obs["extra/peg_socket_offset"], dtype=np.float64) * 1000.0

    def force_n(self):
        return float(np.linalg.norm(np.asarray(self.obs["extra/ft_force"], dtype=np.float64)))


# ---- Display --------------------------------------------------------------------------------------
BACKGROUND = (18, 18, 22)
TEXT = (230, 230, 230)
DIM = (140, 140, 150)
GOOD = (90, 200, 120)
WARN = (240, 190, 70)
BAD = (235, 90, 90)


def to_surface(pygame, image, scale):
    """HxWx3 uint8 array -> pygame surface, enlarged by an integer factor (nearest neighbour)."""
    array = np.ascontiguousarray(np.asarray(image, dtype=np.uint8).swapaxes(0, 1))   # pygame wants (W, H, 3)
    surface = pygame.surfarray.make_surface(array)
    return pygame.transform.scale(surface, (array.shape[0] * scale, array.shape[1] * scale))


def draw_text(screen, font, x, y, text, colour=TEXT):
    screen.blit(font.render(text, True, colour), (x, y))
    return y + font.get_linesize()


# ---- Loading bar: shown while a seed is (re)loaded and while the demo is saved (the loop is busy: it runs in a thread, the window keeps drawing) ----
def load_fraction(elapsed, expected):
    """Estimated progress of a wait of unknown progress: elapsed / expected seconds, never 100 % (the work is not done yet) so it waits at 99 % if it takes longer."""
    return 0.0 if expected <= 0 else min(elapsed / expected, 1.0) * 0.99


class LoadingState:
    """What the thread that works tells the window: fraction (None = no percentage, a moving block is drawn) and a few words."""

    def __init__(self, detail=""):
        self.fraction, self.detail = None, detail

    def update(self, fraction, detail=""):
        self.fraction, self.detail = fraction, detail


def draw_loading_bar(pygame, screen, backdrop, font, big_font, title, fraction, detail, note=""):
    """The last frame of the window, dimmed, with a bar and its percentage in the middle (fraction None: no percentage, a block going back and forth)."""
    screen.blit(backdrop, (0, 0))
    shade = pygame.Surface(screen.get_size(), pygame.SRCALPHA)
    shade.fill((10, 10, 14, 190))
    screen.blit(shade, (0, 0))
    width, height = screen.get_size()
    bar_w, bar_h = min(700, int(0.6 * width)), 30
    left, top = (width - bar_w) // 2, height // 2 - bar_h // 2
    for text, font_, colour, y in ((title, big_font, TEXT, top - 62), (detail, font, DIM, top + bar_h + 14), (note, font, DIM, top + bar_h + 14 + font.get_linesize())):
        if text:
            rendered = font_.render(text, True, colour)
            screen.blit(rendered, ((width - rendered.get_width()) // 2, y))
    pygame.draw.rect(screen, BACKGROUND, (left, top, bar_w, bar_h))
    if fraction is None:                                      # no percentage: a block going back and forth
        block = bar_w // 5
        phase = (time.perf_counter() % 1.6) / 0.8
        pygame.draw.rect(screen, GOOD, (left + int((phase if phase <= 1.0 else 2.0 - phase) * (bar_w - block)), top, block, bar_h))
        label = "..."
    else:
        pygame.draw.rect(screen, GOOD, (left, top, int(bar_w * max(0.0, min(1.0, fraction))), bar_h))
        label = f"{int(100 * max(0.0, min(1.0, fraction)))} %"
    pygame.draw.rect(screen, DIM, (left, top, bar_w, bar_h), 2)
    rendered = font.render(label, True, TEXT)
    screen.blit(rendered, (left + (bar_w - rendered.get_width()) // 2, top + (bar_h - rendered.get_height()) // 2))
    pygame.display.flip()


def run_with_loading_bar(pygame, screen, font, big_font, work, title, state, expected_s=None, note=""):
    """Run `work()` in a thread and, meanwhile, draw the loading bar in this one (pygame must be used from here only). The result of `work` is returned, and an exception of
    `work` is raised here. The bar shows `state.fraction`, or, with `expected_s`, the estimate `load_fraction(elapsed, expected_s)`. Key presses are not read here: they wait in
    pygame's queue and are handled afterwards, as they were when the window was simply frozen."""
    outcome = {}

    def target():
        try:
            outcome["value"] = work()
        except BaseException as error:      # noqa: BLE001 -- handed to the main thread
            outcome["error"] = error

    worker = threading.Thread(target=target, daemon=True)
    backdrop = screen.copy()
    t0 = time.perf_counter()
    worker.start()
    while worker.is_alive():
        pygame.event.pump()
        fraction = state.fraction if expected_s is None else load_fraction(time.perf_counter() - t0, expected_s)
        draw_loading_bar(pygame, screen, backdrop, font, big_font, title, fraction, state.detail, note)
        worker.join(1.0 / 30)
    if "error" in outcome:
        raise outcome["error"]
    return outcome.get("value")


# ---- Taxel panel: the one of the demo / replay videos (src/eval/video_panels.py), redrawn here with pygame ----
# Same layout, same colours, same readings. This file imports nothing from the repo on purpose, hence the copy.
# The panel is 2:1 (448 x 224 px in the videos); every length is multiplied by height / 224 so that it can be enlarged.
TACTILE_CONTACT_N = 0.05      # a zone above this force counts as "in contact"
_CMAP_KEYS = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
_CMAP_COLORS = np.array([(18, 18, 40), (40, 80, 220), (40, 200, 120), (240, 220, 50), (230, 40, 30)], dtype=np.float64)
_FONT_CACHE = {}


def colormap(x):
    """x in [0, 1] (any shape) -> uint8 colours (..., 3): dark blue (no contact) .. green .. yellow .. red."""
    x = np.clip(np.asarray(x, dtype=np.float64), 0.0, 1.0)
    return np.stack([np.interp(x, _CMAP_KEYS, _CMAP_COLORS[:, c]) for c in range(3)], axis=-1).astype(np.uint8)


def sized_font(pygame, size):
    size = int(max(8, size))
    if size not in _FONT_CACHE:
        _FONT_CACHE[size] = pygame.font.SysFont("consolas,dejavusansmono,couriernew", size)
    return _FONT_CACHE[size]


def tactile_from_obs(obs):
    """The (2, rows, cols) taxel array of an observation, or None (robot without taxels / unexpected shape)."""
    t = obs.get("extra/tactile")
    if t is None:
        return None
    t = np.asarray(t, dtype=np.float64)
    return t if t.ndim == 3 and t.shape[0] == 2 else None


def tactile_panel_surface(pygame, tactile, width, height, vmax, hand_force=None, gripper_effort=None):
    """pygame surface (width x height) of the taxel panel. `tactile` None -> the placeholder of the videos."""
    k = height / 224.0
    img = np.full((height, width, 3), 12, dtype=np.uint8)
    if tactile is None:
        surface = pygame.surfarray.make_surface(np.ascontiguousarray(img.swapaxes(0, 1)))
        label = sized_font(pygame, round(13 * k)).render("no tactile data (robot without taxels)", True, (130, 130, 130))
        surface.blit(label, ((width - label.get_width()) // 2, (height - label.get_height()) // 2))
        return surface
    t = np.asarray(tactile, dtype=np.float64)
    n_rows, n_cols = t.shape[1], t.shape[2]
    cell = max(8, (height - round(70 * k)) // n_rows)               # 22 px for a 224 px panel
    gw, gh = n_cols * cell, n_rows * cell
    gap, x_first, top = round(18 * k), round(14 * k), round(40 * k)
    x_grid = [x_first, x_first + gw + gap]
    for side in (0, 1):
        colours = colormap(t[side] / max(vmax, 1e-9))               # (rows, cols, 3)
        for r in range(n_rows):
            y1 = top + gh - r * cell                                # row 0 (fingertip) at the bottom
            for c in range(n_cols):
                img[y1 - cell:y1, x_grid[side] + c * cell:x_grid[side] + (c + 1) * cell] = colours[r, c]
        img[top - 1, x_grid[side]:x_grid[side] + gw] = img[top + gh, x_grid[side]:x_grid[side] + gw] = 70   # frame
    bar_x, bar_w = x_grid[1] + gw + round(10 * k), max(8, round(12 * k))     # colour bar, as tall as the grids
    img[top:top + gh, bar_x:bar_x + bar_w] = colormap(np.linspace(1.0, 0.0, gh))[:, None, :]            # vmax at the top
    img[top - 1, bar_x:bar_x + bar_w] = img[top + gh, bar_x:bar_x + bar_w] = 70
    surface = pygame.surfarray.make_surface(np.ascontiguousarray(img.swapaxes(0, 1)))

    big, small = sized_font(pygame, round(15 * k)), sized_font(pygame, round(13 * k))
    for side, name in enumerate(("LEFT", "RIGHT")):
        label = big.render(name, True, (255, 255, 255))
        surface.blit(label, (x_grid[side] + (gw - label.get_width()) // 2, round(14 * k)))
    in_contact = [int((t[i] > TACTILE_CONTACT_N).sum()) for i in (0, 1)]
    if all(in_contact):
        state, colour = "BOTH FINGERS", (120, 230, 140)
    elif any(in_contact):
        state, colour = "ONE FINGER ONLY", (255, 190, 90)
    else:
        state, colour = "NO CONTACT", (150, 150, 150)
    lines = [(state, colour),
             (f"zones max  L {t[0].max():4.1f}  R {t[1].max():4.1f} N", (230, 230, 230)),
             (f"zones sum  L {t[0].sum():4.1f}  R {t[1].sum():4.1f} N", (230, 230, 230)),
             (f"in contact L {in_contact[0]}/{n_rows * n_cols}  R {in_contact[1]}/{n_rows * n_cols}", (230, 230, 230))]
    if hand_force is not None:
        lines.append((f"hand force  {hand_force:5.2f} N", (230, 230, 230)))
    if gripper_effort is not None:
        lines.append((f"gripper effort  {gripper_effort:5.1f} Nm", (230, 230, 230)))
    blue = (130, 150, 255)
    x_lab = bar_x + bar_w + round(4 * k)
    surface.blit(small.render("N", True, blue), (bar_x - 2, top - round(20 * k)))
    tick_w = 0
    for frac in (0.0, 0.5, 1.0):                                    # ticks: 0, vmax / 2, vmax (colours saturate above vmax)
        y = top + round(gh * (1.0 - frac))
        pygame.draw.line(surface, blue, (bar_x + bar_w, y), (bar_x + bar_w + round(3 * k), y))
        tick = small.render(f"{vmax * frac:g}", True, blue)
        tick_w = max(tick_w, tick.get_width())
        surface.blit(tick, (x_lab, y - tick.get_height() // 2))
    x_text = x_lab + tick_w + round(26 * k)
    avail = width - x_text - 4
    size = round(13 * k)                                            # shrink the readings if they would leave the panel
    while size > 8 and max(sized_font(pygame, size).size(text)[0] for text, _ in lines) > avail:
        size -= 1
    font, step = sized_font(pygame, size), round(22 * k)
    for i, (text, col) in enumerate(lines):
        surface.blit(font.render(text, True, col), (x_text, round(44 * k) + i * step))
    return surface


def main():
    p = argparse.ArgumentParser(description="Teleop client, step 3: drive the arm with the mouse and the keyboard, "
                                            "record demos on the cluster.")
    p.add_argument("--host", default="localhost", help="Local end of the ssh tunnel.")
    p.add_argument("--port", type=int, default=8102, help="Local port of the tunnel (server_port of the YAML, 8102 by default).")
    p.add_argument("--seed", type=int, default=100,
                   help="Reset seed of the first episode; the next episode (R, or after a save) uses seed + 1, ... (B goes back to seed - 1). "
                        "Use another value for each session: the same seed gives the same start state.")
    p.add_argument("--out-dir", default=None,
                   help="Folder ON THE CLUSTER where the server writes the demos, relative to the project root there "
                        "(the folder that holds src/; `demos` is the link to scratch). Must stay inside the project. '' = record nothing. "
                        "Default: demos/isaaclab/Forge<Task>_Robotiq_teleop, <Task> being the server's task (ForgePegInsert, ForgeGearMesh, ForgeNutThread).")
    p.add_argument("--soft-limit-steps", type=int, default=0,
                   help="The step counter turns orange beyond this many steps (shorter demos are closer to the scripted ones). Display only. "
                        "0 = SOFT_LIMIT_FRACTION (60 %%) of the episode length: 90 of 150 for PegInsert, 180 of 300 for GearMesh, 270 of 450 for NutThread.")
    p.add_argument("--scale", type=int, default=3, help="Camera enlargement factor (224 px x scale).")
    p.add_argument("--no-tactile", action="store_true", help="No taxel panel (the window is then 2 cameras wide, as before).")
    p.add_argument("--tactile-width", type=int, default=448,
                   help="Width (px) of the taxel panel, drawn to the right of the cameras; its height is half. 448 = the "
                        "size of the panel in the videos. The window is 2 * 224 * scale + this wide: with --scale 3 that "
                        "is 1792 px; use --scale 2 on a smaller screen.")
    p.add_argument("--tactile-vmax", type=float, default=5.0,
                   help="Force (N) at the top of the colour scale (tactile_vmax of the YAML, so that this panel and the "
                        "videos compare). Display only.")
    p.add_argument("--min-erased", type=float, default=0.95, help="Whiteboard: a demo is kept when this share of the writing is erased at its end (F, a clean board or the step limit).")
    p.add_argument("--target-force", type=float, default=5.0, help="Whiteboard: N, what the pressure assist aims at (the scripted demos use 5).")
    p.add_argument("--no-press-assist", dest="press_assist", action="store_false", help="Whiteboard: no automatic pressure; W / S press by hand (the demos then differ from the scripted ones).")
    p.add_argument("--max-steps", type=int, default=0, help="Episode length (0 = max_steps_per_episode of the server, 150 in the YAML).")
    p.add_argument("--max-seconds", type=float, default=0.0,
                   help="Quit by itself after this time and print the latency summary (0 = no limit).")
    p.add_argument("--continuous", action="store_true",
                   help="Start in AUTO mode: step the simulation at every loop (--hz), also without input, like a "
                        "real-time teleop. Default: step only when you give an input (slow motion). "
                        "The C key switches between the two modes during the session.")
    p.add_argument("--hz", type=float, default=15.0, help="Loop rate of --continuous (the server may be slower).")
    p.add_argument("--hold", action="store_true",
                   help="Do not move the arm (step 1 behaviour): continuous zero moves, to measure the latency.")
    # size of the moves
    p.add_argument("--speed", type=float, default=None,
                   help=f"Multiplies the step sizes you do not give yourself (--xy-gain-mm, --key-xy-mm, --max-xy-mm, --z-rate-mm, --max-z-mm, --max-joint-step, --descend-mm; not the yaw). "
                        f"Default: {WB_SPEED:g} on the whiteboard, 1 on the other tasks. A size given by hand is used as it is.")
    p.add_argument("--descend-mm", type=float, default=None, help="Whiteboard: move (mm) down per step while the eraser goes to the board, before the first contact (4 x --speed).")
    p.add_argument("--xy-gain-mm", type=float, default=None, help="Peg move (mm) per mouse pixel, in the horizontal plane (0.1 x --speed).")
    p.add_argument("--z-rate-mm", type=float, default=None, help="Peg move (mm) per step while W / S is down (4 x --speed).")
    p.add_argument("--yaw-rate-deg", type=float, default=1.0,
                   help="Rotation of the hand about the vertical (degrees) per step while Q / E is down (Shift x0.25, Ctrl x2). NutThread needs it; 0 disables the keys. "
                        "At 3 degrees the wrist turned only 1.1 degrees per step and the hand drifted 18 mm (scripts/demos/yaw_check.py); at 1 it follows with a lag of ~2 degrees.")
    p.add_argument("--yaw-lead-deg", type=float, default=3.0,
                   help="The commanded yaw never leads the yaw the hand reached by more than this (degrees): the wrist stops at ~53 degrees on the Q side and the command wound up "
                        "to the end of the key press. 0 = off.")
    p.add_argument("--pos-lead-mm", type=float, default=3.0,
                   help="Once the hand is turned, its horizontal position is held: the error left by the last step (hand drift) is corrected, up to this many mm per step "
                        "(on top of your own move). 0 = off, as before (the hand drifted 25-35 mm over 180 degrees). Needs a server that sends the fingertip pose.")
    p.add_argument("--z-lead-mm", type=float, default=3.0,
                   help="Once the hand is turned, its height is held too: the error left by the last step is corrected, up to this many mm per step (W / S still move it). 0 = off. "
                        "Without it the IK pushed the fingertip down by 0.1 mm per degree turned (measured in the air: 0.004 mm per degree with it, 0.100 without).")
    p.add_argument("--ik-iterations", type=int, default=1,
                   help="Damped solves of the IK per step (1 = FORGE's single one). A turn of the hand with one solve pushes the fingertip down by 0.2-0.3 mm per step (seen on NutThread: the "
                        "nut went down while turning with no W / S pressed); 3 solves cut it to 0.042 mm per degree and no further: --z-lead-mm is the fix, this option stays at 1.")
    p.add_argument("--key-xy-mm", type=float, default=None,
                   help="Peg move (mm) per step while an arrow key is down (2 x --speed; Shift x0.25, Ctrl x2.5).")
    p.add_argument("--max-xy-mm", type=float, default=None, help="Largest horizontal move per step (mm) (10 x --speed).")
    p.add_argument("--max-z-mm", type=float, default=None, help="Largest vertical move per step (mm) (15 x --speed).")
    p.add_argument("--cmd-gain", type=float, default=1.0,
                   help="Multiplies every joint-target change (as --cmd-gain of collect_waypoint_demos.py).")
    p.add_argument("--max-joint-step", type=float, default=None, help="Safety: largest joint-target change (rad) (0.05 x --speed). A move that needs more is scaled down as a whole.")
    # mouse and arrow directions
    p.add_argument("--view", choices=("wrist", "exterior", "table"), default="wrist",
                   help="What the mouse and the arrows refer to: the wrist camera (middle image, default; its directions turn with the hand), the exterior camera (left image; fixed, "
                        "but oblique to the table) or the table seen from straight above (as if the camera looked down along the vertical: the directions are the table's own axes, "
                        "fixed; 'up' is the way the exterior camera looks). W / S and Q / E do not depend on it. Recommended for the whiteboard: table.")
    p.add_argument("--flip-x", action="store_true", help="Mouse right moves the peg to the left of the image.")
    p.add_argument("--flip-y", action="store_true", help="Mouse forward moves the peg towards the camera.")
    p.add_argument("--rotate-deg", type=float, default=0.0, help="Rotate the mouse directions in the table plane.")
    args = p.parse_args()
    args.soft_limit_steps_given = bool(args.soft_limit_steps)

    import pygame
    pygame.init()
    # keys whose short taps (between two slow steps) must not be missed: remembered until the next step
    LATCHED_KEYS = (pygame.K_w, pygame.K_s, pygame.K_q, pygame.K_e, pygame.K_SPACE, pygame.K_LEFT, pygame.K_RIGHT, pygame.K_UP, pygame.K_DOWN)
    size = 224 * args.scale
    hud_height = 308
    panel_w = 0 if args.no_tactile else max(224, args.tactile_width)      # taxel panel column, right of the cameras
    panel_h = panel_w // 2
    screen = pygame.display.set_mode((max(2 * size + panel_w, 1000), size + hud_height))
    pygame.display.set_caption("FORGE teleop client (step 3)")
    font = pygame.font.SysFont("consolas,dejavusansmono,couriernew", 18)
    big_font = pygame.font.SysFont("consolas,dejavusansmono,couriernew", 28, bold=True)
    clock = pygame.time.Clock()

    env = RemoteEnv(args.host, args.port)
    wb = env.detect_whiteboard()
    env.check_server()
    speed = resolve_step_sizes(args, whiteboard=wb)
    task_name = "whiteboard_wipe" if wb else env.spec["robot"].get("task")
    if args.out_dir is None:
        args.out_dir = default_out_dir(task_name, whiteboard=wb)
    pygame.display.set_caption(f"FORGE {task_name or 'PegInsert'} -- teleop client (step 3)")
    prompt = env.prompt
    args.max_steps = args.max_steps or int(env.spec["max_steps"])
    args.soft_limit_steps = args.soft_limit_steps or int(round(SOFT_LIMIT_FRACTION * args.max_steps))
    soft_fraction = SOFT_LIMIT_FRACTION
    if wb and not args.soft_limit_steps_given:
        soft_fraction = WB_SOFT_LIMIT_FRACTION
        args.soft_limit_steps = int(round(WB_SOFT_LIMIT_FRACTION * args.max_steps))
    geom = {} if wb else env.debug("task_geometry")
    print(f"connected to {env.uri}   task: {task_name or '(not told by the server: PegInsert assumed)'}   prompt: {prompt!r}")
    print(f"step sizes (speed x{speed:g}): mouse {args.xy_gain_mm:g} mm/px, arrows {args.key_xy_mm:g} mm/step, at most {args.max_xy_mm:g} mm in xy, W / S {args.z_rate_mm:g} mm/step (at most {args.max_z_mm:g}), "
          f"descent {args.descend_mm:g} mm/step, joint targets at most {args.max_joint_step:g} rad/step, yaw {args.yaw_rate_deg:g} deg/step")
    if wb:
        print(f"whiteboard: move the eraser over the writing with the mouse / arrows; the pressure is automatic ({args.target_force:g} N, W / S do nothing"
              f"{'' if args.press_assist else ' -- OFF: press with W / S'}); the eraser goes down by itself on the first steps (press C for AUTO steps). "
              f"F = finish (kept when >= {args.min_erased:.0%} erased), Enter saves.")
    else:
        print(f"hole depth {geom['hole_depth'] * 1000:.0f} mm   success: xy < {geom['success_xy'] * 1000:.1f} mm, "
              f"z < {geom['success_z'] * 1000:.1f} mm" + (f", and the hand's FORGE yaw below {np.rad2deg(geom['success_yaw']):.0f} deg (it starts near 105: turn it clockwise, E)"
                                                           if geom.get("success_yaw") is not None else ""))
    env.measure_rtt()
    print(f"network round trip (empty call): {env.mean_ms('rtt'):.1f} ms")

    session = Session(env, args)
    session.prompt = prompt
    t_load = time.perf_counter()
    session.start(args.seed)
    load_times = collections.deque([time.perf_counter() - t_load], maxlen=5)     # seconds a seed took to load: the estimate of the loading bar
    print(f"recording: demos are written on the cluster in <project>/{args.out_dir}" if args.out_dir
          else "recording OFF (--out-dir '')")
    saved_count = 0                                  # demos saved by this run

    def describe_axes():
        right, up = session.axes
        return (f"{view_name(args.view)}: right -> env (x, y) = ({right[0]:+.2f}, {right[1]:+.2f})   "
                f"up -> ({up[0]:+.2f}, {up[1]:+.2f})")
    print(describe_axes())
    print(f"observation keys: {sorted(session.obs.keys())}")
    print("episode", session.seed, "started.  Tab = capture the mouse, M = steer with the mouse (locked until then, M again locks it), R = next seed, B = previous seed, Z = same seed, Esc = quit.")
    print(f"long-demo warning: after {args.soft_limit_steps} of the {args.max_steps} steps ({soft_fraction:.0%} of the episode unless --soft-limit-steps is given)")

    grabbed = False
    mouse_on = False                          # M toggles: the mouse is LOCKED at start-up (its movements are dropped, only the keys move the peg)
    auto = bool(args.continuous)              # C toggles: True = the simulation steps at every loop, also without input
    acc = np.zeros(2, dtype=np.int64)         # mouse motion since the previous step
    latched = set()                           # W / S / Space pressed since the previous step (short taps)
    shown = Inputs()                          # last inputs, for the HUD
    t_start = time.perf_counter()
    last_print = t_start
    last_logged = None
    panel_obs, panel_surface = None, None     # the taxel panel is redrawn only when the observation changes
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key in (pygame.K_r, pygame.K_b, pygame.K_z, pygame.K_RETURN, pygame.K_KP_ENTER):
                    if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                        if not session.success:
                            continue                                  # nothing to save yet
                        if not session.saved:
                            saving = LoadingState("compressing the demo ...")
                            if not run_with_loading_bar(pygame, screen, font, big_font, lambda: session.save(on_progress=saving.update),
                                                        f"Saving the demo of seed {session.seed} ...", saving):
                                continue                                  # the error is printed, Enter tries again
                        saved_count += int(session.saved)
                        new_seed = session.seed + 1
                    else:
                        if event.key == pygame.K_b and session.seed <= 0:
                            print("seed 0 is the first: there is no previous seed")
                            continue
                        if session.success and not session.saved:
                            print(f"episode {session.seed}: successful but NOT saved (Enter saves it) -- discarded")
                        new_seed = session.seed if event.key == pygame.K_z else session.seed - 1 if event.key == pygame.K_b else session.seed + 1
                    t_load = time.perf_counter()
                    run_with_loading_bar(pygame, screen, font, big_font, lambda: session.start(new_seed),
                                         f"Loading seed {new_seed}" + (" again" if event.key == pygame.K_z else " (previous)" if event.key == pygame.K_b else "") + " ...", LoadingState(),
                                         expected_s=statistics.fmean(load_times),
                                         note="estimated from the previous loads (the server does not report the progress of a reset)")
                    load_times.append(time.perf_counter() - t_load)
                    auto = bool(args.continuous)
                    acc[:] = 0
                    latched.clear()
                    print("episode", session.seed, "started" + (" again (same start state)" if event.key == pygame.K_z else " (previous seed)" if event.key == pygame.K_b else "")
                          + ".   " + describe_axes())
                elif event.key == pygame.K_TAB:
                    grabbed = not grabbed
                    pygame.event.set_grab(grabbed)
                    pygame.mouse.set_visible(not grabbed)
                    pygame.mouse.get_rel()                   # forget the jump caused by the capture
                    acc[:] = 0
                elif event.key == pygame.K_m:
                    mouse_on = not mouse_on
                    pygame.mouse.get_rel()                   # forget the movement made while it was locked (no jump)
                    acc[:] = 0
                    print(f"step {session.step_count}: mouse control {'ON (M locks it again)' if mouse_on else 'LOCKED (M unlocks it)'}")
                elif event.key == pygame.K_f and session.whiteboard:
                    if session.finish():
                        print(f"episode {session.seed}: finished by the operator after {session.step_count} steps, {session.eraser[2]:.1%} erased -- "
                              + ("SUCCESS" if session.success else f"not kept (below {args.min_erased:.0%})"))
                elif event.key == pygame.K_c:
                    auto = not auto
                    print(f"step {session.step_count}: {'AUTO mode (steps counted continuously)' if auto else 'slow motion (steps only on input)'}")
                elif event.key in LATCHED_KEYS:
                    latched.add(event.key)
        keys = pygame.key.get_pressed()
        dx, dy = pygame.mouse.get_rel()
        if grabbed:
            if mouse_on:
                acc += (dx, dy)
            else:
                acc[:] = 0                                   # mouse locked: its movements are read and dropped
        else:
            acc[:] = 0
            latched.clear()

        inp = Inputs(dx=int(acc[0]), dy=int(acc[1]),
                     up=bool(keys[pygame.K_w] or pygame.K_w in latched),
                     down=bool(keys[pygame.K_s] or pygame.K_s in latched),
                     fine=bool(keys[pygame.K_LSHIFT] or keys[pygame.K_RSHIFT]),
                     fast=bool(keys[pygame.K_LCTRL] or keys[pygame.K_RCTRL]),
                     wait=pygame.K_SPACE in latched,
                     left=bool(keys[pygame.K_LEFT] or pygame.K_LEFT in latched),
                     right=bool(keys[pygame.K_RIGHT] or pygame.K_RIGHT in latched),
                     forward=bool(keys[pygame.K_UP] or pygame.K_UP in latched),
                     back=bool(keys[pygame.K_DOWN] or pygame.K_DOWN in latched),
                     yaw_left=bool(args.yaw_rate_deg and (keys[pygame.K_q] or pygame.K_q in latched)),
                     yaw_right=bool(args.yaw_rate_deg and (keys[pygame.K_e] or pygame.K_e in latched)))
        stepping = False
        if not session.over:
            if args.hold or auto:
                stepping = grabbed or args.hold
            else:
                stepping = grabbed and inp.any()
        if stepping:
            if args.hold:
                inp = Inputs()
            delta = build_delta(inp, session.axes, args.xy_gain_mm, args.z_rate_mm, args.max_xy_mm, args.max_z_mm,
                                args.key_xy_mm)
            session.step(delta, build_yaw(inp, args.yaw_rate_deg))
            shown = inp
            acc[:] = 0
            latched.clear()
            if session.success:
                print(f"episode {session.seed}: SUCCESS after {session.step_count} steps" + (f", {session.eraser[2]:.1%} erased" if session.whiteboard else ""))
            elif session.timed_out:
                print(f"episode {session.seed}: over after {session.step_count} steps (no success)")

        # -- draw --
        screen.fill(BACKGROUND)
        screen.blit(to_surface(pygame, session.obs["observation/exterior_image_1_left"], args.scale), (0, 0))
        screen.blit(to_surface(pygame, session.obs["observation/wrist_image_left"], args.scale), (size, 0))
        if panel_w:
            if panel_obs is not session.obs:
                effort = session.obs.get("extra/gripper_effort")
                panel_surface = tactile_panel_surface(
                    pygame, tactile_from_obs(session.obs), panel_w, panel_h, args.tactile_vmax,
                    hand_force=session.force_n(),
                    gripper_effort=None if effort is None else float(np.asarray(effort, dtype=np.float64).reshape(-1)[0]))
                panel_obs = session.obs
            screen.blit(panel_surface, (2 * size, 0))
        if session.whiteboard:
            pos, f_n, frac = session.eraser
            hud = ((f"erased {100 * frac:5.1f} %", GOOD if frac >= args.min_erased else TEXT),
                   (f"press {f_n:4.1f} N", GOOD if f_n >= session.min_force else (WARN if session.contact else DIM)),
                   (f"x {pos[0] * 1000:+6.0f}  y {pos[1] * 1000:+6.0f} mm", DIM))
        else:
            offset_mm = session.offset_mm()
            xy = float(np.hypot(offset_mm[0], offset_mm[1]))
            xy_colour = GOOD if xy < geom["success_xy"] * 1000 else TEXT
            hud = ((f"xy {xy:6.2f} mm", xy_colour), (f"z {offset_mm[2]:5.1f} mm", TEXT), (f"x {offset_mm[0]:+6.2f}  y {offset_mm[1]:+6.2f}", DIM))
        y = size + 6
        x = 10
        for text, colour in hud:
            rendered = big_font.render(text, True, colour)
            screen.blit(rendered, (x, y))
            x += rendered.get_width() + 30
        y += 42
        if session.success and session.saved:
            status, status_colour = "SAVED", GOOD
        elif session.success:
            status, status_colour = ("SUCCESS -- Enter = SAVE + next, Z = redo, R = skip, B = back" if args.out_dir
                                     else "SUCCESS (recording off) -- R = next seed"), GOOD
        elif session.over:
            status, status_colour = "episode over -- Z = same seed, R = next, B = previous", WARN
        elif not grabbed and not args.hold:
            status, status_colour = "mouse FREE -- press Tab to take control", WARN
        elif not mouse_on and not auto and not args.hold:
            status, status_colour = "mouse LOCKED, keys only -- M = steer with the mouse", TEXT
        else:
            status, status_colour = ("AUTO: steps counted continuously (C = stop)" if auto or args.hold else "your move (C = auto steps)"), (WARN if auto else TEXT)
        over_soft = session.step_count > args.soft_limit_steps and not session.over
        y = draw_text(screen, font, 10, y,
                      f"seed {session.seed}   step {session.step_count}/{args.max_steps}   {status}",
                      WARN if over_soft and status_colour == TEXT else status_colour)
        d = session.last_delta * 1000.0 + 0.0            # "+ 0.0": no "-0.00" for a negative zero
        force = session.force_n()
        y = draw_text(screen, font, 10, y,
                      f"last move (mm)  x {d[0]:+6.2f}  y {d[1]:+6.2f}  z {d[2]:+6.2f}"
                      f"{'   JOINT CLIP' if session.last_clipped else ''}"
                      f"      contact force {force:5.2f} N", WARN if force > 2.0 else TEXT)
        turned = session.turned_deg()
        yaw_text = f"hand yaw  command {np.rad2deg(session.yaw):+6.1f}   reached {turned:+6.1f} deg"
        yaw_colour = TEXT
        if turned > WRIST_WARN_DEG:
            yaw_text, yaw_colour = yaw_text + "   WRIST NEAR ITS LIMIT (counter-clockwise, ~53 deg)", BAD
        elif session.yaw_limited_steps and abs(np.rad2deg(session.yaw) - turned) >= args.yaw_lead_deg - 0.05:
            yaw_text, yaw_colour = yaw_text + "   (the hand cannot follow)", WARN
        if geom.get("success_yaw") is not None:
            forge = session.forge_yaw_deg()
            yaw_text += f"      FORGE yaw {forge:+7.1f} deg (success below {np.rad2deg(geom['success_yaw']):.0f})"
            yaw_colour = GOOD if forge < np.rad2deg(geom["success_yaw"]) and yaw_colour == TEXT else yaw_colour
        y = draw_text(screen, font, 10, y, yaw_text, yaw_colour)
        total = env.mean_ms("teleop_step")
        y = draw_text(screen, font, 10, y,
                      f"saved this run: {saved_count}   " + ("(F = finish the demo)" if session.whiteboard else f"(success hold {session.success_run}/{HOLD_AFTER_SUCCESS})")
                      + ("   -- long demo, try to be quicker" if over_soft else ""), WARN if over_soft else DIM)
        y = draw_text(screen, font, 10, y,
                      f"ms mean/p95:  teleop_step {total:.0f}/{env.p95_ms('teleop_step'):.0f}   "
                      f"empty call {env.mean_ms('rtt'):.0f}   -> {1000.0 / total if total == total else float('nan'):.1f} steps/s max",
                      DIM)
        mode = "FINE" if shown.fine else ("FAST" if shown.fast else "normal")
        down_keys = [name for name, key in (("W", pygame.K_w), ("S", pygame.K_s), ("Q", pygame.K_q), ("E", pygame.K_e), ("Space", pygame.K_SPACE),
                                            ("Left", pygame.K_LEFT), ("Right", pygame.K_RIGHT), ("Up", pygame.K_UP),
                                            ("Down", pygame.K_DOWN), ("Shift", pygame.K_LSHIFT),
                                            ("Ctrl", pygame.K_LCTRL)) if keys[key]]
        y = draw_text(screen, font, 10, y,
                      f"inputs: mouse pending ({acc[0]:+4d},{acc[1]:+4d}) px   keys: {' '.join(down_keys) or '-'}   "
                      f"mode: {mode}   mouse {'CAPTURED' if grabbed else 'free'}, {'ON' if mouse_on else 'LOCKED'}", DIM)
        y = draw_text(screen, font, 10, y,
                      f"{view_name(args.view)}: right -> env ({session.axes[0][0]:+.2f},{session.axes[0][1]:+.2f})  up -> "
                      f"({session.axes[1][0]:+.2f},{session.axes[1][1]:+.2f})   mouse {args.xy_gain_mm:g} mm/px   "
                      f"arrows {args.key_xy_mm:g} mm/step   "
                      f"W/S {args.z_rate_mm:g} mm/step", DIM)
        y = draw_text(screen, font, 10, y,
                      f"Tab capture  mouse/arrows = xy ({args.view})  W/S up/down  Q/E turn hand  Shift fine  Ctrl fast  Space wait", DIM)
        draw_text(screen, font, 10, y,
                  "C auto steps  M mouse on/off  " + ("F finish  " if session.whiteboard else "") + "Enter save (after SUCCESS)  Z same seed  R next  B previous  Esc quit", DIM)
        pygame.display.flip()

        # -- pace the loop --
        if auto or args.hold:
            clock.tick(args.hz if args.hz > 0 else 0)
        else:
            clock.tick(60)                      # idle: only redraw, the simulation is not stepped
        now = time.perf_counter()
        if now - last_print > 5.0 and env.timings.get("teleop_step"):
            last_print = now
            if (session.seed, session.step_count) != last_logged:      # nothing new while idle / after the end
                last_logged = (session.seed, session.step_count)
                print(f"  teleop_step {env.mean_ms('teleop_step'):.0f} ms (p95 {env.p95_ms('teleop_step'):.0f})   "
                      f"step {session.step_count}")
        if args.max_seconds and now - t_start > args.max_seconds:
            running = False

    print("\nround trips (ms)        mean     p95")
    for name in ("rtt", "teleop_step"):
        if env.timings.get(name):
            label = "empty call (network)" if name == "rtt" else "teleop_step"
            print(f"  {label:<20s} {env.mean_ms(name):7.1f} {env.p95_ms(name):7.1f}")
    if env.timings.get("teleop_step"):
        total = env.mean_ms("teleop_step")
        print(f"  -> {1000.0 / total:.1f} steps/s at most; a {args.max_steps}-step episode needs at least "
              f"{args.max_steps * total / 1000.0:.0f} s of pure simulation")
    env.close()
    pygame.quit()


if __name__ == "__main__":
    sys.exit(main())
