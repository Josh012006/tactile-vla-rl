# Isaac Lab environment: FORGE PegInsert with a Robotiq 2F-85 and taxels

This document describes the simulation environment of `tactile-vla-rl`: what it contains, how to start and drive it, what it costs in time and GPU
memory when the number of environments grows, and above all **what is guaranteed and what is not** regarding reproducibility.

Every figure here comes from measurements made with the tests of the repository (`tests/test_isaac_*.py`) on an **NVIDIA L40S (46 GB), Isaac Sim 5.1,
Isaac Lab 2.3.0, torch 2.7.0**. Nothing is claimed beyond what was measured; what was not measured is listed in section 9.

---

## 1. In short

| | |
|---|---|
| Task | `Isaac-Forge-PegInsert-Direct-v0` (FORGE), instruction: "Insert the peg into the socket." |
| Default robot | Franka + Robotiq 2F-85 + **56 taxels** (2 fingers × 7 × 4), profile `robotiq_2f85_tsf` |
| Actions | 8 values: 7 **absolute** joint targets (rad) + gripper command (0 open, 1 closed) |
| Observations | 2 images 224×224, joints, gripper, force/torque, peg–socket offset, gripper effort, **tactile (2, 7, 4) N** |
| Rate | 15 Hz control (decimation 8 at 120 Hz physics), episodes of at most 150 steps |
| Parallelism | N independent environments in **one** scene and **one** process, driven in "rounds" |
| Interface | WebSocket + msgpack server, one round trip per step, `VectorEnvClient` client (numpy only) |

**Reproducibility in one table** (details in section 7):

| Guaranteed (measured) | Not guaranteed (measured) |
|---|---|
| The **same sequence** of `reset` / `step`, replayed from a fresh server, gives **bit-identical** observations (tactile included) | The start also depends on `num_envs` and on the environment index |
| The start of a `(seed, round)` is **the same whatever ran before** with `reset_rebuild: 2` + `reset_passes: 2` (the three FORGE YAMLs): 0 of 24 starts differ, exactly 0.0 mm and 0.0 rad, on PegInsert, GearMesh and NutThread | The images (rendering) were not compared bit for bit |
| The environments of a round are **exactly independent** of one another | Another GPU, driver or Isaac version was not tested |
| Without `reset_rebuild` (value 0) the Robotiq start depends on the previous episode (8 / 22 / 24 starts of 24 differ on peg / gear / nut): see N1 | No drift of memory or time over 100 rounds (200 scene creations); thousands of rounds were not run |

---

## 2. What the environment contains

**Task.** FORGE's peg insertion (Isaac Lab), with FORGE's real reset logic: it acts on **all** the environments and advances the physics, which
forces the round-based operation (section 5).

**Robots** (`robot` field of the YAML):

| Profile | Content |
|---|---|
| `franka` | Franka + FORGE's Franka Hand, unmodified |
| `robotiq_2f85` | Franka arm + Robotiq 2F-85 (NVIDIA RoboLab USD), no taxel |
| `robotiq_2f85_tsf` | Same + 7×4 tactile zones per finger (56 taxels), sends `extra/tactile` in newtons |

The Robotiq USD is built from `third_party/robotiq/` at the server's **first start** (`src/envs/isaaclab/robot_assets.py`, result in
`third_party/robotiq/_build/`). The Robotiq profile carries `finger_effort = 6.0` and `fingerpad_length = 0.0056`.

**Sensors always sent.** The server sends everything the robot can measure (tactile, force, gripper effort); the consumer chooses what to use. A single
server therefore serves the runs with and without touch.

**Dynamics.** Arm PD gains 400 / 60 (FORGE sets them to zero), Isaac Lab's timeout disabled (episode tracking is done on the server side, per
environment), deterministic GPU PhysX solver (`enhanced_determinism: true`).

**Episodes.** Sparse reward 1.0 where FORGE says "inserted" (xy < 2.5 mm and z below its threshold; for NutThread also the hand's wrapped yaw below 0, FORGE's `check_rot`, see the task table), `terminated` = success (held for
`success_hold_steps` steps), `truncated` = timeout at `max_steps_per_episode`. By default the gripper does not open (`gripper_can_open: false`:
`action[:, 7]` is ignored, the gripper stays at the grasp width of the reset), because the zero-shot pi05_droid_jointpos tends to open and drop the
peg.

**The three FORGE tasks.** The server runs the task of its YAML (`task_name`); nothing else in the code is specific to one of them. The scripts take the YAML as a parameter
(`ENV_CONFIG=<yaml> bash jobs/env_server.sh`, `--task-config`), an SFT run records its task (`task:` of its experiment file) and the evaluation and the RL read it back.

| Task | YAML | `task_name` | Prompt | `max_steps_per_episode` (FORGE's 10 / 20 / 30 s at 15 Hz) | Success height (z below, with xy < 2.5 mm) |
|---|---|---|---|---|---|
| PegInsert | `configs/task/peg_insert_forge.yaml` | `Isaac-Forge-PegInsert-Direct-v0` | "Insert the peg into the socket." | 150 | `fixed.height * success_threshold` |
| GearMesh | `configs/task/gear_mesh_forge.yaml` | `Isaac-Forge-GearMesh-Direct-v0` | "Mesh the gear with the other gears." | 300 | `fixed.height * success_threshold` |
| NutThread | `configs/task/nut_thread_forge.yaml` | `Isaac-Forge-NutThread-Direct-v0` | "Screw the nut onto the bolt." | 450 | `fixed.thread_pitch * success_threshold` (`src/envs/task_geometry.py`), **and** the hand's FORGE yaw below 0 |

**When success is declared** (the same test for the three tasks, FORGE's own `_get_curr_successes`, thresholds read in Isaac Lab's `factory_tasks_cfg.py`, not measured on a server): at the first control step (15 Hz) where the held object is within
2.5 mm of its target axis (xy) AND at most this high above its fully seated pose: 1.0 mm for the peg (0.025 m x 0.04) and for the gear (0.02 m x 0.05), 0.75 mm for the nut (thread pitch 0.002 m x 0.375);
with `success_hold_steps: 1` the episode then ends in success. Meshing with the other gears is not tested separately: sitting down on its shaft is the success. **NutThread adds FORGE's
`check_rot`**: the hand's yaw (wrapped to (-125, 235] degrees) must be below `ee_success_yaw` = 0; the hand starts at about 105 degrees (1.83 rad, +-0.26 rad of noise) and FORGE's rotation is
unidirectional, so the hand has to turn at least that far clockwise seen from above (key E of the teleop client). `ForgeEnvJointPosPi05.inserted()` applies it (before 1 December 2026 it did not),
and `task_geometry` reports `success_yaw` for that task. The demos, the SFT and the RL of the nut start after that date, so nothing was collected with the old test.
Because of the wrap, the condition holds for a clockwise turn of about 105 to 230 degrees from the start (the yaw is in (-125, 0)); a further turn brings it back above 0 (derived from `wrap_yaw`, to be seen on the first nut
episode: the teleop client shows the FORGE yaw live, `forge_yaw` in `scripts/demos/teleop_client.py`).

Everything else in the two new YAMLs is PegInsert's and **was not measured for them**: the Robotiq grip (`finger_effort`, `fingerpad_length`, chosen so that the *peg* is neither crushed nor lost),
the PD gains, the camera. `reset_passes` and `reset_rebuild` **were measured** on the three tasks (section 7). The observation key `peg_socket_offset` is kept for the three tasks (held object minus target pose), so that the demonstrations, the policy and
the clients keep one format. The server tells its task in `spec["robot"]["task"]` (the teleop client reads it). Prompt, grip and the reset of the held object are to be checked on the
cluster with the new YAMLs (`pytest tests/test_isaac_fidelity.py --isaac --isaac-config configs/task/<task>_forge.yaml -s`, and a few resets seen from the teleop client).

### Where the code is

```
src/envs/                     logic shared by all the environments (no simulator or torch import)
  protocol.py                 server/client contract: rounds, observation keys, EnvSpec, StepResult
  wire.py  client.py          msgpack + VectorEnvClient (one or several servers seen as a single vector)
  collect.py                  Collector (steps / episodes modes) and run_fixed_rounds (evaluation on a fixed set)
  episode_manager.py  episode_tracker.py  backend.py  ws_server.py     rounds, episode tracking, WebSocket server
src/envs/isaaclab/            everything specific to Isaac Lab (imported on the simulator side only)
  server.py                   entry point: python -m src.envs.isaaclab.server --config ...
  forge_backend.py            simulator adapter: reset, step, observe, debug tools, PhysX overrides
  forge_env.py                ForgeEnvJointPosPi05: action space, Robotiq adapter, taxels, reset_lockstep
  robots.py  robot_assets.py  robot profiles, USD construction
configs/task/peg_insert_forge.yaml    the task configuration (the only file the server reads)
jobs/env_server.sh  jobs/job_isaac_tests.sh  scripts/setup_isaac_venv.sh
tests/                        CPU tests (fakes) and Isaac tests (--isaac, GPU)
```

The files of `src/envs/` never import `src/envs/isaaclab/`: `tests/test_static.py` checks it. The learning side (JAX) therefore needs neither Isaac Sim
nor torch.

---

## 3. Installation

Two separate virtual environments:

| Venv | Role | Creation |
|---|---|---|
| `.venv` | learning side + client (numpy, msgpack, websockets, pyyaml) | `uv sync` |
| `.venv-isaaclab` | simulator: Isaac Sim 5.1, torch 2.7.0 (cu128), Isaac Lab (submodule `third_party/IsaacLab`) | `bash scripts/setup_isaac_venv.sh` (once, 10 to 20 min, ~10 GB, no GPU needed) |

The script is idempotent; it initialises the `third_party/IsaacLab` submodule if needed. `third_party/robotiq/` is **not** a submodule: these are NVIDIA's
original files, copied by hand and listed in `.gitignore` (never committed): `robotiq_usd/franka_robotiq_2f_85_flattened.usd`,
`robotiq_usd/TSF_85.usd` and `robotiq-tsf85-contact-twin-main/`. Without them the server stops with a `FileNotFoundError` that lists them.

CPU tests, no simulator:

```bash
uv run pytest tests -q          # the Isaac tests are skipped without --isaac
```

---

## 4. Starting a server

On a GPU node (L40S):

```bash
jobs/env_server.sh                                          # configs/task/peg_insert_forge.yaml, 8 environments, port 8102
jobs/env_server.sh --set num_envs=16 --set server_port=8103  # override a field of the YAML
ENV_CONFIG=other.yaml jobs/env_server.sh                     # another configuration file
```

The script activates `.venv-isaaclab`, exports `OMNI_KIT_ACCEPT_EULA=YES` and `CUBLAS_WORKSPACE_CONFIG=:4096:8` (needed for reproducibility, see
section 7), then runs `python -m src.envs.isaaclab.server`. The server prints `[env_server] ready: N environments, port P` once its port is listening, P being the port that is really open: with `server_port=0` the OS chooses it when the socket
is opened and this line is where it is read (the evaluations and the RL runs start their servers this way, `src/eval/sweep.py`). When the port cannot be opened, the server prints the error
and exits with code 1; it never prints `ready`.
Measured start-up: 25 to 55 s (N = 1 to 64), plus the USD construction on the very first start.

- **Several servers** (one per GPU): start the first one alone and wait for `ready`: the first start writes the USD into `third_party/robotiq/_build/`,
  and two first starts at the same time would write it simultaneously.
- `jobs/job_demos.sh` (collect, replay, robot_check, yaw_check) lets the OS pick a free port (`server_port=0`, read from the `ready` line like the evaluations do; `DEMO_PORT=<n>` forces one): another job's server on the same node cannot be in the way.
- The other servers started by hand (`jobs/job_probe_vla.sh`, `jobs/job_teleop_server.sh`, `jobs/yaw_sweep.sh`) use a fixed port (`DEMO_PORT` / `PROBE_PORT`, 8102 by default): two of them on
  the same node need different ports; the second one exits with the bind error.
- Clean shutdown on SIGINT / SIGTERM.
- The client waits for a starting server only at the first connection.

### YAML fields (`configs/task/peg_insert_forge.yaml`)

| Field | Default | Effect |
|---|---|---|
| `num_envs` | 8 | environments simulated by this server |
| `clone_in_fabric` | false | **must stay false**: otherwise cameras and contact sensors see only one environment |
| `robot` | `robotiq_2f85_tsf` | `franka` / `robotiq_2f85` / `robotiq_2f85_tsf` |
| `env_seed`, `auto_reset` | 0, true | default sequence of rounds; next round started automatically |
| `camera_size` | 224 | side of the images (square); the VLA input is 224×224 |
| `max_steps_per_episode`, `control_hz` | 150, 15 | per-environment timeout; `control_hz` is informative (actual: decimation 8 at 120 Hz) |
| `success_hold_steps` | 1 | consecutive "inserted" steps required to declare success (≥ 1) |
| `end_on_success` | true | false (whiteboard): reaching the success does not end the episode; it ends `terminated` when the task is complete (the board is clean, the simulator's optional `complete()`), else by timeout; `success` stays "reached at some step" |
| `gripper_can_open`, `gripper_obs` | false, `normalized` | gripper frozen or not; `gripper_position` = `1 − width/0.04` (0 open, 1 closed, ~0.9 holding the peg), or `closed` / `raw` |
| `arm_stiffness`, `arm_damping` | 400, 60 | arm PD gains |
| `disable_sleep` | false | (no measured effect on reproducibility) |
| `enhanced_determinism` | true | deterministic GPU PhysX solver; **identical for all the data of an experiment** |
| `reset_passes` | 2 | number of chained resets at each `reset` (each costs a real reset); must stay 2 with `reset_rebuild: 2` (1 is not enough, 3 gives nothing more) |
| `reset_rebuild` | 2 | 0 = off; 1 = the PhysX scene is created again once per `reset`, before the first pass (partial); **2 = before every pass: the start of a `(seed, round)` no longer depends on the previous episode (Robotiq)**. Costs 2.1 to 2.8 s per scene creation, twice per `reset` (section 6) |
| `reset_grasp_pin` | 0 (GearMesh: 99) | 0 = FORGE's reset; N > 0 = the held object keeps the orientation it was placed with during the first N iterations of the closing of the fingers at reset (about 30 in all, 99 = all): without it the pads turn the object about a horizontal axis while they close (GearMesh: 0.2° to 25.6° over 7 seeds without the pin, at most 0.5° with `reset_grasp_pin: 99`, which is the value of `gear_mesh_forge.yaml`; PegInsert: tilt at most 1.1°, left at 0; NutThread: the nut tilts by up to 11° but the pin does not remove it (it appears after the closing; cause not established), left at 0, so the demonstrations and evaluations of those two tasks keep FORGE's reset). Changes the start state: same value for all the data of an experiment, and a part of the frozen protocol of an evaluation folder (`eval_protocol.json`, `task`): a folder evaluated before the key existed has none and is refused until `"reset_grasp_pin": 0` is added to it (`docs/eval/sft_eval.md` section 4). Measure with `jobs/job_demos.sh grasp_tilt` |
| `reset_grasp_hold`, `reset_grasp_hold_mm` | 0 (off; GearMesh only), 16.5 | N > 0 = during the first N iterations of the closing of the fingers at reset (about 30 in all, 99 = all) a gear whose origin has risen above `reset_grasp_hold_mm` below the fingertip is put back down to that height (z only, upward velocity cancelled; one-sided: an environment that never crosses the ceiling is not written at all). 16.5 = FORGE's own placement height. **Written 4 Dec. 2026, measured 7 Dec. 2026 (500 starts, 0 invalid left), set in `gear_mesh_forge.yaml` (99 / 16.5) on 7 Dec. 2026** (PegInsert, NutThread: not set = 0, their frozen task dict is unchanged); the debug op `grasp_hold` sets it at run time (`scripts/demos/closing_trace.py` compares values in one server; `reset_trace` takes `keys` and `bodies` to limit the size of a trace of 100 environments). See `docs/demos/demos.md`, "Reopened" |
| `reset_gear_lower_below_mm` | 0 (off; GearMesh only) | 0 = FORGE's reset; B > 0 = a gear held less than B mm below the fingertip (`grasp` = its origin minus the fingertip, z, above -B; 15 separates the demonstrations that succeeded, at -15.2 or lower, from the seeds skipped as stuck, at -14.5 or higher) is moved straight down in the closed fingers to `reset_gear_lower_target_mm` below the fingertip; a gear held low enough is not touched. **Measured 4 Dec. 2026 and NOT USED: the starts are recorded, not corrected** (`docs/demos/demos.md`, "Decision"). Like the pin, it changes the start state, and the keys are part of the frozen task dict once in the YAML |
| `reset_gear_lower_target_mm`, `reset_gear_lower_max_mm`, `reset_gear_lower_stage` | 16.5, 20, 0 | where a lowered gear ends below the fingertip (FORGE's own placement); the most it is lowered (a start that needs more is left as it is and reported in the server log); 0 = the pose is written at the end of the closing of the fingers, 1 = after the hold step that ends the reset |
| `reset_gear_regrasp_open_mm` | 0 (off; GearMesh, stage 0 only) | 0 = the lowering of `reset_gear_lower_below_mm` writes the gear's pose into the closed fingers (it stays for gears held at -8 mm or higher, is pushed back for those at -11.5 to -13.5); W > 0 = the fingers of the environment that needs it open to W mm per finger, the gear is moved down, they close again (gravity off, reset controller). Measured 4 Dec. 2026, not used: where the gear ends is chaotic across widths, 24 mm or more is needed to release it (`docs/demos/demos.md`). Adds physics steps only when a gear is too high |
| `camera_check` | 1 | 0 = off; 1 = after every `reset` the position of each camera (exterior, wrist) is compared with where the physics puts it, and a camera more than 5 mm off is set again from USD and rendered again (N7). Needed with `reset_rebuild` |
| `reset_parking_steps` | 0 | trial without effect (assets moved away before the reset, section 7.4); keep 0 |
| `finger_stiffness`, `finger_damping`, `finger_effort`, `fingerpad_length`, `robot_usd`, `tactile_exclude_zone_joints`, `reset_grip_open_width` | (commented out) | optional Robotiq settings |
| `physx_<field>` (via `--set`) | | any field of Isaac Lab's `PhysxCfg`, converted to the field's type |
| `server_host`, `server_port` | `0.0.0.0`, 8102 | `server_port: 0`: the OS chooses a free port when the socket is opened; the `ready` line gives it |

The dynamics and reproducibility fields require a server restart.

---

## 5. Using the environment

### Round protocol

FORGE's reset acts on all the environments and advances the physics: the environments of a server therefore **start their episodes together** (a *round*,
with FORGE's real reset). Each one then plays its own episode (success or timeout at its own pace). An environment whose episode is finished is **held
in place** (`acting = False`) until the others have finished; the next round then starts.

- `reset(seed, round)`: starts a round. `seed` fixes the whole sequence of rounds, `round` the position in the sequence (simulation seed `seed + round`).
  With no argument: next round. With `seed` alone: round 0.
- `step(actions)`: advances **all** the environments; actions `(num_envs, 8)` float32. When the last running environment finishes and `auto_reset` is on,
  **the next round starts in the same call**: `obs` is the first observation of the new round, and the real last observation of each episode that ended
  at this step is in `final_obs` (rows `final_ids`). Nothing is lost or stale.
- `auto_reset=False`: when all have finished, nothing restarts by itself, `step` has no effect (`acting` false everywhere) until the client's `reset`. This is
  the mode of the evaluation on a fixed set.
- A step costs **a single** network round trip. No silent retry: if a call fails, the exception propagates (restart from a checkpoint rather than hide a
  lost episode).

Optional field `progress` ((N,) float32, since 17 Dec. 2026): the task's continuous progress after the step, from the simulator's optional `progress()` (whiteboard: the share of the writing erased, 0 to 1); absent for the other tasks, ignored by a client that does not know it.
Fields of a `StepResult`: `obs`, `reward`, `terminated` (success), `truncated` (timeout, not a terminal state for bootstrapping), `success`, `t`,
`acting`, `done`, `all_done`, `round_id`, `final_obs`, `final_ids`, `start`.

`start` is set only on the answer that OPENS a round (a `reset`, or the `step` that ended the last episode and started the next round) and only for GearMesh; `None` otherwise: `{"start_grasp_mm": (N,) float32, "start_valid": (N,) bool, "start_fingers_mm": (N,) float32}` (the last one since 7 Dec. 2026; an old server does not send it).
`start_grasp_mm` is where the gear is held at the start (its origin minus the fingertip, z, in mm; negative = below), `start_fingers_mm` is the distance between the origins of the two finger bodies (62-67 mm with the gear between the pads, 20.4 mm when they closed on nothing), `start_valid` is `gear_lowering.held_ok`: the gear is 15 to 30 mm below the fingertip (`MIN_HELD_MM`, `MAX_HELD_MM`: a gear held less than 15 mm below makes the task impossible, `docs/demos/demos.md`) AND the finger bodies are at least 60 mm apart (`MIN_FINGERS_MM`: the gear is in the hand). Until 6 Dec. 2026 the test was the height alone (`<= -15`, no lower bound).
It is a read of the state the reset produced (`ForgeSim.start_report`: no physics step, nothing written), so it changes no start and is not part of the frozen protocol of an evaluation; `StepResult.start` is an optional field, an old client ignores it, `PROTOCOL_VERSION` stays 3.

### Observations

| Key | Shape (one environment) | Type | Content |
|---|---|---|---|
| `observation/exterior_image_1_left` | (224, 224, 3) | uint8 | exterior camera |
| `observation/wrist_image_left` | (224, 224, 3) | uint8 | wrist camera |
| `observation/joint_position` | (7,) | float32 | arm joints (rad) |
| `observation/gripper_position` | (1,) | float32 | according to `gripper_obs` |
| `extra/ft_force` | (3,) | float32 | force of FORGE's F/T sensor |
| `extra/force_threshold` | () | float32 | FORGE's force threshold |
| `extra/peg_socket_offset` | (3,) | float32 | peg–socket offset |
| `extra/gripper_effort` | () | float32 | finger motor effort (Robotiq) |
| `extra/tactile` | (2, 7, 4) | float32 | N; `[0]` left finger, `[1]` right, row 0 = fingertip (taxel profile only) |

The keys are those of the DROID / pi05 convention (image + state) and of the old server (`extra/*`).

### Example

```python
from src.envs.client import VectorEnvClient
from src.envs.collect import Collector, run_fixed_rounds

env = VectorEnvClient([("localhost", 8102)])             # or several servers: [("node1", 8102), ("node2", 8102)]
res = env.reset(seed=0)                                  # round 0
while True:
    res = env.step(policy(res.obs))                      # policy: obs (N, ...) -> actions (N, 8) float32
    # res.done: episodes finished at this step (last obs in res.final_obs); res.acting false = environment waiting

# Collection
collector = Collector(env, policy, mode="steps")         # Rollout (T, N, ...); or mode="episodes" -> list of Trajectory
data = collector.collect(80)                             # 80 steps in EACH environment
update(data); collector.version += 1                     # during the update, the environments are not advanced

# Evaluation on a fixed set of starts (auto_reset=False, no episode cut or repeated)
results = run_fixed_rounds(env, policy, rounds=range(8), seed=0)
# one dict per (round, environment): round, env, success, terminated, truncated, length, episode_return
```

What the `Collector` guarantees: the `next_obs` of a transition that ends an episode is the **last** observation of that episode (never the first of the
next round); `terminated` and `truncated` are separate; every transition carries the policy `version` that chose the action and its `round`; rows with
`acting == False` are not transitions (the `steps` mode keeps them so that the arrays stay rectangular, the `episodes` mode never stores them); episodes in
progress at the end of a call continue at the next call. `total_idle_steps` counts the steps spent waiting: this is the price of synchronous rounds.

Beware in `episodes` mode: stopping in the middle of a round keeps the episodes that finished first, hence over-represents the short ones (the successes).
Ask for a multiple of `num_envs`, or use `run_fixed_rounds` to evaluate.

---

## 6. Costs and gains with several environments

Measurements: `COST_NUM_ENVS=1,4,16,64 SLURM_SUBMIT_DIR=$PWD bash jobs/job_isaac_tests.sh tests/test_isaac_cost.py` (L40S, profile
`robotiq_2f85_tsf`, 150 steps per episode, rollout T = 80 steps). Steps are measured on episodes of 30 steps and projected to the real length. JSON report:
`reports/env_cost_<timestamp>.json`.

### Cost of one more environment

| N | VRAM (MiB) | step (ms) | of which physics | of which observation | reset (s) | env steps / s |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8273 | 519.9 | 505.9 | 11.4 | 8.19 | 2 |
| 4 | 8114 | 545.2 | 532.1 | 9.8 | 8.44 | 7 |
| 16 | 8453 | 578.4 | 559.7 | 12.0 | 9.22 | 28 |
| 64 | 9807 | 674.8 | 624.3 | 18.6 | 9.89 | 95 |

Linear fits on these four points:

| Quantity | Fixed part | Per environment | R² |
|---|---:|---:|---:|
| VRAM | 8103 MiB | 26.3 MiB | 0.98 |
| step | 530.8 ms | 2.29 ms | 0.98 |
| of which physics | 519.6 ms | 1.69 ms | 0.94 |
| of which observation | 10.2 ms | 0.13 ms | 0.95 |
| reset | 8.41 s | 0.025 s | 0.87 |

Reading: **the cost is mostly fixed**. At N = 1, physics is 97 % of the step and this cost hardly depends on N; VRAM is dominated by ~8.1 GiB fixed
(the VRAM measured at N = 4 is slightly below that of N = 1: this is measurement noise, not a saving). Adding environments to the same process is
therefore almost free, whereas launching several small servers would pay ~8 GiB and ~0.5 s per step each time (a conclusion drawn from the model, not
measured with several servers).

### Gain

Update every T = 80 steps of each environment (`update_per: step`):

| N | VRAM (MiB) | update (s) | samples / update | samples / s | gain | efficiency | reset share | gain per extra GiB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8273 | 45.9 | 80 | 1.74 | 1.00 | 100 % | 10 % | — |
| 4 | 8114 | 48.2 | 320 | 6.63 | 3.81 | 95 % | 9 % | — |
| 16 | 8453 | 51.4 | 1280 | 24.91 | 14.30 | 89 % | 10 % | 75.6 |
| 64 | 9807 | 65.1 | 5120 | 78.64 | 45.15 | 71 % | 8 % | 29.5 |

One update per round of N complete episodes of 150 steps (`update_per: episode`, target 64 episodes):

| N | VRAM (MiB) | update (s) | episodes / update | episodes / h | time for 64 episodes (s) | gain | efficiency | gain per extra GiB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8273 | 86.0 | 1 | 41.9 | 5505 | 1.00 | 100 % | — |
| 4 | 8114 | 90.8 | 4 | 158.6 | 1453 | 3.79 | 95 % | — |
| 16 | 8453 | 94.8 | 16 | 607.4 | 379 | 14.51 | 91 % | 76.8 |
| 64 | 9807 | 111.5 | 64 | 2066.4 | 111 | 49.37 | 77 % | 32.3 |

"Efficiency" = gain / N. At N = 64: ×45 samples per second, ×49 episodes per hour, for +1.5 GiB of VRAM compared with N = 1. Episodes are counted at 150
steps: in reality, an environment that succeeds early waits for the others (idle steps), which these tables do not model; `Collector.total_idle_steps`
measures it on real data.

### Cost of `reset_rebuild: 2` (NutThread, 450 steps, 1 December 2026)

Same test (`tests/test_isaac_cost.py`, L40S, `--isaac-config configs/task/nut_thread_forge.yaml`, 10 resets per size), once with the default
(`reset_rebuild` 0) and once with `--isaac-set reset_rebuild=2` (reports `env_cost_20261201_134711.json` and `env_cost_20261201_141539.json`):

| N | reset (s) without | reset (s) with | extra per reset | step (ms) without / with | VRAM of the process at the end (MiB) without / with | episodes / h (450 steps) without / with |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 9.37 | 13.64 | +4.27 s | 510 / 501 | 8151 / 8183 | 15.57 / 15.48 |
| 4 | 12.65 | 17.02 | +4.37 s | 531 / 534 | 8444 / 8348 | 72.24 / 72.34 |
| 16 | 15.96 | 20.62 | +4.66 s | 592 / 598 | 8613 / 8679 | 186.4 / 181.4 |
| 64 | 20.81 | 26.50 | +5.69 s | 684 / 675 | 9927 / 9913 | 613.5 / 596.3 |

Reading:
- One scene creation takes 2.1 s (N = 1), 2.2 (N = 4), 2.3 (N = 16), 2.8 s (N = 64); there are two per `reset` (`reset_passes: 2`), hence +4.3 to +5.7 s.
  Linear fit of the reset time: fixed part 11.4 s → 15.7 s, per environment 0.155 s → 0.177 s.
- The step time and the VRAM do not change (the differences are within the noise of the measurement: they go both ways). The fit of the VRAM
  stays at 8216 / 8213 MiB fixed + 26.7 MiB per environment.
- Per round of 450 steps this is about **+2 %** of the time at every N (episodes per hour: -0.6 %, +0.1 %, -2.7 %, -2.8 %). For a 300-step GearMesh
  round it is more (about 2.5 %), for a 150-step PegInsert round about 5 % (**estimated** from the step times above, not measured).
- No drift over 100 rounds (`tests/test_isaac_reset_drift.py`, N = 16, 200 scene creations): the memory of the process goes up by 66 MiB once (first
  rounds) then stays flat, and the reset time does not grow (`reports/reset_drift_rb2.json`, same test without the rebuild: `reset_drift_norb.json`).

### Limits of these figures

- **Measured only at N = 1, 4, 16, 64.** Nothing beyond 64; the gain per GiB is already falling (76 → 32), do not extrapolate to large N without
  measuring (`COST_NUM_ENVS=...,128`).
- `max_envs_in_gpu_memory = 1268` is the extrapolation of the VRAM fit with a 10 % margin: **it is not a measurement**, and the step time would also
  increase.
- A single machine (L40S), a single robot profile, 224×224 cameras; changing `camera_size` or the robot changes the costs.
- Several real servers (several GPUs) were not measured; the multi-server client is tested on the CPU side with fake servers.
- Measured with the rebuild only up to N = 64 and 100 rounds: **thousands of rounds** (a whole training) were not run, nor the scene creation time at N > 64.
- Test durations with `reset_rebuild: 2`: fidelity 26 to 35 min (PegInsert 25:43, GearMesh 30:54, NutThread 34:34), cost (4 sizes, 10 resets) ≈ 28 min
  (≈ 24 min without), one finger-sweep setting ≈ 8 to 10 min, drift test (100 rounds, N = 16) ≈ 38 min; an interactive `salloc` is killed at its time
  limit (≈ 25 to 35 min observed), hence `jobs/job_isaac_tests.sh` (4 h).

---

## 7. Reproducibility: what is guaranteed and what is not

There are **two** different properties, often confused:

1. *"The same sequence of calls gives the same results."* **Guaranteed.**
2. *"The start of `(seed, round)` is the same whatever ran before."* **Guaranteed** with `reset_rebuild: 2` and `reset_passes: 2` (the default of the three
   FORGE YAMLs); **not guaranteed** with the Robotiq when `reset_rebuild` is 0.

### 7.1 Guaranteed

**G1. Same sequence, same bits.** Replayed twice from a **freshly started** server (same YAML, same machine), the same sequence of `reset` and `step`
gives bit-identical observations (difference 0.0 on the 7 non-image keys, tactile included; the resets of the rounds are included). Test:
`test_the_same_sequence_on_a_fresh_server_is_bit_exact` (4 environments, 20 steps, 3 rounds). The "floor" of the full state (365 tensors: joints, links,
peg, velocities, accelerations…) for two identical histories is 0 everywhere. Conditions: `enhanced_determinism: true` and
`CUBLAS_WORKSPACE_CONFIG=:4096:8` (set by `jobs/env_server.sh` and by the tests).

*Scope.* Tested over 20 steps; `test_long_run_is_stable` checks over ~330 steps that nothing blows up (finite values, peg that does not fly away) but **not**
bit-for-bit equality over long sequences. The mechanism (deterministic GPU PhysX) is the same, but it is not measured beyond that.

**G2. Independence of the environments of a round.** Driving environment 0 violently changes **nothing** (difference 0.0) in the other environments, on
joints, force, offset, tactile, gripper effort, peg. Test: `test_the_environments_of_a_round_are_independent`.

**G3. A start that does not depend on the previous episode.** With `reset_rebuild: 2` and `reset_passes: 2`, the start of a `(seed, round)` obtained
after another episode is **identical** to the one obtained after a simple reset: 0 of 24 environment starts differ (4 environments × 6 starts), worst
difference exactly 0.0 mm and 0.0 rad on the held object and the joints, on PegInsert, GearMesh and NutThread (`tests/test_isaac_finger_sweep.py` and
`tests/test_isaac_fidelity.py`, which compares with exact equality, no tolerance: 9 tests out of 9 per task). Before the grasp the physical reset is
bit-identical anyway (floor 0 up to the closing of the gripper, physics step ~36 to 42 of the first pass for the peg and the gear, ~70 to 73 for the nut).
With the **Franka**, another episode before the reset never changed anything (0 difference on 361 tensors). Mechanism and cost: sections 7.3 and 6.

**G4. Valid and varied starts.** Every start remains a valid FORGE start; two different `(seed, round)` give different starts (~2.6 cm of offset difference
between two rounds, test `test_start_states_are_valid_and_diverse`); the next round is indeed the next seed (`test_next_round_is_the_next_seed`).

**G5. Episode semantics.** Nothing lost, nothing stale at the boundary between rounds; correct `final_obs`; `terminated` and `truncated` separate
(`test_a_round_ends_and_the_next_one_starts_by_itself`, CPU tests of the manager, the collector and the protocol).

### 7.2 Not guaranteed

**N1. The start of a `(seed, round)` after another episode (Robotiq, only with `reset_rebuild: 0`): resolved by `reset_rebuild: 2`.** Comparison of the
start of `(seed, round 0)` after a simple reset against the same start after 24 steps of another seed, 4 environments × 6 starts = 24 "environment starts":

| Task | `reset_rebuild` 0 (old default): starts that differ, worst difference on the held object | `reset_rebuild: 2` + `reset_passes: 2` |
|---|---|---|
| PegInsert | 8 of 24, worst 5 mm (median 0.01 to 0.06 mm, joints up to 1.4e-2 rad) | **0 of 24, 0.0 mm** |
| GearMesh | 22 of 24, worst 21 mm | **0 of 24, 0.0 mm** |
| NutThread | 24 of 24, worst 7 mm, up to ~2° on the quaternion of the nut | **0 of 24, 0.0 mm, 0.0 rad** |

What remains true when someone runs a server with `reset_rebuild: 0` (old runs, other experiments): the start obtained is a valid FORGE start, but two evaluations of
the same round made with different histories start from a slightly different state, and the trajectories that follow are not guaranteed identical.
Bit-for-bit replay of a whole sequence (G1) is guaranteed either way.

**N2. The start depends on `(seed, round, num_envs, i)`.** Changing `num_envs` changes the starts; the start of environment `i` of a server with N
environments is not that of a server with a single environment. Compare runs at the same `num_envs`. (With several servers, the seed of server *k* is
shifted by `k × SEED_STRIDE`, 1 000 003.)

**N3. The images.** The sequence test excludes the images; the rendering was not compared bit for bit between two servers. Do not assume it.

**N4. Other hardware or version.** All the measurements: L40S, Isaac Sim 5.1, Isaac Lab 2.3.0, torch 2.7.0. Another GPU, driver or version may change the
bits.

**N5. Any change to the sequence or the configuration.** One more `reset` or `step`, another `reset_passes` or `reset_rebuild`, `enhanced_determinism`, a PD gain, a finger
setting: this changes the following states. The server's `debug` operations (`state_dump`, `trace_next_reset`, etc.) are test tools: do not call them
during data collection.

**N6. Effect on the science.** For PegInsert the statistics are unchanged by the rebuild (mean peg-tip distance 45.081 mm with it, 45.079 mm without; same
grasp: nothing lost, same slip), so the existing demonstrations, SFT runs and RL runs made without it stay valid; their starts differ from the new ones only
by the old residual (median hundredths of a millimetre). For GearMesh the grasp is better with the rebuild (lost 1 → 0 of 24, slip maximum 9.7 → 1.8 mm,
tactile peak 143 → 116 N). The effect of the old residual on a success rate over hundreds of episodes was not measured and no longer needs to be.

**N7. A camera can show a wrong view for a whole episode: resolved by `camera_check` (seen 2026-12-02, fixed 2026-12-02).** Seen: no fingers, a dark slab with a white cross turning with the
hand instead of the view of the hand (wrist camera), or a black plane with a white cross instead of the scene (exterior camera); physics and the state observations are fine. Cause: `rebuild_world`
(`sim.reset(soft=False)`) initialises the sensors again, which re-creates the view of every camera; in about 1 reset in 10 Fabric (what the renderer reads) keeps a wrong local pose for a camera
instead of the one authored in USD. It lasts the whole episode and is set at the reset. Measured on GearMesh, 1 env: without the check 0 / 100 wrong views with `reset_rebuild: 0`, about 10 % of the
resets with `reset_rebuild: 2` (wrist); with the check, 150 resets: wrist 10 wrong views (7 %) and exterior 8 (5 %), all 18 right after the repair, none worse, no round with both cameras wrong.
Fix: server setting `camera_check` (YAML default 1, 0 = off): after every reset the position of each camera (exterior, wrist) is compared with where the physics puts it; a camera more than 5 mm off
has its local pose in Fabric copied from USD again (usdrt `SetLocalXformFromUsd`) and is rendered again (log line `[env_server] CAMERA CHECK`; no physics step, the start is unchanged). Two other
repairs were measured and dropped: writing the world pose (`set_world`, no effect) and rewriting the local pose in USD (also works, less direct). In about 1 reset in 50 the pose that Isaac Lab reads
back stays wrong after the repair (the poses of the two cameras are crossed) although the image is right; the repair is then harmless and is simply done again at the next reset.
Data collected with `reset_rebuild: 2` before `camera_check` (2026-12-01 to 2026-12-02) can contain wrong views, about 5 % of the episodes for the exterior camera and, without the earlier image
check, about 7 % for the wrist camera; episodes recorded with `reset_rebuild: 0` or before 2026-12-01 are not concerned.

### 7.3 Cause and fix

- The reset is identical up to the closing of the gripper on the held object; there, float-level differences (1e-9 to 1e-6: the first difference appears at
  the first contact of a pad with the object, ~1e-6 rad on the joints and 3e-7 on the object) are amplified by about ×650 in two physics steps (for the nut,
  velocity differences of 1 to 26 rad/s), then saturate around 1e-4. The second reset pass erased them in most environments (hence `reset_passes: 2`), not in all.
- The difference comes from state that PhysX keeps **inside its scene**: nothing readable from Python differs before the contact, and the adapter of the gripper
  (width → angle, mimic columns) holds no state from one episode to the next.
- It is not: body sleeping (`disable_sleep` has no effect), the finger gains and damping, the PhysX friction parameters tested, the solver (PGS breaks the
  grasp), the taxels (same differences with or without tactile zones in the old repository; the tactile variant replaces the stock convex-decomposition
  pads by 56 boxes of 4 mm, so these are not the cause either), the contacts left by the previous episode (assets parked 3 m and 4 m away for 2 steps: no effect), nor the
  GPU context (the scene was destroyed, the context was not).
- **The fix: create the PhysX scene again** (`sim.reset()`, then FORGE's startup events, the link inertias and the three frictions, which FORGE sets after that call and which
  live in PhysX; `ForgeEnvJointPosPi05.rebuild_world`). With `reset_rebuild: 2` this is done before **each** of the two passes: the first pass still diverges at the
  first pad / object contact (a fresh scene does not remove that), but the **last** pass closes the gripper in a fresh scene whose visible state (poses, joints) is identical
  whatever the history, and its closure erases the first pass's differences. `reset_rebuild: 1` (once, before the first pass) is only partial (nut 11 of 24 differ, 14 of 24
  with `reset_passes: 3`). Why the first pass still diverges in a fresh scene is not explained and does not matter for the fix.
- The Robotiq grasp saturates the finger motor at 6.0 N·m during the grasp: stiffness and damping therefore do not change the clamping force.
- Not tried: the mimic joints of the Robotiq asset (`physxMimicJoint:rotZ` with natural frequency 1e6 on the right outer knuckle, `rotX` at 1000 Hz on the inner
  fingers); they would be a cheaper fix, but the rebuild works.

### 7.4 What was tried (`tests/test_isaac_finger_sweep.py`, 4 environments × 6 starts)

| Attempt | Result |
|---|---|
| `reset_passes` 2 instead of 1 | 1.5 → 0.2 mm on one seed (measurement from the old repository); a 3rd pass brings nothing; adopted |
| `disable_sleep` | no effect |
| `finger_damping` 20 / 100 / 500, `finger_stiffness` 2000 | still 6 to 8 starts out of 24 (peg) |
| `physx_friction_correlation_distance` 0.0005, `physx_friction_offset_threshold` 0.002 | still 6 to 8 out of 24 |
| `finger_effort` 3 | 7/24, worst difference 1.2 mm, but tactile force divided by ~2 and pegs lost: changes the task, rejected |
| `physx_solver_type` 0 (PGS) | breaks the grasp (peg dropped in 18 cases out of 24) |
| `physx_friction_correlation_distance` 5e-5 | the server stops (exit code 1), cause not investigated |
| `reset_parking_steps` 2 (assets moved 3 / 4 m away before the reset) | no effect |
| friction (`robot_friction`, `held_friction`) | changes the grasp of the nut, not the residual (24/24 whatever the value) |
| `reset_rebuild: 1` | NutThread 11 of 24 differ, worst 3.05 mm; with `reset_passes: 3`, 14 of 24: partial |
| **`reset_rebuild: 2`** (+ `reset_passes: 2`) | **0 of 24 on PegInsert, GearMesh, NutThread, 0.0 mm**; adopted |
| `reset_rebuild: 2` + `reset_passes: 3` | identical to passes 2 (0 of 24): nothing gained, one more reset paid |
| `reset_rebuild: 2` + `reset_passes: 1` | not enough (measured) |

Reports: `reports/finger_sweep_val_peg.json`, `reports/finger_sweep_val_gear.json`, and the logs of the jobs `isaac_tests_12003393` to `12003397`.

### 7.5 Usage recommendations

1. Keep `reset_rebuild: 2` and `reset_passes: 2` (the YAMLs' default) for **all** the data of an experiment with the Robotiq; do not mix data collected with and
   without the rebuild when the start matters.
2. Compare conditions on the same sequence of rounds, from a fresh server, with the same `num_envs` (N2 still holds).
3. Keep `enhanced_determinism` and the whole YAML identical for **all** the data of an experiment; record with each run the YAML, the git
   commit and the Isaac Sim / Isaac Lab versions.
4. For an evaluation, `run_fixed_rounds` with the same `rounds` and the same `seed`: the same `(seed, round)` now gives the same start whatever ran before.
5. Budget the reset: +4.3 to +5.7 s per `reset`, i.e. about 2 % of a 450-step round (section 6).
6. Do not call the `debug` operations during a collection.

---

## 8. Tests

| Command | What it does |
|---|---|
| `uv run pytest tests -q` | CPU tests (the ones that need Isaac are skipped): protocol, client/server, manager, tracker, collector, cost, static architecture tests, demonstrations |
| `SLURM_SUBMIT_DIR=$PWD bash jobs/job_isaac_tests.sh tests/test_isaac_fidelity.py` | fidelity: what survives a reset, reset divergence, dependence on the previous episode, valid starts, independence, long run, bit-exact sequence |
| `COST_NUM_ENVS=1,4,16,64 SLURM_SUBMIT_DIR=$PWD bash jobs/job_isaac_tests.sh tests/test_isaac_cost.py` | time and VRAM as a function of N (other variables: `COST_STEPS`, `COST_RESETS`, `COST_MEASURED_EPISODE`, `COST_ROLLOUT_STEPS`, `COST_EPISODE_STEPS`) |
| `SLURM_SUBMIT_DIR=$PWD SWEEP="default;finger_damping=50" SWEEP_TAG=x bash jobs/job_isaac_tests.sh tests/test_isaac_finger_sweep.py` | sweep of finger / PhysX settings against the residual (3 settings per job, ≈ 8 to 10 min each with the rebuild); report `reports/finger_sweep_<tag>.json`. `SWEEP="reset_rebuild=0"` reproduces the old residual, the default (the YAML) must give `differ` 0/24 |
| `SLURM_SUBMIT_DIR=$PWD bash jobs/job_isaac_tests.sh tests/test_isaac_reset_drift.py --isaac-config configs/task/nut_thread_forge.yaml` | memory and reset time over `DRIFT_RESETS` rounds (default 100, N = `DRIFT_NUM_ENVS` 16); report `reports/reset_drift_<DRIFT_TAG>.json`; a measurement, no threshold |
| the same fidelity command followed by `--isaac-config configs/task/<task>_forge.yaml` (the extra arguments go to pytest) | the fidelity tests for GearMesh and NutThread (≈ 31 and 35 min) |

The Isaac tests accept `--isaac-config` and `--isaac-set KEY=VALUE` (applied to every server) to change the YAML or a setting, e.g. `--isaac-set reset_rebuild=0` for the old behaviour. The static tests check among other things that no file of
`src/envs/` imports a simulator or torch, nor the `isaaclab` subpackage.

---

## 9. What was not measured

- N > 64 (and the real VRAM / time at large N, including the scene creation time at N > 64); several servers on several GPUs with Isaac.
- Drift of memory and time over **thousands** of rounds with the rebuild (100 rounds, N = 16 were measured: flat).
- Bit-for-bit equality over long sequences (> 20 steps) and of the image rendering.
- Another GPU, driver or version of Isaac Sim / Isaac Lab.
- Why the first reset pass still diverges in a fresh scene; whether the Robotiq mimic joint settings would remove the divergence at its source (not needed).
- The cause of the server crash with `physx_friction_correlation_distance=5e-5`.
- GearMesh and NutThread: the fidelity (9 tests out of 9), the start reproducibility and the grasp (GearMesh: lost 0 of 24, slip 1.06 mm on average, 1.76 mm maximum) were measured;
  **not measured**: that the nut actually threads on the bolt when driven by an operator (teleoperation check pending), the grasp of the gear over hundreds of seeds,
  that a gear lowered in the closed fingers can then be seated (`gear_lowering` probe, 4 Dec. 2026: the write stays only for very high gears, the regrasp is chaotic, nothing was completed from a lowered start; decided not to correct, `docs/demos/demos.md`; 13 to 20 % of the seeds hold the gear too high and are recorded as invalid starts in the evaluations),
  the demonstrations and the success rates of the scripted generators, whether `success_hold_steps: 5` is reachable for the nut.
- The loss / crushing of the peg over hundreds of seeds for the settings of the sweep (the criterion that had fixed `finger_effort = 6`).
