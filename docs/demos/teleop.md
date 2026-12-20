# Collecting demonstrations with the teleop client

How to record teleoperated demonstrations of a FORGE task (PegInsert, GearMesh, NutThread): start the server on the cluster, connect from your PC, drive the arm, save the demos.
The files and the folders they land in are described in `docs/demos/demos.md`; this page is the procedure and the controls. The source of truth for every option is the docstring and `--help` of
`scripts/demos/teleop_client.py`.

```
 your PC                                              the cluster (Mila)
 ┌────────────────────────────┐   ssh tunnel          ┌──────────────────────────────────────────┐
 │ teleop_client.py (pygame)  │◄────────────────────► │ env server (Isaac Lab, ONE environment)  │
 │ mouse + keyboard, 2 cameras│  localhost:8102       │ on an L40S node, started by              │
 │ and the taxel panel        │                       │ jobs/job_teleop_server.sh                │
 └────────────────────────────┘                       │ writes the demos in demos/... (scratch)  │
                                                      └──────────────────────────────────────────┘
```

The simulation runs on the cluster, the window and the inputs are on your PC. One round trip per control step: the client sends your move, the server turns it into joint targets (FORGE's IK), steps
the simulation and answers with the new observation. A demo is recorded in memory on the PC, and sent to the server when you save it: the server writes the `.npz` on the cluster.

## 1. One-time setup on your PC

The client is one self-contained file: it imports nothing from the repo.

```
py -m venv teleop-venv
teleop-venv\Scripts\activate
pip install numpy pygame websockets msgpack
```

(PowerShell shown; in WSL use `python3 -m venv` and `source teleop-venv/bin/activate`.) Copy `scripts/demos/teleop_client.py` to the PC. **Copy it again whenever it changes in the repo**: the client runs from
your copy, not from the repo, and an old copy keeps the old behaviour. An `ssh mila` entry must work from the PC (the tunnel below goes through it).

## 2. Start the server (cluster)

On the login node, in `~/projects/tactile-vla-rl`:

```
sbatch jobs/job_teleop_server.sh --task gear_mesh
```

`--task` is `peg_insert` (default), `gear_mesh` or `nut_thread`: it picks `configs/task/<task>_forge.yaml`. The job takes an L40S for 8 hours (`sbatch --time=03:00:00 ...` for less), and starts the env
server with the three settings teleoperation needs: `num_envs=1`, `success_hold_steps=5` (the episode ends 5 steps after FORGE's success, as in the scripted demos) and `gripper_can_open=false`.
Isaac takes a few minutes to start (the job waits up to 30 minutes). Read the job's log:

```
tail -f logs/slurm/teleop_server_<jobid>.out
```

When it prints `READY on <node>, port 8102, task YAML ...` it also prints the two commands of the next section, with the node filled in. If you start `jobs/env_server.sh` yourself, give it the three
settings above: the client checks them at start-up and refuses a server that has other values, saying what to restart it with.

## 3. Connect (PC)

Two terminals on the PC.

1. The tunnel, to leave open for the whole session (`<node>` is the node printed by the job, e.g. `cn-l042`):
   ```
   ssh -J mila -L 8102:localhost:8102 <node>
   ```
2. The client:
   ```
   python teleop_client.py --host localhost --port 8102 --seed 100
   ```
   - `--seed` is the reset seed of the first episode; the next one uses `seed + 1`, and so on (**B** goes back to `seed - 1`). The same seed always gives the same start state: use **another `--seed` for every session** so that two sessions do not
     record the same episodes twice.
   - `--scale 2` makes the window smaller (default 3: 1792 px wide with the taxel panel); `--no-tactile` removes the taxel panel.
   - The demos go to `demos/isaaclab/Forge<Task>_Robotiq_teleop` on the cluster (`--out-dir` to change it, `--out-dir ''` to record nothing). The whiteboard goes to `demos/isaaclab/Whiteboard_Robotiq_teleop`.
   - Whiteboard: start the server with `--task whiteboard_wipe` and read section 9 first: `--view table` is recommended.

At start-up the client connects, checks the server, and prints the task, its prompt, the geometry of the success rule, the network round trip, the directions of the mouse and, last, the line
`long-demo warning: after N of the M steps`. The window opens on the first episode.

## 4. The window

![The teleop window on GearMesh, seed 2051, step 64 of 300, before the window has captured the inputs](../assets/teleop/window_mouse_free.png)

*The window on GearMesh (seed 2051, step 64 of 300). Left: the exterior camera. Middle: the wrist camera, where the blue gear is held between the two Robotiq fingers
above its base. Right: the taxel panel (both fingers in contact, 2.50 N of hand force). Under the images, the offset of the gear to its goal: `xy` 0.08 mm (green: inside the success tolerance
in the horizontal plane) and `z` 14.8 mm (the gear is still 14.8 mm above its seat, so this is not a success yet). The status line reads `mouse FREE -- press Tab to take control`: the window has not
captured the inputs, and the `inputs` line says `mouse free, LOCKED`.*

| Where | What |
|---|---|
| left image | the exterior camera |
| middle image | the wrist camera (the mouse and the arrows refer to this one, `--view exterior` for the left one) |
| right column | the taxel panel: the two 7x4 grids of contact force, the verdict (BOTH FINGERS / ONE FINGER ONLY / NO CONTACT), the hand force |
| first line below | the offset of the object to its goal: `xy` (mm), `z` (mm), then `x`, `y` |
| status line | `seed S   step N/MAX` and the state (below) |
| next lines | your last move, the contact force, the hand yaw (command, reached, and FORGE's yaw on NutThread), the success hold counter, the latency, the inputs and the mouse state, the help |

States shown on the status line:

| Status | Meaning |
|---|---|
| `mouse FREE -- press Tab to take control` | the window has not captured the inputs: nothing moves. Press Tab |
| `mouse LOCKED, keys only -- M = steer with the mouse` | captured, mouse control off (the state after Tab at start-up): the keys move the object, the mouse does nothing |
| `your move (C = auto steps)` | captured, mouse control on, slow motion |
| `AUTO: steps counted continuously (C = stop)` | AUTO mode |
| `SUCCESS -- Enter = SAVE + next, Z = redo, R = skip, B = back` | FORGE's success rule held for 5 steps: the demo can be saved |
| `episode over -- Z = same seed, R = next, B = previous` | the step limit was reached without success |
| `SAVED` | the demo is on the cluster |

The status line turns orange after 60 % of the episode length (`--soft-limit-steps` to change it; 90 of 150 steps for PegInsert, 180 of 300 for GearMesh, 270 of 450 for NutThread), with
`-- long demo, try to be quicker`: a shorter demo is closer to the scripted ones. It is only a warning, the episode goes on to its limit.

## 5. Controls

**First press Tab, then M.** Two separate switches:

- **Tab captures / releases the window.** Without it nothing moves, not even the keys. Captured, the mouse pointer is hidden and held in the window. Press Tab again to get your pointer back (to
  switch window, for example).
- **M locks / unlocks the mouse control.** The mouse is **locked at start-up**: moving it does nothing, only the keys move the object, so a mouse bump cannot move the arm. Press **M** to let the mouse
  steer, press **M** again to lock it again. Whichever way the mouse is set, Tab and the keys behave the same; the status line and the `inputs` line show `mouse CAPTURED, ON` or `LOCKED`.

| Input | Action |
|---|---|
| mouse (unlocked) | moves the object in the horizontal plane, as seen in the wrist image: mouse up = towards the top of the image, right = towards its right. No button to hold; the pixels travelled between two steps are added up and sent as one move |
| arrow keys | the same directions (`--key-xy-mm`, 2 mm per step, repeated while the key is down); they add up with the mouse |
| W / S | the object up / down (`--z-rate-mm`, 4 mm per step) |
| Q / E | turn the hand about the vertical, 1 degree per step while the key is down (Q counter-clockwise seen from above, E clockwise). For NutThread (the nut has to be screwed on); never needed on the other tasks. The directions of the mouse and the arrows turn with the hand |
| Shift | fine mode, x 0.25 (the last millimetres) |
| Ctrl | fast mode, x 2.5 (the yaw keys x 2) |
| Space | one step with no move (let the arm settle) |
| C | AUTO mode on / off |
| M | mouse control on / off (locked at start-up) |
| Tab | capture / release the window |
| Enter | after a SUCCESS: save the demo on the cluster, then load the next seed |
| Z | the same seed again: the current episode is discarded, you retry the same start state |
| R | the next seed (`seed + 1`): the current episode is discarded |
| B | the previous seed (`seed - 1`, never below 0): the current episode is discarded. Use it to come back to a seed you skipped. A seed that was already saved is not detected: saving it again writes one more file (`ep_NNNN_seedS.npz`, the numbering continues) |
| Esc | quit |

**Slow motion (default).** The simulation only advances when you give an input (a mouse move, a key, Space): one step is always 1/15 s of simulated time, however long it takes on the wall clock (a step
takes 0.3 to 0.4 s through the tunnel). You can stop and look at no cost, and what is recorded is at the policy's 15 Hz, in the same format as the scripted demos. **AUTO mode (C)** steps the simulation
at every loop even without input: use it to let the 5 success steps pass once the object is in place (or press Space 5 times). `--continuous` starts in AUTO mode.

**Directions.** If a direction is wrong for your window, `--flip-x`, `--flip-y` or `--rotate-deg` fix it; the directions are printed at every reset. Three views: `--view wrist` (default) makes the mouse and the arrows follow the
wrist image, which turns with the hand; `--view exterior` makes them follow the exterior (base) camera, whose directions never change but which looks at the table obliquely, so a stroke along the board's edge mixes
two of the table's axes; `--view table` makes them follow the table seen from straight above, as if the camera looked down along the vertical: the directions are the table's own axes (the env x / y axes, which are the
board's edges), they never change, and an arrow key moves along one axis only. In `table`, up on the screen is the way the exterior camera looks (towards the robot base for the default camera, env -x) and right is env +y; `--flip-x`, `--flip-y` and
`--rotate-deg` still apply. Only the horizontal moves depend on the view: W / S (up / down) and Q / E (turn about the vertical) are in the fixed frame of the world in all three. The HUD names the view and its directions.

**Step sizes.** `--xy-gain-mm` (mouse, mm per pixel), `--key-xy-mm` (arrows, mm per step), `--z-rate-mm` (W / S), `--max-xy-mm` and `--max-z-mm` (caps per step), `--max-joint-step` (safety, rad per step) and, on the
whiteboard, `--descend-mm` (the descent to the board). `--speed S` multiplies every one of them that you do not give yourself (3 on the whiteboard, 1 on the other tasks); a size given by hand is used as it is. The yaw
rate (`--yaw-rate-deg`) is not scaled. The sizes in use are printed at start-up.

**NutThread.** The hand has to turn about 93 degrees clockwise (E) for FORGE's success; the wrist stops at about 53 degrees counter-clockwise (Q), and the hand yaw line turns red from 45. The client holds the
hand's horizontal position and the fingertip's height while it turns (`--pos-lead-mm`, `--z-lead-mm`, 3 mm), so the nut does not drift or sink with no key pressed; W / S still move what is held. Measurements:
`docs/demos/demos.md`, "NutThread teleoperation".

## 6. One demo, start to end

1. The window shows the start state of the seed. Press **Tab**, then **M** if you want the mouse.
2. Bring the object to its goal. Look at the `xy` and `z` offsets under the left image and at the taxel panel; go slowly at the end (Shift).
3. When FORGE's success rule is met, the `success hold` counter counts to 5 (AUTO mode, or Space, to let the steps pass). Then the status shows `SUCCESS`.

   ![The window at the SUCCESS state: the gear is seated, success hold 5/5](../assets/teleop/window_success.png)

   *The same episode at step 81: the gear is seated (`xy` 0.96 mm, `z` -0.8 mm), `success hold` is at 5/5 and the status line is green: `SUCCESS -- Enter = SAVE + next, Z = redo, R = skip, B = back`.
   The taxel panel shows the grip on the gear (both fingers, 29.83 N of hand force). The inputs line now reads `mouse CAPTURED, LOCKED`: the window holds the inputs and the mouse control is still off.*
4. **Enter** saves. A **loading bar** covers the window while the demo is compressed and sent (the percentage is the real share of the message sent, then "the cluster is writing the file"), then another
   while the next seed loads (that percentage is an estimate from the previous loads: the server does not report the progress of a reset, so it waits at 99 % if this load is slower). The window
   does not react during these waits; the keys you press are handled afterwards.

   ![The loading bar while the demo is sent to the cluster](../assets/teleop/window_saving.png)

   *The window after Enter: the image is dimmed and a bar covers it, `Saving the demo of seed 2051 ...`, at 46 % (4.2 of 9.1 MB sent).*
5. If you are not happy with an episode: **Z** (same start state), **R** (next seed) or **B** (previous seed). Nothing is written until you press Enter: failed episodes and the ones you skip are not saved.

The server writes `ep_NNNN_seedS.npz` and a line of `index.jsonl` per saved demo. The numbering continues after the files already in the folder, so you can quit and come back (with another `--seed`).
The `.npz` keys are those of the scripted demos plus the taxels (`docs/demos/demos.md`).

## 7. After the session

Press **Esc** in the window (the client prints its latency summary), close the tunnel, and **cancel the job** so it does not hold the GPU for the rest of its 8 hours:

```
scancel <jobid>
```

Check the new demos on the cluster (`demos/isaaclab/Forge<Task>_Robotiq_teleop`), then replay them (`docs/demos/demos.md`, "replay demonstrations").

## 8. When something goes wrong

| What you see | What to do |
|---|---|
| `the env server is not set up for teleoperation` | restart the server with the three settings it names (`jobs/job_teleop_server.sh` does it) |
| `unknown debug kind` / the server is an old version | pull the repo on the cluster and restart the server |
| the window opens but nothing moves | the status line says `mouse FREE`: press Tab. With `mouse LOCKED`, the keys work and the mouse does not: press M |
| the mouse does nothing after Tab | by design, it is locked at start-up: press M |
| the mouse moves the object the wrong way | `--flip-x`, `--flip-y`, `--rotate-deg` |
| `connection lost, reconnecting ...` | the client reconnects once and tries the save again. If the tunnel or the job is gone, restart them |
| `NOT saved on the cluster -- a copy is in teleop_unsaved_seedN_<time>.npz` | the demo was kept next to the client; Enter tries again, and if the server is gone, copy the file to the cluster by hand (`scp`) into the demos folder |
| `JOINT CLIP` on the move line | a joint target was clipped by the safety limit (`--max-joint-step`): the arm did not do the whole move; move more slowly |
| `WRIST NEAR ITS LIMIT` (NutThread) | the hand is turned about 45 degrees counter-clockwise: turn back with E |
| the long-demo warning shows too early | your copy of the client is older than the repo's, or you passed `--soft-limit-steps`: check the `long-demo warning: after N of the M steps` line printed at start-up |
| the window is too big for the screen | `--scale 2` (and `--no-tactile`) |

## 9. Whiteboard wipe

Task `whiteboard_wipe` (the eraser is held by the closed gripper; the success is 95 % of the writing erased; a demo is kept from the same share, `--min-erased`). Server: `sbatch --time=03:00:00 jobs/job_teleop_server.sh --task whiteboard_wipe`
(it sets `success_hold_steps=1`; the client refuses another value). Recommended client command:

```
python teleop_client.py --host localhost --port 8102 --seed 100 --view table
```

- **Use `--view table`.** By default the mouse and the arrows follow the wrist image, so their directions depend on how the hand is turned: after a turn with Q / E, "left" is no longer the same
  direction on the board. `--view exterior` fixes that, but the exterior camera is not in the plane of the board (it looks at it obliquely), so its "up" and "right" are mixtures of the board's two axes: a stroke along the board's
  edge needs both arrow keys. With `--view table` the controls are those of a camera looking straight down at the board: an arrow key moves along one axis of the board only (up = env -x, towards the robot base, right = env +y),
  for the whole episode, whatever the hand does. W / S and Q / E are in the fixed frame in all views, so they do not change. The wrist view was not measured as the cause of any case where the eraser left
  the board (a stroke that is too fast is another candidate, see below).
- **The pressure is automatic.** W / S do nothing: the eraser goes down by itself (`--descend-mm`) until it touches, then a force loop keeps `--target-force` (5 N). Press C for AUTO steps. `--no-press-assist` gives W / S back.
- **Speed.** The step sizes are tripled by default (`--speed 3`): mouse 0.3 mm per pixel, arrows 6 mm per step, at most 30 mm in xy, descent 12 mm per step. A fast stroke can lift the eraser, because the arm follows with a lag and the
  force loop reacts slowly: if it leaves the board, lower it (`--speed 2`, or `--key-xy-mm 4`), or hold Shift (x 0.25). If the contact force peaks when the eraser arrives, lower `--descend-mm`.
- **Finishing.** F ends the episode when you judge the board clean (kept when at least `--min-erased` is erased); a clean board or the step limit (450) also ends it. The HUD shows the share erased, the force and the position.
  The window turns orange after 85 % of the steps.
- **Format.** The demos are saved like the scripted ones (`ep_NNNN_seedS.npz`, `index.jsonl`), with the eraser position, the normal force and the erased fraction of every step.
