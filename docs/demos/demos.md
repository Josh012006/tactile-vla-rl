# Demonstrations (SFT): collection, teleoperation, checks, conversion

The FORGE PegInsert demonstrations are **the same as expo-ft's**: `demos` is a link to `/network/scratch/m/monganj/expo-ft/demos`, so the existing
folders are read as they are, with the same layout:

| Folder | Content |
|---|---|
| `demos/isaaclab/ForgePegInsert_Robotiq_scripted` | clean scripted demonstrations |
| `demos/isaaclab/ForgePegInsert_Robotiq_noisy` | scripted demonstrations, 35 % of them with noise injection (clean labels) |
| `demos/isaaclab/ForgePegInsert_Robotiq_teleop` | teleoperated demonstrations |
| `demos/isaaclab/lerobot/expo_ft/forge_peg_insert_robotiq_*` | the same, in LeRobot format (what openpi reads for the SFT) |

An `ep_NNNN_seedS.npz` contains `exterior_image`, `wrist_image`, `joint_position`, `gripper_position`, `ft_force`, `peg_socket_offset`, `actions`
(7 absolute joint targets + gripper command), `prompt`, `seed`, and `tactile` (T, 2, 7, 4) and `gripper_effort` when the server had a robot with
taxels. To check what the existing demonstrations contain:
`python -c "import numpy as np; print(np.load('<file>.npz').files)"`.

The SFT reads these `.npz` files directly (touch included): `docs/algos/sft.md`.

## The other tasks: GearMesh and NutThread

The tools are the same for the three FORGE tasks: **the task is the server's YAML**, nothing is repeated per task. A task has its own folders, named `Forge<Task>_Robotiq_<kind>`
(`ForgeGearMesh_Robotiq_teleop`, `ForgeNutThread_Robotiq_teleop`, ...), and a demonstration carries the prompt of its task (`language_instruction` of the YAML): the SFT of a
run whose experiment has a `task` refuses demonstrations of another prompt (`docs/algos/sft.md`).

| What | Command |
|---|---|
| teleoperation server of a task | `sbatch jobs/job_teleop_server.sh --task gear_mesh` (or `nut_thread`, `peg_insert` by default; `ENV_CONFIG=<yaml>` for any other file), then the two commands it prints |
| teleoperation client | (procedure, window and controls: `docs/demos/teleop.md`) the same `teleop_client.py`: it reads the task from the server and writes in `demos/isaaclab/Forge<Task>_Robotiq_teleop` (`--out-dir` to change it); **Q / E turn the hand** about the vertical (`--yaw-rate-deg`, 1 degree per step, Ctrl x2, Shift x0.25), the nut has to be screwed on. Two guards, measured with `yaw_check.py` (December 2026): the commanded yaw never leads the one the hand reached by more than `--yaw-lead-deg` (3; the wrist stops at about 53 degrees counter-clockwise, Q, and the command used to wind up), and a turned hand has its horizontal position held (`--pos-lead-mm`, 3; the fingertip drifted 25-35 mm over 180 degrees). They need the server of this version (it sends the fingertip pose); the screen shows the commanded yaw, the one reached and FORGE's yaw (NutThread). Long-demo warning: the step counter turns orange and "-- long demo, try to be quicker" appears after 60 % of `--max-steps` (`SOFT_LIMIT_FRACTION`; `--soft-limit-steps` sets another threshold). The start-up prints the threshold ("long-demo warning: after N of the M steps"): if the warning shows earlier than that, the client copy on the PC is older than this version or was started with `--soft-limit-steps`. Loading bars (4 Dec. 2026): reloading the seed (Z) or going to the next one (R, or after a save) shows a bar with a percentage. The server does not report the progress of a reset, so that percentage is an ESTIMATE from the duration of the last 5 loads (never 100 % before the end). Saving (Enter) shows a bar of the REAL share of the demo sent (compressing, then MB sent, then "the cluster is writing the file"; the client only saves through the server). The bars are drawn while the work runs in a thread; the keys pressed meanwhile are not consumed. Mouse lock (4 Dec. 2026): the mouse is LOCKED at start-up (moving it does nothing, only the keys move the peg); **M** unlocks it and locks it again, and Tab stays the capture of the window. The client runs on your PC: copy the new file there |
| replay of a task's demonstrations | `ENV_CONFIG=configs/task/gear_mesh_forge.yaml sbatch --export=ALL jobs/job_demos.sh replay --demos-dir demos/isaaclab/ForgeGearMesh_Robotiq_teleop --save-videos` ; add `--save-trace` to record, step by step, the hand height, how the held object turns / slides in the fingers and the distance of the finger links to the top of the fixed object's base (`<demos-dir>/replay_traces/`, a summary in the report, a fourth line in the videos) |
| normalisation statistics of a task (pi0.5) | `python -m scripts.demos.compute_demo_norm_stats --demos-dir demos/isaaclab/ForgeGearMesh_Robotiq_teleop --output-dir assets/norm_stats/gear_mesh --asset-id pi05_teleop` |

**Start state of GearMesh: the grasp pin (4 Dec. 2026).** FORGE places the held gear straight in the hand and closes the fingers for 0.25 s with gravity off; the pads touch it one after the other and turn it about a horizontal axis, so the gear started an episode tilted by up to 25.6 degrees
(3 of 7 seeds above 7), and a gear tilted by several degrees does not go onto its shaft. `reset_grasp_pin: 99` in `gear_mesh_forge.yaml` puts the gear's orientation back at every iteration of the closing: the tilt at the start is at most 0.5 degrees (mean 0.22) on those 7 seeds (`jobs/job_demos.sh grasp_tilt`, details in
`docs/envs/isaaclab_env.md`). It changes the start state, so all the GearMesh data of an experiment (scripted, noisy and teleoperated demonstrations, evaluations) must be made with the same value: demonstrations recorded before it (tilted grasp) are not the same start state as the ones with it.
PegInsert (tilt at most 1.1 degrees) and NutThread (the nut tilts by up to 11 degrees, which the pin does not remove) keep 0, so their data are unchanged.

**GearMesh: a gear held too high in the fingers (4 Dec. 2026; measured; DECIDED: these starts are not corrected, they are recorded, see "Decision" below).** FORGE puts the gear 16.5 mm below the fingertip (`height / 2 * 1.1`) plus a random lowering of 0 to 3 mm (`held_asset_pos_noise`), then the pads
close and move it. Nothing checks where it ends. `grasp` = the gear's origin minus the fingertip, z, in mm (`grasp_offset_mm`, printed by the probes). A gear held too high lets the fingers meet the plate of the base before the gear is seated, and the task cannot go on.
- **Measured** with `jobs/job_demos.sh gear_clearance` (the first version of the probe, since replaced by `gear_lowering`; same reset, same seeds): seeds 1000-1099: `grasp` median -16.9, from -38.2 to -1.0; 13 of 100 are held less than 14.6 mm below the fingertip (ten between -11.5 and -13.1,
  two at about -14.5, one at -1.0). Seeds 2000-2063 of the teleoperation: the **50 demonstrations that were recorded have `grasp` from -15.2 to -24.1; 13 of the 14 seeds that were skipped (2011, 2012, 2013, 2018, 2021, 2024, 2033, 2040, 2043, 2047, 2048, 2054, 2061) have -14.5 or less
  in absolute value** (2011: -8.0, 2012: -11.7, 2013: -13.4, 2024: +0.3, 2061: -3.0); the 14th (2062) is held 45 mm low and tilted by 5.1 degrees, another problem (the operator's recollection: the gear was not even in the hand, probably lost while the fingers closed; a single seed, not a rule). So a gear held less than about 15 mm below the fingertip is too high; the limit is between 14.5 and 15.2.
- **What did not work.** The first version computed from the collision meshes whether the hand could reach the seated pose (clearance over the base and the two free gears): it said 81 of 100 starts were impossible, and 38 of the 50 demonstrations that succeeded, so its lateral part was wrong
  (hand yaw ignored, free gears and shaft); the part for the plate alone followed `-grasp - 17.5 mm`, but 17.5 mm is more than 2 mm too much (demos with -15.2 succeeded). It was removed. Its first lowering (the gear's pose written at the end of the reset) did not stay: of 45 gears lowered by more than 0.3 mm,
  30 were back within 0.1 mm of where the plain reset puts them, and the seven that needed 5 to 7 mm all ended at the same place.
- **The check now**: `grasp > -reset_gear_lower_below_mm` (15). Plain arithmetic, `src/envs/isaaclab/gear_lowering.py`, tests in `tests/test_gear_lowering.py`.
- **The lowering** (off by default): settings `reset_gear_lower_below_mm` (0 = off; 15), `reset_gear_lower_target_mm` (16.5, where a lowered gear ends below the fingertip), `reset_gear_lower_max_mm` (20: a start that needs more is left as it is and printed in the server log) and
  `reset_gear_lower_stage` (0 = the gear's pose is written at the end of the closing of the fingers, inside the reset pass; 1 = after the hold step that ends the whole reset, with one more hold step so that the cameras show it, only when a gear was moved).
  A gear held low enough is not touched: no write, no physics step added, so the seeds that were good keep their start state and their demonstrations stay valid.
  `DEMO_SERVER_SETS="--set reset_gear_lower_below_mm=15" sbatch --export=ALL jobs/job_demos.sh ...` (or the same `--set` on `jobs/env_server.sh`).
- **Measured (4 Dec. 2026, seeds 2011, 2012, 2013, 2061, `--trial` and `--below 15`, stages 0 and 1 alike):** the pose written into the closed fingers STAYS for the very high gears (2011: -8.0 -> -16.5, 2061: -3.0 -> -16.5; in the reset too, 8.5 and 13.5 mm moved) but is pushed back at the first
  physics step for the others: 2013 (-13.4) did not move (0.02 to 0.2 mm), 2012 (-11.7) ended at -13.3 to -13.7 instead of -16.5. The seven seeds of the first version that needed 5 to 7 mm stopped at the same depth (about 13.5 mm below the fingertip). Stage 0 and 1 give the same result: the pads push the
  gear back, the reset does not overwrite it. About 6 % of the seeds are very high (fixed by the write), about 10 % sit at -11.5 to -13.5 (not fixed by it).
- **The regrasp** (`reset_gear_regrasp_open_mm`, 0 = off; stage 0 only; measured below): for a gear that is too high the fingers of that environment open to W mm per finger (0.04 m = fully open), the gear is moved straight down, the fingers close again for 0.25 s, with gravity off and the controller and gains of the reset
  during all of it (`ForgeEnvJointPosPi05._regrasp_lower`), instead of writing the pose into the closed fingers. It adds physics steps, but only when a gear is too high: with num_envs = 1 (teleoperation, replay, collection, the probes) the good starts are untouched, with num_envs > 1 the other environments get those steps too.
  Not known: which width releases the gear (the Robotiq opens linearly to 0.04 m per finger; the hub's width is not in the repo), and whether the closing puts the gear back at the height it had before (the cran).
- **The probe** `sbatch jobs/job_demos.sh gear_lowering --task gear_mesh ...` (`scripts/demos/gear_lowering.py`, the top of the file explains the columns): without option, `grasp` and tilt per seed; `--below 15` resets every seed a second time with the lowering on and prints the lowering, the grasp after it and `moved`
  (the distance from where the plain reset put the gear: **0.000 mm for every seed that was not lowered**); `--stage 1` for the other moment; `--trial` writes the gear lower and steps the physics, printing the grasp after each step: STAYS, PUSHED BACK (the contacts return it) or ENDS ELSEWHERE.
  `--regrasp-open 8,16,24` tests the regrasp at those widths (mm per finger), one column each, and ends with the seeds that are STILL held less than 15 mm below the fingertip after the lowering, per column: the ones to leave out of the data.
  Done: `--seeds 2011,2012,2013,2061 --trial` and `--below 15` (above), then the regrasp.
- **Measured, the regrasp** (4 Dec. 2026, 26 seeds that were too high: the 13 skipped ones of 2000-2063 and 13 of 1000-1099, widths 24, 32 and 40 mm per finger, one reset per seed and width): widths 8 and 16 mm do not release the gear (same result as the write); from 24 mm on it does, and **where it ends is
  chaotic**: the same seed ends at -16.9, -29.1 and -6.5 mm at the three widths (2061), or -14.8, -26.0 and -42.0 (1013). Acceptable (between 15 and 24.1 mm below the fingertip, the range of the successful demonstrations): 19 of 26 at 24 mm, 14 at 32, 14 at 40; trying 24, then 32, then 40 fixes 23 of 26
  (1004, 1013 and 2054 stay, the gear ends above the fingertip). In 15 of the 47 acceptable cases the gear moved by 1.5 to 12 mm more than the vertical lowering explains (sideways or tilt, not measured). The good seeds that were checked (6 with the write, 3 with the regrasp, every width) did not move at all (0.000 mm).
  Not verified: that an episode can be completed from a start made this way (no replay and no teleoperation of a lowered start was done).
- **Decision (4 Dec. 2026): the starts that hold the gear too high are NOT corrected.** The write only works for very high gears, the regrasp creates new starts with side effects and no validation, a seed that is replaced by another cannot be done with several environments (one reset restarts all of them with one seed,
  `src/envs/isaaclab/forge_env.py` section 0; with K = 8 the chance that a whole round is valid is 17 to 33 %, with K = 100 it is practically nil), and 13 to 20 % of the starts is not a rate that changes a success rate over 500 episodes by much. So the settings above stay OFF (default), the code stays for experiments, and **the evaluations RECORD** for every episode where the gear was held at the start
  (`start_grasp_mm`) and whether that start is valid (`start_valid`: grasp at most -15 mm, `MIN_HELD_MM` in `src/envs/isaaclab/gear_lowering.py`). The headline success rate still counts every episode (the protocol is unchanged, the curves stay comparable); the result file also carries `n_invalid_starts` and the rate without them (`success_rate_valid_starts`), in case it is
  needed (`docs/eval/sft_eval.md` section 7). The number of invalid starts of the fixed 500 episodes is read without playing them: `sbatch jobs/job_demos.sh eval_starts --task gear_mesh --seed 42 --n-episodes 500 --envs-per-server 100` (`scripts/demos/eval_starts.py`; the starts are those of a fresh server of 100 environments on an L40S, N2 and N4 of `docs/envs/isaaclab_env.md`).
- **Not known**: whether the grasp is sane after a lowering of several millimetres (the pads hold the gear by its rim or its hub), and whether a lowered start can be completed.
  The keys are not in `gear_mesh_forge.yaml`: once they are, they are part of the frozen task dict, and the `eval_protocol.json` of the earlier evaluations need `"reset_gear_lower_below_mm": 0` (and the three others) to be accepted, as for `reset_grasp_pin`. The recording of the starts is not a setting and not part of the protocol: it only reads.

**Scripted and noisy demonstrations of a task** use the same `collect_waypoint_demos.py` with `--task` (`peg_insert` by default, `gear_mesh`, `nut_thread`); the job starts the server of that task
from the same flag: `sbatch jobs/job_demos.sh collect --task nut_thread --out demos/isaaclab/ForgeNutThread_Robotiq_scripted --num-episodes 50` (add `--noise-fraction 0.35 --action-noise-sigma 0.06` for the noisy set;
`--out` defaults to `demos/isaaclab/Forge<Task>`). The script asks the server which task it runs (`task_geometry`) and exits with the fix if it is not the one of `--task`.
- GearMesh: the PegInsert waypoints on the medium gear and its shaft, plus what the pilots of December 2026 (seeds 100 to 104) showed.
  The tip of the shaft is ~4 mm above the fixed asset's height (the fast descent stops above it). Above the tip, `insert` pushes at full speed within 0.4 mm of the axis and fades to nothing at 1.0 mm (`--insert-gate-mm`, `--insert-fade-mm`; a hard gate at 0.4 mm
  deadlocked pilot 3: 3 of 5 hovered at 0.4 to 0.65 mm, never pushed, never searched); once the gear is on the shaft (1 mm below the tip) it always pushes at full force. When it stalls (the gear is pressed, its goal is below it, and z goes down by less than `--stall-mm` over `--stall-steps` steps, the gear on the shaft or within `--stall-xy-mm` (1.0) of the axis for all of them; a gear that waits above the tip for the gate to open is not pressed, so it is not a stall) the hand *sweeps*: it turns by a small amount, in both directions, WITHOUT lifting, until the gear drops.
  A gear caught on its teeth only has to turn by at most half a tooth pitch to either side to find the gap, so the sweep starts small and grows: +`--sweep-grow-deg` (3), -3, +6, -6, +9, -9, +12, -12 (`--sweep-amplitude-deg` 12 at most, `sweep_schedule`), at `--sweep-deg-per-step` (1) degree per step, about the yaw of the stall. It ends as soon as the gear is `SWEEP_DROP_MM` (2) below where it stalled. The gear is held ~30 mm from the fingertip, so a turn of the hand about itself swings it sideways (the second pilot, 1.5 degrees per step and reversing, took it 5 to 20 mm off the axis): the fingertip is moved to cancel that swing (`swing_of_a_turn`, from the server's `peg_pose` and `fingertip_pose`), so the hand turns about the axis of the gear.
  Why not hops of 10 degrees alone (pilot 9): from one descent to the next the gear comes back to the same place of the teeth when the hop is close to a multiple of the pitch; seed 103 made 10 hops (+94 degrees) and stopped at 9 to 10 mm every time. Within `--retreat-zone-mm` (10) of the tip (a gear wedged on the entry of the shaft: only the x y error wedges it) the stall is a retreat instead: the gear is lifted back `--retreat-above-tip-mm` (1) above the tip, centred, pressed again, at most `--search-retries` (3) times.
  When a whole sweep does not free the gear, the hand does a *hop* (the fallback) and sweeps again:
  The lift goes back `--retreat-above-tip-mm` (1) above the tip when the stall is within `--retreat-zone-mm` of it, else `--hop-lift-mm` (3) above where it stopped (the lift aims 8 mm higher than that, the cap of `align`, and is dropped after `--hop-timeout-steps` (30) steps if it did not get there: the hand then presses again).
  Then the hand turns by `--hop-turn-deg` (10), the same way (counter-clockwise), at `--hop-deg-per-step` (2) per step, while `insert` keeps the gear on the axis; it goes down again; stalled again, it sweeps and hops again, at most `--search-hops` (10) times; then it keeps pressing. The gear is held ~30 mm from the fingertip, so a turn of the hand about itself swings it sideways (the second pilot, 1.5 degrees per step and reversing, took it 5 to 20 mm off the axis): the fingertip is moved to cancel that swing (`swing_of_a_turn`, from the
  With `--sweep-amplitude-deg 0` the sweep is off (the hop alone) and, with `--search-hops 0` too, the old search is used instead: the hand turns ONE way at `--search-deg-per-step` (0.6) WHILE PRESSING, up to `--search-max-deg` (180), and stops when the gear makes less than `--search-min-gain-mm` (1.0) of descent over `--search-window-steps` (50) steps (`search_progress`), then retreats above the tip (at most `--search-retries` (3) times) or hops.
  Why the old search was dropped as the first move: in pilot 8 it turned the hand while pressing for 50 steps; the force went from 9 to 17 N (seed 104, steps 64 to 88), the gear wedged, and the lift that followed could not free it (the pads slip at ~17 N: `nut_in_hand_dz` 1.5 to 2 mm against 0.4 in the successes).
  Pilots 10 and 11 (seeds 100 to 104, 2 of 5 each, reproducible to the digit): seeds 100 and 103 fall to z = 19.9 mm, 4 mm under the tip, and stay there (100 is then pushed 27 mm off the axis); 101 creeps down to 6.4 mm and runs out of steps; 102 and 104 pass with a sweep of 6 degrees or less. The retreat (same yaw, same press) changed nothing and cost 100 steps (`--search-retries 0` removes it). What the teeth really are is measured by `sbatch jobs/job_gear_geometry.sh` (`scripts/demos/gear_geometry.py`): tooth count and pitch of the three gears, the three shaft positions, and the yaw window in which the medium gear fits between the two free ones. First run (job 12039767): the three gears are modelled on their shafts in the base frame (centres x = 50.75, 20.25, -30.25 mm), each 25 mm tall (z 5 to 30), tip radii 11, 21 and 31 mm and a 5.00 mm bore; the teeth fill only the lowest 11 mm of each gear (z 5 to 15.94), so the medium gear's teeth meet the free gears' teeth about 11 mm above the seat (the ledge seen at 9 to 10 mm in pilot 9). The tip radii fit a module of 1 mm, i.e. 20, 40 and 60 teeth (pitches 18, 9 and 6 degrees; centre distances 30.5 and 50.5 mm = pitch radii plus 0.5 mm of backlash). The script printed 20, 58 and 120: it took the vertex mean for the axis (biased); it now uses the middle of the bounding box and takes the pitch from the autocorrelation of the profile.
  The index records `search_steps`, `search_range_deg`, `search_retreats`, `sweeps` (sweeps started), `search_hops`, `search_hops_lifted` (the hops whose lift got the gear to its height), `search_gave_up` and, for the diagnosis of the seeds that stall, how the gear sits in the fingers: `grasp_offset_mm` (held minus fingertip) and `held_tilt_deg`.
  Pilots: the first 1 of 5 (gear on the tip of the shaft with a 1 mm error, or half-way down against the other gears); the second 2 of 5 (seeds 102 and 104, 4 and 13 steps of search, yaw 5 and 7 degrees); the fourth 2 of 5 (seeds 102 and 104 again): seeds 100 and 103 stalled at z = 18.9 mm with 7 N, then
  drifted to xy = 2.2 to 2.5 mm and z = 20 to 22 mm; seed 101 stayed frozen at z = 15.1 mm, xy = 0.88 mm for 250 steps (hand force 0.2 to 0.4 N). The cause was the rule of the previous version that faded the push and slowed the turn to nothing as the gear left the axis by 1 mm, which a gear caught
  on the teeth cannot correct (14 degrees turned in 263 steps). The fifth (that rule, a cap of 60 degrees): 1 of 5 (seed 102 only; seed 104, which met the second and fourth pilots, failed). All four failures used the 60 degrees (the hand reached +60 degrees, then nothing changed for 140 steps).
  Seeds 100 and 103 were wedged at z = 19.1 to 19.5 mm, 0.4 to 0.95 mm off the axis, from step 40 to 50 on: 60 degrees of turning did not move z (the entry of the shaft, not the teeth). Seed 101 sank 0.04 mm per step during the whole turn (13.7 to 10.0 mm) and froze when the cap was reached; seed 104 stopped at 9.4 to 10.2 mm with 18 N.
  The progress rule and the retreat above answer these. The sixth: 3 of 5 (seeds 100, 102, 103; 100 and 103 each with one retreat, +46 and +50 degrees): seeds 101 and 104 stopped again at z = 10.2 mm (as in pilots 4 and 5, with 18 N, with a gentle push, with 0 to 62 degrees of turning), below the retreat zone.
  A stop that does not depend on the turn or the force looks like a hard stop, not the teeth: the hop above lifts only a little and turns in the air, and the grasp is logged to tell whether those seeds hold the gear differently. The seventh (the hop of the first version): 3 of 5, the same ones; seeds 101 and 104 each started 1 hop but the arm did not lift: 104 stayed frozen from step 108 to 300 (joints 2, 4 and 6 moved by 0.00002 rad; a lift of 3 mm per step is 5 mrad on joint 2), 101 rose by 2 mm in 100 steps and stopped 1 mm below the hop height (the test asked for 0.3 mm). Their grasp: the gear held 2.5 to 4.5 mm higher in the fingers than in the three successes (grasp z = -14.2 and -14.7 mm against -17.0 to -18.6), 101 tilted by 7.5 degrees (the others 0.2 to 1.8). Hence the strong lift and its timeout above. The eighth (the strong lift, still pressing first): 3 of 5, the same ones, 0 hops lifted. The ninth (the hop at the first stall): 2 of 5 (seeds 100 and 102, 2 and 1 hops); 101 and 104 spent 8 and 9 hops from step 124 on at z = 25 mm, 1 mm above the tip (the hop target is where the gear rests on the tip: the hops did not free it); 103 made 10 hops of 10 degrees at 9 to 14 mm. The sweep above is the answer; not run yet.
- NutThread: the same four waypoints, then a fifth, `turn`, that does what the E key does: the hand turns clockwise 1 degree per step (`--turn-deg-per-step`) with the same two guards as the client (the commanded yaw never leads the hand by more than `--turn-yaw-lead-deg`, 3),
  x y held by the offset, the fingertip's height held by the hand pose (`--turn-z-lead-mm`), a press of `--turn-press-mm` (1 mm per step) while z is above -`--turn-press-floor-mm` (6 mm). It starts once the nut is centred to `--turn-xy-mm` (0.5 mm) and below `--turn-z-mm` (1.5 mm):
  the first pilot (seeds 100 to 104) brought the nut to 0.2 to 0.4 mm of the axis in 20 steps but it stalled at z = 0.9 to 1.0 mm (7.4 to 8.5 N), above FORGE's 0.75 mm, so a start condition of 0.75 never opened `turn` (0 of 5). The episode ends 5 steps after FORGE's success (hand yaw below 0, after about 93 degrees).
  The index records `turned_deg` and `turn_steps`. Second pilot with these defaults: 5 of 5 (hand turned 96 to 121 degrees in 99 to 124 steps, final z 0.3 to 0.7 mm, max force 13 to 19 N, 103 to 115 s per demo).
  The 50-seed collection (seeds 1000 to 1049) failed on four seeds. 1003: the nut starts pressed on the bolt, the arm hardly answers (z = 11.2 mm and xy = 6.7 mm for 450 steps in `lift`; also in teleoperation): that seed is skipped, 1050 replaces it. 1020: the hand stopped at the turn limit (150 degrees, now `--turn-max-deg` 200)
  with the nut at z = 0.8 mm, above FORGE's 0.75. 1022: the nut went to the bottom (z = 0.8 mm) but stopped 1.8 mm off the axis, so `insert` waited for 0.5 mm for 390 steps and the hand never turned: `turn` now also starts when the nut is within `--turn-seated-xy-mm` (2.0) and below `--turn-seated-z-mm` (1.5).
  1044: the gripper guard discarded it after 3 steps (finger drift 1.08 mm against 1.0; `--gripper-tol-mm`); with 3 mm it ran 450 steps, the drift stayed at 1.08 mm (a settling, not a slip), and the nut stalled at xy = 0.98 mm, z = 1.02 mm:
  too far for the 0.5 mm rule and 0.02 mm above the first seated limit (1.0), which is now 1.5 (`--turn-seated-z-mm`).

Every physical value of the two YAMLs (grip, gains, episode length) is still unmeasured: see `docs/envs/isaaclab_env.md`, section 2.

**NutThread teleoperation, what was measured (December 2026, seed 100).** `yaw_check.py`: the hand follows Q / E at 1 degree per step, the nut turns with the hand without slipping, 180 degrees clockwise were reached without clipping, the counter-clockwise limit is about 53 degrees.
The first nut episode went down 6 mm while the hand turned and no key was pressed: the single damped IK solve moves the fingertip while it turns the hand (commanded z of -0.2 mm per step; 0.100 mm per degree turned in the air). `--ik-iterations N` (client, `yaw_check.py`)
solves again for what the first solve left (`refined_dq`, `src/envs/backend.py`) and cuts it to 0.042 mm per degree, no further: it stays at 1. The client holds the fingertip's height while the hand is turned (`--z-lead-mm`, 3 mm; W / S move what is held): 0.004 mm per degree in the air.
A scripted check (the operator's moves done by code, since deleted; the numbers are in the project handoff) gave two cases. Nut centred to 1 mm and pushed down at 2 mm per step: it stalls at a z offset of 0.78 mm, springs back to 1.05 mm when released, and 108 degrees of turn leave z unchanged.
Nut centred to 0.3 mm and pushed to the plane (three variants of the push, z held): the nut goes down 5.3 to 7.6 mm during the 108 degrees (0.05 to 0.3 mm per degree, far above the 0.0056 of a 2 mm thread: it is not the pitch that sets it), and FORGE's success (xy, z below 0.75 mm, hand yaw below 0)
is reached after about 93 degrees of turn (the start yaw) and kept to the end (15 to 16 steps in a row). The fingers meet the base of the bolt about 7.4 mm below the plane.
Demo protocol: centre the nut on the bolt (the screen shows xy, below 0.3 mm), S to the plane, hold, E for about 100 to 110 degrees until the episode ends (5 successful steps in a row); do not push below z = -7 mm.

## The server must be set up for these tools

One environment, an episode that ends after 5 consecutive "inserted" steps (the demonstration rule: the script stops recording at the same
step), gripper closed on the peg:

```bash
bash jobs/env_server.sh --set num_envs=1 --set success_hold_steps=5 --set gripper_can_open=false
```

The scripts check this at start-up (`scripts/demos/single_env.py`) and stop with the command to run if the server is set up differently. The jobs
below do it themselves.

## Commands

| What | Command |
|---|---|
| scripted demonstrations | `sbatch jobs/job_demos.sh collect --out demos/isaaclab/ForgePegInsert_Robotiq_scripted --num-episodes 50` |
| noisy demonstrations | `sbatch jobs/job_demos.sh collect --out demos/isaaclab/ForgePegInsert_Robotiq_noisy --num-episodes 50 --noise-fraction 0.35 --action-noise-sigma 0.06` |
| videos of the collection | add `--video-dir reports/demo_videos` (exterior, wrist, taxel panel, banner) |
| replay demonstrations, with videos | `sbatch jobs/job_demos.sh replay --demos-dir <folder> --save-videos --video-first 20 --video-dir reports/replay_videos --report reports/replay_report.json` |
| robot: images per phase and taxel video | `sbatch jobs/job_demos.sh robot_check --out reports/robot_check_tsf` |
| teleoperation | `sbatch jobs/job_teleop_server.sh --task peg_insert`, then the two commands it prints (tunnel, `teleop_client.py` on your PC); the whole procedure and the controls: `docs/demos/teleop.md` |
| LeRobot conversion | `python -m scripts.demos.convert_waypoint_demos_to_lerobot --demos-dir <folder> --output-dir demos/isaaclab/lerobot --repo-name expo_ft/<name>` (`.venv`, needs `lerobot`) |
| normalisation statistics | `python -m scripts.demos.compute_demo_norm_stats --demos-dir <folder> --output-dir assets/norm_stats/<task> --asset-id <model>_<set>`; every SFT uses the statistics of the demonstrations it is trained on (docs/algos/sft.md, section 2b), `--max-episodes 50`, no GPU, from the repository root. pi0.5 (16 steps): `--asset-id pi05_<set>` with `--demos-dir demos/isaaclab/Forge<Task>_Robotiq_<set>`. pi0-FAST (10 steps): add `--horizon 10 --droid-stats <the PolaRiS checkpoint's norm_stats.json>` and `--asset-id pi0_fast_<set>`. Check the pi0-FAST file before training: `python -m scripts.fast_roundtrip --demos-dir <folder> --stats assets/norm_stats/<task>:pi0_fast_<set>`. The files are committed (`assets/` is tracked); `peg_insert/pi05_noisy` and `peg_insert/pi0_fast_noisy` exist |
| analyses without a GPU | `scripts.demos.noise_effect`, `analyze_waypoint_failure`, `demo_z_bands` |

Without `--video-dir` and `--report`, `replay` writes its videos and its JSON report **inside the demonstration folder** (`<demos-dir>/replay_videos`,
`<demos-dir>/replay_report.json`): pass both when the folder is the one shared with expo-ft.

The videos, the teleoperation and `robot_check` display the tactile information: two 7×4 grids (left finger, right finger, row 0 = fingertip at the
bottom), colour scale 0 to 5 N, a verdict (both fingers, one finger, no contact), the maximum and the sum over the zones, the number of zones in
contact, the wrist force, the gripper effort. The drawing is defined once, in `src/eval/video_panels.py`.

## What changed compared with expo-ft

- The scripts talk to the new server (`VectorEnvClient`), not to the old `EnvClient`. `reset(seed)` is round 0 of that seed; every step is sent with
  `auto_reset=False`, so a finished episode is never restarted behind the script's back (the old code had to fetch the last observation before the
  reset).
- Server ops ported: `ik_joint_target` (FORGE's IK, for every environment), `finger_width`, `finger_distance`, `teleop_step` (IK + step in one round trip,
  for teleoperation through the tunnel) and `save_teleop_demo` (the server writes the file, through the `demos` link, and never writes outside the
  project).
- The server check (`num_envs`, `success_hold_steps`, `gripper_can_open`) comes from the server's spec, no longer from a client-side YAML.

## Not ported

`grasp_check`, `grip_check`, `grip_stats` (one-off calibration of the Robotiq grasp), `repro_check`, `reset_history` (replaced by
`tests/test_isaac_fidelity.py`), `smoke_test_env_server` (replaced by the tests), `analyze_peg_metrics` (reads the outputs of the old evaluation),
`capture_forge_cameras` (builds its own Isaac environment: the cameras are now defined in `src/envs/isaaclab/forge_env.py`) and the USD asset tools
(`robot_assets.py` is already in `src/envs/isaaclab`).

## To validate on the cluster

The ops that read the simulator (`ik_joint_target`, `finger_width`, `finger_distance`) can only be tested with Isaac: run
`sbatch jobs/job_demos.sh collect --out demos/isaaclab/test_collect --num-episodes 2 --video-dir reports/demo_videos` first. The expo-ft
demonstrations were recorded with the old server: a `replay` in the new environment measures whether the same seed gives the same start
(the "reset dev" column and the drift in mm).
