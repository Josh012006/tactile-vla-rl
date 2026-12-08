"""Scripted ("waypoint") demonstrations for the FORGE tasks (--task peg_insert | gear_mesh | nut_thread), recorded through the env server.

Runs in .venv (client side), AFTER the env server of THE SAME TASK is up (ENV_CONFIG=configs/task/<task>_forge.yaml bash jobs/env_server.sh --set num_envs=1
--set success_hold_steps=5 --set gripper_can_open=false: the script checks the settings and the task and exits with the fix otherwise, see single_env.py;
jobs/job_demos.sh does it all from --task). It drives the SAME
server as the policy does, so every demo is recorded with exactly the observations and the
actions pi05_droid_jointpos sees / produces at evaluation time:

    observation : exterior image, wrist image, 7 joint angles, gripper, (+ force, offset for logs)
    action      : 7 ABSOLUTE joint targets (rad) + gripper command (1 = closed, peg held)

How a demo is generated
-----------------------
The peg is already in the gripper at reset. The only thing to do is bring the peg over the hole
and push it down. We reason about the PEG, not the fingertip, using FORGE's own ground truth:

    offset = (peg base position) - (position of the peg base once fully inserted)      [x, y, z]

(`extra/peg_socket_offset` in the observation). offset = (0, 0, 0) means "inserted". The hole is
`hole_depth` (25 mm) deep, so offset z = 0.025 means "peg base at the top edge of the hole".

Four waypoints, expressed as target offsets, visited in order:

    1. lift    : go straight up until the peg base is `HOVER_MARGIN` above the hole top
                 (no sideways motion, so the peg cannot catch on the rim)
    2. align   : at that height, move sideways until x, y offsets are ~0 (peg exactly above the hole)
    3. descend : go straight down FAST to DESCEND_STOP above the hole's top edge, x, y kept tight; it hands
                 over to `insert` only once the xy error is below DESCEND_HANDOFF_XY (otherwise it waits
                 there and corrects), so the peg never reaches the rim off-centre
    4. insert  : go down SLOWLY inside the hole, still correcting x, y every step, pressing slightly past the
                 final depth so the peg bottoms out

What changes with the task (--task, default peg_insert). The object in the gripper and the fixed one are different, the logic is the same:

    peg_insert              the four waypoints above. `hole_depth` is the height of the fixed asset the server reports (the socket): offset z = hole_depth is a held object
                            just above it. The success test is FORGE's: xy < 2.5 mm and z below height x success_threshold.
    gear_mesh               the same, with three changes found by the first pilots on seeds 100 to 104: the top of the shaft is ~4 mm above the fixed asset's
                            height (GEAR_RIM_EXTRA_MM: the fast descent stops above it); above the shaft `insert` pushes at full speed within 0.4 mm of the axis, fading to nothing at 1.0 mm (a hard gate
                            deadlocked pilot 3), else it keeps its height and centres, and on the shaft it always pushes at full force; and when `insert` stalls (z down by less than --stall-mm over
                            --stall-steps steps, the gear on the shaft or centred) the hand turns ONE way about the vertical, at a constant speed (--search-deg-per-step, up to --search-max-deg in total,
                            never back) while it keeps pressing, until the gear goes down: the teeth of the gear are not always in line with the two others and the offset does not tell the yaw.
                            The gear is held ~30 mm from the fingertip, so the fingertip is moved to cancel the sideways swing of the turn: the hand turns about the axis of the gear.
                            The index records `search_steps` and `search_range_deg`.
    nut_thread              the same four waypoints bring the nut onto the bolt (centred to --turn-xy-mm, pressed down to --turn-z-mm: the first pilot stalled the nut at
                            0.9 to 1.0 mm, just above FORGE's 0.75 mm threshold), then a fifth one, `turn`, which is what the teleoperator does with the E key: the hand turns clockwise
                            --turn-deg-per-step per step about the vertical (the same quaternion arithmetic as teleop_client.py: the commanded yaw never leads the
                            yaw reached by more than --turn-yaw-lead-deg), x y are held by the offset, the fingertip's HEIGHT is held by the hand pose
                            (a single IK solve pushes a turning hand down by 0.1 mm per degree: scripts/demos/yaw_check.py) with a light press of
                            --turn-press-mm per step as long as z is above -turn-press-floor-mm (the pads of the hand touch the base of the bolt at about -7 mm).
                            FORGE's success needs the hand yaw below 0 as well (it starts near +93 degrees): the server's `inserted` flag says it, the
                            episode ends 5 steps after it. The nut sinks 5 to 7 mm during the turn, as in teleoperation (docs/demos/demos.md, "NutThread teleoperation").

GearMesh, when the gear does not go down on the teeth (`YawRock`, with --pitch-deg 9). The hand turns the gear BACK AND FORTH about the yaw it had when it stalled (the anchor), in both directions, by an angle
that is MEASURED on the gear (not by a nominal window): leg 1 goes to +1.5 deg (counter-clockwise, the left), leg 2 to -1.5, then +9, -9, +18, -18, +27, -27
(--rock-amplitudes-deg: the neighbouring windows are 9 deg apart; +/-27 = --rock-max-ccw-deg / --rock-max-cw-deg, the same on both sides, both also limited by what the wrist has left, --rock-wrist-deg; --rock-legacy = the old +1.5, -1.5, +3, -3 ... up to --rock-max-deg), so the
three neighbouring windows on each side are visited in about 195 deg of travel (the old one: 256 deg for +/-13.5), while the hand keeps pressing. A gear that stalls ABOVE the shaft (on its tip) is not rocked: it is lifted, aligned and lowered again
(--rock-on-tip: rocked all the same). A leg ends when it reaches its target, or when the gear stops turning (teeth against teeth: blocked), and then the hand turns the OTHER way at once, to a target at least as
far on the other side (the amplitude only ever grows, a blocked leg does not shorten the next one: the excursion reached on each side is logged). The commanded yaw is brought back to the hand's real yaw at every
blocked leg, so the hand does not have to unwind before it reverses. It goes slowly over a window (the gear needs time to drop) and fast between two windows. Once the whole schedule was done without success the gear is
lifted above the tip and aligned again (as before), then another round. The index records `stall_log` (where each stall was), `rock_caps_cw_ccw_deg`, `rock_legs`, `rock_blocked_legs`, `rock_reach_cw_deg`, `rock_reach_ccw_deg`, `rock_rounds` and `rock_log` (every leg: from -> to, target, why it ended).

Speed of the phases. Each waypoint caps the peg move per control step. The arm only follows a fraction of
each commanded change (~36% with the 400 / 60 PD gains of the YAML), so the real speed is about cap x 0.36 and,
more importantly for SFT, the joint-target offsets the policy must learn (target - measured angle) scale with
the cap. The first version had lift z 5 mm, align xy 5 / z 3 mm, no `descend` phase (`insert`, 1.5 mm in z,
covered the whole descent): ~70% of the frames were slow, tiny offsets. Defaults are now faster (see the
--*-max-* flags). Reproduce the first version approximately with:
    --lift-max-z-mm 5 --align-max-xy-mm 5 --align-max-z-mm 3 --descend-max-z-mm 1.5 --descend-max-xy-mm 0.5

Gripper: closed on the peg for the WHOLE episode, in every demo. Three layers keep it that way:
  - the server must run with `gripper_can_open: false` (checked at start-up): the server then ignores
    the gripper channel of every action and FORGE keeps its finger target at 0 (closed);
  - the gripper label is the constant 1.0 (closed) in every frame;
  - the finger position is checked at every step: if it moves more than GRIPPER_TOL from its
    value at reset (peg slipped, fingers opened), the attempt is discarded. The check reads the
    finger width in metres through the server's `finger_width` debug op, because the gripper
    OBSERVATION is converted by the server to the model's convention (`gripper_obs` in the task YAML)
    and is no longer a width in metres.

Each control step (15 Hz): waypoint -> desired peg translation (capped per step) -> the server
turns it into 7 joint targets with FORGE's own damped-least-squares IK -> `step`.
The label of a frame is the joint-target vector that was actually sent. No relabelling is ever
needed, and the arm tracks it with the same PD controller the policy will use.

Diagnosis tools (added after the first runs, where `align` never finished)
--------------------------------------------------------------------------
  --video-dir DIR     write one mp4 per attempt (exterior | wrist, with step / waypoint / offset
                      printed under the images) for successes AND failures
  --lift-max-z-mm, --align-max-xy-mm, --align-max-z-mm, --descend-max-xy-mm, --descend-max-z-mm,
  --insert-max-xy-mm, --insert-max-z-mm
                      per-step caps (mm) of each phase, see "Speed of the phases"; the number of steps where a
                      joint target had to be clipped to MAX_JOINT_STEP is printed / stored as `clipped_steps`
                      (if it is not ~0 the caps are too high: the direction of the move gets distorted)
  --noise-mm, --hover-jitter-mm, --speed-jitter
                      variety between demos (all 0 = every demo from the same start follows the same path);
                      the values drawn are written to index.jsonl. The start states already differ from
                      one seed to the next. How many demos: --num-episodes (kept) / --max-attempts.
                      (--noise-mm jitters the desired move and the label contains it: that is NOT the noise
                      injection below, whose labels stay clean.)
  --align-tol-mm X    xy error (mm) under which `align` is considered done (default 0.2). Raising it
                      lets the descent start, to see what the peg does at the hole
  --probe             collect nothing: measure how the arm answers to tiny joint commands, to find
                      the dead zone seen at the end of the failed attempts (see run_probe)

Noise injection (arXiv 2507.09061, "Practice 2" / Algorithm 2) -- off by default
---------------------------------------------------------------------------------
A share --noise-fraction of the kept demos is recorded with noise on the arm: the joint targets SENT to the
simulation are  label + sigma * z  (z uniform in the 7-d unit ball), but the saved `actions` stay the CLEAN label,
i.e. what the expert would command from the state it actually reached. The policy therefore sees perturbed
states and learns the expert's reaction to them (recovery), and the noise never enters a label. The gripper is
never noised. --noise-fraction 0 (default) = exactly the previous behaviour, same files, same index.jsonl.
(In the paper alpha is the share of CLEAN trajectories; here it is the share of NOISY ones.) Which demos are
noisy is decided per demo, not per step; clean and noisy demos are interleaved, so the first N files of a
folder keep the mix (the SFT conversion takes the first --max-episodes files).

  --noise-mode burst  (default) --noise-bursts bursts of --noise-burst-len steps, first one starting at a random
                      step in [1, --noise-start-max]; the rest of the demo is clean, so the frames after a
                      burst show the expert recovering with an exact label
  --noise-mode white  noise at every step (what the paper does for a policy that predicts ONE action). With
                      chunks the label of a frame (the next 16 actions) is hard to keep consistent: prefer small sigma
  --action-noise-sigma  radius of the noise (rad per step, all 7 joints). Default 0.01 (burst) / 0.003 (white).
                      The arm follows ~36% of a command per step, so this moves the peg by a few mm: calibrate it
                      with a pilot (peak_xy_lift_align_mm and the success rate in the summary / index.jsonl)
  --noise-insert-scale  noise multiplier in `descend` / `insert` (default 0: noise only in `lift` / `align`, never
                      near or in the hole); 1 = noise during the whole demo
  --noise-off-xy-mm   no noise in `align` once the xy error is below this (default 0 = off). Useful with white
                      noise: the 0.2 mm align tolerance otherwise fights the noise and `align` lasts much longer

A noisy demo is saved as ep_NNNN_seedS_noisy.npz with two extra arrays, `noise` (T, 7) = what was added to the
label (after the MAX_JOINT_STEP clip) and `noisy`; clean demos get a zero `noise` array. The conversion and
norm-stats scripts read only the usual arrays, so they work on these folders unchanged. replay_demos.py replays
the clean labels, so it does not reproduce the noise. Use a separate --out folder for a noisy dataset.

Usage (server of the task already running, started as above):
    python -m scripts.demos.collect_waypoint_demos --task peg_insert --out demos/isaaclab/ForgePegInsert_Robotiq_scripted --num-episodes 50
    # with noise: 35% of the 50 demos get a 4-step burst
    python -m scripts.demos.collect_waypoint_demos --task peg_insert --out demos/isaaclab/ForgePegInsert_Robotiq_noisy --num-episodes 50 --noise-fraction 0.35
    # the other tasks: the same flags (--out defaults to demos/isaaclab/Forge<Task>)
    python -m scripts.demos.collect_waypoint_demos --task gear_mesh --out demos/isaaclab/ForgeGearMesh_Robotiq_scripted --num-episodes 50
    python -m scripts.demos.collect_waypoint_demos --task nut_thread --out demos/isaaclab/ForgeNutThread_Robotiq_scripted --num-episodes 50
    # or all at once, server included (its task YAML follows --task), in a Slurm job:
    sbatch jobs/job_demos.sh collect --task nut_thread --out demos/isaaclab/ForgeNutThread_Robotiq_scripted --num-episodes 50
"""
import argparse
import copy
import json
import time
from pathlib import Path
from typing import Callable, NamedTuple

import numpy as np

from scripts.demos.gear_geometry import wrap_deg, yaw_deg                  # yaw of a quaternion, an angle brought to one period (the probe's own helpers)
from scripts.demos.single_env import SingleEnv
from scripts.demos.yaw_check import quat_conj, quat_mul, rotation_since, yaw_quat    # the quaternion arithmetic of teleop_client.py, checked by yaw_check
from src.envs.task_geometry import TASKS

# ---- Waypoint parameters (metres unless stated) -----------------------------------------------
HOVER_MARGIN = 0.010      # peg base is kept this far above the hole's top edge before going in
INSERT_PUSH = 0.002       # aim this far BELOW the final depth: presses the peg to the bottom
ALIGN_TOL_MM = 0.2        # default of --align-tol-mm: "centred over the hole" = xy error below 0.2 mm
DESCEND_STOP = 0.002      # the fast descent ends this far above the hole's top edge
DESCEND_HANDOFF_XY = 0.001  # ... and only if the peg is within 1 mm (xy) of the hole axis
MAX_JOINT_STEP = 0.05     # safety: never command a joint more than this (rad) from its measured angle
GRIPPER_CLOSED = 1.0      # 0 = open, 1 = closed (DROID convention); the peg stays held all episode
GRIPPER_TOL = 0.001       # finger position may drift at most 1 mm from its value at reset
HOLD_AFTER_SUCCESS = 5    # keep recording this many steps once inserted, then stop the episode
MIN_HOVER_MARGIN = 0.004  # smallest hover height above the hole's top edge, whatever the jitter
BANNER_H = 32             # height (px) of the text strip under the video frames (448 + 32 = 480: a multiple of 16, no resize)
NOISE_STREAM = 0x4E015E   # second entry of the per-attempt noise seed [seed, NOISE_STREAM]: own stream, never touches `rng`
NOISE_PHASES = ("lift", "align")   # the only phases with full noise (the others get --noise-insert-scale)
SIGMA_DEFAULT = {"burst": 0.01, "white": 0.003}   # rad, see --action-noise-sigma

# NutThread, phase `turn` (defaults of the --turn-* flags; measured by teleoperation on seed 100, docs/demos/demos.md)
TURN_XY_MM = 0.5          # the nut is centred on the bolt to this (mm) and ...
TURN_Z_MM = 1.5           # ... pressed down to this offset z (mm) before the hand starts to turn. FORGE's threshold is 0.75, but the first pilot (seeds 100 to 104) stalled the nut at 0.9 to 1.0 mm
                          # whatever the push (8 N): the nut goes down the last millimetres while it turns, as in teleoperation
TURN_DEG_PER_STEP = 1.0   # at 3 degrees per step the wrist turned only 1.1 degrees per step (yaw_check); at 1 it follows with a lag of ~2 degrees
TURN_YAW_LEAD_DEG = 3.0   # the commanded yaw never leads the yaw the hand reached by more than this (the wrist has a limit: no wind-up)
TURN_MAX_DEG = 200.0      # never command more than this clockwise: FORGE's window is ~93 to ~218 degrees, success ends the episode long before. 150 was too short for seed 1020 of the scripted NutThread demos: the hand
                          # stopped at 152 degrees with the nut at z = 0.8 mm (FORGE asks for 0.75), after it had still gone down from 1.4 mm during the turn
TURN_SEATED_XY_MM, TURN_SEATED_Z_MM = 2.0, 1.5   # the nut is also seated when it is this close to the bottom (z, mm) and this close to the axis (xy, mm; FORGE's success asks xy < 2.5): `turn` starts, whatever the x y error.
                          # Seed 1022: the nut went to the bottom (z = 0.8 mm) but stopped 1.8 mm off the axis, which the hand cannot correct; `insert` waited for 0.5 mm for 390 steps and the hand never turned.
                          # Seed 1044: the same, at xy = 0.98 mm and z = 1.02 mm (a first limit of 1.0 mm missed it by 0.02 mm), hence 1.5 like --turn-z-mm
TURN_Z_LEAD_MM = 3.0      # largest correction (mm) of the fingertip height per step while turning
TURN_PRESS_MM = 1.0       # press (mm per step) on the nut while turning ...
TURN_PRESS_FLOOR_MM = 6.0 # ... only while the offset z is above -this (the pads touch the base of the bolt at about -7.4 mm)
# GearMesh, phase `insert`. The first pilot (seeds 100 to 104): 1 of 5 meshed; the gear stopped on the tip of the shaft with a 1 mm error (z = 23.9 mm, 3 seeds), or half-way down with the teeth against
# the other gears (z = 12.7 and 9.5 mm). So: (1) the shaft's tip is ~4 mm above the fixed asset's height, the fast descent must stop above it; (2) the insertion waits until the gear is centred
# before it enters the shaft; (3) once it is on the shaft and stalls, the hand turns ONE way, at a constant speed, while it keeps pressing down at full force: the operator's way of letting the teeth
# slide into each other. The fourth pilot (3 of 5 failed) showed what a gate on the x y error does there: the push faded out and the turn slowed down as soon as the gear was 1 mm off the axis, which a
# gear caught on the teeth cannot correct, so the hand neither pressed (0.2 to 0.4 N) nor turned (14 degrees in 263 steps; one gear frozen for 250 steps at 15 mm).
GEAR_RIM_EXTRA_MM = 4.0   # the gear touched the shaft at z = 23.8 to 23.9 mm for a fixed asset 20 mm high
GEAR_INSERT_GATE_MM = 0.4 # above the shaft's tip: full downward push while the gear is closer to the shaft than this (mm) ...
GEAR_INSERT_FADE_MM = 1.0 # ... the push fades linearly to nothing at this distance (mm). A hard gate at 0.4 mm deadlocked pilot 3: the gear hovered at 0.4 to 0.65 mm of the axis (the arm's steady-state error), so it was never pushed
                          # and the search never started (3 of 5 failed, none turned).
GEAR_ON_SHAFT_MM = 1.0    # the gear is on the shaft once it is this far (mm) below the shaft's tip: from there the shaft holds it, the gate no longer applies and the push is always full
GEAR_STALL_XY_MM = 1.0    # above the shaft the insertion counts as stalled (and the search may start) when the gear is within this of the axis (mm) over the stall steps; on the shaft there is no condition on x y
SEARCH_STALL_MM, SEARCH_STALL_STEPS = 0.5, 8      # stalled = z went down by less than this (mm) over this many steps of `insert`, the gear being centred (or on the shaft) for all of them
SEARCH_DEG_PER_STEP, SEARCH_MAX_DEG = 0.6, 180.0  # the search turns the hand ONE way (counter-clockwise) at this speed while pressing, up to this angle in total (the wrist's own limit and the progress rule below
                                                  # stop it first), never back. Pilot 5: a cap of 60 degrees was reached by all four failures; seed 101 was still sinking (0.4 mm per 10 steps) when it hit it.
                                                  # The gear is held ~30 mm from the fingertip, so a turn of the hand about itself swings the gear sideways (the second pilot took it 5 to 20 mm off the axis): the fingertip
                                                  # is moved to cancel that swing, which makes the hand turn about the axis of the gear.
SEARCH_WINDOW_STEPS, SEARCH_MIN_GAIN_MM = 50, 1.0  # no progress = the gear went down by less than this (mm) over this many steps of turning (50 steps = 30 degrees)
SEARCH_RETRIES, RETREAT_ZONE_MM, RETREAT_ABOVE_TIP_MM = 3, 10.0, 1.0   # no progress within RETREAT_ZONE_MM of the shaft's tip (pilot 5, seeds 100 and 103: stuck at z = 19.1 to 19.5 mm, 0.4 to 0.95 mm off the axis, 60 degrees
                                                  # of turning changed nothing: the gear is wedged on the entry of the shaft, and pressing harder wedges it more): the hand lifts the gear back to this height (mm) above the tip,
                                                  # centres it again (the `insert` gate does it) and presses again; at most SEARCH_RETRIES times. Deeper than that, or after the last retry, the turn simply stops.
SEARCH_HOPS, HOP_LIFT_MM, HOP_TURN_DEG, HOP_TIMEOUT_STEPS, HOP_DEG_PER_STEP = 10, 3.0, 10.0, 30, 2.0   # no progress below RETREAT_ZONE_MM (pilot 6, seeds 101 and 104: stuck at z = 10.2 mm in pilots 4, 5 and 6 whatever the turn or the force): the hand lifts the gear
                                                  # by HOP_LIFT_MM only (just free of what holds it), turns HOP_TURN_DEG in the air (the same way, at the search's speed), goes down again; at most SEARCH_HOPS times.
# GearMesh sweep (the method): at a stall the hand turns by a few degrees only, in both directions with a growing amplitude (+3, -3, +6, -6 ... up to 12), without lifting; SWEEP_DROP_MM: the gear
# is this far below where it stalled = it went down, the sweep ends. After the whole sweep, a hop (the lift of HOP_LIFT_MM, a turn in the air, press again) and a new sweep.
SWEEP_AMPLITUDE_DEG, SWEEP_GROW_DEG, SWEEP_DEG_PER_STEP, SWEEP_DROP_MM = 12.0, 3.0, 1.0, 2.0
# GearMesh yaw alignment (--pitch-deg 9): what `gear_geometry.py --probe` measured (job 12040241) instead of searching blind. The teeth of the medium gear are 9 degrees apart; the base is rotated by 0 to 15
# degrees at every reset and carries the free gears with it; the medium gear meshes only when ITS yaw minus the base's is about 5.2 degrees + k * 9 (0.25 mm of radial play on the shaft: the window is a
# fraction of a degree wide); the gear turns exactly as the hand does (gear / hand = +1.00), the yaw stays where it was put during the descent, and a loop on the measured yaw reaches 0.1 degree in 10 to 15
# steps. So: the hand turns the gear into the window above the hole (`align` waits for it), keeps correcting it down to the shaft, and the stall search only dithers around the window.
GEAR_PITCH_DEG, GEAR_WINDOW_DEG = 9.0, 5.22       # tooth pitch, and the window's centre (deg): successes ended at 5.17 and 5.21, failures at 5.06 and 5.13
YAW_TOL_DEG, YAW_RATE_DEG, YAW_FINE_RATE_DEG, YAW_GAIN, YAW_TIMEOUT_STEPS = 0.05, 0.5, 0.2, 0.5, 80   # error that counts as aligned; hand turn per step above the hole / below; loop gain; steps `align` may wait
# Pilot 12 (yaw aligned to 0.03 deg all the way down): seeds 100 and 103 sank to 8.8-8.9 mm and stopped there, whatever the yaw (a dither of +/-0.7 deg for 200 steps changed nothing), 102 and 104 went through.
# What the hand did not control: the tilt of the gear in the fingers (grasp at reset: 100 1.84, 103 1.22, 101 7.48, 104 1.43, 102 0.22 deg). Over the 11 mm of teeth a tilt of 1.2 to 1.8 deg moves the
# gear's bottom 0.23 to 0.35 mm sideways relative to its top: as much as the play (0.25 mm). So the hand also levels the gear: it turns about a horizontal axis until the gear's axis is the base's.
TILT_GAIN, TILT_TOL_DEG, TILT_RATE_DEG, TILT_FINE_RATE_DEG, TILT_MAX_DEG = 0.5, 0.1, 0.5, 0.1, 12.0   # loop gain, error that counts as level, hand turn per step above the hole / below, largest total tilt of the hand
DITHER_DEG, DITHER_STEP_DEG, DITHER_RATE_DEG = 4.5, 1.5, 0.4            # stalled and aligned: the hand turns left and right around the window, pressing all the time: +1, -1, +2, -2 ... up to +/- 4.5 deg (half a pitch), at 0.4 deg per step, and again until the gear drops
# Pilot 14 (seeds 100 and 103): the legs +1, -1, +2, -2 were right, but the error to a leg's target was wrapped to one pitch (+/- 4.5 deg), so from the +3 leg (5 deg from where the -2 leg ended) the short way
# was the other one: the hand went on turning the same way, leg after leg. The error of a wiggle is now NOT wrapped (the window of the wiggle is fixed when it starts). A leg also ends as soon as the gear
# stops turning (it moved less than BLOCK_DEG in the last BLOCK_STEPS steps, after BLOCK_GRACE_STEPS of the leg): the hand goes the other way at once. No retreat in aligned mode: in 103 three
# retreats (75 steps) did nothing, and the first leg of the wiggle took the gear from the tip down to 20 mm in 9 steps.
BLOCK_STEPS, BLOCK_DEG, BLOCK_GRACE_STEPS = 4, 0.1, 6   # a leg is blocked when the gear moved less than BLOCK_DEG over BLOCK_STEPS steps, after BLOCK_GRACE_STEPS steps of the leg (the hand needs a few steps to get going)
# Pilot 15 (seeds 100 to 104, the free gears' rotation followed by the window): 4 of 5. Seed 103 was aligned all the way down (xy 0.10 mm, yaw 5.25, tilt 0.06 deg) but at the first touch of the shaft's tip
# (z = 23.3 mm) the gear was kicked 1.0 mm off the axis in 2 steps and stayed on the tip for 40 steps; the wiggle then took it down to 19.5 mm, where it stayed for 220 steps, the wiggle chasing free gears
# it dragged along (yaw error +/- 8 deg). Seed 100 touched the tip with xy 0.05 mm and went straight down to the ledge. So: (1) before the tip the hand waits (at most TIP_SETTLE_STEPS) for xy < TIP_XY_MM,
# the yaw within TIP_YAW_DEG of the window and the gear level, with an integral term on xy (the arm stops short of a 0.1 mm correction), then goes down at TIP_PUSH_MM per step through the zone of the tip;
# (2) a gear that does not go down while it is NOT near the bottom (the last GEAR_END_ZONE_MM are the end of the insertion, not a jam) and is off the axis (JAM_XY_MM) or whose whole wiggle failed is lifted
# back above the tip (at most JAM_RETREATS times), where nothing touches the free gears: their angles are read again, the window with them, and the gear is realigned before it goes down again.
TIP_ZONE_MM, TIP_XY_MM, TIP_YAW_DEG, TIP_TILT_DEG, TIP_PUSH_MM, TIP_SETTLE_STEPS, TIP_KI, TIP_INT_MAX_MM = 2.0, 0.05, 0.1, 0.2, 0.8, 60, 0.2, 0.3
# Pilot 20 again (seeds 100 and 103, status line of every step): in 100 the gear waited above the tip with xy swinging 0.01 to 0.2 mm (20 steps per swing), went down in one of the swings and sat on the tip at z = 24.0 mm
# with xy 0.02 to 0.15 mm, three times; 103 went through with xy 0.00 to 0.05 mm. A single step below TIP_XY_MM was enough to start the descent, and the descent went on whatever xy did. So: the gear goes down only after
# TIP_READY_STEPS steps in a row within TIP_XY_MM (0.05) of the axis (and yaw, level); at the touch (from TIP_ENTRY_MM above the tip to GEAR_ON_SHAFT_MM below it) an xy beyond TIP_ABORT_XY_MM aborts the descent at once: the
# gear goes back to TIP_HOLD_MM above the tip and settles again (at most TIP_ABORTS times). A stall ON the tip lifts the gear and aligns it again, TIP_RETRIES times; it is never rocked (the 3rd stall of 100 was rocked on the tip:
# 1.78 mm off the axis, wedged at z = 20 mm).
TIP_READY_STEPS, TIP_ENTRY_MM, TIP_HOLD_MM, TIP_ABORT_XY_MM, TIP_ABORTS, TIP_RETRIES = 3, 0.5, 0.7, 0.15, 6, 5
JAM_XY_MM, JAM_RETREATS, GEAR_END_ZONE_MM = 0.3, 2, 1.5
TIP_LIFT_MM = 3.0         # a gear that stalls ABOVE the shaft (on its tip) is lifted this far above where it stalled (at least to the tip's height + --retreat-above-tip-mm) before it is aligned and lowered again
# Pilots 16 to 19 (seed 103: aligned and straight down to 9 mm, then 180+ steps of wiggle without dropping): the wiggle turned clockwise until it was blocked, came back counter-clockwise by a few degrees only, pressed clockwise again,
# round after round, because its legs were targets about the NOMINAL window, capped at half a pitch, and the return legs were relative to moving references. The wiggle is now `YawRock`: legs about the yaw the gear had at the stall
# (the anchor), alternating + and -, of a growing amplitude up to ROCK_MAX_DEG, each ended by what is MEASURED on the gear (reached / blocked / timeout), and the next one goes the other way to a target never nearer than the last one on
# that side. Rate: slow (--dither-rate-deg) within ROCK_SLOW_ZONE_DEG of a window (the gear needs time to drop), fast (--rock-fast-rate-deg) between two.
ROCK_MAX_DEG, ROCK_FAST_RATE_DEG, ROCK_SLOW_ZONE_DEG, ROCK_TOL_DEG = 13.5, 1.5, 1.5, 0.1
# Pilot 20 (seeds 100 and 103, the videos FAIL_seed100 / FAIL_seed103): the rock grew by 1.5 deg per pass, so its path was 1.5 * (1 + 2 + ... + 18) = 256 deg for +/-13.5: in 103 the stall came late and the episode ended at
# +/-10.5 deg (t = 288), with ~13 deg of span in all. A tooth pitch is 9 deg and the gear may have to go to the 2nd window on either side, so the rock now goes straight to the neighbouring windows (+/-9, +/-18,
# +/-27: the same span on both sides, the first leg counter-clockwise = the left) after a first small pass, within the same 300 steps of the episode; the hand's wrist stops at about 53 deg (measured on NutThread), so
# both sides are also capped by what the wrist has left (ROCK_WRIST_DEG from the start yaw of the hand).
ROCK_AMPLITUDES_DEG = (1.5, 9.0, 18.0, 27.0)     # amplitude of pass 1, 2, 3 ... (deg from the yaw of the stall); the last one is repeated
ROCK_MAX_CCW_DEG, ROCK_MAX_CW_DEG, ROCK_WRIST_DEG, ROCK_MIN_CAP_DEG = 27.0, 27.0, 45.0, 3.0   # largest excursion counter-clockwise / clockwise (deg), largest turn of the hand from its start yaw either way, smallest cap left by the wrist
ROCK_LOCK_DEG, ROCK_UNLOAD_STEPS = 0.3, 10   # two blocked legs in a row that each moved the gear by less than this (deg): it is wedged, the push is released for this many steps (the teeth are unloaded), the rock goes on
TASK_DIRS = {"peg_insert": "ForgePegInsert", "gear_mesh": "ForgeGearMesh", "nut_thread": "ForgeNutThread"}


class Waypoint(NamedTuple):
    name: str
    goal: Callable            # offset -> target offset (x, y, z)
    max_xy: float             # largest xy move per control step (m)
    max_z: float              # largest z move per control step (m)
    reached: Callable         # offset -> True when we can move on to the next waypoint


class Caps(NamedTuple):
    """Largest peg move per control step (m) of each phase. The defaults are the fast version."""
    lift_z: float = 0.015
    align_xy: float = 0.010
    align_z: float = 0.008
    descend_xy: float = 0.001
    descend_z: float = 0.008
    insert_xy: float = 0.0005
    # 3 mm, above INSERT_PUSH (2 mm): the cap no longer clips the goal, so the step is the full 2 mm press. With 1.5 mm
    # the push (max|F| ~2.6-3.3 N) was too weak for a peg held tilted: seed 1 (3.8 deg) stopped 5-7 mm short of the
    # bottom in 4 of 4 runs and seed 111 (3.4 deg) 1.7 mm short in 1 of 1; with 3 mm they went in in 4 of 4 and 1 of 1
    # (max|F| ~5-6 N). Seeds up to 2.9 deg went in with either value.
    insert_z: float = 0.003


def make_waypoints(hole_depth, align_tol, hover_margin=HOVER_MARGIN, speed=1.0, caps=Caps(), turn_at=None, insert_gate=None, insert_fade=None):
    """speed scales the per-step caps of `lift`, `align` and `descend`; `insert` keeps its slow caps.
    turn_at = (xy_tol, z_tol[, seated_xy, seated_z]) in m adds the fifth waypoint of NutThread, `turn`: `insert` hands over to it once the nut is centred to xy_tol and below z_tol
    (turn_at[1]), or, when the last two are given, once it is seated: within seated_xy of the axis and below seated_z (a nut that went to the bottom but stopped off-centre cannot be centred).
    `turn` holds x, y by the offset (the hand's turn and its height are run_episode's: they are not an offset goal).
    insert_gate (m): above the shaft (GearMesh), `insert` pushes down at full speed while the object is within this of the axis; None = always pushes (PegInsert, NutThread).
    insert_fade (m): beyond the gate the push fades linearly to nothing at this distance, then `insert` keeps its height and corrects x y; None = no fade (hard gate at insert_gate).
    The gate only holds above GEAR_ON_SHAFT_MM below the shaft's tip (the first parameter): once the gear is on the shaft the push is always full, whatever the x y error.
    The first parameter is the height (m) of the top of the fixed object above the target: the fixed asset's height, plus GEAR_RIM_EXTRA_MM for the gear."""
    hover_z = hole_depth + hover_margin                  # offset z of the "above the hole" point
    stop_z = hole_depth + DESCEND_STOP                   # where the fast descent ends
    def insert_goal(o):
        if insert_gate is None:
            return (0.0, 0.0, -INSERT_PUSH)
        if o[2] < hole_depth - GEAR_ON_SHAFT_MM * 1e-3:                              # on the shaft: it holds the gear, a gear caught on the teeth cannot be centred, so always press
            return (0.0, 0.0, max(-INSERT_PUSH, o[2] - caps.insert_z))
        xy = np.linalg.norm(o[:2])
        fade = insert_fade if insert_fade is not None and insert_fade > insert_gate else insert_gate
        push = 1.0 if xy <= insert_gate else (0.0 if xy >= fade or fade <= insert_gate else (fade - xy) / (fade - insert_gate))   # 1 = full push, 0 = keep the height
        if push == 0.0:
            return (0.0, 0.0, o[2])                                                  # not centred: keep the height, correct x y
        return (0.0, 0.0, max(-INSERT_PUSH, o[2] - push * caps.insert_z))            # push = 1 is the goal of the other tasks (the cap clips it); less pushes slower
    def insert_done(o):
        if turn_at is None:
            return False
        xy = np.linalg.norm(o[:2])
        return bool((xy < turn_at[0] and o[2] < turn_at[1]) or (len(turn_at) > 2 and xy < turn_at[2] and o[2] < turn_at[3]))
    waypoints = [
        Waypoint("lift",    lambda o: (o[0], o[1], hover_z),  0.0,  caps.lift_z * speed,  # keep x, y: straight up
                 lambda o: o[2] >= hover_z - 0.002),
        Waypoint("align",   lambda o: (0.0, 0.0, hover_z),    caps.align_xy * speed,  caps.align_z * speed,
                 lambda o: np.linalg.norm(o[:2]) < align_tol and abs(o[2] - hover_z) < 0.002),
        Waypoint("descend", lambda o: (0.0, 0.0, stop_z),     caps.descend_xy * speed,  caps.descend_z * speed,
                 lambda o: o[2] <= stop_z + 0.002 and np.linalg.norm(o[:2]) < DESCEND_HANDOFF_XY),
        Waypoint("insert",  insert_goal, caps.insert_xy, caps.insert_z,                    # slow, x, y tight
                 insert_done),                                                    # the last one is never "done"
    ]
    if turn_at is not None:
        waypoints.append(Waypoint("turn", lambda o: (0.0, 0.0, o[2]), caps.insert_xy, 0.0, lambda o: False))
    return waypoints


def swing_of_a_turn(lever, turn_rad):
    """Where the end of `lever` (x, y: held object minus fingertip, m) moves when the hand turns by `turn_rad` (counter-clockwise, about the vertical through the fingertip): (R - I) lever."""
    c, s = np.cos(turn_rad), np.sin(turn_rad)
    return np.array([c * lever[0] - s * lever[1] - lever[0], s * lever[0] + c * lever[1] - lever[1]])


def axis_z(quat):
    """The z axis (w, x, y, z quaternion) rotated: where the axis of an object points."""
    w, x, y, z = (float(v) for v in np.asarray(quat, dtype=np.float64).reshape(-1)[:4])
    return np.array([2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y)])


def rotvec_quat(v):
    """Quaternion (w, x, y, z) of the rotation vector v (rad, world frame)."""
    v = np.asarray(v, dtype=np.float64)
    a = float(np.linalg.norm(v))
    if a < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0])
    return np.concatenate([[np.cos(a / 2.0)], np.sin(a / 2.0) * v / a])


def quat_rotvec(q):
    """Rotation vector (rad) of the quaternion q (w, x, y, z)."""
    q = np.asarray(q, dtype=np.float64)
    q = q / np.linalg.norm(q)
    if q[0] < 0:
        q = -q
    s = float(np.linalg.norm(q[1:]))
    return np.zeros(3) if s < 1e-12 else q[1:] * (2.0 * np.arctan2(s, q[0]) / s)


def clip_norm(v, limit):
    """v, shortened to the length `limit` when it is longer."""
    n = float(np.linalg.norm(v))
    return np.asarray(v, dtype=np.float64) if n <= limit or n < 1e-15 else np.asarray(v, dtype=np.float64) * (limit / n)


def yaw_error(window_deg, dither_deg, yaw_rel, pitch_deg, win_ref=None):
    """Degrees the gear still has to turn to reach the window (+ the dither offset). Without `win_ref` the nearest window of the pitch (the error is wrapped: the way down). With `win_ref` (the
    window the wiggle started at, an absolute yaw relative to the base) the error is NOT wrapped: a leg of +3 after a leg of -2 is a turn of +5, not of -4."""
    if win_ref is None:
        return wrap_deg(window_deg + dither_deg - yaw_rel, pitch_deg)
    return win_ref + dither_deg - yaw_rel


FREE_GEAR_TEETH, MEDIUM_TEETH = {"small": 20, "large": 60}, 40       # the free gears (pitch 18 and 6 deg) and the held one (pitch 9 deg)


def free_gear_shifts(debug, base_yaw):
    """How far each free gear's rotation moved the window of the held gear (deg, relative to the base). The pair (held yaw + d, free yaw - d * N_held / N_free) meshes whenever (held yaw, free yaw) does, so a
    free gear turned by `a` (deg, relative to the base) moves the window by -a * N_free / N_held: -0.5 a for the small gear, -1.5 a for the large one. At the reset they all sit at 0 (SURVEY, seeds 100-110).
    {} when the server cannot say."""
    try:
        flank = debug("flank_gears")
        return {n: -FREE_GEAR_TEETH[n] / MEDIUM_TEETH * wrap_deg(yaw_deg(flank[n]["quat"]) - base_yaw) for n in FREE_GEAR_TEETH if n in flank}
    except Exception:  # noqa: BLE001 -- a server without the op: the window stays where it was
        return {}


def pick_followed(shifts, window_deg, yaw_rel, pitch_deg):
    """The free gear whose window is the nearest to the held gear (the least turning), None when there is no reading. The two free gears can disagree once one of them was turned: the held gear cannot
    mesh with both, it meshes with one and pushes the other into place on its way down."""
    return min(shifts, key=lambda n: abs(wrap_deg(window_deg + shifts[n] - yaw_rel, pitch_deg))) if shifts else None


def sweep_schedule(max_deg, grow_deg):
    """The yaw targets (radians, relative to the yaw at the stall) of a sweep of growing amplitude, in both directions: +a1, -a1, +a2, -a2, ... with a_k = k * grow_deg, up to max_deg.
    A gear caught on the teeth only has to be turned by at most half a tooth pitch to either side to find the gap: the small amplitudes come first, the sweep never goes further than needed."""
    n = max(1, int(np.ceil(max_deg / grow_deg - 1e-9)))
    out = []
    for k in range(1, n + 1):
        a = np.deg2rad(min(k * grow_deg, max_deg))
        out += [float(a), float(-a)]
    return out


def search_progress(z_search, window, min_gain, in_entry_zone, retries_left, hops_left=0):
    """What the GearMesh search does next, from the heights z (m) of the gear at each step of turning: 'continue' while it has gone down by at least `min_gain` (m) over the last `window` steps (or
    has not turned for `window` steps yet); otherwise 'retreat' (lift back above the tip, centre, press again) if the gear is in the entry zone of the shaft and a retry is left, else 'hop' (lift a
    little, turn in the air, go down again) if a hop is left, else 'give_up' (stop turning, keep pressing)."""
    if len(z_search) <= window or z_search[-1 - window] - z_search[-1] >= min_gain:
        return "continue"
    if in_entry_zone and retries_left > 0:
        return "retreat"
    return "hop" if hops_left > 0 else "give_up"


class YawRock:
    """Back and forth of the gear's yaw about the yaw it had when the insertion stalled (the ANCHOR), by an angle MEASURED on the gear, in both directions (aligned GearMesh).

    All angles are degrees of the gear's yaw relative to the base, unwrapped (+ = counter-clockwise, - = clockwise). Leg k goes to anchor + dir * amplitude, dir alternating (`first_dir` first). The amplitude of
    pass p (a pass = one leg each way) is amplitudes[p] (the last one repeated), or grow * (p + 1) when `amplitudes` is None, capped at max_ccw_deg / max_cw_deg on each side (both default to max_deg):
    +1.5, -1.5, +3, -3 ... A leg ends when
      reached  the gear is at its target (within tol_deg, or past it)
      blocked  the gear moved by less than block_deg over block_steps steps, after grace_steps steps of the leg: teeth against teeth
      timeout  the leg lasted much longer than the slow rate needs
    and the next leg goes the OTHER way, to a target that is never nearer than the last one on that side: a blocked leg does not shorten anything, the amplitude only grows. `reach[+1]` / `reach[-1]` are the largest
    excursions actually reached on each side. After legs_per_round legs `round_done` is set (the caller lifts the gear and aligns it again, or calls `restart`). `locked` = two blocked legs in a row that hardly moved the gear.
    Pure logic (no simulator)."""

    def __init__(self, anchor_deg, grow_deg=DITHER_STEP_DEG, max_deg=ROCK_MAX_DEG, tol_deg=ROCK_TOL_DEG, slow_rate_deg=DITHER_RATE_DEG, first_dir=1.0,
                 block_steps=BLOCK_STEPS, block_deg=BLOCK_DEG, grace_steps=BLOCK_GRACE_STEPS, lock_deg=ROCK_LOCK_DEG, amplitudes=None, max_ccw_deg=None, max_cw_deg=None):
        self.anchor, self.grow = float(anchor_deg), float(grow_deg)
        self.amps = None if amplitudes is None else [float(a) for a in amplitudes]
        self.max = max(float(max_deg), self.grow) if self.amps is None else max(self.amps)
        self.cap = {1.0: self.max if max_ccw_deg is None else float(max_ccw_deg), -1.0: self.max if max_cw_deg is None else float(max_cw_deg)}
        self.tol, self.slow, self.first_dir = float(tol_deg), float(slow_rate_deg), (1.0 if first_dir >= 0 else -1.0)
        self.block_steps, self.block_deg, self.lock_deg = int(block_steps), float(block_deg), float(lock_deg)
        self.grace = max(int(grace_steps), self.block_steps)
        self.legs_per_round = 2 * (len(self.amps) if self.amps is not None else int(np.ceil(self.max / self.grow - 1e-9)))
        self.reach = {1.0: 0.0, -1.0: 0.0}
        self.log, self.rounds, self.hist = [], 0, []
        self._begin_round(self.anchor)

    def _begin_round(self, yaw):
        self.dir, self.leg, self.leg_steps, self.start, self.locked_run, self.round_done = self.first_dir, 0, 0, float(yaw), 0, False
        self.limit = self._leg_limit(yaw)

    def amplitude(self, direction=None):
        """Amplitude (deg) of the current leg, or of the leg of this direction (+1 / -1) in the current pass."""
        d = self.dir if direction is None else direction
        p = self.leg // 2
        base = self.grow * (p + 1) if self.amps is None else self.amps[min(p, len(self.amps) - 1)]
        return min(self.cap[1.0 if d >= 0 else -1.0], base)

    @property
    def target(self):
        return self.anchor + self.dir * self.amplitude()

    @property
    def locked(self):
        return self.locked_run >= 2

    def excursion(self, yaw):
        return float(yaw) - self.anchor

    def _leg_limit(self, yaw):
        return int(np.ceil(1.5 * abs(self.target - yaw) / self.slow)) + 15        # steps: far more than the slow rate needs

    def update(self, yaw):
        """One control step with the gear's yaw. Returns None while the leg goes on, else why it ended ('reached', 'blocked', 'timeout'); the next leg is then already set up."""
        yaw = float(yaw)
        self.leg_steps += 1
        self.hist.append(yaw)
        del self.hist[:-(self.block_steps + 2)]
        self.reach[1.0], self.reach[-1.0] = max(self.reach[1.0], yaw - self.anchor), max(self.reach[-1.0], self.anchor - yaw)
        if self.dir * (self.target - yaw) <= self.tol:
            why = "reached"
        elif self.leg_steps > self.grace and len(self.hist) > self.block_steps and abs(yaw - self.hist[-1 - self.block_steps]) < self.block_deg:
            why = "blocked"
        elif self.leg_steps > self.limit:
            why = "timeout"
        else:
            return None
        self.log.append(f"{'ccw' if self.dir > 0 else 'cw '} {self.start - self.anchor:+6.1f} -> {yaw - self.anchor:+6.1f} (target {self.dir * self.amplitude():+5.1f}) {why:7s} {self.leg_steps:3d} steps")
        self.locked_run = self.locked_run + 1 if (why != "reached" and abs(yaw - self.start) < self.lock_deg) else 0
        self.leg, self.dir, self.leg_steps, self.start = self.leg + 1, -self.dir, 0, yaw
        self.round_done = self.round_done or self.leg >= self.legs_per_round
        self.limit = self._leg_limit(yaw)
        return why

    def restart(self, yaw):
        """A new round (the same anchor): the whole schedule again, from the small amplitudes."""
        self.rounds += 1
        self._begin_round(yaw)

    def close(self, stats, log):
        """Adds this rock to the episode's totals (stats: dict) and its legs to `log` (list)."""
        stats["legs"] += len(self.log)
        stats["blocked"] += sum(1 for line in self.log if " blocked " in line)
        stats["reach_ccw"], stats["reach_cw"] = max(stats["reach_ccw"], self.reach[1.0]), max(stats["reach_cw"], self.reach[-1.0])
        stats["rounds"] += self.rounds + 1
        log.extend(self.log)


# Observation entries saved at every step -> name in the .npz file
RECORDED = {
    "observation/exterior_image_1_left": "exterior_image",
    "observation/wrist_image_left": "wrist_image",
    "observation/joint_position": "joint_position",
    "observation/gripper_position": "gripper_position",
    "extra/ft_force": "ft_force",                  # not used by pi05 (kept for the force / tactile work)
    "extra/peg_socket_offset": "peg_socket_offset",
}
# Saved only when the server sends it (robot profile with taxels, `robot: robotiq_2f85_tsf`): (T, 2, 7, 4) N, [:, 0] left
# finger, [:, 1] right finger, row 0 = fingertip. Demos of other robots simply have no "tactile" array.
RECORDED_OPTIONAL = {
    "extra/tactile": "tactile",
    "extra/gripper_effort": "gripper_effort",      # Robotiq only: PD torque demanded of the finger joint (N.m), scalar per step
}


# ---- Noise injection --------------------------------------------------------------------------
def unit_ball(rng, dim):
    """One point drawn uniformly in the unit ball of R^dim (the z of Algorithm 2)."""
    v = rng.normal(size=dim)
    return v / np.linalg.norm(v) * rng.uniform() ** (1.0 / dim)


def burst_steps(rng, n_bursts, length, gap, start_max):
    """Steps of the noise bursts: the first starts at a random step in [1, start_max], each next one `gap` (+0..3)
    steps after the end of the previous one. A burst that falls in `descend` / `insert` is silent (scale 0)."""
    steps, s = set(), int(rng.integers(1, start_max + 1))
    for _ in range(n_bursts):
        steps.update(range(s, s + length))
        s += length + gap + int(rng.integers(0, 4))
    return steps


# ---- Video ------------------------------------------------------------------------------------
def video_frame(obs, text, colour=(255, 255, 255)):
    """Exterior | wrist side by side, the taxel panel below them (448 x 448), a one-line text strip under it all."""
    from src.eval.video_panels import compose_frame, panel_kwargs, text_banner
    frame = compose_frame(obs["observation/exterior_image_1_left"], obs["observation/wrist_image_left"], **panel_kwargs(obs))
    banner = text_banner([(text, colour)], frame.shape[1], BANNER_H)
    return frame if banner is None else np.concatenate([frame, banner], axis=0)


def write_video(path, frames, fps):
    import imageio.v3 as iio
    iio.imwrite(str(path), np.stack(frames), fps=fps, codec="libx264")


# ---- One scripted attempt ---------------------------------------------------------------------
def ground_truth_line(debug, offset, base_yaw, tilt_deg, hand_tilt_deg):
    """One line for the log of a failed GearMesh attempt: what the simulator knows and the arm does not control. The offset (m, env frame) in the base frame (x along the line of the three gears,
    y across it), the gear's tilt and its direction in the base frame, the commanded hand tilt, and the free gears (height in mm, joint angle in deg: do they sit as they started, did they turn?)."""
    c, sn = np.cos(np.deg2rad(base_yaw)), np.sin(np.deg2rad(base_yaw))
    ox, oy = (c * offset[0] + sn * offset[1]) * 1e3, (-sn * offset[0] + c * offset[1]) * 1e3
    g = debug("grasp_trace")
    a = axis_z(g["held_quat"])
    ax, ay = c * a[0] + sn * a[1], -sn * a[0] + c * a[1]
    line = f"   ground truth at the end: offset in the base frame x {ox:+.2f} y {oy:+.2f} z {offset[2] * 1e3:.2f} mm | gear tilt {tilt_deg:.2f} deg toward {np.rad2deg(np.arctan2(ay, ax)):+.0f} deg (base frame; 0 = towards the small gear) | hand tilt asked {hand_tilt_deg:.2f} deg"
    try:
        flank = debug("flank_gears")
        parts = []
        for n in ("small", "large"):
            if n not in flank:
                continue
            q, pos, jp = flank[n].get("quat"), flank[n].get("pos"), np.asarray(flank[n].get("joint_pos", []), dtype=np.float64).reshape(-1)
            parts.append(f"{n} z {float(np.asarray(pos).reshape(-1)[2]) * 1e3:.2f} mm, yaw vs base {wrap_deg(yaw_deg(q) - base_yaw):+.2f} deg" + (f", joint {float(np.rad2deg(jp[0])):+.2f} deg" if jp.size else ", no joint"))
        line += " | free gears: " + "; ".join(parts) if parts else " | free gears: none reported"
    except Exception as exc:  # noqa: BLE001 -- a server without the op
        line += f" | free gears: unreadable ({type(exc).__name__})"
    return line


def free_gears_line(debug, base_yaw, grasp=None):
    """The free gears as the simulator has them (ground truth): height (mm), yaw against the base (deg) and, when `grasp` (the server's grasp_trace) is given, where each one is in the base frame
    relative to the held gear (mm, x along the line of the three gears, y across it). Written to the index at the start of the descent and at every stall."""
    try:
        flank = debug("flank_gears")
        c, sn = np.cos(np.deg2rad(base_yaw)), np.sin(np.deg2rad(base_yaw))
        parts = []
        for n in ("small", "large"):
            if n not in flank:
                continue
            pos = np.asarray(flank[n]["pos"], dtype=np.float64).reshape(-1)
            part = f"{n} z {pos[2] * 1e3:.2f} yaw {wrap_deg(yaw_deg(flank[n]['quat']) - base_yaw):+.2f}"
            if grasp is not None:
                d = pos[:2] - np.asarray(grasp["held_pos"], dtype=np.float64).reshape(-1)[:2]
                part += f" at ({(c * d[0] + sn * d[1]) * 1e3:+.1f}, {(-sn * d[0] + c * d[1]) * 1e3:+.1f})"
            parts.append(part)
        return "free gears: " + "; ".join(parts) if parts else "free gears: none reported"
    except Exception as exc:  # noqa: BLE001 -- a server without the op
        return f"free gears: unreadable ({type(exc).__name__})"


def run_episode(env, seed, geom, args, rng, noisy=False):
    """One scripted attempt. Returns (arrays_to_save, info_dict, video_frames).
    noisy=True: noise is added to the joint targets SENT to the arm (see "Noise injection"); the recorded action
    stays the clean label."""
    debug = env.debug                           # simulation-only helper ops of the env server (a real robot has none of them)
    noise_rng = np.random.default_rng([seed, NOISE_STREAM])         # separate stream: `rng` is used as before
    bursts = (burst_steps(noise_rng, args.noise_bursts, args.noise_burst_len, args.noise_burst_gap, args.noise_start_max)
              if noisy and args.noise_mode == "burst" else set())
    noise_log, noise_steps, peak_xy = [], 0, 0.0

    def finger_width():                          # finger joint position in metres (server-side ground truth)
        return float(debug("finger_width"))

    obs = env.reset(seed)
    width0 = finger_width()                      # grasp width at reset: must not change
    gripper_moved, max_drift = False, 0.0
    quat0 = debug("fingertip_pose")["quat"]      # fingertip orientation to hold for the whole episode
    grasp = {}
    if args.task == "gear_mesh":                 # how the gear sits in the fingers (pilot 6: do the seeds that stall at 10.2 mm hold it differently?): held minus fingertip (mm), tilt of its axis (deg)
        held0, hand_start = debug("peg_pose"), debug("fingertip_pose")
        axis0 = np.asarray(held0["axis"], np.float64).reshape(-1)[:3]
        grasp = {"grasp_offset_mm": ((np.asarray(held0["pos"], np.float64).reshape(-1)[:3] - np.asarray(hand_start["pos"], np.float64).reshape(-1)[:3]) * 1000).round(2).tolist(),
                 "held_tilt_deg": round(float(np.rad2deg(np.arccos(np.clip(axis0[2] / np.linalg.norm(axis0), -1.0, 1.0)))), 2)}
    # Per-attempt variety (all off by default): a different hover height and a different speed of the
    # approach. The hover margin never goes below MIN_HOVER_MARGIN so the peg cannot touch the rim.
    hover_margin = max(MIN_HOVER_MARGIN, (args.hover_margin_mm + rng.uniform(-1, 1) * args.hover_jitter_mm) * 1e-3)
    speed = 1.0 + rng.uniform(-1, 1) * args.speed_jitter
    caps = Caps(
        lift_z=args.lift_max_z_mm * 1e-3, align_xy=args.align_max_xy_mm * 1e-3, align_z=args.align_max_z_mm * 1e-3,
        descend_xy=args.descend_max_xy_mm * 1e-3, descend_z=args.descend_max_z_mm * 1e-3,
        insert_xy=args.insert_max_xy_mm * 1e-3, insert_z=args.insert_max_z_mm * 1e-3)
    turns = args.task == "nut_thread"            # NutThread: after the insert, the hand turns (phase `turn`)
    searches = args.task == "gear_mesh"          # GearMesh: when the insertion stalls, the hand turns one way, pressing, to find the teeth
    turn_at = (args.turn_xy_mm * 1e-3, args.turn_z_mm * 1e-3, args.turn_seated_xy_mm * 1e-3, args.turn_seated_z_mm * 1e-3) if turns else None
    rim = geom["hole_depth"] + (args.rim_extra_mm if args.rim_extra_mm is not None else (GEAR_RIM_EXTRA_MM if searches else 0.0)) * 1e-3
    gate = (args.insert_gate_mm if args.insert_gate_mm is not None else GEAR_INSERT_GATE_MM) * 1e-3 if searches else None
    fade = args.insert_fade_mm * 1e-3 if searches else None
    aligning = searches and args.pitch_deg > 0   # GearMesh: the hand turns the gear into the window where it meshes (--pitch-deg 9), instead of searching blind
    sw_amp, sw_grow, sw_rate = (args.dither_deg, args.dither_step_deg, args.dither_step_deg) if aligning else (args.sweep_amplitude_deg, args.sweep_grow_deg, args.sweep_deg_per_step)
    leveling = aligning and args.tilt_gain > 0   # ... and turns it about a horizontal axis until its axis is the base's (the hand does not control it otherwise)
    tilt_cmd, tilt_err, tilt_deg, tilt_start_deg, base_yaw = np.zeros(2), np.zeros(2), 0.0, None, 0.0   # commanded hand tilt (rotation vector x y, rad), what is left to turn the gear's axis onto the base's (rad), their angle (deg), at the first step, yaw of the base (deg)
    yaw_rel, yaw_err, dither_deg, yaw_aligned_at = 0.0, 0.0, 0.0, None   # gear yaw minus the base's (deg), distance to the target yaw (deg, within one pitch), dither offset (deg), step of the first alignment
    waypoints = make_waypoints(rim, args.align_tol_mm * 1e-3, hover_margin, speed, caps, turn_at, gate, fade)
    wp = 0
    entered = {waypoints[0].name: 0}             # step at which each waypoint was entered (for the log)
    yaw_cmd, turn_ref_z, turn_steps, turned_deg = 0.0, None, 0, 0.0    # `turn`: commanded yaw (rad, counter-clockwise), height held, steps, yaw reached (deg)
    z_insert, centred_run, searching, search_dir, search_steps, search_range = [], 0, False, 1.0, 0, [0.0, 0.0]   # GearMesh search: z of the last steps, steps centred in a row, state, direction, steps, yaw range reached (deg)
    hopping, hop_phase, hop_z, hop_top, hop_yaw_goal, hops, hop_steps, hops_lifted = False, "lift", 0.0, 0.0, 0.0, 0, 0, 0                   # GearMesh hop: state, phase (lift / turn), height where it started (m), yaw to reach (rad), hops done
    sweeping, sweep_legs, sweep_yaw0, sweep_z0, sweep_leg_steps, sweep_steps, sweeps = False, [], 0.0, 0.0, 0, 0, 0                                          # GearMesh sweep: state, yaw targets left, yaw at the stall, steps on this leg, steps in all, sweeps started
    tip_steps, xy_int = 0, np.zeros(2)                                      # steps spent in the zone of the shaft's tip (the wait for the alignment is bounded), integral of the xy error there (m)
    retreat_budget = min(args.search_retries, JAM_RETREATS) if aligning else args.search_retries   # lifts of a jammed gear
    followed, shift_deg = None, 0.0                                    # free gear whose turn the window follows during the wiggle (None = none), shift of the window it caused (deg)
    sweep_blocks = 0                                                      # aligned wiggle: legs ended because the gear stopped turning
    ready_run, tip_aborts, tip_retries, free_start = 0, 0, 0, None         # steps in a row ready at the tip, descents aborted at the touch, lifts after a stall on the tip, the free gears when the descent starts (ground truth)
    retreat_lift_z, stall_log, rock_caps = None, [], [0.0, 0.0]            # height (m) a retreat from a stall ABOVE the shaft lifts to (None: the tip's height + --retreat-above-tip-mm), one line per stall (where it was), the caps (cw, ccw; deg) of the last rock
    rock, rock_stats, rock_log = None, {"legs": 0, "blocked": 0, "reach_cw": 0.0, "reach_ccw": 0.0, "rounds": 0}, []   # the running YawRock (None = none), the totals of the episode and the log of every leg
    yaw_unw, prev_yaw_rel, unload_steps = 0.0, None, 0   # gear yaw unwrapped (deg), its previous wrapped value, steps of released push left, steps in a row ready at the tip, steps in a row centred in `align`
    z_search, retreating, retries, gave_up = [], False, 0, False      # GearMesh search: z at each step of turning, lifting the wedged gear back above the tip, retreats done, search ended without success

    recorded = {**RECORDED, **{k: v for k, v in RECORDED_OPTIONAL.items() if k in obs}}
    frames = {name: [] for name in recorded.values()}
    actions = []
    video = []
    in_a_row = 0                                 # consecutive steps for which FORGE says "inserted"
    clipped_steps = 0                            # steps where a joint target hit MAX_JOINT_STEP
    done = False
    def rock_limits(hand_deg):                   # (cw, ccw) largest excursions of the rock (deg): the options, and what the wrist has left from where the hand is now (hand_deg, counter-clockwise +)
        if args.rock_legacy:
            return args.rock_max_deg, args.rock_max_deg
        return (max(ROCK_MIN_CAP_DEG, min(args.rock_max_cw_deg, args.rock_wrist_deg + hand_deg)), max(ROCK_MIN_CAP_DEG, min(args.rock_max_ccw_deg, args.rock_wrist_deg - hand_deg)))
    def aligned_yaw_err():                       # degrees the gear still has to turn: to the target of the rock's leg, else to the nearest window (+ the dither offset that holds the yaw once the gear drops)
        if rock is not None:
            return rock.target - yaw_unw
        return yaw_error(args.window_deg + shift_deg, dither_deg, yaw_rel, args.pitch_deg)

    for t in range(args.max_steps):
        offset = np.asarray(obs["extra/peg_socket_offset"], dtype=np.float64)

        if aligning:                             # where the gear is turned, relative to the base (the free gears turn with the base), and how far that is from the window
            g = debug("grasp_trace")
            yaw_rel = wrap_deg(yaw_deg(g["held_quat"]) - yaw_deg(g["fixed_quat"]))
            yaw_unw = yaw_rel if prev_yaw_rel is None else yaw_unw + wrap_deg(yaw_rel - prev_yaw_rel)   # unwrapped: the rock measures its legs on it
            prev_yaw_rel = yaw_rel
            base_yaw = yaw_deg(g["fixed_quat"])
            a_held, a_fixed = axis_z(g["held_quat"]), axis_z(g["fixed_quat"])
            tilt_err = np.cross(a_held, a_fixed)[:2]          # the horizontal rotation that turns the gear's axis onto the base's
            tilt_deg = float(np.rad2deg(np.arccos(np.clip(float(a_held @ a_fixed), -1.0, 1.0))))
            tilt_start_deg = tilt_deg if tilt_start_deg is None else tilt_start_deg
            yaw_err = aligned_yaw_err()
            if yaw_aligned_at is None and wp >= 1 and abs(yaw_err) <= args.yaw_tol_deg:
                yaw_aligned_at = t

        # Move on to the next waypoint as soon as the current one is reached (`align` also waits for the yaw, at most YAW_TIMEOUT_STEPS).
        while wp < len(waypoints) - 1 and waypoints[wp].reached(offset) and not (aligning and waypoints[wp].name == "align" and (abs(yaw_err) > args.yaw_tol_deg or (leveling and np.linalg.norm(tilt_err) > np.deg2rad(TILT_TOL_DEG))) and t - entered["align"] < YAW_TIMEOUT_STEPS):
            wp += 1
            entered[waypoints[wp].name] = t
        w = waypoints[wp]
        if aligning and w.name == "descend" and free_start is None:
            free_start = free_gears_line(debug, base_yaw, g)               # where the free gears are when the gear starts down: the window is read from this

        # Desired peg translation this step: towards the waypoint, capped per axis.
        limit = np.array([w.max_xy, w.max_xy, w.max_z])
        peg_delta = np.clip(np.asarray(w.goal(offset)) - offset, -limit, limit)
        if args.noise_mm > 0 and w.name in ("lift", "align"):   # optional variety, never near / in the hole
            peg_delta[:2] += rng.normal(0.0, args.noise_mm * 1e-3, 2)

        # NutThread, `turn`: what the E key of the teleoperation client does. The hand turns clockwise by a fixed angle per step (never further ahead of the yaw it
        # reached than --turn-yaw-lead-deg), x y stay held by the offset above, and the fingertip height is held by the hand pose: the turn of a hand pushes it down.
        target_quat = quat0
        if w.name == "turn":
            hand = debug("fingertip_pose")                                  # where the hand is now (read on the server: no extra physics)
            hand_z, turned_deg = float(hand["pos"][2]), rotation_since(quat0, hand["quat"])[0]
            if turn_ref_z is None:
                turn_ref_z = hand_z
            if turned_deg > -args.turn_max_deg:                             # clockwise = negative yaw; stop turning at the safety limit, the hold goes on
                yaw_cmd -= np.deg2rad(args.turn_deg_per_step)
            lead = np.deg2rad(args.turn_yaw_lead_deg)
            yaw_cmd = float(np.clip(yaw_cmd, np.deg2rad(turned_deg) - lead, np.deg2rad(turned_deg) + lead))
            target_quat = quat_mul(yaw_quat(yaw_cmd), quat0)
            z_lead = args.turn_z_lead_mm * 1e-3
            press = args.turn_press_mm * 1e-3 if offset[2] > -args.turn_press_floor_mm * 1e-3 else 0.0
            peg_delta[2] = float(np.clip(turn_ref_z - hand_z, -z_lead, z_lead)) - press
            turn_ref_z = hand_z + peg_delta[2]                              # the next step corrects what this one did not reach
            turn_steps += 1

        # GearMesh, stalled `insert` (on the shaft, or centred on its tip): the teeth of the gear are not in line with the other gears (the offset says nothing about the yaw). The hand turns ONE way,
        # at a constant speed, while it keeps pressing at full force (the `insert` goal), until the gear goes down: the operator's way of letting the teeth slide into each other. Nothing here depends on
        # the x y error: a gear caught on the teeth cannot be centred, and a turn that waits for it never happens.
        if aligning and w.name == "insert" and not retreating and not hopping and not sweeping:
            in_zone = rim - GEAR_ON_SHAFT_MM * 1e-3 < offset[2] < rim + TIP_ZONE_MM * 1e-3         # about to touch the shaft's tip: x y, yaw and level have to be right BEFORE the touch
            if in_zone:
                tip_steps += 1
                xy_int = np.clip(xy_int - TIP_KI * offset[:2], -TIP_INT_MAX_MM * 1e-3, TIP_INT_MAX_MM * 1e-3)
                peg_delta[:2] += xy_int
                xy_now = float(np.hypot(offset[0], offset[1]))
                ready_run = ready_run + 1 if (xy_now <= TIP_XY_MM * 1e-3 and abs(yaw_err) <= TIP_YAW_DEG and tilt_deg <= TIP_TILT_DEG) else 0
                touching = rim - GEAR_ON_SHAFT_MM * 1e-3 < offset[2] < rim + TIP_ENTRY_MM * 1e-3
                if touching and xy_now > TIP_ABORT_XY_MM * 1e-3 and tip_aborts < TIP_ABORTS:
                    tip_aborts, tip_steps, ready_run = tip_aborts + 1, 0, 0                         # off the axis at the touch: back up, settle again
                    peg_delta[2] = float(np.clip(rim + TIP_HOLD_MM * 1e-3 - offset[2], 0.0, caps.insert_z))
                elif ready_run < TIP_READY_STEPS and tip_steps <= TIP_SETTLE_STEPS:
                    peg_delta[2] = 0.0                                                          # keeps its height
                else:
                    peg_delta[2] = max(float(peg_delta[2]), -TIP_PUSH_MM * 1e-3)                # slowly through the tip's zone
            else:
                xy_int, ready_run = np.zeros(2), 0
        if searches and w.name == "insert":
            pushing = peg_delta[2] < -0.5e-3                               # the goal is below the gear: it is pressed (above the tip, the gate holds the height until it is centred: that is not a stall)
            z_insert.append(float(offset[2]))
            xy_err = float(np.hypot(offset[0], offset[1]))
            on_shaft = offset[2] < rim - GEAR_ON_SHAFT_MM * 1e-3
            hand = debug("fingertip_pose")
            turned_deg = rotation_since(quat0, hand["quat"])[0]
            search_range = [min(search_range[0], turned_deg), max(search_range[1], turned_deg)]
            if retreating:
                # Wedged on the entry of the shaft: lift the gear back above the tip, x y back to the axis, no turn and no press. Then `insert` does what it does above the shaft: it keeps the height,
                # centres the gear, and presses once the gear is within the gate.
                goal_up = np.array([0.0, 0.0, rim + args.retreat_above_tip_mm * 1e-3 if retreat_lift_z is None else retreat_lift_z])
                peg_delta = np.clip(goal_up - offset, -np.array([caps.insert_xy, caps.insert_xy, caps.insert_z]), np.array([caps.insert_xy, caps.insert_xy, caps.insert_z]))
                if offset[2] >= goal_up[2] - 0.2e-3:
                    retreating, searching, z_insert, z_search, centred_run, retreat_lift_z = False, False, [], [], 0, None
                    if aligning:                                                                # lifted: nothing touches the free gears. Their angles now, the window with them, the settle starts again
                        shifts = free_gear_shifts(debug, base_yaw)
                        followed = pick_followed(shifts, args.window_deg, yaw_rel, args.pitch_deg)
                        shift_deg, dither_deg, tip_steps, xy_int, ready_run = shifts.get(followed, 0.0), 0.0, 0, np.zeros(2), 0
            elif hopping:
                # Held at a height (a hard stop, or the teeth): lift the gear by a few mm only, x y back to the axis, turn in the air, then `insert` presses again.
                # Pilot 7 (seeds 101 and 104): the lift aimed at hop_z + 3 mm with a cap of 3 mm per step, which shrinks to nothing as the gear nears it: 5 mrad on joint 2 did not move a gear
                # held by the teeth (104: no joint 2, 4 or 6 motion for 200 steps) and left 101 1 mm short of the height (the 0.3 mm test never passed). So the lift aims FAR above (the cap of
                # `align`, 8 mm, every step until the height is reached) and gives up after --hop-timeout-steps, to press and try again.
                hop_steps += 1
                hop_caps = np.array([caps.insert_xy, caps.insert_xy, caps.align_z if hop_phase == "lift" else caps.insert_z])
                goal_hop = np.array([0.0, 0.0, hop_top + (caps.align_z if hop_phase == "lift" else 0.0)])
                peg_delta = np.clip(goal_hop - offset, -hop_caps, hop_caps)
                if hop_phase == "lift" and offset[2] >= hop_top - 0.3e-3:
                    hop_phase, hop_yaw_goal, hops_lifted = "turn", min(yaw_cmd + np.deg2rad(0.0 if aligning else args.hop_turn_deg), np.deg2rad(args.search_max_deg)), hops_lifted + 1
                elif hop_phase == "lift" and hop_steps >= args.hop_timeout_steps:
                    hopping, searching, z_insert, z_search, centred_run = False, False, [], [], 0          # could not be lifted: press again, the next stall is the next hop
                if hop_phase == "turn":
                    goal_hop[2] = hop_top                                                                   # hold the height of the hop while turning
                    peg_delta = np.clip(goal_hop - offset, -hop_caps, hop_caps)
                    if yaw_cmd < hop_yaw_goal:
                        yaw_cmd = min(yaw_cmd + np.deg2rad(args.hop_deg_per_step), hop_yaw_goal)
                    elif turned_deg >= np.rad2deg(hop_yaw_goal) - 0.5:          # the hand has caught up: down again
                        hopping, searching, z_insert, z_search, centred_run = False, False, [], [], 0
            else:
                centred_run = centred_run + 1 if (pushing and (on_shaft or xy_err < args.stall_xy_mm * 1e-3)) else 0
                stalled = not searching and not sweeping and not gave_up and centred_run >= args.stall_steps and len(z_insert) > args.stall_steps and z_insert[-1 - args.stall_steps] - z_insert[-1] < args.stall_mm * 1e-3 and offset[2] > GEAR_END_ZONE_MM * 1e-3     # the last millimetres are the end of the insertion, not a jam
                if stalled and sw_amp > 0:
                    # THE METHOD: the gear is pressed and does not go down, so the teeth are not in line. The hand turns by a small amount, in both directions, with a growing amplitude (a tooth is
                    # only a few degrees wide: +3, -3, +6, -6 ...), without lifting, with a limited push; the gear drops by itself when its teeth meet the gaps.
                    stall_log.append(f"t={t} z={offset[2] * 1e3:.1f} xy={xy_err * 1e3:.2f} {'shaft' if on_shaft else 'TIP'} hand={turned_deg:+.1f}" + (" | " + free_gears_line(debug, base_yaw, g) if aligning else ""))
                    if aligning and not on_shaft and not args.rock_on_tip:
                        # Stalled ON the tip (seed 100: z = 24.0 mm, xy 0.02 to 0.15 mm, three times): not a matter of teeth, and turning a gear that sits on the tip drags it off the axis (1.78 mm, wedged at 20 mm).
                        # Lift it clear, read the free gears, align, settle, go down again; when the lifts are used up it keeps pressing where it is.
                        if tip_retries < TIP_RETRIES:
                            retreat_lift_z = max(rim + args.retreat_above_tip_mm * 1e-3, float(offset[2]) + TIP_LIFT_MM * 1e-3)
                            retreating, tip_retries, z_insert, centred_run = True, tip_retries + 1, [], 0
                        else:
                            gave_up = True
                    elif offset[2] > rim - args.retreat_zone_mm * 1e-3 and retries < retreat_budget and (not aligning or xy_err > JAM_XY_MM * 1e-3):
                        retreating, retries, z_insert, centred_run = True, retries + 1, [], 0      # on the entry of the shaft only the x y error wedges the gear (pilots 5, 6: 60 degrees of turning did not move z): lift it above the tip, centre it, press again (aligned mode: only when the gear is off the axis, turning cannot help it; a gear on the axis is wiggled)
                    else:
                        sweeping, sweep_yaw0, sweep_z0, sweep_legs, sweep_leg_steps, sweeps = True, yaw_cmd, float(offset[2]), sweep_schedule(sw_amp, sw_grow), 0, sweeps + 1
                        if aligning:
                            shifts = free_gear_shifts(debug, base_yaw)
                            followed = pick_followed(shifts, args.window_deg, yaw_rel, args.pitch_deg)
                            shift_deg = shifts.get(followed, 0.0)
                            rock_caps = rock_limits(turned_deg)
                            rock, unload_steps = YawRock(yaw_unw, grow_deg=args.dither_step_deg, max_deg=max(args.rock_max_deg, args.dither_step_deg), slow_rate_deg=args.dither_rate_deg, first_dir=args.rock_first_dir,
                                                         amplitudes=None if args.rock_legacy else (args.rock_amplitudes_deg or ROCK_AMPLITUDES_DEG), max_cw_deg=rock_caps[0], max_ccw_deg=rock_caps[1]), 0   # back and forth about THIS yaw, measured on the gear
                elif stalled:
                    if hops < args.search_hops and np.rad2deg(yaw_cmd) < args.search_max_deg:
                        # --sweep-amplitude-deg 0: the hop (lift just enough, turn in the air, press again).
                        hopping, hop_phase, hop_z, hops, hop_steps = True, "lift", float(offset[2]), hops + 1, 0
                        hop_top = rim + args.retreat_above_tip_mm * 1e-3 if offset[2] > rim - args.retreat_zone_mm * 1e-3 else hop_z + args.hop_lift_mm * 1e-3     # wedged on the entry of the shaft: back above the tip
                    elif args.search_hops > 0:
                        gave_up = True                                          # no hop left (or the turn limit): keeps pressing at this yaw until the episode ends
                    else:
                        searching, z_search = True, []                          # --search-hops 0: the old search, turning while pressing
                elif sweeping and sweep_z0 - offset[2] > SWEEP_DROP_MM * 1e-3:
                    sweeping, sweep_legs, z_insert, centred_run = False, [], [], 0   # going down: stop turning, keep this yaw
                    if aligning:
                        dither_deg = wrap_deg(yaw_rel - (args.window_deg + shift_deg), args.pitch_deg)    # the yaw loop holds the yaw the gear has now, not the target of the leg it was on
                        if rock is not None:
                            rock.close(rock_stats, rock_log)
                            rock, unload_steps = None, 0
                elif searching and len(z_insert) > 3 and z_insert[-4] - z_insert[-1] > 1.5e-3:
                    searching, z_search = False, []                             # going down again: stop turning, keep this yaw
                if sweeping and rock is not None:
                    # THE ROCK (aligned): back and forth about the yaw of the stall, by a measured angle on both sides (see YawRock). The yaw loop below turns the gear to rock.target.
                    sweep_steps += 1
                    why = rock.update(yaw_unw)
                    if why in ("blocked", "timeout"):
                        yaw_cmd = float(np.deg2rad(turned_deg))                         # the command goes back to where the hand is: it does not have to unwind its lead before it can reverse
                        sweep_blocks += int(why == "blocked")
                    if why == "blocked" and rock.locked:
                        unload_steps = ROCK_UNLOAD_STEPS                                # wedged: no push for a few steps, the teeth are unloaded while the hand goes on turning
                    if why is not None and rock.round_done:
                        if retries < retreat_budget:                                    # the whole schedule was made and the gear did not go down: lift it, read the free gears, align again, press again
                            retreating, retries = True, retries + 1
                            sweeping, dither_deg, z_insert, centred_run = False, 0.0, [], 0
                            rock.close(rock_stats, rock_log)
                            rock, unload_steps = None, 0
                        else:
                            rock.restart(yaw_unw)                                       # no lift left: the schedule again, still pressing
                    if rock is not None:
                        peg_delta[2] = max(float(peg_delta[2]), -args.rock_push_mm * 1e-3)
                        if unload_steps > 0:
                            unload_steps -= 1
                            peg_delta[2] = max(float(peg_delta[2]), 0.0)
                elif sweeping:
                    # Blind sweep (no --pitch-deg): +a, -a, +2a ... in both directions, a = --sweep-grow-deg.
                    sweep_steps += 1
                    sweep_leg_steps += 1
                    target = sweep_yaw0 + sweep_legs[0]
                    yaw_cmd += float(np.clip(target - yaw_cmd, -np.deg2rad(sw_rate), np.deg2rad(sw_rate)))
                    caught_up = abs(np.rad2deg(target) - turned_deg) < 1.0 and abs(target - yaw_cmd) < 1e-9
                    leg_limit = 3 * int(np.ceil(2 * sw_amp / sw_rate)) + 10
                    if caught_up or sweep_leg_steps > leg_limit:                        # the leg is done (or the hand cannot follow it: next)
                        sweep_legs.pop(0)
                        sweep_leg_steps = 0
                        if not sweep_legs:                                              # the whole sweep was made and the gear did not go down: lift it (hop) or stop
                            sweeping, z_insert, centred_run, dither_deg = False, [], 0, 0.0
                            if hops < args.search_hops:
                                hopping, hop_phase, hop_z, hops, hop_steps = True, "lift", float(offset[2]), hops + 1, 0
                                hop_top = rim + args.retreat_above_tip_mm * 1e-3 if offset[2] > rim - args.retreat_zone_mm * 1e-3 else hop_z + args.hop_lift_mm * 1e-3
                            else:
                                gave_up = True
                if searching and np.rad2deg(yaw_cmd) < args.search_max_deg:     # one way, constant speed, up to the limit
                    yaw_cmd += np.deg2rad(args.search_deg_per_step)
                    search_steps += 1
                    z_search.append(float(offset[2]))
                    verdict = search_progress(z_search, args.search_window_steps, args.search_min_gain_mm * 1e-3, offset[2] > rim - args.retreat_zone_mm * 1e-3, args.search_retries - retries, args.search_hops - hops)
                    if verdict == "retreat":
                        retreating, retries = True, retries + 1
                    elif verdict == "hop":
                        searching, hopping, hop_phase, hop_z, hops, hop_steps = False, True, "lift", float(offset[2]), hops + 1, 0
                        hop_top = hop_z + args.hop_lift_mm * 1e-3
                    elif verdict == "give_up":
                        searching, gave_up = False, True                        # keeps pressing at this yaw until the episode ends
                elif searching:
                    searching, gave_up = False, True                            # the turn limit: nothing more to try

        # GearMesh yaw loop (--pitch-deg): from above the hole to the shaft the hand turns the gear towards the window (the gear turns as the hand does: +1), slowly once it is moving down; in the rock, towards the target of
        # the leg: slowly within ROCK_SLOW_ZONE_DEG of a window (the gear needs time to drop), fast between two. Not while the gear is lifted (retreat, hop): the yaw stays where it is.
        if aligning and w.name in ("align", "descend", "insert") and not retreating and not hopping:
            yaw_err = aligned_yaw_err()
            if abs(yaw_err) > args.yaw_tol_deg:
                if rock is not None:
                    near_window = abs(wrap_deg(yaw_rel - (args.window_deg + shift_deg), args.pitch_deg)) < ROCK_SLOW_ZONE_DEG
                    rate = args.dither_rate_deg if near_window else args.rock_fast_rate_deg
                else:
                    rate = args.yaw_rate_deg if (w.name == "align" or offset[2] > rim + 0.3e-3) else min(args.yaw_rate_deg, YAW_FINE_RATE_DEG)   # above the tip (after a lift too) the gear turns freely
                yaw_cmd += float(np.deg2rad(np.clip(YAW_GAIN * yaw_err, -rate, rate)))
        tilt_step = np.zeros(2)                  # what the tilt loop adds this step (pilot 13, seed 103: at the first touch of the shaft's tip the gear jumped from 0.13 to 1.07 mm off the axis: from the tip down the shaft levels the gear, the loop stays out of it)
        if leveling and w.name in ("align", "descend", "insert") and not retreating and not hopping and offset[2] > rim - 0.5e-3 and np.linalg.norm(tilt_err) > np.deg2rad(TILT_TOL_DEG):
            rate = TILT_RATE_DEG if w.name == "align" else TILT_FINE_RATE_DEG
            tilt_step = clip_norm(args.tilt_gain * tilt_err, np.deg2rad(rate))
            tilt_cmd = clip_norm(tilt_cmd + tilt_step, np.deg2rad(TILT_MAX_DEG))
        if searches and (w.name == "insert" or (aligning and w.name in ("align", "descend"))):
            if w.name != "insert":
                hand = debug("fingertip_pose")
                turned_deg = rotation_since(quat0, hand["quat"])[0]
            lead = np.deg2rad(args.turn_yaw_lead_deg)
            yaw_cmd = float(np.clip(yaw_cmd, np.deg2rad(turned_deg) - lead, np.deg2rad(turned_deg) + lead))
            target_quat = quat_mul(yaw_quat(yaw_cmd), quat0)
            turn_rad = yaw_cmd - np.deg2rad(turned_deg)                     # what the hand is asked to turn this step
            tilt_turn = np.zeros(3)
            if leveling:
                hand_tilt = quat_rotvec(quat_mul(np.asarray(hand["quat"], np.float64), quat_conj(quat0)))[:2]      # what the hand has tilted since the start (the yaw about z does not enter the first two components)
                tilt_cmd = hand_tilt + clip_norm(tilt_cmd - hand_tilt, lead)                                    # never further ahead of the hand than the yaw is
                target_quat = quat_mul(rotvec_quat([tilt_cmd[0], tilt_cmd[1], 0.0]), target_quat)              # the tilt is a rotation of the world frame, applied after the yaw: the yaw the hand reaches stays the commanded one
                tilt_turn = np.array([tilt_step[0], tilt_step[1], 0.0])                                         # what is added to the tilt this step (not the hand's lag behind it: that would push the gear sideways whenever the hand cannot follow)
            if abs(turn_rad) > 1e-9 or np.any(tilt_turn):
                # The hand turns about the fingertip, the gear is held away from it: it would swing by (R(turn) - I) (gear - fingertip). The fingertip is moved the opposite way, so the gear turns about its own axis.
                lever3 = np.asarray(debug("peg_pose")["pos"], np.float64)[:3] - np.asarray(hand["pos"], np.float64)[:3]
                swing = swing_of_a_turn(lever3[:2], turn_rad)
                peg_delta[:2] -= swing
                if np.any(tilt_turn):
                    peg_delta -= np.cross(tilt_turn, lever3)                # a tilt of the hand moves the gear by (angle x lever), the lever is 3-D (the gear is held ~17 mm below the fingertip)

        # The peg is rigidly held, so moving the peg by peg_delta = moving the fingertip by peg_delta.
        # The server returns the 7 absolute joint targets that do it (FORGE's own DLS IK).
        q_meas = np.asarray(obs["observation/joint_position"], dtype=np.float64)
        q_ik = np.asarray(debug("ik_joint_target", delta_pos=peg_delta, target_quat=target_quat)["q_target"], dtype=np.float64)
        # --cmd-gain > 1 compensates a sluggish arm: it follows only a fraction of each (relative) target
        # change, so asking for G times more makes the peg move at about the intended speed.
        dq = args.cmd_gain * (q_ik - q_meas)
        clipped_steps += int(np.abs(dq).max() > MAX_JOINT_STEP)
        q_target = q_meas + np.clip(dq, -MAX_JOINT_STEP, MAX_JOINT_STEP)
        action = np.concatenate([q_target, [GRIPPER_CLOSED]]).astype(np.float32)
        if not np.isfinite(action).all():
            raise RuntimeError(f"non-finite action at step {t} (seed {seed}): {action}")

        # Noise injection: what is SENT is the clean target + noise (kept within MAX_JOINT_STEP of the measured
        # angles); what is RECORDED stays `action`. Noise only in lift / align unless --noise-insert-scale > 0.
        sent = action
        noise = np.zeros(7)
        if noisy:
            scale = 1.0 if w.name in NOISE_PHASES else args.noise_insert_scale
            xy_mm = float(np.hypot(offset[0], offset[1])) * 1000.0
            quiet = w.name == "align" and args.noise_off_xy_mm > 0 and xy_mm < args.noise_off_xy_mm
            if scale > 0 and not quiet and (args.noise_mode == "white" or t in bursts):
                noisy_target = q_target + args.action_noise_sigma * scale * unit_ball(noise_rng, 7)
                noisy_target = np.clip(noisy_target, q_meas - MAX_JOINT_STEP, q_meas + MAX_JOINT_STEP)
                noise = noisy_target - q_target
                sent = np.concatenate([noisy_target, [GRIPPER_CLOSED]]).astype(np.float32)
            noise_steps += int(np.any(noise != 0.0))
            noise_log.append(noise)
        if w.name in NOISE_PHASES:
            peak_xy = max(peak_xy, float(np.hypot(offset[0], offset[1])))

        # Record the observation the action was computed from, then act.
        for key, name in recorded.items():
            frames[name].append(np.asarray(obs[key]))
        actions.append(action)
        if args.video_dir:
            mm = offset * 1000.0
            text = f"t={t:3d}  {w.name:7s}  xy={np.hypot(mm[0], mm[1]):6.2f} mm  z={mm[2]:5.1f} mm"
            if turns and w.name == "turn":
                text += f"  hand {turned_deg:+6.1f} deg"
            if aligning:
                text += f"  gear yaw {yaw_rel % args.pitch_deg:5.2f} err {yaw_err:+5.2f} tilt {tilt_deg:4.2f}"
                if rock is not None:
                    text += f"  rock {'ccw' if rock.dir > 0 else 'cw'} {rock.excursion(yaw_unw):+5.1f}/{rock.dir * rock.amplitude():+5.1f}"
            if np.any(noise != 0.0):
                video.append(video_frame(obs, f"{text}  NOISE {np.linalg.norm(noise) * 1e3:4.1f} mrad", (255, 170, 40)))
            else:
                video.append(video_frame(obs, text + ("  [noisy demo]" if noisy else "")))
        env.step(sent)
        obs = env.observation()
        status = env.status()
        done, inserted = status.done, status.inserted

        # Gripper guard: the fingers must stay where they were at reset (closed on the peg).
        max_drift = max(max_drift, abs(finger_width() - width0))
        gripper_moved = max_drift > args.gripper_tol_mm * 1e-3

        in_a_row = in_a_row + 1 if inserted else 0
        if gripper_moved or in_a_row >= HOLD_AFTER_SUCCESS or done:
            break

    arrays = {name: np.stack(vals) for name, vals in frames.items()}
    arrays["actions"] = np.stack(actions)
    if args.noise_fraction > 0:                  # only when the option is used: fraction 0 saves exactly the old files
        arrays["noise"] = np.stack(noise_log).astype(np.float32) if noise_log else np.zeros((len(actions), 7), np.float32)
        arrays["noisy"] = np.array(bool(noisy))
    # Every step is sent with auto_reset off: when the episode ended, `obs` is still its real last observation.
    final = np.asarray(obs["extra/peg_socket_offset"], dtype=np.float64)
    if rock is not None:
        rock.close(rock_stats, rock_log)
    info = {
        "seed": seed,
        "success": in_a_row >= HOLD_AFTER_SUCCESS and not gripper_moved,
        "gripper_moved": gripper_moved,
        "gripper_drift_mm": round(max_drift * 1000, 3),
        "steps": len(actions),
        "final_offset_mm": (final * 1000).round(2).tolist(),
        "max_force_N": float(np.linalg.norm(arrays["ft_force"], axis=1).max()),
        **({"max_tactile_N": float(arrays["tactile"].max())} if "tactile" in arrays else {}),
        "waypoint_entered_at_step": entered,
        "clipped_steps": clipped_steps,
        "hover_margin_mm": round(hover_margin * 1000, 2),
        "approach_speed_factor": round(speed, 3),
        "task": args.task,
    }
    if searches:
        info.update({"search_steps": search_steps + sweep_steps, "sweeps": sweeps, "sweep_blocks": sweep_blocks, "window_followed": followed, "window_shift_deg": round(shift_deg, 2),"search_range_deg": [round(search_range[0], 1), round(search_range[1], 1)], "search_retreats": retries, "search_hops": hops, "search_hops_lifted": hops_lifted, "search_gave_up": gave_up, **grasp})
        if aligning:
            info.update({"yaw_aligned_at": yaw_aligned_at, "gear_yaw_mod_deg": round(yaw_rel % args.pitch_deg, 2), "yaw_target_deg": args.window_deg,
                         "gear_tilt_start_deg": round(tilt_start_deg or 0.0, 2), "gear_tilt_deg": round(tilt_deg, 2),
                         "rock_legs": rock_stats["legs"], "rock_blocked_legs": rock_stats["blocked"], "rock_reach_cw_deg": round(-rock_stats["reach_cw"], 1), "rock_reach_ccw_deg": round(rock_stats["reach_ccw"], 1),
                         "rock_rounds": rock_stats["rounds"], "rock_caps_cw_ccw_deg": [round(rock_caps[0], 1), round(rock_caps[1], 1)], "stall_log": stall_log[-20:], "free_gears_at_descent": free_start, "tip_aborts": tip_aborts, "tip_retries": tip_retries, "rock_log": rock_log[-60:]})
            if not info["success"]:
                info["ground_truth"] = ground_truth_line(debug, offset=final, base_yaw=base_yaw, tilt_deg=tilt_deg, hand_tilt_deg=float(np.rad2deg(np.linalg.norm(tilt_cmd))))
    if turns:                                    # turned_deg: the hand yaw reached before the LAST step (clockwise = negative), the one FORGE tests is the server's `inserted`
        info.update({"turn_steps": turn_steps, "turned_deg": round(turned_deg, 1)})
    if args.noise_fraction > 0:
        info.update({
            "noisy": bool(noisy),
            "noise_mode": args.noise_mode if noisy else None,
            "noise_sigma_rad": args.action_noise_sigma if noisy else 0.0,
            "noise_steps": noise_steps,                                   # steps where the arm really got noise
            "noise_burst_steps": sorted(bursts),
            "peak_xy_lift_align_mm": round(peak_xy * 1000, 2),            # largest xy error while in lift / align
        })
    return arrays, info, video


# ---- Probe: how does the arm answer to tiny joint commands? -----------------------------------
PROBE_AMPLITUDES_MRAD = (0.25, 0.5, 1, 2, 5, 10, 20)
PROBE_KICK = 0.020        # rad, "awake" mode: 3 steps of this size just before the measurement


def run_probe(env, args):
    """Collects nothing. Looks for the dead zone seen at the end of the failed attempts, where a
    command of ~1 mrad per joint produced no motion at all.

    For each amplitude a and each of two modes, the simulation is reset, the arm holds its pose for
    10 steps, then ONE joint (--probe-joint) is commanded at (measured angle + a) for 12 steps. This
    is exactly how the demo script builds its targets (relative to the measured angle at every step).
      rest  : the arm has just been standing still
      awake : same, but 3 steps of +20 mrad are sent right before, so the arm is moving

    Reading the table (the normal answer is a fixed share of the command per step, set by the PD gains of
    the server: ~12% with stiffness 80 / damping 40, because the time constant is about 0.5 s):
      the same % at every amplitude              -> no dead zone
      ~0% below some amplitude, normal above it  -> dead zone of that size, whatever the history
      'awake' answers but 'rest' does not        -> the arm falls asleep (tested: it does not)
    """
    j = args.probe_joint

    def advance(obs, delta):
        q = np.asarray(obs["observation/joint_position"], dtype=np.float64)
        target = q.copy()
        target[j] += delta
        env.step(np.concatenate([target, [GRIPPER_CLOSED]]).astype(np.float32))
        return env.observation()

    def angle(obs):
        return float(np.asarray(obs["observation/joint_position"], dtype=np.float64)[j])

    print(f"\nprobe on joint {j} (0-based); gripper closed; reset seed {args.seed}")
    print("amplitude   mode     answer, steps 1-4   answer, steps 5-12   = % of command")
    print("(mrad)               (mrad per step)     (mrad per step)")
    for amp in PROBE_AMPLITUDES_MRAD:
        for mode in ("rest", "awake"):
            obs = env.reset(args.seed)
            for _ in range(10):                       # hold the pose
                obs = advance(obs, 0.0)
            if mode == "awake":
                for _ in range(3):
                    obs = advance(obs, PROBE_KICK)
            moves = []
            for _ in range(12):
                before = angle(obs)
                obs = advance(obs, amp * 1e-3)
                moves.append((angle(obs) - before) * 1e3)
            early, late = np.mean(moves[:4]), np.mean(moves[4:])
            print(f"{amp:8.2f}   {mode:5s}   {early:14.3f}   {late:17.3f}   {100 * late / amp:10.0f} %")
    print("\nsame % at every amplitude: no dead zone | ~0% for small amplitudes only: dead zone")


# ---- Main -------------------------------------------------------------------------------------
def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="localhost", help="Env server (see the top of the file for how to start it).")
    p.add_argument("--port", type=int, default=8102)
    p.add_argument("--task", choices=TASKS, default="peg_insert",
                   help="FORGE task the server runs (its YAML: configs/task/<task>_forge.yaml). Checked against the server, which exits with the fix on a mismatch.")
    p.add_argument("--out", default=None, help="Folder of the demos. Default: demos/isaaclab/Forge<Task> (ForgePegInsert, ForgeGearMesh, ForgeNutThread).")
    p.add_argument("--num-episodes", type=int, default=20, help="Successful demos to keep.")
    p.add_argument("--max-attempts", type=int, default=None, help="Default: 2 x num-episodes.")
    p.add_argument("--seed", type=int, default=0, help="Attempt i uses reset seed (seed + i): reproducible.")
    p.add_argument("--gripper-tol-mm", type=float, default=GRIPPER_TOL * 1000.0,
                   help="An attempt is discarded when a finger moves more than this (mm) from where it was at reset. Seed 1044 of NutThread ended after 3 steps with 1.08 mm.")
    p.add_argument("--seeds", default=None,
                   help="Comma-separated reset seeds to collect, exactly these, in this order (e.g. 1020,1022,1050), one attempt each: replaces --seed, --num-episodes and --max-attempts. "
                        "To fill the gaps of a folder (failed seeds) or extend it; together with --index-start.")
    p.add_argument("--index-start", type=int, default=0,
                   help="Number of the first demo file written (ep_<number>_seed<seed>.npz). Default 0 = a new folder. To add to a folder that has 46 demos (ep_0000 to ep_0045): --index-start 46. "
                        "The index.jsonl lines are appended in any case. A demo number that is already taken in the folder is never reused: the run stops.")
    p.add_argument("--max-steps", type=int, default=None, help="Default: the server's max_steps_per_episode.")
    p.add_argument("--noise-mm", type=float, default=0.0,
                   help="Gaussian xy jitter (mm) on lift/align moves; the label contains it (variety, not noise injection).")
    p.add_argument("--noise-fraction", type=float, default=0.0,
                   help="Share of the kept demos recorded WITH noise injection (0 = none, as before; e.g. 0.35). "
                        "Their labels stay clean. See 'Noise injection' at the top of the file.")
    p.add_argument("--noise-mode", choices=("burst", "white"), default="burst",
                   help="burst: a few short bursts then clean (default); white: noise at every step.")
    p.add_argument("--action-noise-sigma", type=float, default=None,
                   help="Noise radius (rad per step, 7 joints, uniform in the unit ball). Default 0.01 (burst) / 0.003 (white).")
    p.add_argument("--noise-burst-len", type=int, default=4, help="Steps per burst (burst mode).")
    p.add_argument("--noise-bursts", type=int, default=1,
                   help="Bursts per noisy demo (burst mode). Noise only acts in lift/align, ~12 steps: more than 1 rarely fits.")
    p.add_argument("--noise-burst-gap", type=int, default=8, help="Clean steps between two bursts (+0..3).")
    p.add_argument("--noise-start-max", type=int, default=6, help="The first burst starts at a random step in [1, this].")
    p.add_argument("--noise-insert-scale", type=float, default=0.0,
                   help="Noise multiplier in descend/insert (0 = none there, 1 = same as lift/align).")
    p.add_argument("--noise-off-xy-mm", type=float, default=0.0,
                   help="No noise in `align` once the xy error is below this many mm (0 = disabled).")
    p.add_argument("--hover-margin-mm", type=float, default=HOVER_MARGIN * 1000,
                   help="Height of the peg base above the hole's top edge before the descent (mm).")
    p.add_argument("--hover-jitter-mm", type=float, default=0.0,
                   help="Each attempt draws its hover height uniformly in [margin - j, margin + j] (min 4 mm).")
    p.add_argument("--speed-jitter", type=float, default=0.0,
                   help="Each attempt scales the lift/align/descend speed by a factor drawn in [1 - j, 1 + j] (e.g. 0.3).")
    c = Caps()
    p.add_argument("--lift-max-z-mm", type=float, default=c.lift_z * 1e3, help="Largest z move per step in `lift` (mm).")
    p.add_argument("--align-max-xy-mm", type=float, default=c.align_xy * 1e3, help="Largest xy move per step in `align` (mm).")
    p.add_argument("--align-max-z-mm", type=float, default=c.align_z * 1e3, help="Largest z move per step in `align` (mm).")
    p.add_argument("--descend-max-xy-mm", type=float, default=c.descend_xy * 1e3,
                   help="Largest xy move per step in the fast `descend` (mm).")
    p.add_argument("--descend-max-z-mm", type=float, default=c.descend_z * 1e3,
                   help="Largest z move per step in the fast `descend` (mm).")
    p.add_argument("--insert-max-xy-mm", type=float, default=c.insert_xy * 1e3,
                   help="Largest xy move per step in `insert`, inside the hole (mm).")
    p.add_argument("--insert-max-z-mm", type=float, default=c.insert_z * 1e3,
                   help="Largest z move per step in `insert`, inside the hole (mm). Raise it (e.g. 3) to shorten "
                        "the slow part, if the peg does not jam.")
    p.add_argument("--turn-xy-mm", type=float, default=TURN_XY_MM, help="NutThread only: the nut must be centred on the bolt to this (mm) ...")
    p.add_argument("--turn-z-mm", type=float, default=TURN_Z_MM,
                   help="NutThread only: ... and pressed down below this offset z (mm) before the hand starts to turn (FORGE's success threshold is 0.75 mm; the nut stalled at 0.9 to 1.0 mm in the first pilot).")
    p.add_argument("--turn-seated-xy-mm", type=float, default=TURN_SEATED_XY_MM,
                   help="NutThread only: `turn` also starts when the nut is within this of the axis (mm) and below --turn-seated-z-mm: a nut that went to the bottom but stopped off-centre (seed 1022: 1.8 mm) is turned anyway.")
    p.add_argument("--turn-seated-z-mm", type=float, default=TURN_SEATED_Z_MM, help="NutThread only: see --turn-seated-xy-mm (offset z, mm).")
    p.add_argument("--rim-extra-mm", type=float, default=None,
                   help=f"Height (mm) of the top of the fixed object above the fixed asset's height. Default: {GEAR_RIM_EXTRA_MM:g} for gear_mesh (the shaft's tip), 0 otherwise.")
    p.add_argument("--insert-gate-mm", type=float, default=None,
                   help=f"GearMesh only: no downward push in `insert` while the gear is further from the axis than this (mm). Default {GEAR_INSERT_GATE_MM:g}.")
    p.add_argument("--insert-fade-mm", type=float, default=GEAR_INSERT_FADE_MM,
                   help=f"GearMesh only: beyond --insert-gate-mm the downward push fades linearly to nothing at this distance from the axis (mm). Default {GEAR_INSERT_FADE_MM:g}.")
    p.add_argument("--stall-xy-mm", type=float, default=GEAR_STALL_XY_MM,
                   help=f"GearMesh only: the insertion can count as stalled (and the search start) when the gear is within this of the axis (mm). Default {GEAR_STALL_XY_MM:g}.")
    p.add_argument("--stall-mm", type=float, default=SEARCH_STALL_MM, help="GearMesh only: `insert` is stalled when z went down by less than this (mm) ...")
    p.add_argument("--stall-steps", type=int, default=SEARCH_STALL_STEPS, help="GearMesh only: ... over this many steps, the gear being on the shaft (or centred on its tip). The hand then turns one way while it keeps pressing.")
    p.add_argument("--search-deg-per-step", type=float, default=SEARCH_DEG_PER_STEP,
                   help="GearMesh only: speed (degrees per step) of the slow turn that looks for the teeth, always the same way (counter-clockwise), at a constant speed.")
    p.add_argument("--search-max-deg", type=float, default=SEARCH_MAX_DEG, help="GearMesh only: limit (degrees, in total) of the search's turn; it never turns back.")
    p.add_argument("--search-window-steps", type=int, default=SEARCH_WINDOW_STEPS, help="GearMesh only: the search has made no progress when the gear went down by less than --search-min-gain-mm over this many steps of turning.")
    p.add_argument("--search-min-gain-mm", type=float, default=SEARCH_MIN_GAIN_MM, help="GearMesh only: the least descent (mm) over --search-window-steps steps of turning that counts as progress.")
    p.add_argument("--search-retries", type=int, default=SEARCH_RETRIES,
                   help="GearMesh only: with no progress within --retreat-zone-mm of the shaft's tip, the gear is lifted back above the tip, centred and pressed again, at most this many times; else, or deeper, the turn stops.")
    p.add_argument("--search-hops", type=int, default=SEARCH_HOPS, help="GearMesh only: as soon as the gear stops going down (stall), it is lifted (--hop-lift-mm; back above the shaft's tip if it is within --retreat-zone-mm of it), turned by --hop-turn-deg in the air and pressed again, at most this many times; then it keeps pressing. 0: the old search that turns the hand while pressing.")
    p.add_argument("--hop-lift-mm", type=float, default=HOP_LIFT_MM, help="GearMesh only: height (mm) above where it was blocked to which the gear is lifted for a hop.")
    p.add_argument("--hop-timeout-steps", type=int, default=HOP_TIMEOUT_STEPS, help="GearMesh only: a hop whose lift has not reached --hop-lift-mm after this many steps is dropped: the hand presses again (the next stall is the next hop).")
    p.add_argument("--sweep-amplitude-deg", type=float, default=SWEEP_AMPLITUDE_DEG, help="GearMesh only: when the gear is pressed and does not go down (stall), the hand turns by +/- this much at most, without lifting, in both directions with a growing amplitude (+a, -a, +2a, -2a ... with a = --sweep-grow-deg), until the gear drops; then the hop (--search-hops). 0: no sweep (the hop alone, or with --search-hops 0 the old one-way search).")
    p.add_argument("--sweep-grow-deg", type=float, default=SWEEP_GROW_DEG, help="GearMesh only: the amplitude of the sweep grows by this much at each pass.")
    p.add_argument("--sweep-deg-per-step", type=float, default=SWEEP_DEG_PER_STEP, help="GearMesh only: speed of the sweep (degrees per step).")
    p.add_argument("--hop-deg-per-step", type=float, default=HOP_DEG_PER_STEP, help="GearMesh only: speed (degrees per step) of the turn made in the air at each hop.")
    p.add_argument("--pitch-deg", type=float, default=0.0, help="GearMesh only: the tooth pitch of the medium gear (deg; 9 for the Factory gears). > 0: the hand turns the gear into the window where it meshes (--window-deg, modulo this pitch, "
                   "relative to the yaw of the base) above the hole, keeps it there down to the shaft, and a stall only dithers around the window (--dither-deg) instead of the blind sweep. 0: no alignment (the blind search).")
    p.add_argument("--window-deg", type=float, default=GEAR_WINDOW_DEG, help="GearMesh with --pitch-deg: the yaw of the gear minus the base's at which it meshes, modulo the pitch (deg).")
    p.add_argument("--yaw-tol-deg", type=float, default=YAW_TOL_DEG, help="GearMesh with --pitch-deg: the yaw counts as aligned within this of the target (deg); `align` waits for it (at most %d steps)." % YAW_TIMEOUT_STEPS)
    p.add_argument("--yaw-rate-deg", type=float, default=YAW_RATE_DEG, help="GearMesh with --pitch-deg: largest hand turn per step above the hole (deg); 0.2 at most below.")
    p.add_argument("--dither-deg", type=float, default=DITHER_DEG, help="GearMesh with --pitch-deg: at a stall the hand turns left and right around the window, +step, -step, +2 step ... up to +/- this (deg), while it keeps pressing, and starts again until the gear goes down. 0: no wiggle (the hop only).")
    p.add_argument("--dither-step-deg", type=float, default=DITHER_STEP_DEG, help="GearMesh with --pitch-deg: growth of the dither's amplitude between two legs (deg).")
    p.add_argument("--dither-rate-deg", type=float, default=DITHER_RATE_DEG, help="GearMesh with --pitch-deg: speed of the dither's turn (deg per step).")
    p.add_argument("--tilt-gain", type=float, default=TILT_GAIN, help="GearMesh with --pitch-deg: the hand also turns about a horizontal axis until the gear's axis is the base's (loop gain; 0 = off, the hand keeps its start tilt). "
                   "`align` waits for the tilt as for the yaw.")
    p.add_argument("--rock-max-deg", type=float, default=ROCK_MAX_DEG, help="GearMesh with --pitch-deg and --rock-legacy: the back and forth at a stall (YawRock) grows by --dither-step-deg per pass, on both sides, up to this angle (deg) from the yaw of the stall (13.5 = 1.5 tooth pitches). "
                   "--dither-deg 0 turns the wiggle off.")
    p.add_argument("--rock-amplitudes-deg", type=float, nargs="+", default=None, help="GearMesh with --pitch-deg: amplitude (deg from the yaw of the stall) of pass 1, 2, 3 ... of the rock, one pass = one leg each way, the last one repeated "
                   "(default: %s). Each side is also capped by --rock-max-ccw-deg / --rock-max-cw-deg and by what the wrist has left." % " ".join("%g" % a for a in ROCK_AMPLITUDES_DEG))
    p.add_argument("--rock-max-ccw-deg", type=float, default=ROCK_MAX_CCW_DEG, help="GearMesh with --pitch-deg: largest excursion of the rock counter-clockwise (+, the left; deg from the yaw of the stall).")
    p.add_argument("--rock-max-cw-deg", type=float, default=ROCK_MAX_CW_DEG, help="GearMesh with --pitch-deg: largest excursion of the rock clockwise (deg, positive number).")
    p.add_argument("--rock-first-dir", type=float, default=1.0, help="GearMesh with --pitch-deg: direction of the first leg of the rock: +1 counter-clockwise (left, default), -1 clockwise.")
    p.add_argument("--rock-wrist-deg", type=float, default=ROCK_WRIST_DEG, help="GearMesh with --pitch-deg: the rock never asks the hand to be more than this (deg) from its start yaw, either way (the wrist saturates at ~53).")
    p.add_argument("--rock-legacy", action="store_true", help="GearMesh with --pitch-deg: the old rock (amplitude 1.5 * pass, up to --rock-max-deg both ways) instead of --rock-amplitudes-deg.")
    p.add_argument("--rock-on-tip", action="store_true", help="GearMesh with --pitch-deg: also rock a gear that stalls ABOVE the shaft (on its tip); by default it is lifted, aligned and lowered again.")
    p.add_argument("--rock-fast-rate-deg", type=float, default=ROCK_FAST_RATE_DEG, help="GearMesh with --pitch-deg: speed (deg per step) of the rock between two windows (it turns at --dither-rate-deg within %g deg of a window)." % ROCK_SLOW_ZONE_DEG)
    p.add_argument("--rock-push-mm", type=float, default=c.insert_z * 1e3, help="GearMesh with --pitch-deg: largest downward move (mm per step) of the press while the rock turns (default = --insert-max-z-mm: full push; a lower value rubs the teeth less).")
    p.add_argument("--hop-turn-deg", type=float, default=HOP_TURN_DEG, help="GearMesh only: turn (degrees, the same way as the search) made in the air at each hop.")
    p.add_argument("--retreat-zone-mm", type=float, default=RETREAT_ZONE_MM, help="GearMesh only: depth (mm) below the shaft's tip within which a gear with no progress is lifted and tried again.")
    p.add_argument("--retreat-above-tip-mm", type=float, default=RETREAT_ABOVE_TIP_MM, help="GearMesh only: height (mm) above the shaft's tip to which the wedged gear is lifted before it is centred and pressed again.")
    p.add_argument("--turn-deg-per-step", type=float, default=TURN_DEG_PER_STEP, help="NutThread only: clockwise turn of the hand per control step (degrees).")
    p.add_argument("--turn-yaw-lead-deg", type=float, default=TURN_YAW_LEAD_DEG,
                   help="NutThread only: the commanded yaw never leads the yaw the hand reached by more than this (degrees; the wrist has a limit).")
    p.add_argument("--turn-max-deg", type=float, default=TURN_MAX_DEG,
                   help="NutThread only: never turn further than this clockwise (degrees). FORGE's success window is about 93 to 218 degrees of clockwise turn on seed 100.")
    p.add_argument("--turn-z-lead-mm", type=float, default=TURN_Z_LEAD_MM,
                   help="NutThread only: largest correction (mm per step) that holds the fingertip height while the hand turns.")
    p.add_argument("--turn-press-mm", type=float, default=TURN_PRESS_MM, help="NutThread only: light press on the nut while it turns (mm per step; 0 = none).")
    p.add_argument("--turn-press-floor-mm", type=float, default=TURN_PRESS_FLOOR_MM,
                   help="NutThread only: no press once the offset z is below minus this (mm): the pads of the hand touch the base of the bolt at about -7.4 mm.")
    p.add_argument("--save-failures", action="store_true", help="Also save failed attempts (as fail_*.npz).")
    p.add_argument("--fallback-pitch-deg", type=float, default=0.0,
                   help="GearMesh only, with the blind search (--pitch-deg 0): a seed whose attempt FAILS is played once more, from the same start state, with the yaw alignment (--pitch-deg set to this, 9 for the Factory gears) "
                        "and everything else unchanged. Pilots of 7 Dec. 2026: the blind search meshed 100 and 103, not 104; the aligned rock meshed 104, not 100 and 103. The log and index.jsonl say which method each "
                        "attempt used (`method`: blind / aligned); the failed blind attempt is in index.jsonl with `file: null` (and FAIL_seedN_blind.mp4 with --video-dir). 0 = off (default).")
    p.add_argument("--align-tol-mm", type=float, default=ALIGN_TOL_MM,
                   help="xy error (mm) below which `align` is done and `insert` starts.")
    p.add_argument("--cmd-gain", type=float, default=1.0,
                   help="Multiplies every joint-target change sent to the arm (default 1 = unchanged).")
    p.add_argument("--video-dir", default=None, help="If set, write one mp4 per attempt (OK_ / FAIL_) here.")
    p.add_argument("--video-fps", type=int, default=10)
    p.add_argument("--probe", action="store_true", help="Run the arm-response probe instead of collecting.")
    p.add_argument("--probe-joint", type=int, default=3, help="Joint (0-6) used by --probe.")
    args = p.parse_args(argv)

    # The demos need the gripper closed on the peg for the whole episode, and the server to end an episode after the HOLD_AFTER_SUCCESS-th
    # consecutive "inserted" step, exactly where this script stops recording: SingleEnv exits with the fix when the server is not set so.
    env = SingleEnv(args.host, args.port, hold_steps=HOLD_AFTER_SUCCESS, gripper_can_open=False)
    args.max_steps = args.max_steps or env.max_steps
    if not 0.0 <= args.noise_fraction <= 1.0:
        raise SystemExit(f"--noise-fraction must be in [0, 1], got {args.noise_fraction}")
    if args.action_noise_sigma is None:
        args.action_noise_sigma = SIGMA_DEFAULT[args.noise_mode]
    if args.noise_fraction > 0 and (args.action_noise_sigma <= 0 or args.noise_burst_len < 1 or args.noise_bursts < 1
                                    or args.noise_start_max < 1 or args.noise_insert_scale < 0):
        raise SystemExit("noise injection needs --action-noise-sigma > 0, --noise-burst-len >= 1, --noise-bursts >= 1, "
                         "--noise-start-max >= 1 and --noise-insert-scale >= 0")
    seed_list = None
    if args.seeds:
        seed_list = [int(x) for x in args.seeds.split(",") if x.strip()]
        if not seed_list or len(set(seed_list)) != len(seed_list):
            raise SystemExit(f"--seeds must be a list of distinct integers, got {args.seeds!r}")
        args.num_episodes = len(seed_list)
    max_attempts = len(seed_list) if seed_list else (args.max_attempts or 2 * args.num_episodes)
    n_noisy = int(round(args.noise_fraction * args.num_episodes))
    quota = {"clean": args.num_episodes - n_noisy, "noisy": n_noisy}      # successful demos wanted of each kind
    out = Path(args.out or f"demos/isaaclab/{TASK_DIRS[args.task]}")
    rng = np.random.default_rng(args.seed)
    fallback_args = None                                  # the arguments of the second try of a failed GearMesh seed (--fallback-pitch-deg)
    if args.fallback_pitch_deg > 0:
        if args.task != "gear_mesh" or args.pitch_deg > 0:
            raise SystemExit("--fallback-pitch-deg is for GearMesh with the blind search: --task gear_mesh and --pitch-deg 0")
        fallback_args = copy.copy(args)
        fallback_args.pitch_deg = args.fallback_pitch_deg

    prompt = env.prompt

    if args.probe:
        run_probe(env, args)
        return

    geom = env.debug("task_geometry")
    if geom.get("task") not in (None, args.task):            # a server older than the check does not say which task it runs: no check
        raise SystemExit(f"the env server at {args.host}:{args.port} runs the task {geom['task']!r}, this script was asked for --task {args.task}.\n"
                         f"Restart the server with ENV_CONFIG=configs/task/{args.task}_forge.yaml (jobs/job_demos.sh does it from --task), or change --task.")
    out.mkdir(parents=True, exist_ok=True)
    video_dir = Path(args.video_dir) if args.video_dir else None
    if video_dir:
        video_dir.mkdir(parents=True, exist_ok=True)
    print(f"connected: {args.host}:{args.port}  task {args.task}  hole depth={geom['hole_depth'] * 1000:.0f} mm  "
          f"success: xy<{geom['success_xy'] * 1000:.1f} mm, z<{geom['success_z'] * 1000:.1f} mm"
          + (f", hand yaw<{np.rad2deg(geom['success_yaw']):.0f} deg" if geom.get("success_yaw") is not None else "") + "  "
          f"align tolerance {args.align_tol_mm:g} mm  command gain {args.cmd_gain:g}")
    print(f"per-step caps (mm): lift z {args.lift_max_z_mm:g} | align xy {args.align_max_xy_mm:g} z {args.align_max_z_mm:g}"
          f" | descend xy {args.descend_max_xy_mm:g} z {args.descend_max_z_mm:g}"
          f" | insert xy {args.insert_max_xy_mm:g} z {args.insert_max_z_mm:g}   hover margin {args.hover_margin_mm:g} mm")
    if args.task == "nut_thread":
        print(f"turn (after the insert, nut centred to {args.turn_xy_mm:g} mm and below {args.turn_z_mm:g} mm, or within {args.turn_seated_xy_mm:g} mm and below {args.turn_seated_z_mm:g} mm): {args.turn_deg_per_step:g} deg per step clockwise "
              f"(never {args.turn_yaw_lead_deg:g} deg ahead of the hand, at most {args.turn_max_deg:g} deg) | height held to {args.turn_z_lead_mm:g} mm per step "
              f"| press {args.turn_press_mm:g} mm per step above z = -{args.turn_press_floor_mm:g} mm")

    if args.noise_fraction > 0:
        what = (f"{args.noise_bursts} burst(s) of {args.noise_burst_len} steps" if args.noise_mode == "burst"
                else "noise at every step")
        print(f"noise injection: {quota['noisy']} noisy + {quota['clean']} clean demos wanted | mode {args.noise_mode} ({what}) "
              f"| sigma {args.action_noise_sigma:g} rad | scale in descend/insert {args.noise_insert_scale:g} "
              f"| labels stay clean")

    saved = 0
    attempts = 0
    step_counts = []                                  # length of the successful attempts
    kinds = {k: {"tried": 0, "ok": 0, "steps": [], "peak": [], "align": []} for k in quota}
    with open(out / "index.jsonl", "a") as index:
        while saved < args.num_episodes and attempts < max_attempts:
            seed = seed_list[attempts] if seed_list else args.seed + attempts
            attempts += 1
            # clean / noisy interleaved: the kind that is furthest behind its quota goes next (all clean at fraction 0)
            kind = min((k for k in quota if kinds[k]["ok"] < quota[k]), key=lambda k: kinds[k]["ok"] / quota[k])
            noisy = kind == "noisy"
            kinds[kind]["tried"] += 1
            runs = [("blind", args)] + ([("aligned", fallback_args)] if fallback_args is not None else [])      # a failed seed is played once more, aligned (--fallback-pitch-deg)
            for r, (method, run_args) in enumerate(runs):
                t0 = time.time()
                arrays, info, video = run_episode(env, seed, geom, run_args, rng, noisy=noisy)
                if fallback_args is not None:
                    info["method"] = method
                tag = "OK  " if info["success"] else "FAIL"
                extra = f"  [noisy: {info['noise_steps']} noise steps]" if noisy else ""
                extra += f"  [{method}]" if fallback_args is not None else ""
                if "search_steps" in info and (info["search_steps"] or info["search_hops"] or info["search_retreats"] or info["sweeps"]):
                    extra += f"  searched {info['search_steps']} steps, yaw {info['search_range_deg'][0]:+.0f} to {info['search_range_deg'][1]:+.0f} deg, {info['search_retreats']} retreat(s), {info['sweeps']} sweep(s) ({info.get('sweep_blocks', 0)} legs cut short, window moved {info.get('window_shift_deg', 0.0):+.1f} deg by the {info.get('window_followed')} gear),{info['search_hops']} hop(s) ({info['search_hops_lifted']} lifted)" + (", gave up" if info["search_gave_up"] else "") + (f" | rock {info['rock_legs']} legs ({info['rock_blocked_legs']} blocked), reached cw {info['rock_reach_cw_deg']:+.1f} / ccw {info['rock_reach_ccw_deg']:+.1f} deg, {info['rock_rounds']} round(s)" if "rock_legs" in info else "") + f"  grasp {info['grasp_offset_mm']} mm, tilt {info['held_tilt_deg']} deg"
                if "turned_deg" in info:
                    extra += f"  hand turned {info['turned_deg']:+.0f} deg in {info['turn_steps']} steps"
                print(f"[{tag}] seed {seed:4d}  {info['steps']:3d} steps  final offset (mm) {info['final_offset_mm']}"
                      f"  max|F| {info['max_force_N']:.1f} N  gripper drift {info['gripper_drift_mm']:.2f} mm"
                      f"  waypoints {info['waypoint_entered_at_step']}  clipped {info['clipped_steps']}{extra}"
                      f"  ({time.time() - t0:.0f}s)")
                if "ground_truth" in info:
                    print(info["ground_truth"])
                if info["success"] or r == len(runs) - 1:
                    break
                if video_dir:                                                      # the failed first try: its video and its line of the index, then the second try
                    write_video(video_dir / f"{tag.strip()}_seed{seed}_{method}{'_noisy' if noisy else ''}.mp4", video, args.video_fps)
                index.write(json.dumps({**info, "file": None}) + "\n")
                index.flush()
                print(f"       seed {seed}: the {method} attempt failed, again with --pitch-deg {fallback_args.pitch_deg:g}")
            if info["success"]:
                fname = f"ep_{args.index_start + saved:04d}_seed{seed}{'_noisy' if noisy else ''}.npz"
                taken = sorted(out.glob(f"ep_{args.index_start + saved:04d}_*.npz"))
                if taken:
                    raise SystemExit(f"{taken[0]} already has this number: nothing written. Use --index-start with the number of the first free file (the number of demos already in the folder).")
                saved += 1
                step_counts.append(info["steps"])
                kinds[kind]["ok"] += 1
                kinds[kind]["steps"].append(info["steps"])
                if "peak_xy_lift_align_mm" in info:
                    kinds[kind]["peak"].append(info["peak_xy_lift_align_mm"])
                    entered = info["waypoint_entered_at_step"]
                    kinds[kind]["align"].append(entered.get("descend", info["steps"]))   # steps spent before `descend`
            elif args.save_failures:
                fname = f"fail_seed{seed}{'_noisy' if noisy else ''}.npz"
            else:
                fname = None
            if fname:
                np.savez(out / fname, **arrays, prompt=np.array(prompt), seed=np.array(seed))
            if video_dir:
                write_video(video_dir / f"{tag.strip()}_seed{seed}{'_noisy' if noisy else ''}.mp4", video, args.video_fps)
            index.write(json.dumps({**info, "file": fname}) + "\n")
            index.flush()

    print(f"\nkept {saved}/{attempts} attempts as demos  ->  {out}")
    if step_counts:
        print(f"successful attempts: {len(step_counts)}, mean length {np.mean(step_counts):.0f} steps "
              f"(max allowed {args.max_steps})")
    if args.noise_fraction > 0:
        print("\nclean vs noisy (success rate = kept / attempted of that kind; 'before descend' = steps spent in lift + align)")
        for k, s in kinds.items():
            if s["tried"] == 0:
                continue
            print(f"  {k:5s}: {s['ok']}/{s['tried']} ok ({100 * s['ok'] / s['tried']:.0f}%)"
                  f" | mean length {np.mean(s['steps']):.0f} steps | before descend {np.mean(s['align']):.1f} steps"
                  f" | mean peak xy in lift/align {np.mean(s['peak']):.2f} mm" if s["ok"] else
                  f"  {k:5s}: 0/{s['tried']} ok")


if __name__ == "__main__":
    main()
