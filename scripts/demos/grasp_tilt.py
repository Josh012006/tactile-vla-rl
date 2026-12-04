"""Tilt of the held object in the fingers at the start of an episode, with and without the grasp pin (GearMesh, PegInsert, NutThread).

    sbatch jobs/job_demos.sh grasp_tilt --task gear_mesh  --seeds 2011,2012,100,101,102,103,104 --pins 0,12,24,99
    sbatch jobs/job_demos.sh grasp_tilt --task peg_insert --seeds 100,101,102,103,104 --pins 0,99
    sbatch jobs/job_demos.sh grasp_tilt --task nut_thread --seeds 100,101,102,103,104 --pins 0,99

FORGE puts the held object in the hand with the IDENTITY rotation relative to the hand (factory_env.py `randomize_initial_state`), then closes the gripper for 0.25 s with gravity off.
If the object is tilted afterwards, the tilt comes from the fingers closing. The server setting `reset_grasp_pin` (ForgeEnvJointPosPi05.close_gripper_in_place) puts the object's orientation
back before each of the first N physics steps of that closing: N = 0 is FORGE's reset, 99 pins the whole closing (it has about 30 steps). The server takes N from this script (debug op
`grasp_pin`), so ONE server compares all the values on the same seeds.
For every (seed, N) the reset is traced (`trace_next_reset` / `reset_trace`: the PhysX pose of the held object and of the fixed one after EVERY physics step of the reset) and three
angles between the object's axis and the fixed one's are printed:
  closing max  = the largest angle at any step of the LAST pass of the reset (the one that counts)
  closing end  = the angle after its last step
  start        = the angle at the first step of the episode (after the reset and its hold step: what the demonstrations and the policy get)
Read: with N = 0 the tilt grows during the closing; with a pin it should stay near 0 at the end of the closing AND at the start (a tilt that comes back when the pin ends shows in `start`).
`--series` also prints the angle after each physics step of the last pass.
"""
from __future__ import annotations

import argparse

import numpy as np

from scripts.demos.single_env import SingleEnv


def axis_z(q, order: str):
    """z axis of a quaternion rotated: where the object's axis points. order 'xyzw' (PhysX) or 'wxyz' (Isaac Lab)."""
    q = np.asarray(q, dtype=np.float64).reshape(-1)[:4]
    x, y, z, w = (q[1], q[2], q[3], q[0]) if order == "wxyz" else q
    return np.array([2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y)])


def tilt_deg(q_held, q_fixed, order: str = "xyzw"):
    """Angle (deg) between the axis of the held object and the axis of the fixed one."""
    a, b = axis_z(q_held, order), axis_z(q_fixed, order)
    return float(np.rad2deg(np.arccos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)), -1.0, 1.0))))


def last_pass(phases):
    """Indices of the records of the last pass of the reset (labels 'pass N: method')."""
    n = max(int(p.split(":")[0].split()[1]) for p in phases if p.startswith("pass "))
    return [i for i, p in enumerate(phases) if p.startswith(f"pass {n}:")]


def main(argv=None):
    p = argparse.ArgumentParser(description="Tilt of the held object at the reset, with and without the grasp pin (see the top of the file).")
    p.add_argument("--host", default="localhost")
    p.add_argument("--port", type=int, default=8102)
    p.add_argument("--seeds", default="100,101,102,103,104", help="seeds to trace")
    p.add_argument("--pins", default="0,12,24,99", help="values of reset_grasp_pin to compare (iterations of the closing that keep the orientation; 0 = off, 99 = all)")
    p.add_argument("--series", action="store_true", help="print the angle after every physics step of the last pass")
    args = p.parse_args(argv)
    env = SingleEnv(args.host, args.port, hold_steps=5, gripper_can_open=False)
    task = env.debug("task_geometry").get("task")
    seeds, pins = [int(s) for s in args.seeds.split(",") if s.strip()], [int(s) for s in args.pins.split(",") if s.strip()]
    rows = []
    for seed in seeds:
        for pin in pins:
            env.debug("grasp_pin", steps=pin)
            env.debug("trace_next_reset")
            env.reset(seed)
            trace = env.debug("reset_trace")
            if isinstance(trace, dict) and "error" in trace:
                raise SystemExit(trace["error"])
            idx = last_pass(trace["phases"])
            held, fixed = np.asarray(trace["held_pose"])[:, 0], np.asarray(trace["fixed_pose"])[:, 0]      # (T, 7): position, quaternion x y z w
            series = [(trace["phases"][i].split(": ")[1], tilt_deg(held[i, 3:7], fixed[i, 3:7])) for i in idx]
            now = env.debug("grasp_trace")
            start = tilt_deg(now["held_quat"], now["fixed_quat"], "wxyz")
            rows.append((seed, pin, max(t for _, t in series), series[-1][1], start))
            print(f"seed {seed} pin {pin:3d}: closing max {rows[-1][2]:5.2f}  closing end {rows[-1][3]:5.2f}  start {start:5.2f} deg", flush=True)
            if args.series:
                for k, (phase, t) in enumerate(series):
                    print(f"    step {k:3d}  {phase:28s} {t:6.2f}")
    print(f"\ntask {task}: tilt of the held object's axis from the fixed object's (deg)")
    print("  pin | start: " + "  ".join(f"{s:>6d}" for s in seeds) + " |   mean    max")
    for pin in pins:
        v = [r[4] for r in rows if r[1] == pin]
        print(f"  {pin:3d} |        " + "  ".join(f"{x:6.2f}" for x in v) + f" | {np.mean(v):6.2f} {np.max(v):6.2f}")


if __name__ == "__main__":
    main()
